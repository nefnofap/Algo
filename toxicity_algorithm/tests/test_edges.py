"""Edge-case coverage: post-trade short side, anomaly/forecaster/cvd/ofi edges,
and the base client's reconnect/backoff loop."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import numpy as np
import pytest

from toxicity.config import RiskConfig
from toxicity.data.base import AsyncExchangeClient, RetryPolicy
from toxicity.exceptions import ConnectionError_
from toxicity.features.cvd import cvd_divergence
from toxicity.features.large_order import large_order_probability
from toxicity.features.ofi import order_flow_imbalance
from toxicity.models.anomaly import AnomalyDetector
from toxicity.models.forecaster import ToxicityForecaster
from toxicity.risk.post_trade import PostTradeManager
from toxicity.types import Side


# --- post-trade short side --------------------------------------------------
def test_initial_levels_short() -> None:
    mgr = PostTradeManager(RiskConfig(stop_loss_pct=2, take_profit_pct=4))
    lv = mgr.initial_levels(entry_price=100.0, side=Side.SELL, volatility=1.0)
    assert lv.take_profit < 100.0 < lv.stop_loss
    assert lv.stop_loss == 102.0
    assert lv.take_profit == 96.0


def test_trailing_short_ratchets_down_only() -> None:
    mgr = PostTradeManager(RiskConfig(trailing_pct=1.5))
    t1 = mgr.advance_trailing(side=Side.SELL, extreme_price=90.0, current_trail=105.0)
    assert t1 < 105.0
    t2 = mgr.advance_trailing(side=Side.SELL, extreme_price=95.0, current_trail=t1)
    assert t2 == t1


def test_should_exit_short_on_target() -> None:
    mgr = PostTradeManager(RiskConfig(stop_loss_pct=2, take_profit_pct=4))
    lv = mgr.initial_levels(entry_price=100.0, side=Side.SELL, volatility=1.0)
    assert mgr.should_exit(side=Side.SELL, price=lv.take_profit - 1, levels=lv)


# --- anomaly / forecaster edges --------------------------------------------
def test_anomaly_too_few_samples_returns_zero() -> None:
    det = AnomalyDetector(min_samples=20)
    assert det.robust_z(np.array([1.0, 2.0, 3.0])) == 0.0


def test_anomaly_mad_zero_falls_back_to_std() -> None:
    det = AnomalyDetector(min_samples=5)
    # Mostly-constant with a single spike: MAD is 0 -> std fallback path.
    series = np.array([5.0] * 30 + [9.0])
    assert det.robust_z(series) != 0.0


def test_forecaster_empty_and_short_history() -> None:
    fc = ToxicityForecaster(prefer_torch=False)
    assert fc.predict(np.array([])) == {"1min": 0.0, "5min": 0.0, "1hr": 0.0}
    two = fc.predict(np.array([10.0, 20.0]))
    assert two["1min"] == 20.0


# --- feature edges ----------------------------------------------------------
def test_ofi_windowed() -> None:
    buy = np.array([1.0, 1.0, 10.0])
    sell = np.array([1.0, 1.0, 0.0])
    # Only the last bar in-window => fully buy-side.
    assert order_flow_imbalance(buy, sell, window=1) == pytest.approx(1.0)


def test_cvd_divergence_insufficient_data() -> None:
    mag, flag = cvd_divergence(np.arange(5.0), np.arange(5.0), 20, 100, 2.0)
    assert mag == 0.0 and flag is False


def test_large_order_empty() -> None:
    assert large_order_probability(np.array([]), 100, 5.0) == 0.0


# --- base client reconnect / backoff ---------------------------------------
class _FlakyClient(AsyncExchangeClient[int]):
    """Fails its stream a fixed number of times, then succeeds."""

    name = "flaky"

    def __init__(self, fail_times: int) -> None:
        super().__init__(
            symbols=["X"],
            retry=RetryPolicy(max_attempts=5, base_delay=0.0, jitter=False),
        )
        self._fail_times = fail_times
        self._attempts = 0

    async def _stream_impl(self) -> AsyncIterator[int]:
        self._attempts += 1
        if self._attempts <= self._fail_times:
            raise RuntimeError("transient drop")
        for i in range(3):
            yield i


async def test_base_client_reconnects_then_streams() -> None:
    client = _FlakyClient(fail_times=2)
    received = [item async for item in client.stream()]
    assert received == [0, 1, 2]
    assert client._attempts == 3  # 2 failures + 1 success


class _AlwaysFails(AsyncExchangeClient[int]):
    name = "broken"

    def __init__(self) -> None:
        super().__init__(
            symbols=["X"],
            retry=RetryPolicy(max_attempts=3, base_delay=0.0, jitter=False),
        )

    async def _stream_impl(self) -> AsyncIterator[int]:
        raise RuntimeError("permanent")
        yield 0  # pragma: no cover - unreachable, makes this an async generator


async def test_base_client_raises_after_max_attempts() -> None:
    client = _AlwaysFails()
    with pytest.raises(ConnectionError_):
        async for _ in client.stream():
            pass


async def test_retry_policy_backoff_growth() -> None:
    import random

    pol = RetryPolicy(base_delay=1.0, max_delay=30.0, jitter=False)
    rng = random.Random(0)
    assert pol.delay_for(1, rng) == 1.0
    assert pol.delay_for(2, rng) == 2.0
    assert pol.delay_for(3, rng) == 4.0
    assert pol.delay_for(10, rng) == 30.0  # capped
