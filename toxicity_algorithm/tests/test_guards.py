"""Defensive guard-branch coverage across features, cache, and engine."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.config import EngineConfig
from toxicity.data.cache import MarketDataCache, RingBuffer
from toxicity.engine import ToxicityEngine
from toxicity.features.fti import flow_toxicity_index
from toxicity.features.funding import funding_zscore
from toxicity.features.large_order import large_order_probability
from toxicity.features.ofi import order_flow_imbalance
from toxicity.features.vpin import bucketize, vpin
from toxicity.exceptions import InsufficientDataError
from toxicity.types import Side, Trade


# --- feature guards ---------------------------------------------------------
def test_fti_zero_weights_raise() -> None:
    with pytest.raises(ValueError):
        flow_toxicity_index(0.5, 0.5, 0.5, alpha=0.0, beta=0.0, gamma=0.0)


def test_ofi_zero_volume_is_zero() -> None:
    assert order_flow_imbalance(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 0.0


def test_funding_single_sample_zero() -> None:
    assert funding_zscore(np.array([0.01]), window=20) == 0.0


def test_large_order_zero_median_zero() -> None:
    assert large_order_probability(np.zeros(50), window=50, size_multiple=5.0) == 0.0


def test_vpin_bad_bucket_raises() -> None:
    with pytest.raises(ValueError):
        bucketize(np.ones(10), np.ones(10), bucket_volume=0.0)


def test_vpin_bad_num_buckets_raises() -> None:
    with pytest.raises(ValueError):
        vpin(np.ones(10), np.ones(10), bucket_volume=5.0, num_buckets=0)


def test_bucketize_skips_zero_volume_bars() -> None:
    buy = np.array([0.0, 5.0, 0.0, 5.0])
    sell = np.array([0.0, 5.0, 0.0, 5.0])
    imb = bucketize(buy, sell, bucket_volume=10.0)
    assert imb.size == 2  # zero-volume bars contributed nothing


# --- cache guards -----------------------------------------------------------
def test_ring_buffer_rejects_bad_capacity() -> None:
    with pytest.raises(ValueError):
        RingBuffer(0)


def test_cache_columns_unknown_symbol_empty() -> None:
    cache = MarketDataCache()
    prices, sizes, ts = cache.columns("NOPE")
    assert prices.size == 0 and sizes.size == 0 and ts.size == 0


# --- engine guards ----------------------------------------------------------
def test_engine_funding_buffer_trims() -> None:
    engine = ToxicityEngine(EngineConfig())
    cap = max(engine.config.funding.window * 4, 100)
    for i in range(cap + 50):
        engine.update_funding(0.001 * i)
    # Internal buffer must be capped.
    assert len(engine._funding) <= cap


def test_engine_pin_fallback_on_few_periods() -> None:
    # Only 4 trades => PIN MLE has < 5 periods => steady-state fallback path.
    engine = ToxicityEngine(EngineConfig())
    trades = [
        Trade(timestamp=i, price=100.0 + i, size=1.0, side=Side.BUY, symbol="X")
        for i in range(4)
    ]
    snap = engine.evaluate(trades)
    assert 0.0 <= snap.components.pin <= 1.0


def test_engine_bvc_path_when_sides_unknown() -> None:
    # Untagged trades force the BVC classification branch.
    rng = np.random.default_rng(0)
    price = 100.0
    trades = []
    for i in range(300):
        price = max(1.0, price + rng.normal(0.5, 1.0))
        trades.append(Trade(timestamp=i, price=price, size=1.0, symbol="X"))  # UNKNOWN side
    snap = ToxicityEngine(EngineConfig()).evaluate(trades)
    assert 0.0 <= snap.toxicity_score <= 100.0


def test_engine_requires_min_trades() -> None:
    with pytest.raises(InsufficientDataError):
        ToxicityEngine(EngineConfig()).evaluate([])
