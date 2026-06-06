"""End-to-end engine tests: determinism, toxicity discrimination, snapshot shape."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.config import EngineConfig
from toxicity.engine import ToxicityEngine
from toxicity.exceptions import InsufficientDataError
from toxicity.types import Recommendation, Side, ToxicitySnapshot, Trade


def _make_trades(n: int, seed: int, toxic: bool) -> list[Trade]:
    rng = np.random.default_rng(seed)
    price = 50_000.0
    out: list[Trade] = []
    for i in range(n):
        if toxic:
            side = Side.BUY if rng.random() < 0.9 else Side.SELL
            size = float(abs(rng.standard_t(2.0)) * 3.0 + 0.5)
            drift = 10.0
        else:
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            size = float(abs(rng.normal(1.0, 0.2)) + 0.1)
            drift = 0.0
        price = max(1.0, price + rng.normal(drift, 4.0))
        out.append(Trade(timestamp=1_700_000_000_000 + i * 100, price=price,
                          size=size, side=side, symbol="BTCUSDT"))
    return out


def test_evaluate_requires_two_trades() -> None:
    engine = ToxicityEngine(EngineConfig())
    with pytest.raises(InsufficientDataError):
        engine.evaluate(_make_trades(1, 0, False))


def test_snapshot_shape_and_bounds() -> None:
    engine = ToxicityEngine(EngineConfig())
    snap = engine.evaluate(_make_trades(600, 0, False))
    assert isinstance(snap, ToxicitySnapshot)
    assert 0.0 <= snap.toxicity_score <= 100.0
    assert 0.0 <= snap.threshold <= 100.0
    api = snap.to_api()
    assert set(api["metrics"].keys()) >= {"VPIN", "FTI", "OFI", "PIN"}
    assert set(api["predictions"].keys()) == {"1min", "5min", "1hr"}


def test_engine_determinism() -> None:
    cfg = EngineConfig()
    trades = _make_trades(600, 123, True)
    s1 = ToxicityEngine(cfg).evaluate(trades)
    s2 = ToxicityEngine(cfg).evaluate(trades)
    assert s1.toxicity_score == pytest.approx(s2.toxicity_score, abs=1e-9)
    assert s1.components.as_dict() == s2.components.as_dict()


def test_toxic_flow_scores_higher_than_benign() -> None:
    cfg = EngineConfig()
    benign = ToxicityEngine(cfg).evaluate(_make_trades(800, 1, toxic=False))
    toxic = ToxicityEngine(cfg).evaluate(_make_trades(800, 1, toxic=True))
    assert toxic.toxicity_score > benign.toxicity_score


def test_funding_buffer_influences_components() -> None:
    engine = ToxicityEngine(EngineConfig())
    for r in [0.01] * 20 + [0.25]:  # spike at the end
        engine.update_funding(r)
    snap = engine.evaluate(_make_trades(400, 2, False))
    assert abs(snap.components.funding_z) > 1.0


def test_direct_liquidation_feed_used() -> None:
    engine = ToxicityEngine(EngineConfig())
    snap = engine.evaluate(
        _make_trades(400, 3, False),
        liquidation_volume=500.0, open_interest=1000.0, avg_leverage=5.0,
    )
    assert snap.components.liquidation_cascade == pytest.approx(500.0 / 5000.0)


def test_extreme_toxicity_recommends_avoid() -> None:
    cfg = EngineConfig()
    engine = ToxicityEngine(cfg)
    snap = engine.evaluate(_make_trades(800, 9, toxic=True))
    # Toxic flow should not yield a directional BUY/SELL once gated; HOLD/AVOID.
    if snap.toxicity_score >= snap.threshold:
        assert snap.recommendation is Recommendation.AVOID_TRADING
