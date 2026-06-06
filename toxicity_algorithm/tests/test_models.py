"""Tests for adaptive threshold, anomaly detector, forecaster."""

from __future__ import annotations

import numpy as np

from toxicity.config import ThresholdConfig
from toxicity.models.adaptive_threshold import AdaptiveThreshold
from toxicity.models.anomaly import AnomalyDetector
from toxicity.models.forecaster import ToxicityForecaster


def test_adaptive_threshold_neutral_returns_base() -> None:
    at = AdaptiveThreshold(ThresholdConfig(base=75, floor=50, ceiling=95))
    assert at.compute(1.0, 1.0) == 75.0


def test_adaptive_threshold_clamped() -> None:
    at = AdaptiveThreshold(
        ThresholdConfig(base=75, floor=50, ceiling=80, volatility_weight=1.0, volume_weight=1.0)
    )
    high = at.compute(5.0, 5.0)  # would blow past ceiling
    assert high == 80.0
    low = at.compute(-5.0, -5.0)
    assert low == 50.0


def test_anomaly_detector_flags_spike() -> None:
    det = AnomalyDetector(z_threshold=3.0, min_samples=20)
    series = np.concatenate([np.full(50, 30.0), [95.0]])
    assert det.is_anomaly(series)


def test_anomaly_detector_calm_no_flag() -> None:
    det = AnomalyDetector(z_threshold=3.0, min_samples=20)
    rng = np.random.default_rng(0)
    series = 30.0 + rng.normal(0, 1.0, 100)
    assert not det.is_anomaly(series)


def test_forecaster_fallback_backend() -> None:
    fc = ToxicityForecaster(prefer_torch=False)
    assert fc.backend == "fallback"
    preds = fc.predict(np.linspace(10, 50, 60))
    assert set(preds.keys()) == {"1min", "5min", "1hr"}
    for v in preds.values():
        assert 0.0 <= v <= 100.0


def test_forecaster_trend_extrapolation() -> None:
    fc = ToxicityForecaster(prefer_torch=False)
    rising = np.linspace(20, 60, 60)
    preds = fc.predict(rising)
    # A clear uptrend should forecast >= the last observed value.
    assert preds["1min"] >= 55.0
