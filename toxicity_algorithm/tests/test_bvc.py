"""Tests for bulk volume classification."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.features.bvc import classify_volume, normal_cdf


def test_normal_cdf_known_points() -> None:
    assert normal_cdf(0.0) == pytest.approx(0.5, abs=1e-6)
    assert float(normal_cdf(1.96)) == pytest.approx(0.975, abs=1e-3)
    assert float(normal_cdf(-1.96)) == pytest.approx(0.025, abs=1e-3)


def test_normal_cdf_monotonic_and_bounded() -> None:
    xs = np.linspace(-5, 5, 101)
    ys = normal_cdf(xs)
    assert np.all(ys >= 0.0) and np.all(ys <= 1.0)
    assert np.all(np.diff(ys) >= -1e-12)  # non-decreasing


def test_classify_volume_conserves_total() -> None:
    rng = np.random.default_rng(0)
    prices = np.cumsum(rng.normal(0, 1, 200)) + 100
    volumes = rng.uniform(1, 10, 200)
    buy, sell = classify_volume(prices, volumes, sigma_window=20)
    assert np.allclose(buy + sell, volumes)
    assert np.all(buy >= 0) and np.all(sell >= 0)


def test_classify_volume_rising_prices_skew_buy() -> None:
    # A noisy but persistent uptrend: dP has positive mean AND non-zero variance,
    # so BVC can classify (a perfectly linear ramp has zero variance and is
    # intentionally treated as balanced).
    rng = np.random.default_rng(7)
    prices = np.cumsum(np.abs(rng.normal(2.0, 0.5, 100))) + 100.0  # strictly up, noisy
    volumes = np.ones(100)
    buy, sell = classify_volume(prices, volumes, sigma_window=10)
    # Steady rise => buy fraction should dominate after warm-up.
    assert buy[20:].sum() > sell[20:].sum()


def test_classify_volume_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        classify_volume(np.ones(5), np.ones(6), sigma_window=3)
