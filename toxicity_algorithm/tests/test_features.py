"""Tests for OFI, FTI, CVD, funding, liquidation, large-order, composite."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.features.composite import composite_toxicity_index
from toxicity.features.cvd import cumulative_volume_delta, cvd_divergence
from toxicity.features.fti import flow_toxicity_index
from toxicity.features.funding import funding_zscore
from toxicity.features.large_order import large_order_probability
from toxicity.features.liquidation import cascade_proxy, liquidation_cascade_risk
from toxicity.features.ofi import order_flow_imbalance


# --- OFI --------------------------------------------------------------------
def test_ofi_bounds_and_sign() -> None:
    assert order_flow_imbalance(np.array([10.0]), np.array([0.0])) == pytest.approx(1.0)
    assert order_flow_imbalance(np.array([0.0]), np.array([10.0])) == pytest.approx(-1.0)
    assert order_flow_imbalance(np.array([5.0]), np.array([5.0])) == pytest.approx(0.0)


def test_ofi_empty_is_zero() -> None:
    assert order_flow_imbalance(np.array([]), np.array([])) == 0.0


# --- FTI --------------------------------------------------------------------
def test_fti_range_and_clipping() -> None:
    assert flow_toxicity_index(1.0, 1.0, 1.0) == pytest.approx(100.0)
    assert flow_toxicity_index(0.0, 0.0, 0.0) == pytest.approx(0.0)
    # Out-of-range inputs are clipped, not extrapolated.
    assert flow_toxicity_index(5.0, -2.0, 0.5) <= 100.0


def test_fti_weight_invariance() -> None:
    a = flow_toxicity_index(0.5, 0.5, 0.5, alpha=0.4, beta=0.3, gamma=0.3)
    b = flow_toxicity_index(0.5, 0.5, 0.5, alpha=4.0, beta=3.0, gamma=3.0)
    assert a == pytest.approx(b)


# --- CVD --------------------------------------------------------------------
def test_cvd_cumulative() -> None:
    buy = np.array([1.0, 2.0, 3.0])
    sell = np.array([0.0, 1.0, 1.0])
    cvd = cumulative_volume_delta(buy, sell)
    assert np.allclose(cvd, [1.0, 2.0, 4.0])


def test_cvd_divergence_zero_when_aligned() -> None:
    prices = np.linspace(100, 110, 300)
    cvd = np.linspace(0, 50, 300)  # both rising -> aligned
    mag, flag = cvd_divergence(cvd, prices, lookback=20, sigma_window=100, k_sigma=2.0)
    assert mag == 0.0 and flag is False


def test_cvd_divergence_detects_opposition() -> None:
    n = 300
    prices = np.linspace(110, 100, n)  # falling price
    cvd = np.cumsum(np.concatenate([np.full(n - 20, 0.1), np.full(20, 5.0)]))  # surging
    mag, flag = cvd_divergence(cvd, prices, lookback=20, sigma_window=100, k_sigma=1.0)
    assert mag > 0.0


# --- funding ----------------------------------------------------------------
def test_funding_zscore_constant_zero() -> None:
    assert funding_zscore(np.full(50, 0.01), window=20) == 0.0


def test_funding_zscore_spike_positive() -> None:
    rates = np.concatenate([np.full(20, 0.01), [0.10]])
    assert funding_zscore(rates, window=21) > 2.0


# --- liquidation ------------------------------------------------------------
def test_liquidation_direct_bounds() -> None:
    assert liquidation_cascade_risk(10.0, 1000.0, 3.0) == pytest.approx(10 / 3000)
    assert liquidation_cascade_risk(1e9, 1000.0, 3.0) == 1.0
    assert liquidation_cascade_risk(10.0, 0.0, 3.0) == 0.0


def test_cascade_proxy_calm_is_low() -> None:
    rng = np.random.default_rng(3)
    closes = 100 + np.cumsum(rng.normal(0, 0.01, 200))
    highs = closes + 0.05
    lows = closes - 0.05
    vols = np.full(200, 5.0)
    assert cascade_proxy(highs, lows, closes, vols, 100, 2.0) < 0.3


# --- large order ------------------------------------------------------------
def test_large_order_probability() -> None:
    sizes = np.concatenate([np.full(90, 1.0), np.full(10, 100.0)])
    p = large_order_probability(sizes, window=100, size_multiple=5.0)
    assert p == pytest.approx(0.10, abs=1e-9)


# --- composite --------------------------------------------------------------
def test_composite_bounds() -> None:
    comps = {"a": 1.0, "b": 1.0}
    weights = {"a": 1.0, "b": 1.0}
    assert composite_toxicity_index(comps, weights) == pytest.approx(100.0)
    assert composite_toxicity_index({"a": 0.0}, {"a": 1.0}) == 0.0


def test_composite_zero_weights_raise() -> None:
    with pytest.raises(ValueError):
        composite_toxicity_index({"a": 0.5}, {"a": 0.0})


def test_composite_clips_components() -> None:
    # Component > 1 must be clipped so score stays <= 100.
    assert composite_toxicity_index({"a": 5.0}, {"a": 1.0}) == pytest.approx(100.0)
