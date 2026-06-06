"""Tests for VPIN bucketisation and z-scoring."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.exceptions import InsufficientDataError
from toxicity.features.vpin import bucketize, vpin, vpin_series, vpin_zscore


def test_bucketize_balanced_flow_low_imbalance() -> None:
    buy = np.full(100, 5.0)
    sell = np.full(100, 5.0)
    imb = bucketize(buy, sell, bucket_volume=10.0)
    assert imb.size > 0
    assert np.all(imb < 1e-9)  # perfectly balanced => zero imbalance


def test_bucketize_one_sided_flow_max_imbalance() -> None:
    buy = np.full(100, 10.0)
    sell = np.zeros(100)
    imb = bucketize(buy, sell, bucket_volume=10.0)
    assert np.allclose(imb, 1.0)


def test_bucketize_splits_large_bars() -> None:
    # One huge bar should fill multiple buckets.
    buy = np.array([100.0])
    sell = np.array([0.0])
    imb = bucketize(buy, sell, bucket_volume=10.0)
    assert imb.size == 10


def test_vpin_insufficient_buckets_raises() -> None:
    buy = np.full(5, 1.0)
    sell = np.full(5, 1.0)
    with pytest.raises(InsufficientDataError):
        vpin(buy, sell, bucket_volume=10.0, num_buckets=50)


def test_vpin_in_unit_interval() -> None:
    rng = np.random.default_rng(1)
    buy = rng.uniform(0, 10, 5000)
    sell = rng.uniform(0, 10, 5000)
    series = vpin_series(buy, sell, bucket_volume=20.0, num_buckets=50)
    assert series.size > 0
    assert np.all(series >= 0.0) and np.all(series <= 1.0)


def test_vpin_zscore_zero_on_constant() -> None:
    assert vpin_zscore(np.full(100, 0.2), window=50) == 0.0


def test_vpin_determinism() -> None:
    rng = np.random.default_rng(2)
    buy = rng.uniform(0, 10, 2000)
    sell = rng.uniform(0, 10, 2000)
    a = vpin_series(buy, sell, 20.0, 50)
    b = vpin_series(buy, sell, 20.0, 50)
    assert np.array_equal(a, b)
