"""Tests for structural PIN estimation."""

from __future__ import annotations

import numpy as np
import pytest

from toxicity.exceptions import InsufficientDataError
from toxicity.features.pin import estimate_pin


def test_pin_insufficient_data_raises() -> None:
    with pytest.raises(InsufficientDataError):
        estimate_pin(np.array([1, 2]), np.array([1, 2]))


def test_pin_in_unit_interval() -> None:
    rng = np.random.default_rng(0)
    buys = rng.poisson(20, 60)
    sells = rng.poisson(20, 60)
    result = estimate_pin(buys, sells, max_iter=300)
    assert 0.0 <= result.pin <= 1.0
    assert result.alpha >= 0.0 and result.mu >= 0.0


def test_pin_determinism() -> None:
    rng = np.random.default_rng(5)
    buys = rng.poisson(15, 50)
    sells = rng.poisson(15, 50)
    r1 = estimate_pin(buys, sells, max_iter=200, seed=7)
    r2 = estimate_pin(buys, sells, max_iter=200, seed=7)
    assert r1.pin == pytest.approx(r2.pin, abs=1e-9)


def test_pin_higher_for_informed_flow() -> None:
    # Symmetric uninformed days vs strongly directional (informed) days.
    rng = np.random.default_rng(11)
    uninformed_b = rng.poisson(30, 40)
    uninformed_s = rng.poisson(30, 40)
    # Informed: alternating large one-sided imbalances.
    informed_b = np.array([60, 5] * 20)
    informed_s = np.array([5, 60] * 20)
    pin_uninf = estimate_pin(uninformed_b, uninformed_s, max_iter=300).pin
    pin_inf = estimate_pin(informed_b, informed_s, max_iter=300).pin
    assert pin_inf > pin_uninf
