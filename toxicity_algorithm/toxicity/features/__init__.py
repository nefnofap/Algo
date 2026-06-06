"""Deterministic order-flow feature calculations.

Every function in this package is pure and side-effect free: identical inputs
yield bit-identical outputs, which is what makes the whole stack reproducible
and unit-testable. NumPy is the only dependency.
"""

from __future__ import annotations

from toxicity.features.bvc import classify_volume, normal_cdf
from toxicity.features.composite import composite_toxicity_index
from toxicity.features.cvd import cumulative_volume_delta, cvd_divergence
from toxicity.features.fti import flow_toxicity_index
from toxicity.features.funding import funding_zscore
from toxicity.features.large_order import large_order_probability
from toxicity.features.liquidation import liquidation_cascade_risk
from toxicity.features.ofi import order_flow_imbalance
from toxicity.features.pin import estimate_pin
from toxicity.features.vpin import vpin, vpin_zscore

__all__ = [
    "classify_volume",
    "normal_cdf",
    "vpin",
    "vpin_zscore",
    "order_flow_imbalance",
    "flow_toxicity_index",
    "estimate_pin",
    "cumulative_volume_delta",
    "cvd_divergence",
    "funding_zscore",
    "liquidation_cascade_risk",
    "large_order_probability",
    "composite_toxicity_index",
]
