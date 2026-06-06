"""Funding-rate z-score.

A crowded perpetual shows a persistently extreme funding rate. We standardise
the latest funding observation against a trailing window::

    z = (rate - mean) / stdev

Large |z| flags a crowded, mean-reversion-prone position.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def funding_zscore(rates: FloatArray, window: int) -> float:
    """Z-score of the latest funding rate over a trailing window.

    Args:
        rates: Historical funding rates (most recent last).
        window: Trailing window length.

    Returns:
        Z-score; 0.0 if data is insufficient or variance is degenerate.
    """
    rates = np.asarray(rates, dtype=np.float64)
    if rates.size < 2:
        return 0.0
    window = min(window, rates.size)
    tail = rates[-window:]
    mu = float(np.mean(tail))
    sigma = float(np.std(tail))
    # Scale-aware degeneracy guard: float round-off makes std of identical
    # values ~1e-18 rather than exactly 0, so compare against a relative epsilon.
    if sigma <= 1e-12 * (abs(mu) + 1.0):
        return 0.0
    return (float(rates[-1]) - mu) / sigma
