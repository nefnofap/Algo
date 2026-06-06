"""Large-order toxicity.

Informed flow tends to concentrate in unusually large prints. We flag any
order whose size exceeds ``size_multiple`` x the rolling median, and report the
fraction of recent orders that are "large". A high fraction indicates informed
flow concentration.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def large_order_probability(
    sizes: FloatArray,
    window: int,
    size_multiple: float,
) -> float:
    """Fraction of the trailing window that qualifies as large orders.

    Args:
        sizes: Per-order sizes (most recent last).
        window: Trailing window length.
        size_multiple: Multiple of the median that defines "large".

    Returns:
        Probability in ``[0, 1]``.
    """
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.size == 0:
        return 0.0
    tail = sizes[-window:] if window < sizes.size else sizes
    median = float(np.median(tail))
    if median <= 0.0:
        return 0.0
    threshold = size_multiple * median
    large = np.count_nonzero(tail > threshold)
    return float(large) / float(tail.size)
