"""Flow Toxicity Index (FTI).

A convex blend of three normalised toxicity signals on a 0-100 scale::

    FTI = 100 * (alpha*VPIN_n + beta*spread_n + gamma*|OFI|) / (alpha+beta+gamma)

All three inputs are expected pre-normalised to ``[0, 1]``. Weights are
renormalised so the output is scale-invariant to the chosen weight magnitudes.
"""

from __future__ import annotations


def flow_toxicity_index(
    vpin_norm: float,
    spread_norm: float,
    ofi_abs: float,
    alpha: float = 0.4,
    beta: float = 0.3,
    gamma: float = 0.3,
) -> float:
    """Compute the Flow Toxicity Index.

    Args:
        vpin_norm: VPIN normalised to ``[0, 1]``.
        spread_norm: Relative spread normalised to ``[0, 1]``.
        ofi_abs: Absolute OFI in ``[0, 1]``.
        alpha: VPIN weight.
        beta: Spread weight.
        gamma: OFI weight.

    Returns:
        FTI in ``[0, 100]``.
    """
    weight_sum = alpha + beta + gamma
    if weight_sum <= 0.0:
        raise ValueError("FTI weights must sum to a positive value")
    v = _clip01(vpin_norm)
    sp = _clip01(spread_norm)
    o = _clip01(ofi_abs)
    blended = (alpha * v + beta * sp + gamma * o) / weight_sum
    return 100.0 * blended


def _clip01(x: float) -> float:
    """Clamp a scalar to ``[0, 1]``."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
