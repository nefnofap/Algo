"""Composite Toxicity Index (TI).

A weighted blend of all normalised toxicity components onto a 0-100 scale.
Inputs must already be normalised to ``[0, 1]``; weights are renormalised so
the output is invariant to weight magnitude.
"""

from __future__ import annotations

from collections.abc import Mapping


def composite_toxicity_index(
    components: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """Blend normalised components into a 0-100 toxicity score.

    Args:
        components: Mapping of component name -> value in ``[0, 1]``.
        weights: Mapping of component name -> non-negative weight.

    Returns:
        Toxicity Index in ``[0, 100]``.

    Raises:
        ValueError: if weights are absent or sum to zero.
    """
    total_w = 0.0
    acc = 0.0
    for name, w in weights.items():
        if w < 0.0:
            raise ValueError(f"negative weight for {name!r}")
        comp = _clip01(components.get(name, 0.0))
        acc += w * comp
        total_w += w
    if total_w <= 0.0:
        raise ValueError("weights must sum to a positive value")
    return 100.0 * acc / total_w


def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x
