"""VPIN — Volume-Synchronized Probability of Informed Trading.

Implements the volume-bucket construction of Easley, Lopez de Prado & O'Hara
(2012). Trades are aggregated into equal-*volume* buckets (not equal-time
bars); within each bucket the order-imbalance is::

    imbalance_k = |V_buy_k - V_sell_k| / V_bucket

VPIN is the mean imbalance over the last ``num_buckets`` buckets.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from toxicity.exceptions import InsufficientDataError

FloatArray = npt.NDArray[np.float64]


def bucketize(
    buy_volume: FloatArray,
    sell_volume: FloatArray,
    bucket_volume: float,
) -> FloatArray:
    """Aggregate per-bar buy/sell volume into equal-volume bucket imbalances.

    A bar that overfills the current bucket is split across bucket boundaries
    so every bucket holds exactly ``bucket_volume`` units. This is the
    deterministic analogue of the streaming bucketiser in the Pine layer.

    Args:
        buy_volume: Per-bar estimated buy volume.
        sell_volume: Per-bar estimated sell volume.
        bucket_volume: Target volume per bucket (> 0).

    Returns:
        1-D array of per-bucket imbalance ratios in ``[0, 1]``.
    """
    if bucket_volume <= 0:
        raise ValueError("bucket_volume must be positive")
    buy_volume = np.asarray(buy_volume, dtype=np.float64)
    sell_volume = np.asarray(sell_volume, dtype=np.float64)

    imbalances: list[float] = []
    acc_buy = 0.0
    acc_sell = 0.0
    acc_vol = 0.0

    for vb, vs in zip(buy_volume, sell_volume, strict=False):
        bar_total = vb + vs
        if bar_total <= 0.0:
            continue
        bar_buy_frac = vb / bar_total
        remaining = bar_total
        while remaining > 0.0:
            space = bucket_volume - acc_vol
            fill = min(space, remaining)
            acc_buy += fill * bar_buy_frac
            acc_sell += fill * (1.0 - bar_buy_frac)
            acc_vol += fill
            remaining -= fill
            if acc_vol >= bucket_volume - 1e-9:
                imbalances.append(abs(acc_buy - acc_sell) / bucket_volume)
                acc_buy = 0.0
                acc_sell = 0.0
                acc_vol = 0.0
    return np.asarray(imbalances, dtype=np.float64)


def vpin(
    buy_volume: FloatArray,
    sell_volume: FloatArray,
    bucket_volume: float,
    num_buckets: int,
) -> float:
    """Compute the current VPIN value.

    Args:
        buy_volume: Per-bar estimated buy volume.
        sell_volume: Per-bar estimated sell volume.
        bucket_volume: Volume per bucket.
        num_buckets: Number of trailing buckets to average (>= 1).

    Returns:
        VPIN in ``[0, 1]``.

    Raises:
        InsufficientDataError: if fewer than ``num_buckets`` buckets exist.
    """
    if num_buckets < 1:
        raise ValueError("num_buckets must be >= 1")
    imb = bucketize(buy_volume, sell_volume, bucket_volume)
    if imb.size < num_buckets:
        raise InsufficientDataError(
            f"need {num_buckets} buckets, have {imb.size}"
        )
    return float(np.mean(imb[-num_buckets:]))


def vpin_series(
    buy_volume: FloatArray,
    sell_volume: FloatArray,
    bucket_volume: float,
    num_buckets: int,
) -> FloatArray:
    """Rolling VPIN over all available buckets (for z-scoring/plotting)."""
    imb = bucketize(buy_volume, sell_volume, bucket_volume)
    if imb.size < num_buckets:
        return np.asarray([], dtype=np.float64)
    kernel = np.ones(num_buckets, dtype=np.float64) / num_buckets
    return np.convolve(imb, kernel, mode="valid")


def vpin_zscore(series: FloatArray, window: int) -> float:
    """Z-score of the latest VPIN value over a trailing window.

    Returns 0.0 when variance is degenerate or data is insufficient.
    """
    series = np.asarray(series, dtype=np.float64)
    if series.size < 2:
        return 0.0
    window = min(window, series.size)
    tail = series[-window:]
    mu = float(np.mean(tail))
    sigma = float(np.std(tail))
    # Scale-aware degeneracy guard (see funding.funding_zscore for rationale).
    if sigma <= 1e-12 * (abs(mu) + 1.0):
        return 0.0
    return (float(series[-1]) - mu) / sigma
