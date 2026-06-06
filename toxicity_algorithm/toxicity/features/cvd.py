"""Cumulative Volume Delta (CVD) and price/flow divergence.

CVD is the running sum of signed volume (buy - sell). A *divergence* occurs
when CVD and price move in opposite directions over a lookback window; its
magnitude is standardised by the rolling stdev of CVD changes so the threshold
is comparable across regimes.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def cumulative_volume_delta(
    buy_volume: FloatArray,
    sell_volume: FloatArray,
) -> FloatArray:
    """Return the running CVD series."""
    buy_volume = np.asarray(buy_volume, dtype=np.float64)
    sell_volume = np.asarray(sell_volume, dtype=np.float64)
    return np.cumsum(buy_volume - sell_volume)


def cvd_divergence(
    cvd: FloatArray,
    prices: FloatArray,
    lookback: int,
    sigma_window: int,
    k_sigma: float,
) -> tuple[float, bool]:
    """Detect price/CVD divergence and return its standardised magnitude.

    Args:
        cvd: CVD series.
        prices: Aligned close prices.
        lookback: Bars over which to measure the directional change.
        sigma_window: Window for the stdev of CVD changes.
        k_sigma: Threshold multiple of sigma for flagging divergence.

    Returns:
        ``(magnitude_in_sigmas, is_divergent)``. ``magnitude`` is 0 when CVD
        and price agree in direction.
    """
    cvd = np.asarray(cvd, dtype=np.float64)
    prices = np.asarray(prices, dtype=np.float64)
    n = min(cvd.size, prices.size)
    if n <= lookback:
        return 0.0, False

    d_cvd = cvd[-1] - cvd[-1 - lookback]
    d_price = prices[-1] - prices[-1 - lookback]

    # Same-direction (or flat) => no divergence.
    if np.sign(d_cvd) == np.sign(d_price):
        return 0.0, False

    changes = np.diff(cvd[-(sigma_window + lookback):][::lookback])
    sigma = float(np.std(changes)) if changes.size >= 2 else 0.0
    if sigma <= 0.0:
        return 0.0, False

    magnitude = abs(d_cvd) / sigma
    return float(magnitude), bool(magnitude > k_sigma)
