"""Bulk Volume Classification (Easley, Lopez de Prado & O'Hara, 2012).

When a venue does not tag aggressor side, BVC estimates the *buy fraction* of
each volume bar from the standardised price change::

    buy_fraction(t) = Phi( dP(t) / sigma_dP )

where ``Phi`` is the standard-normal CDF and ``sigma_dP`` is the rolling stdev
of price changes. Sell fraction is the complement. This is the canonical input
to VPIN.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# Coefficients for the Abramowitz & Stegun 7.1.26 erf approximation.
_A1 = 0.254829592
_A2 = -0.284496736
_A3 = 1.421413741
_A4 = -1.453152027
_A5 = 1.061405429
_P = 0.3275911


def normal_cdf(x: FloatArray | float) -> FloatArray:
    """Vectorised standard-normal CDF.

    Uses the A&S 7.1.26 rational approximation of ``erf`` (max abs error
    ~1.5e-7), matching the Pine-side implementation so both layers agree.

    Args:
        x: Scalar or array of standardised values.

    Returns:
        Array of probabilities in ``[0, 1]`` with the same shape as ``x``.
    """
    arr = np.asarray(x, dtype=np.float64)
    sign = np.sign(arr)
    ax = np.abs(arr) / np.sqrt(2.0)
    t = 1.0 / (1.0 + _P * ax)
    y = 1.0 - (((((_A5 * t + _A4) * t) + _A3) * t + _A2) * t + _A1) * t * np.exp(-ax * ax)
    return np.asarray(0.5 * (1.0 + sign * y), dtype=np.float64)


def classify_volume(
    prices: FloatArray,
    volumes: FloatArray,
    sigma_window: int,
) -> tuple[FloatArray, FloatArray]:
    """Split each volume bar into estimated buy/sell components via BVC.

    Args:
        prices: Bar close prices, shape ``(n,)``.
        volumes: Bar volumes, shape ``(n,)``, non-negative.
        sigma_window: Rolling window for the price-change stdev.

    Returns:
        ``(buy_volume, sell_volume)``, each shape ``(n,)``.

    Raises:
        ValueError: if shapes mismatch or ``sigma_window`` < 2.
    """
    prices = np.asarray(prices, dtype=np.float64)
    volumes = np.asarray(volumes, dtype=np.float64)
    if prices.shape != volumes.shape:
        raise ValueError("prices and volumes must share shape")
    if sigma_window < 2:
        raise ValueError("sigma_window must be >= 2")
    if prices.ndim != 1:
        raise ValueError("prices/volumes must be 1-D")

    n = prices.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()

    dp = np.diff(prices, prepend=prices[0])  # dp[0] == 0 by construction

    # Causal rolling stdev of dp (population) using cumulative moments so the
    # value at index i uses only samples in (i - window, i].
    sigma = _rolling_std(dp, sigma_window)
    # Guard against zero/NaN variance during warm-up: treat as balanced flow.
    safe_sigma = np.where(sigma > 0.0, sigma, np.inf)
    standardized = dp / safe_sigma
    buy_fraction = normal_cdf(standardized)

    buy_volume = volumes * buy_fraction
    sell_volume = volumes - buy_volume
    return buy_volume, sell_volume


def _rolling_std(values: FloatArray, window: int) -> FloatArray:
    """Causal rolling population stdev; warm-up uses the expanding window."""
    n = values.shape[0]
    out = np.zeros(n, dtype=np.float64)
    csum = np.cumsum(values)
    csum2 = np.cumsum(values * values)
    for i in range(n):
        lo = max(0, i - window + 1)
        count = i - lo + 1
        s = csum[i] - (csum[lo - 1] if lo > 0 else 0.0)
        s2 = csum2[i] - (csum2[lo - 1] if lo > 0 else 0.0)
        mean = s / count
        var = max(0.0, s2 / count - mean * mean)
        out[i] = np.sqrt(var)
    return out
