"""Liquidation-cascade risk.

When real liquidation prints are available we measure how concentrated forced
flow is relative to open interest. When they are not (e.g. a venue without a
liquidation feed) we fall back to the same range x volume x leverage-stretch
proxy used in the Pine layer, so both layers agree on the signal's shape.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def liquidation_cascade_risk(
    liquidation_volume: float,
    open_interest: float,
    avg_leverage: float,
) -> float:
    """Direct cascade probability from a real liquidation feed.

    Args:
        liquidation_volume: Notional liquidated in the window.
        open_interest: Total open interest.
        avg_leverage: Average position leverage.

    Returns:
        Cascade risk in ``[0, 1]``.
    """
    denom = open_interest * max(avg_leverage, 1.0)
    if denom <= 0.0:
        return 0.0
    raw = liquidation_volume / denom
    return float(min(1.0, max(0.0, raw)))


def cascade_proxy(
    highs: FloatArray,
    lows: FloatArray,
    closes: FloatArray,
    volumes: FloatArray,
    window: int,
    stretch_atr_mult: float,
) -> float:
    """Proxy cascade risk from OHLCV when no liquidation feed exists.

    Computes the product of (clipped) range-z, volume-z, and EMA-stretch
    excess, then squashes via ``x / (1 + x)`` into ``[0, 1)``.
    """
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    closes = np.asarray(closes, dtype=np.float64)
    volumes = np.asarray(volumes, dtype=np.float64)
    n = closes.size
    if n < window or window < 2:
        return 0.0

    rng = highs - lows
    rng_w = rng[-window:]
    vol_w = volumes[-window:]
    range_z = _z_last(rng_w)
    vol_z = _z_last(vol_w)

    atr = float(np.mean(rng_w))
    ema = _ema(closes, window)[-1]
    stretch = abs(closes[-1] - ema) / atr if atr > 0 else 0.0

    raw = max(range_z, 0.0) * max(vol_z, 0.0) * max(stretch - stretch_atr_mult, 0.0)
    return float(raw / (1.0 + raw))


def _z_last(arr: FloatArray) -> float:
    sigma = float(np.std(arr))
    if sigma <= 0.0:
        return 0.0
    return (float(arr[-1]) - float(np.mean(arr))) / sigma


def _ema(values: FloatArray, span: int) -> FloatArray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, values.size):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out
