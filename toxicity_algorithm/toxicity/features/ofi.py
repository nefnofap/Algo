"""Order Flow Imbalance (OFI).

Signed, volume-normalised flow pressure::

    OFI = (V_buy - V_sell) / (V_buy + V_sell)   in [-1, +1]

Positive => net aggressive buying; negative => net aggressive selling.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def order_flow_imbalance(
    buy_volume: FloatArray,
    sell_volume: FloatArray,
    window: int | None = None,
) -> float:
    """Compute OFI over the trailing ``window`` bars (or all bars).

    Args:
        buy_volume: Per-bar buy volume.
        sell_volume: Per-bar sell volume.
        window: Trailing bar count; ``None`` uses the entire history.

    Returns:
        OFI in ``[-1, +1]``; 0.0 if there is no volume.
    """
    buy_volume = np.asarray(buy_volume, dtype=np.float64)
    sell_volume = np.asarray(sell_volume, dtype=np.float64)
    if buy_volume.size == 0:
        return 0.0
    if window is not None:
        buy_volume = buy_volume[-window:]
        sell_volume = sell_volume[-window:]
    b = float(np.sum(buy_volume))
    s = float(np.sum(sell_volume))
    denom = b + s
    if denom <= 0.0:
        return 0.0
    return (b - s) / denom
