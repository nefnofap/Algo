"""Session VWAP and a simple regime classifier.

Computes the volume-weighted average price and volume-weighted standard-deviation
bands for the session, then classifies price location as a z-score off VWAP.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vwap_regime(bars: pd.DataFrame) -> dict:
    """Classify the latest price relative to session VWAP and its bands."""
    if bars is None or bars.empty or "close" not in bars.columns:
        return {"ok": False, "regime": "no-data"}

    tp = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    vol = bars["volume"].replace(0, np.nan)
    cum_v = vol.cumsum()
    vwap = (tp * vol).cumsum() / cum_v

    dev = tp - vwap
    var = (dev**2 * vol).cumsum() / cum_v
    sd = np.sqrt(var)

    last = float(bars["close"].iloc[-1])
    vw = float(vwap.iloc[-1])
    s = float(sd.iloc[-1]) if not np.isnan(sd.iloc[-1]) else 0.0
    z = (last - vw) / s if s else 0.0

    if z > 2:
        regime = "extended above VWAP (trend-up, stretched)"
    elif z > 0.5:
        regime = "above VWAP (trend-up)"
    elif z < -2:
        regime = "extended below VWAP (trend-down, stretched)"
    elif z < -0.5:
        regime = "below VWAP (trend-down)"
    else:
        regime = "pinned / mean-reverting at VWAP"

    return {
        "ok": True,
        "regime": regime,
        "vwap": vw,
        "last": last,
        "z": z,
        "upper_1sd": vw + s,
        "lower_1sd": vw - s,
    }
