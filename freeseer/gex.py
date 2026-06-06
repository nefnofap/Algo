"""Dealer Gamma Exposure (GEX), gamma flip, and gamma 'walls'.

This is the core analytic that paid services (SpotGamma, SqueezeMetrics, etc.)
charge for. The math is public; the only real input is a clean chain with IV,
which we get free (delayed) from yfinance and turn into gamma in greeks.py.

CONVENTION (the standard naive dealer assumption every public GEX tool makes):
    dealers are LONG gamma from calls and SHORT gamma from puts.
    => calls contribute +gamma*OI, puts contribute -gamma*OI.
This is a MODELING ASSUMPTION, not observed dealer books. Paid services assume
the same thing. Positive net GEX => dealers buy dips / sell rips (vol-suppressing,
mean-reverting). Negative net GEX => dealers chase (vol-amplifying, trending).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from greeks import bs_gamma

CONTRACT_MULTIPLIER = 100


def _dollar_gex(gamma, oi, spot, sign):
    """$ gamma exposure for a 1% move in spot, given per-share gamma and OI."""
    return sign * gamma * oi * CONTRACT_MULTIPLIER * spot * (spot * 0.01)


def compute_gex(spot: float, df: pd.DataFrame, rate: float = config.RISK_FREE_RATE) -> dict:
    """Compute net GEX, per-strike profile, gamma walls, and the zero-gamma flip.

    Returns a dict; all $ figures are dollars of gamma per 1% underlying move.
    """
    if df is None or df.empty:
        return {"ok": False, "reason": "empty chain"}

    d = df.copy()
    d["gamma"] = bs_gamma(spot, d["strike"].values, d["dte"].values, d["iv"].values, rate)
    sign = np.where(d["type"].values == "CALL", 1.0, -1.0)
    d["gex"] = _dollar_gex(d["gamma"].values, d["oi"].values, spot, sign)

    net_gex = float(d["gex"].sum())
    by_strike = d.groupby("strike")["gex"].sum().sort_index()

    # Gamma "walls": strikes with the largest absolute exposure.
    walls = by_strike.reindex(by_strike.abs().sort_values(ascending=False).index).head(5)

    flip = estimate_gamma_flip(spot, d, rate)

    # Largest positive (call) wall above spot and negative (put) wall below = typical
    # support/resistance read.
    call_wall = by_strike[by_strike.index >= spot]
    put_wall = by_strike[by_strike.index <= spot]
    call_wall = call_wall.idxmax() if not call_wall.empty and call_wall.max() > 0 else None
    put_wall = put_wall.idxmin() if not put_wall.empty and put_wall.min() < 0 else None

    return {
        "ok": True,
        "net_gex": net_gex,
        "regime": ("positive — vol-suppressing / mean-reverting" if net_gex > 0
                   else "negative — vol-amplifying / trending"),
        "flip_level": flip,
        "by_strike": by_strike,
        "walls": walls,
        "call_wall": call_wall,
        "put_wall": put_wall,
    }


def estimate_gamma_flip(spot: float, d: pd.DataFrame, rate: float,
                        lo: float = 0.90, hi: float = 1.10, steps: int = 41):
    """Find the spot price where aggregate dealer net GEX crosses zero.

    Re-prices gamma across a grid of hypothetical spot levels (Black-Scholes,
    so it's smooth rather than strike-quantized) and interpolates the crossing.
    """
    dd = d[(d["iv"] > 0) & (d["dte"] > 0) & (d["oi"] > 0)]
    if dd.empty:
        return None

    strikes = dd["strike"].values
    dte = dd["dte"].values
    iv = dd["iv"].values
    oi = dd["oi"].values
    sign = np.where(dd["type"].values == "CALL", 1.0, -1.0)

    spots = np.linspace(spot * lo, spot * hi, steps)
    net = np.empty(steps)
    for i, s in enumerate(spots):
        g = bs_gamma(s, strikes, dte, iv, rate)
        net[i] = np.sum(_dollar_gex(g, oi, s, sign))

    crossings = np.where(np.diff(np.sign(net)))[0]
    if len(crossings) == 0:
        return None
    # Interpolate the first zero crossing for a smoother estimate.
    j = crossings[0]
    x0, x1, y0, y1 = spots[j], spots[j + 1], net[j], net[j + 1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))
