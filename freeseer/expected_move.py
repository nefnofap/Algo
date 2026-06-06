"""Expected move from the ATM straddle.

The ATM straddle price (call + put at the strike nearest spot) is the market's
own ~1-standard-deviation (~68%) expected move to that expiration. We pick the
nearest expiration at least `target_dte` days out.
"""
from __future__ import annotations

import math
import pandas as pd

import config


def expected_move(spot: float, df: pd.DataFrame,
                  target_dte: int = config.EXP_MOVE_TARGET_DTE) -> dict | None:
    """Return expected-move info for the nearest qualifying expiration.

    Returns dict {expiration, dte, move, lower, upper, move_pct} or None.
    """
    if df is None or df.empty or spot is None:
        return None

    fut = df[df["dte"] >= target_dte]
    if fut.empty:
        return None

    # nearest expiration at least target_dte out
    exp = fut.sort_values("dte")["expiration"].iloc[0]
    chain = df[df["expiration"] == exp].copy()
    if chain.empty:
        return None

    chain["dist"] = (chain["strike"] - spot).abs()
    atm_strike = chain.sort_values("dist")["strike"].iloc[0]
    dte = int(chain["dte"].iloc[0])

    def _mark(side):
        row = chain[(chain["type"] == side) & (chain["strike"] == atm_strike)]
        if row.empty:
            return None
        return row["mark"].iloc[0]

    call_mark, put_mark = _mark("CALL"), _mark("PUT")
    if not call_mark or not put_mark:
        # Fall back to IV-based estimate if marks are missing.
        iv_row = chain[chain["strike"] == atm_strike]
        if iv_row.empty:
            return None
        iv = float(iv_row["iv"].mean())
        move = spot * iv * math.sqrt(max(dte, 1) / 365.0)
    else:
        move = float(call_mark + put_mark)

    return {
        "expiration": exp,
        "dte": dte,
        "atm_strike": float(atm_strike),
        "move": move,
        "lower": spot - move,
        "upper": spot + move,
        "move_pct": move / spot * 100.0 if spot else None,
    }
