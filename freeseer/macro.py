"""Macro snapshot from FRED (free API key) with a graceful no-key fallback.

Pulls a few high-signal series: overnight funding (SOFR), high-yield credit
spread (stress gauge), and the 10y-2y curve slope. If no FRED key is set, the
snapshot is skipped rather than failing the whole brief.
"""
from __future__ import annotations

import config

SERIES = {
    "SOFR": "SOFR",            # secured overnight funding rate
    "HY_OAS": "BAMLH0A0HYM2",  # ICE BofA US High Yield option-adjusted spread
    "T10Y2Y": "T10Y2Y",        # 10y minus 2y treasury slope
}


def macro_snapshot() -> dict:
    if not config.FRED_API_KEY:
        return {"ok": False, "reason": "no FRED_API_KEY set"}
    try:
        from fredapi import Fred
    except Exception as e:
        return {"ok": False, "reason": f"fredapi not installed: {e}"}

    fred = Fred(api_key=config.FRED_API_KEY)

    def latest(series_id):
        try:
            s = fred.get_series(series_id).dropna()
            return float(s.iloc[-1]) if not s.empty else None
        except Exception:
            return None

    vals = {name: latest(sid) for name, sid in SERIES.items()}
    hy = vals.get("HY_OAS")
    stress = "elevated" if (hy is not None and hy > 4.0) else "contained"
    curve = vals.get("T10Y2Y")
    curve_state = None
    if curve is not None:
        curve_state = "inverted" if curve < 0 else "normal"

    return {
        "ok": True,
        "SOFR": vals.get("SOFR"),
        "HY_OAS": hy,
        "T10Y2Y": curve,
        "credit_stress": stress,
        "curve_state": curve_state,
    }
