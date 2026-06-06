"""Data layer (free, ~15-min delayed) backed by yfinance.

yfinance does NOT return option greeks, but it does return impliedVolatility
per contract. We normalize the chain into a tidy DataFrame; greeks.py computes
gamma from that IV. Swap this module for a broker feed later to go real-time
without touching anything downstream.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import yfinance as yf

import config


def _to_int(x) -> int:
    """Coerce possibly-NaN/None values to a clean int (yfinance returns NaN OI)."""
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return 0
        return int(x)
    except (ValueError, TypeError):
        return 0


def _to_float(x):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return float(x)
    except (ValueError, TypeError):
        return None


def get_quote(ticker: str) -> dict:
    """Last price + daily % change for an index/vol ticker (e.g. ^VIX, DX-Y.NYB)."""
    tk = yf.Ticker(ticker)
    last = None
    prev = None
    try:
        fi = tk.fast_info
        last = fi.get("last_price") or fi.get("lastPrice")
        prev = fi.get("previous_close") or fi.get("previousClose")
    except Exception:
        pass
    if last is None:
        hist = tk.history(period="2d", interval="1d")
        if not hist.empty:
            last = float(hist["Close"].iloc[-1])
            if len(hist) > 1:
                prev = float(hist["Close"].iloc[-2])
    pct = ((last - prev) / prev * 100.0) if (last and prev) else None
    return {"ticker": ticker, "last": last, "change_pct": pct}


def get_spot(ticker: str) -> float | None:
    """Best-effort spot price for an underlying."""
    tk = yf.Ticker(ticker)
    try:
        p = tk.fast_info.get("last_price")
        if p:
            return float(p)
    except Exception:
        pass
    hist = tk.history(period="1d", interval="1m")
    if not hist.empty:
        return float(hist["Close"].iloc[-1])
    hist = tk.history(period="5d", interval="1d")
    return float(hist["Close"].iloc[-1]) if not hist.empty else None


def _dte(expiration: str) -> int:
    exp = dt.datetime.strptime(expiration, "%Y-%m-%d").date()
    return max((exp - dt.date.today()).days, 0)


def get_option_chain(ticker: str, dte_max: int = config.GEX_DTE_MAX,
                     strike_window: float = config.GEX_STRIKE_WINDOW) -> tuple[float, pd.DataFrame]:
    """Return (spot, normalized chain DataFrame).

    Columns: type, expiration, dte, strike, iv, oi, volume, bid, ask, mark.
    Filters to expirations within dte_max and strikes within +/-strike_window of spot.
    """
    tk = yf.Ticker(ticker)
    spot = get_spot(ticker)
    if spot is None:
        return None, pd.DataFrame()

    lo, hi = spot * (1 - strike_window), spot * (1 + strike_window)
    expirations = list(tk.options or [])
    rows: list[dict] = []

    for exp in expirations:
        d = _dte(exp)
        if d > dte_max:
            continue
        try:
            oc = tk.option_chain(exp)
        except Exception:
            continue
        for side_df, putcall in [(oc.calls, "CALL"), (oc.puts, "PUT")]:
            if side_df is None or side_df.empty:
                continue
            sub = side_df[(side_df["strike"] >= lo) & (side_df["strike"] <= hi)]
            for r in sub.itertuples(index=False):
                mark = None
                bid, ask = _to_float(getattr(r, "bid", None)), _to_float(getattr(r, "ask", None))
                if bid and ask:
                    mark = (bid + ask) / 2.0
                elif _to_float(getattr(r, "lastPrice", None)):
                    mark = _to_float(r.lastPrice)
                rows.append({
                    "type": putcall,
                    "expiration": exp,
                    "dte": d,
                    "strike": float(r.strike),
                    "iv": _to_float(getattr(r, "impliedVolatility", 0.0)) or 0.0,
                    "oi": _to_int(getattr(r, "openInterest", 0)),
                    "volume": _to_int(getattr(r, "volume", 0)),
                    "bid": bid,
                    "ask": ask,
                    "mark": mark,
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        # Drop obviously bad IVs (yfinance occasionally returns 0 or absurd values)
        df = df[(df["iv"] > 0.005) & (df["iv"] < 5.0)].reset_index(drop=True)
    return spot, df


def get_intraday_minute(ticker: str) -> pd.DataFrame:
    """1-minute bars for the current/most recent session (for VWAP)."""
    tk = yf.Ticker(ticker)
    df = tk.history(period="1d", interval="1m")
    if df.empty:
        return df
    df = df.rename(columns=str.lower).reset_index()
    keep = [c for c in ["datetime", "open", "high", "low", "close", "volume"] if c in df.columns]
    # yfinance names the index column 'Datetime' -> lowercased to 'datetime'
    if "datetime" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "datetime"})
        keep = ["datetime"] + [c for c in keep if c != "datetime"]
    return df[keep]
