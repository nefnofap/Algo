"""Assemble the market brief from all modules and deliver it.

Run:  python brief.py
Every section is wrapped in try/except so one failing data source never kills
the whole brief — it just notes the failure and continues.
"""
from __future__ import annotations

import datetime as dt
import traceback

import config
import data
import gex
import expected_move as em_mod
import vwap_regime as vwap_mod
import macro as macro_mod
import news_bias as news_mod


def _fmt_money_bn(x):
    return f"{x / 1e9:+,.2f} $Bn" if x is not None else "n/a"


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def build() -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = []
    L.append("=" * 56)
    L.append("  FREESEER  —  MARKET BRIEF")
    L.append(f"  {now}    (data ~15 min delayed)")
    L.append("=" * 56)

    # --- Vol / macro context ---
    vix, err = _safe(data.get_quote, config.VIX_TICKER)
    if vix and vix["last"] is not None:
        chg = f"{vix['change_pct']:+.2f}%" if vix["change_pct"] is not None else "n/a"
        L.append(f"VIX: {vix['last']:.2f}  ({chg})")
    else:
        L.append(f"VIX: n/a  ({err or 'no data'})")

    dxy, err = _safe(data.get_quote, config.DXY_TICKER)
    if dxy and dxy["last"] is not None:
        chg = f"{dxy['change_pct']:+.2f}%" if dxy["change_pct"] is not None else "n/a"
        L.append(f"DXY: {dxy['last']:.2f}  ({chg})")
    else:
        L.append(f"DXY: n/a  ({err or 'no data'})")

    macro, err = _safe(macro_mod.macro_snapshot)
    if macro and macro.get("ok"):
        L.append(
            f"Macro: SOFR {macro['SOFR']}  HY-OAS {macro['HY_OAS']}  "
            f"10y-2y {macro['T10Y2Y']} ({macro['curve_state']})  "
            f"credit stress: {macro['credit_stress']}"
        )
    else:
        reason = (macro or {}).get("reason", err)
        L.append(f"Macro: skipped ({reason})")

    # --- Per-underlying options analytics ---
    for u in config.UNDERLYINGS:
        L.append("")
        L.append(f"--- {u} ---")
        (res, err) = _safe(data.get_option_chain, u)
        if err or not res:
            L.append(f"  chain error: {err}")
            continue
        spot, chain = res
        if spot is None or chain is None or chain.empty:
            L.append("  no chain data")
            continue
        L.append(f"  spot: {spot:.2f}   (contracts: {len(chain)})")

        g, err = _safe(gex.compute_gex, spot, chain)
        if g and g.get("ok"):
            L.append(f"  Net GEX: {_fmt_money_bn(g['net_gex'])} / 1% move  ->  {g['regime']}")
            flip = g["flip_level"]
            L.append(f"  Gamma flip (zero-gamma): {flip:.2f}" if flip else "  Gamma flip: n/a")
            if g["call_wall"]:
                L.append(f"  Call wall (resistance): {g['call_wall']:.0f}")
            if g["put_wall"]:
                L.append(f"  Put wall (support):     {g['put_wall']:.0f}")
            walls = ", ".join(f"{k:.0f} ({v/1e9:+.2f}Bn)" for k, v in g["walls"].items())
            L.append(f"  Top gamma strikes: {walls}")
        else:
            L.append(f"  GEX error: {err or (g or {}).get('reason')}")

        em, err = _safe(em_mod.expected_move, spot, chain)
        if em:
            L.append(
                f"  Expected move ({em['expiration']}, {em['dte']}d): "
                f"+/-{em['move']:.2f} ({em['move_pct']:.2f}%)  "
                f"[{em['lower']:.2f} - {em['upper']:.2f}]"
            )
        else:
            L.append(f"  Expected move: n/a ({err or 'no qualifying expiry'})")

        bars, err = _safe(data.get_intraday_minute, u)
        if bars is not None:
            vw, verr = _safe(vwap_mod.vwap_regime, bars)
            if vw and vw.get("ok"):
                L.append(f"  VWAP: {vw['vwap']:.2f}  last {vw['last']:.2f}  "
                         f"(z={vw['z']:+.2f})  ->  {vw['regime']}")
            else:
                L.append(f"  VWAP: n/a ({verr or (vw or {}).get('regime')})")
        else:
            L.append(f"  VWAP: n/a ({err})")

    # --- News bias ---
    L.append("")
    nb, err = _safe(news_mod.news_bias)
    if nb and nb.get("headlines"):
        L.append(f"News bias: {nb['bias']}")
        L.append("Top headlines:")
        for h in nb["headlines"][:5]:
            L.append(f"  - {h}")
    else:
        L.append(f"News: n/a ({err or (nb or {}).get('bias')})")

    L.append("")
    L.append("=" * 56)
    return "\n".join(L)


if __name__ == "__main__":
    import deliver
    try:
        deliver.send(build())
    except Exception:
        print("FATAL: brief failed to build\n" + traceback.format_exc())
