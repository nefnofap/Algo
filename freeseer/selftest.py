"""Offline self-test: validates the analytics on synthetic data.

This does NOT hit the network, so it verifies the math/wiring even when markets
are closed or yfinance is unavailable. Run: python selftest.py
"""
import numpy as np
import pandas as pd

import greeks
import gex
import expected_move
import vwap_regime


def synthetic_chain(spot=500.0):
    strikes = np.arange(spot * 0.9, spot * 1.1, 5.0)
    rows = []
    for k in strikes:
        # Index options carry heavier put OI (hedging skew); make the book
        # asymmetric so net GEX and the gamma flip are meaningful.
        base = max(100, 5000 - abs(k - spot) * 8)
        for typ in ("CALL", "PUT"):
            oi = base * (1.6 if typ == "PUT" else 1.0)
            rows.append({
                "type": typ,
                "expiration": "2025-01-17",
                "dte": 7,
                "strike": float(k),
                "iv": 0.18 + abs(k - spot) / spot * 0.4,  # smile
                "oi": int(oi),
                "volume": 100,
                "bid": 1.0,
                "ask": 1.2,
                "mark": 1.1,
            })
    return spot, pd.DataFrame(rows)


def main():
    spot, chain = synthetic_chain()

    # greeks
    g = greeks.bs_gamma(spot, 500.0, 7, 0.2)
    assert g > 0, "ATM gamma should be positive"
    print(f"[ok] bs_gamma ATM = {float(g):.5f}")

    # gex
    res = gex.compute_gex(spot, chain)
    assert res["ok"], "gex failed"
    print(f"[ok] net GEX = {res['net_gex']/1e9:+.3f} $Bn/1%  regime={res['regime']}")
    print(f"[ok] gamma flip = {res['flip_level']}  call_wall={res['call_wall']} put_wall={res['put_wall']}")
    print(f"[ok] top walls:\n{res['walls']}")

    # expected move
    em = expected_move.expected_move(spot, chain)
    assert em and em["move"] > 0
    print(f"[ok] expected move = +/-{em['move']:.2f} ({em['move_pct']:.2f}%) [{em['lower']:.1f}-{em['upper']:.1f}]")

    # vwap
    idx = pd.date_range("2025-01-10 09:30", periods=60, freq="1min")
    bars = pd.DataFrame({
        "datetime": idx,
        "open": np.linspace(500, 503, 60),
        "high": np.linspace(500.5, 503.5, 60),
        "low": np.linspace(499.5, 502.5, 60),
        "close": np.linspace(500, 503, 60),
        "volume": np.random.randint(1000, 5000, 60),
    })
    vw = vwap_regime.vwap_regime(bars)
    assert vw["ok"]
    print(f"[ok] vwap regime = {vw['regime']}  (z={vw['z']:+.2f}, vwap={vw['vwap']:.2f})")

    print("\nALL SELF-TESTS PASSED")


if __name__ == "__main__":
    main()
