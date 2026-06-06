"""Black-Scholes gamma from implied volatility.

yfinance gives us IV per contract but not greeks, so we compute gamma here.
Gamma is the same for calls and puts, so a single flag-agnostic helper is enough.
We use a vectorized closed-form rather than py_vollib's per-row API for speed,
but keep py_vollib available as a reference/fallback.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def bs_gamma(spot, strike, dte_days, iv, rate=0.05):
    """Vectorized Black-Scholes gamma.

    Args may be scalars or numpy arrays (broadcast together).
    Returns gamma per 1.0 move in the underlying (per share).
    """
    spot = np.asarray(spot, dtype=float)
    strike = np.asarray(strike, dtype=float)
    t = np.asarray(dte_days, dtype=float) / 365.0
    iv = np.asarray(iv, dtype=float)

    # Guard against degenerate inputs (expiry today, zero vol) -> gamma 0.
    safe = (t > 0) & (iv > 0) & (spot > 0) & (strike > 0)
    t_s = np.where(safe, t, 1.0)
    iv_s = np.where(safe, iv, 1.0)

    d1 = (np.log(spot / strike) + (rate + 0.5 * iv_s**2) * t_s) / (iv_s * np.sqrt(t_s))
    gamma = norm.pdf(d1) / (spot * iv_s * np.sqrt(t_s))
    return np.where(safe, gamma, 0.0)
