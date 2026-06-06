"""PIN — Probability of Informed Trading (Easley et al. structural model).

The EHO model treats each trading day as one of three states:
  * no news       (prob 1 - alpha): buys ~ Poisson(eps_b), sells ~ Poisson(eps_s)
  * bad news       (prob alpha*delta): sells get an extra Poisson(mu) of informed
  * good news      (prob alpha*(1-delta)): buys get an extra Poisson(mu)

PIN is the fraction of order flow that is information-based::

    PIN = alpha*mu / (alpha*mu + eps_b + eps_s)

We estimate (alpha, delta, mu, eps_b, eps_s) by maximum likelihood. Pine could
only approximate this with a steady-state ratio; here we run the real MLE using
the Lin & Ke (2011) log-factorisation for numerical stability, optimised with a
deterministic coordinate-free Nelder-Mead (seeded, no RNG in the objective).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from toxicity.exceptions import InsufficientDataError

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class PINResult:
    """Estimated EHO parameters and the resulting PIN."""

    pin: float
    alpha: float
    delta: float
    mu: float
    eps_b: float
    eps_s: float
    converged: bool
    iterations: int


def _day_loglik(
    buys: IntArray,
    sells: IntArray,
    alpha: float,
    delta: float,
    mu: float,
    eps_b: float,
    eps_s: float,
) -> float:
    """Log-likelihood using the Lin-Ke factorisation (overflow-safe)."""
    eps_b = max(eps_b, 1e-10)
    eps_s = max(eps_s, 1e-10)
    mu = max(mu, 1e-10)
    b = buys.astype(np.float64)
    s = sells.astype(np.float64)

    # e1: no-news, e2: good-news (buy intensity raised), e3: bad-news.
    log_e_no = -eps_b - eps_s
    log_e_good = -mu - eps_b - eps_s + b * np.log1p(mu / eps_b)
    log_e_bad = -mu - eps_b - eps_s + s * np.log1p(mu / eps_s)

    log_w = np.array(
        [np.log(1.0 - alpha), np.log(alpha * (1.0 - delta)), np.log(alpha * delta)]
    )
    stack = np.vstack([
        log_w[0] + log_e_no,
        log_w[1] + log_e_good,
        log_w[2] + log_e_bad,
    ])
    m = np.max(stack, axis=0)
    mixture = m + np.log(np.sum(np.exp(stack - m), axis=0))
    const = b * np.log(eps_b) - _log_factorial(b) + s * np.log(eps_s) - _log_factorial(s)
    return float(np.sum(mixture + const))


def _log_factorial(  # pragma: no cover - scipy
    x: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Vectorised log(x!) via the gamma function."""
    from scipy.special import gammaln

    return np.asarray(gammaln(x + 1.0), dtype=np.float64)


def _log_factorial_fallback(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Stirling-free exact log-factorial when SciPy is unavailable."""
    out = np.zeros_like(x)
    for i, v in enumerate(x):
        n = int(round(v))
        out[i] = float(np.sum(np.log(np.arange(1, n + 1)))) if n > 1 else 0.0
    return out


def estimate_pin(
    buys: IntArray,
    sells: IntArray,
    max_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 7,
) -> PINResult:
    """Estimate PIN by maximum likelihood over daily buy/sell counts.

    Args:
        buys: Per-period informed-eligible buy counts (integers).
        sells: Per-period sell counts (integers).
        max_iter: Maximum Nelder-Mead iterations.
        tol: Convergence tolerance on the simplex spread.
        seed: Unused by the objective (kept for API determinism contract).

    Returns:
        A :class:`PINResult`.

    Raises:
        InsufficientDataError: if fewer than 5 periods are supplied.
    """
    buys = np.asarray(buys, dtype=np.int64)
    sells = np.asarray(sells, dtype=np.int64)
    if buys.shape != sells.shape:
        raise ValueError("buys and sells must share shape")
    if buys.size < 5:
        raise InsufficientDataError("PIN needs >= 5 periods")

    # Patch the log-factorial implementation depending on SciPy availability.
    global _log_factorial
    try:
        import scipy.special  # noqa: F401
    except ImportError:
        _log_factorial = _log_factorial_fallback

    mean_b = float(np.mean(buys))
    mean_s = float(np.mean(sells))
    abs_diff = float(np.mean(np.abs(buys - sells)))

    # Method-of-moments warm start.
    x0 = np.array([
        0.5,                       # alpha
        0.5,                       # delta
        max(abs_diff, 1.0),        # mu
        max(mean_b - abs_diff / 2, 1.0),  # eps_b
        max(mean_s - abs_diff / 2, 1.0),  # eps_s
    ])

    def neg_ll(theta: npt.NDArray[np.float64]) -> float:
        alpha = _sigmoid(theta[0])
        delta = _sigmoid(theta[1])
        mu = _softplus(theta[2])
        eps_b = _softplus(theta[3])
        eps_s = _softplus(theta[4])
        try:
            return -_day_loglik(buys, sells, alpha, delta, mu, eps_b, eps_s)
        except (ValueError, FloatingPointError):
            return np.inf

    # Transform the warm start into unconstrained space.
    z0 = np.array([
        _logit(x0[0]), _logit(x0[1]),
        _inv_softplus(x0[2]), _inv_softplus(x0[3]), _inv_softplus(x0[4]),
    ])
    z_opt, iters, converged = _nelder_mead(neg_ll, z0, max_iter=max_iter, tol=tol)

    alpha = _sigmoid(z_opt[0])
    delta = _sigmoid(z_opt[1])
    mu = _softplus(z_opt[2])
    eps_b = _softplus(z_opt[3])
    eps_s = _softplus(z_opt[4])
    denom = alpha * mu + eps_b + eps_s
    pin = (alpha * mu) / denom if denom > 0 else 0.0
    return PINResult(
        pin=float(pin),
        alpha=float(alpha),
        delta=float(delta),
        mu=float(mu),
        eps_b=float(eps_b),
        eps_s=float(eps_s),
        converged=converged,
        iterations=iters,
    )


# --- link functions ---------------------------------------------------------
def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def _softplus(x: float) -> float:
    return float(np.log1p(np.exp(-np.abs(x))) + max(x, 0.0))


def _inv_softplus(y: float) -> float:
    y = max(y, 1e-6)
    return float(np.log(np.expm1(y))) if y < 30 else y


def _nelder_mead(
    fn: Callable[[npt.NDArray[np.float64]], float],
    x0: npt.NDArray[np.float64],
    max_iter: int,
    tol: float,
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Deterministic Nelder-Mead simplex minimiser (no RNG).

    A compact, dependency-free implementation so PIN estimation works without
    SciPy's optimiser. Standard reflection/expansion/contraction/shrink steps.
    """
    f = fn
    n = x0.size
    # Deterministic initial simplex.
    simplex = [x0.copy()]
    for i in range(n):
        pt = x0.copy()
        step = 0.05 if x0[i] == 0 else 0.05 * abs(x0[i])
        pt[i] += step + 0.00001
        simplex.append(pt)
    fvals = [f(p) for p in simplex]

    alpha_r, gamma_e, rho_c, sigma_s = 1.0, 2.0, 0.5, 0.5
    converged = False
    it = 0
    while it < max_iter:
        it += 1
        order = np.argsort(fvals)
        simplex = [simplex[i] for i in order]
        fvals = [fvals[i] for i in order]
        spread = abs(fvals[-1] - fvals[0])
        if spread < tol:
            converged = True
            break
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        xr = centroid + alpha_r * (centroid - worst)
        fr = f(xr)
        if fr < fvals[0]:
            xe = centroid + gamma_e * (xr - centroid)
            fe = f(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + rho_c * (worst - centroid)
            fc = f(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                best = simplex[0]
                for i in range(1, len(simplex)):
                    simplex[i] = best + sigma_s * (simplex[i] - best)
                    fvals[i] = f(simplex[i])
    return simplex[int(np.argmin(fvals))], it, converged
