"""Bivariate copula families with log-density, conditional (h) functions, fitting and sampling.

Every family exposes, for a parameter vector `p`:
    logpdf(u, v, p)   log copula density c(u, v)
    h(u, v, p)        P(U <= u | V = v) = dC(u, v)/dv
and h(v, u, p) gives P(V <= v | U = u) for these exchangeable families.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import integrate, optimize, special, stats

EPS = 1e-10


def _clip(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), EPS, 1 - EPS)


# --------------------------------------------------------------------------- Gaussian
def gauss_logpdf(u, v, p):
    r = p[0]
    x, y = stats.norm.ppf(_clip(u)), stats.norm.ppf(_clip(v))
    q = 1 - r * r
    return -0.5 * np.log(q) - (r * r * (x * x + y * y) - 2 * r * x * y) / (2 * q)


def gauss_h(u, v, p):
    r = p[0]
    x, y = stats.norm.ppf(_clip(u)), stats.norm.ppf(_clip(v))
    return stats.norm.cdf((x - r * y) / np.sqrt(1 - r * r))


# --------------------------------------------------------------------------- Student-t
def t_logpdf(u, v, p):
    r, nu = p
    x, y = stats.t.ppf(_clip(u), nu), stats.t.ppf(_clip(v), nu)
    q = 1 - r * r
    log_joint = (special.gammaln((nu + 2) / 2) - special.gammaln(nu / 2) - np.log(nu * np.pi)
                 - 0.5 * np.log(q) - (nu + 2) / 2 * np.log1p((x * x - 2 * r * x * y + y * y) / (nu * q)))
    return log_joint - stats.t.logpdf(x, nu) - stats.t.logpdf(y, nu)


def t_h(u, v, p):
    r, nu = p
    x, y = stats.t.ppf(_clip(u), nu), stats.t.ppf(_clip(v), nu)
    scale = np.sqrt((nu + y * y) * (1 - r * r) / (nu + 1))
    return stats.t.cdf((x - r * y) / scale, nu + 1)


# --------------------------------------------------------------------------- Clayton
def clayton_logpdf(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    s = u ** -th + v ** -th - 1
    return np.log1p(th) - (th + 1) * (np.log(u) + np.log(v)) - (2 + 1 / th) * np.log(s)


def clayton_h(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    s = u ** -th + v ** -th - 1
    return v ** (-th - 1) * s ** (-1 / th - 1)


# --------------------------------------------------------------------------- Gumbel
def gumbel_logpdf(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    x, y = -np.log(u), -np.log(v)
    s = x ** th + y ** th
    a = s ** (1 / th)
    return (-a - np.log(u) - np.log(v) + (th - 1) * (np.log(x) + np.log(y))
            + (-2 + 1 / th) * np.log(s) + np.log(a + th - 1))


def gumbel_h(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    x, y = -np.log(u), -np.log(v)
    a = (x ** th + y ** th) ** (1 / th)
    return np.exp(-a) * a ** (1 - th) * y ** (th - 1) / v


# --------------------------------------------------------------------------- Frank
def frank_logpdf(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    num = -th * np.expm1(-th) * np.exp(-th * (u + v))
    den = np.expm1(-th) + np.expm1(-th * u) * np.expm1(-th * v)
    return np.log(num) - 2 * np.log(np.abs(den))


def frank_h(u, v, p):
    th = p[0]
    u, v = _clip(u), _clip(v)
    num = np.exp(-th * v) * np.expm1(-th * u)
    den = np.expm1(-th) + np.expm1(-th * u) * np.expm1(-th * v)
    return num / den


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Family:
    name: str
    logpdf: Callable
    h: Callable
    bounds: tuple            # bounds of the first (dependence) parameter
    from_tau: Callable       # tau -> initial first parameter


def _frank_tau(th: float) -> float:
    if abs(th) < 1e-6:
        return 0.0
    d1 = integrate.quad(lambda t: t / np.expm1(t), 0, abs(th))[0] / abs(th)
    tau = 1 - 4 / abs(th) * (1 - d1)
    return np.sign(th) * tau


def _frank_from_tau(tau: float) -> float:
    if abs(tau) < 1e-4:
        return 1e-3
    return optimize.brentq(lambda th: _frank_tau(th) - tau, 1e-4 * np.sign(tau), 80 * np.sign(tau))


FAMILIES = {
    "gaussian": Family("gaussian", gauss_logpdf, gauss_h, (-0.99, 0.99), lambda t: np.sin(np.pi * t / 2)),
    "student_t": Family("student_t", t_logpdf, t_h, (-0.99, 0.99), lambda t: np.sin(np.pi * t / 2)),
    "clayton": Family("clayton", clayton_logpdf, clayton_h, (1e-3, 30.0), lambda t: 2 * t / (1 - t)),
    "gumbel": Family("gumbel", gumbel_logpdf, gumbel_h, (1.0001, 30.0), lambda t: 1 / (1 - t)),
    "frank": Family("frank", frank_logpdf, frank_h, (-60.0, 60.0), _frank_from_tau),
}
T_DOF_GRID = (2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30)


@dataclass
class FitResult:
    family: str
    params: tuple
    loglik: float
    aic: float

    def h_uv(self, u, v):
        """P(U <= u | V = v)."""
        return FAMILIES[self.family].h(u, v, self.params)

    def h_vu(self, u, v):
        """P(V <= v | U = u) (families are exchangeable)."""
        return FAMILIES[self.family].h(v, u, self.params)


def kendall_tau(u, v) -> float:
    return float(stats.kendalltau(u, v)[0])


def fit_family(name: str, u, v, tau: float | None = None) -> FitResult | None:
    """Maximum likelihood fit of one family. Returns None if the family cannot represent the data's
    dependence sign (Clayton/Gumbel need positive dependence)."""
    fam = FAMILIES[name]
    tau = kendall_tau(u, v) if tau is None else tau
    if name in ("clayton", "gumbel") and tau <= 0.01:
        return None
    lo, hi = fam.bounds

    def nll1(th, extra=()):
        val = -np.sum(fam.logpdf(u, v, (th, *extra)))
        return val if np.isfinite(val) else 1e12

    if name == "student_t":
        best = None
        for nu in T_DOF_GRID:
            res = optimize.minimize_scalar(nll1, bounds=(lo, hi), method="bounded", args=((nu,),))
            if best is None or res.fun < best[0]:
                best = (res.fun, (float(res.x), float(nu)))
        nll, params, k = best[0], best[1], 2
    else:
        res = optimize.minimize_scalar(nll1, bounds=(lo, hi), method="bounded")
        nll, params, k = res.fun, (float(res.x),), 1
    return FitResult(name, params, -nll, 2 * k + 2 * nll)


def fit_best(u, v, families=tuple(FAMILIES)) -> tuple[FitResult, list[FitResult]]:
    """Fit every family and return (best by AIC, all fits)."""
    tau = kendall_tau(u, v)
    fits = [f for f in (fit_family(n, u, v, tau) for n in families) if f is not None]
    return min(fits, key=lambda f: f.aic), fits


def sample(name: str, params, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw n pairs by conditional inversion: V ~ U(0,1), then solve h(U | V) = W by bisection."""
    fam = FAMILIES[name]
    v, w = rng.uniform(size=n), rng.uniform(size=n)
    lo, hi = np.full(n, EPS), np.full(n, 1 - EPS)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = fam.h(mid, v, params) < w
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2, v
