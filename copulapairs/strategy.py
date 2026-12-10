"""Trading rules. Each returns daily position weights (w1, w2) for one pair over a trading window.

Convention: the signal computed from day t's close sets the position held over day t+1, so a
position never earns the return that generated it (no look-ahead). Weights are fractions of the
capital allocated to the pair; both rules are dollar-neutral-ish (long one leg, short the other).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .copulas import FitResult, fit_best, kendall_tau
from .symmetry import radial_symmetry_test


# --------------------------------------------------------------------------- marginals
class ECDF:
    """Empirical CDF fitted on the formation window and applied out of sample (no peeking)."""

    def __init__(self, x: np.ndarray):
        self.x = np.sort(np.asarray(x, float))
        self.n = len(self.x)

    def __call__(self, z) -> np.ndarray:
        r = np.searchsorted(self.x, np.asarray(z, float), side="right")
        return np.clip(r, 1, self.n) / (self.n + 1)


# --------------------------------------------------------------------------- copula rule
@dataclass
class CopulaPairModel:
    fit: FitResult
    f1: ECDF
    f2: ECDF
    tau: float
    sym_pvalue: float


def form_copula(r1: np.ndarray, r2: np.ndarray, test_symmetry: bool = True) -> CopulaPairModel:
    f1, f2 = ECDF(r1), ECDF(r2)
    u, v = f1(r1), f2(r2)
    best, _ = fit_best(u, v)
    p = radial_symmetry_test(u, v, n_resample=99)[1] if test_symmetry else np.nan
    return CopulaPairModel(best, f1, f2, kendall_tau(u, v), p)


def copula_positions(model: CopulaPairModel, r1: np.ndarray, r2: np.ndarray,
                     entry: float = 0.6, stop: float = 2.0) -> np.ndarray:
    """Cumulative mispricing index rule (Xie, Liew, Wu & Zou 2016).

    m1_t = P(U <= u_t | V = v_t) - 1/2 and m2_t = P(V <= v_t | U = u_t) - 1/2 measure how far each
    stock's return sits above or below what the other stock's return implies. Their running sums
    M1, M2 track accumulated relative mispricing. Stock 1 is overvalued relative to stock 2 when
    M1 > entry and M2 < -entry: short 1, long 2 (and the mirror case). Exit when the index that
    triggered the trade crosses back through zero, or on a stop when |M| exceeds `stop`.
    Returns an array (T, 2) of weights for days 1..T (row t = position held over day t).
    """
    u, v = model.f1(r1), model.f2(r2)
    m1 = model.fit.h_uv(u, v) - 0.5
    m2 = model.fit.h_vu(u, v) - 0.5
    T = len(r1)
    pos = np.zeros((T, 2))
    M1 = M2 = 0.0
    side = 0  # +1: long 1 / short 2 ; -1: short 1 / long 2
    for t in range(T):
        M1 += m1[t]
        M2 += m2[t]
        if side == 0:
            if M1 > entry and M2 < -entry:
                side = -1
            elif M1 < -entry and M2 > entry:
                side = 1
        else:
            reverted = (side == -1 and (M1 <= 0 or M2 >= 0)) or (side == 1 and (M1 >= 0 or M2 <= 0))
            stopped = max(abs(M1), abs(M2)) > stop
            if reverted or stopped:
                side, M1, M2 = 0, 0.0, 0.0
        if t + 1 < T:
            pos[t + 1] = (0.5 * side, -0.5 * side)
    return pos


# --------------------------------------------------------------------------- cointegration baseline
def adf_tstat(x: np.ndarray, lags: int = 1) -> float:
    """Augmented Dickey–Fuller t-statistic (constant, `lags` lagged differences), by OLS."""
    x = np.asarray(x, float)
    dx = np.diff(x)
    y = dx[lags:]
    cols = [np.ones_like(y), x[lags:-1]] + [dx[lags - k:-k] for k in range(1, lags + 1)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


EG_CRIT_5PCT = -3.34  # Engle–Granger, 2 variables, constant, large sample (MacKinnon 2010)


@dataclass
class CointModel:
    alpha: float
    beta: float
    mu: float
    sd: float
    adf: float

    @property
    def cointegrated(self) -> bool:
        return self.adf < EG_CRIT_5PCT


def form_coint(lp1: np.ndarray, lp2: np.ndarray) -> CointModel:
    """Engle–Granger step 1: log p1 = a + b log p2 + e; step 2: ADF on the residual."""
    X = np.column_stack([np.ones_like(lp2), lp2])
    (a, b), *_ = np.linalg.lstsq(X, lp1, rcond=None)
    e = lp1 - a - b * lp2
    return CointModel(float(a), float(b), float(e.mean()), float(e.std(ddof=1)), adf_tstat(e))


def coint_positions(model: CointModel, lp1: np.ndarray, lp2: np.ndarray,
                    entry: float = 2.0, stop: float = 4.0) -> np.ndarray:
    """z-score bands on the spread: enter at |z| > entry, exit when z crosses 0 or |z| > stop."""
    z = (lp1 - model.alpha - model.beta * lp2 - model.mu) / model.sd
    w1, w2 = 1 / (1 + abs(model.beta)), -model.beta / (1 + abs(model.beta))
    T = len(z)
    pos = np.zeros((T, 2))
    side = 0
    for t in range(T):
        if side == 0:
            if z[t] > entry:
                side = -1
            elif z[t] < -entry:
                side = 1
        elif (side == -1 and z[t] <= 0) or (side == 1 and z[t] >= 0) or abs(z[t]) > stop:
            side = 0
        if t + 1 < T:
            pos[t + 1] = (side * w1, side * w2)
    return pos


def pair_returns(pos: np.ndarray, ret1: np.ndarray, ret2: np.ndarray, cost_bps: float) -> np.ndarray:
    """Daily pair return net of costs. Cost is charged on traded notional |Δw| for each leg,
    including closing whatever is open at the end of the window."""
    gross = pos[:, 0] * ret1 + pos[:, 1] * ret2
    prev = np.vstack([np.zeros((1, 2)), pos[:-1]])
    turnover = np.abs(pos - prev).sum(axis=1)
    turnover[-1] += np.abs(pos[-1]).sum()
    return gross - turnover * cost_bps / 1e4


def count_trades(pos: np.ndarray) -> int:
    side = np.sign(pos[:, 0])
    return int(np.sum((side != 0) & (np.roll(side, 1) != side)) if len(side) else 0)


def sector_pairs(sectors: dict[str, list[str]], available: set[str]) -> list[tuple[str, str]]:
    out = []
    for names in sectors.values():
        names = [n for n in names if n in available]
        out += [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    return out


def rank_by_tau(returns: pd.DataFrame, pairs) -> list[tuple[float, tuple[str, str]]]:
    return sorted(((kendall_tau(returns[a], returns[b]), (a, b)) for a, b in pairs), reverse=True)
