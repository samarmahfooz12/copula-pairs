"""Test of radial symmetry: H0: (U, V) has the same law as (1 - U, 1 - V).

Statistic (Cramér–von Mises type, cf. Genest & Nešlehová 2014):
    S_n = sum_i ( C_n(U_i, V_i) - Cbar_n(U_i, V_i) )^2
where C_n is the empirical copula of the pseudo-observations and Cbar_n the empirical copula of the
reflected sample (1 - U, 1 - V). The p-value comes from a bootstrap under H0: the symmetrised
sample {(U_i, V_i)} ∪ {(1 - U_i, 1 - V_i)} estimates the copula *as if* H0 held; draw n points from
it with replacement, recompute pseudo-observations and S_n, and count how often the bootstrap
statistic reaches the observed one. The Monte Carlo size and power checks in the tests quantify how
well this approximation behaves at n = 200-300.

A rejection means asymmetric tails: more joint crashes than joint booms (Clayton-like) or the reverse
(Gumbel-like). For pairs trading this matters because a symmetric copula (Gaussian, t, Frank) then
misprices the tail where the pair actually diverges.
"""
from __future__ import annotations

import numpy as np


def pseudo_obs(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to (0, 1): R_i / (n + 1)."""
    x = np.asarray(x, dtype=float)
    return (np.argsort(np.argsort(x)) + 1) / (len(x) + 1)


def _ecdf2(px, py, qx, qy) -> np.ndarray:
    """Empirical joint CDF of points (px, py) evaluated at (qx, qy)."""
    return np.mean((px[None, :] <= qx[:, None]) & (py[None, :] <= qy[:, None]), axis=1)


def statistic(u: np.ndarray, v: np.ndarray) -> float:
    c = _ecdf2(u, v, u, v)
    cbar = _ecdf2(1 - u, 1 - v, u, v)
    return float(np.sum((c - cbar) ** 2))


def radial_symmetry_test(u, v, n_resample: int = 199, seed: int = 0) -> tuple[float, float]:
    """Return (statistic, p-value). Small p-value => reject radial symmetry."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    n = len(u)
    rng = np.random.default_rng(seed)
    s0 = statistic(u, v)
    pool_u, pool_v = np.concatenate([u, 1 - u]), np.concatenate([v, 1 - v])
    exceed = 0
    for _ in range(n_resample):
        k = rng.integers(0, 2 * n, n)
        exceed += statistic(pseudo_obs(pool_u[k]), pseudo_obs(pool_v[k])) >= s0
    return s0, (exceed + 1) / (n_resample + 1)


def tail_skew(u, v, q: float = 0.1) -> float:
    """Empirical lower-tail minus upper-tail co-exceedance rate (positive => joint crashes dominate)."""
    u, v = np.asarray(u), np.asarray(v)
    return float(np.mean((u < q) & (v < q)) - np.mean((u > 1 - q) & (v > 1 - q))) / q
