import numpy as np
import pytest

from copulapairs import backtest as B
from copulapairs import copulas as C
from copulapairs import strategy as S
from copulapairs import symmetry as Y
from copulapairs.data import synthetic_market


# --------------------------------------------------------------------------- symmetry test
def test_symmetry_test_rejects_clayton():
    u, v = C.sample("clayton", (3.0,), 300, np.random.default_rng(0))
    u, v = Y.pseudo_obs(u), Y.pseudo_obs(v)
    _, p = Y.radial_symmetry_test(u, v, n_resample=99)
    assert p < 0.05
    assert Y.tail_skew(u, v) > 0  # joint crashes dominate


def test_symmetry_test_size_under_gaussian():
    rejections = 0
    for seed in range(20):
        u, v = C.sample("gaussian", (0.6,), 200, np.random.default_rng(100 + seed))
        _, p = Y.radial_symmetry_test(Y.pseudo_obs(u), Y.pseudo_obs(v), n_resample=49, seed=seed)
        rejections += p < 0.05
    assert rejections <= 4  # nominal 1 of 20; generous bound for a small Monte Carlo


# --------------------------------------------------------------------------- marginals / signals
def test_ecdf_is_out_of_sample_and_bounded():
    f = S.ECDF(np.arange(10.0))
    assert f(-100) == pytest.approx(1 / 11)
    assert f(100) == pytest.approx(10 / 11)


def test_no_lookahead_copula():
    rng = np.random.default_rng(4)
    r1, r2 = rng.normal(0, 0.01, (2, 252))
    m = S.form_copula(r1, r2 + 0.5 * r1, test_symmetry=False)
    a1, a2 = rng.normal(0, 0.01, (2, 100))
    base = S.copula_positions(m, a1, a2)
    b1, b2 = a1.copy(), a2.copy()
    b1[60:] += 0.2  # change the future only
    changed = S.copula_positions(m, b1, b2)
    np.testing.assert_array_equal(base[:61], changed[:61])  # position on day 60 set by day 59


def test_copula_rule_shorts_the_overvalued_leg():
    rng = np.random.default_rng(5)
    r1 = rng.normal(0, 0.01, 252)
    m = S.form_copula(r1, r1 + rng.normal(0, 0.003, 252), test_symmetry=False)
    # stock 1 keeps outperforming stock 2 for 10 days
    pos = S.copula_positions(m, np.full(10, 0.01), np.full(10, -0.01))
    assert pos[-1, 0] < 0 < pos[-1, 1]


def test_adf_separates_stationary_from_random_walk():
    rng = np.random.default_rng(6)
    e = rng.normal(size=500)
    ar = np.zeros(500)
    for t in range(1, 500):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    assert S.adf_tstat(ar) < S.EG_CRIT_5PCT
    assert S.adf_tstat(np.cumsum(e)) > S.EG_CRIT_5PCT


def test_costs_charged_on_turnover():
    pos = np.array([[0, 0], [0.5, -0.5], [0.5, -0.5], [0, 0]])
    r = S.pair_returns(pos, np.zeros(4), np.zeros(4), cost_bps=10)
    np.testing.assert_allclose(r, [0, -1e-3, 0, -1e-3])


# --------------------------------------------------------------------------- end to end
def test_backtest_runs_on_synthetic_market():
    prices, sectors = synthetic_market(n_days=700, n_sectors=2, per_sector=3, seed=1)
    cfg = B.Config(formation=252, trading=126, n_pairs=2, test_symmetry=False)
    res = B.run(prices, sectors, cfg)
    assert list(res.daily.columns) == ["copula", "coint"]
    assert len(res.daily) == len(prices) - 1 - cfg.formation
    m = B.metrics(res.daily["copula"])
    assert np.isfinite(m["sharpe"]) and m["max_drawdown"] <= 0
