import numpy as np
import pytest

from copulapairs import copulas as C

PARAMS = {
    "gaussian": (0.6,),
    "student_t": (0.6, 5.0),
    "clayton": (2.0,),
    "gumbel": (2.0,),
    "frank": (6.0,),
}
GRID = np.linspace(0.05, 0.95, 7)


@pytest.mark.parametrize("name", PARAMS)
def test_density_integrates_to_one(name):
    # midpoint rule on a 200x200 grid; tails make this approximate
    g = (np.arange(200) + 0.5) / 200
    U, V = np.meshgrid(g, g)
    mass = np.exp(C.FAMILIES[name].logpdf(U.ravel(), V.ravel(), PARAMS[name])).mean()
    assert mass == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("name", PARAMS)
def test_h_is_a_conditional_cdf(name):
    fam, p = C.FAMILIES[name], PARAMS[name]
    for v in GRID:
        h = fam.h(GRID, np.full_like(GRID, v), p)
        assert np.all((h >= 0) & (h <= 1))
        assert np.all(np.diff(h) > 0)  # increasing in u


@pytest.mark.parametrize("name", PARAMS)
def test_h_derivative_matches_density(name):
    # d/du h(u|v) = c(u, v)
    fam, p = C.FAMILIES[name], PARAMS[name]
    U, V = np.meshgrid(GRID, GRID)
    u, v, e = U.ravel(), V.ravel(), 1e-5
    num = (fam.h(u + e, v, p) - fam.h(u - e, v, p)) / (2 * e)
    np.testing.assert_allclose(num, np.exp(fam.logpdf(u, v, p)), rtol=1e-3)


@pytest.mark.parametrize("name", ["gaussian", "clayton", "gumbel", "frank"])
def test_fit_recovers_parameter(name):
    rng = np.random.default_rng(1)
    u, v = C.sample(name, PARAMS[name], 2000, rng)
    fit = C.fit_family(name, u, v)
    assert fit.params[0] == pytest.approx(PARAMS[name][0], rel=0.15)


@pytest.mark.parametrize("name", ["clayton", "gumbel", "gaussian"])
def test_aic_picks_true_family(name):
    rng = np.random.default_rng(2)
    u, v = C.sample(name, PARAMS[name], 1500, rng)
    best, _ = C.fit_best(u, v)
    # t nests the Gaussian, so either counts as correct for Gaussian data
    ok = {"gaussian": {"gaussian", "student_t"}}.get(name, {name})
    assert best.family in ok


def test_clayton_and_gumbel_skip_negative_dependence():
    rng = np.random.default_rng(3)
    u, v = C.sample("gaussian", (-0.5,), 500, rng)
    assert C.fit_family("clayton", u, v) is None
    assert C.fit_family("gumbel", u, v) is None


def test_frank_tau_inversion_roundtrip():
    for tau in (-0.4, 0.1, 0.5):
        assert C._frank_tau(C._frank_from_tau(tau)) == pytest.approx(tau, abs=1e-6)
