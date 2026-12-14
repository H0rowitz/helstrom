"""Tests for exact Behrens-Fisher distribution, unconditional size, and Welch t-test."""

from __future__ import annotations

import math

import pytest
from scipy import integrate, stats

from helstrom.behrens_fisher import (
    behrens_fisher_crit,
    behrens_fisher_logsf,
    behrens_fisher_sf,
    behrens_fisher_unconditional_pvalue,
    student_t_sf,
    welch_approx_pvalue,
    welch_satterthwaite_df,
    welch_t_test,
)


def _beta_mixture_bf_sf(t: float, nu1: float, nu2: float, r: float, delta: float = 0.0) -> float:
    """Independent 1D Beta-mixture oracle using scipy.integrate.quad and Student-t / nct."""
    if t == 0.0:
        return 1.0
    a = 0.5 * nu1
    b = 0.5 * nu2
    df_tot = nu1 + nu2

    def integrand(u: float) -> float:
        scale = math.sqrt(df_tot * (r * u / nu1 + (1.0 - r) * (1.0 - u) / nu2))
        if delta == 0.0:
            p = 2.0 * float(stats.t.sf(abs(t) * scale, df_tot))
        else:
            p = float(
                stats.nct.sf(abs(t) * scale, df_tot, delta)
                + stats.nct.cdf(-abs(t) * scale, df_tot, delta)
            )
        return p * float(stats.beta.pdf(u, a, b))

    val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
    return val


@pytest.mark.parametrize(
    ("nu1", "nu2", "t"),
    [(1.0, 1.0, 3.0), (2.0, 10.0, 2.5), (5.0, 25.0, 4.0), (15.0, 30.0, 6.0)],
)
def test_student_t_identities(nu1: float, nu2: float, t: float) -> None:
    # r = 0.0 -> t_{nu2}
    p0 = behrens_fisher_sf(t, nu1, nu2, 0.0)
    exp0 = 2.0 * float(stats.t.sf(abs(t), nu2))
    assert abs(p0 - exp0) <= 1e-13 * exp0

    # r = 1.0 -> t_{nu1}
    p1 = behrens_fisher_sf(t, nu1, nu2, 1.0)
    exp1 = 2.0 * float(stats.t.sf(abs(t), nu1))
    assert abs(p1 - exp1) <= 1e-13 * exp1

    # student_t_sf helper
    pst = student_t_sf(t, nu1)
    assert abs(pst - exp1) <= 1e-13 * exp1

    # Equal dfs and r = 0.5 -> t_{2 * nu1}
    p_eq = behrens_fisher_sf(t, nu1, nu1, 0.5)
    exp_eq = 2.0 * float(stats.t.sf(abs(t), 2.0 * nu1))
    assert abs(p_eq - exp_eq) <= 1e-13 * exp_eq


@pytest.mark.parametrize(
    ("nu1", "nu2", "r", "t"),
    [
        (1.0, 1.0, 0.5, 2.0),
        (1.0, 1.0, 0.25, 5.0),
        (1.0, 50.0, 0.5, 2.2),
        (1.0, 50.0, 0.8, 3.5),
        (1.0, 50.0, 0.1, 1.8),
        (2.0, 10.0, 0.3, 2.5),
        (2.0, 10.0, 0.7, 4.0),
        (2.0, 10.0, 0.5, 0.8),
        (5.0, 20.0, 0.2, 2.1),
        (5.0, 20.0, 0.6, 3.3),
        (5.0, 20.0, 0.9, 5.0),
        (3.0, 7.0, 0.4, 2.7),
        (8.0, 12.0, 0.5, 3.0),
        (4.0, 100.0, 0.65, 2.8),
        (12.0, 18.0, 0.35, 1.5),
    ],
)
def test_against_beta_mixture_oracle(nu1: float, nu2: float, r: float, t: float) -> None:
    got = behrens_fisher_sf(t, nu1, nu2, r)
    oracle = _beta_mixture_bf_sf(t, nu1, nu2, r)
    assert abs(got - oracle) <= 1e-11 * oracle


def test_unconditional_central_exact_max() -> None:
    for nu1, nu2, t in [(1.0, 10.0, 3.0), (3.0, 20.0, 2.5), (8.0, 4.0, 4.0)]:
        p_max, r_worst = behrens_fisher_unconditional_pvalue(t, nu1, nu2)
        exp_max = 2.0 * float(stats.t.sf(abs(t), min(nu1, nu2)))
        assert abs(p_max - exp_max) <= 1e-12 * exp_max
        assert r_worst in (0.0, 1.0)

        p_sub, r_sub = behrens_fisher_unconditional_pvalue(t, nu1, nu2, r_bounds=(0.2, 0.8))
        exp_sub = max(behrens_fisher_sf(t, nu1, nu2, 0.2), behrens_fisher_sf(t, nu1, nu2, 0.8))
        assert abs(p_sub - exp_sub) <= 1e-12 * exp_sub
        assert r_sub in (0.2, 0.8)


def test_noncentral_delta_beta_mixture_and_interior_max() -> None:
    # Check conditional noncentral power against 1D Beta-mixture nct oracle
    for nu1, nu2, r, t, delta in [
        (2.0, 10.0, 0.4, 2.2, 1.5),
        (5.0, 15.0, 0.7, 2.8, 3.0),
    ]:
        got = behrens_fisher_sf(t, nu1, nu2, r, delta=delta)
        oracle = _beta_mixture_bf_sf(t, nu1, nu2, r, delta=delta)
        assert abs(got - oracle) <= 1e-10 * oracle

    # Noncentral power can peak in the interior of [0, 1] when df differ or at moderate t
    p_max, r_best = behrens_fisher_unconditional_pvalue(2.5, 2.0, 20.0, delta=2.0)
    p0 = behrens_fisher_sf(2.5, 2.0, 20.0, 0.0, delta=2.0)
    p1 = behrens_fisher_sf(2.5, 2.0, 20.0, 1.0, delta=2.0)
    assert p_max >= max(p0, p1)
    assert 0.0 <= r_best <= 1.0


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01, 1e-4, 1e-8])
def test_critical_value_roundtrip(alpha: float) -> None:
    c_cond = behrens_fisher_crit(alpha, 3.0, 12.0, r=0.4)
    p_cond = behrens_fisher_sf(c_cond, 3.0, 12.0, 0.4)
    assert abs(p_cond - alpha) <= 1e-12 * alpha

    c_uncond = behrens_fisher_crit(alpha, 3.0, 12.0, r=None)
    p_uncond, _ = behrens_fisher_unconditional_pvalue(c_uncond, 3.0, 12.0)
    assert abs(p_uncond - alpha) <= 1e-12 * alpha
    assert c_uncond >= c_cond


def test_welch_t_test_and_validation() -> None:
    res = welch_t_test(mean1=10.5, var1=4.0, n1=4, mean2=8.0, var2=1.0, n2=20, alpha=0.05)
    assert res.p_unconditional_exact >= res.p_conditional_exact
    assert res.crit_unconditional_exact >= res.crit_conditional_exact
    assert abs(res.df_welch - welch_satterthwaite_df(4.0, 4, 1.0, 20)) < 1e-14
    assert abs(res.p_welch - welch_approx_pvalue(res.t_stat, 3.0, 19.0, res.r_hat)) < 1e-14
    assert abs(behrens_fisher_logsf(0.0, 3.0, 5.0, 0.5)) == 0.0
    assert student_t_sf(0.0, 5.0) == 1.0

    with pytest.raises(ValueError):
        behrens_fisher_sf(2.0, -1.0, 5.0, 0.5)
    with pytest.raises(ValueError):
        behrens_fisher_sf(2.0, 3.0, 5.0, 1.5)
    with pytest.raises(ValueError):
        behrens_fisher_crit(1.2, 3.0, 5.0)
    with pytest.raises(ValueError):
        behrens_fisher_unconditional_pvalue(2.0, 3.0, 5.0, r_bounds=(0.7, 0.3))
    with pytest.raises(ValueError):
        welch_satterthwaite_df(1.0, 1, 1.0, 5)
