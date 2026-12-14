"""Tests for Behrens Fisher distribution with known variance share, worst case bounds, and Welch test."""

from __future__ import annotations

import math

import pytest
from scipy import integrate, special, stats

from helstrom.behrens_fisher import (
    WelchTestResult,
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
    """Independent 1D Beta mixture oracle using scipy.integrate.quad and Student t / nct."""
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
    # r = 0.0 reduces to Student t with nu2 degrees of freedom.
    p0 = behrens_fisher_sf(t, nu1, nu2, 0.0)
    exp0 = 2.0 * float(stats.t.sf(abs(t), nu2))
    assert abs(p0 - exp0) <= 1e-13 * exp0

    # r = 1.0 reduces to Student t with nu1 degrees of freedom.
    p1 = behrens_fisher_sf(t, nu1, nu2, 1.0)
    exp1 = 2.0 * float(stats.t.sf(abs(t), nu1))
    assert abs(p1 - exp1) <= 1e-13 * exp1

    # student_t_sf helper matches scipy Student t survival.
    pst = student_t_sf(t, nu1)
    assert abs(pst - exp1) <= 1e-13 * exp1

    # Equal degrees of freedom and r = 0.5 reduces to Student t with 2 * nu1 degrees of freedom.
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


def test_noncentral_delta_beta_mixture_and_grid_search() -> None:
    # Check known variance share noncentral tail against 1D Beta mixture nct oracle.
    for nu1, nu2, r, t, delta in [
        (2.0, 10.0, 0.4, 2.2, 1.5),
        (5.0, 15.0, 0.7, 2.8, 3.0),
    ]:
        got = behrens_fisher_sf(t, nu1, nu2, r, delta=delta)
        oracle = _beta_mixture_bf_sf(t, nu1, nu2, r, delta=delta)
        assert abs(got - oracle) <= 1e-10 * oracle

    # Noncentral numerical search finds at least the endpoints on a smooth case.
    p_max, r_best = behrens_fisher_unconditional_pvalue(2.5, 2.0, 20.0, delta=2.0)
    p0 = behrens_fisher_sf(2.5, 2.0, 20.0, 0.0, delta=2.0)
    p1 = behrens_fisher_sf(2.5, 2.0, 20.0, 1.0, delta=2.0)
    assert p_max >= max(p0, p1)
    assert 0.0 <= r_best <= 1.0


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01, 1e-4, 1e-8])
def test_critical_value_roundtrip(alpha: float) -> None:
    c_known = behrens_fisher_crit(alpha, 3.0, 12.0, r=0.4)
    p_known = behrens_fisher_sf(c_known, 3.0, 12.0, 0.4)
    assert abs(p_known - alpha) <= 1e-12 * alpha

    c_worst = behrens_fisher_crit(alpha, 3.0, 12.0, r=None)
    p_worst, _ = behrens_fisher_unconditional_pvalue(c_worst, 3.0, 12.0)
    assert abs(p_worst - alpha) <= 1e-12 * alpha
    assert c_worst >= c_known


def test_welch_t_test_and_validation() -> None:
    res = welch_t_test(mean1=10.5, var1=4.0, n1=4, mean2=8.0, var2=1.0, n2=20, alpha=0.05)
    assert isinstance(res, WelchTestResult)
    assert not hasattr(res, "p_conditional_exact")
    assert not hasattr(res, "crit_conditional_exact")
    assert not hasattr(res, "p_unconditional_exact")
    assert not hasattr(res, "crit_unconditional_exact")

    # Compare Welch output directly against scipy.stats.ttest_ind_from_stats.
    sp = stats.ttest_ind_from_stats(
        mean1=10.5,
        std1=math.sqrt(4.0),
        nobs1=4,
        mean2=8.0,
        std2=math.sqrt(1.0),
        nobs2=20,
        equal_var=False,
    )
    assert abs(res.t_stat - float(sp.statistic)) <= 1e-14 * abs(float(sp.statistic))
    assert abs(res.p_welch - float(sp.pvalue)) <= 1e-12 * float(sp.pvalue)

    # Worst case fields match conservative min(nu1, nu2) Student t bounds.
    exp_p_worst = 2.0 * float(stats.t.sf(abs(res.t_stat), 3.0))
    exp_crit_worst = float(stats.t.isf(0.025, 3.0))
    assert abs(res.p_worst_case - exp_p_worst) <= 1e-12 * exp_p_worst
    assert abs(res.crit_worst_case - exp_crit_worst) <= 1e-12 * exp_crit_worst
    assert res.p_worst_case >= res.p_welch
    assert res.crit_worst_case >= res.crit_welch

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


@pytest.mark.parametrize("threshold", [1e-80, 1e-100, 1e-160, 1e-250])
def test_small_threshold_preserves_log_probability(threshold: float) -> None:
    # Equal shares with one degree of freedom per term give a Student t with two degrees.
    expected = math.log1p(-threshold / math.sqrt(2 + threshold**2))
    assert math.isclose(behrens_fisher_logsf(threshold, 1, 1, 0.5), expected, rel_tol=1e-12)
    assert student_t_sf(threshold, 1) == 1


@pytest.mark.parametrize("threshold", [1e70, 1e80, 1e110, 1e140])
def test_large_threshold_preserves_cauchy_tail(threshold: float) -> None:
    expected = 2 * math.atan(1 / threshold) / math.pi
    assert math.isclose(student_t_sf(threshold, 1), expected, rel_tol=1e-12)
    assert math.isclose(behrens_fisher_sf(threshold, 1, 49, 1), expected, rel_tol=1e-12)


def test_extreme_threshold_with_negligible_variance_share() -> None:
    logp = behrens_fisher_logsf(1e141, 50, 2, 1e-300)
    assert logp == pytest.approx(-2 * math.log(1e141), abs=1e-11)
    assert behrens_fisher_sf(1e141, 50, 2, 1e-300) <= 1


def test_extreme_noncentral_threshold() -> None:
    # Equal shares and degrees give a noncentral t. Its tail is proportional
    # to the absolute moment of a shifted normal at the total degrees of freedom.
    t = 1e150
    moment = 2**0.1 * special.gamma(0.6) / math.sqrt(math.pi) * special.hyp1f1(-0.1, 0.5, -0.5)
    expected = math.log(moment * (0.1**0.1) / special.gamma(1.1)) - 0.2 * math.log(t)
    assert behrens_fisher_logsf(t, 0.1, 0.1, 0.5, delta=1) == pytest.approx(expected, abs=1e-11)
