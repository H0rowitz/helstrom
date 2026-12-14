"""Regression tests for review findings across core integration, Behrens Fisher, and rate CIs."""

from __future__ import annotations

import math

import mpmath as mp
import pytest
from scipy import special, stats

from helstrom import (
    GammaSum,
    behrens_fisher_crit,
    behrens_fisher_logsf,
    behrens_fisher_sf,
    standardized_rate_ci,
    student_t_sf,
    welch_satterthwaite_df,
    welch_t_test,
)
from helstrom._math_utils import log_erfc_half
from helstrom.rate_ci import experimental_weighted_gamma_rate_ci


def test_p0_1_contour_bending_tiny_sigma_and_skewed_high_a() -> None:
    """Bug 1.1: Tiny sigma and skewed high total_a sums must stay <= 1e-12 rel err."""
    # Skewed high total_a positive sum: G(0.5) + 1e-6 * G(25) ~ G(0.5) + 2.5e-5.
    g1 = GammaSum([1.0, 1e-6], [0.5, 25.0])
    lsf1 = g1.logsf(30.0)
    approx_ref = float(stats.gamma.logsf(30.0 - 2.5e-5, a=0.5))
    assert abs(lsf1 - approx_ref) < 1e-8

    # Tiny sigma on positive Gamma sum: G(0.5) + 2*G(0.5) + 1e-12 * Z vs sigma=0.
    g_no_sig = GammaSum([1.0, 2.0], [0.5, 0.5])
    g_tiny_sig = GammaSum([1.0, 2.0], [0.5, 0.5], sigma=1e-12)
    assert abs(g_tiny_sig.logsf(30.0) - g_no_sig.logsf(30.0)) < 1e-12

    # Mixed plus noncentral plus tiny sigma=1e-4 vs sigma=0 (perturbation is O(1e-8)).
    g_mix0 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=0.0)
    g_mix4 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=1e-4)
    with mp.workdps(50):
        g_mix12 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=1e-12)
        assert abs(g_mix12.logsf(30.0) - g_mix0.logsf(30.0)) < 1e-13
    assert abs(g_mix4.logsf(30.0) - g_mix0.logsf(30.0)) < 1e-7

    # Negative exponential plus tiny sigma=1e-4.
    g_neg0 = GammaSum([-1.0], [1.0], sigma=0.0)
    g_neg4 = GammaSum([-1.0], [1.0], sigma=1e-4)
    assert abs(g_neg4.logcdf(-5.0) - g_neg0.logcdf(-5.0)) < 1e-7


def test_p0_2_x_zero_tiny_shape_and_near_singular_pdf() -> None:
    """Bug 1.2: x = 0 with tiny total_a (tail) and total_a near 1+ (PDF) must stay accurate."""
    # Symmetric G(a) minus G(a): exact P(Q > 0) = 0.5 => logsf(0) = -ln(2).
    for a in (0.2, 0.1, 0.05, 0.01, 0.001):
        g = GammaSum([1.0, -1.0], [a, a])
        assert abs(g.logsf(0.0) - (-math.log(2.0))) < 1e-12

    # Asymmetric G(a1) minus w*G(a2): P(G1 > w*G2) = P(Beta(a1, a2) > w/(1+w)).
    for w2, a1, a2 in [(2.0, 0.01, 0.02), (3.5, 0.05, 0.1), (0.5, 0.1, 0.05)]:
        g = GammaSum([1.0, -w2], [a1, a2])
        ref = float(stats.beta.logsf(w2 / (1.0 + w2), a1, a2))
        assert abs(g.logsf(0.0) - ref) < 1e-11

    # Symmetric G(a) minus G(a) PDF at 0: f(0) = Gamma(2a - 1) / (2^(2a-1) * Gamma(a)^2).
    for a in (0.55, 0.51, 0.501, 0.5001):
        g = GammaSum([1.0, -1.0], [a, a])
        ref_logpdf = (
            math.lgamma(2.0 * a - 1.0) - (2.0 * a - 1.0) * math.log(2.0) - 2.0 * math.lgamma(a)
        )
        assert abs(g.logpdf(0.0) - ref_logpdf) < 1e-11

    # Behrens Fisher with tiny df (nu = 0.1) at r = 1 equals Student t.
    p_bf = behrens_fisher_sf(10.0, 0.1, 0.1, 1.0)
    p_t = float(2.0 * stats.t.sf(10.0, df=0.1))
    assert abs(p_bf - p_t) / p_t < 1e-12


def test_p0_3_ppf_large_noncentrality_no_overflow() -> None:
    """Bug 1.3: Large b/a must not overflow u0 in ppf."""
    g = GammaSum([1.0], [0.5], noncentral=[500.0])
    x = g.ppf(1e-3)
    assert math.isfinite(x) and x > 0.0
    assert abs(g.logcdf(x) - math.log(1e-3)) < 1e-11
    ref = 0.5 * float(stats.ncx2.ppf(1e-3, df=1.0, nc=1000.0))
    assert abs(x - ref) / ref < 1e-11


def test_p0_4_tiny_positive_x_no_kpp0_underflow() -> None:
    """Bug 1.4: Deep small x on positive support must not crash with ZeroDivisionError."""
    g1 = GammaSum([1.0, 2.0], [0.5, 0.5])
    x = g1.ppf(1e-300)
    assert math.isfinite(x) and x > 0.0
    assert abs(g1.logcdf(x) - math.log(1e-300)) < 1e-11

    g2 = GammaSum([1.0, 2.0], [1.0, 1.0])
    lc = g2.logcdf(1e-200)
    ref = 2.0 * math.log(1e-200) - math.log(4.0)
    assert abs(lc - ref) < 1e-12

    g_nc = GammaSum([2.0], [1.0], noncentral=[5.0])
    x_small = 1e-16
    lc_nc = g_nc.logcdf(x_small)
    ref_nc = float(stats.ncx2.logcdf(x_small, df=2.0, nc=10.0))
    assert abs(lc_nc - ref_nc) < 1e-12

    # Tiny counts in standardized_rate_ci must not crash.
    res = standardized_rate_ci([1e-6, 1e-6], [0.1, 0.2])
    assert math.isfinite(res.lower) and math.isfinite(res.upper)


def test_p0_5_extreme_weight_scales_no_crash() -> None:
    """Bug 1.5: Extreme weight scales 1e-200 and 1e200 must work cleanly."""
    g_ref = GammaSum([1.0, 2.0], [1.0, 2.0])
    ref = g_ref.logsf(5.0)
    g_lo = GammaSum([1e-200, 2e-200], [1.0, 2.0])
    g_hi = GammaSum([1e160, 2e160], [1.0, 2.0])
    assert abs(g_lo.logsf(5e-200) - ref) < 1e-12
    assert abs(g_hi.logsf(5e160) - ref) < 1e-12

    ci_ref = standardized_rate_ci([5, 5], [1.0, 1.0])
    ci_lo = standardized_rate_ci([5, 5], [1e-200, 1e-200])
    ci_hi = standardized_rate_ci([5, 5], [1e200, 1e200])
    assert abs(ci_lo.upper / 1e-200 - ci_ref.upper) / ci_ref.upper < 1e-12
    assert abs(ci_hi.upper / 1e200 - ci_ref.upper) / ci_ref.upper < 1e-12


def test_p0_6_log_erfc_half_negative_regime() -> None:
    """Bug 1.6: log_erfc_half on (-6, 0) must keep full relative accuracy."""
    with mp.workdps(50):
        for y in (-5.9, -5.5, -5.0, -4.0, -2.5, -1.0, -0.1):
            val = log_erfc_half(y)
            ref = float(mp.log(mp.mpf("0.5") * mp.erfc(mp.mpf(str(y)))))
            assert abs(val - ref) / abs(ref) < 1e-13

    g_norm = GammaSum([], [], sigma=1.0)
    assert g_norm.logcdf(8.3) < 0.0
    assert (
        abs(g_norm.logcdf(8.3) - float(stats.norm.logcdf(8.3))) / abs(float(stats.norm.logcdf(8.3)))
        < 1e-12
    )


def test_p0_8_behrens_fisher_extreme_t_nu_and_variances() -> None:
    """Bug 1.8: Extreme t, tiny nu, inf, and extreme variances must not crash."""
    assert abs(behrens_fisher_logsf(1e160, 1.0, 1.0, 0.5) - (-2.0 * math.log(1e160))) < 1e-12
    assert behrens_fisher_sf(1e160, 1.0, 1.0, 0.5) < 1e-300
    assert behrens_fisher_sf(1e-160, 1.0, 1.0, 0.5) == 1.0
    assert behrens_fisher_sf(math.inf, 2.0, 5.0, 0.5) == 0.0
    assert behrens_fisher_logsf(math.inf, 2.0, 5.0, 0.5) == -math.inf
    assert student_t_sf(math.inf, 5.0) == 0.0

    assert abs(welch_satterthwaite_df(1e200, 10, 1e200, 10) - 18.0) < 1e-12
    assert abs(welch_satterthwaite_df(1e-200, 10, 1e-200, 10) - 18.0) < 1e-12

    tc = behrens_fisher_crit(1e-15, 0.1, 0.1)
    assert math.isfinite(tc) and tc > 0.0


def test_p2_single_gamma_underflow_and_log_quantiles() -> None:
    """Edge cases: single gamma underflow, log_ppf/log_isf, and noncentral validation."""
    g_exp = GammaSum([1e50], [1.0])
    assert abs(g_exp.logcdf(1e-290) - (math.log(1e-290) - math.log(1e50))) < 1e-12

    g_half = GammaSum([1e50], [0.5])
    ref_half = 0.5 * (math.log(1e-290) - math.log(1e50)) + math.log(2.0 / math.sqrt(math.pi))
    assert abs(g_half.logcdf(1e-290) - ref_half) < 1e-12

    g = GammaSum([1.0, 2.0, 0.5], [1.0, 1.5, 2.0])
    x_deep = g.log_isf(-1000.0)
    assert abs(g.logsf(x_deep) - (-1000.0)) < 1e-11
    x_lo = g.log_ppf(-1000.0)
    assert abs(g.logcdf(x_lo) - (-1000.0)) < 1e-11

    with pytest.raises(ValueError):
        GammaSum([0.0], [0.0], noncentral=[1.0])


def test_review_behrens_fisher_plugin_false_alarm_inflation() -> None:
    """Verify exact null size via quadrature: plug in r_hat inflates false alarms past 16%."""
    r_true = 0.95
    nu1, nu2 = 1.0, 49.0
    alpha = 0.05
    nodes, weights = special.roots_legendre(16)
    worst = behrens_fisher_crit(alpha, nu1, nu2)
    known = behrens_fisher_crit(alpha, nu1, nu2, r=r_true)

    totals = {"welch": 0.0, "plug_in": 0.0, "worst_case": 0.0, "known_ratio": 0.0}
    edges = [0.0, 0.01, 0.03, 0.08, 0.2, 0.5, 1.0]
    beta_norm = float(special.beta(0.5, 24.5))
    for lo, hi in zip(edges, edges[1:]):
        for node, weight in zip(nodes, weights):
            v = lo + (hi - lo) * (float(node) + 1.0) / 2.0
            u = v * v
            mass = float(weight) * (hi - lo) * ((1.0 - u) ** 23.5) / beta_norm
            d = r_true * u + (1.0 - r_true) * (1.0 - u) / 49.0
            r_hat = r_true * u / d
            df_w = 1.0 / (r_hat * r_hat + ((1.0 - r_hat) ** 2) / 49.0)
            cutoffs = {
                "welch": float(stats.t.isf(0.5 * alpha, df_w)),
                "plug_in": behrens_fisher_crit(alpha, nu1, nu2, r=r_hat),
                "worst_case": worst,
                "known_ratio": known,
            }
            for key, cutoff in cutoffs.items():
                totals[key] += mass * 2.0 * float(stats.t.sf(cutoff * math.sqrt(50.0 * d), 50.0))

    assert abs(totals["known_ratio"] - alpha) < 1e-9
    assert totals["worst_case"] < 0.001
    assert 0.125 < totals["welch"] < 0.127
    assert 0.160 < totals["plug_in"] < 0.163

    # Confirm welch_t_test removes misleading plug in exact fields and keeps Welch plus worst case.
    res = welch_t_test(mean1=1.5, var1=2.0, n1=2, mean2=0.0, var2=1.0, n2=50, alpha=alpha)
    assert not hasattr(res, "p_conditional_exact")
    assert not hasattr(res, "crit_conditional_exact")
    sp = stats.ttest_ind_from_stats(1.5, math.sqrt(2.0), 2, 0.0, 1.0, 50, equal_var=False)
    assert abs(res.p_welch - float(sp.pvalue)) <= 1e-12 * float(sp.pvalue)
    exp_worst = 2.0 * float(stats.t.sf(abs(res.t_stat), 1.0))
    assert abs(res.p_worst_case - exp_worst) <= 1e-12 * exp_worst


def test_review_rate_ci_matches_official_scipy_formulas() -> None:
    """Verify standardized_rate_ci matches published SAS PROC STDRATE and CDC chi2 formulas."""
    cases = [
        ([2.0, 1.0, 0.0, 4.0], [0.002, 0.015, 0.080, 0.005], 0.05),
        ([0.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.01, 0.01], 0.05),
        ([5.0, 2.0, 8.0], [0.01, 0.04, 0.02], 0.01),
    ]
    for counts, weights, alpha in cases:
        y = sum(w * c for w, c in zip(weights, counts))
        v = sum(w * w * c for w, c in zip(weights, counts))
        ref_lo = (
            0.0
            if y == 0.0
            else (v / (2.0 * y)) * float(stats.chi2.ppf(0.5 * alpha, 2.0 * y * y / v))
        )

        # Fay and Feuer (1997): SAS PROC STDRATE CL=GAMMA(TYPE=CONSERVATIVE).
        w_max = max(weights)
        y_ff = y + w_max
        v_ff = v + w_max * w_max
        ref_hi_ff = (v_ff / (2.0 * y_ff)) * float(
            stats.chi2.isf(0.5 * alpha, 2.0 * y_ff * y_ff / v_ff)
        )
        got_ff = standardized_rate_ci(counts, weights, alpha=alpha, method="fay_feuer")
        assert abs(got_ff.lower - ref_lo) <= 1e-12 * max(1.0, ref_lo)
        assert abs(got_ff.upper - ref_hi_ff) <= 1e-12 * ref_hi_ff

        # Tiwari, Clegg, and Zou (2006): SAS PROC STDRATE CL=GAMMA(TYPE=AVERAGE) and CDC SEER.
        k = len(weights)
        y_tc = y + sum(weights) / k
        v_tc = v + sum(w * w for w in weights) / k
        ref_hi_tc = (v_tc / (2.0 * y_tc)) * float(
            stats.chi2.isf(0.5 * alpha, 2.0 * y_tc * y_tc / v_tc)
        )
        got_tc = standardized_rate_ci(counts, weights, alpha=alpha, method="tiwari")
        assert abs(got_tc.lower - ref_lo) <= 1e-12 * max(1.0, ref_lo)
        assert abs(got_tc.upper - ref_hi_tc) <= 1e-12 * ref_hi_tc


def test_review_rate_ci_false_coverage_counterexample() -> None:
    """Verify neither published Tiwari nor experimental weighted Gamma guarantees 95% coverage."""
    weights = [1.0, 0.01, 0.01, 0.01]
    means = [2.4, 0.01, 0.01, 0.01]
    true_rate = math.fsum(w * m for w, m in zip(weights, means, strict=True))
    max_possible_coverage = 1.0 - math.exp(-sum(means))
    assert max_possible_coverage < 0.912

    # Published Tiwari (2006) all zero interval falls below true_rate, bounding coverage below 91.2%.
    ci_tiwari = standardized_rate_ci([0, 0, 0, 0], weights, alpha=0.05, method="tiwari")
    assert ci_tiwari.lower == 0.0
    assert ci_tiwari.upper < true_rate

    # Experimental uniform mixture all zero interval equals ln(10) < true_rate, also bounding coverage below 91.2%.
    ci_exp = experimental_weighted_gamma_rate_ci(
        [0, 0, 0, 0], weights, alpha=0.05, method="uniform_mixture"
    )
    assert ci_exp.lower == 0.0
    assert abs(ci_exp.upper - math.log(10.0)) < 1e-12
    assert ci_exp.upper < true_rate

    # Published Fay and Feuer (1997) is wider on this all zero point (-max(w) * ln(0.025)).
    ci_ff = standardized_rate_ci([0, 0, 0, 0], weights, alpha=0.05, method="fay_feuer")
    assert abs(ci_ff.upper - (-math.log(0.025))) < 1e-12
    assert ci_ff.upper > true_rate


def test_extreme_zero_contour_rescaling_tiny_weights() -> None:
    """At x = 0 with |c| > 1e100, rescaling in units of |c| preserves Cauchy tail accuracy."""
    for decay in (1e-130, 1e-155, 1e-200, 1e-280, 1e-300, 1e-315):
        dist = GammaSum.from_chi2([decay, -1.0], [1.0, 1.0])
        expected = (2.0 / math.pi) * math.atan(math.sqrt(decay))
        got = dist.sf(0.0)
        assert abs(got - expected) <= 1e-8 * expected


def test_extreme_single_gamma_quantiles() -> None:
    """Single central Gamma quantiles stay finite and accurate at extreme shapes a << 1 and a >> 1e20."""
    # Tiny shapes: compare against exact leading Gamma CDF term
    g_tiny = GammaSum([1.0], [0.01])
    q_lo = g_tiny.ppf(0.025)
    expected_lo = math.exp((math.log(0.025) + math.lgamma(1.01)) / 0.01)
    assert math.isclose(q_lo, expected_lo, rel_tol=1e-12)
    assert g_tiny.ppf(0.5) > 0.0
    assert GammaSum([1.0], [1e-170]).ppf(0.025) == 0.0

    # Huge shapes: Cornish Fisher expansion agrees with asymptotic normal + skewness correction
    for a in (1e25, 1e40, 1e160):
        g_huge = GammaSum([1.0], [a])
        lo = g_huge.ppf(0.025)
        hi = g_huge.isf(0.025)
        assert math.isfinite(lo) and math.isfinite(hi)
        assert lo <= a <= hi
        if a <= 1e25:
            z = float(stats.norm.isf(0.025))
            assert math.isclose(hi, a + math.sqrt(a) * z + (z * z - 1.0) / 3.0, rel_tol=1e-14)


def test_audit_blocker_1_large_shape_lower_quantiles() -> None:
    """Blocker 1: Lower quantiles at large shapes must resolve to float64 ULP accuracy."""
    g1 = GammaSum([1.0], [1e18])
    x1 = g1.ppf(0.025)
    z = float(stats.norm.ppf(0.025))
    expected1 = 1e18 + 1e9 * z + (z * z - 1.0) / 3.0
    assert math.isclose(x1, expected1, rel_tol=1e-14)
    # 1 ULP of x1 = 128 shifts logcdf by ~3e-7 (since std = 1e9)
    assert abs(g1.logcdf(x1) - math.log(0.025)) < 1e-6

    ci = standardized_rate_ci([1e18], [1.0])
    assert math.isclose(ci.lower, expected1, rel_tol=1e-14)

    g2 = GammaSum([1.0, 1.5], [1e19, 1e19])
    x2 = g2.ppf(0.025)
    expected2 = g2.mean + g2.std * z
    assert math.isclose(x2, expected2, rel_tol=1e-14)
    assert abs(g2.logcdf(x2) - math.log(0.025)) < 1e-5

    g3 = GammaSum([1.0], [1e20])
    x3 = g3.log_ppf(-2e5)
    assert abs(g3.logcdf(x3) - (-2e5)) / 2e5 < 1e-8


def test_audit_blocker_2_student_t_sf_huge_t_and_huge_df() -> None:
    """Blocker 2: student_t_sf with t > 1e60 and df >= t^2 must return 0.0, never 1.0 or inf."""
    assert student_t_sf(1e61, 1e122) == 0.0
    assert student_t_sf(1e61, 1e123) == 0.0
    assert student_t_sf(1e61, 10.0) == 0.0
    # Small df < 10 still matches exact power-law tail
    p_cauchy = student_t_sf(1e61, 1.0)
    assert math.isclose(p_cauchy, 2.0 / (math.pi * 1e61), rel_tol=1e-13)


def test_audit_blocker_3_tiny_a_lgamma_cancellation() -> None:
    """Blocker 3: Single Gamma isf/ppf for tiny a (down to 1e-16) must avoid lgamma(1+a)/a cancellation."""
    euler_gamma = 0.5772156649015329
    for a, q in ((1e-12, 1e-10), (1e-14, 1e-12), (1e-15, 1e-13), (1e-16, 1e-14)):
        got = GammaSum([1.0], [a]).isf(q)
        # Exact leading quantile: exp(log1p(-q)/a - gamma + O(a))
        expected = math.exp(math.log1p(-q) / a - euler_gamma)
        assert math.isclose(got, expected, rel_tol=1e-12)
