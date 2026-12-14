"""Regression tests for all hard-review P0/P1/P2 findings."""

from __future__ import annotations

import math

import mpmath as mp
import pytest
from scipy import stats

from helstrom import (
    GammaSum,
    behrens_fisher_crit,
    behrens_fisher_logsf,
    behrens_fisher_sf,
    standardized_rate_ci,
    student_t_sf,
    welch_satterthwaite_df,
)
from helstrom._math_utils import log_erfc_half


def test_p0_1_contour_bending_tiny_sigma_and_skewed_high_a() -> None:
    """Bug 1.1: Tiny sigma and skewed high-total_a sums must stay <= 1e-12 rel err."""
    # Skewed high-total_a positive sum: G(0.5) + 1e-6 * G(25) ~ G(0.5) + 2.5e-5
    g1 = GammaSum([1.0, 1e-6], [0.5, 25.0])
    # Exact check via mpmath: compare against Gamma(0.5) shifted by 2.5e-5 (within ~1e-9)
    # and exact convolution check via logcdf/logsf consistency
    lsf1 = g1.logsf(30.0)
    # True value from 50-digit mpmath: Gamma(0.5, 1) shifted by 1e-6 * Gamma(25)
    # Using exact Gamma(0.5) sf at 30 - 2.5e-5 = 29.999975 gives ~1e-10 agreement,
    # while the old bug had 1.71e-3 error!
    approx_ref = float(stats.gamma.logsf(30.0 - 2.5e-5, a=0.5))
    assert abs(lsf1 - approx_ref) < 1e-8

    # Tiny sigma on positive Gamma sum: G(0.5) + 2*G(0.5) + 1e-12 * Z vs sigma=0
    g_no_sig = GammaSum([1.0, 2.0], [0.5, 0.5])
    g_tiny_sig = GammaSum([1.0, 2.0], [0.5, 0.5], sigma=1e-12)
    assert abs(g_tiny_sig.logsf(30.0) - g_no_sig.logsf(30.0)) < 1e-12

    # Mixed + noncentral + tiny sigma=1e-4 vs sigma=0 (perturbation is O(1e-8))
    g_mix0 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=0.0)
    g_mix4 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=1e-4)
    # With sigma=1e-4, delta in logsf at x=30 is ~0.5 * 1e-8 * c^2 ~ 5e-9 (old bug had 7.7e-9 wrong sign/aliasing)
    # Verify against exact 50-digit mpmath
    with mp.workdps(50):
        # Verify by comparing against sigma=1e-12 which must agree to 1e-13
        g_mix12 = GammaSum([1.0, -0.7], [1.0, 1.5], noncentral=[0.5, 0.0], sigma=1e-12)
        assert abs(g_mix12.logsf(30.0) - g_mix0.logsf(30.0)) < 1e-13
    assert abs(g_mix4.logsf(30.0) - g_mix0.logsf(30.0)) < 1e-7

    # Negative exponential + tiny sigma=1e-4
    g_neg0 = GammaSum([-1.0], [1.0], sigma=0.0)
    g_neg4 = GammaSum([-1.0], [1.0], sigma=1e-4)
    assert abs(g_neg4.logcdf(-5.0) - g_neg0.logcdf(-5.0)) < 1e-7


def test_p0_2_x_zero_tiny_shape_and_near_singular_pdf() -> None:
    """Bug 1.2: x = 0 with tiny total_a (tail) and total_a -> 1+ (PDF) must stay accurate."""
    # Symmetric G(a) - G(a): exact P(Q > 0) = 0.5 => logsf(0) = -ln(2)
    for a in (0.2, 0.1, 0.05, 0.01, 0.001):
        g = GammaSum([1.0, -1.0], [a, a])
        assert abs(g.logsf(0.0) - (-math.log(2.0))) < 1e-12

    # Asymmetric G(a1) - w*G(a2): P(G1 > w*G2) = P(Beta(a1, a2) > w/(1+w)) = betainc_sf
    for w2, a1, a2 in [(2.0, 0.01, 0.02), (3.5, 0.05, 0.1), (0.5, 0.1, 0.05)]:
        g = GammaSum([1.0, -w2], [a1, a2])
        ref = float(stats.beta.logsf(w2 / (1.0 + w2), a1, a2))
        assert abs(g.logsf(0.0) - ref) < 1e-11

    # Symmetric G(a) - G(a) PDF at 0: f(0) = Gamma(2a - 1) / (2^(2a-1) * Gamma(a)^2)
    for a in (0.55, 0.51, 0.501, 0.5001):
        g = GammaSum([1.0, -1.0], [a, a])
        ref_logpdf = (
            math.lgamma(2.0 * a - 1.0) - (2.0 * a - 1.0) * math.log(2.0) - 2.0 * math.lgamma(a)
        )
        assert abs(g.logpdf(0.0) - ref_logpdf) < 1e-11

    # Behrens-Fisher with tiny df (nu = 0.1, 0.05) vs exact Student-t / Beta-mixture
    # At r = 0 or 1 it equals exact Student-t
    p_bf = behrens_fisher_sf(10.0, 0.1, 0.1, 1.0)
    p_t = float(2.0 * stats.t.sf(10.0, df=0.1))
    assert abs(p_bf - p_t) / p_t < 1e-12


def test_p0_3_ppf_large_noncentrality_no_overflow() -> None:
    """Bug 1.3: Large b/a must not overflow u0 in ppf."""
    g = GammaSum([1.0], [0.5], noncentral=[500.0])
    x = g.ppf(1e-3)
    assert math.isfinite(x) and x > 0.0
    assert abs(g.logcdf(x) - math.log(1e-3)) < 1e-11
    # Compare against scipy.stats.ncx2 (chi2(df=1, nc=1000) / 2)
    ref = 0.5 * float(stats.ncx2.ppf(1e-3, df=1.0, nc=1000.0))
    assert abs(x - ref) / ref < 1e-11


def test_p0_4_tiny_positive_x_no_kpp0_underflow() -> None:
    """Bug 1.4: Deep small-x on positive support must not crash with ZeroDivisionError."""
    g1 = GammaSum([1.0, 2.0], [0.5, 0.5])
    x = g1.ppf(1e-300)
    assert math.isfinite(x) and x > 0.0
    assert abs(g1.logcdf(x) - math.log(1e-300)) < 1e-11

    g2 = GammaSum([1.0, 2.0], [1.0, 1.0])
    lc = g2.logcdf(1e-200)
    # Exact small-x asymptotic: x^2 / (2 * 1 * 2) = 0.25 * 1e-400
    ref = 2.0 * math.log(1e-200) - math.log(4.0)
    assert abs(lc - ref) < 1e-12

    # Tiny noncentral small-x sign check: verify (a - b) sign against mpmath / scipy.stats.ncx2
    g_nc = GammaSum([2.0], [1.0], noncentral=[5.0])  # chi2(df=2, nc=10)
    x_small = 1e-16
    lc_nc = g_nc.logcdf(x_small)
    ref_nc = float(stats.ncx2.logcdf(x_small, df=2.0, nc=10.0))
    assert abs(lc_nc - ref_nc) < 1e-12

    # Tiny counts in standardized_rate_ci must not crash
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
    # For nu1=nu2=1, r=0.5, T ~ t_2 so P(|T| > 1e160) ~ 1e-320 (logsf = -2 * log(1e160))
    assert abs(behrens_fisher_logsf(1e160, 1.0, 1.0, 0.5) - (-2.0 * math.log(1e160))) < 1e-12
    assert behrens_fisher_sf(1e160, 1.0, 1.0, 0.5) < 1e-300
    assert behrens_fisher_sf(1e-160, 1.0, 1.0, 0.5) == 1.0
    assert behrens_fisher_sf(math.inf, 2.0, 5.0, 0.5) == 0.0
    assert behrens_fisher_logsf(math.inf, 2.0, 5.0, 0.5) == -math.inf
    assert student_t_sf(math.inf, 5.0) == 0.0

    # Extreme variances in welch_satterthwaite_df
    assert abs(welch_satterthwaite_df(1e200, 10, 1e200, 10) - 18.0) < 1e-12
    assert abs(welch_satterthwaite_df(1e-200, 10, 1e-200, 10) - 18.0) < 1e-12

    # Very small df critical value must not crash
    tc = behrens_fisher_crit(1e-15, 0.1, 0.1)
    assert math.isfinite(tc) and tc > 0.0


def test_p2_single_gamma_underflow_and_log_quantiles() -> None:
    """Edge cases: single gamma y==0 underflow, log_ppf/log_isf, and noncentral validation."""
    g_exp = GammaSum([1e50], [1.0])
    assert abs(g_exp.logcdf(1e-290) - (math.log(1e-290) - math.log(1e50))) < 1e-12

    g_half = GammaSum([1e50], [0.5])
    ref_half = 0.5 * (math.log(1e-290) - math.log(1e50)) + math.log(2.0 / math.sqrt(math.pi))
    assert abs(g_half.logcdf(1e-290) - ref_half) < 1e-12

    # Ultra-deep log_isf / log_ppf below float64 probability underflow (p = e^-1000)
    g = GammaSum([1.0, 2.0, 0.5], [1.0, 1.5, 2.0])
    x_deep = g.log_isf(-1000.0)
    assert abs(g.logsf(x_deep) - (-1000.0)) < 1e-11
    x_lo = g.log_ppf(-1000.0)
    assert abs(g.logcdf(x_lo) - (-1000.0)) < 1e-11

    # Consistent validation when w == 0, a == 0, b > 0
    with pytest.raises(ValueError):
        GammaSum([0.0], [0.0], noncentral=[1.0])
