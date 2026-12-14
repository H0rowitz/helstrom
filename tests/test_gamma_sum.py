"""Comprehensive ground-truth and adversarial tests for GammaSum / gamma_sum_* / chi2_sum_*."""

from __future__ import annotations

import math
import random

import mpmath as mp
import pytest
from scipy import stats

from helstrom._math_utils import log1mexp
from helstrom.gamma_sum import (
    GammaSum,
    chi2_sum_cdf,
    chi2_sum_isf,
    chi2_sum_logcdf,
    chi2_sum_logpdf,
    chi2_sum_logsf,
    chi2_sum_pdf,
    chi2_sum_ppf,
    chi2_sum_sf,
    gamma_sum_isf,
    gamma_sum_logcdf,
    gamma_sum_logpdf,
    gamma_sum_logsf,
    gamma_sum_ppf,
)


def _assert_rel(got: float, expected: float, tol: float = 1e-13) -> None:
    if expected == 0.0:
        assert abs(got) <= tol
    else:
        assert abs(got - expected) <= tol * abs(expected)


def _assert_log_rel(got: float, expected: float, tol: float = 1e-13) -> None:
    """Assert relative error on log-probability (matches prob rel error near 0)."""
    assert abs(got - expected) <= tol * max(1.0, abs(expected))


def _mp_bromwich_logsf(
    x: float,
    weights: list[float],
    shapes: list[float],
    *,
    noncentral: list[float] | None = None,
    sigma: float = 0.0,
    dps: int = 35,
) -> float:
    """High-precision mpmath Bromwich contour integral for P(Q > x)."""
    mp.mp.dps = dps
    n_terms = len(weights)
    bs_in = [0.0] * n_terms if noncentral is None else noncentral
    var = sum(w * w * (a + 2.0 * b) for w, a, b in zip(weights, shapes, bs_in)) + sigma * sigma
    scale = mp.sqrt(mp.mpf(var))
    mx = mp.mpf(x) / scale
    mws = [mp.mpf(w) / scale for w in weights]
    mas = [mp.mpf(a) for a in shapes]
    mbs = [mp.mpf(b) for b in bs_in]
    msig2 = (mp.mpf(sigma) / scale) ** 2

    s_max = min((1 / w for w in mws if w > 0), default=mp.inf)
    s_min = max((1 / w for w in mws if w < 0), default=-mp.inf)
    mu = sum(w * (a + b) for w, a, b in zip(mws, mas, mbs))

    def kp(s: mp.mpf) -> mp.mpf:
        val = msig2 * s
        for w, a, b in zip(mws, mas, mbs):
            d = 1 - w * s
            val += a * w / d + b * w / (d * d)
        return val

    upper = mx >= mu
    if upper:
        lo = mp.mpf(0)
        hi = mp.mpf("0.5") * s_max if mp.isfinite(s_max) else max(mp.mpf(1), mx - mu)
        while kp(hi) < mx:
            lo = hi
            hi = mp.mpf("0.5") * (hi + s_max) if mp.isfinite(s_max) else hi * 2
        c = mp.findroot(lambda s: kp(s) - mx, (lo, hi), solver="anderson")
        c = max(c, min(mp.mpf("0.25"), mp.mpf("0.5") * s_max))
    else:
        hi = mp.mpf(0)
        lo = mp.mpf("0.5") * s_min if mp.isfinite(s_min) else -max(mp.mpf(1), mu - mx)
        while kp(lo) > mx:
            hi = lo
            lo = mp.mpf("0.5") * (lo + s_min) if mp.isfinite(s_min) else lo * 2
        c = mp.findroot(lambda s: kp(s) - mx, (lo, hi), solver="anderson")
        c = min(c, -min(mp.mpf("0.25"), mp.mpf("0.5") * abs(s_min)))

    def k_complex(s: mp.mpc) -> mp.mpc:
        val = mp.mpf("0.5") * msig2 * s * s
        for w, a, b in zip(mws, mas, mbs):
            d = 1 - w * s
            val += -a * mp.log(d) + b * (1 / d - 1)
        return val

    psi0 = k_complex(mp.mpc(c, 0)) - c * mx

    def integrand(t: mp.mpf) -> mp.mpf:
        s = mp.mpc(c, t)
        val = mp.exp(k_complex(s) - s * mx - psi0) / s
        return mp.re(val) if upper else -mp.re(val)

    total_a = sum(mas)
    if total_a >= 10:
        integral = mp.quad(integrand, [0, 12])
    else:
        integral = mp.quad(integrand, [0, 1, 10, 100, mp.inf])
    log_tail = mp.re(psi0) + mp.log(integral / mp.pi)
    if upper:
        return float(log_tail)
    return float(mp.log(-mp.expm1(log_tail)))


@pytest.mark.parametrize("df", [0.5, 1.0, 2.0, 5.0, 100.0, 10000.0, 1e6])
def test_single_chi2_against_scipy_and_mpmath(df: float) -> None:
    mp.mp.dps = 50
    sd = math.sqrt(2.0 * df)
    # Test left tail, near mean, moderate right tail, and extreme right tail
    points = [max(1e-4 * df, df - 4.0 * sd), df, df + 3.0 * sd, df + 10.0 * sd]
    if df <= 10.0:
        points.append(1e-6)
    for x in points:
        if df < 10000.0:
            exp_logsf = float(stats.chi2.logsf(x, df))
            exp_logcdf = float(stats.chi2.logcdf(x, df))
            exp_logpdf = float(stats.chi2.logpdf(x, df))
            tol = 1e-13
        else:
            # Stirling / mpmath exact incomplete gamma for df >= 10000 (avoids scipy cancellation)
            ma = mp.mpf(df) / 2
            my = mp.mpf(x) / 2
            exp_logsf = float(mp.log(mp.gammainc(ma, my, mp.inf) / mp.gamma(ma)))
            exp_logcdf = float(mp.log(mp.gammainc(ma, 0, my) / mp.gamma(ma)))
            exp_logpdf = float((ma - 1) * mp.log(my) - my - mp.loggamma(ma) - mp.log(2))
            tol = 1e-13 if df <= 10000.0 else 1e-12

        _assert_log_rel(chi2_sum_logsf(x, [1.0], [df]), exp_logsf, tol)
        _assert_log_rel(chi2_sum_logcdf(x, [1.0], [df]), exp_logcdf, tol)
        _assert_log_rel(chi2_sum_logpdf(x, [1.0], [df]), exp_logpdf, tol)
        _assert_rel(chi2_sum_sf(x, [1.0], [df]), math.exp(exp_logsf), max(tol, 1e-12))
        _assert_rel(chi2_sum_cdf(x, [1.0], [df]), math.exp(exp_logcdf), max(tol, 1e-12))
        _assert_rel(chi2_sum_pdf(x, [1.0], [df]), math.exp(exp_logpdf), max(tol, 1e-12))

    for p in [1e-12, 1e-4, 0.5, 0.99, 1.0 - 1e-12]:
        got_ppf = chi2_sum_ppf(p, [1.0], [df])
        if df <= 10000.0:
            exp_ppf = float(stats.chi2.ppf(p, df))
            _assert_rel(got_ppf, exp_ppf, 1e-12)
        else:
            _assert_rel(chi2_sum_cdf(got_ppf, [1.0], [df]), p, 1e-12)

        got_isf = chi2_sum_isf(p, [1.0], [df])
        if df <= 10000.0:
            exp_isf = float(stats.chi2.isf(p, df))
            _assert_rel(got_isf, exp_isf, 1e-12)
        else:
            _assert_rel(chi2_sum_sf(got_isf, [1.0], [df]), p, 1e-12)


def test_huge_chi2_stirling_df_1e9() -> None:
    mp.mp.dps = 50
    for df in [1e6, 1e9]:
        ma = mp.mpf(df) / 2
        for z in [-5.0, 0.0, 5.0]:
            x = df + z * math.sqrt(2.0 * df)
            my = mp.mpf(x) / 2
            exp_logpdf = float((ma - 1) * mp.log(my) - my - mp.loggamma(ma) - mp.log(2))
            _assert_rel(chi2_sum_logpdf(x, [1.0], [df]), exp_logpdf, 1e-12)
            # Complement + quantile roundtrip
            lsf = chi2_sum_logsf(x, [1.0], [df])
            lcdf = chi2_sum_logcdf(x, [1.0], [df])
            assert abs(math.exp(lsf) + math.exp(lcdf) - 1.0) < 1e-13


def test_symmetric_exponential_difference_laplace() -> None:
    # 2 * Exp(1) - 2 * Exp(1) = Laplace(0, scale=2)
    dist = GammaSum([2.0, -2.0], [1.0, 1.0])
    for x in [0.0, 1e-12, 0.5, 10.0, 50.0, 200.0, 1000.0]:
        expected_logsf = -math.log(2.0) - 0.5 * x
        expected_logpdf = -math.log(4.0) - 0.5 * x
        _assert_rel(dist.logsf(x), expected_logsf, 1e-13)
        if x > 0.0:
            _assert_rel(dist.logpdf(x), expected_logpdf, 1e-13)
        _assert_rel(dist.logcdf(-x), expected_logsf, 1e-13)


def test_hypoexponential_distinct_weights() -> None:
    mp.mp.dps = 50
    ws = [1.0, 2.5, 4.0, 7.5]
    shapes = [1.0, 1.0, 1.0, 1.0]
    mws = [mp.mpf(w) for w in ws]

    def exact_logsf(x: float) -> float:
        mx = mp.mpf(x)
        total = mp.mpf(0)
        for i, wi in enumerate(mws):
            coef = mp.mpf(1)
            for j, wj in enumerate(mws):
                if i != j:
                    coef *= wi / (wi - wj)
            total += coef * mp.exp(-mx / wi)
        return float(mp.log(total))

    for x in [0.5, 5.0, 25.0, 100.0, 300.0]:
        _assert_rel(gamma_sum_logsf(x, ws, shapes), exact_logsf(x), 1e-13)


@pytest.mark.parametrize("a", [0.2, 0.5, 1.5])
def test_symmetric_gamma_difference_bessel_k(a: float) -> None:
    mp.mp.dps = 25
    ma = mp.mpf(a)
    norm_const = mp.sqrt(mp.pi) * mp.gamma(ma)

    def bessel_pdf(t: mp.mpf) -> mp.mpf:
        at = abs(t)
        return (at / 2) ** (ma - mp.mpf("0.5")) * mp.besselk(ma - mp.mpf("0.5"), at) / norm_const

    for x in [0.5, 3.0, 12.0]:
        mx = mp.mpf(x)
        exp_pdf = float(mp.log(bessel_pdf(mx)))
        exp_sf = float(mp.log(mp.quad(bessel_pdf, [mx, mx + 50])))
        _assert_rel(gamma_sum_logpdf(x, [1.0, -1.0], [a, a]), exp_pdf, 1e-13)
        _assert_rel(gamma_sum_logsf(x, [1.0, -1.0], [a, a]), exp_sf, 1e-13)


def test_chi2_2_plus_normal() -> None:
    mp.mp.dps = 50
    for x in [-3.0, 0.0, 2.0, 10.0, 40.0]:
        mx = mp.mpf(x)
        sf_n = mp.mpf("0.5") * mp.erfc(mx / mp.sqrt(2))
        cdf_n = mp.mpf("0.5") * mp.erfc(-(mx - mp.mpf("0.5")) / mp.sqrt(2))
        exact_sf = sf_n + mp.exp(-mx / 2 + mp.mpf("0.125")) * cdf_n
        expected = float(mp.log(exact_sf))
        _assert_rel(chi2_sum_logsf(x, [1.0], [2.0], sigma=1.0), expected, 1e-13)


@pytest.mark.parametrize(
    ("df", "nc"),
    [(1.0, 2.0), (1.0, 100.0), (1.0, 1e4), (3.0, 5.0), (20.0, 50.0)],
)
def test_noncentral_chi2_against_scipy(df: float, nc: float) -> None:
    mean = df + nc
    sd = math.sqrt(2.0 * (df + 2.0 * nc))
    xs = [max(0.05, mean - 3.0 * sd), mean, mean + 3.0 * sd, mean + 8.0 * sd]
    for x in xs:
        exp_lsf = float(stats.ncx2.logsf(x, df, nc))
        exp_lcdf = float(stats.ncx2.logcdf(x, df, nc))
        exp_lpdf = float(stats.ncx2.logpdf(x, df, nc))
        if math.isfinite(exp_lsf) and exp_lsf > -700:
            _assert_rel(chi2_sum_logsf(x, [1.0], [df], nc=[nc]), exp_lsf, 1e-12)
        if math.isfinite(exp_lcdf) and exp_lcdf > -700:
            _assert_rel(chi2_sum_logcdf(x, [1.0], [df], nc=[nc]), exp_lcdf, 1e-12)
        if math.isfinite(exp_lpdf) and exp_lpdf > -700:
            _assert_rel(chi2_sum_logpdf(x, [1.0], [df], nc=[nc]), exp_lpdf, 1e-12)


def test_pure_normal_extreme_tail() -> None:
    mp.mp.dps = 50
    sigma = 3.5
    for z in [-100.0, -10.0, 0.0, 10.0, 100.0]:
        x = sigma * z
        mz = mp.mpf(z)
        exp_lsf = float(mp.log(mp.mpf("0.5") * mp.erfc(mz / mp.sqrt(2))))
        exp_lcdf = float(mp.log(mp.mpf("0.5") * mp.erfc(-mz / mp.sqrt(2))))
        _assert_rel(gamma_sum_logsf(x, [], [], sigma=sigma), exp_lsf, 1e-13)
        _assert_rel(gamma_sum_logcdf(x, [], [], sigma=sigma), exp_lcdf, 1e-13)
    assert gamma_sum_ppf(0.5, [], [], sigma=sigma) == 0.0
    _assert_rel(
        gamma_sum_isf(1e-12, [], [], sigma=sigma), sigma * float(stats.norm.isf(1e-12)), 1e-13
    )


def test_extreme_weight_ratios_and_scale_invariance() -> None:
    # Scale invariance: scaling weights by 1e-8 or 1e8 leaves probabilities invariant at scaled x
    ws = [1.5, -0.7, 2.3]
    shapes = [1.2, 0.8, 3.0]
    for scale in [1e-8, 1e8]:
        ws_scaled = [w * scale for w in ws]
        for x in [-2.0, 0.0, 4.0, 15.0]:
            _assert_rel(
                gamma_sum_logsf(x * scale, ws_scaled, shapes),
                gamma_sum_logsf(x, ws, shapes),
                1e-13,
            )

    # Extreme weight ratios [1e6, 1.0] and [1e6, -1e-6]:
    # Exact analytical forms via 1e6*Exp(1) +/- small Gamma(2):
    # P(1e6*E + G2 > 5e6) = exp(-5) * (1 - 1e-6)^(-2) (+ O(exp(-5e6)))
    p1 = gamma_sum_logsf(5e6, [1e6, 1.0], [1.0, 2.0])
    p1_ref = -5.0 - 2.0 * math.log1p(-1e-6)
    _assert_rel(p1, p1_ref, 1e-13)

    # P(1e6*E - 1e-6*G2 > 3e6) = E[exp(-(3e6 + 1e-6*G2)/1e6)] = exp(-3) * (1 + 1e-12)^(-2)
    p2 = gamma_sum_logsf(3e6, [1e6, -1e-6], [1.0, 2.0])
    p2_ref = -3.0 - 2.0 * math.log1p(1e-12)
    _assert_rel(p2, p2_ref, 1e-13)

    # Also test [1e6, -1e-6] with non-unit shape [1.5, 2.0] via scale invariance
    _assert_rel(
        gamma_sum_logsf(3e6, [1e6, -1e-6], [1.5, 2.0]),
        gamma_sum_logsf(3.0, [1.0, -1e-12], [1.5, 2.0]),
        1e-13,
    )


def test_duplicate_zero_and_all_negative_weights() -> None:
    d_raw = GammaSum([1.0, 0.0, 1.0, -2.0], [2.0, 5.0, 3.0, 1.0])
    d_merged = GammaSum([1.0, -2.0], [5.0, 1.0])
    assert d_raw.reduced.ws == d_merged.reduced.ws
    assert d_raw.reduced.as_ == d_merged.reduced.as_
    for x in [-5.0, 0.0, 3.0, 12.0]:
        assert d_raw.logsf(x) == d_merged.logsf(x)
        assert d_raw.logpdf(x) == d_merged.logpdf(x)

    d_neg = GammaSum([-1.0, -3.0], [2.0, 4.0])
    d_pos = GammaSum([1.0, 3.0], [2.0, 4.0])
    assert d_neg.support == "negative"
    assert d_pos.support == "positive"
    for x in [0.5, 5.0, 20.0, 60.0]:
        _assert_rel(d_neg.logcdf(-x), d_pos.logsf(x), 1e-14)
        _assert_rel(d_neg.logsf(-x), d_pos.logcdf(x), 1e-14)
        _assert_rel(d_neg.logpdf(-x), d_pos.logpdf(x), 1e-14)


def test_points_near_mean_and_zero() -> None:
    # Near mean across small, medium, huge a
    for a in [0.3, 5.0, 1e6]:
        d = GammaSum([1.0], [a])
        mu = d.mean
        for dx in [-1e-12 * max(1.0, mu), 0.0, 1e-12 * max(1.0, mu)]:
            lsf = d.logsf(mu + dx)
            lcdf = d.logcdf(mu + dx)
            assert math.isfinite(lsf) and math.isfinite(lcdf)
            assert abs(math.exp(lsf) + math.exp(lcdf) - 1.0) < 1e-13

    # Near 0 for positive support
    d_pos = GammaSum([1.0, 2.0], [0.4, 0.6])
    assert d_pos.logcdf(0.0) == -math.inf
    assert d_pos.logsf(0.0) == 0.0
    assert d_pos.logcdf(-1.0) == -math.inf
    assert d_pos.logsf(-1.0) == 0.0
    assert d_pos.logpdf(-1.0) == -math.inf
    # total_a == 1.0 at x == 0
    _assert_rel(d_pos.logpdf(0.0), -0.6 * math.log(2.0), 1e-14)
    for x in [1e-6, 1e-12]:
        assert math.isfinite(d_pos.logcdf(x))
        assert d_pos.logsf(x) <= 0.0

    # Positive with total_a < 1 and total_a > 1 at 0
    assert GammaSum([1.0], [0.5]).logpdf(0.0) == math.inf
    assert GammaSum([1.0], [1.5]).logpdf(0.0) == -math.inf

    # Near 0 for mixed-sign support (with total_a <= 1 vs > 1)
    d_mix_sing = GammaSum([1.0, -1.0], [0.5, 0.5])
    assert d_mix_sing.logpdf(0.0) == math.inf
    for x in [-1e-12, 0.0, 1e-12]:
        assert abs(math.exp(d_mix_sing.logsf(x)) + math.exp(d_mix_sing.logcdf(x)) - 1.0) < 1e-12

    d_mix_smooth = GammaSum([1.0, -2.0], [1.2, 0.8])
    for x in [-1e-12, 0.0, 1e-12]:
        assert math.isfinite(d_mix_smooth.logpdf(x))
        assert abs(math.exp(d_mix_smooth.logsf(x)) + math.exp(d_mix_smooth.logcdf(x)) - 1.0) < 1e-13


def test_many_terms_50_mixed_sign_against_mpmath() -> None:
    rng = random.Random(42)
    ws = [rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 3.0) for _ in range(50)]
    shapes = [rng.uniform(0.3, 2.5) for _ in range(50)]
    d = GammaSum(ws, shapes)
    for x in [d.mean - 3.0 * d.std, d.mean, d.mean + 4.0 * d.std]:
        got = d.logsf(x)
        ref = _mp_bromwich_logsf(x, ws, shapes, dps=25)
        _assert_rel(got, ref, 1e-12)


def test_complement_identity() -> None:
    distributions = [
        GammaSum([1.0, 2.0], [0.5, 1.5]),
        GammaSum([1.0, -0.5], [2.0, 3.0]),
        GammaSum([1.5, -0.8], [1.0, 2.0], noncentral=[0.5, 1.0], sigma=0.7),
    ]
    for d in distributions:
        for z in [-2.0, 0.0, 2.0]:
            x = d.mean + z * d.std
            if d.support == "positive" and x <= 0.0:
                continue
            c = d.cdf(x)
            s = d.sf(x)
            assert abs((c + s) - 1.0) < 1e-14
            assert abs(log1mexp(d.logsf(x)) - d.logcdf(x)) <= 1e-12 * max(1.0, abs(d.logcdf(x)))


@pytest.mark.parametrize(
    "dist",
    [
        GammaSum([1.0, 2.5], [0.7, 2.3]),
        GammaSum([-1.0, -3.0], [1.5, 2.5]),
        GammaSum([2.0, -1.5], [1.2, 0.9]),
        GammaSum([1.5, -0.5], [1.0, 2.0], noncentral=[2.0, 0.5]),
        GammaSum([1.0, -0.7], [1.5, 1.0], sigma=1.2),
    ],
)
def test_quantile_roundtrips(dist: GammaSum) -> None:
    probs = [1e-15, 1e-10, 1e-5, 0.01, 0.5, 0.99, 1.0 - 1e-10]
    for p in probs:
        x_p = dist.ppf(p)
        if p <= 0.5:
            _assert_rel(dist.cdf(x_p), p, 1e-12)
        else:
            _assert_rel(dist.sf(x_p), 1.0 - p, 1e-12)

        x_q = dist.isf(p)
        if p <= 0.5:
            _assert_rel(dist.sf(x_q), p, 1e-12)
        else:
            _assert_rel(dist.cdf(x_q), 1.0 - p, 1e-12)


def test_point_mass_and_boundary_and_validation() -> None:
    pt = GammaSum([0.0, 1.0], [1.0, 0.0])
    assert pt.support == "point"
    assert pt.logcdf(-0.1) == -math.inf
    assert pt.logcdf(0.0) == 0.0
    assert pt.logsf(-0.1) == 0.0
    assert pt.logsf(0.0) == -math.inf
    assert pt.logpdf(0.0) == math.inf
    assert pt.logpdf(1.0) == -math.inf
    assert pt.ppf(0.3) == 0.0
    assert pt.isf(0.3) == 0.0

    # Immutability
    d = GammaSum([1.0], [2.0])
    with pytest.raises(AttributeError):
        d.foo = 1  # type: ignore[attr-defined]

    # Infinity boundaries
    d_pos = GammaSum([1.0], [2.0])
    assert d_pos.cdf(math.inf) == 1.0
    assert d_pos.sf(math.inf) == 0.0
    assert d_pos.pdf(math.inf) == 0.0
    assert d_pos.ppf(0.0) == 0.0
    assert d_pos.ppf(1.0) == math.inf
    assert d_pos.isf(0.0) == math.inf
    assert d_pos.isf(1.0) == 0.0

    d_real = GammaSum([1.0, -1.0], [2.0, 2.0])
    assert d_real.cdf(-math.inf) == 0.0
    assert d_real.sf(-math.inf) == 1.0
    assert d_real.pdf(-math.inf) == 0.0
    assert d_real.ppf(0.0) == -math.inf
    assert d_real.ppf(1.0) == math.inf

    # Validation errors
    with pytest.raises(ValueError):
        GammaSum([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        GammaSum([1.0], [1.0], noncentral=[0.0, 0.0])
    with pytest.raises(ValueError):
        GammaSum([1.0], [-1.0])
    with pytest.raises(ValueError):
        GammaSum([1.0], [1.0], noncentral=[-0.5])
    with pytest.raises(ValueError):
        GammaSum([1.0], [1.0], sigma=-0.1)
    with pytest.raises(ValueError):
        GammaSum([1.0], [0.0], noncentral=[1.0])
    with pytest.raises(ValueError):
        GammaSum([math.nan], [1.0])
    with pytest.raises(ValueError):
        GammaSum([math.inf], [1.0])
    with pytest.raises(ValueError):
        d_pos.sf(math.nan)
    with pytest.raises(ValueError):
        d_pos.ppf(-0.01)
    with pytest.raises(ValueError):
        d_pos.ppf(1.01)
    with pytest.raises(ValueError):
        d_pos.isf(math.nan)
