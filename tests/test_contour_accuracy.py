"""Regression tests for contour accuracy across gamma plus Gaussian and tiny shape regimes."""

from __future__ import annotations

import math
import statistics
import time

import mpmath as mp
import pytest
from scipy import integrate, special, stats

from helstrom import GammaSum
from helstrom._math_utils import log_erfcx_half


def _ref_gamma_gauss_sf(w: float, a: float, sigma: float, x: float) -> float:
    """Independent reference survival probability via Gaussian integration over gammaincc."""
    z0 = x / sigma

    def integrand(z: float) -> float:
        v = (x - sigma * z) / w
        if v <= 0.0:
            return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        return float(special.gammaincc(a, v)) * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    pts = [z0] if -14.0 < z0 < 14.0 else None
    val, _ = integrate.quad(integrand, -14.0, 14.0, points=pts, epsabs=0.0, epsrel=1e-13, limit=200)
    return float(val)


def _ref_gamma_gauss_cdf(w: float, a: float, sigma: float, x: float) -> float:
    """Independent reference CDF via Gaussian integration over gammainc."""
    z0 = x / sigma
    lo = min(-14.0, z0 - 14.0)
    hi = min(14.0, z0)

    def integrand(z: float) -> float:
        v = (x - sigma * z) / w
        if v <= 0.0:
            return 0.0
        return float(special.gammainc(a, v)) * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    pts = [hi - d for d in (1e-6, 1e-3, 0.1) if hi - d > lo]
    val, _ = integrate.quad(integrand, lo, hi, points=pts, epsabs=0.0, epsrel=1e-13, limit=200)
    return float(val)


def _ref_gamma_gauss_logpdf_ibp(a: float, sigma: float, x: float) -> float:
    """Independent reference log density via integration by parts over gammaincc."""
    z0 = x / sigma
    phi_z0 = math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi)
    lo = min(-14.0, z0 - 14.0)
    hi = min(14.0, z0)

    def integrand(z: float) -> float:
        v = x - sigma * z
        if v <= 0.0:
            return z * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        return (
            float(special.gammaincc(a, v)) * z * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        )

    pts = [hi - d for d in (1e-6, 1e-3, 0.1) if hi - d > lo]
    val, _ = integrate.quad(integrand, lo, hi, points=pts, epsabs=0.0, epsrel=1e-11, limit=200)
    return math.log((phi_z0 + val) / sigma)


def _exact_signed_exp_gauss_logsf(ws: list[float], sigma: float, x: float) -> float:
    """Exact analytical log survival for distinct signed exponentials plus Gaussian."""
    with mp.workdps(60):
        mws = [mp.mpf(str(w)) for w in ws]
        msig = mp.mpf(str(sigma))
        mx = mp.mpf(str(x))
        total = mp.mpf(0)
        for i, wi in enumerate(mws):
            c_i = mp.fprod(wi / (wi - wj) for j, wj in enumerate(mws) if j != i)
            if wi > 0:
                term = mp.mpf("0.5") * mp.erfc(mx / (msig * mp.sqrt(2))) + mp.exp(
                    -mx / wi + msig**2 / (2 * wi**2)
                ) * mp.mpf("0.5") * mp.erfc(-(mx / msig - msig / wi) / mp.sqrt(2))
            else:
                u = -wi
                term = mp.mpf("0.5") * mp.erfc(mx / (msig * mp.sqrt(2))) - mp.exp(
                    mx / u + msig**2 / (2 * u**2)
                ) * mp.mpf("0.5") * mp.erfc((mx / msig + msig / u) / mp.sqrt(2))
            total += c_i * term
        return float(mp.log(total))


def test_log_erfcx_half_accuracy() -> None:
    """Verify log_erfcx_half across small, moderate, and large arguments."""
    with mp.workdps(50):
        for y in (0.0, 0.25, 1.5, 4.9, 5.0, 5.01, 10.0, 50.0, 1e4):
            my = mp.mpf(str(y))
            ref = float(my * my + mp.log(mp.mpf("0.5") * mp.erfc(my)))
            got = log_erfcx_half(y)
            assert abs(got - ref) / max(1.0, abs(ref)) < 1e-14
    assert log_erfcx_half(math.inf) == -math.inf


@pytest.mark.parametrize(
    ("a", "sigma", "x"),
    [
        (0.0001, 0.0025, 5.0),
        (0.01, 0.025, 25.0),
        (0.5, 1.0 / 6.0, 150.0),
    ],
)
def test_reported_gamma_plus_gaussian_tail_regressions(a: float, sigma: float, x: float) -> None:
    """Check the three reported gamma plus Gaussian tail failures against gammaincc quadrature."""
    dist = GammaSum([1.0], [a], sigma=sigma)
    ref_sf = _ref_gamma_gauss_sf(1.0, a, sigma, x)
    got_sf = dist.sf(x)
    got_logsf = dist.logsf(x)

    assert got_sf > 0.0
    assert abs(got_sf - ref_sf) / ref_sf < 1e-12
    assert abs(got_logsf - math.log(ref_sf)) / abs(math.log(ref_sf)) < 1e-13


@pytest.mark.parametrize(
    ("w", "a", "sigma", "x"),
    [
        (1.0, 0.0001, 0.0025, 0.01),
        (1.0, 0.0001, 0.0025, 0.0),
        (1.0, 0.0001, 0.0025, -0.01),
        (1.0, 0.01, 0.025, 0.0),
        (1.0, 0.01, 0.025, -0.05),
        (1.0, 0.5, 1.0 / 6.0, 0.5),
        (1.0, 0.5, 1.0 / 6.0, -1.0),
        (1.0, 0.5, 0.5, 400.0),
        (1.0, 0.5, 1.0, 600.0),
        (1.0, 0.0001, 1.0, -5.0),
        (1.0, 0.0001, 1.0, 0.0),
        (1.0, 0.0001, 1.0, 5.0),
        (1.0, 0.0001, 1.0, 50.0),
        (2.5, 0.001, 0.01, 30.0),
    ],
)
def test_gamma_plus_gaussian_sweep_tails_and_cdf(
    w: float, a: float, sigma: float, x: float
) -> None:
    """Validate survival and cumulative probabilities across contour switch and deep tails."""
    dist = GammaSum([w], [a], sigma=sigma)
    ref_sf = _ref_gamma_gauss_sf(w, a, sigma, x)
    got_logsf = dist.logsf(x)
    assert abs(got_logsf - math.log(ref_sf)) / max(1.0, abs(math.log(ref_sf))) < 1e-11

    if x / sigma > -10.0:
        ref_cdf = _ref_gamma_gauss_cdf(w, a, sigma, x)
        got_logcdf = dist.logcdf(x)
        assert abs(got_logcdf - math.log(ref_cdf)) / max(1.0, abs(math.log(ref_cdf))) < 1e-10


def test_contour_switch_continuity_across_rho_and_gamma_magnitude() -> None:
    """Ensure smooth accuracy across the contour bend and subtraction thresholds."""
    dist_rho = GammaSum([1.0], [0.5], sigma=1.0)
    for x in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 20.0):
        ref = math.log(_ref_gamma_gauss_sf(1.0, 0.5, 1.0, x))
        got = dist_rho.logsf(x)
        assert abs(got - ref) / max(1.0, abs(ref)) < 1e-12

    for a in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2):
        dist_sub = GammaSum([1.0], [a], sigma=0.025)
        ref = math.log(_ref_gamma_gauss_sf(1.0, a, 0.025, 25.0))
        got = dist_sub.logsf(25.0)
        assert abs(got - ref) / max(1.0, abs(ref)) < 1e-12


@pytest.mark.parametrize(
    ("a", "x"),
    [
        (1e-3, 5.0),
        (1e-4, 0.1),
        (1e-4, 5.0),
        (1e-4, 50.0),
        (1e-6, 5.0),
        (1e-8, 5.0),
        (1e-12, 5.0),
        (1e-20, 5.0),
        (1e-50, 5.0),
    ],
)
def test_tiny_shapes_without_gaussian_noise(a: float, x: float) -> None:
    """Verify tiny gamma shapes without noise reach near machine precision for tail and density."""
    dist = GammaSum([1.0], [a], sigma=0.0)
    with mp.workdps(60):
        ma = mp.mpf(str(a))
        mx = mp.mpf(str(x))
        ref_logsf = float(mp.log(mp.gammainc(ma, mx, mp.inf, regularized=True)))
        ref_logcdf = float(mp.log(mp.gammainc(ma, 0, mx, regularized=True)))
        ref_logpdf = float((ma - 1) * mp.log(mx) - mx - mp.loggamma(ma))

    assert abs(dist.logsf(x) - ref_logsf) / max(1.0, abs(ref_logsf)) < 1e-12
    assert abs(dist.logcdf(x) - ref_logcdf) / max(1.0, abs(ref_logcdf)) < 1e-12
    assert abs(dist.logpdf(x) - ref_logpdf) / max(1.0, abs(ref_logpdf)) < 1e-12


def test_tiny_shape_multicomponent_and_signed_sums() -> None:
    """Verify skewed positive and signed tiny shape sums with and without Gaussian noise."""
    g_skew = GammaSum([1.0, 1e-6], [1e-4, 25.0])
    ref_skew = float(stats.gamma.logsf(5.0 - 2.5e-5, a=1e-4))
    assert abs(g_skew.logsf(5.0) - ref_skew) < 1e-8

    g_sym = GammaSum([1.0, -1.0], [1e-5, 1e-5])
    assert abs(g_sym.logsf(0.0) - (-math.log(2.0))) < 1e-12

    g_asym = GammaSum([1.0, -2.0], [1e-5, 2e-5])
    ref_asym = float(stats.beta.logsf(2.0 / 3.0, 1e-5, 2e-5))
    assert abs(g_asym.logsf(0.0) - ref_asym) < 1e-11

    g_neg = GammaSum([-1.0], [0.0001], sigma=0.0025)
    g_pos = GammaSum([1.0], [0.0001], sigma=0.0025)
    for x in (-5.0, -0.01, 0.0, 0.01, 5.0):
        assert abs(g_neg.logcdf(-x) - g_pos.logsf(x)) < 1e-13
        assert abs(g_neg.logsf(-x) - g_pos.logcdf(x)) < 1e-13
        assert abs(g_neg.logpdf(-x) - g_pos.logpdf(x)) < 1e-13

    g_sym_noise = GammaSum([1.0, -1.0], [0.0001, 0.0001], sigma=0.0025)
    for x in (-5.0, -0.01, 0.0, 0.01, 5.0):
        assert abs(g_sym_noise.logsf(x) - g_sym_noise.logcdf(-x)) < 1e-13


def test_multicomponent_signed_exponential_and_noncentral_plus_gaussian() -> None:
    """Validate multi term signed exponentials and noncentral chi squared plus Gaussian."""
    for ws, sigma, xs in (
        ([1.0, 0.3], 0.2, (-1.0, 0.0, 5.0, 50.0, 200.0)),
        ([1.0, -0.7, 0.4], 0.15, (-50.0, -5.0, 0.0, 5.0, 150.0)),
        ([1.0, 2.5, 4.0, 0.5], 0.05, (10.0, 40.0, 200.0, 400.0)),
    ):
        dist = GammaSum(ws, [1.0] * len(ws), sigma=sigma)
        for x in xs:
            ref = _exact_signed_exp_gauss_logsf(ws, sigma, x)
            got = dist.logsf(x)
            assert abs(got - ref) / max(1.0, abs(ref)) < 1e-12

    for df, nc, sigma, x in (
        (0.002, 0.001, 0.01, 10.0),
        (1.0, 5.0, 0.2, 100.0),
        (2.0, 10.0, 0.5, 150.0),
        (1.0, 100.0, 0.1, 300.0),
    ):
        dist_nc = GammaSum.from_chi2([1.0], [df], nc=[nc], sigma=sigma)

        def integrand(
            z: float, _x: float = x, _s: float = sigma, _df: float = df, _nc: float = nc
        ) -> float:
            v = _x - _s * z
            if v <= 0.0:
                return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            return (
                float(stats.ncx2.sf(v, _df, _nc))
                * math.exp(-0.5 * z * z)
                / math.sqrt(2.0 * math.pi)
            )

        val, _ = integrate.quad(integrand, -14.0, 14.0, epsabs=0.0, epsrel=1e-12, limit=200)
        ref = math.log(val)
        got = dist_nc.logsf(x)
        assert abs(got - ref) / max(1.0, abs(ref)) < 1e-10


@pytest.mark.parametrize(
    ("a", "sigma", "x"),
    [
        (0.0001, 0.0025, 5.0),
        (0.0001, 0.0025, 0.01),
        (0.0001, 0.0025, 0.0),
        (0.0001, 0.0025, -0.01),
        (0.01, 0.025, 25.0),
        (0.01, 0.025, 0.0),
        (0.5, 1.0 / 6.0, 150.0),
        (0.5, 1.0 / 6.0, 0.5),
        (0.5, 1.0 / 6.0, -1.0),
        (0.0001, 1.0, 5.0),
        (0.0001, 1.0, -5.0),
    ],
)
def test_gamma_plus_gaussian_density_accuracy(a: float, sigma: float, x: float) -> None:
    """Validate logpdf against independent integration by parts and finite differences."""
    dist = GammaSum([1.0], [a], sigma=sigma)
    got = dist.logpdf(x)
    assert math.isfinite(got)

    lsf = dist.logsf(x)
    lcdf = dist.logcdf(x)
    eps = max(1e-7 * max(1.0, abs(x)), 1e-7 * sigma)
    if lsf <= lcdf:
        fd = (
            math.log(
                (math.exp(dist.logsf(x - eps) - lsf) - math.exp(dist.logsf(x + eps) - lsf))
                / (2.0 * eps)
            )
            + lsf
        )
    else:
        fd = (
            math.log(
                (math.exp(dist.logcdf(x + eps) - lcdf) - math.exp(dist.logcdf(x - eps) - lcdf))
                / (2.0 * eps)
            )
            + lcdf
        )
    assert abs(got - fd) / max(1.0, abs(got)) < 1e-6

    if abs(x / sigma) < 10.0:
        ref_ibp = _ref_gamma_gauss_logpdf_ibp(a, sigma, x)
        assert abs(got - ref_ibp) / max(1.0, abs(ref_ibp)) < 1e-10


def test_quantiles_round_trip_on_hard_regimes() -> None:
    """Verify ppf, isf, log_ppf, and log_isf on tiny shape and gamma plus Gaussian cases."""
    cases = [
        (
            GammaSum([1.0], [0.0001], sigma=0.0025),
            (1e-12, 1e-7, 1e-5, 0.01, 0.5),
            (1e-12, 1e-7, 1e-3, 0.5, 0.999),
        ),
        (
            GammaSum([1.0], [0.01], sigma=0.025),
            (1e-15, 1e-8, 1e-3, 0.5),
            (1e-12, 1e-6, 0.01, 0.5),
        ),
        (
            GammaSum([1.0], [0.5], sigma=1.0 / 6.0),
            (1e-67, 1e-20, 1e-5, 0.5),
            (1e-15, 1e-6, 0.01, 0.5),
        ),
        (
            GammaSum([1.0], [1e-4], sigma=0.0),
            (1e-15, 1e-7, 1e-4, 1e-3),
            (0.95, 0.99, 0.999),
        ),
    ]
    for dist, isf_qs, ppf_ps in cases:
        for q in isf_qs:
            lq = math.log(q)
            x_val = dist.log_isf(lq)
            assert math.isfinite(x_val)
            assert abs(dist.logsf(x_val) - lq) / max(1.0, abs(lq)) < 1e-11
        for p in ppf_ps:
            lp = math.log(p)
            x_val = dist.log_ppf(lp)
            assert math.isfinite(x_val)
            assert abs(dist.logcdf(x_val) - lp) / max(1.0, abs(lp)) < 1e-11

    dist_main = GammaSum([1.0], [0.0001], sigma=0.0025)
    x_sf = dist_main.isf(1.1485690223913365e-7)
    assert abs(x_sf - 5.0) < 1e-10


def test_quadrature_failure_guard_does_not_return_silent_zero() -> None:
    """Ensure unresolvable float64 pole clamped tails raise RuntimeError rather than returning 0."""
    dist = GammaSum([1.0], [0.5], sigma=0.1)
    with pytest.raises(RuntimeError, match="Contour quadrature failed"):
        dist.logsf(1e20)


def test_ordinary_tail_accuracy_and_performance() -> None:
    """Confirm ordinary weighted chi squared tails stay accurate and fast."""
    dist = GammaSum.from_chi2([1.0, 2.5, 4.0, 0.5], [2.0] * 4)
    with mp.workdps(50):
        scales = [mp.mpf(s) for s in (2, 5, 8, 1)]
        for x in (40.0, 100.0, 200.0, 288.0):
            exact = sum(
                mp.exp(-mp.mpf(x) / s) * mp.fprod(s / (s - t) for t in scales if t != s)
                for s in scales
            )
            assert float(abs(dist.sf(x) / exact - 1)) < 1e-14

    for _ in range(10):
        dist.sf(40.0)
    times_us = []
    for _ in range(100):
        start = time.perf_counter_ns()
        dist.sf(40.0)
        times_us.append((time.perf_counter_ns() - start) / 1000.0)
    assert statistics.median(times_us) < 5000.0
