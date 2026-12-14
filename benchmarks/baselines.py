"""Reference baselines for benchmarking helstrom: Imhof, Kuonen, momentchi2, and 50-digit mpmath."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import momentchi2
import mpmath as mp
import numpy as np
from scipy import integrate

if not hasattr(np, "math"):
    np.math = math  # type: ignore[attr-defined]  # momentchi2 0.1.8 NumPy 2.x compat

from helstrom._core import cgf_real, reduce_params, solve_saddle


def imhof_sf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    """Imhof (1961) numerical integration baseline via scipy.integrate.quad."""
    ncs = [0.0] * len(weights) if nc is None else list(nc)
    ws = [float(w) for w in weights]
    hs = [float(d) for d in dfs]
    sig2 = float(sigma) ** 2

    def integrand(u: float) -> float:
        if u == 0.0:
            # Smooth limit as u -> 0+
            theta_p = 0.5 * sum(w * (h + d) for w, h, d in zip(ws, hs, ncs)) - 0.5 * x
            return theta_p
        theta = -0.5 * x * u
        log_rho = 0.125 * sig2 * u * u
        for w, h, d in zip(ws, hs, ncs):
            wu = w * u
            wu2 = wu * wu
            den = 1.0 + wu2
            theta += 0.5 * (h * math.atan(wu) + d * wu / den)
            log_rho += 0.25 * h * math.log1p(wu2) + 0.5 * d * wu2 / den
        if log_rho > 700.0:
            return 0.0
        return math.sin(theta) / (u * math.exp(log_rho))

    result = integrate.quad(
        integrand, 0.0, math.inf, epsabs=1e-13, epsrel=1e-13, limit=500, full_output=True
    )
    if len(result) > 3:
        warnings.warn(result[3], integrate.IntegrationWarning, stacklevel=2)
        return math.nan
    return 0.5 + result[0] / math.pi


def kuonen_sf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    """Kuonen (1999) Lugannani-Rice saddlepoint approximation."""
    g_w = [2.0 * float(w) for w in weights]
    g_a = [0.5 * float(d) for d in dfs]
    g_b = [0.5 * float(d) for d in nc] if nc is not None else None
    p = reduce_params(g_w, g_a, noncentral=g_b, sigma=sigma)

    if p.support == "point":
        return 1.0 if x < 0.0 else 0.0
    if p.support == "positive" and x <= 0.0:
        return 1.0
    if p.support == "negative" and x >= 0.0:
        return 0.0

    x_s = x / p.scale
    s_hat = solve_saddle(p, x_s)
    if abs(s_hat) < 1e-8:
        kppp0 = sum(2.0 * w**3 * (a + 3.0 * b) for w, a, b in zip(p.ws_s, p.as_, p.bs))
        return 0.5 - kppp0 / (6.0 * math.sqrt(2.0 * math.pi))

    k_s, _, kpp_s = cgf_real(p, s_hat)
    arg = 2.0 * (s_hat * x_s - k_s)
    w = math.copysign(math.sqrt(max(0.0, arg)), s_hat)
    v = s_hat * math.sqrt(kpp_s)
    sf_norm = 0.5 * math.erfc(w / math.sqrt(2.0))
    phi_w = math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi)
    return sf_norm + phi_w * (1.0 / v - 1.0 / w)


def _expand_chi2_coeffs(weights: Sequence[float], dfs: Sequence[float]) -> list[float]:
    coeffs: list[float] = []
    for w, df in zip(weights, dfs):
        if w <= 0.0:
            raise ValueError("momentchi2 only supports strictly positive weights")
        df_int = round(df)
        if abs(df - df_int) > 1e-12 or df_int <= 0:
            raise ValueError("momentchi2 requires positive integer degrees of freedom")
        coeffs.extend([float(w)] * df_int)
    return coeffs


def hbe_sf(x: float, weights: Sequence[float], dfs: Sequence[float]) -> float:
    return 1.0 - float(momentchi2.hbe(_expand_chi2_coeffs(weights, dfs), x))


def lpb4_sf(x: float, weights: Sequence[float], dfs: Sequence[float]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return 1.0 - float(momentchi2.lpb4(_expand_chi2_coeffs(weights, dfs), x))


def sw_sf(x: float, weights: Sequence[float], dfs: Sequence[float]) -> float:
    return 1.0 - float(momentchi2.sw(_expand_chi2_coeffs(weights, dfs), x))


def wf_sf(x: float, weights: Sequence[float], dfs: Sequence[float]) -> float:
    return 1.0 - float(momentchi2.wf(_expand_chi2_coeffs(weights, dfs), x))


def mpmath_ref_logsf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> mp.mpf:
    """Compute log P(Q > x) at 50 or more decimal digits of working precision."""
    with mp.workdps(max(mp.mp.dps, 50)):
        return _ref_logsf(x, weights, dfs, nc, sigma)


def _ref_logsf(x, weights, dfs, nc, sigma) -> mp.mpf:
    g_w = [2 * mp.mpf(w) for w in weights if w != 0.0]
    g_a = [mp.mpf(df) / 2 for w, df in zip(weights, dfs) if w != 0.0]
    ncs_in = [0.0] * len(weights) if nc is None else nc
    g_b = [mp.mpf(d) / 2 for w, d in zip(weights, ncs_in) if w != 0.0]
    mx = mp.mpf(x)
    msig2 = mp.mpf(sigma) ** 2

    # 1. Pure normal
    if len(g_w) == 0 and sigma > 0.0:
        z = mx / mp.mpf(sigma)
        return mp.log(mp.mpf("0.5") * mp.erfc(z / mp.sqrt(2)))

    # 2. Single central Gamma
    if len(g_w) == 1 and g_b[0] == 0 and sigma == 0.0 and g_w[0] > 0:
        my = mx / g_w[0]
        if my <= 0:
            return mp.mpf(0)
        ma = g_a[0]
        return mp.log(mp.gammainc(ma, my, mp.inf) / mp.gamma(ma))

    # 3. Symmetric central Gamma difference w*(G(a) - G(a))
    if (
        len(g_w) == 2
        and g_w[0] == -g_w[1]
        and g_a[0] == g_a[1]
        and g_b[0] == 0
        and g_b[1] == 0
        and sigma == 0.0
    ):
        w = abs(g_w[0])
        ma = g_a[0]
        y = abs(mx) / w
        if ma == 1:
            log_tail = -mp.log(2) - y
        else:
            norm_c = mp.sqrt(mp.pi) * mp.gamma(ma)

            def pdf_fn(t):
                return (
                    (abs(t) / 2) ** (ma - mp.mpf("0.5"))
                    * mp.besselk(ma - mp.mpf("0.5"), abs(t))
                    / norm_c
                )

            log_tail = mp.log(mp.quad(pdf_fn, [y, y + 80]))
        if mx >= 0:
            return log_tail
        return mp.log(-mp.expm1(log_tail))

    # 4. Distinct-weight hypoexponential (all a_i == 1, b_i == 0, sigma == 0, w_i > 0, distinct)
    if (
        sigma == 0.0
        and all(w > 0 for w in g_w)
        and all(a == 1 for a in g_a)
        and all(b == 0 for b in g_b)
        and len(set(g_w)) == len(g_w)
        and mx > 0
    ):
        tot = mp.mpf(0)
        for i, wi in enumerate(g_w):
            coef = mp.mpf(1)
            for j, wj in enumerate(g_w):
                if i != j:
                    coef *= wi / (wi - wj)
            tot += coef * mp.exp(-mx / wi)
        return mp.log(tot)

    # 5. General high-precision Bromwich contour with hyperbolic shift
    var = sum(w * w * (a + 2 * b) for w, a, b in zip(g_w, g_a, g_b)) + msig2
    scale = mp.sqrt(var)
    xs = mx / scale
    mws = [w / scale for w in g_w]
    msig2_s = msig2 / var
    s_max = min((1 / w for w in mws if w > 0), default=mp.inf)
    s_min = max((1 / w for w in mws if w < 0), default=-mp.inf)
    mu = sum(w * (a + b) for w, a, b in zip(mws, g_a, g_b))

    def kp(s: mp.mpf) -> mp.mpf:
        val = msig2_s * s
        for w, a, b in zip(mws, g_a, g_b):
            d = 1 - w * s
            val += a * w / d + b * w / (d * d)
        return val

    def kpp(s: mp.mpf) -> mp.mpf:
        val = msig2_s
        for w, a, b in zip(mws, g_a, g_b):
            d = 1 - w * s
            val += (a + 2 * b / d) * (w / d) ** 2
        return val

    upper = xs >= mu
    if upper:
        lo = mp.mpf(0)
        hi = mp.mpf("0.5") * s_max if mp.isfinite(s_max) else max(mp.mpf(1), xs - mu)
        while kp(hi) < xs:
            lo = hi
            hi = mp.mpf("0.5") * (hi + s_max) if mp.isfinite(s_max) else hi * 2
        c = (
            mp.findroot(lambda s: kp(s) - xs, (lo, hi), solver="anderson")
            if xs != mu
            else mp.mpf(0)
        )
        c = max(c, min(mp.mpf("0.5"), mp.mpf("0.5") * s_max))
    else:
        hi = mp.mpf(0)
        lo = mp.mpf("0.5") * s_min if mp.isfinite(s_min) else -max(mp.mpf(1), mu - xs)
        while kp(lo) > xs:
            hi = lo
            lo = mp.mpf("0.5") * (lo + s_min) if mp.isfinite(s_min) else lo * 2
        c = mp.findroot(lambda s: kp(s) - xs, (lo, hi), solver="anderson")
        c = min(c, -min(mp.mpf("0.5"), mp.mpf("0.5") * abs(s_min)))

    def k_complex(s: mp.mpc) -> mp.mpc:
        val = mp.mpf("0.5") * msig2_s * s * s
        for w, a, b in zip(mws, g_a, g_b):
            d = 1 - w * s
            val += -a * mp.log(d) + b * (1 / d - 1)
        return val

    psi0 = k_complex(mp.mpc(c, 0)) - c * xs
    kpp0 = kpp(c)
    dkp = kp(c) - xs
    use_hyp = xs != 0 and sum(g_a) < 20 and msig2_s == 0
    if use_hyp:
        beta = mp.mpf("0.5")
        sgn = mp.mpf(1) if xs > 0 else mp.mpf(-1)
        t0 = max(2 / mp.sqrt(kpp0), 2 * beta * abs(dkp) / kpp0)
    else:
        beta = mp.mpf(0)
        sgn = mp.mpf(0)
        t0 = mp.mpf(0)

    def integrand(t: mp.mpf) -> mp.mpf:
        if beta != 0:
            r = mp.hypot(t, t0)
            u = sgn * beta * (t * t) / (r + t0)
            up = sgn * beta * t / r
        else:
            u = mp.mpf(0)
            up = mp.mpf(0)
        s = mp.mpc(c + u, t)
        ds = mp.mpc(up, 1)
        val = mp.exp(k_complex(s) - s * xs - psi0) * ds / (mp.mpc(0, 1) * s)
        re_val = mp.re(val)
        return re_val if upper else -re_val

    integral = mp.quad(integrand, [0, 1, 5, 25, 100, mp.inf])
    log_tail = mp.re(psi0) + mp.log(integral / mp.pi)
    if upper:
        return log_tail
    return mp.log(-mp.expm1(log_tail))
