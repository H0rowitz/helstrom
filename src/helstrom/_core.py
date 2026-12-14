"""Core Helstrom saddlepoint-shifted contour integration and quantile solver."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from helstrom._math_utils import (
    GL12,
    LN2,
    atan_minus_x,
    log1mexp,
    log1p_minus_x,
    log_erfc_half,
    log_norm_cdf,
    log_norm_pdf,
    log_norm_sf,
    safe_exp,
)

_HALF_PI = 0.5 * math.pi
_LOG_2_OVER_SQRT_PI = math.log(2.0 / math.sqrt(math.pi))


@dataclass(frozen=True, slots=True)
class ReducedGammaSum:
    """Canonical reduced representation of sigma * Z + sum_i w_i * G_i."""

    ws: tuple[float, ...]
    as_: tuple[float, ...]
    bs: tuple[float, ...]
    sigma: float
    sig2: float
    mu: float
    var: float
    total_a: float
    total_b: float
    support: str
    scale: float
    ws_s: tuple[float, ...]
    sig2_s: float
    mu_s: float
    s_min: float
    s_max: float
    neg: ReducedGammaSum | None


def _build_reduced(
    ws: tuple[float, ...],
    as_: tuple[float, ...],
    bs: tuple[float, ...],
    sigma: float,
    *,
    build_neg: bool = True,
) -> ReducedGammaSum:
    total_a = sum(as_)
    total_b = sum(bs)

    if len(ws) == 0 and sigma == 0.0:
        support = "point"
    elif sigma == 0.0 and len(ws) > 0 and all(w > 0.0 for w in ws):
        support = "positive"
    elif sigma == 0.0 and len(ws) > 0 and all(w < 0.0 for w in ws):
        support = "negative"
    else:
        support = "real"

    m = max(sigma, max((abs(w) for w in ws), default=0.0))
    if m > 0.0:
        sig_m = sigma / m
        var_m = sig_m * sig_m + sum(((w / m) ** 2) * (a + 2.0 * b) for w, a, b in zip(ws, as_, bs))
        sqrt_vm = math.sqrt(var_m)
        scale = m * sqrt_vm
        ws_s = tuple((w / m) / sqrt_vm for w in ws)
        sig_s = sig_m / sqrt_vm
        sig2_s = sig_s * sig_s
        mu_s = sum(w_s * (a + b) for w_s, a, b in zip(ws_s, as_, bs))
        mu = sum(w * (a + b) for w, a, b in zip(ws, as_, bs))
        sig2 = sigma * sigma
        var = scale * scale
        s_max = min((1.0 / w for w in ws_s if w > 0.0), default=math.inf)
        s_min = max((1.0 / w for w in ws_s if w < 0.0), default=-math.inf)
    else:
        scale = 0.0
        ws_s = ()
        sig2_s = 0.0
        mu_s = 0.0
        mu = 0.0
        sig2 = 0.0
        var = 0.0
        s_min = -math.inf
        s_max = math.inf

    neg: ReducedGammaSum | None = None
    if build_neg and support == "negative":
        neg_ws = tuple(-w for w in ws)
        order = sorted(range(len(neg_ws)), key=lambda i: (-abs(neg_ws[i]), neg_ws[i]))
        neg = _build_reduced(
            tuple(neg_ws[i] for i in order),
            tuple(as_[i] for i in order),
            tuple(bs[i] for i in order),
            sigma,
            build_neg=False,
        )

    return ReducedGammaSum(
        ws=ws,
        as_=as_,
        bs=bs,
        sigma=sigma,
        sig2=sig2,
        mu=mu,
        var=var,
        total_a=total_a,
        total_b=total_b,
        support=support,
        scale=scale,
        ws_s=ws_s,
        sig2_s=sig2_s,
        mu_s=mu_s,
        s_min=s_min,
        s_max=s_max,
        neg=neg,
    )


def reduce_params(
    weights: Sequence[float],
    shapes: Sequence[float],
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> ReducedGammaSum:
    """Validate, drop zero terms, merge identical weights, and canonicalize."""
    if len(weights) != len(shapes):
        raise ValueError(
            f"weights and shapes must have the same length ({len(weights)} != {len(shapes)})"
        )
    if noncentral is not None and len(noncentral) != len(weights):
        raise ValueError(
            f"noncentral and weights must have the same length ({len(noncentral)} != {len(weights)})"
        )

    sigma_f = float(sigma)
    if not math.isfinite(sigma_f) or sigma_f < 0.0:
        raise ValueError("sigma must be finite and >= 0.0")

    b_seq = [0.0] * len(weights) if noncentral is None else noncentral
    groups: dict[float, list[float]] = {}

    for w_raw, a_raw, b_raw in zip(weights, shapes, b_seq):
        w = float(w_raw)
        a = float(a_raw)
        b = float(b_raw)
        if not (math.isfinite(w) and math.isfinite(a) and math.isfinite(b)):
            raise ValueError("All weights, shapes, and noncentralities must be finite")
        if a < 0.0:
            raise ValueError(f"Shape a_i must be >= 0 (got {a})")
        if b < 0.0:
            raise ValueError(f"Noncentrality b_i must be >= 0 (got {b})")
        if a == 0.0 and b > 0.0:
            raise ValueError("Shape a_i must be > 0 whenever noncentrality b_i > 0")
        if w == 0.0 or a == 0.0:
            continue
        if w in groups:
            groups[w][0] += a
            groups[w][1] += b
        else:
            groups[w] = [a, b]

    sorted_ws = sorted(groups.keys(), key=lambda w: (-abs(w), w))
    ws = tuple(sorted_ws)
    as_ = tuple(groups[w][0] for w in sorted_ws)
    bs = tuple(groups[w][1] for w in sorted_ws)
    return _build_reduced(ws, as_, bs, sigma_f)


def cgf_real(p: ReducedGammaSum, s: float) -> tuple[float, float, float]:
    """Evaluate (K(s), K'(s), K''(s)) for the standardized distribution on (s_min, s_max)."""
    k = 0.5 * p.sig2_s * s * s
    kp = p.sig2_s * s
    kpp = p.sig2_s
    log1p = math.log1p
    if p.total_b == 0.0:
        for w, a in zip(p.ws_s, p.as_):
            ws_term = w * s
            inv_d = 1.0 / (1.0 - ws_term)
            w_inv_d = w * inv_d
            k += -a * log1p(-ws_term)
            kp += a * w_inv_d
            kpp += a * (w_inv_d * w_inv_d)
    else:
        for w, a, b in zip(p.ws_s, p.as_, p.bs):
            ws_term = w * s
            inv_d = 1.0 / (1.0 - ws_term)
            w_inv_d = w * inv_d
            k += -a * log1p(-ws_term) + b * (ws_term * inv_d)
            kp += a * w_inv_d + b * w_inv_d * inv_d
            kpp += (a + 2.0 * b * inv_d) * (w_inv_d * w_inv_d)
    return k, kp, kpp


def solve_saddle(p: ReducedGammaSum, x_s: float) -> float:
    """Solve K'(s) = x_s on (s_min, s_max) using bracketing + safeguarded Newton."""
    if x_s == p.mu_s:
        return 0.0

    if x_s > p.mu_s:
        lo = 0.0
        if math.isfinite(p.s_max):
            hi = 0.5 * p.s_max
            pole_tol = 1e-15 * abs(p.s_max)
            while cgf_real(p, hi)[1] < x_s:
                lo = hi
                hi = 0.5 * (hi + p.s_max)
                if p.s_max - hi <= pole_tol:
                    return hi
        else:
            hi = max(1.0, x_s - p.mu_s)
            while cgf_real(p, hi)[1] < x_s:
                lo = hi
                hi *= 2.0
                if hi > 1e300:
                    break
    else:
        hi = 0.0
        if math.isfinite(p.s_min):
            lo = 0.5 * p.s_min
            pole_tol = 1e-15 * abs(p.s_min)
            while cgf_real(p, lo)[1] > x_s:
                hi = lo
                lo = 0.5 * (lo + p.s_min)
                if lo - p.s_min <= pole_tol:
                    return lo
        else:
            lo = -max(1.0, p.mu_s - x_s)
            while cgf_real(p, lo)[1] > x_s:
                hi = lo
                lo *= 2.0
                if lo < -1e300:
                    break

    s = 0.5 * (lo + hi)
    for _ in range(100):
        _, kp, kpp = cgf_real(p, s)
        err = kp - x_s
        if err > 0.0:
            hi = s
        else:
            lo = s
        if abs(err) <= 1e-14 * (abs(x_s) + abs(kp) + 1e-300) or (hi - lo) <= 1e-15 * (
            abs(s) + 1e-300
        ):
            return s
        s_new = s - err / kpp if kpp > 0.0 else 0.5 * (lo + hi)
        s = s_new if lo < s_new < hi else 0.5 * (lo + hi)
    return s


def _eval_positive_small_x(p: ReducedGammaSum, x: float) -> tuple[float, float] | None:
    """Exact log-space asymptotic (logcdf, logpdf) for positive support deep near x -> 0+."""
    if x <= 0.0:
        return None
    # Scale-invariant sum of (a_i + b_i) * (x / w_i)
    pos_size = 0.0
    for w, a, b in zip(p.ws, p.as_, p.bs):
        pos_size += (a + b) * (x / w)
    # Require (x/w) small enough that second-order O((x/w)^2) term is < 1e-16
    if not (pos_size <= 1e-14 * min(1.0, p.total_a) or x / p.scale < 1e-30):
        return None
    if pos_size > 1e-3 * min(1.0, p.total_a):
        return None

    log_x = math.log(x)
    log_w_sum = sum(a * math.log(w) for w, a in zip(p.ws, p.as_))
    c1_x = sum((a - b) * (x / w) for w, a, b in zip(p.ws, p.as_, p.bs))

    log_base = p.total_a * log_x - log_w_sum - p.total_b
    corr_cdf = -c1_x / (p.total_a + 1.0)
    corr_pdf = -c1_x / p.total_a
    log_cdf = (
        log_base
        - math.lgamma(p.total_a + 1.0)
        + (math.log1p(corr_cdf) if corr_cdf > -0.5 else corr_cdf)
    )
    log_pdf = (
        (log_base - log_x)
        - math.lgamma(p.total_a)
        + (math.log1p(corr_pdf) if corr_pdf > -0.5 else corr_pdf)
    )
    return log_cdf, log_pdf


def helstrom_core(
    p: ReducedGammaSum, x: float, mode: str
) -> tuple[float, str] | tuple[float, float, str]:
    """Run Helstrom saddlepoint-shifted contour quadrature for standardized Q_s.

    If mode in ("tail", "pdf"), returns (log_val, side).
    If mode == "both", returns (log_tail, log_pdf, side).
    """
    x_s = x / p.scale
    c_hat = solve_saddle(p, x_s)

    is_pdf = mode == "pdf"
    is_both = mode == "both"
    want_tail = not is_pdf
    want_pdf = is_pdf or is_both

    if is_pdf:
        side = "pdf"
        c = c_hat
    else:
        if x_s >= p.mu_s:
            side = "sf"
            c_floor = min(0.5, 0.5 * p.s_max)
            c = max(c_hat, c_floor)
        else:
            side = "cdf"
            c_floor = min(0.5, 0.5 * abs(p.s_min))
            c = min(c_hat, -c_floor)

    k0, kp0, kpp0 = cgf_real(p, c)
    ws_s = p.ws_s
    as_ = p.as_
    bs = p.bs
    sig2_s = p.sig2_s
    is_central = p.total_b == 0.0

    max_wc = max((abs(w * c) for w in ws_s), default=0.0)
    if max_wc < 0.1:
        psi0 = 0.5 * sig2_s * c * c - c * (x_s - p.mu_s)
        kp0_minus_mu = sig2_s * c
        for w, a, b in zip(ws_s, as_, bs):
            wc = w * c
            inv_d = 1.0 / (1.0 - wc)
            psi0 += -a * log1p_minus_x(-wc)
            kp0_minus_mu += a * w * wc * inv_d
            if b != 0.0:
                psi0 += b * wc * wc * inv_d
                kp0_minus_mu += b * w * (2.0 - wc) * wc * inv_d * inv_d
        delta_kp = kp0_minus_mu - (x_s - p.mu_s)
    else:
        psi0 = k0 - c * x_s
        delta_kp = kp0 - x_s

    if not (kpp0 > 0.0 and math.isfinite(kpp0)):
        if is_both:
            return -math.inf, -math.inf, side
        return -math.inf, side
    inv_sqrt_kpp = 1.0 / math.sqrt(kpp0)
    if x_s != 0.0 and sig2_s < 0.05:
        beta = 0.7 if sig2_s > 0.0 else 0.85
        sgn_x = 1.0 if x_s > 0.0 else -1.0
        t0 = max(2.0 * inv_sqrt_kpp, 2.0 * beta * abs(delta_kp) / kpp0)
    else:
        beta = 0.0
        sgn_x = 0.0
        t0 = 0.0

    ds = [1.0 - w * c for w in ws_s]
    rs = [w / d for w, d in zip(ws_s, ds)]
    max_r = max((abs(r_i) for r_i in rs), default=0.0)
    lin_coef = sig2_s * c - x_s
    is_cdf = side == "cdf"

    if is_central:
        terms_c = tuple(zip(rs, as_))
        terms_nc: tuple[tuple[float, float, float], ...] = ()
    else:
        terms_c = ()
        terms_nc = tuple((r_i, a, b / d) for r_i, a, b, d in zip(rs, as_, bs, ds))

    # Local math bindings for fast inner loop
    m_hypot = math.hypot
    m_log = math.log
    m_log1p = math.log1p
    m_atan = math.atan
    m_atan2 = math.atan2
    m_exp = math.exp
    m_cos = math.cos
    m_sin = math.sin
    m_ceil = math.ceil
    m_isfinite = math.isfinite
    gl12 = GL12

    def eval_pt(t: float) -> tuple[float, float, float, float]:
        if beta != 0.0:
            r = m_hypot(t, t0)
            u = sgn_x * beta * (t * t) / (r + t0)
            up = sgn_x * beta * t / r
        else:
            u = 0.0
            up = 0.0

        si = t
        use_small = max_r * (abs(u) + si) < 0.02

        if use_small:
            re_exp = 0.5 * sig2_s * (u * u - si * si) + u * delta_kp
            im_exp = sig2_s * u * si + si * delta_kp
            if is_central:
                for r_i, a in terms_c:
                    du = r_i * u
                    dt = r_i * si
                    q = 1.0 - du
                    v = (-2.0 * du + du * du) + dt * dt
                    re_exp += -0.5 * a * (log1p_minus_x(v) + du * du + dt * dt)
                    im_exp += a * (atan_minus_x(dt / q) + dt * du / q)
            else:
                for r_i, a, bd in terms_nc:
                    du = r_i * u
                    dt = r_i * si
                    q = 1.0 - du
                    v = (-2.0 * du + du * du) + dt * dt
                    re_exp += -0.5 * a * (log1p_minus_x(v) + du * du + dt * dt)
                    im_exp += a * (atan_minus_x(dt / q) + dt * du / q)
                    if bd != 0.0:
                        inv_den = bd / (q * q + dt * dt)
                        du2_m_dt2 = du * du - dt * dt
                        re_exp += inv_den * (du2_m_dt2 * q - 2.0 * du * dt * dt)
                        im_exp += inv_den * (2.0 * du * dt * q + du2_m_dt2 * dt)
        else:
            # Direct form: zero (+kp0 - du/dt) catastrophic cancellation at large t
            re_exp = 0.5 * sig2_s * (u * u - si * si) + u * lin_coef
            im_exp = sig2_s * u * si + si * lin_coef
            if is_central:
                for r_i, a in terms_c:
                    q = 1.0 - r_i * u
                    dt = r_i * si
                    if -1e100 < q < 1e100 and -1e100 < dt < 1e100:
                        re_exp += -0.5 * a * m_log(q * q + dt * dt)
                    else:
                        re_exp += -a * m_log(m_hypot(q, dt))
                    im_exp += a * m_atan2(dt, q)
            else:
                for r_i, a, bd in terms_nc:
                    q = 1.0 - r_i * u
                    dt = r_i * si
                    if -1e100 < q < 1e100 and -1e100 < dt < 1e100:
                        q2_dt2 = q * q + dt * dt
                        re_exp += -0.5 * a * m_log(q2_dt2)
                        if bd != 0.0:
                            inv_q2 = 1.0 / q2_dt2
                            re_exp += bd * (q * inv_q2 - 1.0)
                            im_exp += bd * (dt * inv_q2)
                    else:
                        hh = m_hypot(q, dt)
                        inv_h = 1.0 / hh
                        re_exp += -a * m_log(hh)
                        if bd != 0.0:
                            re_exp += bd * ((q * inv_h) * inv_h - 1.0)
                            im_exp += bd * ((dt * inv_h) * inv_h)
                    im_exp += a * m_atan2(dt, q)

        if re_exp < -700.0:
            return 0.0, 0.0, re_exp, im_exp

        amp = m_exp(re_exp)
        ct = m_cos(im_exp)
        st = m_sin(im_exp)

        pdf_v = amp * (ct + up * st) if want_pdf else 0.0
        if want_tail:
            sr = c + u
            hs = m_hypot(sr, si)
            inv_hs = 1.0 / hs
            srh = sr * inv_hs
            sih = si * inv_hs
            a_coef = srh - up * sih
            b_coef = sih + up * srh
            tail_v = amp * (ct * a_coef + st * b_coef) * inv_hs
            if is_cdf:
                tail_v = -tail_v
        else:
            tail_v = 0.0

        return tail_v, pdf_v, re_exp, im_exp

    h = 0.5 * inv_sqrt_kpp if is_pdf else min(0.5 * inv_sqrt_kpp, 0.5 * abs(c))
    if not (h > 0.0 and m_isfinite(h)):
        h = 1e-6

    use_log_t_tail = x_s == 0.0 and sig2_s == 0.0 and len(rs) > 0
    if use_log_t_tail:
        min_abs_r = min(abs(r_i) for r_i in rs)
        t_switch = max(10.0 / min_abs_r, 10.0 * abs(c))
    else:
        t_switch = math.inf

    a_pt = 0.0
    re_a = 0.0
    im_a = 0.0
    b_pt = h
    tot_tail = 0.0
    tot_pdf = 0.0
    switched_to_v = False

    for step in range(250):
        if use_log_t_tail and a_pt >= t_switch:
            switched_to_v = True
            break

        _, _, re_b, im_b = eval_pt(b_pt)

        eff_re_a = re_a if mode == "tail" else re_a + m_log(max(a_pt, 1.0))
        eff_re_b = re_b if mode == "tail" else re_b + m_log(max(b_pt, 1.0))
        if step >= 4 and eff_re_a < -42.0 and eff_re_b < -42.0:
            break

        _, _, re_m, im_m = eval_pt(0.5 * (a_pt + b_pt))
        dphi = abs(im_m - im_a) + abs(im_b - im_m)
        if m_isfinite(dphi):
            re_peak = max(re_a, re_m, re_b)
            div = 6.0 if re_peak < -25.0 else 3.5
            n_sub = max(1, min(64, int(m_ceil(dphi / div))))
        else:
            n_sub = 64

        sub_w = (b_pt - a_pt) / n_sub
        half_w = 0.5 * sub_w
        panel_tail = 0.0
        panel_pdf = 0.0

        if is_both:
            for j in range(n_sub):
                mid = a_pt + (j + 0.5) * sub_w
                st_sum = 0.0
                sp_sum = 0.0
                for gx, gw in gl12:
                    tv, pv, _, _ = eval_pt(mid + half_w * gx)
                    st_sum += gw * tv
                    sp_sum += gw * pv
                panel_tail += half_w * st_sum
                panel_pdf += half_w * sp_sum
            tot_tail += panel_tail
            tot_pdf += panel_pdf
            small_panel = abs(panel_tail) <= 1e-15 * max(abs(tot_tail), 1e-300) and abs(
                panel_pdf
            ) <= 1e-15 * max(abs(tot_pdf), 1e-300)
        elif is_pdf:
            for j in range(n_sub):
                mid = a_pt + (j + 0.5) * sub_w
                sp_sum = 0.0
                for gx, gw in gl12:
                    _, pv, _, _ = eval_pt(mid + half_w * gx)
                    sp_sum += gw * pv
                panel_pdf += half_w * sp_sum
            tot_pdf += panel_pdf
            small_panel = abs(panel_pdf) <= 1e-15 * max(abs(tot_pdf), 1e-300)
        else:
            for j in range(n_sub):
                mid = a_pt + (j + 0.5) * sub_w
                st_sum = 0.0
                for gx, gw in gl12:
                    tv, _, _, _ = eval_pt(mid + half_w * gx)
                    st_sum += gw * tv
                panel_tail += half_w * st_sum
            tot_tail += panel_tail
            small_panel = abs(panel_tail) <= 1e-15 * max(abs(tot_tail), 1e-300)

        if step >= 4 and eff_re_b < -42.0 and small_panel:
            break
        if (
            step >= 8
            and re_b < -30.0
            and (
                (not want_tail or abs(panel_tail) <= 1e-16 * max(abs(tot_tail), 1e-300))
                and (not want_pdf or abs(panel_pdf) <= 1e-16 * max(abs(tot_pdf), 1e-300))
            )
        ):
            break

        a_pt, re_a, im_a = b_pt, re_b, im_b
        b_pt *= 2.0

    # Asymptotic v = log(t) tail continuation for x_s == 0, sig2_s == 0 (handles tiny total_a / total_a -> 1+)
    if switched_to_v:
        v_terms_c = tuple(
            (abs(r_i), m_log(abs(r_i)), 1.0 if r_i > 0.0 else -1.0, a) for r_i, a in zip(rs, as_)
        )
        v_terms_nc = (
            tuple(
                (abs(r_i), m_log(abs(r_i)), 1.0 if r_i > 0.0 else -1.0, a, b / d)
                for r_i, a, b, d in zip(rs, as_, bs, ds)
            )
            if not is_central
            else ()
        )

        def eval_v(v: float) -> tuple[float, float, float]:
            inv_t = m_exp(-v) if v < 745.0 else 0.0
            re_e = 0.0
            im_e = 0.0
            if is_central:
                for abs_r, log_abs_r, sgn_r, a in v_terms_c:
                    q_inv = inv_t / abs_r
                    re_e += -a * (log_abs_r + v + 0.5 * m_log1p(q_inv * q_inv))
                    im_e += a * sgn_r * (_HALF_PI - m_atan(q_inv))
            else:
                for abs_r, log_abs_r, sgn_r, a, bd in v_terms_nc:
                    q_inv = inv_t / abs_r
                    q2 = q_inv * q_inv
                    re_e += -a * (log_abs_r + v + 0.5 * m_log1p(q2))
                    im_e += a * sgn_r * (_HALF_PI - m_atan(q_inv))
                    if bd != 0.0:
                        inv_1pq2 = 1.0 / (1.0 + q2)
                        re_e += -bd * inv_1pq2
                        im_e += bd * sgn_r * q_inv * inv_1pq2

            eff = re_e if mode == "tail" else re_e + v
            if eff < -700.0:
                return 0.0, 0.0, eff

            ct = m_cos(im_e)
            st = m_sin(im_e)
            if want_tail:
                if re_e < -700.0:
                    tv = 0.0
                else:
                    c_inv = c * inv_t
                    tv = m_exp(re_e) * (c_inv * ct + st) / (1.0 + c_inv * c_inv)
                    if is_cdf:
                        tv = -tv
            else:
                tv = 0.0
            if want_pdf:
                re_p = re_e + v
                pv = m_exp(re_p) * ct if re_p > -700.0 else 0.0
            else:
                pv = 0.0
            return tv, pv, eff

        decay_rate = p.total_a if mode == "tail" else (p.total_a - 1.0)
        if decay_rate > 0.0:
            v_a = m_log(a_pt)
            max_dv = 4.0 / decay_rate
            dv = min(LN2, max_dv)
            for _ in range(300):
                v_b = v_a + dv
                half_dv = 0.5 * dv
                mid_v = v_a + half_dv
                panel_tail = 0.0
                panel_pdf = 0.0
                if is_both:
                    for gx, gw in gl12:
                        tv, pv, _ = eval_v(mid_v + half_dv * gx)
                        panel_tail += gw * tv
                        panel_pdf += gw * pv
                    panel_tail *= half_dv
                    panel_pdf *= half_dv
                    tot_tail += panel_tail
                    tot_pdf += panel_pdf
                    small_v = abs(panel_tail) <= 1e-15 * max(abs(tot_tail), 1e-300) and abs(
                        panel_pdf
                    ) <= 1e-15 * max(abs(tot_pdf), 1e-300)
                elif is_pdf:
                    for gx, gw in gl12:
                        _, pv, _ = eval_v(mid_v + half_dv * gx)
                        panel_pdf += gw * pv
                    panel_pdf *= half_dv
                    tot_pdf += panel_pdf
                    small_v = abs(panel_pdf) <= 1e-15 * max(abs(tot_pdf), 1e-300)
                else:
                    for gx, gw in gl12:
                        tv, _, _ = eval_v(mid_v + half_dv * gx)
                        panel_tail += gw * tv
                    panel_tail *= half_dv
                    tot_tail += panel_tail
                    small_v = abs(panel_tail) <= 1e-15 * max(abs(tot_tail), 1e-300)

                _, _, eff_b = eval_v(v_b)
                if eff_b < -42.0 and small_v:
                    break
                v_a = v_b
                dv = min(dv * 2.0, max_dv)

    if is_both:
        log_tail = -math.inf if tot_tail <= 0.0 else psi0 + m_log(tot_tail / math.pi)
        log_pdf = -math.inf if tot_pdf <= 0.0 else psi0 + m_log(tot_pdf / math.pi) - m_log(p.scale)
        return log_tail, log_pdf, side

    if is_pdf:
        if tot_pdf <= 0.0:
            return -math.inf, side
        return psi0 + m_log(tot_pdf / math.pi) - m_log(p.scale), side

    if tot_tail <= 0.0:
        return -math.inf, side
    return psi0 + m_log(tot_tail / math.pi), side


def _eval_single_central_gamma(w: float, a: float, x: float, want: str) -> float | None:
    """Exact single central Gamma fast paths for x > 0; returns None if general quadrature is better."""
    y = x / w
    if a == 1.0:
        if want == "sf":
            return -y
        if want == "cdf":
            if y == 0.0:
                return math.log(x) - math.log(w)
            return log1mexp(-y)
        return -y - math.log(w)

    if a == 0.5:
        if y == 0.0:
            log_y = math.log(x) - math.log(w)
            if want == "sf":
                return 0.0
            if want == "cdf":
                return 0.5 * log_y + _LOG_2_OVER_SQRT_PI
            return -0.5 * (math.log(math.pi) + log_y) - math.log(w)
        sy = math.sqrt(y)
        lsf = LN2 + log_erfc_half(sy)
        if want == "sf":
            return lsf
        if want == "cdf":
            if y < 0.5:
                return (
                    math.log(math.erf(sy))
                    if sy > 0.0
                    else 0.5 * (math.log(x) - math.log(w)) + _LOG_2_OVER_SQRT_PI
                )
            return log1mexp(lsf)
        return -0.5 * math.log(math.pi * y) - y - math.log(w)

    if y < 1e-4 * (a + 1.0):
        term = 1.0
        s = 1.0
        for m in range(1, 30):
            term *= y / (a + m)
            s += term
            if term <= 1e-16 * s:
                break
        log_y = math.log(y) if y > 0.0 else math.log(x) - math.log(w)
        log_cdf = a * log_y - y - math.lgamma(a + 1.0) + math.log(s)
        if want == "cdf":
            return log_cdf
        if want == "sf":
            return log1mexp(log_cdf)
        return (a - 1.0) * log_y - y - math.lgamma(a) - math.log(w)

    return None


def eval_logsf(p: ReducedGammaSum, x: float) -> float:
    """Compute log(P(Q > x))."""
    if math.isnan(x):
        raise ValueError("x must not be NaN")

    if p.support == "point":
        return 0.0 if x < 0.0 else -math.inf

    if len(p.ws) == 0 and p.sigma > 0.0:
        if x == -math.inf:
            return 0.0
        if x == math.inf:
            return -math.inf
        return log_norm_sf(x / p.sigma)

    if p.support == "negative":
        assert p.neg is not None
        return eval_logcdf(p.neg, -x)

    if p.support == "positive":
        if x <= 0.0:
            return 0.0
        if x == math.inf:
            return -math.inf
        if len(p.ws) == 1 and p.bs[0] == 0.0:
            res = _eval_single_central_gamma(p.ws[0], p.as_[0], x, "sf")
            if res is not None:
                return res
        small = _eval_positive_small_x(p, x)
        if small is not None:
            return log1mexp(small[0])
    else:
        if x == -math.inf:
            return 0.0
        if x == math.inf:
            return -math.inf

    log_val, side = helstrom_core(p, x, "tail")  # type: ignore[misc]
    return log_val if side == "sf" else log1mexp(log_val)


def eval_logcdf(p: ReducedGammaSum, x: float) -> float:
    """Compute log(P(Q <= x))."""
    if math.isnan(x):
        raise ValueError("x must not be NaN")

    if p.support == "point":
        return -math.inf if x < 0.0 else 0.0

    if len(p.ws) == 0 and p.sigma > 0.0:
        if x == -math.inf:
            return -math.inf
        if x == math.inf:
            return 0.0
        return log_norm_cdf(x / p.sigma)

    if p.support == "negative":
        assert p.neg is not None
        return eval_logsf(p.neg, -x)

    if p.support == "positive":
        if x <= 0.0:
            return -math.inf
        if x == math.inf:
            return 0.0
        if len(p.ws) == 1 and p.bs[0] == 0.0:
            res = _eval_single_central_gamma(p.ws[0], p.as_[0], x, "cdf")
            if res is not None:
                return res
        small = _eval_positive_small_x(p, x)
        if small is not None:
            return small[0]
    else:
        if x == -math.inf:
            return -math.inf
        if x == math.inf:
            return 0.0

    log_val, side = helstrom_core(p, x, "tail")  # type: ignore[misc]
    return log_val if side == "cdf" else log1mexp(log_val)


def eval_logpdf(p: ReducedGammaSum, x: float) -> float:
    """Compute log(f_Q(x))."""
    if math.isnan(x):
        raise ValueError("x must not be NaN")

    if p.support == "point":
        return math.inf if x == 0.0 else -math.inf

    if len(p.ws) == 0 and p.sigma > 0.0:
        if not math.isfinite(x):
            return -math.inf
        return log_norm_pdf(x / p.sigma) - math.log(p.sigma)

    if p.support == "negative":
        assert p.neg is not None
        return eval_logpdf(p.neg, -x)

    if p.support == "positive":
        if x < 0.0 or x == math.inf:
            return -math.inf
        if x == 0.0:
            if p.total_a > 1.0:
                return -math.inf
            if p.total_a < 1.0:
                return math.inf
            return -p.total_b - sum(a * math.log(w) for w, a in zip(p.ws, p.as_))
        if len(p.ws) == 1 and p.bs[0] == 0.0:
            res = _eval_single_central_gamma(p.ws[0], p.as_[0], x, "pdf")
            if res is not None:
                return res
        small = _eval_positive_small_x(p, x)
        if small is not None:
            return small[1]
    else:
        if not math.isfinite(x):
            return -math.inf
        if p.sigma == 0.0 and x == 0.0 and p.total_a <= 1.0:
            return math.inf

    log_val, _ = helstrom_core(p, x, "pdf")  # type: ignore[misc]
    return log_val


def _eval_logtail_and_logpdf(p: ReducedGammaSum, x: float, upper: bool) -> tuple[float, float]:
    """Compute (logsf or logcdf, logpdf) in ONE fused contour quadrature pass."""
    if p.support == "positive":
        if x <= 0.0:
            return (0.0 if upper else -math.inf), eval_logpdf(p, x)
        if len(p.ws) == 1 and p.bs[0] == 0.0:
            r_t = _eval_single_central_gamma(p.ws[0], p.as_[0], x, "sf" if upper else "cdf")
            r_p = _eval_single_central_gamma(p.ws[0], p.as_[0], x, "pdf")
            if r_t is not None and r_p is not None:
                return r_t, r_p
        small = _eval_positive_small_x(p, x)
        if small is not None:
            return (log1mexp(small[0]) if upper else small[0]), small[1]

    if p.sigma == 0.0 and x == 0.0 and p.total_a <= 1.0:
        lt = eval_logsf(p, x) if upper else eval_logcdf(p, x)
        return lt, math.inf

    log_tail, log_pdf, side = helstrom_core(p, x, "both")  # type: ignore[misc]
    if upper:
        lt = log_tail if side == "sf" else log1mexp(log_tail)
    else:
        lt = log_tail if side == "cdf" else log1mexp(log_tail)
    return lt, log_pdf


def _solve_normal_quantile(sigma: float, target_log: float, upper: bool) -> float:
    """Solve log_norm_sf(z) = target_log (or cdf if not upper) via safeguarded Newton."""
    if target_log >= 0.0:
        return -math.inf if upper else math.inf
    if math.isinf(target_log):
        return math.inf if upper else -math.inf

    if target_log == -LN2:
        z = 0.0
    else:
        lo_g = target_log < -LN2
        if lo_g:
            z0 = math.sqrt(
                max(0.0, -2.0 * target_log - math.log(max(1.0, -4.0 * math.pi * target_log)))
            )
        else:
            t_comp = log1mexp(target_log)
            z0 = -math.sqrt(max(0.0, -2.0 * t_comp - math.log(max(1.0, -4.0 * math.pi * t_comp))))

        def g_of(zv: float) -> float:
            return log_norm_sf(zv) - target_log

        g0 = g_of(z0)
        if g0 == 0.0:
            z = z0
        else:
            step = 1.0
            if g0 > 0.0:
                lo_z = z0
                hi_z = z0 + step
                while g_of(hi_z) > 0.0 and hi_z < 1e100:
                    lo_z = hi_z
                    step *= 2.0
                    hi_z = lo_z + step
            else:
                hi_z = z0
                lo_z = z0 - step
                while g_of(lo_z) < 0.0 and lo_z > -1e100:
                    hi_z = lo_z
                    step *= 2.0
                    lo_z = hi_z - step

            z = 0.5 * (lo_z + hi_z)
            for _ in range(60):
                lsf = log_norm_sf(z)
                g = lsf - target_log
                if g > 0.0:
                    lo_z = z
                else:
                    hi_z = z
                if abs(g) <= 1e-14 * max(1.0, abs(target_log)) or (hi_z - lo_z) <= 1e-15 * max(
                    1.0, abs(z)
                ):
                    break
                gp = -safe_exp(log_norm_pdf(z) - lsf)
                z_new = z - g / gp if gp != 0.0 and math.isfinite(gp) else 0.5 * (lo_z + hi_z)
                z = z_new if lo_z < z_new < hi_z else 0.5 * (lo_z + hi_z)

    return sigma * z if upper else -sigma * z


def _solve_positive_log_coord(p: ReducedGammaSum, target_log: float, upper: bool) -> float:
    """Solve logcdf(exp(u)) = target_log (or logsf if upper) on positive support."""
    log_mu = math.log(p.mu) if p.mu > 0.0 and math.isfinite(p.mu) else 0.0
    if not upper and target_log < -5.0:
        u_asymp = (
            target_log
            + math.lgamma(p.total_a + 1.0)
            + sum(a * math.log(w) for w, a in zip(p.ws, p.as_))
            + p.total_b
        ) / p.total_a
        if math.isfinite(u_asymp) and u_asymp < log_mu:
            u0 = max(-700.0, min(700.0, u_asymp))
        else:
            x_est = max(p.mu - p.scale * math.sqrt(max(0.0, -2.0 * target_log)), 1e-100 * p.mu)
            u0 = max(-700.0, min(700.0, math.log(x_est) if x_est > 0.0 else log_mu))
    else:
        u0 = max(-700.0, min(700.0, log_mu))

    def eval_u(uv: float) -> float:
        xv = math.exp(uv)
        return (eval_logsf(p, xv) if upper else eval_logcdf(p, xv)) - target_log

    g0 = eval_u(u0)
    if g0 == 0.0:
        return math.exp(u0)

    step = 1.0
    if (g0 > 0.0) if upper else (g0 < 0.0):
        lo = u0
        hi = min(709.0, lo + step)
        for _ in range(100):
            gv = eval_u(hi)
            if (gv <= 0.0) if upper else (gv >= 0.0):
                break
            if hi >= 709.0:
                break
            lo = hi
            step *= 2.0
            hi = min(709.0, lo + step)
    else:
        hi = u0
        lo = max(-740.0, hi - step)
        for _ in range(100):
            gv = eval_u(lo)
            if (gv >= 0.0) if upper else (gv <= 0.0):
                break
            if lo <= -740.0:
                break
            hi = lo
            step *= 2.0
            lo = max(-740.0, hi - step)

    cur = 0.5 * (lo + hi)
    best_u = cur
    best_abs_g = math.inf
    tol_g = 1e-14 * max(1.0, abs(target_log))

    for _ in range(60):
        x = math.exp(cur)
        lv, lp = _eval_logtail_and_logpdf(p, x, upper=upper)
        g = lv - target_log
        ag = abs(g)
        if ag < best_abs_g:
            best_abs_g = ag
            best_u = cur
        if (g > 0.0) if upper else (g < 0.0):
            lo = cur
        else:
            hi = cur
        if ag <= tol_g or (hi - lo) <= 1e-15 * max(1.0, abs(cur)):
            break
        gp = (-safe_exp(cur + lp - lv)) if upper else safe_exp(cur + lp - lv)
        nxt = cur - g / gp if (gp != 0.0 and math.isfinite(gp)) else 0.5 * (lo + hi)
        if nxt == cur:
            break
        cur = nxt if lo < nxt < hi else 0.5 * (lo + hi)

    best_x = math.exp(best_u)
    if best_u > 1.0 and best_abs_g > 1e-13 and lo > -700.0 and hi < 709.0:
        x_lo = math.exp(lo)
        x_hi = math.exp(hi)
        x_cur = best_x
        for _ in range(4):
            lv, lp = _eval_logtail_and_logpdf(p, x_cur, upper=upper)
            g = lv - target_log
            ag = abs(g)
            if ag < best_abs_g:
                best_abs_g = ag
                best_x = x_cur
            if ag <= 1e-13:
                break
            if (g > 0.0) if upper else (g < 0.0):
                x_lo = x_cur
            else:
                x_hi = x_cur
            gp_x = (-safe_exp(lp - lv)) if upper else safe_exp(lp - lv)
            x_nxt = (
                x_cur - g / gp_x if (gp_x != 0.0 and math.isfinite(gp_x)) else 0.5 * (x_lo + x_hi)
            )
            if x_nxt == x_cur:
                break
            x_cur = x_nxt if x_lo < x_nxt < x_hi else 0.5 * (x_lo + x_hi)
    return best_x


def solve_quantile(p: ReducedGammaSum, target_log: float, upper: bool) -> float:
    """Solve logsf(x) = target_log (if upper) or logcdf(x) = target_log (if not upper)."""
    if p.support == "point":
        return 0.0

    if len(p.ws) == 0 and p.sigma > 0.0:
        return _solve_normal_quantile(p.sigma, target_log, upper)

    if p.support == "negative":
        assert p.neg is not None
        return -solve_quantile(p.neg, target_log, upper=not upper)

    # Exponential exact closed-form fast path
    if len(p.ws) == 1 and p.as_[0] == 1.0 and p.bs[0] == 0.0 and p.sigma == 0.0:
        w = p.ws[0]
        if upper:
            return -w * target_log
        return -w * log1mexp(target_log)

    if p.support == "positive" and not upper:
        return _solve_positive_log_coord(p, target_log, upper=False)

    # Direct coordinate x (upper == True, or support == "real")
    sd = p.scale
    mag = math.sqrt(max(0.0, -2.0 * target_log))
    w_pos_max = max((w for w in p.ws if w > 0.0), default=0.0)
    w_neg_min = min((w for w in p.ws if w < 0.0), default=0.0)
    if upper:
        x0 = p.mu + max(sd * mag, w_pos_max * (-target_log))
    else:
        x0 = p.mu - max(sd * mag, abs(w_neg_min) * (-target_log))

    step = max(sd, 0.5 * abs(x0 - p.mu))
    if not (step > 0.0 and math.isfinite(step)):
        step = 1.0

    def g_direct(xv: float) -> float:
        return (eval_logsf(p, xv) if upper else eval_logcdf(p, xv)) - target_log

    g0 = g_direct(x0)
    if g0 == 0.0:
        return x0

    if upper:
        if g0 > 0.0:
            lo = x0
            hi = lo + step
            for _ in range(1200):
                if not math.isfinite(hi) or hi > 1e300:
                    hi = 1e300
                    break
                if g_direct(hi) <= 0.0:
                    break
                lo = hi
                step *= 2.0
                hi = lo + step
        else:
            hi = x0
            for _ in range(1200):
                if p.support == "positive" and hi - step <= 0.0:
                    # Switch cleanly to log-coordinate instead of slow linear halving
                    return _solve_positive_log_coord(p, target_log, upper=True)
                lo = hi - step
                if not math.isfinite(lo) or lo < -1e300:
                    lo = -1e300
                    break
                if g_direct(lo) >= 0.0:
                    break
                hi = lo
                step *= 2.0
    else:
        if g0 < 0.0:
            lo = x0
            hi = lo + step
            for _ in range(1200):
                if not math.isfinite(hi) or hi > 1e300:
                    hi = 1e300
                    break
                if g_direct(hi) >= 0.0:
                    break
                lo = hi
                step *= 2.0
                hi = lo + step
        else:
            hi = x0
            lo = hi - step
            for _ in range(1200):
                if not math.isfinite(lo) or lo < -1e300:
                    lo = -1e300
                    break
                if g_direct(lo) <= 0.0:
                    break
                hi = lo
                step *= 2.0
                lo = hi - step

    cur = 0.5 * (lo + hi)
    best_cur = cur
    best_abs_g = math.inf
    tol_g = 1e-14 * max(1.0, abs(target_log))

    for _ in range(60):
        lv, lp = _eval_logtail_and_logpdf(p, cur, upper=upper)
        g = lv - target_log
        if upper:
            if g > 0.0:
                lo = cur
            else:
                hi = cur
            gp = -safe_exp(lp - lv)
        else:
            if g > 0.0:
                hi = cur
            else:
                lo = cur
            gp = safe_exp(lp - lv)

        ag = abs(g)
        if ag < best_abs_g:
            best_abs_g = ag
            best_cur = cur

        if ag <= tol_g or (hi - lo) <= 1e-15 * max(1.0, abs(cur)):
            return best_cur
        nxt = cur - g / gp if (gp != 0.0 and math.isfinite(gp)) else 0.5 * (lo + hi)
        if nxt == cur:
            return best_cur
        cur = nxt if lo < nxt < hi else 0.5 * (lo + hi)
    return best_cur


def eval_log_ppf(p: ReducedGammaSum, log_p: float) -> float:
    """Compute exact quantile x such that log P(Q <= x) = log_p (log_p <= 0)."""
    lp = float(log_p)
    if math.isnan(lp) or lp > 0.0:
        raise ValueError(f"log_p must be <= 0.0 (got {log_p})")
    if p.support == "point":
        return 0.0
    if lp == -math.inf:
        return 0.0 if p.support == "positive" else -math.inf
    if lp == 0.0:
        return 0.0 if p.support == "negative" else math.inf
    if p.support == "negative":
        assert p.neg is not None
        return -eval_log_isf(p.neg, lp)
    if lp <= -LN2:
        return solve_quantile(p, lp, upper=False)
    return solve_quantile(p, log1mexp(lp), upper=True)


def eval_log_isf(p: ReducedGammaSum, log_q: float) -> float:
    """Compute exact quantile x such that log P(Q > x) = log_q (log_q <= 0)."""
    lq = float(log_q)
    if math.isnan(lq) or lq > 0.0:
        raise ValueError(f"log_q must be <= 0.0 (got {log_q})")
    if p.support == "point":
        return 0.0
    if lq == 0.0:
        return 0.0 if p.support == "positive" else -math.inf
    if lq == -math.inf:
        return 0.0 if p.support == "negative" else math.inf
    if p.support == "negative":
        assert p.neg is not None
        return -eval_log_ppf(p.neg, lq)
    if lq <= -LN2:
        return solve_quantile(p, lq, upper=True)
    return solve_quantile(p, log1mexp(lq), upper=False)


def eval_ppf(p: ReducedGammaSum, prob: float) -> float:
    """Compute exact quantile x such that P(Q <= x) = prob."""
    prob_f = float(prob)
    if math.isnan(prob_f) or prob_f < 0.0 or prob_f > 1.0:
        raise ValueError(f"Probability p must be in [0, 1] (got {prob})")
    if p.support == "point":
        return 0.0
    if prob_f == 0.0:
        return 0.0 if p.support == "positive" else -math.inf
    if prob_f == 1.0:
        return 0.0 if p.support == "negative" else math.inf

    if p.support == "negative":
        assert p.neg is not None
        return -eval_isf(p.neg, prob_f)

    if len(p.ws) == 1 and p.as_[0] == 1.0 and p.bs[0] == 0.0 and p.sigma == 0.0:
        return -p.ws[0] * math.log1p(-prob_f)

    if prob_f <= 0.5:
        return solve_quantile(p, math.log(prob_f), upper=False)
    return solve_quantile(p, math.log1p(-prob_f), upper=True)


def eval_isf(p: ReducedGammaSum, q: float) -> float:
    """Compute exact inverse survival quantile x such that P(Q > x) = q."""
    q_f = float(q)
    if math.isnan(q_f) or q_f < 0.0 or q_f > 1.0:
        raise ValueError(f"Survival probability q must be in [0, 1] (got {q})")
    if p.support == "point":
        return 0.0
    if q_f == 1.0:
        return 0.0 if p.support == "positive" else -math.inf
    if q_f == 0.0:
        return 0.0 if p.support == "negative" else math.inf

    if p.support == "negative":
        assert p.neg is not None
        return -eval_ppf(p.neg, q_f)

    if len(p.ws) == 1 and p.as_[0] == 1.0 and p.bs[0] == 0.0 and p.sigma == 0.0:
        if q_f <= 0.5:
            return -p.ws[0] * math.log(q_f)
        return -p.ws[0] * math.log1p(-(1.0 - q_f))

    if q_f <= 0.5:
        return solve_quantile(p, math.log(q_f), upper=True)
    return solve_quantile(p, math.log1p(-q_f), upper=False)
