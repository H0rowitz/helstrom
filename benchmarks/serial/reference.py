"""Independent high precision mpmath reference evaluators (zero helstrom imports)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mpmath as mp


@dataclass(frozen=True)
class ReferenceResult:
    """High precision probability reference with independent self verification."""

    prob: float
    prob_str: str
    log_prob: float
    log_prob_str: str
    dps: int
    cross_check_rel_diff: float
    cross_check_method: str


def _bromwich_log_cdf_at_zero(weights: Sequence[float], dps: int) -> mp.mpf:
    """Evaluate log P(sum_j w_j chi2_1 <= 0) at given decimal digits via vertical Bromwich contour.

    Uses purely real arithmetic along the shifted vertical line Re(s) = c inside the
    analyticity strip (s_min, s_max) of the cumulant generating function
    K(s) = -(1/2) sum_j log(1 - 2 w_j s), with an envelope based cutoff and adaptive
    Gauss Legendre quadrature.
    """
    with mp.workdps(dps + 20):
        gws = [2 * mp.mpf(float(w)) for w in weights if float(w) != 0.0]
        pos = [w for w in gws if w > 0]
        neg = [w for w in gws if w < 0]
        if not neg:
            return mp.mpf("-inf")
        if not pos:
            return mp.mpf("0")

        s_max = min(1 / w for w in pos)
        s_min = max(1 / w for w in neg)
        mu = mp.mpf("0.5") * sum(gws)

        def kp(s: mp.mpf) -> mp.mpf:
            return mp.mpf("0.5") * sum(w / (1 - w * s) for w in gws)

        if mu >= 0:
            hi = mp.mpf(0)
            lo = mp.mpf("0.5") * s_min
            while kp(lo) > 0:
                hi = lo
                lo = mp.mpf("0.5") * (lo + s_min)
            c = mp.findroot(kp, (lo, hi), solver="anderson") if mu > 0 else mp.mpf(0)
            min_shift = mp.mpf("0.05") * abs(s_min)
            if abs(c) < min_shift:
                c = -min_shift
            left_tail = True
        else:
            lo = mp.mpf(0)
            hi = mp.mpf("0.5") * s_max
            while kp(hi) < 0:
                lo = hi
                hi = mp.mpf("0.5") * (hi + s_max)
            c = mp.findroot(kp, (lo, hi), solver="anderson")
            min_shift = mp.mpf("0.05") * s_max
            if abs(c) < min_shift:
                c = min_shift
            left_tail = False

        us = [w / (1 - w * c) for w in gws]
        k0 = -mp.mpf("0.5") * sum(mp.log(1 - w * c) for w in gws)
        kpp0 = mp.mpf("0.5") * sum(u * u for u in us)
        t_scale = 1 / mp.sqrt(kpp0)
        sgn = mp.mpf(-1) if left_tail else mp.mpf(1)

        def log_envelope(t: mp.mpf) -> mp.mpf:
            return -mp.mpf("0.25") * sum(mp.log1p((u * t) ** 2) for u in us)

        target_log = -(dps + 8) * mp.log(10)
        t_max = 4 * t_scale
        while (
            log_envelope(t_max) - mp.log(mp.pi * t_max) > target_log
            and t_max < mp.mpf("1e18") * t_scale
        ):
            t_max *= 2

        def integrand(t: mp.mpf) -> mp.mpf:
            re_part = -mp.mpf("0.25") * sum(mp.log1p((u * t) ** 2) for u in us)
            im_part = mp.mpf("0.5") * sum(mp.atan(u * t) for u in us)
            amp = mp.exp(re_part)
            return sgn * amp * (c * mp.cos(im_part) + t * mp.sin(im_part)) / (c * c + t * t)

        # Geometric panels from 0 to t_max; add a finer initial panel when |c| < t_scale
        pts = [mp.mpf(0)]
        first_step = min(t_scale, abs(c)) if abs(c) > 0 else t_scale
        step = first_step
        while step < t_max:
            pts.append(step)
            step *= 3
        pts.append(t_max)

        val = mp.quad(integrand, pts, method="gauss-legendre")
        log_small = k0 + mp.log(val / mp.pi)
        if left_tail:
            return log_small
        return mp.log(-mp.expm1(log_small))


def mp_imhof_cdf_at_zero(weights: Sequence[float], dps: int = 50) -> mp.mpf:
    """Independent high precision real axis Imhof (1961) Fourier integral for P(sum w_j chi2_1 <= 0).

    Uses zero contour deformation and zero saddlepoint search, serving as a structurally
    distinct cross check for moderate tail probabilities.
    """
    with mp.workdps(dps + 15):
        ws = [mp.mpf(float(w)) for w in weights if float(w) != 0.0]
        if not any(w < 0 for w in ws):
            return mp.mpf(0)
        if not any(w > 0 for w in ws):
            return mp.mpf(1)

        u_scale = 1 / mp.sqrt(sum(w * w for w in ws))

        def log_env(u: mp.mpf) -> mp.mpf:
            return -mp.mpf("0.25") * sum(mp.log1p((w * u) ** 2) for w in ws)

        target_log = -(dps + 6) * mp.log(10)
        u_max = 4 * u_scale
        while (
            log_env(u_max) - mp.log(mp.pi * u_max) > target_log and u_max < mp.mpf("1e14") * u_scale
        ):
            u_max *= 2

        def integrand(u: mp.mpf) -> mp.mpf:
            if u == 0:
                return mp.mpf("0.5") * sum(ws)
            theta = mp.mpf("0.5") * sum(mp.atan(w * u) for w in ws)
            log_rho = mp.mpf("0.25") * sum(mp.log1p((w * u) ** 2) for w in ws)
            return mp.sin(theta) / (u * mp.exp(log_rho))

        pts = [mp.mpf(0)]
        step = u_scale
        while step < u_max:
            pts.append(step)
            step *= 3
        pts.append(u_max)
        val = mp.quad(integrand, pts, method="gauss-legendre")
        return mp.mpf("0.5") - val / mp.pi


def compute_reference(
    weights: Sequence[float],
    *,
    dps: int = 50,
    verify_dps: int = 70,
    also_imhof: bool = False,
) -> ReferenceResult:
    """Compute high precision reference for P(sum_j w_j chi2_1 <= 0) with independent verification."""
    log_p_hi = _bromwich_log_cdf_at_zero(weights, dps=verify_dps)
    with mp.workdps(verify_dps + 20):
        p_hi = mp.exp(log_p_hi)
        if also_imhof and p_hi > mp.mpf("1e-25"):
            p_check = mp_imhof_cdf_at_zero(weights, dps=dps)
            rel_diff = float(abs(p_hi - p_check) / p_hi) if p_hi > 0 else 0.0
            check_label = f"imhof_real_axis_{dps}dps"
        else:
            log_p_lo = _bromwich_log_cdf_at_zero(weights, dps=dps)
            p_check = mp.exp(log_p_lo)
            rel_diff = float(abs(p_hi - p_check) / p_hi) if p_hi > 0 else 0.0
            check_label = f"bromwich_{dps}dps_vs_{verify_dps}dps"

        return ReferenceResult(
            prob=float(p_hi),
            prob_str=mp.nstr(p_hi, 25),
            log_prob=float(log_p_hi),
            log_prob_str=mp.nstr(log_p_hi, 25),
            dps=verify_dps,
            cross_check_rel_diff=rel_diff,
            cross_check_method=check_label,
        )
