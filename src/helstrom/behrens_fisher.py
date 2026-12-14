"""Exact Behrens-Fisher distribution, unconditional size, and Welch t-test comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass

from helstrom._math_utils import safe_exp
from helstrom.gamma_sum import chi2_sum_logsf, chi2_sum_sf

_PHI = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True, slots=True)
class WelchTestResult:
    """Comparison of Welch-Satterthwaite approximation vs exact conditional & unconditional tests."""

    t_stat: float
    r_hat: float
    df_welch: float
    p_welch: float
    p_conditional_exact: float
    p_unconditional_exact: float
    r_worst: float
    crit_welch: float
    crit_conditional_exact: float
    crit_unconditional_exact: float


def _validate_bf_params(
    t: float, nu1: float, nu2: float, r: float, delta: float
) -> tuple[float, float, float, float, float]:
    tf = float(t)
    nu1f = float(nu1)
    nu2f = float(nu2)
    rf = float(r)
    df = float(delta)
    if math.isnan(tf) or not (
        math.isfinite(nu1f) and math.isfinite(nu2f) and math.isfinite(rf) and math.isfinite(df)
    ):
        raise ValueError("All Behrens-Fisher parameters must be finite (and t must not be NaN)")
    if nu1f <= 0.0 or nu2f <= 0.0:
        raise ValueError("Degrees of freedom nu1 and nu2 must be > 0")
    if rf < 0.0 or rf > 1.0:
        raise ValueError("Variance-ratio parameter r must be in [0, 1]")
    return tf, nu1f, nu2f, rf, df


def behrens_fisher_logsf(
    t: float,
    nu1: float,
    nu2: float,
    r: float,
    delta: float = 0.0,
) -> float:
    """Exact log two-sided survival probability log P(|T| > |t| | r, delta)."""
    tf, nu1f, nu2f, rf, df = _validate_bf_params(t, nu1, nu2, r, delta)
    t_abs = abs(tf)
    if t_abs == 0.0:
        return 0.0
    if math.isinf(t_abs):
        return -math.inf

    if t_abs > 1e140 and df == 0.0:
        # Exact leading asymptotic for |T| -> inf:
        # P(|T| > t | r, 0) ~ t^(-2A) * 2^A * Gamma(A + 0.5) / (sqrt(pi) * Gamma(A + 1) * prod((2*w_i)^a_i))
        a_tot = 0.0
        log_prod = 0.0
        if rf > 0.0:
            a1 = 0.5 * nu1f
            a_tot += a1
            log_prod += a1 * math.log(2.0 * rf / nu1f)
        if rf < 1.0:
            a2 = 0.5 * nu2f
            a_tot += a2
            log_prod += a2 * math.log(2.0 * (1.0 - rf) / nu2f)
        return (
            -2.0 * a_tot * math.log(t_abs)
            + a_tot * math.log(2.0)
            + math.lgamma(a_tot + 0.5)
            - 0.5 * math.log(math.pi)
            - math.lgamma(a_tot + 1.0)
            - log_prod
        )

    if t_abs > 1.0:
        inv_t = 1.0 / t_abs
        inv_t2 = inv_t * inv_t
        if inv_t2 < 1e-290:
            return -math.inf
        lams = [inv_t2]
        dfs = [1.0]
        ncs = [df * df]
        if rf > 0.0:
            lams.append(-rf / nu1f)
            dfs.append(nu1f)
            ncs.append(0.0)
        if rf < 1.0:
            lams.append(-(1.0 - rf) / nu2f)
            dfs.append(nu2f)
            ncs.append(0.0)
    else:
        t2 = t_abs * t_abs
        if t2 == 0.0:
            return 0.0
        lams = [1.0]
        dfs = [1.0]
        ncs = [df * df]
        if rf > 0.0:
            lams.append(-t2 * rf / nu1f)
            dfs.append(nu1f)
            ncs.append(0.0)
        if rf < 1.0:
            lams.append(-t2 * (1.0 - rf) / nu2f)
            dfs.append(nu2f)
            ncs.append(0.0)
    return chi2_sum_logsf(0.0, lams, dfs, nc=ncs)


def behrens_fisher_sf(
    t: float,
    nu1: float,
    nu2: float,
    r: float,
    delta: float = 0.0,
) -> float:
    """Exact two-sided survival probability P(|T| > |t| | r, delta)."""
    return safe_exp(behrens_fisher_logsf(t, nu1, nu2, r, delta=delta))


def behrens_fisher_unconditional_pvalue(
    t: float,
    nu1: float,
    nu2: float,
    r_bounds: tuple[float, float] = (0.0, 1.0),
    delta: float = 0.0,
) -> tuple[float, float]:
    """Compute exact supremum (max_pvalue, r_worst) over r in [r_lo, r_hi]."""
    r_lo, r_hi = float(r_bounds[0]), float(r_bounds[1])
    if not (math.isfinite(r_lo) and math.isfinite(r_hi)):
        raise ValueError("r_bounds must be finite")
    if r_lo < 0.0 or r_lo > r_hi or r_hi > 1.0:
        raise ValueError(f"Require 0.0 <= r_lo <= r_hi <= 1.0 (got {r_bounds})")

    tf, nu1f, nu2f, _, df = _validate_bf_params(t, nu1, nu2, r_lo, delta)
    if r_lo == r_hi:
        return safe_exp(behrens_fisher_logsf(tf, nu1f, nu2f, r_lo, delta=df)), r_lo
    if tf == 0.0:
        return 1.0, r_lo
    if math.isinf(tf):
        return 0.0, r_lo

    # For delta == 0, r -> P(|T| > t | r) is strictly convex on [0, 1] by Jensen's inequality
    # on v -> erfc(t * sqrt(v / 2)), so the supremum on [r_lo, r_hi] is always at an endpoint.
    if df == 0.0:
        lp_lo = behrens_fisher_logsf(tf, nu1f, nu2f, r_lo, delta=0.0)
        lp_hi = behrens_fisher_logsf(tf, nu1f, nu2f, r_hi, delta=0.0)
        if lp_hi > lp_lo:
            return safe_exp(lp_hi), r_hi
        return safe_exp(lp_lo), r_lo

    n_grid = 32
    step = (r_hi - r_lo) / n_grid
    grid = [r_lo + j * step for j in range(n_grid + 1)]
    grid[-1] = r_hi

    def eval_r(rv: float) -> float:
        return behrens_fisher_logsf(tf, nu1f, nu2f, rv, delta=df)

    vals = [eval_r(rv) for rv in grid]
    best_idx = max(range(len(vals)), key=lambda i: vals[i])
    best_logp = vals[best_idx]
    best_r = grid[best_idx]

    brackets: list[tuple[float, float]] = []
    for j in range(1, n_grid):
        if vals[j] >= vals[j - 1] and vals[j] >= vals[j + 1]:
            brackets.append((grid[j - 1], grid[j + 1]))
    if df != 0.0:
        brackets.append((grid[0], grid[1]))
        brackets.append((grid[n_grid - 1], grid[n_grid]))

    for a, b in brackets:
        c = b - _PHI * (b - a)
        d = a + _PHI * (b - a)
        fc = eval_r(c)
        fd = eval_r(d)
        while b - a > 1e-12:
            if fc < fd:
                a = c
                c = d
                fc = fd
                d = a + _PHI * (b - a)
                fd = eval_r(d)
            else:
                b = d
                d = c
                fd = fc
                c = b - _PHI * (b - a)
                fc = eval_r(c)
        mid = 0.5 * (a + b)
        fmid = eval_r(mid)
        for cand_r, cand_lp in ((c, fc), (d, fd), (mid, fmid)):
            if cand_lp > best_logp:
                best_logp = cand_lp
                best_r = cand_r

    return safe_exp(best_logp), best_r


def behrens_fisher_crit(
    alpha: float,
    nu1: float,
    nu2: float,
    r: float | None = None,
    r_bounds: tuple[float, float] = (0.0, 1.0),
) -> float:
    """Compute exact conditional (r given) or unconditional (r=None) critical value."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be in (0, 1) (got {alpha})")
    nu1f = float(nu1)
    nu2f = float(nu2)
    if not (math.isfinite(nu1f) and math.isfinite(nu2f)) or nu1f <= 0.0 or nu2f <= 0.0:
        raise ValueError("Degrees of freedom nu1 and nu2 must be > 0")

    if r is not None:
        rf = float(r)
        if not math.isfinite(rf) or rf < 0.0 or rf > 1.0:
            raise ValueError("r must be finite and in [0, 1]")

        def log_p_of_t(tv: float) -> float:
            return behrens_fisher_logsf(tv, nu1f, nu2f, rf)
    else:
        r_lo, r_hi = float(r_bounds[0]), float(r_bounds[1])
        if not (math.isfinite(r_lo) and math.isfinite(r_hi)):
            raise ValueError("r_bounds must be finite")
        if r_lo < 0.0 or r_lo > r_hi or r_hi > 1.0:
            raise ValueError(f"Require 0.0 <= r_lo <= r_hi <= 1.0 (got {r_bounds})")

        def log_p_of_t(tv: float) -> float:
            # For delta == 0, r -> P(|T| > t | r) is strictly convex, so max is at endpoints
            if r_lo == r_hi:
                return behrens_fisher_logsf(tv, nu1f, nu2f, r_lo)
            return max(
                behrens_fisher_logsf(tv, nu1f, nu2f, r_lo),
                behrens_fisher_logsf(tv, nu1f, nu2f, r_hi),
            )

    log_alpha = math.log(alpha_f)

    def h(u: float) -> float:
        return log_p_of_t(math.exp(u)) - log_alpha

    u0 = 0.0
    h0 = h(u0)
    if h0 == 0.0:
        return 1.0

    step = 1.0
    if h0 > 0.0:
        lo, h_lo = u0, h0
        hi = min(700.0, lo + step)
        h_hi = h(hi)
        while h_hi > 0.0 and hi < 700.0:
            lo, h_lo = hi, h_hi
            step *= 2.0
            hi = min(700.0, lo + step)
            h_hi = h(hi)
    else:
        hi, h_hi = u0, h0
        lo = max(-700.0, hi - step)
        h_lo = h(lo)
        while h_lo < 0.0 and lo > -700.0:
            hi, h_hi = lo, h_lo
            step *= 2.0
            lo = max(-700.0, hi - step)
            h_lo = h(lo)

    if h_lo == 0.0:
        return math.exp(lo)
    if h_hi == 0.0:
        return math.exp(hi)

    u_prev, h_prev = lo, h_lo
    u_cur, h_cur = 0.5 * (lo + hi), 0.0
    tol = 1e-13 * max(1.0, abs(log_alpha))

    for _ in range(80):
        h_cur = h(u_cur)
        if h_cur > 0.0:
            lo, h_lo = u_cur, h_cur
        else:
            hi, h_hi = u_cur, h_cur

        if abs(h_cur) <= tol or (hi - lo) <= 1e-14:
            return math.exp(u_cur)

        denom = h_cur - h_prev
        u_sec = u_cur - h_cur * (u_cur - u_prev) / denom if denom != 0.0 else math.nan

        if lo < u_sec < hi and abs(u_sec - u_cur) < 0.9 * (hi - lo):
            u_next = u_sec
        else:
            u_next = 0.5 * (lo + hi)

        u_prev, h_prev = u_cur, h_cur
        u_cur = u_next

    return math.exp(u_cur)


def welch_satterthwaite_df(var1: float, n1: float, var2: float, n2: float) -> float:
    """Compute Welch-Satterthwaite effective degrees of freedom."""
    v1, v2 = float(var1), float(var2)
    n1f, n2f = float(n1), float(n2)
    if not (math.isfinite(v1) and math.isfinite(v2) and math.isfinite(n1f) and math.isfinite(n2f)):
        raise ValueError("All arguments must be finite")
    if v1 < 0.0 or v2 < 0.0 or (v1 == 0.0 and v2 == 0.0):
        raise ValueError("Sample variances must be >= 0 and not both 0")
    if n1f <= 1.0 or n2f <= 1.0:
        raise ValueError("Sample sizes n1 and n2 must be > 1")

    s1 = v1 / n1f
    s2 = v2 / n2f
    m = max(s1, s2)
    u1 = s1 / m
    u2 = s2 / m
    num = (u1 + u2) ** 2
    den = (u1 * u1) / (n1f - 1.0) + (u2 * u2) / (n2f - 1.0)
    return num / den


def student_t_sf(t: float, df: float) -> float:
    """Exact two-sided Student-t survival probability P(|t_df| > |t|) for any real df > 0."""
    tf = float(t)
    dff = float(df)
    if math.isnan(tf) or not math.isfinite(dff):
        raise ValueError("t must not be NaN and df must be finite")
    if dff <= 0.0:
        raise ValueError("df must be > 0")
    t_abs = abs(tf)
    if t_abs == 0.0:
        return 1.0
    if math.isinf(t_abs):
        return 0.0
    if t_abs > 1e140:
        a = 0.5 * dff
        log_sf = (
            -dff * math.log(t_abs)
            + a * math.log(dff)
            + math.lgamma(a + 0.5)
            - 0.5 * math.log(math.pi)
            - math.lgamma(a + 1.0)
        )
        return safe_exp(log_sf)
    if t_abs > 1.0:
        inv_t = 1.0 / t_abs
        inv_t2 = inv_t * inv_t
        if inv_t2 < 1e-290:
            return 0.0
        return chi2_sum_sf(0.0, [inv_t2, -1.0 / dff], [1.0, dff])
    t2 = t_abs * t_abs
    if t2 == 0.0:
        return 1.0
    return chi2_sum_sf(0.0, [1.0, -t2 / dff], [1.0, dff])


def welch_approx_pvalue(t: float, nu1: float, nu2: float, r: float) -> float:
    """Welch-Satterthwaite approximate two-sided p-value given nu1, nu2, and variance ratio r."""
    tf, nu1f, nu2f, rf, _ = _validate_bf_params(t, nu1, nu2, r, 0.0)
    nu_w = 1.0 / ((rf * rf) / nu1f + ((1.0 - rf) * (1.0 - rf)) / nu2f)
    return student_t_sf(tf, nu_w)


def welch_t_test(
    mean1: float,
    var1: float,
    n1: float,
    mean2: float,
    var2: float,
    n2: float,
    alpha: float = 0.05,
) -> WelchTestResult:
    """Compare Welch-Satterthwaite approximation against exact conditional & unconditional Behrens-Fisher."""
    m1, m2 = float(mean1), float(mean2)
    v1, v2 = float(var1), float(var2)
    n1f, n2f = float(n1), float(n2)
    alpha_f = float(alpha)
    if not (math.isfinite(m1) and math.isfinite(m2) and math.isfinite(alpha_f)):
        raise ValueError("All arguments must be finite")
    if alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError("alpha must be in (0, 1)")

    df_welch = welch_satterthwaite_df(v1, n1f, v2, n2f)
    s1 = v1 / n1f
    s2 = v2 / n2f
    t_stat = (m1 - m2) / math.sqrt(s1 + s2)
    r_hat = s1 / (s1 + s2)
    nu1 = n1f - 1.0
    nu2 = n2f - 1.0

    p_welch = student_t_sf(t_stat, df_welch)
    p_cond = behrens_fisher_sf(t_stat, nu1, nu2, r_hat)
    p_uncond, r_worst = behrens_fisher_unconditional_pvalue(t_stat, nu1, nu2)
    crit_welch = behrens_fisher_crit(alpha_f, df_welch, 1.0, r=1.0)
    crit_cond = behrens_fisher_crit(alpha_f, nu1, nu2, r=r_hat)
    crit_uncond = behrens_fisher_crit(alpha_f, nu1, nu2, r=None)

    return WelchTestResult(
        t_stat=t_stat,
        r_hat=r_hat,
        df_welch=df_welch,
        p_welch=p_welch,
        p_conditional_exact=p_cond,
        p_unconditional_exact=p_uncond,
        r_worst=r_worst,
        crit_welch=crit_welch,
        crit_conditional_exact=crit_cond,
        crit_unconditional_exact=crit_uncond,
    )
