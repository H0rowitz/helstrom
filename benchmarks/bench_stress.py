"""Brutal adversarial accuracy, invariance, and speed stress benchmark for helstrom."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Callable

import mpmath as mp

from helstrom import (
    GammaSum,
    behrens_fisher_crit,
    behrens_fisher_sf,
    behrens_fisher_unconditional_pvalue,
    chi2_sum_isf,
    chi2_sum_sf,
    standardized_rate_ci,
)
from helstrom._core import reduce_params, solve_saddle


def mp_helstrom_tail(
    ws: list[float],
    as_: list[float],
    bs: list[float],
    sigma: float,
    x: float,
    side: str = "sf",
    dps: int = 50,
) -> mp.mpf:
    """50-digit mpmath Helstrom saddlepoint contour reference oracle."""
    with mp.workdps(dps):
        w_mp = [mp.mpf(str(w)) for w in ws]
        a_mp = [mp.mpf(str(a)) for a in as_]
        b_mp = [mp.mpf(str(b)) for b in bs]
        s2_mp = mp.mpf(str(sigma)) ** 2
        x_mp = mp.mpf(str(x))

        # Use float solver just to locate the valid real strip point c
        p = reduce_params(ws, as_, bs, sigma)
        x_s = x / p.scale
        c_hat_f = solve_saddle(p, x_s)
        if side == "sf":
            c_f = max(c_hat_f, min(0.5, 0.5 * p.s_max))
        else:
            c_f = min(c_hat_f, -min(0.5, 0.5 * abs(p.s_min)))
        c_mp = mp.mpf(str(c_f)) / mp.mpf(str(p.scale))

        def log_mgf_shifted(s: mp.mpc) -> mp.mpc:
            val = mp.mpf("0.5") * s2_mp * s * s - s * x_mp
            for w, a, b in zip(w_mp, a_mp, b_mp):
                z = 1 - w * s
                val += -a * mp.log(z) + b * (w * s) / z
            return val

        psi0 = mp.re(log_mgf_shifted(c_mp))
        sign = mp.mpf("1") if side == "sf" else mp.mpf("-1")

        # Bend smoothly into left/right half-plane when x != 0 (0 < beta < 1 stays inside Gaussian decay sector)
        use_bend = (x != 0.0) and (p.sig2_s < 0.05)
        beta = mp.mpf("0.6") if use_bend else mp.mpf("0")
        sgn_x = mp.mpf("1") if x > 0 else mp.mpf("-1")
        t0 = mp.mpf(str(1.0 / p.scale)) * mp.mpf("2")

        def integrand(t: mp.mpf) -> mp.mpf:
            if beta != 0:
                r = mp.sqrt(t * t + t0 * t0)
                u = sgn_x * beta * (t * t) / (r + t0)
                up = sgn_x * beta * t / r
                ds_dt = up + mp.j
            else:
                u = mp.mpf("0")
                ds_dt = mp.j
            s = (c_mp + u) + mp.j * t
            z = log_mgf_shifted(s) - psi0
            if mp.re(z) < -180:
                return mp.mpf("0")
            expr = mp.exp(z) * ds_dt / (mp.j * s)
            return sign * mp.re(expr)

        # Geometric panels in mpmath for rock-solid convergence
        h = mp.mpf(str(min(0.5, 0.5 * abs(c_f)) / p.scale))
        if h <= 0:
            h = mp.mpf("1e-3")
        pts = [mp.mpf("0"), h]
        cur = h
        for _ in range(60):
            cur *= 2
            pts.append(cur)
            # Check decay
            if abs(integrand(cur)) < mp.mpf("1e-35"):
                break
        val = mp.quad(integrand, pts)
        return mp.exp(psi0) * val / mp.pi


def mp_behrens_fisher_sf(t: float, nu1: float, nu2: float, r: float, delta: float = 0.0) -> mp.mpf:
    """50-digit mpmath 1D Beta-mixture oracle for Behrens-Fisher P(|T| > t | r, delta)."""
    with mp.workdps(50):
        t_m = mp.mpf(str(t))
        n1 = mp.mpf(str(nu1))
        n2 = mp.mpf(str(nu2))
        r_m = mp.mpf(str(r))
        d_m = mp.mpf(str(delta))
        if t_m <= 0:
            return mp.mpf("1")

        # Given B ~ Beta(n1/2, n2/2), S = (r/n1)*X1 + ((1-r)/n2)*X2 = G * [(r/n1)*B + ((1-r)/n2)*(1-B)]
        # where G ~ chi2(n1 + n2) independent of B.
        # Conditional on B, T / sqrt(c(B)) follows noncentral t with df = n1 + n2, ncp = delta!
        # Even simpler: conditional on (X1, X2), let V = (r/n1)*X1 + ((1-r)/n2)*X2.
        # Use exact 1D integral over u in (0, 1) via Beta(n1/2, n2/2) + Student-t / noncentral-t:
        # For delta == 0: P(|T| > t | B=u) = I_{df / (df + t^2 * c(u))}(df/2, 1/2) where df = n1+n2, c(u) = (r/n1)*u + ((1-r)/n2)*(1-u) -> wait:
        # Careful: T = Z / sqrt(G * c(u)) = [Z / sqrt(G / df)] / sqrt(df * c(u)) => |T| > t <=> |t_df| > t * sqrt(df * c(u))!
        df = n1 + n2
        a1 = n1 / 2
        a2 = n2 / 2
        norm_const = mp.beta(a1, a2)

        if d_m == 0:

            def f(u):
                c_u = (r_m / n1) * u + ((1 - r_m) / n2) * (1 - u)
                tau2 = t_m * t_m * df * c_u
                # 2 * sf_t(sqrt(tau2), df) = betainc(df/2, 1/2, 0, df / (df + tau2), regularized=True)
                p_u = mp.betainc(df / 2, mp.mpf("0.5"), 0, df / (df + tau2), regularized=True)
                return p_u * (u ** (a1 - 1)) * ((1 - u) ** (a2 - 1)) / norm_const

            return mp.quad(
                f,
                [0, mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99"), 1],
            )
        else:
            # For delta != 0, use 50-digit mp_helstrom_tail directly on the 3-term chi2 sum
            ws = [2.0, -2.0 * (t * t) * r / nu1, -2.0 * (t * t) * (1.0 - r) / nu2]
            as_ = [0.5, nu1 / 2.0, nu2 / 2.0]
            bs = [0.5 * delta * delta, 0.0, 0.0]
            return mp_helstrom_tail(ws, as_, bs, 0.0, 0.0, side="sf", dps=55)


def run_suite_a_hostile_oracle() -> list[str]:
    print("=" * 100)
    print("SUITE A: HOSTILE REGIMES vs 50-DIGIT MPMATH ORACLE")
    print("=" * 100)
    failures: list[str] = []

    cases: list[tuple[str, list[float], list[float], list[float], float, list[float], str]] = [
        # (name, ws, as_, bs, sigma, target_ps, side)
        (
            "SKAT/GWAS k=20 (w=1/j^2, df=1)",
            [2.0 / (j * j) for j in range(1, 21)],
            [0.5] * 20,
            [0.0] * 20,
            0.0,
            [5e-2, 5e-8, 1e-12, 1e-15],
            "sf",
        ),
        (
            "HSIC/BHEP k=50 (w=1/j, df=1)",
            [2.0 / j for j in range(1, 51)],
            [0.5] * 50,
            [0.0] * 50,
            0.0,
            [5e-2, 1e-6, 1e-12],
            "sf",
        ),
        (
            "Extreme weight ratio pos [1e6, 1, 1e-6]",
            [1e6, 1.0, 1e-6],
            [1.5, 2.0, 3.0],
            [0.0, 0.0, 0.0],
            0.0,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "sf",
        ),
        (
            "Extreme weight ratio mixed [1e4, -1, 1e-4]",
            [1e4, -1.0, 1e-4],
            [1.0, 2.0, 1.5],
            [0.0, 0.0, 0.0],
            0.0,
            [5e-2, 1e-6, 1e-12],
            "sf",
        ),
        (
            "Tiny fractional shapes [0.15, 0.25, 0.4] mixed",
            [1.5, -1.2, 0.7],
            [0.15, 0.25, 0.4],
            [0.0, 0.0, 0.0],
            0.0,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "sf",
        ),
        (
            "Huge shapes [1e5, 5e5, 2e5] mixed",
            [1.3, -0.9, 0.4],
            [1e5, 5e5, 2e5],
            [0.0, 0.0, 0.0],
            0.0,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "sf",
        ),
        (
            "Huge noncentrality nc=[100, 500, 1000] mixed",
            [2.0, -1.5, 0.8],
            [0.5, 1.0, 1.5],
            [50.0, 250.0, 500.0],
            0.0,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "sf",
        ),
        (
            "Mixed + tiny normal sigma=1e-4",
            [1.0, -0.7],
            [1.0, 1.5],
            [0.5, 0.0],
            1e-4,
            [5e-2, 1e-6, 1e-12],
            "sf",
        ),
        (
            "Mixed + huge normal sigma=1e3",
            [1.0, -0.7],
            [1.0, 1.5],
            [0.5, 0.0],
            1e3,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "sf",
        ),
        (
            "Positive lower tail near 0+ [1, 2, 3]",
            [1.0, 2.0, 3.0],
            [0.5, 1.0, 2.0],
            [0.0, 0.0, 0.0],
            0.0,
            [5e-2, 1e-6, 1e-12, 1e-15],
            "cdf",
        ),
        (
            "Ultra-deep tail p=1e-50, 1e-100 (logsf)",
            [2.0, 1.0, 0.5],
            [1.0, 1.5, 2.0],
            [0.0, 0.0, 0.0],
            0.0,
            [1e-50, 1e-100],
            "logsf",
        ),
    ]

    print(f"{'Regime':<46} | {'target p':>8} | {'rel err':>10} | {'log abs':>10} | {'time us':>8}")
    print("-" * 96)

    for name, ws, as_, bs, sigma, target_ps, mode in cases:
        g = GammaSum(ws, as_, noncentral=bs, sigma=sigma)
        for p_targ in target_ps:
            if mode == "logsf":
                # Pick x via rough asymptotic scaling
                log_t = math.log(p_targ)
                # Solve log_sf(x) = log_t manually via simple bisection
                lo, hi = g.mean, g.mean + g.std * (-log_t) * 2.0
                while g.logsf(hi) > log_t:
                    hi *= 2.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if g.logsf(mid) > log_t:
                        lo = mid
                    else:
                        hi = mid
                x = 0.5 * (lo + hi)
                t0 = time.perf_counter()
                h_log = g.logsf(x)
                dt_us = (time.perf_counter() - t0) * 1e6
                ref = mp_helstrom_tail(ws, as_, bs, sigma, x, side="sf", dps=60)
                ref_log = float(mp.log(ref))
                log_err = abs(h_log - ref_log)
                rel_err = abs(math.expm1(h_log - ref_log)) if log_err < 10 else float("inf")
            elif mode == "sf":
                x = g.isf(p_targ)
                t0 = time.perf_counter()
                h_log = g.logsf(x)
                dt_us = (time.perf_counter() - t0) * 1e6
                h_val = math.exp(h_log)
                ref = mp_helstrom_tail(ws, as_, bs, sigma, x, side="sf", dps=55)
                ref_log = float(mp.log(ref))
                log_err = abs(h_log - ref_log)
                rel_err = float(abs(mp.mpf(h_val) - ref) / ref)
            else:
                x = g.ppf(p_targ)
                t0 = time.perf_counter()
                h_log = g.logcdf(x)
                dt_us = (time.perf_counter() - t0) * 1e6
                h_val = math.exp(h_log)
                ref = mp_helstrom_tail(ws, as_, bs, sigma, x, side="cdf", dps=55)
                ref_log = float(mp.log(ref))
                log_err = abs(h_log - ref_log)
                rel_err = float(abs(mp.mpf(h_val) - ref) / ref)

            flag = ""
            if rel_err > 1e-10 or not math.isfinite(rel_err):
                flag = "  <-- FAIL"
                failures.append(
                    f"Suite A [{name} p={p_targ}]: rel_err={rel_err:.3e}, log_err={log_err:.3e}"
                )
            print(
                f"{name:<46} | {p_targ:>8.1e} | {rel_err:>10.2e} | {log_err:>10.2e} | {dt_us:>8.1f}{flag}"
            )

    return failures


def run_suite_b_randomized_invariants(n_trials: int = 200) -> list[str]:
    print("\n" + "=" * 100)
    print(
        f"SUITE B: {n_trials} RANDOMIZED TORTURE TRIALS (INVARIANTS, ROUND-TRIPS, PDF DERIVATIVE)"
    )
    print("=" * 100)
    rng = random.Random(20261214)
    failures: list[str] = []

    max_sum_err = 0.0
    max_scale_err = 0.0
    max_split_err = 0.0
    max_neg_err = 0.0
    max_ppf_err = 0.0
    max_isf_err = 0.0
    max_pdf_err = 0.0

    for trial in range(n_trials):
        k = rng.randint(1, 10)
        sign_mode = rng.choice(["pos", "neg", "mixed"])
        ws = []
        as_ = []
        bs = []
        for _ in range(k):
            mag = 10.0 ** rng.uniform(-2.0, 2.0)
            if sign_mode == "pos":
                w = mag
            elif sign_mode == "neg":
                w = -mag
            else:
                w = mag if rng.random() < 0.5 else -mag
            a = 10.0 ** rng.uniform(-0.7, 2.0)
            b = 0.0 if rng.random() < 0.6 else 10.0 ** rng.uniform(-1.0, 1.5)
            ws.append(w)
            as_.append(a)
            bs.append(b)
        sigma = 0.0 if rng.random() < 0.6 else 10.0 ** rng.uniform(-2.0, 1.5)

        g = GammaSum(ws, as_, noncentral=bs, sigma=sigma)

        # 1. cdf + sf == 1 around mean
        x_mid = g.mean + rng.uniform(-2.0, 2.0) * g.std
        if g.support == "positive" and x_mid <= 0 or g.support == "negative" and x_mid >= 0:
            x_mid = 0.5 * g.mean
        s_err = abs((g.cdf(x_mid) + g.sf(x_mid)) - 1.0)
        max_sum_err = max(max_sum_err, s_err)
        if s_err > 1e-11:
            failures.append(f"Trial {trial}: cdf+sf-1 = {s_err:.2e}")

        # 2. Scale invariance + permutation + sign flip
        lam = 3.7
        g_scaled = GammaSum([w * lam for w in ws], as_, noncentral=bs, sigma=sigma * lam)
        err_sc = abs(g.logsf(x_mid) - g_scaled.logsf(x_mid * lam))
        max_scale_err = max(max_scale_err, err_sc)
        if err_sc > 1e-10:
            failures.append(f"Trial {trial}: scale inv err = {err_sc:.2e}")

        g_neg = GammaSum([-w for w in ws], as_, noncentral=bs, sigma=sigma)
        err_neg = abs(g.logsf(x_mid) - g_neg.logcdf(-x_mid))
        max_neg_err = max(max_neg_err, err_neg)
        if err_neg > 1e-10:
            failures.append(f"Trial {trial}: neg symmetry err = {err_neg:.2e}")

        # 3. Shape splitting invariance (split term 0 into 0.3 + 0.7)
        ws_sp = [ws[0], ws[0]] + ws[1:]
        as_sp = [0.3 * as_[0], 0.7 * as_[0]] + as_[1:]
        bs_sp = [0.3 * bs[0], 0.7 * bs[0]] + bs[1:]
        g_sp = GammaSum(ws_sp, as_sp, noncentral=bs_sp, sigma=sigma)
        err_sp = abs(g.logsf(x_mid) - g_sp.logsf(x_mid))
        max_split_err = max(max_split_err, err_sp)
        if err_sp > 1e-11:
            failures.append(f"Trial {trial}: split inv err = {err_sp:.2e}")

        # 4. Quantile round-trips at extreme tails
        for p_q in (1e-12, 1e-6, 0.05):
            xq_hi = g.isf(p_q)
            e_hi = abs(g.logsf(xq_hi) - math.log(p_q))
            max_isf_err = max(max_isf_err, e_hi)
            if e_hi > 1e-9 or not math.isfinite(e_hi):
                failures.append(
                    f"Trial {trial}: isf({p_q}) round-trip err = {e_hi:.2e} (k={k}, mode={sign_mode})"
                )

            xq_lo = g.ppf(p_q)
            e_lo = abs(g.logcdf(xq_lo) - math.log(p_q))
            max_ppf_err = max(max_ppf_err, e_lo)
            if e_lo > 1e-9 or not math.isfinite(e_lo):
                failures.append(
                    f"Trial {trial}: ppf({p_q}) round-trip err = {e_lo:.2e} (k={k}, mode={sign_mode})"
                )

        # 5. PDF matches central finite difference of CDF/SF
        h_fd = max(1e-6 * g.std, 1e-7 * abs(x_mid))
        if g.support == "positive" and x_mid - h_fd <= 0:
            h_fd = 0.25 * x_mid
        elif g.support == "negative" and x_mid + h_fd >= 0:
            h_fd = 0.25 * abs(x_mid)
        if x_mid >= g.mean:
            fd_pdf = (g.sf(x_mid - h_fd) - g.sf(x_mid + h_fd)) / (2.0 * h_fd)
        else:
            fd_pdf = (g.cdf(x_mid + h_fd) - g.cdf(x_mid - h_fd)) / (2.0 * h_fd)
        ana_pdf = g.pdf(x_mid)
        if ana_pdf > 1e-12 and fd_pdf > 0:
            pdf_rel = abs(ana_pdf - fd_pdf) / ana_pdf
            max_pdf_err = max(max_pdf_err, pdf_rel)
            if pdf_rel > 1e-5:
                failures.append(f"Trial {trial}: pdf vs FD rel err = {pdf_rel:.2e}")

    print(f"  max |cdf + sf - 1|       : {max_sum_err:.2e}")
    print(f"  max scale invariance err : {max_scale_err:.2e}")
    print(f"  max sign-flip symm err   : {max_neg_err:.2e}")
    print(f"  max shape-split inv err  : {max_split_err:.2e}")
    print(f"  max isf log-roundtrip    : {max_isf_err:.2e}")
    print(f"  max ppf log-roundtrip    : {max_ppf_err:.2e}")
    print(f"  max pdf vs finite-diff   : {max_pdf_err:.2e}")
    print(f"  failures                 : {len(failures)}")
    return failures


def run_suite_c_behrens_fisher() -> list[str]:
    print("\n" + "=" * 100)
    print("SUITE C: BEHRENS-FISHER ADVERSARIAL ORACLE & GLOBAL MAXIMIZATION AUDIT")
    print("=" * 100)
    failures: list[str] = []

    # 1. Exact conditional p-values & noncentral power vs 50-digit mpmath
    bf_cases = [
        (1, 1, 0.5, 3.0, 0.0),
        (1, 100, 0.2, 6.0, 0.0),
        (2, 500, 0.5, 8.0, 0.0),
        (5, 50, 0.8, 12.0, 0.0),
        (100, 100, 0.3, 6.0, 0.0),
        (2, 20, 0.5, 3.5, 2.5),
        (3, 15, 0.7, 5.0, 4.0),
    ]
    max_bf_rel = 0.0
    for nu1, nu2, r, t, delta in bf_cases:
        val = behrens_fisher_sf(t, nu1, nu2, r, delta=delta)
        ref = mp_behrens_fisher_sf(t, nu1, nu2, r, delta=delta)
        rel = float(abs(mp.mpf(val) - ref) / ref)
        max_bf_rel = max(max_bf_rel, rel)
        flag = " <-- FAIL" if rel > 1e-11 else ""
        if flag:
            failures.append(f"BF({nu1},{nu2},r={r},t={t},d={delta}): rel={rel:.2e}")
        print(
            f"  BF(nu1={nu1:>3}, nu2={nu2:>3}, r={r:.1f}, t={t:>4.1f}, d={delta:.1f}) | p={val:.6e} | rel={rel:.2e}{flag}"
        )

    # 2. Check unconditional maximization against dense 501-point grid (including noncentral!)
    uncond_cases = [
        (1, 10, 2.0, 0.0),
        (2, 50, 4.0, 0.0),
        (3, 3, 2.5, 0.0),
        (10, 100, 3.0, 0.0),
        (2, 20, 3.5, 2.0),
        (4, 15, 2.0, 3.0),
        (5, 5, 1.5, 4.0),
    ]
    max_miss = 0.0
    for nu1, nu2, t, delta in uncond_cases:
        p_u, r_star = behrens_fisher_unconditional_pvalue(t, nu1, nu2, delta=delta)
        grid_max = max(behrens_fisher_sf(t, nu1, nu2, i / 500.0, delta=delta) for i in range(501))
        miss = max(0.0, (grid_max - p_u) / max(grid_max, 1e-300))
        max_miss = max(max_miss, miss)
        flag = " <-- MISSED PEAK" if miss > 1e-8 else ""
        if flag:
            failures.append(
                f"BF uncond({nu1},{nu2},t={t},d={delta}): missed grid max by {miss:.2e}"
            )
        print(
            f"  Uncond({nu1:>2},{nu2:>3},t={t:.1f},d={delta:.1f}): p={p_u:.6e} at r*={r_star:.4f} | grid_miss={miss:.2e}{flag}"
        )

    # 3. Critical value round-trip check
    max_crit_err = 0.0
    for nu1, nu2, alpha in [(1, 20, 0.05), (2, 50, 0.01), (5, 30, 1e-4), (10, 10, 1e-6)]:
        tc = behrens_fisher_crit(alpha, nu1, nu2)
        p_chk, _ = behrens_fisher_unconditional_pvalue(tc, nu1, nu2)
        err = abs(p_chk - alpha) / alpha
        max_crit_err = max(max_crit_err, err)
        if err > 1e-9:
            failures.append(f"BF crit({alpha},{nu1},{nu2}): rel err={err:.2e}")
    print(f"  max BF oracle rel err : {max_bf_rel:.2e}")
    print(f"  max BF grid peak miss : {max_miss:.2e}")
    print(f"  max BF crit roundtrip : {max_crit_err:.2e}")
    return failures


def run_suite_d_speed_scaling() -> None:
    print("\n" + "=" * 100)
    print("SUITE D: SPEED SCALING & COST BREAKDOWN (MEDIAN / P95 MICROSECONDS)")
    print("=" * 100)

    def bench(fn: Callable[[], object], reps: int = 40) -> tuple[float, float]:
        fn()  # warmup
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e6)
        times.sort()
        return statistics.median(times), times[int(0.95 * (reps - 1))]

    # Count eval_pt calls by monkeypatching / simple timing across k
    rows = [
        ("k=1  chi2(5) sf (p~1e-2)", lambda: chi2_sum_sf(15.0, [1.0], [5.0])),
        ("k=1  chi2(5) sf (p~1e-12)", lambda: chi2_sum_sf(63.0, [1.0], [5.0])),
        ("k=3  Behrens-Fisher sf (2,20)", lambda: behrens_fisher_sf(3.5, 2, 20, 0.5)),
        ("k=3  Behrens-Fisher uncond", lambda: behrens_fisher_unconditional_pvalue(3.5, 2, 20)),
        ("k=3  Behrens-Fisher crit", lambda: behrens_fisher_crit(0.05, 2, 20)),
        (
            "k=4  pos chi2 sf (p~1e-6)",
            lambda: chi2_sum_sf(121.74, [1.0, 2.5, 4.0, 0.5], [2, 2, 2, 2]),
        ),
        (
            "k=4  pos chi2 isf (p=1e-6)",
            lambda: chi2_sum_isf(1e-6, [1.0, 2.5, 4.0, 0.5], [2, 2, 2, 2]),
        ),
        (
            "k=10 SKAT spectrum sf (p~1e-8)",
            lambda: chi2_sum_sf(55.0, [1.0 / (j * j) for j in range(1, 11)], [1] * 10),
        ),
        (
            "k=20 SKAT spectrum sf (p~1e-8)",
            lambda: chi2_sum_sf(55.0, [1.0 / (j * j) for j in range(1, 21)], [1] * 20),
        ),
        (
            "k=50 HSIC spectrum sf (p~1e-6)",
            lambda: chi2_sum_sf(45.0, [1.0 / j for j in range(1, 51)], [1] * 50),
        ),
        (
            "k=100 spectrum sf (p~1e-6)",
            lambda: chi2_sum_sf(50.0, [1.0 / j for j in range(1, 101)], [1] * 100),
        ),
        (
            "Rate CI (4 strata, Fay-Feuer)",
            lambda: standardized_rate_ci([2, 1, 0, 4], [0.002, 0.015, 0.08, 0.005]),
        ),
    ]
    print(f"{'Workload':<36} | {'median us':>10} | {'p95 us':>10}")
    print("-" * 64)
    for label, fn in rows:
        reps = (
            15
            if ("k=50" in label or "k=100" in label or "uncond" in label or "crit" in label)
            else 40
        )
        med, p95 = bench(fn, reps=reps)
        print(f"{label:<36} | {med:>10.1f} | {p95:>10.1f}")


if __name__ == "__main__":
    all_failures: list[str] = []
    all_failures.extend(run_suite_a_hostile_oracle())
    all_failures.extend(run_suite_b_randomized_invariants(200))
    all_failures.extend(run_suite_c_behrens_fisher())
    run_suite_d_speed_scaling()
    print("\n" + "=" * 100)
    print(f"TOTAL STRESS FAILURES: {len(all_failures)}")
    for f in all_failures[:25]:
        print("  -", f)
    print("=" * 100)
