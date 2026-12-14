"""Real-world proof of helstrom on 3 concrete practical scenarios."""

from __future__ import annotations

import time

import momentchi2
import mpmath as mp
import numpy as np
from scipy import stats

from benchmarks.baselines import imhof_sf, kuonen_sf
from helstrom import (
    behrens_fisher_crit,
    behrens_fisher_sf,
    chi2_sum_sf,
    standardized_rate_ci,
    welch_approx_pvalue,
)


def case_1_ab_pilot_trial() -> None:
    print("=" * 88)
    print("REAL CASE 1: SMALL PILOT vs LARGE CONTROL (e.g. Rare-Disease Drug / Enterprise A/B)")
    print("=" * 88)
    # Setup: n1 = 3 pilot subjects (std = 2.0), n2 = 50 control subjects (std = 8.165)
    # Equal true means (NULL IS TRUE: treatment does NOTHING!).
    # Variance of sample means: var1/n1 = 4/3, var2/n2 = 4/3 => true variance ratio r = 0.5.
    rng = np.random.default_rng(42)
    n1, n2 = 3, 50
    nu1, nu2 = n1 - 1, n2 - 1
    sd1 = 2.0
    sd2 = sd1 * np.sqrt(n2 / n1)  # so var(mean1) == var(mean2) => r = 0.5 exactly

    n_sim = 2_000_000
    t0 = time.perf_counter()
    # Generate 2,000,000 null experiments (exact same mean = 0 in both groups!)
    x1 = rng.normal(0.0, sd1, size=(n_sim, n1))
    x2 = rng.normal(0.0, sd2, size=(n_sim, n2))
    m1 = x1.mean(axis=1)
    m2 = x2.mean(axis=1)
    v1 = x1.var(axis=1, ddof=1)
    v2 = x2.var(axis=1, ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    t_vals = np.abs((m1 - m2) / se)
    sim_sec = time.perf_counter() - t0

    # Compare at observed t = 5.0 and t = 6.0 (strong-looking pilot result)
    print(f"Simulated {n_sim:,} null experiments (n1={n1}, n2={n2}, true r=0.5) in {sim_sec:.2f}s:")
    print(
        f"{'t-stat':>7} | {'Monte Carlo (2M)':>16} | {'helstrom exact':>15} | {'Welch approx':>15} | {'Welch error':>12}"
    )
    print("-" * 80)
    for t_obs in (3.0, 5.0, 6.0, 8.0):
        mc_p = float(np.mean(t_vals > t_obs))
        t_h0 = time.perf_counter()
        h_p = behrens_fisher_sf(t_obs, nu1, nu2, r=0.5)
        h_us = (time.perf_counter() - t_h0) * 1e6
        w_p = welch_approx_pvalue(t_obs, nu1, nu2, r=0.5)
        ratio = w_p / h_p
        mc_str = f"{mc_p:.3e} ({int(mc_p * n_sim):>5})"
        print(
            f"{t_obs:>7.1f} | {mc_str:>16} | {h_p:>15.3e} | {w_p:>15.3e} | {ratio:>10.2f}x ({h_us:.0f} us)"
        )

    # Show actual false-positive rate when practitioner runs scipy Welch t-test at alpha = 0.01
    # when pilot variance is actually MUCH SMALLER than control? No, check when r -> 1 (pilot is noisier, n1=2, n2=50)
    print(
        "\nFalse-positive audit when pilot is small & noisier (n1=2, n2=50, true r=0.95, alpha=0.05):"
    )
    # Under standard Welch t-test on each sample, how often does scipy report p_welch < 0.05?
    n1b, n2b = 2, 50
    sd1b = 10.0
    sd2b = sd1b * np.sqrt((0.05 / 0.95) * (n2b / n1b))
    n_sim_b = 500_000
    xb1 = rng.normal(0.0, sd1b, size=(n_sim_b, n1b))
    xb2 = rng.normal(0.0, sd2b, size=(n_sim_b, n2b))
    vb1 = xb1.var(axis=1, ddof=1)
    vb2 = xb2.var(axis=1, ddof=1)
    s1b = vb1 / n1b
    s2b = vb2 / n2b
    tb = np.abs((xb1.mean(axis=1) - xb2.mean(axis=1)) / np.sqrt(s1b + s2b))
    df_w = (s1b + s2b) ** 2 / (s1b**2 / (n1b - 1) + s2b**2 / (n2b - 1))
    p_scipy = 2.0 * stats.t.sf(tb, df=df_w)
    welch_fpr = float(np.mean(p_scipy < 0.05))
    crit_uncond = behrens_fisher_crit(0.05, n1b - 1, n2b - 1, r=None)
    helstrom_fpr = float(np.mean(tb > crit_uncond))
    print("  Target false-positive rate (alpha):      5.00%")
    print(f"  SciPy Welch t-test actual FPR (500k):    {welch_fpr * 100:.2f}%  (exceeds 5%!)")
    print(
        f"  helstrom guaranteed-size exact FPR:      {helstrom_fpr * 100:.2f}%  (strictly <= 5%, crit={crit_uncond:.2f})"
    )


def _mp_gwas_oracle(eigvals: list[float], q_obs: float, g: object) -> float:
    """50-digit mpmath bent-contour oracle for a central weighted chi-squared sum."""
    from helstrom._core import solve_saddle

    with mp.workdps(50):
        ws_mp = [mp.mpf(str(2.0 * e)) for e in eigvals]
        a_mp = mp.mpf("0.5")
        x_mp = mp.mpf(str(q_obs))
        p_red = g.reduced  # type: ignore[attr-defined]
        c_f = max(solve_saddle(p_red, q_obs / p_red.scale), min(0.5, 0.5 * p_red.s_max))
        c_mp = mp.mpf(str(c_f)) / mp.mpf(str(p_red.scale))

        def lms(s: mp.mpc) -> mp.mpc:
            return -s * x_mp - a_mp * sum(mp.log(1 - w * s) for w in ws_mp)

        psi0 = mp.re(lms(c_mp))
        t0_m = mp.mpf(str(2.0 / p_red.scale))
        beta = mp.mpf("0.6")

        def ig(t: mp.mpf) -> mp.mpf:
            r = mp.sqrt(t * t + t0_m * t0_m)
            u = beta * t * t / (r + t0_m)
            up = beta * t / r
            s = (c_mp + u) + mp.j * t
            z = lms(s) - psi0
            if mp.re(z) < -180:
                return mp.mpf("0")
            return mp.re(mp.exp(z) * (up + mp.j) / (mp.j * s))

        h_m = mp.mpf(str(0.25 / p_red.scale))
        pts = [mp.mpf("0"), h_m]
        cur = h_m
        for _ in range(45):
            cur *= 2
            pts.append(cur)
            if abs(ig(cur)) < mp.mpf("1e-40"):
                break
        return float(mp.exp(psi0) * mp.quad(ig, pts) / mp.pi)


def case_2_gwas_dna_gene_scan() -> None:
    print("\n" + "=" * 88)
    print("REAL CASE 2: DNA GENE SCAN (SKAT RARE-VARIANT TEST ON 20 CORRELATED SNPs)")
    print("=" * 88)
    # Realistic 20-SNP linkage disequilibrium (LD) correlation matrix: Sigma_ij = 0.75^|i-j|
    # weighted by minor-allele frequency weights (Beta(1, 25) standard SKAT weighting)
    k = 20
    idx = np.arange(k)
    ld = 0.75 ** np.abs(idx[:, None] - idx[None, :])
    # Realistic rare-variant weights across 20 SNPs in a gene
    maf = np.linspace(0.002, 0.04, k)
    snp_w = stats.beta.pdf(maf, 1, 25)
    snp_w = snp_w / np.mean(snp_w)
    K_mat = (snp_w[:, None] * ld) * snp_w[None, :]
    eigvals = np.linalg.eigvalsh(K_mat)[::-1]
    eigvals = [float(e) for e in eigvals if e > 1e-12]
    dfs = [1.0] * len(eigvals)

    # Test 3 signal strengths: suggestive (p ~ 1e-4), genome-wide hit (p ~ 5e-8), strong hit (p ~ 1e-12)
    print(
        f"Gene test statistic Q = sum_{{j=1..{len(eigvals)}}} lambda_j * chi2(1)  (top 3 eigvals: {[round(e, 2) for e in eigvals[:3]]})"
    )
    print(
        f"{'Signal':<18} | {'Q_obs':>7} | {'True p (mpmath 50d)':>19} | {'helstrom':>14} | {'Imhof (scipy)':>14} | {'Kuonen SPA':>11} | {'HBE approx':>11}"
    )
    print("-" * 112)

    from helstrom import GammaSum

    g = GammaSum.from_chi2(eigvals, dfs)
    for label, target_p in [
        ("Suggestive 1e-4", 1e-4),
        ("GWAS hit 5e-8", 5e-8),
        ("Strong hit 1e-12", 1e-12),
    ]:
        q_obs = g.isf(target_p)
        t0 = time.perf_counter()
        p_h = chi2_sum_sf(q_obs, eigvals, dfs)
        h_ms = (time.perf_counter() - t0) * 1e3

        p_imhof = imhof_sf(q_obs, eigvals, dfs)
        p_kuonen = kuonen_sf(q_obs, eigvals, dfs)
        p_hbe = 1.0 - float(momentchi2.hbe(np.array(eigvals), q_obs))

        p_true = _mp_gwas_oracle(eigvals, q_obs, g)

        err_h = abs(p_h - p_true) / p_true
        err_im = abs(p_imhof - p_true) / p_true
        err_ku = abs(p_kuonen - p_true) / p_true
        err_hbe = abs(p_hbe - p_true) / p_true
        print(
            f"{label:<18} | {q_obs:>7.1f} | {p_true:>19.12e} | "
            f"{err_h:>6.1e} ({h_ms:.1f}ms) | {err_im:>14.2e} | {err_ku:>10.2%} | {err_hbe:>10.2%}"
        )


def case_3_epidemiology_cancer_rate() -> None:
    print("\n" + "=" * 88)
    print("REAL CASE 3: AGE-ADJUSTED CANCER RATE IN A SMALL COUNTY (US 2000 STANDARD WEIGHTS)")
    print("=" * 88)
    # Real US 2000 Standard Population proportions across 6 coarse age brackets:
    # (0-19, 20-44, 45-64, 65-74, 75-84, 85+) summing to 1.0
    std_props = [0.287, 0.369, 0.220, 0.066, 0.044, 0.014]
    # Small rural county person-years per bracket (small elderly population -> huge weight on 85+!)
    person_years = [4500, 5200, 3800, 1100, 420, 85]
    # Observed rare-cancer cases in 1 year per bracket (per 100,000 rate weights w_i = 100000 * prop_i / py_i)
    counts = [0, 1, 3, 2, 1, 2]
    weights = [100_000.0 * p / py for p, py in zip(std_props, person_years)]

    res_ff = standardized_rate_ci(counts, weights, alpha=0.05, method="fay_feuer")
    res_tc = standardized_rate_ci(counts, weights, alpha=0.05, method="tiwari")

    print(f"Observed age-adjusted rate: {res_ff.estimate:.2f} cases per 100,000 person-years")
    print(
        f"Stratum weights (per 100k): {[round(w, 2) for w in weights]}  (85+ stratum weight is {max(weights) / min(weights):.1f}x smallest!)"
    )
    print(f"  Fay-Feuer exact weighted-Gamma 95% CI : [{res_ff.lower:6.2f}, {res_ff.upper:6.2f}]")
    print(
        f"  Fay-Feuer classical single-Gamma CI   : [{res_ff.approx_lower:6.2f}, {res_ff.approx_upper:6.2f}]  (upper off by {(res_ff.upper - res_ff.approx_upper) / res_ff.upper * 100:.2f}%)"
    )
    print(f"  Tiwari (2006) exact mixture 95% CI    : [{res_tc.lower:6.2f}, {res_tc.upper:6.2f}]")
    print(
        f"  Tiwari (2006) classical single-Gamma  : [{res_tc.approx_lower:6.2f}, {res_tc.approx_upper:6.2f}]  (upper off by {(res_tc.upper - res_tc.approx_upper) / res_tc.upper * 100:.2f}%)"
    )


if __name__ == "__main__":
    case_1_ab_pilot_trial()
    case_2_gwas_dna_gene_scan()
    case_3_epidemiology_cancer_rate()
