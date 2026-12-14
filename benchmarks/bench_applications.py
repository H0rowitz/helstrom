"""Application benchmarks: Behrens-Fisher vs Welch-Satterthwaite and exact Fay-Feuer Rate CIs."""

from __future__ import annotations

from helstrom import (
    behrens_fisher_crit,
    behrens_fisher_sf,
    behrens_fisher_unconditional_pvalue,
    standardized_rate_ci,
    welch_approx_pvalue,
    welch_t_test,
)


def main() -> None:
    print("=" * 94)
    print("APPLICATION 1: EXACT BEHRENS-FISHER vs WELCH-SATTERTHWAITE")
    print("=" * 94)
    scenarios = [
        ("Small n1=2, n2=50, r=0.5, t=2.5", 1.0, 49.0, 0.5, 2.5),
        ("Extreme tail: n1=2, n2=50, r=0.5, t=6.0", 1.0, 49.0, 0.5, 6.0),
        ("Ultra tail: n1=3, n2=30, r=0.3, t=8.0", 2.0, 29.0, 0.3, 8.0),
        ("Moderate: n1=5, n2=20, r=0.6, t=3.5", 4.0, 19.0, 0.6, 3.5),
        ("Balanced small: n1=4, n2=4, r=0.5, t=4.0", 3.0, 3.0, 0.5, 4.0),
    ]
    print(
        f"{'Scenario':<41} | {'p_welch':>10} | {'p_cond':>10} | {'p_uncond':>10} | {'welch/cond':>10}"
    )
    print("-" * 94)
    for label, nu1, nu2, r, t in scenarios:
        pw = welch_approx_pvalue(t, nu1, nu2, r)
        pc = behrens_fisher_sf(t, nu1, nu2, r)
        pu, _ = behrens_fisher_unconditional_pvalue(t, nu1, nu2)
        ratio = pw / pc if pc > 0 else float("inf")
        print(f"{label:<41} | {pw:10.3e} | {pc:10.3e} | {pu:10.3e} | {ratio:9.2f}x")

    print("\nCritical values (alpha = 0.01) for nu1=1, nu2=49, r=0.5:")
    nu_w = 1.0 / (0.25 / 1.0 + 0.25 / 49.0)
    cw = behrens_fisher_crit(0.01, nu_w, 1.0, r=1.0)
    cc = behrens_fisher_crit(0.01, 1.0, 49.0, r=0.5)
    cu = behrens_fisher_crit(0.01, 1.0, 49.0, r=None)
    print(f"  Welch t_{{df={nu_w:.2f}}} crit: {cw:.6f}")
    print(f"  Conditional exact crit:  {cc:.6f}")
    print(f"  Unconditional exact:     {cu:.6f}")

    wt = welch_t_test(mean1=12.4, var1=9.0, n1=3, mean2=8.1, var2=1.2, n2=25, alpha=0.05)
    print(
        f"\nSample welch_t_test (n1=3, n2=25): t={wt.t_stat:.4f}, df_welch={wt.df_welch:.2f}, "
        f"p_welch={wt.p_welch:.4e}, p_cond={wt.p_conditional_exact:.4e}, p_uncond={wt.p_unconditional_exact:.4e}"
    )

    print("\n" + "=" * 94)
    print("APPLICATION 2: EXACT WEIGHTED-GAMMA STANDARDIZED RATE CI vs SINGLE-GAMMA APPROX")
    print("=" * 94)
    rate_cases = [
        (
            "Sparse skewed strata (Fay-Feuer)",
            [2, 1, 0, 4],
            [0.002, 0.015, 0.080, 0.005],
            "fay_feuer",
        ),
        ("Sparse skewed strata (Tiwari)", [2, 1, 0, 4], [0.002, 0.015, 0.080, 0.005], "tiwari"),
        ("Zero-count extreme skew", [0, 1, 0, 0], [0.001, 0.004, 0.120, 0.002], "fay_feuer"),
        ("Equal strata weights (Garwood)", [3, 5, 2, 0], [0.025, 0.025, 0.025, 0.025], "fay_feuer"),
    ]
    print(f"{'Case':<34} | {'est':>7} | {'exact CI':>19} | {'approx CI':>19} | {'hi diff':>8}")
    print("-" * 94)
    for label, counts, weights, method in rate_cases:
        res = standardized_rate_ci(counts, weights, alpha=0.05, method=method)
        hi_diff = abs(res.upper - res.approx_upper) / res.upper
        ex_ci = f"[{res.lower:.5f}, {res.upper:.5f}]"
        ap_ci = f"[{res.approx_lower:.5f}, {res.approx_upper:.5f}]"
        print(
            f"{label:<34} | {res.estimate:7.5f} | {ex_ci:>19} | {ap_ci:>19} | {100 * hi_diff:7.3f}%"
        )


if __name__ == "__main__":
    main()
