"""Application benchmarks: Behrens Fisher vs Welch Satterthwaite and standardized rate CIs."""

from __future__ import annotations

from helstrom import (
    behrens_fisher_crit,
    behrens_fisher_sf,
    behrens_fisher_unconditional_pvalue,
    standardized_rate_ci,
    welch_approx_pvalue,
    welch_t_test,
)
from helstrom.rate_ci import experimental_weighted_gamma_rate_ci


def main() -> None:
    print("=" * 96)
    print(
        "APPLICATION 1: BEHRENS FISHER (KNOWN VARIANCE SHARE & WORST CASE) vs WELCH SATTERTHWAITE"
    )
    print("=" * 96)
    scenarios = [
        ("Small n1=2, n2=50, r=0.5, t=2.5", 1.0, 49.0, 0.5, 2.5),
        ("Extreme tail: n1=2, n2=50, r=0.5, t=6.0", 1.0, 49.0, 0.5, 6.0),
        ("Ultra tail: n1=3, n2=30, r=0.3, t=8.0", 2.0, 29.0, 0.3, 8.0),
        ("Moderate: n1=5, n2=20, r=0.6, t=3.5", 4.0, 19.0, 0.6, 3.5),
        ("Balanced small: n1=4, n2=4, r=0.5, t=4.0", 3.0, 3.0, 0.5, 4.0),
    ]
    print(
        f"{'Scenario':<41} | {'p_welch':>10} | {'p_known_r':>10} | "
        f"{'p_worst':>10} | {'welch/known':>11}"
    )
    print("=" * 96)
    for label, nu1, nu2, r, t in scenarios:
        pw = welch_approx_pvalue(t, nu1, nu2, r)
        pk = behrens_fisher_sf(t, nu1, nu2, r)
        pu, _ = behrens_fisher_unconditional_pvalue(t, nu1, nu2)
        ratio = pw / pk if pk > 0 else float("inf")
        print(f"{label:<41} | {pw:10.3e} | {pk:10.3e} | {pu:10.3e} | {ratio:10.2f}x")

    print("\nCritical values (alpha = 0.01) for nu1=1, nu2=49, known true r=0.5:")
    nu_w = 1.0 / (0.25 / 1.0 + 0.25 / 49.0)
    cw = behrens_fisher_crit(0.01, nu_w, 1.0, r=1.0)
    ck = behrens_fisher_crit(0.01, 1.0, 49.0, r=0.5)
    cu = behrens_fisher_crit(0.01, 1.0, 49.0, r=None)
    print(f"  Welch approx t_{{df={nu_w:.2f}}} crit:    {cw:.6f}")
    print(f"  Known true r=0.5 exact crit:  {ck:.6f}")
    print(f"  Conservative worst case crit: {cu:.6f}")

    wt = welch_t_test(mean1=12.4, var1=9.0, n1=3, mean2=8.1, var2=1.2, n2=25, alpha=0.05)
    print(
        f"\nSample welch_t_test (n1=3, n2=25): t={wt.t_stat:.4f}, df_welch={wt.df_welch:.2f}, "
        f"p_welch={wt.p_welch:.4e}, p_worst_case={wt.p_worst_case:.4e}, "
        f"crit_welch={wt.crit_welch:.4f}, crit_worst_case={wt.crit_worst_case:.4f}"
    )
    print(
        "Note: plug in evaluation at sample r_hat is omitted because it does not control "
        "false alarm rate."
    )

    print("\n" + "=" * 96)
    print("APPLICATION 2: PUBLISHED STANDARDIZED RATE CIs vs EXPERIMENTAL WEIGHTED GAMMA")
    print("=" * 96)
    rate_cases = [
        (
            "Sparse skewed (Fay Feuer)",
            [2, 1, 0, 4],
            [0.002, 0.015, 0.080, 0.005],
            "fay_feuer",
            "max_weight",
        ),
        (
            "Sparse skewed (Tiwari)",
            [2, 1, 0, 4],
            [0.002, 0.015, 0.080, 0.005],
            "tiwari",
            "uniform_mixture",
        ),
        (
            "Zero count skew (Fay Feuer)",
            [0, 1, 0, 0],
            [0.001, 0.004, 0.120, 0.002],
            "fay_feuer",
            "max_weight",
        ),
        (
            "Equal weights (Garwood)",
            [3, 5, 2, 0],
            [0.025, 0.025, 0.025, 0.025],
            "fay_feuer",
            "max_weight",
        ),
    ]
    print(
        f"{'Case':<29} | {'est':>7} | {'published CI':>19} | "
        f"{'experimental CI':>19} | {'hi diff':>8}"
    )
    print("=" * 96)
    for label, counts, weights, pub_method, exp_method in rate_cases:
        pub = standardized_rate_ci(counts, weights, alpha=0.05, method=pub_method)
        exp = experimental_weighted_gamma_rate_ci(counts, weights, alpha=0.05, method=exp_method)
        hi_diff = abs(exp.upper - pub.upper) / pub.upper
        pub_ci = f"[{pub.lower:.5f}, {pub.upper:.5f}]"
        exp_ci = f"[{exp.lower:.5f}, {exp.upper:.5f}]"
        print(
            f"{label:<29} | {pub.estimate:7.5f} | {pub_ci:>19} | "
            f"{exp_ci:>19} | {100 * hi_diff:7.3f}%"
        )
    print(
        "Note: neither published moment matched Gamma intervals nor experimental weighted Gamma "
        "constructions guarantee 95% coverage for arbitrary unequal weights."
    )


if __name__ == "__main__":
    main()
