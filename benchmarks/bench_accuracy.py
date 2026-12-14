"""Head-to-head accuracy benchmark: helstrom vs Imhof, Kuonen, momentchi2 against 50-digit mpmath."""

from __future__ import annotations

import math

import mpmath as mp
from baselines import hbe_sf, imhof_sf, kuonen_sf, lpb4_sf, mpmath_ref_logsf, sw_sf

from helstrom import chi2_sum_isf, chi2_sum_logsf, chi2_sum_sf


def _rel_err(val: float, ref: float) -> str:
    if not math.isfinite(val):
        return "NaN/Inf"
    if val <= 0.0:
        return f"UNDERFLOW({val:.2e})"
    err = abs(val - ref) / ref
    return f"{err:.2e}"


def main() -> None:
    print("=" * 96)
    print("ACCURACY BENCHMARK vs 50-DIGIT MPMATH ORACLE")
    print("=" * 96)

    # 1. Positive-weight chi2 sum across moderate & extreme tails
    w_pos = [1.0, 2.5, 4.0, 0.5]
    df_pos = [2, 2, 2, 2]
    print("\n[1] Positive-weight sum: [1.0, 2.5, 4.0, 0.5] * chi2([2, 2, 2, 2])")
    header = f"{'Target p':>10} | {'x':>9} | {'helstrom':>11} | {'imhof':>16} | {'kuonen':>11} | {'hbe':>11} | {'lpb4':>11} | {'sw':>11}"
    print(header)
    print("-" * len(header))
    for target_p in [0.05, 0.01, 1e-6, 1e-10, 1e-15]:
        x = chi2_sum_isf(target_p, w_pos, df_pos)
        mp.mp.dps = 50
        ref_log = mpmath_ref_logsf(x, w_pos, df_pos)
        ref = math.exp(ref_log)

        h_val = chi2_sum_sf(x, w_pos, df_pos)
        im_val = imhof_sf(x, w_pos, df_pos)
        ku_val = kuonen_sf(x, w_pos, df_pos)
        hb_val = hbe_sf(x, w_pos, df_pos)
        lp_val = lpb4_sf(x, w_pos, df_pos)
        sw_val = sw_sf(x, w_pos, df_pos)
        print(
            f"{target_p:10.1e} | {x:9.3f} | "
            f"{_rel_err(h_val, ref):>11} | "
            f"{_rel_err(im_val, ref):>16} | "
            f"{_rel_err(ku_val, ref):>11} | "
            f"{_rel_err(hb_val, ref):>11} | "
            f"{_rel_err(lp_val, ref):>11} | "
            f"{_rel_err(sw_val, ref):>11}"
        )

    # 2. Mixed-sign & noncentral quadratic forms (where momentchi2 cannot run)
    cases = [
        (
            "Symmetric Diff: chi2(2) - chi2(2)",
            [1.0, -1.0],
            [2.0, 2.0],
            None,
            0.0,
            [0.05, 1e-6, 1e-12, 1e-15],
        ),
        (
            "Mixed 4-term: [1.5,-0.8,0.4,-2.1]",
            [1.5, -0.8, 0.4, -2.1],
            [1.0, 3.0, 5.0, 2.0],
            None,
            0.0,
            [0.05, 1e-6, 1e-12, 1e-15],
        ),
        (
            "Noncentral Mixed + Normal",
            [1.0, -0.6],
            [3.0, 4.0],
            [4.0, 1.5],
            0.5,
            [0.05, 1e-6, 1e-12, 1e-15],
        ),
    ]
    for title, ws, dfs, ncs, sig, targets in cases:
        print(f"\n[2] {title}")
        hdr = f"{'Target p':>10} | {'x':>9} | {'helstrom rel':>12} | {'logsf abs err':>13} | {'imhof rel':>16} | {'kuonen rel':>11}"
        print(hdr)
        print("-" * len(hdr))
        for tp in targets:
            x = chi2_sum_isf(tp, ws, dfs, nc=ncs, sigma=sig)
            ref_log = mpmath_ref_logsf(x, ws, dfs, nc=ncs, sigma=sig)
            ref = math.exp(ref_log)
            h_log = chi2_sum_logsf(x, ws, dfs, nc=ncs, sigma=sig)
            h_val = math.exp(h_log)
            im_val = imhof_sf(x, ws, dfs, nc=ncs, sigma=sig)
            ku_val = kuonen_sf(x, ws, dfs, nc=ncs, sigma=sig)
            print(
                f"{tp:10.1e} | {x:9.3f} | "
                f"{_rel_err(h_val, ref):>12} | "
                f"{abs(h_log - ref_log):13.2e} | "
                f"{_rel_err(im_val, ref):>16} | "
                f"{_rel_err(ku_val, ref):>11}"
            )


if __name__ == "__main__":
    main()
