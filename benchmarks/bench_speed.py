"""Execution speed benchmark (median microseconds per call): helstrom vs Imhof vs momentchi2 vs scipy."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable

from scipy import stats

from benchmarks.baselines import hbe_sf, imhof_sf, kuonen_sf, lpb4_sf, sw_sf
from helstrom import GammaSum, behrens_fisher_sf, chi2_sum_sf


def _median_us(fn: Callable[[], float], reps: int = 200, warmup: int = 10) -> float:
    for _ in range(warmup):
        if not 0.0 < fn() <= 1.0:
            return math.nan
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    return statistics.median(times)


def main() -> None:
    print("=" * 78)
    print("Median microseconds per call. NaN means the calculation failed.")
    print("=" * 78)

    # 1. Single chi2(5)
    g_single = GammaSum.from_chi2([1.0], [5.0])
    print("\n[1] Single chi2(5) at x = 15.0 (p ~ 0.01)")
    print(
        f"  helstrom chi2_sum_sf:      {_median_us(lambda: chi2_sum_sf(15.0, [1.0], [5.0])):8.1f} us"
    )
    print(f"  helstrom GammaSum.sf:      {_median_us(lambda: g_single.sf(15.0)):8.1f} us")
    print(
        f"  scipy.stats.chi2.sf:       {_median_us(lambda: float(stats.chi2.sf(15.0, 5.0))):8.1f} us"
    )

    # 2. Positive 4-term sum
    ws_pos = [1.0, 2.5, 4.0, 0.5]
    dfs_pos = [2, 2, 2, 2]
    g_pos = GammaSum.from_chi2(ws_pos, dfs_pos)
    print("\n[2] Positive 4-term sum [1.0, 2.5, 4.0, 0.5] * chi2([2,2,2,2]) at x = 40.0")
    print(
        f"  helstrom chi2_sum_sf:      {_median_us(lambda: chi2_sum_sf(40.0, ws_pos, dfs_pos)):8.1f} us"
    )
    print(f"  helstrom GammaSum.sf:      {_median_us(lambda: g_pos.sf(40.0)):8.1f} us")
    print(
        f"  kuonen_sf (approx):        {_median_us(lambda: kuonen_sf(40.0, ws_pos, dfs_pos)):8.1f} us"
    )
    print(
        f"  momentchi2.hbe (approx):   {_median_us(lambda: hbe_sf(40.0, ws_pos, dfs_pos)):8.1f} us"
    )
    print(
        f"  momentchi2.lpb4 (approx):  {_median_us(lambda: lpb4_sf(40.0, ws_pos, dfs_pos)):8.1f} us"
    )
    print(
        f"  momentchi2.sw (approx):    {_median_us(lambda: sw_sf(40.0, ws_pos, dfs_pos)):8.1f} us"
    )
    print(
        f"  local Imhof attempt:     {_median_us(lambda: imhof_sf(40.0, ws_pos, dfs_pos), reps=30, warmup=2):8.1f} us"
    )

    # 3. Mixed-sign 4-term sum
    ws_mix = [1.5, -0.8, 0.4, -2.1]
    dfs_mix = [1.0, 3.0, 5.0, 2.0]
    g_mix = GammaSum.from_chi2(ws_mix, dfs_mix)
    print("\n[3] Mixed-sign 4-term sum [1.5, -0.8, 0.4, -2.1] * chi2([1,3,5,2]) at x = 12.0")
    print(
        f"  helstrom chi2_sum_sf:      {_median_us(lambda: chi2_sum_sf(12.0, ws_mix, dfs_mix)):8.1f} us"
    )
    print(f"  helstrom GammaSum.sf:      {_median_us(lambda: g_mix.sf(12.0)):8.1f} us")
    print(
        f"  local Imhof attempt:     {_median_us(lambda: imhof_sf(12.0, ws_mix, dfs_mix), reps=30, warmup=2):8.1f} us"
    )

    # 4. Behrens Fisher known ratio
    print("\n[4] Behrens Fisher known ratio (nu1=2, nu2=20, r=0.5, t=3.5)")
    print(
        f"  helstrom behrens_fisher_sf:{_median_us(lambda: behrens_fisher_sf(3.5, 2.0, 20.0, 0.5)):8.1f} us"
    )


if __name__ == "__main__":
    main()
