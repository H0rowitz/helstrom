"""Run from the repository root with python -m examples.radial_velocity."""

from benchmarks.velocities import cases
from helstrom import chi2_sum_sf

for case in cases():
    p = chi2_sum_sf(case.statistic, case.weights, [1] * len(case.weights))
    print(f"{case.name:24}  n={case.observations}  scatter={case.statistic:10.3f}  p={p:.9g}")
