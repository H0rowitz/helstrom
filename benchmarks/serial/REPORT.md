# Durbin Watson benchmark

How much correlation is left between consecutive regression residuals? Each observed row uses
the sum of squared successive differences divided by the residual sum of squares. A small value
is evidence against the chosen model of independent normal errors with equal variance. These
are benchmark regressions. The design is treated as fixed and causal conclusions would require
further analysis.

## Observed lower tails

Cells give relative error against a [numerical reference](reference.py) at the same floating
point input. The word zero means the method returned probability zero. A flag means a native error,
an integration warning or an invalid probability. See the [full results](results.json) for the
actual return values, diagnostics, additional tolerances, solver versions and model formulas.

Case | Reference p | Helstrom | Davies | Pan | Local Imhof
--- | ---: | ---: | ---: | ---: | ---:
`longley_nist` | 0.483424 | 3.4e-17 | 6.1e-13 | 3.4e-17 | 8e-17
`freeny_static` | 0.0589312 | 7.7e-16 | 2.9e-12 | 5.5e-15 | 1.7e-16
`seatbelts_seasonal` | 1.39615e-07 | 1.2e-15 | 3.5e-08 | 0.00017 | 1.7e-10
`seatbelts_static` | 3.21864e-18 | 1.1e-14 | zero | 8e-09 | zero
`macrodata_cons_diff` | 0.647537 | 1.5e-15 | 1.8e-16 | flag 1 | 5.9e-18
`macrodata_okun_diff` | 3.3027e-06 | 1.1e-14 | 1.2e-09 | flag 1 | 5.7e-11
`macrodata_cons_levels` | 8.8155e-37 | 5.3e-14 | zero | 9e-07 | flag 2

## Timings in microseconds

Each entry is the median and interquartile range across 31
batches. Timings include the [Python wrappers](solvers.py) and exclude regression fitting and
eigenvalue calculation. The results file retains times even for flagged or zero results.

Case | Reference p | Helstrom | Davies | Pan | Local Imhof
--- | ---: | ---: | ---: | ---: | ---:
`longley_nist` | 0.483424 | 171.4 (169.4 to 173.7) | 233.1 (231.6 to 235.3) | 3.8 (3.8 to 3.9) | 497.5 (494.0 to 502.5)
`freeny_static` | 0.0589312 | 205.7 (202.6 to 207.2) | 29.0 (28.6 to 29.7) | 12.2 (12.0 to 12.6) | 630.5 (623.1 to 640.8)
`seatbelts_seasonal` | 1.39615e-07 | 700.4 (693.7 to 715.2) | 80.1 (79.2 to 81.4) | 291.7 (290.7 to 295.4) | 1468.7 (1455.7 to 1477.5)
`seatbelts_static` | 3.21864e-18 | 1022.1 (1016.4 to 1035.0) | zero | 259.9 (253.7 to 271.5) | zero
`macrodata_cons_diff` | 0.647537 | 1212.8 (1202.1 to 1224.0) | 76.4 (75.6 to 77.4) | flag 1 | 959.4 (950.9 to 965.2)
`macrodata_okun_diff` | 3.3027e-06 | 783.3 (764.5 to 819.3) | 95.0 (87.9 to 99.5) | flag 1 | 1604.8 (1552.1 to 1681.4)
`macrodata_cons_levels` | 8.8155e-37 | 1143.3 (1126.6 to 1166.9) | zero | 228.6 (221.5 to 236.9) | flag 2

## Method

The [reduction](datasets.py) projects the matrix of first differences squared onto the residual
subspace. For eigenvalues λᵢ and observed statistic d, the lower tail is the probability that
Σᵢ (λᵢ − d) Zᵢ² ≤ 0 for independent standard normal variables Zᵢ. Negating the weights gives the
upper tail. The [reference](reference.py) evaluates the shifted inversion integral with mpmath.
It checks stability using an unshifted Imhof integral on smaller cases or a second precision
on larger ones. The latter is a convergence check on the same integral.

[Davies](https://github.com/limix/chi2comb/tree/0.0.3) uses the chi2comb C implementation with
an absolute tolerance of 10⁻¹² and a limit of 100,000. A zero result can meet that tolerance.
Pan calls the Fortran routine from [lmtest](https://cran.r-project.org/package=lmtest) with
15 iterations directly. For 100 or more observations the R wrapper normally uses a normal
approximation, so these rows test the underlying routine outside its default range.
Local Imhof uses SciPy quadrature with absolute and relative tolerances of 10⁻¹³.

## Sensitivity checks

These thresholds were chosen for numerical testing. They use the measured designs but do
not represent observed residuals. The [results](results.json) give d and the tail direction.

Case | Reference p | Helstrom | Davies | Pan | Local Imhof
--- | ---: | ---: | ---: | ---: | ---:
`longley_d_095` | 1.10983e-09 | 1.3e-15 | 0.00025 | 7.2e-15 | 6.3e-08
`longley_d_100` | 8.39298e-07 | 3e-15 | 4e-07 | 1.8e-15 | 4e-12
`longley_d_120` | 0.000296308 | 7.6e-16 | 1.2e-09 | 2.1e-12 | 3.3e-14
`longley_d_180` | 0.0476326 | 7.3e-16 | 6.8e-12 | 1.4e-16 | 4.4e-16
`longley_d_350` | 0.00593697 | 3.2e-16 | 5.1e-11 | 3.1e-15 | 2.5e-14
`longley_d_375` | 1.02323e-05 | 1.7e-15 | 3.6e-08 | 1.9e-12 | 3.5e-12
`longley_d_380` | 5.05546e-08 | 4.8e-15 | 6.7e-06 | 7.1e-10 | 7.1e-10
`freeny_d_025` | 2.96772e-17 | 1.6e-14 | zero | 1.3e-15 | 4.6
`freeny_d_050` | 1.09477e-10 | 6.6e-16 | 0.0011 | 1.8e-16 | 3.6e-07
`freeny_d_090` | 7.21865e-06 | 2.1e-15 | 3.4e-09 | 5.8e-16 | 2.1e-12
`freeny_d_130` | 0.00253777 | 1.3e-15 | 1.4e-11 | 1.5e-15 | 7.6e-15
`freeny_d_300` | 0.00192442 | 5.3e-16 | 8.4e-11 | 5.6e-14 | 3.1e-14
`freeny_d_350` | 8.04801e-08 | 2.5e-17 | 1.1e-06 | 1.5e-09 | 5.7e-10
`freeny_d_375` | 5.79465e-13 | 2.3e-15 | 0.17 | 6.8e-05 | 6.8e-05

## Sources and reproduction

* [chi2comb](https://github.com/limix/chi2comb/archive/refs/tags/0.0.3.tar.gz)
* [lmtest_pan](https://cran.r-project.org/src/contrib/lmtest_0.9-40.tar.gz)
* [longley](https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Longley.dat)
* [freeny](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/datasets/freeny.csv)
* [seatbelts](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/datasets/Seatbelts.csv)
* [macrodata](https://raw.githubusercontent.com/statsmodels/statsmodels/64d50197fbdde6d093552bd6450ad1af024e3099/statsmodels/datasets/macrodata/macrodata.csv)

Run these commands from the repository root with a C compiler and optionally gfortran.
The first command downloads and verifies [pinned inputs](provenance.py).

```bash
uv run python -m benchmarks.serial.run_benchmark
uv run python -m benchmarks.serial.render_report
```
