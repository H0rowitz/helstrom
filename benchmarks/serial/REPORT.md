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
`freeny_static` | 0.0589312 | 3e-16 | 2.9e-12 | 5.5e-15 | 1.7e-16
`seatbelts_seasonal` | 1.39615e-07 | 1.5e-14 | 3.5e-08 | 0.00017 | 1.7e-10
`seatbelts_static` | 3.21864e-18 | 1.1e-14 | zero | 8e-09 | zero
`macrodata_cons_diff` | 0.647537 | 5.9e-18 | 1.8e-16 | flag 1 | 5.9e-18
`macrodata_okun_diff` | 3.3027e-06 | 9.6e-15 | 1.2e-09 | flag 1 | 5.7e-11
`macrodata_cons_levels` | 8.8155e-37 | 3.9e-14 | zero | 9e-07 | flag 2

## Timings in microseconds

Each entry is the median and interquartile range across 31
batches. Timings include the [Python wrappers](solvers.py) and exclude regression fitting and
eigenvalue calculation. The results file retains times even for flagged or zero results.

Case | Reference p | Helstrom | Davies | Pan | Local Imhof
--- | ---: | ---: | ---: | ---: | ---:
`longley_nist` | 0.483424 | 719.0 (688.9 to 770.2) | 340.7 (334.4 to 390.1) | 5.9 (5.7 to 6.8) | 768.7 (737.3 to 842.3)
`freeny_static` | 0.0589312 | 1494.2 (1358.7 to 1602.1) | 52.4 (44.6 to 63.1) | 21.1 (18.2 to 24.5) | 1021.0 (934.6 to 1152.1)
`seatbelts_seasonal` | 1.39615e-07 | 6270.9 (6173.7 to 6432.7) | 122.2 (116.7 to 132.6) | 435.2 (418.5 to 473.8) | 2329.9 (2185.0 to 2553.3)
`seatbelts_static` | 3.21864e-18 | 9244.5 (8692.1 to 9696.3) | zero | 487.8 (445.9 to 544.7) | zero
`macrodata_cons_diff` | 0.647537 | 6116.3 (5999.3 to 6253.6) | 114.3 (110.4 to 124.9) | flag 1 | 1462.1 (1421.9 to 1593.1)
`macrodata_okun_diff` | 3.3027e-06 | 6558.7 (6511.6 to 6607.7) | 125.0 (124.2 to 128.5) | flag 1 | 2130.5 (2108.4 to 2183.8)
`macrodata_cons_levels` | 8.8155e-37 | 11310.4 (11075.7 to 11962.7) | zero | 376.7 (350.2 to 425.8) | flag 2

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
`longley_d_100` | 8.39298e-07 | 1.2e-15 | 4e-07 | 1.8e-15 | 4e-12
`longley_d_120` | 0.000296308 | 7.6e-16 | 1.2e-09 | 2.1e-12 | 3.3e-14
`longley_d_180` | 0.0476326 | 1.5e-16 | 6.8e-12 | 1.4e-16 | 4.4e-16
`longley_d_350` | 0.00593697 | 3.2e-16 | 5.1e-11 | 3.1e-15 | 2.5e-14
`longley_d_375` | 1.02323e-05 | 1.7e-15 | 3.6e-08 | 1.9e-12 | 3.5e-12
`longley_d_380` | 5.05546e-08 | 1.3e-15 | 6.7e-06 | 7.1e-10 | 7.1e-10
`freeny_d_025` | 2.96772e-17 | 1.6e-14 | zero | 1.3e-15 | 4.6
`freeny_d_050` | 1.09477e-10 | 2.9e-15 | 0.0011 | 1.8e-16 | 3.6e-07
`freeny_d_090` | 7.21865e-06 | 1.4e-15 | 3.4e-09 | 5.8e-16 | 2.1e-12
`freeny_d_130` | 0.00253777 | 1.2e-15 | 1.4e-11 | 1.5e-15 | 7.6e-15
`freeny_d_300` | 0.00192442 | 2.5e-16 | 8.4e-11 | 5.6e-14 | 3.1e-14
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
