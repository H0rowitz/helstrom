# Benchmark guide

Run `uv sync --locked` from the repository root. These benchmarks use development dependencies. The [runtime package](../pyproject.toml) has none.

## Radial velocity observations

[Data and licenses](data/README.md) · [Calculation](velocities.py) · [Runner](bench_velocity.py) · [Results and timing quartiles](results/velocity.csv)

The two stars supply 102 measured velocities in three instrument series. Each series is used twice. The full calculation subtracts one arithmetic mean. The visit calculation starts a new group when consecutive readings are more than 12 hours apart and subtracts each group mean. Singleton groups contribute no residual information. The six cases are related.

The observed threshold is the sum of squared residuals in each calculation. Under a constant velocity per group and independent Gaussian measurement errors with reported standard deviations σ, the residual sum of squares is a quadratic form in independent standard normals. For a group of n readings the matrix is diag(σ²) − σσᵀ/n. Centering removes one dimension. The remaining eigenvalues are weights on independent χ² variables with one degree of freedom. This tests a stated noise model. It omits instrument jitter, timing correlations and stellar activity. See [RadVel's own analysis](https://radvel.readthedocs.io/en/latest/tutorials/K2-24_Fitting%2BMCMC.html) for a model that includes additional noise.

[Independent reference](bench_velocity.py) uses Cohen inversion in mpmath. The Laplace transform of the upper tail is (1 − ∏ᵢ (1 + 2wᵢs)⁻¹ᐟ²) / s. The runner requires agreement within 10⁻²⁰ relative at 90 and 110 decimal digits. The comparison holds the computed weights and observed threshold fixed, so it checks the probability calculation only. It does not measure uncertainty in the observations or numerical error in the eigendecomposition.

### Reproduce

```bash
uv run python -m examples.radial_velocity
uv run python -m benchmarks.bench_velocity
```

The second command includes [momentchi2](https://pypi.org/project/momentchi2/) HBE. Its public API returns a CDF, so the benchmark takes the complement. That subtraction can lose small probabilities even when the underlying approximation is useful.

To include [PascalX](https://github.com/BergmannLab/PascalX/tree/79ecec69cfc119dca2a4f19c3c43ae0fef57767b/core), use a C++17 compiler and Boost headers. The build looks under `BOOST_ROOT`, Homebrew and the compiler include path. The [build script](build_pascalx.py) downloads three pinned source files into the ignored build directory and checks their SHA256 digests before compiling. No native competitor is distributed with Helstrom.

```bash
uv run python -m benchmarks.build_pascalx
uv run python -m benchmarks.bench_velocity --pascalx > benchmarks/results/velocity.csv
uv run python -m benchmarks.plot_velocity
```

The optional benchmark calls PascalX C++ routines through ctypes, bypassing its Python front end and automatic method selection. The build gives the functions C linkage and matches array allocation with array deletion. The quad run uses the portable Boost `cpp_bin_float_quad` backend in place of hardware specific quadmath. The double and 100 decimal digit implementations retain their arithmetic. [PascalX source license](https://github.com/BergmannLab/PascalX/blob/79ecec69cfc119dca2a4f19c3c43ae0fef57767b/LICENSE).

All settings stay fixed across the six inputs. No solver receives the reference probability.

| Method | Absolute tolerance | Term limit |
| --- | ---: | ---: |
| PascalX Davies, double | 10⁻¹⁴ | 100,000 |
| PascalX Ruben, double | 10⁻¹⁴ | 10,000 |
| PascalX Ruben, portable quad | 10⁻³⁰ | 10,000 |
| PascalX Ruben, 100 decimal digits | 10⁻⁸⁵ | 10,000 |

All four native routines return a double. Zero or a poor relative result can satisfy an absolute tolerance. The strict Ruben setting trades time for precision. Helstrom uses double precision with internal stopping rules. The runner exits with failure if its relative error exceeds 10⁻¹⁰ in any case. The chart scores are −log₁₀ of relative error, capped at 15. The CSV retains native flags, raw outputs and errors.

The saved run used an Apple M3 Pro, Python 3.13.7, Apple Clang 21 with `-O3`, Boost 1.92, NumPy 2.5.5, SciPy 1.18.1, mpmath 1.4.1 and momentchi2 0.1.8. Each method gets five warmups and 31 timed scalar calls in rotating order. Measurements include a fresh Helstrom distribution per call. The input arrays, eigenvalues, data loading and reference are outside the timer for all methods. The CSV reports the 25th percentile, median and 75th percentile in microseconds on one machine.

## Other observed data

* [PlantGrowth](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/PlantGrowth.html) supplies the [30 dry weights](https://vincentarelbundock.github.io/Rdatasets/csv/datasets/PlantGrowth.csv). We compare each treatment to the control with SciPy Welch, without multiplicity adjustment.
* [SAS STDRATE example 110.1](https://support.sas.com/documentation/onlinedoc/stat/143/stdrate.pdf#page=46) supplies the state counts, exposures and US reference population. We check the printed standardized rates per 1,000 to four decimals and separately compute the [Gamma limits](https://support.sas.com/documentation/onlinedoc/stat/143/stdrate.pdf#page=28) with SciPy. The printed example uses normal limits.
* [Serial correlation](serial/REPORT.md) uses observed regression residuals. The separate sensitivity sweep changes the threshold on fixed designs. Only observed thresholds represent observed outcomes.

```bash
uv run python -m benchmarks.bench_published
uv run python -m benchmarks.serial.run_benchmark
uv run python -m benchmarks.serial.render_report
```

[Published data results](results/published.txt) · [Implementation](bench_published.py). The serial runner downloads verified source and data files. Run it before pytest to enable all external comparisons. It requires a C compiler and optionally a Fortran compiler.

## Synthetic checks

```bash
uv run python -m benchmarks.bench_noise
uv run python -m benchmarks.bench_accuracy
uv run python -m benchmarks.bench_speed
uv run python -m benchmarks.bench_applications
uv run python -m benchmarks.bench_stress
```

[Gaussian noise](bench_noise.py) checks seven shape and noise combinations at nine fixed thresholds by integrating the Gamma tail against a normal density. Compare the [original results](results/noise_67b24d9.txt) and the [repaired results](results/noise.txt) at a relative tolerance of 10⁻¹⁰. [Accuracy](bench_accuracy.py) uses fixed thresholds, closed forms where available and numerical inversion elsewhere. The [local Imhof integral](baselines.py) reports a missing result when SciPy signals convergence trouble. It is a local implementation. [Stress tests](bench_stress.py) include round trips, a higher precision version of the contour calculation that shares saddle selection with the library, and a separate Beta mixture calculation for central Behrens Fisher probabilities. These checks complement the independent observed data benchmarks.
