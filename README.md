# helstrom

Calculate the probability that a weighted sum of independent χ² or Gamma variables exceeds a threshold. Weights can be negative, and the sum can include independent Gaussian noise. The [Python package](pyproject.toml) has no runtime dependencies.

Use `sf(x)` for the probability above x. If the probability is tiny, `1 - cdf(x)` can round to zero even when `sf(x)` is still useful.

```bash
python -m pip install "git+https://github.com/H0rowitz/helstrom.git"
```

```python
from helstrom import GammaSum

dist = GammaSum.from_chi2(weights=[1, 2.5, 4, 0.5], dfs=[2, 2, 2, 2])
print(dist.sf(288))        # 9.42536260843e-16
print(dist.isf(1e-12))     # Threshold for a given upper tail probability
print(dist.logsf(288))     # Natural logarithm of the probability
```

Python 3.11 or newer is required. See the [API changes](CHANGELOG.md) if you used the original statistics helpers.

## Why Helstrom instead of existing libraries

Existing packages each solve part of the problem, and each forces a compromise:

| Library | Pure Python (no C++ / Boost / R) | Negative weights and Gaussian noise | Resolves observed tails below `10⁻¹⁴` | Quantiles and `logsf` below `10⁻³⁰⁸` |
| --- | :---: | :---: | :---: | :---: |
| **helstrom** | **Yes** | **Yes** | **Yes (`≤ 5.3 × 10⁻¹⁴` err)** | **Yes** |
| [PascalX](https://github.com/BergmannLab/PascalX) (Ruben 100d) | No (C++17 and Boost) | No (positive weights only) | Yes (`10⁻¹⁷` err, 9× to 77× slower on observed series) | No |
| [chi2comb](https://github.com/limix/chi2comb) / [CompQuadForm](https://cran.r-project.org/package=CompQuadForm) (Davies) | No (C or R and Fortran) | Yes | No (returns zero below tolerance) | No |
| [momentchi2](https://pypi.org/project/momentchi2/) (HBE / LPB4) | Yes (NumPy and SciPy) | No (positive weights only) | No (50%+ error or zero) | No |

If you only need ordinary probabilities above `10⁻⁸` and already have a C or Fortran toolchain, compiled Davies is up to 16× faster on larger designs. If you need 17 decimal digits on positive weights and can compile Boost, PascalX Ruben 100d gives two to three extra digits. Helstrom covers the square none of them fill: one dependency free Python package that handles mixed signs, Gaussian noise, deep tails, and quantiles without compiling native code.

## Can measurement noise explain the scatter?

Astronomers measured the radial velocity of [K2-131](https://publications.lib.chalmers.se/records/fulltext/253325/local_253325.pdf) with two instruments. Each observation has its own reported uncertainty. We asked how often independent Gaussian errors of those sizes would produce at least as much scatter as the measurements.

The result depends on the question. With one constant velocity across all 39 HARPS-N readings, the probability is **8.63 × 10⁻²⁰**. Allowing a different velocity on each observing visit brings it to **0.503**. That instrument shows much more variation between visits than the simple noise model predicts. Within visits the scatter looks ordinary under this model.

We use unweighted scatter in physical units. If you normalize each residual by its measurement error and fit the mean with inverse variance weights, an ordinary χ² test suffices.

The calculation cannot identify the cause of the variation. The model omits stellar activity, correlated errors and additional instrument noise. A small probability here does not establish a planet discovery.

[Run the example](examples/radial_velocity.py) with the bundled [RadVel observations](benchmarks/data/README.md).

```bash
uv sync --locked
uv run python -m examples.radial_velocity
```

## What the benchmarks show

On [six calculations from two stars](benchmarks/results/velocity.csv), the largest relative error for Helstrom was 5.39 × 10⁻¹⁵, with median runtimes from 102 to 300 microseconds. PascalX with 100 digit Ruben gave smaller errors on all six at 9× to 77× the runtime. Its double precision Davies routine was faster on two moderate tails, slower on one, and returned zero for the three probabilities below its absolute tolerance. The [benchmark notes](benchmarks/README.md) give the tolerances, timing quartiles and reference calculation.

![Relative accuracy on six observed velocity calculations](assets/velocity.svg)

These measurements describe a small set of inputs. The [solver](src/helstrom/_core.py) uses numerical integration in double precision. It has no universal guarantee of a particular number of digits or a time per call. If the contour integration cannot resolve a result after retries, it can raise `RuntimeError`. Check extreme or unfamiliar parameter combinations against another method before relying on them.

On [seven regressions using four published time series](benchmarks/serial/REPORT.md), the compiled Davies implementation was faster than Helstrom on four of the five cases where Davies returned a nonzero probability, and slower on the smallest design. Davies returned zero on two of the smallest probabilities, both below its requested absolute tolerance, while Helstrom resolved all seven in 0.17 to 1.21 milliseconds. The [raw measurements](benchmarks/serial/results.json) include the observed statistics and a separate sweep of artificial thresholds.

The [noise regression](benchmarks/bench_noise.py) checks seven Gamma distributions with added Gaussian noise at nine thresholds. At a relative error limit of 10⁻¹⁰ the [original solver](benchmarks/results/noise_67b24d9.txt) missed 42 of 63 cases. The [revised solver](benchmarks/results/noise.txt) passed all 63.

## Which function to use

| Task | Call |
| --- | --- |
| Weighted χ² sum with optional noncentralities | `GammaSum.from_chi2(weights, dfs, nc=..., sigma=...)` |
| Weighted sum of unit scale Gamma variables | `GammaSum(weights, shapes)` |
| Probability below or above x | `cdf(x)`, `sf(x)` |
| Density at x | `pdf(x)` |
| Logarithms of probabilities and densities | `logcdf(x)`, `logsf(x)`, `logpdf(x)` |
| Lower or upper quantile | `ppf(p)`, `isf(p)` |
| Quantile given a log probability | `log_ppf(log_p)`, `log_isf(log_p)` |

For a single calculation, the [functional API](src/helstrom/gamma_sum.py) includes `chi2_sum_sf(x, weights, dfs)` and `gamma_sum_sf(x, weights, shapes)`. The Gaussian parameter `sigma` is a standard deviation.

## What the statistical helpers assume

* [Two independent normal samples](src/helstrom/behrens_fisher.py). `welch_t_test` reports Welch's approximation and a conservative worst case bound. Use `behrens_fisher_sf` only with a specified population variance share. Estimating that share from the same samples can inflate false alarms. The noncentral maximum uses a numerical search.
* [Standardized rates](src/helstrom/rate_ci.py). `standardized_rate_ci` implements the [Fay and Feuer and Tiwari Gamma formulas](https://support.sas.com/documentation/onlinedoc/stat/143/stdrate.pdf#page=28). Each weight is the reference population share divided by the corresponding exposure, multiplied by the reporting scale. With unequal weights, treat the intervals as approximations. [Coverage can fall below the nominal level](https://pmc.ncbi.nlm.nih.gov/articles/PMC9077922/).

The [published data checks](benchmarks/results/published.txt) compare these helpers with SciPy on plant weights and with published state mortality rates. Agreement on individual inputs does not establish coverage.

## Reproduce the checks

```bash
uv run pytest -q
uv run python -m benchmarks.bench_velocity
uv run python -m benchmarks.bench_published
uv run python -m benchmarks.bench_noise
uv run python -m benchmarks.bench_accuracy
uv run python -m benchmarks.bench_stress
```

The [benchmark guide](benchmarks/README.md) covers the optional native competitors. [MIT license](LICENSE). Data and external solver licenses are listed with their sources.
