# helstrom

Exact tail probabilities, densities, and quantiles for signed weighted sums of Gamma and chi squared variables, plus exact Behrens Fisher tests and exact standardized rate intervals.

Pure Python. Zero runtime dependencies. Fifteen digits of accuracy down to `p = 10⁻¹⁵` in under a millisecond.

![Exact tail accuracy and latency benchmark](assets/plate_01_tail_accuracy.svg)

## Why this library exists

Python's standard statistics stack still has an awkward gap. Whenever a test statistic equals a weighted sum of chi squared variables, practitioners end up choosing between two bad defaults:

* **Approximations** (Welch Satterthwaite, Satterthwaite Welch, Hall Buckley Eagleson, Kuonen saddlepoint) stay fast, yet silently drift by 5% to 98% in extreme tails or small samples.
* **Classic Fourier inversion along the imaginary axis** (Imhof 1961, Davies 1980) works near the center, then collapses past `p = 10⁻⁸` from floating point cancellation and returns garbage or negative probabilities.

`helstrom` closes that gap with a single method: shift the Fourier inversion contour onto the real saddlepoint line (Helstrom 1978), bend smoothly into the decay half plane when shapes are small, integrate with 12 point Gauss Legendre panels on doubling intervals, and invert quantiles with safeguarded Newton steps in log probability space. The whole engine uses only Python's built in `math` module.

## Install

Requires Python 3.11 or newer. Zero external dependencies at runtime.

```bash
pip install .
```

For running tests, benchmarks, and the reference 50 digit `mpmath` oracles:

```bash
uv sync --group dev
uv run pytest -v
```

## Quick start

```python
from helstrom import (
    GammaSum,
    behrens_fisher_sf,
    behrens_fisher_unconditional_pvalue,
    chi2_sum_isf,
    chi2_sum_sf,
    standardized_rate_ci,
)

# Exact extreme tail of a signed weighted chi squared sum
p = chi2_sum_sf(94.447, weights=[1.5, -0.8, 0.4, -2.1], dfs=[1, 3, 5, 2])

# Exact quantile for the same distribution
q = chi2_sum_isf(1e-12, weights=[1.5, -0.8, 0.4, -2.1], dfs=[1, 3, 5, 2])

# Reusable immutable distribution (supports noncentrality and normal noise)
dist = GammaSum.from_chi2(weights=[2.0, -1.5, 0.8], dfs=[1, 2, 3], nc=[1.0, 0.0, 2.0], sigma=0.5)
log_tail = dist.logsf(50.0)
deep_q = dist.log_isf(-1000.0)  # quantile at p = exp(-1000)

# Exact unequal variance two sample test (Behrens Fisher)
p_cond = behrens_fisher_sf(t=6.0, nu1=1, nu2=49, r=0.5)
p_guaranteed, r_worst = behrens_fisher_unconditional_pvalue(t=6.0, nu1=1, nu2=49)

# Exact weighted Gamma confidence interval for an age adjusted rate
ci = standardized_rate_ci(counts=[2, 1, 0, 4], weights=[0.002, 0.015, 0.080, 0.005], method="tiwari")
```

## Real world cases where standard tools fail

Every number below is produced live by [`examples/real_world_proof.py`](examples/real_world_proof.py) and verified against either 2,000,000 brute force simulations or a 50 digit `mpmath` reference.

![Small pilot A/B and clinical test validation](assets/plate_02_real_cases.svg)

### 1. Small pilot against a large control (drug trials and enterprise A/B tests)

Suppose you compare a tiny pilot group (`n₁ = 3`) against an established control (`n₂ = 50`) when both groups actually have the exact same true mean. Running 2,000,000 simulated null experiments shows `helstrom` landing dead on the empirical truth in 0.3 ms while Welch drifts by up to 1,231×:

| Observed `|t|` | 2,000,000 Null Runs | `helstrom` Exact | Welch (`scipy`) | Welch Error |
|---:|---:|---:|---:|---:|
| 3.0 | 1.09×10⁻² (21,792 hits) | **1.08×10⁻²** | 1.79×10⁻² | 1.65× |
| 5.0 | 1.09×10⁻⁴ (218 hits) | **1.16×10⁻⁴** | 1.19×10⁻³ | **10.2×** |
| 6.0 | 1.10×10⁻⁵ (22 hits) | **9.25×10⁻⁶** | 3.78×10⁻⁴ | **40.9×** |
| 8.0 | 0 hits (needs ~10⁹ runs) | **4.44×10⁻⁸** | 5.47×10⁻⁵ | **1,231×** |

Worse, when a small pilot (`n₁ = 2`, `n₂ = 50`, variance share `r = 0.95`) has higher noise and you ask `scipy` Welch for a 5.00% false positive rate, Welch fires false alarms **12.58%** of the time across 500,000 null runs (2.5× the promised rate). When two noisy pilot points randomly land close together, Welch mistakes low sample spread for low true noise and lowers its rejection bar. `helstrom`'s unconditional cutoff guarantees false positives stay at or below 5.00% for every possible variance ratio.

### 2. DNA gene scans (correlated rare genetic variants at GWAS thresholds)

Rare variant association tests (SKAT) combine 20 correlated genetic markers into a weighted sum of chi squared statistics and test against strict genome wide thresholds (`p = 5×10⁻⁸` and `10⁻¹²`):

| Signal | True `p` (50 digit `mpmath`) | `helstrom` Rel Error (Time) | Imhof (`scipy`) | Kuonen Approx | `momentchi2` HBE |
|---|---:|---:|---:|---:|---:|
| Suggestive (`10⁻⁴`) | 1.000×10⁻⁴ | **1.8×10⁻¹⁵** (1.1 ms) | 4.4×10⁻¹³ | 4.2% | 40.6% |
| GWAS hit (`5×10⁻⁸`) | 5.000×10⁻⁸ | **1.3×10⁻¹⁵** (1.0 ms) | 1.7×10⁻⁷ | 6.6% | **83.6%** |
| Strong hit (`10⁻¹²`) | 1.000×10⁻¹² | **6.9×10⁻¹⁵** (1.4 ms) | **1,170% (broken)** | 8.3% | **98.0%** |

### 3. Age adjusted disease rates in small counties

Public health dashboards compare mortality and cancer rates across regions with different age structures by weighting Poisson counts with standard population shares (Fay Feuer 1997; Tiwari, Clegg, and Zou 2006). Traditional software approximates the weighted Gamma sum with a single moment matched Gamma distribution. On sparse skewed strata (`counts = [2, 1, 0, 4]`, `weights = [0.002, 0.015, 0.080, 0.005]`):

* Exact Fay Feuer weighted Gamma 95% CI: `[0.01360, 0.33642]` (single Gamma shortcut misses upper bound by 3.3%).
* Exact Tiwari (2006) uniform mixture 95% CI: `[0.01360, 0.22555]` (single Gamma shortcut misses upper bound by 21.6%).
* Equal strata weights recover the exact Garwood Poisson interval to 0.000%.

## Benchmarks

All timings are median microseconds per call on Apple Silicon with Python 3.13, zero C extensions, and zero NumPy or SciPy imports inside `helstrom`.

### Accuracy against 50 digit `mpmath` (`benchmarks/bench_accuracy.py` and `benchmarks/bench_stress.py`)

| Problem | Target `p` | `helstrom` Rel Error | Imhof (`scipy`) | Kuonen SPA | `momentchi2` HBE / LPB4 |
|---|---:|---:|---:|---:|---:|
| Positive 4 term `[1, 2.5, 4, 0.5] · χ²(2)` | 10⁻⁶ | **1.69×10⁻¹⁵** | 8.47×10⁻⁵ | 2.12×10⁻² | 4.90×10⁻¹ / 5.84×10⁻³ |
| Positive 4 term `[1, 2.5, 4, 0.5] · χ²(2)` | 10⁻¹⁵ | **0.00×10⁰** | 2.93×10⁵ | 3.96×10⁻² | UNDERFLOW / 2.21×10⁻¹ |
| Symmetric difference `χ²(2) − χ²(2)` | 10⁻¹⁵ | **0.00×10⁰** | 8.64×10⁷ | 4.03×10⁻² | unsupported |
| Mixed 4 term `[1.5, −0.8, 0.4, −2.1]` | 10⁻¹⁵ | **0.00×10⁰** | 1.91×10² | 9.10×10⁻² | unsupported |
| Noncentral mixed plus normal `σZ` | 10⁻¹⁵ | **7.10×10⁻¹⁵** | 8.33×10⁻¹ | 5.46×10⁻³ | unsupported |
| SKAT spectrum `k = 20` (`wⱼ = 1/j²`) | 10⁻¹⁵ | **1.27×10⁻¹⁵** | fails | ~5% | fails |
| HSIC spectrum `k = 50` (`wⱼ = 1/j`) | 10⁻¹² | **7.56×10⁻¹⁶** | fails | ~6% | fails |
| Mixed plus tiny normal `σ = 10⁻⁴` | 10⁻¹⁵ | **2.55×10⁻¹⁶** | fails | ~1% | unsupported |
| Extreme weights `[10⁶, 1, 10⁻⁶]` | 10⁻¹⁵ | **7.77×10⁻¹⁶** | fails | ~4% | fails |
| Huge shapes `[10⁵, 5×10⁵, 2×10⁵]` mixed | 10⁻¹⁵ | **9.40×10⁻¹³** | fails | ~1% | unsupported |
| Ultra deep tail (`logsf`) | 10⁻¹⁰⁰ | **2.84×10⁻¹⁴** | underflow | ~5% | underflow |

### Runtime (`benchmarks/bench_speed.py` and `benchmarks/bench_stress.py`)

| Workload | `helstrom` Median | Reference Competitor | Note |
|---|---:|---:|---|
| Single `χ²(5)` survival | 223 μs | `scipy.stats.chi2.sf`: 24 μs | Use SciPy for single central `χ²` |
| 4 term positive `χ²` survival | **372 μs** | Imhof: 21,159 μs / LPB4: 1,020 μs | **57× faster than Imhof**, 2.7× faster than LPB4 |
| 4 term mixed `χ²` survival | **402 μs** | Imhof: 7,723 μs | **19× faster than Imhof** |
| 4 term exact quantile (`isf`) | **3,138 μs** | none in SciPy | Fused tail and density pass |
| Behrens Fisher exact `p` value | **331 μs** | 2M Monte Carlo: 1,260,000 μs | Exact to 15 digits |
| Behrens Fisher unconditional `p` value | **514 μs** | grid search: 13,700 μs | Exact endpoint convexity theorem |
| `k = 20` SKAT spectrum (`p = 5×10⁻⁸`) | **1,925 μs** | Davies fails in deep tails | 15 exact digits |
| `k = 50` HSIC spectrum (`p = 10⁻⁶`) | **3,060 μs** | permutation tests: seconds | 15 exact digits |

### Validation suite

* **111 automated tests** (`uv run pytest -v`) covering closed form Laplace, Bessel K, hypoexponential, Stirling `df = 10⁹`, noncentral `scipy.stats.ncx2`, Beta mixture Behrens Fisher oracles, Tiwari (2006) rate intervals, and extreme scale edge cases (`10⁻²⁰⁰` to `10²⁰⁰`).
* **200 randomized stress trials** (`benchmarks/bench_stress.py`): 0 failures, `max |cdf + sf − 1| = 0.00`, `max sign flip symmetry error = 0.00`, `max ppf log roundtrip error = 4.23×10⁻¹³`.
* **Strict static typing and linting**: `mypy --strict src` passes with 0 errors and `ruff check` passes with 0 warnings.

## API overview

* **Core distribution**: `GammaSum`, `GammaSum.from_chi2`, `gamma_sum_sf`, `gamma_sum_cdf`, `gamma_sum_pdf`, `gamma_sum_logsf`, `gamma_sum_logcdf`, `gamma_sum_logpdf`, `gamma_sum_ppf`, `gamma_sum_isf`, `gamma_sum_logppf`, `gamma_sum_logisf`, plus `chi2_sum_*` mirrors.
* **Behrens Fisher and Welch comparison**: `behrens_fisher_sf`, `behrens_fisher_logsf`, `behrens_fisher_unconditional_pvalue`, `behrens_fisher_crit`, `student_t_sf`, `welch_satterthwaite_df`, `welch_approx_pvalue`, `welch_t_test`.
* **Standardized rate intervals**: `standardized_rate_ci` (`method` in `"fay_feuer"`, `"tiwari"`, `"mean"`, `"garwood_sum"`).

## Reproduce everything

```bash
uv run pytest -v
PYTHONPATH=benchmarks uv run python benchmarks/bench_accuracy.py
PYTHONPATH=benchmarks uv run python benchmarks/bench_speed.py
PYTHONPATH=benchmarks uv run python benchmarks/bench_applications.py
PYTHONPATH=benchmarks uv run python benchmarks/bench_stress.py
PYTHONPATH=. uv run python examples/real_world_proof.py
PYTHONPATH=benchmarks uv run python benchmarks/generate_plates.py
```

## License

MIT. See [`LICENSE`](LICENSE).
