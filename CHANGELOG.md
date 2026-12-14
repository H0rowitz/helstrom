# Changelog

## Unreleased

### Performance

* Replaced piecewise Gauss Legendre quadrature on a linear asymptote contour with nested adaptive trapezoidal doubling on an analytic hyperbolic contour (`u(θ) = ±a (cosh θ − 1)`, `t(θ) = b sinh θ`) and double exponential vertical substitution for slow algebraic tails at zero.
* Moved central term summation into CPython C loops via `cmath.log`, `map`, and `math.prod` using the branch free identity `log(1 − r z) = log(−z) + log(r − 1/z)` for `Im(z) > 0`, paired with an inlined fast path for common tail evaluations.
* Removed unused `log1p` work from `solve_saddle`, added a closed form single term path and a dominant pole initial guess, and relaxed internal saddlepoint tolerance since Cauchy's theorem leaves the contour integral invariant to the crossing point.
* Cut median runtime by roughly 5× to 10× across observed radial velocity, Durbin Watson, and large weighted sum benchmarks while lowering the worst relative error on the six RadVel cases from 3.37 × 10⁻¹⁴ to 5.39 × 10⁻¹⁵ and on the 63 noise cases from 5.41 × 10⁻¹⁴ to 3.14 × 10⁻¹⁴.

## 0.2.0 (14 Dec 2026)

### Breaking changes

* `welch_t_test` no longer returns `p_conditional_exact` or `crit_conditional_exact`. The previous calculation substituted a sample estimate for an unknown population variance share. There is no equivalent exact sample result. Use `p_welch` for Welch's approximation. The former `p_unconditional_exact` and `crit_unconditional_exact` fields are now `p_worst_case` and `crit_worst_case`.
* `standardized_rate_ci` now returns the published Gamma endpoints as `lower` and `upper`. These replace `approx_lower` and `approx_upper`. The previous weighted sum constructions moved to `helstrom.rate_ci.experimental_weighted_gamma_rate_ci`. Their method names changed from `fay_feuer`, `tiwari`, `mean` and `garwood_sum` to `max_weight`, `uniform_mixture`, `mean_weight` and `all_strata`, respectively. They have no general coverage guarantee.

### Numerical repairs

* The solver adjusts its contour to the Gaussian contribution and subtracts a known baseline when cancellations would hide a small tail. Failed quadrature can now raise `RuntimeError`. See the [noise comparison](benchmarks/results/noise.txt).
* Behrens Fisher calculations retain small variance shares at extreme thresholds. Rate intervals normalize occupied strata separately so that large weights on empty strata cannot erase the lower limit.

### Validation

The [benchmarks](benchmarks/README.md) now separate observed data from synthetic checks and record native implementation settings. The previous demonstration and graphics used simulated or constructed inputs.
