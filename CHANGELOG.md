# Changelog

## Unreleased, 0.2.0 development

### Breaking changes

* `welch_t_test` no longer returns `p_conditional_exact` or `crit_conditional_exact`. The previous calculation substituted a sample estimate for an unknown population variance share. There is no equivalent exact sample result. Use `p_welch` for Welch's approximation. The former `p_unconditional_exact` and `crit_unconditional_exact` fields are now `p_worst_case` and `crit_worst_case`.
* `standardized_rate_ci` now returns the published Gamma endpoints as `lower` and `upper`. These replace `approx_lower` and `approx_upper`. The previous weighted sum constructions moved to `helstrom.rate_ci.experimental_weighted_gamma_rate_ci`. Their method names changed from `fay_feuer`, `tiwari`, `mean` and `garwood_sum` to `max_weight`, `uniform_mixture`, `mean_weight` and `all_strata`, respectively. They have no general coverage guarantee.

### Numerical repairs

* The solver adjusts its contour to the Gaussian contribution and subtracts a known baseline when cancellations would hide a small tail. Failed quadrature can now raise `RuntimeError`. See the [noise comparison](benchmarks/results/noise.txt).
* Behrens Fisher calculations retain small variance shares at extreme thresholds. Rate intervals normalize occupied strata separately so that large weights on empty strata cannot erase the lower limit.

### Validation

The [benchmarks](benchmarks/README.md) now separate observed data from synthetic checks and record native implementation settings. The previous demonstration and graphics used simulated or constructed inputs.
