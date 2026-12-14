"""Tests for published standardized rate confidence intervals and experimental weighted Gamma constructions."""

from __future__ import annotations

import math

import pytest
from scipy import stats

from helstrom import RateCIResult, gamma_sum_cdf, gamma_sum_sf, standardized_rate_ci
from helstrom.rate_ci import experimental_weighted_gamma_rate_ci


def _scipy_published_rate_ci(
    counts: list[float], weights: list[float], alpha: float, method: str
) -> tuple[float, float]:
    """Independent scipy.stats.chi2 implementation of SAS PROC STDRATE and CDC formulas."""
    y = sum(w * c for w, c in zip(weights, counts))
    v = sum(w * w * c for w, c in zip(weights, counts))
    lower = (
        0.0 if y == 0.0 else (v / (2.0 * y)) * float(stats.chi2.ppf(0.5 * alpha, 2.0 * y * y / v))
    )
    if method == "fay_feuer":
        w_m = max(weights)
        y_u = y + w_m
        v_u = v + w_m * w_m
    elif method == "tiwari":
        k = len(weights)
        y_u = y + sum(weights) / k
        v_u = v + sum(w * w for w in weights) / k
    else:
        raise ValueError(method)
    upper = (v_u / (2.0 * y_u)) * float(stats.chi2.isf(0.5 * alpha, 2.0 * y_u * y_u / v_u))
    return lower, upper


@pytest.mark.parametrize("method", ["fay_feuer", "tiwari"])
def test_equal_weights_garwood_identity(method: str) -> None:
    counts = [3, 5, 2, 0]
    w = 0.025
    weights = [w] * len(counts)
    alpha = 0.05
    res = standardized_rate_ci(counts, weights, alpha=alpha, method=method)
    assert isinstance(res, RateCIResult)

    s_tot = sum(counts)
    garwood_lo = 0.5 * w * float(stats.chi2.ppf(0.5 * alpha, 2 * s_tot))
    garwood_hi = 0.5 * w * float(stats.chi2.isf(0.5 * alpha, 2 * (s_tot + 1)))

    assert abs(res.lower - garwood_lo) <= 1e-12 * garwood_lo
    assert abs(res.upper - garwood_hi) <= 1e-12 * garwood_hi


@pytest.mark.parametrize(
    ("counts", "weights", "alpha"),
    [
        ([2.0, 1.0, 0.0, 4.0], [0.002, 0.015, 0.080, 0.005], 0.05),
        ([0.0, 1.0, 0.0, 0.0], [0.001, 0.004, 0.120, 0.002], 0.05),
        ([1.0, 3.0, 0.0, 2.0], [0.01, 0.03, 0.05, 0.02], 0.01),
        ([0.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.01, 0.01], 0.05),
        ([10.0, 25.0, 15.0], [0.2, 0.5, 0.3], 0.10),
    ],
)
@pytest.mark.parametrize("method", ["fay_feuer", "tiwari"])
def test_published_methods_match_scipy_chi2(
    counts: list[float], weights: list[float], alpha: float, method: str
) -> None:
    res = standardized_rate_ci(counts, weights, alpha=alpha, method=method)
    ref_lo, ref_hi = _scipy_published_rate_ci(counts, weights, alpha, method)

    assert abs(res.estimate - sum(w * c for w, c in zip(weights, counts))) <= 1e-15
    if ref_lo == 0.0:
        assert res.lower == 0.0
    else:
        assert abs(res.lower - ref_lo) <= 1e-12 * ref_lo
    assert abs(res.upper - ref_hi) <= 1e-12 * ref_hi


def test_zero_counts_fay_feuer_and_tiwari() -> None:
    counts = [0, 0, 0]
    weights = [0.01, 0.05, 0.02]
    alpha = 0.05

    res_ff = standardized_rate_ci(counts, weights, alpha=alpha, method="fay_feuer")
    assert res_ff.estimate == 0.0
    assert res_ff.lower == 0.0
    expected_hi_ff = -max(weights) * math.log(0.5 * alpha)
    assert abs(res_ff.upper - expected_hi_ff) <= 1e-13 * expected_hi_ff

    res_t = standardized_rate_ci(counts, weights, alpha=alpha, method="tiwari")
    assert res_t.estimate == 0.0
    assert res_t.lower == 0.0
    _, expected_hi_t = _scipy_published_rate_ci([0.0, 0.0, 0.0], weights, alpha, "tiwari")
    assert abs(res_t.upper - expected_hi_t) <= 1e-12 * expected_hi_t
    assert res_t.upper < res_ff.upper


def test_experimental_weighted_gamma_rate_ci_roundtrips() -> None:
    counts = [1, 3, 0, 2]
    weights = [0.01, 0.03, 0.05, 0.02]
    alpha = 0.05
    pos_w = [w for w, y in zip(weights, counts) if y > 0]
    pos_y = [y for y in counts if y > 0]

    res_max = experimental_weighted_gamma_rate_ci(counts, weights, alpha=alpha, method="max_weight")
    assert abs(gamma_sum_cdf(res_max.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(
        gamma_sum_sf(res_max.upper, pos_w + [max(weights)], pos_y + [1.0]) - 0.5 * alpha
    ) <= 1e-12 * (0.5 * alpha)

    res_mean = experimental_weighted_gamma_rate_ci(
        counts, weights, alpha=alpha, method="mean_weight"
    )
    w_bar = sum(weights) / len(weights)
    assert abs(gamma_sum_cdf(res_mean.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(
        gamma_sum_sf(res_mean.upper, pos_w + [w_bar], pos_y + [1.0]) - 0.5 * alpha
    ) <= 1e-12 * (0.5 * alpha)

    res_mix = experimental_weighted_gamma_rate_ci(
        counts, weights, alpha=alpha, method="uniform_mixture"
    )
    assert abs(gamma_sum_cdf(res_mix.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    mix_sf = sum(gamma_sum_sf(res_mix.upper, pos_w + [wi], pos_y + [1.0]) for wi in weights) / len(
        weights
    )
    assert abs(mix_sf - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert res_mix.upper > res_mean.upper

    res_all = experimental_weighted_gamma_rate_ci(counts, weights, alpha=alpha, method="all_strata")
    assert abs(gamma_sum_cdf(res_all.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(
        gamma_sum_sf(res_all.upper, weights, [y + 1.0 for y in counts]) - 0.5 * alpha
    ) <= 1e-12 * (0.5 * alpha)
    assert res_all.upper > res_mix.upper

    # Experimental weighted Gamma differs from published moment matched Fay Feuer under skewed weights.
    pub_ff = standardized_rate_ci([2, 1, 0, 4], [0.002, 0.015, 0.08, 0.005], alpha=alpha)
    exp_max = experimental_weighted_gamma_rate_ci(
        [2, 1, 0, 4], [0.002, 0.015, 0.08, 0.005], alpha=alpha, method="max_weight"
    )
    assert abs(exp_max.upper - pub_ff.upper) / pub_ff.upper > 1e-3


def test_rate_ci_result_fields_and_validation() -> None:
    res = standardized_rate_ci([2, 1], [0.1, 0.2], alpha=0.05, method="fay_feuer")
    assert not hasattr(res, "approx_lower")
    assert not hasattr(res, "approx_upper")

    with pytest.raises(ValueError):
        standardized_rate_ci([], [])
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.1])
    with pytest.raises(ValueError):
        standardized_rate_ci([-1, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.0, 0.2])
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.1, 0.2], alpha=1.5)
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.1, 0.2], method="mean")
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.1, 0.2], method="garwood_sum")
    with pytest.raises(ValueError):
        standardized_rate_ci([1, 2], [0.1, 0.2], method="invalid")
    with pytest.raises(ValueError):
        experimental_weighted_gamma_rate_ci([1, 2], [0.1, 0.2], method="tiwari")


@pytest.mark.parametrize("method", ["fay_feuer", "tiwari"])
def test_empty_large_weight_preserves_small_lower_endpoint(method: str) -> None:
    result = standardized_rate_ci([100, 0], [1e-200, 1.0], method=method)
    expected = stats.gamma.ppf(0.025, 100) * 1e-200
    assert math.isclose(result.lower, expected, rel_tol=1e-12)
    assert math.isclose(result.estimate, 1e-198, rel_tol=1e-12)


def test_extreme_count_moments_do_not_square_the_mean() -> None:
    high = standardized_rate_ci([1e160], [1])
    assert high.lower == high.estimate == high.upper == 1e160
    low = standardized_rate_ci([1e-170], [1])
    assert low.lower == 0
    assert low.upper == pytest.approx(-math.log(0.025), rel=1e-12)
