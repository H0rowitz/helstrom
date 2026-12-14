"""Tests for exact weighted-Gamma-sum standardized rate confidence intervals."""

from __future__ import annotations

import math

import pytest
from scipy import stats

from helstrom import (
    RateCIResult,
    gamma_sum_cdf,
    gamma_sum_sf,
    standardized_rate_ci,
)


def test_equal_weights_garwood_identity() -> None:
    counts = [3, 5, 2, 0]
    w = 0.025
    weights = [w] * len(counts)
    alpha = 0.05
    res = standardized_rate_ci(counts, weights, alpha=alpha, method="fay_feuer")
    assert isinstance(res, RateCIResult)

    s_tot = sum(counts)
    garwood_lo = 0.5 * w * float(stats.chi2.ppf(0.5 * alpha, 2 * s_tot))
    garwood_hi = 0.5 * w * float(stats.chi2.isf(0.5 * alpha, 2 * (s_tot + 1)))

    assert abs(res.lower - garwood_lo) <= 1e-12 * garwood_lo
    assert abs(res.upper - garwood_hi) <= 1e-12 * garwood_hi
    assert abs(res.lower - res.approx_lower) <= 1e-12 * res.lower
    assert abs(res.upper - res.approx_upper) <= 1e-12 * res.upper


def test_zero_counts_fay_feuer() -> None:
    counts = [0, 0, 0]
    weights = [0.01, 0.05, 0.02]
    alpha = 0.05
    res = standardized_rate_ci(counts, weights, alpha=alpha, method="fay_feuer")
    assert res.estimate == 0.0
    assert res.lower == 0.0
    assert res.approx_lower == 0.0
    expected_hi = -max(weights) * math.log(0.5 * alpha)
    assert abs(res.upper - expected_hi) <= 1e-13 * expected_hi


def test_unequal_weights_exact_roundtrip_and_discrepancy() -> None:
    # Realistic age-standardized rate with small counts and highly unequal stratum weights
    counts = [2, 1, 0, 4]
    weights = [0.002, 0.015, 0.08, 0.005]
    alpha = 0.05
    res = standardized_rate_ci(counts, weights, alpha=alpha, method="fay_feuer")

    pos_w = [w for w, y in zip(weights, counts) if y > 0]
    pos_y = [y for y in counts if y > 0]
    assert abs(gamma_sum_cdf(res.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(
        gamma_sum_sf(res.upper, pos_w + [max(weights)], pos_y + [1.0]) - 0.5 * alpha
    ) <= 1e-12 * (0.5 * alpha)

    # Moment-matched single-Gamma approximation visibly differs under skewed weights
    assert abs(res.upper - res.approx_upper) / res.upper > 1e-3


def test_tiwari_mean_and_garwood_sum_modes() -> None:
    counts = [1, 3, 0, 2]
    weights = [0.01, 0.03, 0.05, 0.02]
    alpha = 0.05
    pos_w = [w for w, y in zip(weights, counts) if y > 0]
    pos_y = [y for y in counts if y > 0]

    # 'mean' places single extra unit count at w_bar = mean(weights)
    res_m = standardized_rate_ci(counts, weights, alpha=alpha, method="mean")
    w_bar = sum(weights) / len(weights)
    assert abs(gamma_sum_cdf(res_m.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(gamma_sum_sf(res_m.upper, pos_w + [w_bar], pos_y + [1.0]) - 0.5 * alpha) <= 1e-12 * (
        0.5 * alpha
    )

    # 'tiwari' (Tiwari, Clegg, & Zou 2006): uniform mixture over strata + v_u = v + mean(w^2)
    res_t = standardized_rate_ci(counts, weights, alpha=alpha, method="tiwari")
    assert abs(gamma_sum_cdf(res_t.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    mix_sf = sum(gamma_sum_sf(res_t.upper, pos_w + [wi], pos_y + [1.0]) for wi in weights) / len(
        weights
    )
    assert abs(mix_sf - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    # Verify Tiwari approx_upper matches exact TCZ (2006) single-Gamma with v_u = v + mean(w^2)
    y_est = sum(w * c for w, c in zip(weights, counts))
    v_est = sum(w * w * c for w, c in zip(weights, counts))
    y_u = y_est + w_bar
    v_u = v_est + sum(w * w for w in weights) / len(weights)
    tcz_ref = float(stats.gamma.isf(0.5 * alpha, a=(y_u * y_u) / v_u, scale=v_u / y_u))
    assert abs(res_t.approx_upper - tcz_ref) <= 1e-12 * tcz_ref
    assert res_t.upper > res_m.upper

    res_g = standardized_rate_ci(counts, weights, alpha=alpha, method="garwood_sum")
    assert abs(gamma_sum_cdf(res_g.lower, pos_w, pos_y) - 0.5 * alpha) <= 1e-12 * (0.5 * alpha)
    assert abs(
        gamma_sum_sf(res_g.upper, weights, [y + 1.0 for y in counts]) - 0.5 * alpha
    ) <= 1e-12 * (0.5 * alpha)
    assert res_g.upper > res_t.upper


def test_rate_ci_validation() -> None:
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
        standardized_rate_ci([1, 2], [0.1, 0.2], method="invalid")
