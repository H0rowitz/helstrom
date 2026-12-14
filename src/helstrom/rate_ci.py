"""Gamma intervals for standardized rates.

The standard methods follow the formulas in SAS PROC STDRATE.
https://support.sas.com/documentation/onlinedoc/stat/143/stdrate.pdf#page=28
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from helstrom.gamma_sum import GammaSum, gamma_sum_isf, gamma_sum_ppf


@dataclass(frozen=True, slots=True)
class RateCIResult:
    """Confidence interval result for a directly standardized rate."""

    estimate: float
    lower: float
    upper: float
    alpha: float
    method: str


def _validate_rate_inputs(
    counts: Sequence[float],
    weights: Sequence[float],
    alpha: float,
) -> tuple[list[float], list[float], float, float]:
    if len(counts) != len(weights) or len(counts) == 0:
        raise ValueError("counts and weights must be nonempty sequences of equal length")

    ys = [float(c) for c in counts]
    ws_raw = [float(w) for w in weights]
    if any(not math.isfinite(y) or y < 0.0 for y in ys):
        raise ValueError("All counts must be finite and >= 0")
    if any(not math.isfinite(w) or w <= 0.0 for w in ws_raw):
        raise ValueError("All weights must be finite and > 0")

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be in (0, 1) (got {alpha})")

    # Normalize weights by max weight to avoid underflow or overflow at extreme scales.
    w_scale = max(ws_raw)
    ws = [w / w_scale for w in ws_raw]
    return ys, ws, w_scale, alpha_f


def _mixture_isf(components: list[GammaSum], q: float) -> float:
    """Solve (1/m) * sum_i components[i].sf(u) = q via safeguarded Newton and bisection."""
    m = len(components)
    qs = [g.isf(q) for g in components]
    lo = min(qs)
    hi = max(qs)
    if hi - lo <= 1e-15 * max(1.0, abs(hi)):
        return 0.5 * (lo + hi)

    def mix_sf_pdf(u: float) -> tuple[float, float]:
        sf_sum = 0.0
        pdf_sum = 0.0
        for g in components:
            sf_sum += g.sf(u)
            pdf_sum += g.pdf(u)
        return sf_sum / m, pdf_sum / m

    cur = sum(qs) / m
    for _ in range(60):
        sf_val, pdf_val = mix_sf_pdf(cur)
        err = sf_val - q
        if err > 0.0:
            lo = cur
        else:
            hi = cur
        if abs(err) <= 1e-13 * q or (hi - lo) <= 1e-14 * max(1.0, abs(cur)):
            return cur
        nxt = cur + err / pdf_val if pdf_val > 0.0 and math.isfinite(pdf_val) else 0.5 * (lo + hi)
        cur = nxt if lo < nxt < hi else 0.5 * (lo + hi)
    return cur


def _gamma_limit(mean: float, variance: float, p: float, *, upper: bool) -> float:
    scale = variance / mean
    shape = mean / scale
    if shape >= 1e20:
        # The omitted Cornish Fisher term is O(shape**(-1.5)) relative to the mean.
        z = GammaSum([], [], sigma=1.0).isf(p)
        shift = math.sqrt(variance) * z
        return mean + (shift if upper else -shift) + scale * (z * z - 1) / 3
    if not upper and shape < 0.001:
        # The first term bounds the quantile below the smallest floating point value.
        log_x = (math.log(p) + math.lgamma(1 + shape)) / shape
        if log_x < -750:
            return 0.0
    quantile = gamma_sum_isf if upper else gamma_sum_ppf
    return quantile(p, [scale], [shape])


def standardized_rate_ci(
    counts: Sequence[float],
    weights: Sequence[float],
    alpha: float = 0.05,
    method: str = "fay_feuer",
) -> RateCIResult:
    """Compute a Gamma interval for a directly standardized rate.

    Each weight is the reference share divided by exposure, in reporting units.
    Both methods match the first two moments of a single Gamma distribution.
    For the upper endpoint, fay_feuer uses the maximum weight and its square.
    Tiwari uses the mean weight and the mean of squared weights.

    Equal weights recover the Garwood interval. For unequal weights coverage
    is approximate. Tiwari can miss the nominal level with sparse counts.
    """
    ys, ws, w_scale, alpha_f = _validate_rate_inputs(counts, weights, alpha)
    if method not in ("fay_feuer", "tiwari"):
        raise ValueError(f"Unknown method {method!r}; expected 'fay_feuer' or 'tiwari'")

    half_alpha = 0.5 * alpha_f
    # A large weight on an empty stratum only affects the upper endpoint.
    # Including it in the lower normalization can erase the entire variance.
    active = [(float(w), y) for w, y in zip(weights, ys) if y > 0]
    scale = max((w for w, _ in active), default=w_scale)
    center = math.fsum((w / scale) * y for w, y in active)
    variance = math.fsum(((w / scale) * y) * (w / scale) for w, y in active)
    lower = _gamma_limit(center, variance, half_alpha, upper=False) * scale if active else 0.0
    ratio = scale / w_scale
    estimate_s = center * ratio
    v_s = variance * ratio * ratio

    if method == "fay_feuer":
        w_max = max(ws)
        y_u = estimate_s + w_max
        v_u = v_s + w_max * w_max
    else:
        k = len(ws)
        y_u = estimate_s + sum(ws) / k
        v_u = v_s + sum(w * w for w in ws) / k

    upper_s = _gamma_limit(y_u, v_u, half_alpha, upper=True)

    return RateCIResult(
        estimate=center * scale,
        lower=lower,
        upper=upper_s * w_scale,
        alpha=alpha_f,
        method=method,
    )


def experimental_weighted_gamma_rate_ci(
    counts: Sequence[float],
    weights: Sequence[float],
    alpha: float = 0.05,
    method: str = "max_weight",
) -> RateCIResult:
    """Compute experimental weighted Gamma sum and mixture rate interval constructions.

    These experimental quantiles differ from the published methods.
    Frequentist coverage is unverified. For standard Gamma intervals use
    standardized_rate_ci.

    Supported experimental methods:
      * 'max_weight': lower from sum w_i Gamma(c_i), upper adds one Gamma(1) at max(w).
      * 'uniform_mixture': lower from sum w_i Gamma(c_i), upper from the uniform 1/k mixture
        adding one Gamma(1) at each stratum weight w_i.
      * 'mean_weight': lower from sum w_i Gamma(c_i), upper adds one Gamma(1) at mean(w).
      * 'all_strata': lower from sum w_i Gamma(c_i), upper adds one Gamma(1) to every stratum.
    """
    ys, ws, w_scale, alpha_f = _validate_rate_inputs(counts, weights, alpha)
    if method not in ("max_weight", "uniform_mixture", "mean_weight", "all_strata"):
        raise ValueError(
            f"Unknown experimental method {method!r}; expected 'max_weight', "
            "'uniform_mixture', 'mean_weight', or 'all_strata'"
        )

    half_alpha = 0.5 * alpha_f
    estimate_s = sum(w * y for w, y in zip(ws, ys))
    pos_w = [w for w, y in zip(ws, ys) if y > 0.0]
    pos_y = [y for y in ys if y > 0.0]

    lower_s = 0.0 if len(pos_y) == 0 else gamma_sum_ppf(half_alpha, pos_w, pos_y)

    if method == "max_weight":
        upper_s = gamma_sum_isf(half_alpha, pos_w + [max(ws)], pos_y + [1.0])
    elif method == "mean_weight":
        w_bar = sum(ws) / len(ws)
        upper_s = gamma_sum_isf(half_alpha, pos_w + [w_bar], pos_y + [1.0])
    elif method == "uniform_mixture":
        components = [GammaSum(pos_w + [wi], pos_y + [1.0]) for wi in ws]
        upper_s = _mixture_isf(components, half_alpha)
    else:
        upper_s = gamma_sum_isf(half_alpha, ws, [y + 1.0 for y in ys])

    return RateCIResult(
        estimate=estimate_s * w_scale,
        lower=lower_s * w_scale,
        upper=upper_s * w_scale,
        alpha=alpha_f,
        method=method,
    )
