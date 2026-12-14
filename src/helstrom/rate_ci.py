"""Exact weighted-Gamma-sum confidence intervals for directly standardized rates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from helstrom.gamma_sum import GammaSum, gamma_sum_isf, gamma_sum_ppf


@dataclass(frozen=True, slots=True)
class RateCIResult:
    """Exact weighted-Gamma-sum rate CI alongside moment-matched Gamma approximation."""

    estimate: float
    lower: float
    upper: float
    alpha: float
    method: str
    approx_lower: float
    approx_upper: float


def _mixture_isf(components: list[GammaSum], q: float) -> float:
    """Solve (1/m) * sum_i components[i].sf(u) = q via safeguarded bisection/Newton."""
    m = len(components)
    # Bracket strictly between min and max component quantiles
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


def standardized_rate_ci(
    counts: Sequence[float],
    weights: Sequence[float],
    alpha: float = 0.05,
    method: str = "fay_feuer",
) -> RateCIResult:
    """Compute exact weighted-Gamma-sum CI bounds for a weighted sum of Poisson rates.

    Supported methods:
      - 'fay_feuer': extra unit count placed in max-weight stratum (w_extra = max(w))
      - 'tiwari': Tiwari, Clegg, & Zou (2006) — exact uniform mixture over strata for the
        extra unit count (approx_upper uses y_u = y + mean(w), v_u = v + mean(w^2))
      - 'mean': single extra unit count with mean weight (w_extra = mean(w), v_u = v + mean(w)^2)
      - 'garwood_sum': +1 count added to every stratum
    """
    if len(counts) != len(weights) or len(counts) == 0:
        raise ValueError("counts and weights must be non-empty sequences of equal length")

    ys = [float(c) for c in counts]
    ws_raw = [float(w) for w in weights]
    if any(not math.isfinite(y) or y < 0.0 for y in ys):
        raise ValueError("All counts must be finite and >= 0")
    if any(not math.isfinite(w) or w <= 0.0 for w in ws_raw):
        raise ValueError("All weights must be finite and > 0")

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be in (0, 1) (got {alpha})")

    if method not in ("fay_feuer", "tiwari", "mean", "garwood_sum"):
        raise ValueError(
            f"Unknown method {method!r}; expected 'fay_feuer', 'tiwari', 'mean', or 'garwood_sum'"
        )

    # Scale-normalize weights by w_scale = max(ws_raw) to avoid underflow/overflow at extreme scales
    w_scale = max(ws_raw)
    ws = [w / w_scale for w in ws_raw]

    half_alpha = 0.5 * alpha_f
    estimate_s = sum(w * y for w, y in zip(ws, ys))

    pos_w = [w for w, y in zip(ws, ys) if y > 0.0]
    pos_y = [y for y in ys if y > 0.0]

    lower_s = 0.0 if len(pos_y) == 0 else gamma_sum_ppf(half_alpha, pos_w, pos_y)

    if method == "fay_feuer":
        w_extra = max(ws)
        upper_s = gamma_sum_isf(half_alpha, pos_w + [w_extra], pos_y + [1.0])
    elif method == "mean":
        w_extra = sum(ws) / len(ws)
        upper_s = gamma_sum_isf(half_alpha, pos_w + [w_extra], pos_y + [1.0])
    elif method == "tiwari":
        # Exact Tiwari-Clegg-Zou uniform mixture: add 1 count to each stratum i with prob 1/k
        components = [GammaSum(pos_w + [wi], pos_y + [1.0]) for wi in ws]
        upper_s = _mixture_isf(components, half_alpha)
        w_extra = sum(ws) / len(ws)
    else:
        w_extra = 0.0
        upper_s = gamma_sum_isf(half_alpha, ws, [y + 1.0 for y in ys])

    # Classical single-Gamma moment-matched approximation
    v_s = sum(w * w * y for w, y in zip(ws, ys))
    if estimate_s == 0.0:
        approx_lower_s = 0.0
    else:
        approx_lower_s = gamma_sum_ppf(
            half_alpha, [v_s / estimate_s], [(estimate_s * estimate_s) / v_s]
        )

    if method == "fay_feuer" or method == "mean":
        y_u = estimate_s + w_extra
        v_u = v_s + w_extra * w_extra
    elif method == "tiwari":
        # Tiwari, Clegg, & Zou (2006): y_u = y + mean(w), v_u = v + mean(w^2)
        y_u = estimate_s + sum(ws) / len(ws)
        v_u = v_s + sum(w * w for w in ws) / len(ws)
    else:
        y_u = sum(w * (y + 1.0) for w, y in zip(ws, ys))
        v_u = sum(w * w * (y + 1.0) for w, y in zip(ws, ys))

    approx_upper_s = gamma_sum_isf(half_alpha, [v_u / y_u], [(y_u * y_u) / v_u])

    return RateCIResult(
        estimate=estimate_s * w_scale,
        lower=lower_s * w_scale,
        upper=upper_s * w_scale,
        alpha=alpha_f,
        method=method,
        approx_lower=approx_lower_s * w_scale,
        approx_upper=approx_upper_s * w_scale,
    )
