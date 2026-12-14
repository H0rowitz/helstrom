"""Public GammaSum class and functional API for weighted Gamma & chi-squared sums."""

from __future__ import annotations

from collections.abc import Sequence

from helstrom._core import (
    ReducedGammaSum,
    eval_isf,
    eval_log_isf,
    eval_log_ppf,
    eval_logcdf,
    eval_logpdf,
    eval_logsf,
    eval_ppf,
    reduce_params,
)
from helstrom._math_utils import safe_exp


class GammaSum:
    """Weighted sum of independent Gamma terms and independent Gaussian noise.

    Each term has unit scale before weighting. Its shape is increased by an
    independent Poisson draw with mean noncentral[i], zero by default.
    sigma is the standard deviation of the additive normal variable.
    """

    __slots__ = ("_reduced",)
    _reduced: ReducedGammaSum

    def __init__(
        self,
        weights: Sequence[float],
        shapes: Sequence[float],
        *,
        noncentral: Sequence[float] | None = None,
        sigma: float = 0.0,
    ) -> None:
        object.__setattr__(
            self,
            "_reduced",
            reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma),
        )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("GammaSum instances are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("GammaSum instances are immutable")

    @classmethod
    def from_chi2(
        cls,
        weights: Sequence[float],
        dfs: Sequence[float],
        *,
        nc: Sequence[float] | None = None,
        sigma: float = 0.0,
    ) -> GammaSum:
        """Use degrees of freedom dfs and conventional chi squared noncentralities nc."""
        g_weights = [2.0 * float(w) for w in weights]
        g_shapes = [0.5 * float(df) for df in dfs]
        g_nc = [0.5 * float(d) for d in nc] if nc is not None else None
        return cls(g_weights, g_shapes, noncentral=g_nc, sigma=sigma)

    @property
    def reduced(self) -> ReducedGammaSum:
        return self._reduced

    @property
    def mean(self) -> float:
        return self._reduced.mu

    @property
    def var(self) -> float:
        return self._reduced.var

    @property
    def std(self) -> float:
        return self._reduced.scale

    @property
    def support(self) -> str:
        return self._reduced.support

    def logsf(self, x: float) -> float:
        return eval_logsf(self._reduced, float(x))

    def logcdf(self, x: float) -> float:
        return eval_logcdf(self._reduced, float(x))

    def logpdf(self, x: float) -> float:
        return eval_logpdf(self._reduced, float(x))

    def sf(self, x: float) -> float:
        return safe_exp(self.logsf(x))

    def cdf(self, x: float) -> float:
        return safe_exp(self.logcdf(x))

    def pdf(self, x: float) -> float:
        return safe_exp(self.logpdf(x))

    def ppf(self, p: float) -> float:
        return eval_ppf(self._reduced, p)

    def isf(self, q: float) -> float:
        return eval_isf(self._reduced, q)

    def log_ppf(self, log_p: float) -> float:
        return eval_log_ppf(self._reduced, log_p)

    def log_isf(self, log_q: float) -> float:
        return eval_log_isf(self._reduced, log_q)

    def __repr__(self) -> str:
        r = self._reduced
        return (
            f"GammaSum(weights={r.ws!r}, shapes={r.as_!r}, noncentral={r.bs!r}, sigma={r.sigma!r})"
        )


def _reduce_chi2(
    weights: Sequence[float],
    dfs: Sequence[float],
    nc: Sequence[float] | None,
    sigma: float,
) -> ReducedGammaSum:
    g_weights = [2.0 * float(w) for w in weights]
    g_shapes = [0.5 * float(df) for df in dfs]
    g_nc = [0.5 * float(d) for d in nc] if nc is not None else None
    return reduce_params(g_weights, g_shapes, noncentral=g_nc, sigma=sigma)


def gamma_sum_logsf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logsf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), float(x))


def gamma_sum_logcdf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logcdf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), float(x))


def gamma_sum_logpdf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logpdf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), float(x))


def gamma_sum_sf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(gamma_sum_logsf(x, weights, shapes, noncentral=noncentral, sigma=sigma))


def gamma_sum_cdf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(gamma_sum_logcdf(x, weights, shapes, noncentral=noncentral, sigma=sigma))


def gamma_sum_pdf(
    x: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(gamma_sum_logpdf(x, weights, shapes, noncentral=noncentral, sigma=sigma))


def gamma_sum_ppf(
    p: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_ppf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), p)


def gamma_sum_isf(
    q: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_isf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), q)


def gamma_sum_logppf(
    log_p: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_log_ppf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), log_p)


def gamma_sum_logisf(
    log_q: float,
    weights: Sequence[float],
    shapes: Sequence[float],
    *,
    noncentral: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_log_isf(reduce_params(weights, shapes, noncentral=noncentral, sigma=sigma), log_q)


def chi2_sum_logsf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logsf(_reduce_chi2(weights, dfs, nc, sigma), float(x))


def chi2_sum_logcdf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logcdf(_reduce_chi2(weights, dfs, nc, sigma), float(x))


def chi2_sum_logpdf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_logpdf(_reduce_chi2(weights, dfs, nc, sigma), float(x))


def chi2_sum_sf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(chi2_sum_logsf(x, weights, dfs, nc=nc, sigma=sigma))


def chi2_sum_cdf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(chi2_sum_logcdf(x, weights, dfs, nc=nc, sigma=sigma))


def chi2_sum_pdf(
    x: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return safe_exp(chi2_sum_logpdf(x, weights, dfs, nc=nc, sigma=sigma))


def chi2_sum_ppf(
    p: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_ppf(_reduce_chi2(weights, dfs, nc, sigma), p)


def chi2_sum_isf(
    q: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_isf(_reduce_chi2(weights, dfs, nc, sigma), q)


def chi2_sum_logppf(
    log_p: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_log_ppf(_reduce_chi2(weights, dfs, nc, sigma), log_p)


def chi2_sum_logisf(
    log_q: float,
    weights: Sequence[float],
    dfs: Sequence[float],
    *,
    nc: Sequence[float] | None = None,
    sigma: float = 0.0,
) -> float:
    return eval_log_isf(_reduce_chi2(weights, dfs, nc, sigma), log_q)
