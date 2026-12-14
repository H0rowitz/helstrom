"""Elementary cancellation-free math utilities and 12-point Gauss-Legendre rule."""

from __future__ import annotations

import math

GL12_POS_X: tuple[float, ...] = (
    0.125233408511468913,
    0.367831498998180184,
    0.587317954286617483,
    0.769902674194304693,
    0.904117256370474909,
    0.981560634246719244,
)
GL12_POS_W: tuple[float, ...] = (
    0.249147045813402773,
    0.233492536538354806,
    0.203167426723065926,
    0.160078328543346221,
    0.106939325995318428,
    0.047175336386511828,
)
GL12_X: tuple[float, ...] = tuple(-x for x in reversed(GL12_POS_X)) + GL12_POS_X
GL12_W: tuple[float, ...] = tuple(reversed(GL12_POS_W)) + GL12_POS_W
GL12: tuple[tuple[float, float], ...] = tuple(zip(GL12_X, GL12_W))

LN2 = math.log(2.0)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
SQRT2 = math.sqrt(2.0)
LOG_2PI = math.log(2.0 * math.pi)


def log1p_minus_x(v: float) -> float:
    """Compute log(1 + v) - v without cancellation for small |v|."""
    if abs(v) < 0.05:
        return (
            -v
            * v
            * (
                0.5
                - v
                * (
                    1.0 / 3.0
                    - v
                    * (
                        0.25
                        - v
                        * (
                            0.2
                            - v
                            * (
                                1.0 / 6.0
                                - v
                                * (
                                    1.0 / 7.0
                                    - v
                                    * (
                                        0.125
                                        - v
                                        * (
                                            1.0 / 9.0
                                            - v
                                            * (
                                                0.1
                                                - v
                                                * (
                                                    1.0 / 11.0
                                                    - v * (1.0 / 12.0 - v * (1.0 / 13.0 - v / 14.0))
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    return math.log1p(v) - v


def atan_minus_x(y: float) -> float:
    """Compute atan(y) - y without cancellation for small |y|."""
    if abs(y) < 0.05:
        y2 = y * y
        return (
            -y
            * y2
            * (
                1.0 / 3.0
                - y2
                * (
                    0.2
                    - y2
                    * (
                        1.0 / 7.0
                        - y2 * (1.0 / 9.0 - y2 * (1.0 / 11.0 - y2 * (1.0 / 13.0 - y2 / 15.0)))
                    )
                )
            )
        )
    return math.atan(y) - y


def log1mexp(log_p: float) -> float:
    """Compute log(1 - exp(log_p)) accurately for log_p <= 0."""
    if log_p >= 0.0:
        return -math.inf
    if log_p < -LN2:
        return math.log1p(-math.exp(log_p))
    return math.log(-math.expm1(log_p))


def log_erfcx_half(y: float) -> float:
    """Compute log(0.5 * exp(y^2) * erfc(y)) accurately for y >= 0."""
    if y <= 5.0:
        return y * y + math.log(0.5 * math.erfc(y))
    if math.isinf(y):
        return -math.inf
    cf = 0.0
    for k in range(36, 0, -1):
        cf = (0.5 * k) / (y + cf)
    return math.log(0.5 * INV_SQRT_PI / (y + cf))


def log_erfc_half(y: float) -> float:
    """Compute log(0.5 * erfc(y)) accurately for all real y."""
    if y <= 20.0:
        if y < 0.0:
            return log1mexp(log_erfc_half(-y))
        return math.log(0.5 * math.erfc(y))
    # Laplace continued fraction for erfcx(y) = exp(y^2) * erfc(y)
    cf = 0.0
    for k in range(20, 0, -1):
        cf = (0.5 * k) / (y + cf)
    erfcx_y = INV_SQRT_PI / (y + cf)
    return -y * y + math.log(0.5 * erfcx_y)


def log_norm_sf(z: float) -> float:
    """Compute log survival probability log(P(Z > z)) for standard normal Z."""
    return log_erfc_half(z / SQRT2)


def log_norm_cdf(z: float) -> float:
    """Compute log CDF log(P(Z <= z)) for standard normal Z."""
    return log_erfc_half(-z / SQRT2)


def log_norm_pdf(z: float) -> float:
    """Compute log PDF of standard normal at z."""
    return -0.5 * z * z - 0.5 * LOG_2PI


def safe_exp(log_val: float) -> float:
    """Compute exp(log_val) clamping underflow to 0.0 and overflow to inf."""
    if log_val <= -745.1332191019412:
        return 0.0
    if log_val >= 709.782712893384:
        return math.inf
    return math.exp(log_val)
