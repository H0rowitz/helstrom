"""Tests for elementary math utilities and 12-point Gauss-Legendre quadrature."""

from __future__ import annotations

import math

import mpmath as mp
import pytest

from helstrom._math_utils import (
    GL12_W,
    GL12_X,
    atan_minus_x,
    log1mexp,
    log1p_minus_x,
    log_erfc_half,
    log_norm_cdf,
    log_norm_pdf,
    log_norm_sf,
    safe_exp,
)


def test_gl12_monomials() -> None:
    """12-point Gauss-Legendre integrates x^0, x^2, ..., x^22 exactly to < 1e-15."""
    assert len(GL12_X) == 12
    assert len(GL12_W) == 12
    for power in range(0, 23, 2):
        approx = sum(w * (x**power) for x, w in zip(GL12_X, GL12_W))
        exact = 2.0 / (power + 1)
        assert abs(approx - exact) < 1e-15
    for power in range(1, 22, 2):
        approx = sum(w * (x**power) for x, w in zip(GL12_X, GL12_W))
        assert abs(approx) < 1e-15


@pytest.mark.parametrize(
    "v",
    [-0.5, -1e-2, -1e-4, -1e-8, 0.0, 1e-8, 1e-4, 1e-2, 10.0],
)
def test_log1p_minus_x_against_mpmath(v: float) -> None:
    mp.mp.dps = 50
    got = log1p_minus_x(v)
    if v == 0.0:
        assert got == 0.0
        return
    mv = mp.mpf(v)
    expected = float(mp.log1p(mv) - mv)
    abs_err = abs(got - expected)
    if abs(v) < 1e-3 or abs(v) >= 0.5:
        assert abs_err / abs(expected) < 1e-15
    else:
        assert abs_err < 1e-15 and abs_err / abs(expected) < 1e-13


@pytest.mark.parametrize(
    "y",
    [1e-10, 1e-6, 1e-4, 5e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, -1e-8, -1e-4, -1.0],
)
def test_atan_minus_x_against_mpmath(y: float) -> None:
    mp.mp.dps = 50
    got = atan_minus_x(y)
    my = mp.mpf(y)
    expected = float(mp.atan(my) - my)
    abs_err = abs(got - expected)
    if abs(y) < 1e-3 or abs(y) >= 1.0:
        assert abs_err / abs(expected) < 1e-15
    else:
        assert abs_err < 1e-15 and abs_err / abs(expected) < 1e-9


@pytest.mark.parametrize(
    "log_p",
    [-1e-12, -1e-6, -0.693, -1.0, -50.0, -1000.0],
)
def test_log1mexp_against_mpmath(log_p: float) -> None:
    mp.mp.dps = 50
    got = log1mexp(log_p)
    mlp = mp.mpf(log_p)
    expected = float(mp.log(-mp.expm1(mlp)))
    if expected == 0.0:
        assert abs(got - expected) < 1e-15
    else:
        rel_err = abs(got - expected) / abs(expected)
        assert rel_err < 1e-14


def test_log1mexp_boundary() -> None:
    assert log1mexp(0.0) == -math.inf
    assert log1mexp(1.0) == -math.inf


@pytest.mark.parametrize(
    "y",
    [-50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 20.0, 25.0, 50.0, 200.0],
)
def test_log_erfc_half_against_mpmath(y: float) -> None:
    mp.mp.dps = 50
    got = log_erfc_half(y)
    my = mp.mpf(y)
    expected = float(mp.log(mp.mpf("0.5") * mp.erfc(my)))
    if abs(expected) < 1e-12:
        assert abs(got - expected) < 1e-13
    else:
        rel_err = abs(got - expected) / abs(expected)
        assert rel_err < 1e-13


def test_norm_helpers_and_safe_exp() -> None:
    mp.mp.dps = 50
    for z in [-30.0, -5.0, 0.0, 5.0, 30.0, 100.0]:
        mz = mp.mpf(z)
        exp_sf = float(mp.log(mp.mpf("0.5") * mp.erfc(mz / mp.sqrt(2))))
        exp_cdf = float(mp.log(mp.mpf("0.5") * mp.erfc(-mz / mp.sqrt(2))))
        exp_pdf = float(-0.5 * mz * mz - 0.5 * mp.log(2 * mp.pi))
        assert abs(log_norm_sf(z) - exp_sf) <= 1e-13 * max(1.0, abs(exp_sf))
        assert abs(log_norm_cdf(z) - exp_cdf) <= 1e-13 * max(1.0, abs(exp_cdf))
        assert abs(log_norm_pdf(z) - exp_pdf) <= 1e-14 * max(1.0, abs(exp_pdf))

    assert safe_exp(-800.0) == 0.0
    assert safe_exp(800.0) == math.inf
    assert abs(safe_exp(0.0) - 1.0) < 1e-15
