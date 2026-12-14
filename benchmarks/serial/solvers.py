"""Unified wrappers for helstrom and real external Durbin Watson solvers with timing and failure codes."""

from __future__ import annotations

import ctypes
import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import integrate, special

import helstrom
from benchmarks.serial.setup_external import chi2comb_lib_path, pan_lib_path

# Official chi2comb / Davies AS 155 return code meanings from chi2comb.h
CHI2COMB_ERROR_CODES: dict[int, str] = {
    0: "ok",
    1: "required_accuracy_not_achieved",
    2: "roundoff_error_possibly_significant",
    3: "invalid_parameters",
    4: "unable_to_locate_integration_parameters",
    5: "out_of_memory",
}


class _Chi2CombChiSquareds(ctypes.Structure):
    _fields_ = [
        ("coefs", ctypes.POINTER(ctypes.c_double)),
        ("ncents", ctypes.POINTER(ctypes.c_double)),
        ("dofs", ctypes.POINTER(ctypes.c_int)),
        ("n", ctypes.c_int),
    ]


class _Chi2CombInfo(ctypes.Structure):
    _fields_ = [
        ("emag", ctypes.c_double),
        ("niterms", ctypes.c_int),
        ("nints", ctypes.c_int),
        ("intv", ctypes.c_double),
        ("truc", ctypes.c_double),
        ("sd", ctypes.c_double),
        ("ncycles", ctypes.c_int),
    ]


@dataclass(frozen=True)
class SolverEval:
    """Single probability evaluation with native status, diagnostics, and failure flags."""

    solver: str
    prob: float
    log_prob: float | None
    native_code: int
    status: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TimingStats:
    """Robust timing summary in microseconds with IQR and exact order statistic median CI."""

    median_us: float
    iqr_lo_us: float
    iqr_hi_us: float
    ci_lo_us: float
    ci_hi_us: float
    ci_coverage: float
    samples: int
    inner_repeats: int


def exact_median_ci_indices(n: int, confidence: float = 0.95) -> tuple[int, int, float]:
    """Return deterministic 0 based order statistic bounds (lo, hi) and exact binomial coverage."""
    if n < 6:
        raise ValueError(f"Need at least 6 samples for an exact median CI, got {n}")
    denom = float(1 << n)
    alpha_half = 0.5 * (1.0 - confidence)
    cum = 0.0
    best_k = 0
    best_tail = 0.0
    for k in range(n // 2):
        next_cum = cum + math.comb(n, k) / denom
        if next_cum <= alpha_half:
            cum = next_cum
            best_k = k + 1
            best_tail = cum
        else:
            break
    lo_idx = best_k - 1 if best_k > 0 else 0
    hi_idx = n - 1 - lo_idx
    coverage = 1.0 - 2.0 * best_tail if best_k > 0 else 1.0 - 2.0 / denom
    return lo_idx, hi_idx, coverage


def summarize_timings(
    samples_us: Sequence[float], inner_repeats: int, confidence: float = 0.95
) -> TimingStats:
    """Compute median, IQR, and exact distribution free median confidence interval."""
    arr = np.sort(np.asarray(samples_us, dtype=np.float64))
    n = len(arr)
    lo_idx, hi_idx, coverage = exact_median_ci_indices(n, confidence=confidence)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return TimingStats(
        median_us=float(q50),
        iqr_lo_us=float(q25),
        iqr_hi_us=float(q75),
        ci_lo_us=float(arr[lo_idx]),
        ci_hi_us=float(arr[hi_idx]),
        ci_coverage=float(coverage),
        samples=n,
        inner_repeats=inner_repeats,
    )


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    samples: int = 31,
    warmup: int = 5,
    min_batch_us: float = 1500.0,
    max_inner: int = 500,
) -> TimingStats:
    """Measure per call latency with adaptive inner batching to remove timer quantization."""
    for _ in range(warmup):
        fn()

    # Probe one call to pick deterministic inner batch size
    t0 = time.perf_counter_ns()
    fn()
    probe_us = max(0.05, (time.perf_counter_ns() - t0) / 1000.0)
    inner = max(1, min(max_inner, int(math.ceil(min_batch_us / probe_us))))

    per_call_us: list[float] = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        for _ in range(inner):
            fn()
        elapsed_us = (time.perf_counter_ns() - start) / 1000.0
        per_call_us.append(elapsed_us / inner)

    return summarize_timings(per_call_us, inner_repeats=inner)


class Chi2CombLibrary:
    """ctypes wrapper for locally compiled upstream limix/chi2comb v0.0.3 (Davies AS 155)."""

    def __init__(self) -> None:
        lib_path = chi2comb_lib_path()
        if not lib_path.exists():
            raise FileNotFoundError(
                f"Missing compiled chi2comb library at {lib_path}. Run setup_external.py first."
            )
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.chi2comb_cdf.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(_Chi2CombChiSquareds),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(_Chi2CombInfo),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.chi2comb_cdf.restype = ctypes.c_int

    def cdf_at_zero(
        self,
        weights: Sequence[float],
        *,
        lim: int,
        abstol: float,
        solver_name: str,
    ) -> SolverEval:
        n = len(weights)
        coefs = (ctypes.c_double * n)(*(float(w) for w in weights))
        ncents = (ctypes.c_double * n)(*([0.0] * n))
        dofs = (ctypes.c_int * n)(*([1] * n))
        chi2s = _Chi2CombChiSquareds(coefs, ncents, dofs, n)
        info = _Chi2CombInfo()
        result = ctypes.c_double(0.0)

        err = int(
            self._lib.chi2comb_cdf(
                0.0,
                ctypes.byref(chi2s),
                0.0,
                int(lim),
                float(abstol),
                ctypes.byref(info),
                ctypes.byref(result),
            )
        )
        prob = float(result.value)
        status = CHI2COMB_ERROR_CODES.get(err, f"unknown_error_{err}")
        if err == 0 and (math.isnan(prob) or prob < 0.0 or prob > 1.0):
            status = "out_of_unit_interval"
        log_prob = math.log(prob) if prob > 0.0 and not math.isnan(prob) else None
        return SolverEval(
            solver=solver_name,
            prob=prob,
            log_prob=log_prob,
            native_code=err,
            status=status,
            diagnostics={
                "lim": lim,
                "abstol": abstol,
                "emag": float(info.emag),
                "niterms": int(info.niterms),
                "nints": int(info.nints),
                "ncycles": int(info.ncycles),
            },
        )


class PanLibrary:
    """ctypes wrapper for locally compiled CRAN lmtest 0.9-40 src/pan.f (Farebrother AS 153)."""

    def __init__(self) -> None:
        lib_path = pan_lib_path()
        if not lib_path.exists():
            raise FileNotFoundError(
                f"Missing compiled lmtest pan library at {lib_path}. Run setup_external.py with gfortran."
            )
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.pan_.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.pan_.restype = None

    def eval_tail(
        self,
        d_value: float,
        eigenvalues: Sequence[float],
        *,
        tail: str,
        iterations: int,
        reflect_upper: bool,
        solver_name: str,
    ) -> SolverEval:
        # lmtest::dwtest passes eigenvalues sorted in descending order with a[0] = d
        if tail == "upper" and reflect_upper:
            d_eff = 4.0 - float(d_value)
            ev_sorted = sorted((4.0 - float(v) for v in eigenvalues), reverse=True)
            complement = False
        else:
            d_eff = float(d_value)
            ev_sorted = sorted((float(v) for v in eigenvalues), reverse=True)
            complement = tail == "upper"

        m_val = len(ev_sorted)
        arr = (ctypes.c_double * (m_val + 1))(d_eff, *ev_sorted)
        m_c = ctypes.c_int(m_val)
        c_zero = ctypes.c_double(0.0)
        n_iter = ctypes.c_int(int(iterations))
        out = ctypes.c_double(0.0)

        self._lib.pan_(
            arr,
            ctypes.byref(m_c),
            ctypes.byref(c_zero),
            ctypes.byref(n_iter),
            ctypes.byref(out),
        )
        raw_val = float(out.value)
        prob = (1.0 - raw_val) if complement else raw_val

        # Match lmtest::dwtest validity check: outside [0, 1] or NaN triggers fallback
        if math.isnan(prob) or math.isinf(prob) or prob < 0.0 or prob > 1.0:
            native_code = 1
            status = "lmtest_out_of_unit_interval_fallback"
        else:
            native_code = 0
            status = "ok"
        log_prob = math.log(prob) if prob > 0.0 and not math.isnan(prob) else None
        return SolverEval(
            solver=solver_name,
            prob=prob,
            log_prob=log_prob,
            native_code=native_code,
            status=status,
            diagnostics={
                "iterations": iterations,
                "reflect_upper": reflect_upper,
                "raw_pan_output": raw_val,
            },
        )


def eval_helstrom(weights: Sequence[float]) -> SolverEval:
    """Evaluate exact P(sum_j w_j chi2_1 <= 0) and log P via helstrom."""
    dfs = [1.0] * len(weights)
    log_p = helstrom.chi2_sum_logcdf(0.0, weights, dfs)
    prob = math.exp(log_p)
    status = "ok" if prob > 0 else "log_only"
    return SolverEval(
        solver="helstrom",
        prob=prob,
        log_prob=log_p,
        native_code=0,
        status=status,
        diagnostics={"n_terms": len(weights)},
    )


def eval_imhof_quadpack(
    weights: Sequence[float],
    *,
    epsabs: float,
    epsrel: float,
    limit: int,
    solver_name: str,
) -> SolverEval:
    """Evaluate Imhof (1961) eq. 3.2 CDF via SciPy QUADPACK dqagi."""
    ws = np.asarray(weights, dtype=np.float64)

    def integrand(u: float) -> float:
        if u == 0.0:
            return 0.5 * float(np.sum(ws))
        wu = ws * u
        wu2 = wu * wu
        theta = 0.5 * float(np.sum(np.arctan(wu)))
        log_rho = 0.25 * float(np.sum(np.log1p(wu2)))
        if log_rho > 700.0:
            return 0.0
        return math.sin(theta) / (u * math.exp(log_rho))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", integrate.IntegrationWarning)
        out = integrate.quad(
            integrand,
            0.0,
            math.inf,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=limit,
            full_output=True,
        )

    integral_val = float(out[0])
    abserr = float(out[1])
    infodict = out[2]
    quad_msg = str(out[3]) if len(out) > 3 else ""
    prob = 0.5 - integral_val / math.pi

    if quad_msg:
        native_code = 1
        status = "quadpack_warning"
    elif math.isnan(prob) or prob < 0.0 or prob > 1.0:
        native_code = 2
        status = "out_of_unit_interval"
    else:
        native_code = 0
        status = "ok"

    log_prob = math.log(prob) if prob > 0.0 and not math.isnan(prob) else None
    return SolverEval(
        solver=solver_name,
        prob=prob,
        log_prob=log_prob,
        native_code=native_code,
        status=status,
        diagnostics={
            "epsabs": epsabs,
            "epsrel": epsrel,
            "limit": limit,
            "abserr": abserr,
            "neval": int(infodict.get("neval", 0)),
            "warnings": len(caught),
            "quadpack_message": quad_msg,
        },
    )


def eval_dw_normal_approx(
    d_value: float, dw_mean: float, dw_var: float, *, tail: str
) -> SolverEval:
    """Durbin Watson exact moment normal approximation (default fallback in lmtest::dwtest for n >= 100)."""
    sd = math.sqrt(dw_var)
    z = (float(d_value) - dw_mean) / sd
    if tail == "lower":
        log_p = float(special.log_ndtr(z))
        prob = float(special.ndtr(z))
    elif tail == "upper":
        log_p = float(special.log_ndtr(-z))
        prob = float(special.ndtr(-z))
    else:
        raise ValueError(f"Unsupported tail selector: {tail!r}")
    return SolverEval(
        solver="dw_normal_approx",
        prob=prob,
        log_prob=log_p,
        native_code=0,
        status="approx_only",
        diagnostics={"z_score": z, "dw_mean": dw_mean, "dw_sd": sd},
    )
