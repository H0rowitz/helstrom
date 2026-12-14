"""Reproducible runner for the Durbin Watson serial correlation benchmark suite."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mpmath
import numpy
import scipy

import helstrom
from benchmarks.serial.datasets import (
    SerialCase,
    fixed_design_tail_sweep,
    load_observed_cases,
    signed_chi2_weights,
)
from benchmarks.serial.provenance import EXTERNAL_DATASETS, EXTERNAL_SOLVERS
from benchmarks.serial.reference import ReferenceResult, compute_reference
from benchmarks.serial.setup_external import ensure_external_assets, pan_lib_path
from benchmarks.serial.solvers import (
    Chi2CombLibrary,
    PanLibrary,
    SolverEval,
    TimingStats,
    benchmark_callable,
    eval_dw_normal_approx,
    eval_helstrom,
    eval_imhof_quadpack,
)

DEFAULT_JSON_PATH = Path(__file__).resolve().parent / "results.json"


def _compiler_version(binary: str | None) -> str | None:
    if binary is None:
        return None
    try:
        out = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out else binary
    except Exception:
        return binary


def _classify_outcome(ev: SolverEval, ref: ReferenceResult) -> str:
    """Classify practical accuracy and failure behavior against the high precision reference."""
    if ev.solver == "dw_normal_approx":
        return "approx_only"
    if math.isnan(ev.prob) or math.isinf(ev.prob):
        return "nan_or_inf"
    if ev.prob < 0.0:
        return "negative_prob"
    if ev.prob > 1.0:
        return "gt_one"
    if ev.native_code != 0:
        return f"native_code_{ev.native_code}_{ev.status}"
    if ev.prob == 0.0 and ref.prob > 0.0:
        if ev.log_prob is not None and math.isfinite(ev.log_prob):
            return "ok_log_only"
        return "zero_probability"
    rel_err = abs(ev.prob - ref.prob) / ref.prob if ref.prob > 0.0 else 0.0
    if rel_err > 0.5:
        return "severe_rel_error"
    if rel_err > 1e-2:
        return "moderate_rel_error"
    return "ok"


def _error_metrics(ev: SolverEval, ref: ReferenceResult) -> dict[str, float | None]:
    if math.isnan(ev.prob) or math.isinf(ev.prob):
        return {"abs_err": None, "rel_err": None, "log_abs_err": None}
    # Avoid rounding the high precision reference to the same float as the solver.
    with mpmath.workdps(40):
        target = mpmath.mpf(ref.prob_str)
        abs_err = abs(mpmath.mpf(ev.prob) - target)
        log_err = None
        if ev.log_prob is not None and math.isfinite(ev.log_prob) and target > 0:
            log_err = float(abs(mpmath.mpf(ev.log_prob) - mpmath.mpf(ref.log_prob_str)))
        return {
            "abs_err": float(abs_err),
            "rel_err": float(abs_err / target) if target > 0 else None,
            "log_abs_err": log_err,
        }


def validate(row: dict[str, Any]) -> None:
    if not row["reference"]["cross_check_rel_diff"] <= 1e-18:
        raise ArithmeticError(f"Unstable reference for {row['point_id']}")
    error = row["solvers"]["helstrom"]["rel_err"]
    if error is None or not error <= 1e-10:
        raise ArithmeticError(f"Helstrom failed {row['point_id']} with relative error {error}")


def _evaluate_point(
    *,
    point_id: str,
    case: SerialCase,
    d_value: float,
    tail: str,
    is_observed: bool,
    note: str,
    chi2comb: Chi2CombLibrary,
    pan: PanLibrary | None,
    timing_samples: int,
    timing_warmup: int,
) -> dict[str, Any]:
    weights = signed_chi2_weights(case.eigenvalues, d_value, tail=tail)
    ref = compute_reference(
        weights,
        dps=50,
        verify_dps=70,
        also_imhof=(case.m <= 40),
    )

    solver_calls: list[tuple[str, Any]] = [
        ("helstrom", lambda: eval_helstrom(weights)),
        (
            "chi2comb_default",
            lambda: chi2comb.cdf_at_zero(
                weights, lim=10000, abstol=1e-4, solver_name="chi2comb_default"
            ),
        ),
        (
            "chi2comb_tight",
            lambda: chi2comb.cdf_at_zero(
                weights, lim=100000, abstol=1e-12, solver_name="chi2comb_tight"
            ),
        ),
        (
            "imhof_default",
            lambda: eval_imhof_quadpack(
                weights, epsabs=1e-6, epsrel=1e-6, limit=10000, solver_name="imhof_default"
            ),
        ),
        (
            "imhof_tight",
            lambda: eval_imhof_quadpack(
                weights, epsabs=1e-13, epsrel=1e-13, limit=10000, solver_name="imhof_tight"
            ),
        ),
        (
            "dw_normal_approx",
            lambda: eval_dw_normal_approx(d_value, case.dw_mean, case.dw_var, tail=tail),
        ),
    ]

    if pan is not None:
        solver_calls.insert(
            3,
            (
                "pan_default",
                lambda: pan.eval_tail(
                    d_value,
                    case.eigenvalues,
                    tail=tail,
                    iterations=15,
                    reflect_upper=False,
                    solver_name="pan_default",
                ),
            ),
        )
        solver_calls.insert(
            4,
            (
                "pan_iter50_reflected",
                lambda: pan.eval_tail(
                    d_value,
                    case.eigenvalues,
                    tail=tail,
                    iterations=50,
                    reflect_upper=True,
                    solver_name="pan_iter50_reflected",
                ),
            ),
        )

    solver_records: dict[str, dict[str, Any]] = {}
    for name, fn in solver_calls:
        ev: SolverEval = fn()
        timing: TimingStats = benchmark_callable(
            fn,
            samples=timing_samples,
            warmup=timing_warmup,
            min_batch_us=1500.0,
            max_inner=400,
        )
        errs = _error_metrics(ev, ref)
        outcome = _classify_outcome(ev, ref)
        solver_records[name] = {
            "prob": ev.prob,
            "log_prob": ev.log_prob,
            "native_code": ev.native_code,
            "status": ev.status,
            "outcome": outcome,
            "abs_err": errs["abs_err"],
            "rel_err": errs["rel_err"],
            "log_abs_err": errs["log_abs_err"],
            "diagnostics": ev.diagnostics,
            "timing": asdict(timing),
        }

    return {
        "point_id": point_id,
        "case_id": case.case_id,
        "title": case.title,
        "formula": case.formula,
        "n": case.n,
        "k": case.k,
        "m": case.m,
        "d_value": d_value,
        "tail": tail,
        "is_observed": is_observed,
        "note": note,
        "eig_min": case.eigenvalues[0],
        "eig_max": case.eigenvalues[-1],
        "dw_mean": case.dw_mean,
        "dw_sd": math.sqrt(case.dw_var),
        "setup_us": case.setup_us,
        "reference": asdict(ref),
        "solvers": solver_records,
    }


def _fmt_err(rec: dict[str, Any]) -> str:
    outcome = rec["outcome"]
    rel = rec["rel_err"]
    if outcome == "negative_prob":
        return f"NEG({rec['prob']:.2e})"
    if outcome == "gt_one":
        return f">1({rec['prob']:.2e})"
    if outcome == "zero_probability":
        return "ZERO(code=0)"
    if outcome.startswith("native_code_"):
        return f"ERR({rec['native_code']})"
    if rel is None:
        return "NA"
    return f"{rel:.2e}"


def _print_summary(panel_name: str, rows: list[dict[str, Any]]) -> None:
    print()
    print("=" * 116)
    print(panel_name)
    print("=" * 116)
    header = (
        f"{'Point':<24} | {'m':>3} | {'d':>8} | {'Ref p':>11} | "
        f"{'helstrom':>11} | {'chi2comb(d)':>12} | {'chi2comb(t)':>12} | "
        f"{'pan(15)':>12} | {'imhof(t)':>12}"
    )
    print(header)
    print("-" * 116)
    for row in rows:
        sols = row["solvers"]
        pan_s = _fmt_err(sols["pan_default"]) if "pan_default" in sols else "skipped"
        print(
            f"{row['point_id']:<24} | {row['m']:>3} | {row['d_value']:>8.4f} | "
            f"{row['reference']['prob']:>11.3e} | "
            f"{_fmt_err(sols['helstrom']):>11} | "
            f"{_fmt_err(sols['chi2comb_default']):>12} | "
            f"{_fmt_err(sols['chi2comb_tight']):>12} | "
            f"{pan_s:>12} | "
            f"{_fmt_err(sols['imhof_tight']):>12}"
        )


def _print_timings(rows: list[dict[str, Any]]) -> None:
    print()
    print("=" * 116)
    print("PANEL A MEDIAN LATENCY IN MICROSECONDS (WITH MEDIAN INTERVALS)")
    print("=" * 116)
    cols = [
        "helstrom",
        "chi2comb_default",
        "chi2comb_tight",
        "pan_default",
        "imhof_default",
        "imhof_tight",
    ]
    print(f"{'Case':<24} | {'m':>3} | " + " | ".join(f"{c:>18}" for c in cols))
    print("-" * 116)
    for row in rows:
        sols = row["solvers"]
        parts: list[str] = []
        for col in cols:
            if col not in sols:
                parts.append(f"{'skipped':>18}")
                continue
            t = sols[col]["timing"]
            parts.append(f"{t['median_us']:6.1f} [{t['ci_lo_us']:5.1f},{t['ci_hi_us']:5.1f}]")
        print(f"{row['point_id']:<24} | {row['m']:>3} | " + " | ".join(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Durbin Watson serial benchmark.")
    parser.add_argument(
        "--skip-setup", action="store_true", help="Assume build/serial assets are ready."
    )
    parser.add_argument(
        "--samples", type=int, default=31, help="Timing samples per solver per point."
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing.")
    parser.add_argument(
        "--json-out", type=Path, default=DEFAULT_JSON_PATH, help="Output JSON path."
    )
    args = parser.parse_args(argv)

    if args.samples < 6 or args.warmup < 0:
        parser.error("Use at least six samples and nonnegative warmup")
    t_start = time.perf_counter()
    if not args.skip_setup:
        setup = ensure_external_assets(force_rebuild=False)
        c2_cc = _compiler_version(setup.chi2comb_compiler)
        pan_fc = _compiler_version(setup.pan_compiler)
    else:
        c2_cc = None
        pan_fc = None

    chi2comb = Chi2CombLibrary()
    pan = PanLibrary() if pan_lib_path().exists() else None

    cases = load_observed_cases()
    case_map = {c.case_id: c for c in cases}

    panel_a: list[dict[str, Any]] = []
    for case in cases:
        t_pt = time.perf_counter()
        print(f"[Panel A] {case.case_id} (m={case.m}, d={case.d_obs:.6f})...", end=" ", flush=True)
        rec = _evaluate_point(
            point_id=case.case_id,
            case=case,
            d_value=case.d_obs,
            tail="lower",
            is_observed=True,
            note="Observed OLS Durbin Watson statistic P(D <= d_obs)",
            chi2comb=chi2comb,
            pan=pan,
            timing_samples=args.samples,
            timing_warmup=args.warmup,
        )
        print(
            f"done in {time.perf_counter() - t_pt:.2f}s (ref p={rec['reference']['prob']:.3e})",
            flush=True,
        )
        panel_a.append(rec)

    panel_b: list[dict[str, Any]] = []
    for pt in fixed_design_tail_sweep():
        case = case_map[pt.case_id]
        t_pt = time.perf_counter()
        print(
            f"[Panel B] {pt.point_id} (m={case.m}, d={pt.d_value:.2f}, {pt.tail})...",
            end=" ",
            flush=True,
        )
        rec = _evaluate_point(
            point_id=pt.point_id,
            case=case,
            d_value=pt.d_value,
            tail=pt.tail,
            is_observed=pt.is_observed,
            note=pt.note,
            chi2comb=chi2comb,
            pan=pan,
            timing_samples=args.samples,
            timing_warmup=args.warmup,
        )
        print(
            f"done in {time.perf_counter() - t_pt:.2f}s (ref p={rec['reference']['prob']:.3e})",
            flush=True,
        )
        panel_b.append(rec)

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_runtime_s": time.perf_counter() - t_start,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version.splitlines()[0],
            "helstrom": helstrom.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
            "chi2comb_compiler": c2_cc,
            "pan_compiler": pan_fc,
            "timing_samples": args.samples,
            "timing_warmup": args.warmup,
        },
        "provenance": {
            "solvers": {k: asdict(v) for k, v in EXTERNAL_SOLVERS.items()},
            "datasets": {k: asdict(v) for k, v in EXTERNAL_DATASETS.items()},
        },
        "panel_a_observed": panel_a,
        "panel_b_tail_sweep": panel_b,
    }

    for row in panel_a + panel_b:
        validate(row)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _print_summary(
        "PANEL A: REAL PUBLISHED TIME SERIES OBSERVED DURBIN WATSON P(D <= d_obs)", panel_a
    )
    _print_summary("PANEL B: FIXED DECIMAL TAIL SWEEP ON REAL LONGLEY AND FREENY DESIGNS", panel_b)
    _print_timings(panel_a)
    print(
        f"\nSaved full machine readable results to {args.json_out} ({payload['total_runtime_s']:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
