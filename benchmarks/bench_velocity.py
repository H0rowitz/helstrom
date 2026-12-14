"""Reproduce the observed velocity benchmark with independent Laplace inversion."""

import argparse
import csv
import ctypes as ct
import math
import statistics
import sys
import time
from collections.abc import Callable

import momentchi2
import mpmath as mp
import numpy as np

from benchmarks.build_pascalx import LIBRARY
from benchmarks.velocities import Scatter, cases
from helstrom import chi2_sum_sf

Evaluation = Callable[[], tuple[float, int]]


def reference(case: Scatter, digits: int) -> mp.mpf:
    with mp.workdps(digits):

        def transform(s):
            # For a nonnegative variable the transform of its survival function
            # is (1 - E[exp(-sX)]) / s. Each square root needs its own branch.
            return (1 - mp.fprod(1 / mp.sqrt(1 + 2 * w * s) for w in case.weights)) / s

        return mp.invertlaplace(transform, case.statistic, method="cohen")


def pascalx(case: Scatter) -> dict[str, Evaluation]:
    lib = ct.CDLL(str(LIBRARY))
    n = len(case.weights)
    weights = (ct.c_double * n)(*case.weights)
    dfs = (ct.c_int * n)(*([1] * n))
    nc = (ct.c_double * n)()
    trace = (ct.c_double * 7)()
    double_p, int_p = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)
    args = [double_p, int_p, double_p, ct.c_int, ct.c_double, ct.c_int, ct.c_double, int_p]

    def bind(name, tolerance, *, davies=False):
        fn = getattr(lib, name)
        fn.argtypes = [*args, double_p] if davies else args
        fn.restype = ct.c_double
        extra = (trace,) if davies else ()
        limit = 100000 if davies else 10000

        def evaluate():
            status = ct.c_int()
            p = fn(weights, dfs, nc, n, case.statistic, limit, tolerance, ct.byref(status), *extra)
            return p, status.value

        return evaluate

    return {
        "PascalX Davies": bind("onemin_davies", 1e-14, davies=True),
        "PascalX Ruben double": bind("onemin_ruben", 1e-14),
        "PascalX Ruben quad": bind("onemin_ruben_128b", 1e-30),
        "PascalX Ruben 100d": bind("onemin_ruben_100d", 1e-85),
    }


def measure(methods: dict[str, Evaluation], reps: int):
    for _ in range(4):
        for fn in methods.values():
            fn()
    results = {name: fn() for name, fn in methods.items()}
    times: dict[str, list[float]] = {name: [] for name in methods}
    # Rotate first position to distribute transient machine load across methods.
    order = list(methods)
    for _ in range(reps):
        for name in order:
            evaluate = methods[name]
            start = time.perf_counter_ns()
            result = evaluate()
            times[name].append((time.perf_counter_ns() - start) / 1000)
            value, status = results[name]
            same = value == result[0] or (math.isnan(value) and math.isnan(result[0]))
            if not same or status != result[1]:
                raise ArithmeticError(f"Inconsistent benchmark result for {name}")
        order.append(order.pop(0))
    for name, (value, status) in results.items():
        yield name, value, status, statistics.quantiles(times[name], n=4, method="inclusive")


def run(case: Scatter, native: bool, reps: int, writer) -> bool:
    dfs = [1] * len(case.weights)
    weights = np.asarray(case.weights)
    methods: dict[str, Evaluation] = {
        "helstrom": lambda: (chi2_sum_sf(case.statistic, case.weights, dfs), 0),
        "momentchi2 HBE": lambda: (1 - float(momentchi2.hbe(weights, case.statistic)), 0),
    }

    if native:
        methods.update(pascalx(case))
    ref = reference(case, 110)
    if not (0 < ref <= 1 and abs(reference(case, 90) / ref - 1) < 1e-20):
        raise ArithmeticError(f"Unstable reference for {case.name}")
    ok = True
    for name, p, status, quartiles in measure(methods, reps):
        valid = not status and math.isfinite(p) and 0 <= p <= 1
        error = float(abs(mp.mpf(p) / ref - 1)) if valid else math.inf
        if name == "helstrom" and error > 1e-10:
            ok = False
        writer.writerow(
            [
                case.name,
                case.observations,
                case.contributing,
                len(weights),
                case.statistic,
                mp.nstr(ref, 23),
                name,
                p,
                status,
                f"{error:.5g}" if valid else "NA",
                reps,
                *(f"{v:.2f}" for v in quartiles),
            ]
        )
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pascalx", action="store_true", help="Include the optional native build")
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("Use at least three repetitions")
    if args.pascalx and not LIBRARY.exists():
        parser.error("Run python -m benchmarks.build_pascalx first")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "n",
            "contributing",
            "terms",
            "statistic",
            "reference",
            "method",
            "result",
            "status",
            "relative_error",
            "reps",
            "q1_us",
            "median_us",
            "q3_us",
        ]
    )
    with mp.workdps(50):
        passed = [run(c, args.pascalx, args.reps, writer) for c in cases()]
    if not all(passed):
        raise SystemExit("Helstrom relative error exceeded 1e-10")


if __name__ == "__main__":
    main()
