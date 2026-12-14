"""The recorded comparisons must use the observed inputs and current solver."""

import csv
import math
from pathlib import Path

import pytest

from benchmarks.bench_published import check_plants, check_rates
from benchmarks.velocities import cases
from helstrom import chi2_sum_sf

RESULTS = Path(__file__).parents[1] / "benchmarks" / "results"


def test_published_statistics_against_scipy() -> None:
    check_plants()
    check_rates()


def test_recorded_velocity_comparison() -> None:
    with (RESULTS / "velocity.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for case in cases():
        sample = [r for r in rows if r["case"] == case.name]
        assert len(sample) == 6
        assert {r["method"] for r in sample} == {
            "helstrom",
            "PascalX Ruben 100d",
            "PascalX Ruben double",
            "PascalX Ruben quad",
            "PascalX Davies",
            "momentchi2 HBE",
        }
        assert len({r["reference"] for r in sample}) == 1
        for row in sample:
            assert float(row["statistic"]) == pytest.approx(case.statistic, rel=1e-12)
            assert int(row["contributing"]) == case.contributing
            assert int(row["terms"]) == len(case.weights)
            assert 0 < float(row["q1_us"]) <= float(row["median_us"]) <= float(row["q3_us"])
            if row["method"] == "helstrom":
                actual = chi2_sum_sf(case.statistic, case.weights, [1] * len(case.weights))
                assert math.isclose(actual, float(row["reference"]), rel_tol=1e-10)
                assert math.isclose(actual, float(row["result"]), rel_tol=1e-10)
