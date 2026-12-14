"""Check the observed benchmark inputs against independent Laplace inversion."""

import hashlib

import numpy as np
import pytest
from scipy.stats import chi2

from benchmarks.velocities import DATA, cases, scatter
from helstrom import chi2_sum_sf


def test_radvel_files_match_public_snapshot() -> None:
    for name, digest in {
        "epic203771098.csv": "a4fe8d3eac9066630cf5c1e6f23336a5f8286c952941802ab6670ee480cb4390",
        "k2-131.txt": "f15ec083ca498ca944365902971b2dfb41989ce5319264807ea3e695118967e9",
    }.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest


def test_centering_removes_one_degree_per_visit() -> None:
    data = np.array([[1.1, 5, 2], [1, 1, 2], [2, 20, 2], [2.1, 14, 2], [4, 100, 2]])
    case = scatter("two pairs and one singleton", data, within=True)
    assert case.statistic == 26
    assert case.weights == pytest.approx((4, 4))
    assert chi2_sum_sf(26, case.weights, [1, 1]) == pytest.approx(chi2.sf(26 / 4, 2))


def test_observed_tails() -> None:
    # Regenerate with python -m benchmarks.bench_velocity using Cohen inversion.
    expected = {
        "K2-24 HIRES full": (31, 1.2914379361714535e-63),
        "K2-24 HIRES visits": (7, 0.0038269060457869137),
        "K2-131 HARPS-N full": (38, 8.634926293815474e-20),
        "K2-131 HARPS-N visits": (31, 0.5027628256296717),
        "K2-131 PFS full": (30, 3.4228505601487343e-58),
        "K2-131 PFS visits": (25, 4.3971088428883974e-8),
    }
    for case in cases():
        terms, ref = expected.pop(case.name)
        assert len(case.weights) == terms
        assert min(case.weights) > 0
        actual = chi2_sum_sf(case.statistic, case.weights, [1] * terms)
        assert actual == pytest.approx(ref, abs=0, rel=1e-10)
    assert not expected


def test_unequal_uncertainties_match_projected_covariance() -> None:
    data = np.array([[0, 5, 1], [1, 1, 4], [2, 20, 2], [3, 14, 3]])
    case = scatter("unequal errors", data, within=False)
    center = np.eye(4) - np.ones((4, 4)) / 4
    covariance = center @ np.diag(data[:, 2] ** 2) @ center
    assert case.weights == pytest.approx(np.linalg.eigvalsh(covariance)[1:])


@pytest.mark.parametrize(
    "data", [[], [[0, 3, 1], [1, 5, 1]], [[0, 3, 0], [0, 5, 2]], [[0, float("nan"), 2], [0, 4, 1]]]
)
def test_invalid_or_uninformative_visits(data) -> None:
    with pytest.raises(ValueError):
        scatter("invalid", np.asarray(data), within=True)
