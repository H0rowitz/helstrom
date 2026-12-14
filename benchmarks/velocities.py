"""Observed radial velocity scatter and its null distribution."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")


@dataclass(frozen=True)
class Scatter:
    name: str
    observations: int
    contributing: int
    statistic: float
    weights: tuple[float, ...]


def scatter(name: str, measurements: np.ndarray, *, within: bool) -> Scatter:
    if measurements.ndim != 2 or measurements.shape[1] != 3 or len(measurements) < 2:
        raise ValueError("Expected at least two rows of time, velocity and uncertainty")
    if not np.isfinite(measurements).all() or np.any(measurements[:, 2] <= 0):
        raise ValueError("Measurements must be finite and uncertainties positive")
    times, velocities, errors = measurements[measurements[:, 0].argsort()].T
    boundaries = np.flatnonzero(np.diff(times) > 0.5) + 1 if within else []
    statistic = 0.0
    weights = []
    contributing = 0
    for group in np.split(np.arange(len(times)), boundaries):
        if len(group) < 2:
            continue
        contributing += len(group)
        values, sigma = velocities[group], errors[group]
        statistic += float(np.sum((values - values.mean()) ** 2))
        # Centering removes one degree of freedom per group, even for a singleton.
        quadratic_form = np.diag(sigma**2) - np.outer(sigma, sigma) / len(group)
        weights.extend(map(float, np.linalg.eigvalsh(quadratic_form)[1:]))
    if not weights or min(weights) <= 0:
        raise ValueError("No usable residual spectrum")
    return Scatter(name, len(times), contributing, statistic, tuple(weights))


def cases() -> Iterator[Scatter]:
    hires = np.loadtxt(DATA / "epic203771098.csv", delimiter=",", skiprows=1, usecols=(2, 3, 1))
    other = np.loadtxt(DATA / "k2-131.txt", skiprows=1, dtype=str)
    for name, measurements in [
        ("K2-24 HIRES", hires),
        ("K2-131 HARPS-N", other[other[:, 3] == "harps-n", :3].astype(float)),
        ("K2-131 PFS", other[other[:, 3] == "pfs", :3].astype(float)),
    ]:
        yield scatter(f"{name} full", measurements, within=False)
        yield scatter(f"{name} visits", measurements, within=True)
