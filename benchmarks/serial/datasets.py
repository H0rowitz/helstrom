"""Published time series loaders, OLS fits, and Durbin Watson eigenvalue reduction."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.serial.setup_external import dataset_path

# Certified values published directly inside NIST StRD Longley.dat
LONGLEY_NIST_CERTIFIED_BETA: tuple[float, ...] = (
    -3482258.63459582,
    15.0618722713733,
    -0.0358191792925910,
    -2.02022980381683,
    -1.03322686717359,
    -0.0511041056535807,
    1829.15146461355,
)
LONGLEY_NIST_CERTIFIED_RESIDUAL_SD = 304.854073561965
LONGLEY_NIST_CERTIFIED_RSS = 836424.055505915
LONGLEY_NIST_CERTIFIED_R2 = 0.995479004577296


@dataclass(frozen=True)
class SerialCase:
    """One fixed design OLS regression reduced to Durbin Watson eigenvalues."""

    case_id: str
    dataset_key: str
    title: str
    formula: str
    n: int
    k: int
    m: int
    d_obs: float
    eigenvalues: tuple[float, ...]
    dw_mean: float
    dw_var: float
    rss: float
    r_squared: float
    beta: tuple[float, ...]
    setup_us: float


@dataclass(frozen=True)
class TailSweepPoint:
    """A fixed threshold evaluation on a real published design matrix."""

    point_id: str
    case_id: str
    d_value: float
    tail: str  # "lower" for P(D <= d), "upper" for P(D >= d)
    is_observed: bool
    note: str


def build_first_difference_matrix(n: int) -> np.ndarray:
    """Construct the symmetric n by n Durbin Watson first difference matrix A."""
    diag = np.full(n, 2.0, dtype=np.float64)
    diag[0] = 1.0
    diag[-1] = 1.0
    off = np.full(n - 1, -1.0, dtype=np.float64)
    return np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)


def reduce_durbin_watson(
    y: np.ndarray,
    x_mat: np.ndarray,
) -> tuple[float, tuple[float, ...], float, float, float, float, tuple[float, ...], float]:
    """Fit OLS via QR and reduce the conditional Durbin Watson null to m eigenvalues.

    Under H0: y = X beta + u with fixed full rank X (n by k) and u ~ N(0, sigma^2 I_n),
    let U (n by m, m = n - k) be an orthonormal basis for the orthogonal complement of
    col(X). Then D = (e^T A e) / (e^T e) has the exact law of
    (sum_j lambda_j Z_j^2) / (sum_j Z_j^2), where lambda_1 <= ... <= lambda_m are the
    eigenvalues of the symmetric m by m matrix U^T A U.
    """
    t0 = time.perf_counter_ns()
    n, k = x_mat.shape
    if n <= k or k < 1:
        raise ValueError(f"Invalid design shape ({n}, {k}): need n > k >= 1")

    q_full, r_full = np.linalg.qr(x_mat, mode="complete")
    q1 = q_full[:, :k]
    u_perp = q_full[:, k:]
    r1 = r_full[:k, :k]

    # Solve R1 beta = Q1^T y via triangular solve (accurate even for ill conditioned Longley)
    qty = q1.T @ y
    beta = np.linalg.solve(r1, qty)
    resid = y - x_mat @ beta

    rss = float(np.dot(resid, resid))
    diff_resid = np.diff(resid)
    d_obs = float(np.dot(diff_resid, diff_resid) / rss)

    y_centered = y - float(np.mean(y))
    tss = float(np.dot(y_centered, y_centered))
    r_squared = 1.0 - rss / tss if tss > 0.0 else float("nan")

    # Form U^T A U directly using first differences of columns of U (avoids dense n by n A)
    du = np.diff(u_perp, axis=0)
    gram = du.T @ du
    gram = 0.5 * (gram + gram.T)
    eigvals = np.linalg.eigvalsh(gram)
    eigvals = np.clip(eigvals, 0.0, 4.0)

    m = n - k
    p_trace = float(np.sum(eigvals))
    q_trace = float(np.dot(eigvals, eigvals))
    dw_mean = p_trace / m
    dw_var = 2.0 * (q_trace - p_trace * dw_mean) / (m * (m + 2.0))

    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
    return (
        d_obs,
        tuple(float(v) for v in eigvals),
        dw_mean,
        dw_var,
        rss,
        r_squared,
        tuple(float(b) for b in beta),
        elapsed_us,
    )


def signed_chi2_weights(
    eigenvalues: tuple[float, ...], d_value: float, tail: str = "lower"
) -> list[float]:
    """Return signed chi squared weights w_j for P(D <= d) or P(D >= d).

    For tail == "lower": P(D <= d) = P(sum_j (lambda_j - d) chi2_1 <= 0).
    For tail == "upper": P(D >= d) = P(sum_j (d - lambda_j) chi2_1 <= 0).
    """
    if tail == "lower":
        return [lam - d_value for lam in eigenvalues]
    if tail == "upper":
        return [d_value - lam for lam in eigenvalues]
    raise ValueError(f"Unsupported tail selector: {tail!r}")


def _load_longley_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    in_data = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Data:") and "x1" in line and "x6" in line:
            in_data = True
            continue
        if in_data:
            stripped = line.strip()
            if stripped:
                rows.append([float(tok) for tok in stripped.split()])
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (16, 7):
        raise ValueError(f"Unexpected Longley data shape {arr.shape}")
    y = arr[:, 0]
    x_mat = np.column_stack([np.ones(len(y), dtype=np.float64), arr[:, 1:]])
    return y, x_mat


def _load_freeny_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    y = np.asarray([float(r["y"]) for r in rows], dtype=np.float64)
    # Exclude lag.quarterly.revenue so regressors remain fixed exogenous variables
    x_mat = np.column_stack(
        [
            np.ones(len(y), dtype=np.float64),
            [float(r["price.index"]) for r in rows],
            [float(r["income.level"]) for r in rows],
            [float(r["market.potential"]) for r in rows],
        ]
    )
    return y, x_mat


def _load_seatbelts_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    n = len(rows)
    y = np.asarray([math.log(float(r["DriversKilled"])) for r in rows], dtype=np.float64)
    lkms = np.asarray([math.log(float(r["kms"])) for r in rows], dtype=np.float64)
    lpet = np.asarray([math.log(float(r["PetrolPrice"])) for r in rows], dtype=np.float64)
    law = np.asarray([float(r["law"]) for r in rows], dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    x_static = np.column_stack([ones, lkms, lpet, law])
    seasonal = np.column_stack(
        [(np.arange(n) % 12 == month).astype(np.float64) for month in range(1, 12)]
    )
    x_seasonal = np.column_stack([ones, lkms, lpet, law, seasonal])
    return y, x_static, x_seasonal


def _load_macrodata_raw(
    path: Path,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rcons = np.asarray([math.log(float(r["realcons"])) for r in rows], dtype=np.float64)
    rdpi = np.asarray([math.log(float(r["realdpi"])) for r in rows], dtype=np.float64)
    rgdp = np.asarray([math.log(float(r["realgdp"])) for r in rows], dtype=np.float64)
    tbil = np.asarray([float(r["tbilrate"]) for r in rows], dtype=np.float64)
    unemp = np.asarray([float(r["unemp"]) for r in rows], dtype=np.float64)

    n = len(rows)
    x_levels = np.column_stack([np.ones(n, dtype=np.float64), rdpi, tbil, unemp])

    nd = n - 1
    y_cdiff = np.diff(rcons)
    x_cdiff = np.column_stack(
        [np.ones(nd, dtype=np.float64), np.diff(rdpi), np.diff(tbil), np.diff(unemp)]
    )

    y_okun = np.diff(unemp)
    x_okun = np.column_stack([np.ones(nd, dtype=np.float64), np.diff(rgdp)])
    return (y_cdiff, x_cdiff), (y_okun, x_okun), (rcons, x_levels)


def _make_case(
    case_id: str, dataset_key: str, title: str, formula: str, y: np.ndarray, x_mat: np.ndarray
) -> SerialCase:
    d_obs, eigvals, dw_mean, dw_var, rss, r2, beta, setup_us = reduce_durbin_watson(y, x_mat)
    n, k = x_mat.shape
    return SerialCase(
        case_id=case_id,
        dataset_key=dataset_key,
        title=title,
        formula=formula,
        n=n,
        k=k,
        m=n - k,
        d_obs=d_obs,
        eigenvalues=eigvals,
        dw_mean=dw_mean,
        dw_var=dw_var,
        rss=rss,
        r_squared=r2,
        beta=beta,
        setup_us=setup_us,
    )


def load_observed_cases() -> list[SerialCase]:
    """Load all 7 observed OLS regressions from the 4 verified published datasets."""
    y_l, x_l = _load_longley_raw(dataset_path("longley"))
    y_f, x_f = _load_freeny_raw(dataset_path("freeny"))
    y_s, x_s_static, x_s_seas = _load_seatbelts_raw(dataset_path("seatbelts"))
    (y_md, x_md), (y_ok, x_ok), (y_ml, x_ml) = _load_macrodata_raw(dataset_path("macrodata"))

    return [
        _make_case(
            case_id="longley_nist",
            dataset_key="longley",
            title="NIST Longley (1967) employment",
            formula="y ~ 1 + x1 + x2 + x3 + x4 + x5 + x6",
            y=y_l,
            x_mat=x_l,
        ),
        _make_case(
            case_id="freeny_static",
            dataset_key="freeny",
            title="Freeny (1977) revenue static",
            formula="y ~ 1 + price.index + income.level + market.potential",
            y=y_f,
            x_mat=x_f,
        ),
        _make_case(
            case_id="seatbelts_seasonal",
            dataset_key="seatbelts",
            title="Harvey Durbin (1986) Seatbelts seasonal",
            formula="log(DriversKilled) ~ 1 + log(kms) + log(PetrolPrice) + law + month_dummies",
            y=y_s,
            x_mat=x_s_seas,
        ),
        _make_case(
            case_id="seatbelts_static",
            dataset_key="seatbelts",
            title="Harvey Durbin (1986) Seatbelts static",
            formula="log(DriversKilled) ~ 1 + log(kms) + log(PetrolPrice) + law",
            y=y_s,
            x_mat=x_s_static,
        ),
        _make_case(
            case_id="macrodata_cons_diff",
            dataset_key="macrodata",
            title="US Macrodata consumption growth",
            formula="diff(log(realcons)) ~ 1 + diff(log(realdpi)) + diff(tbilrate) + diff(unemp)",
            y=y_md,
            x_mat=x_md,
        ),
        _make_case(
            case_id="macrodata_okun_diff",
            dataset_key="macrodata",
            title="US Macrodata Okun differences",
            formula="diff(unemp) ~ 1 + diff(log(realgdp))",
            y=y_ok,
            x_mat=x_ok,
        ),
        _make_case(
            case_id="macrodata_cons_levels",
            dataset_key="macrodata",
            title="US Macrodata consumption levels",
            formula="log(realcons) ~ 1 + log(realdpi) + tbilrate + unemp",
            y=y_ml,
            x_mat=x_ml,
        ),
    ]


def fixed_design_tail_sweep() -> list[TailSweepPoint]:
    """Fixed decimal thresholds inside (lambda_1, lambda_m) on real Longley and Freeny designs.

    Every threshold is a fixed decimal chosen strictly from the eigenvalue support without
    using helstrom to derive any quantile or cutoff.
    """
    return [
        # Longley (m = 9, eigenvalue support [0.938146, 3.818432])
        TailSweepPoint(
            "longley_d_095",
            "longley_nist",
            0.95,
            "lower",
            False,
            "Extreme lower tail near lambda_1",
        ),
        TailSweepPoint("longley_d_100", "longley_nist", 1.00, "lower", False, "Deep lower tail"),
        TailSweepPoint(
            "longley_d_120", "longley_nist", 1.20, "lower", False, "Moderate lower tail"
        ),
        TailSweepPoint("longley_d_180", "longley_nist", 1.80, "lower", False, "Mild lower tail"),
        TailSweepPoint(
            "longley_d_350", "longley_nist", 3.50, "upper", False, "Moderate upper tail"
        ),
        TailSweepPoint(
            "longley_d_375", "longley_nist", 3.75, "upper", False, "Deep upper tail near lambda_m"
        ),
        TailSweepPoint(
            "longley_d_380",
            "longley_nist",
            3.80,
            "upper",
            False,
            "Extreme upper tail near lambda_m",
        ),
        # Freeny (m = 35, eigenvalue support [0.070703, 3.989943])
        TailSweepPoint(
            "freeny_d_025", "freeny_static", 0.25, "lower", False, "Ultra deep lower tail"
        ),
        TailSweepPoint("freeny_d_050", "freeny_static", 0.50, "lower", False, "Deep lower tail"),
        TailSweepPoint(
            "freeny_d_090", "freeny_static", 0.90, "lower", False, "Moderate deep lower tail"
        ),
        TailSweepPoint(
            "freeny_d_130", "freeny_static", 1.30, "lower", False, "Moderate lower tail"
        ),
        TailSweepPoint(
            "freeny_d_300", "freeny_static", 3.00, "upper", False, "Moderate upper tail"
        ),
        TailSweepPoint("freeny_d_350", "freeny_static", 3.50, "upper", False, "Deep upper tail"),
        TailSweepPoint(
            "freeny_d_375", "freeny_static", 3.75, "upper", False, "Ultra deep upper tail"
        ),
    ]
