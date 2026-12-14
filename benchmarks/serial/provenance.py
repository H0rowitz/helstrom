"""Pinned provenance manifest for external solvers and published time series datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_ROOT = REPO_ROOT / "build" / "serial"
DOWNLOADS_DIR = BUILD_ROOT / "downloads"
SRC_DIR = BUILD_ROOT / "src"
LIB_DIR = BUILD_ROOT / "lib"
DATA_DIR = BUILD_ROOT / "data"


@dataclass(frozen=True)
class ExternalArtifact:
    """Immutable download specification with pinned SHA256 checksum and citation metadata."""

    key: str
    kind: str  # "solver" or "dataset"
    filename: str
    url: str
    sha256: str
    license: str
    citation: str
    notes: str


EXTERNAL_SOLVERS: dict[str, ExternalArtifact] = {
    "chi2comb": ExternalArtifact(
        key="chi2comb",
        kind="solver",
        filename="chi2comb-0.0.3.tar.gz",
        url="https://github.com/limix/chi2comb/archive/refs/tags/0.0.3.tar.gz",
        sha256="a727f68e6da9e6ca10226f0a9ce3efc70c09c806170e98cdb8578edf7d083135",
        license="MIT",
        citation=(
            "Davies, R. B. (1980). Algorithm AS 155: The distribution of a linear combination of "
            "chi squared random variables. Applied Statistics, 29(3), 323 to 333. "
            "C implementation: Horta, D. (2018), limix/chi2comb v0.0.3."
        ),
        notes=(
            "Standalone C99 library implementing Davies Algorithm AS 155, compiled locally into "
            "build/serial/lib with no source modification."
        ),
    ),
    "lmtest_pan": ExternalArtifact(
        key="lmtest_pan",
        kind="solver",
        filename="lmtest_0.9-40.tar.gz",
        url="https://cran.r-project.org/src/contrib/lmtest_0.9-40.tar.gz",
        sha256="64400d4d6cc635316531042971f1783539686e9015c76f5741c07304fa14d997",
        license="GPL 2 or GPL 3",
        citation=(
            "Farebrother, R. W. (1980, 1984). Algorithm AS 153 / AS R52: Pan's procedure for the "
            "tail probabilities of the Durbin Watson statistic. Applied Statistics, 29(2) and 33(3). "
            "Upstream source: CRAN lmtest v0.9-40 (Zeileis and Hothorn, src/pan.f)."
        ),
        notes=(
            "Unmodified Fortran 77 subroutine pan.f extracted from CRAN lmtest 0.9-40 and compiled "
            "locally with gfortran into build/serial/lib; never vendored into git."
        ),
    ),
}

EXTERNAL_DATASETS: dict[str, ExternalArtifact] = {
    "longley": ExternalArtifact(
        key="longley",
        kind="dataset",
        filename="Longley.dat",
        url="https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Longley.dat",
        sha256="fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea",
        license="Public Domain (US Government NIST StRD)",
        citation=(
            "Longley, J. W. (1967). An Appraisal of Least Squares Programs for the Electronic "
            "Computer from the Point of View of the User. Journal of the American Statistical "
            "Association, 62(319), 819 to 841. Certified reference file from NIST StRD."
        ),
        notes="Annual US macroeconomic employment regression, 1947 to 1962 (n = 16, k = 7).",
    ),
    "freeny": ExternalArtifact(
        key="freeny",
        kind="dataset",
        filename="freeny.csv",
        url=(
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
            "cc03c29690889dbe83089f5206e2422db8c3f71f/csv/datasets/freeny.csv"
        ),
        sha256="e630eb1e47206f83b07e6bae2c3f512fb0ff30563bc3ec394acb97b38ceddb6d",
        license="GPL 2 or GPL 3 (R datasets mirror at Rdatasets)",
        citation=(
            "Freeny, A. E. (1977). A Portable Linear Regression Package with Test Programs. "
            "Bell Laboratories memorandum; distributed in R datasets::freeny."
        ),
        notes=(
            "Quarterly revenue series, 1962Q2 to 1971Q4 (n = 39). Benchmark uses static exogenous "
            "specification excluding lagged revenue so the fixed design Durbin Watson null applies."
        ),
    ),
    "seatbelts": ExternalArtifact(
        key="seatbelts",
        kind="dataset",
        filename="Seatbelts.csv",
        url=(
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
            "cc03c29690889dbe83089f5206e2422db8c3f71f/csv/datasets/Seatbelts.csv"
        ),
        sha256="61f8faf2aba26fc848054e34e1abedbb292e01aa535cb2d3a9ecce8570b52567",
        license="GPL 2 or GPL 3 (R datasets mirror at Rdatasets)",
        citation=(
            "Harvey, A. C., and Durbin, J. (1986). The effects of seat belt legislation on British "
            "road casualties: A case study in structural time series modelling. Journal of the Royal "
            "Statistical Society Series A, 149(3), 187 to 227."
        ),
        notes="Monthly UK driver fatalities and exposure covariates, Jan 1969 to Dec 1984 (n = 192).",
    ),
    "macrodata": ExternalArtifact(
        key="macrodata",
        kind="dataset",
        filename="macrodata.csv",
        url=(
            "https://raw.githubusercontent.com/statsmodels/statsmodels/"
            "64d50197fbdde6d093552bd6450ad1af024e3099/statsmodels/datasets/macrodata/macrodata.csv"
        ),
        sha256="d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708",
        license="BSD 3 Clause (statsmodels; underlying US BEA, BLS, and FRED public data)",
        citation=(
            "Seabold, S., and Perktold, J. (2010). statsmodels: Econometric and statistical "
            "modeling with Python. Quarterly US Macroeconomic Data, 1959Q1 to 2009Q3."
        ),
        notes="Quarterly US macroeconomic series, 1959Q1 to 2009Q3 (n = 203 levels, n = 202 first differences).",
    ),
}


def all_artifacts() -> list[ExternalArtifact]:
    """Return every external artifact in deterministic order."""
    return [*EXTERNAL_SOLVERS.values(), *EXTERNAL_DATASETS.values()]
