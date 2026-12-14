"""Download, SHA256 verify, and locally compile external solvers and datasets into build/serial."""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from benchmarks.serial.provenance import (
    DATA_DIR,
    DOWNLOADS_DIR,
    EXTERNAL_DATASETS,
    EXTERNAL_SOLVERS,
    LIB_DIR,
    SRC_DIR,
    ExternalArtifact,
)


def shared_lib_suffix() -> str:
    """Return platform shared library extension."""
    system = platform.system()
    if system == "Darwin":
        return ".dylib"
    if system == "Windows":
        return ".dll"
    return ".so"


def chi2comb_lib_path() -> Path:
    return LIB_DIR / f"libchi2comb{shared_lib_suffix()}"


def pan_lib_path() -> Path:
    return LIB_DIR / f"libpan{shared_lib_suffix()}"


def dataset_path(key: str) -> Path:
    return DATA_DIR / EXTERNAL_DATASETS[key].filename


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_verify(artifact: ExternalArtifact, dest: Path) -> Path:
    """Download artifact if missing and verify its SHA256 digest strictly."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        actual = sha256_file(dest)
        if actual == artifact.sha256:
            return dest
        dest.unlink()

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        artifact.url,
        headers={"User-Agent": "helstrom-serial-benchmark/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out)

    actual = sha256_file(tmp_path)
    if actual != artifact.sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {artifact.key} ({artifact.url}): "
            f"expected {artifact.sha256}, got {actual}"
        )
    tmp_path.replace(dest)
    return dest


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def _find_compiler(candidates: list[str]) -> str | None:
    for name in candidates:
        found = shutil.which(name)
        if found is not None:
            return found
    return None


@dataclass(frozen=True)
class SetupSummary:
    """Summary of verified downloads and compiled local libraries."""

    chi2comb_lib: Path | None
    chi2comb_compiler: str | None
    pan_lib: Path | None
    pan_compiler: str | None
    datasets: dict[str, Path]


def build_chi2comb(force: bool = False) -> tuple[Path, str]:
    """Download, verify, extract, and compile limix/chi2comb v0.0.3."""
    artifact = EXTERNAL_SOLVERS["chi2comb"]
    tarball = download_and_verify(artifact, DOWNLOADS_DIR / artifact.filename)
    src_root = SRC_DIR / "chi2comb-0.0.3"
    if not (src_root / "src" / "chi2comb.c").exists():
        _safe_extract_tar(tarball, SRC_DIR)

    compiler = _find_compiler(["cc", "clang", "gcc"])
    if compiler is None:
        raise RuntimeError("No C compiler (cc, clang, or gcc) found on PATH to build chi2comb.")

    lib_path = chi2comb_lib_path()
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    if force or not lib_path.exists():
        cmd = [
            compiler,
            "-O3",
            "-fPIC",
            "-shared",
            f"-I{src_root / 'include'}",
            str(src_root / "src" / "chi2comb.c"),
            "-o",
            str(lib_path),
            "-lm",
        ]
        subprocess.run(cmd, check=True)
    return lib_path, compiler


def build_lmtest_pan(force: bool = False) -> tuple[Path | None, str | None]:
    """Download, verify, extract, and compile CRAN lmtest 0.9-40 src/pan.f when gfortran exists."""
    artifact = EXTERNAL_SOLVERS["lmtest_pan"]
    compiler = _find_compiler(["gfortran", "flang"])
    if compiler is None:
        return None, None
    tarball = download_and_verify(artifact, DOWNLOADS_DIR / artifact.filename)
    pan_src = SRC_DIR / "lmtest" / "src" / "pan.f"
    if not pan_src.exists():
        _safe_extract_tar(tarball, SRC_DIR)

    lib_path = pan_lib_path()
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    if force or not lib_path.exists():
        cmd = [
            compiler,
            "-O3",
            "-fPIC",
            "-shared",
            str(pan_src),
            "-o",
            str(lib_path),
        ]
        subprocess.run(cmd, check=True)
    return lib_path, compiler


def ensure_external_assets(force_rebuild: bool = False) -> SetupSummary:
    """Ensure every external dataset and compiled reference library exists and passes SHA256 checks."""
    datasets: dict[str, Path] = {}
    for key, artifact in EXTERNAL_DATASETS.items():
        datasets[key] = download_and_verify(artifact, DATA_DIR / artifact.filename)

    c2_lib, c2_cc = build_chi2comb(force=force_rebuild)
    pan_lib, pan_fc = build_lmtest_pan(force=force_rebuild)
    return SetupSummary(
        chi2comb_lib=c2_lib,
        chi2comb_compiler=c2_cc,
        pan_lib=pan_lib,
        pan_compiler=pan_fc,
        datasets=datasets,
    )


def main(argv: list[str] | None = None) -> int:
    force = "--force" in (argv if argv is not None else sys.argv[1:])
    summary = ensure_external_assets(force_rebuild=force)
    print(f"chi2comb library: {summary.chi2comb_lib} (compiler: {summary.chi2comb_compiler})")
    if summary.pan_lib is not None:
        print(f"lmtest pan library: {summary.pan_lib} (compiler: {summary.pan_compiler})")
    else:
        print("lmtest pan library: skipped (no Fortran compiler found on PATH)")
    for key, path in summary.datasets.items():
        print(f"dataset {key}: {path} (sha256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
