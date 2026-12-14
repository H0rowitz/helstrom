"""Validation tests for the Durbin Watson serial correlation benchmark suite."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import helstrom
from benchmarks.serial.datasets import (
    LONGLEY_NIST_CERTIFIED_BETA,
    LONGLEY_NIST_CERTIFIED_R2,
    LONGLEY_NIST_CERTIFIED_RESIDUAL_SD,
    LONGLEY_NIST_CERTIFIED_RSS,
    build_first_difference_matrix,
    fixed_design_tail_sweep,
    load_observed_cases,
    signed_chi2_weights,
)
from benchmarks.serial.provenance import all_artifacts
from benchmarks.serial.reference import compute_reference
from benchmarks.serial.setup_external import (
    chi2comb_lib_path,
    dataset_path,
    pan_lib_path,
    sha256_file,
)
from benchmarks.serial.solvers import (
    Chi2CombLibrary,
    PanLibrary,
    eval_dw_normal_approx,
    eval_helstrom,
    eval_imhof_quadpack,
    exact_median_ci_indices,
    summarize_timings,
)


@pytest.fixture(scope="module")
def serial_cases():
    if any(not dataset_path(a.key).is_file() for a in all_artifacts() if a.kind == "dataset"):
        pytest.skip("Run python -m benchmarks.serial.setup_external to enable external data tests")
    return {c.case_id: c for c in load_observed_cases()}


def test_provenance_manifest_and_checksums(serial_cases) -> None:
    artifacts = all_artifacts()
    assert len(artifacts) == 6
    for art in artifacts:
        assert art.url.startswith("https://")
        assert len(art.sha256) == 64
        int(art.sha256, 16)
        if art.kind == "dataset":
            path = dataset_path(art.key)
            assert path.exists()
            assert sha256_file(path) == art.sha256


def test_reference_module_has_zero_helstrom_imports() -> None:
    ref_path = Path(__file__).resolve().parents[1] / "benchmarks" / "serial" / "reference.py"
    tree = ast.parse(ref_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("helstrom")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("helstrom")


def test_longley_matches_nist_certified_statistics(serial_cases) -> None:
    longley = serial_cases["longley_nist"]
    assert longley.n == 16
    assert longley.k == 7
    assert longley.m == 9

    for est, cert in zip(longley.beta, LONGLEY_NIST_CERTIFIED_BETA):
        assert abs(est - cert) / abs(cert) < 1e-9

    assert abs(longley.rss - LONGLEY_NIST_CERTIFIED_RSS) / LONGLEY_NIST_CERTIFIED_RSS < 1e-9
    resid_sd = math.sqrt(longley.rss / longley.m)
    assert (
        abs(resid_sd - LONGLEY_NIST_CERTIFIED_RESIDUAL_SD) / LONGLEY_NIST_CERTIFIED_RESIDUAL_SD
        < 1e-9
    )
    assert abs(longley.r_squared - LONGLEY_NIST_CERTIFIED_R2) < 1e-12


def test_durbin_watson_eigenvalue_invariants(serial_cases) -> None:
    for case in serial_cases.values():
        assert len(case.eigenvalues) == case.m == case.n - case.k
        ev = np.asarray(case.eigenvalues, dtype=np.float64)
        assert np.all(np.diff(ev) >= -1e-14)
        assert 0.0 < float(ev[0]) < float(ev[-1]) < 4.0
        assert abs(case.dw_mean - float(np.mean(ev))) < 1e-13
        expected_var = 2.0 * float(np.sum((ev - case.dw_mean) ** 2)) / (case.m * (case.m + 2.0))
        assert abs(case.dw_var - expected_var) < 1e-13

    longley = serial_cases["longley_nist"]
    a_mat = build_first_difference_matrix(longley.n)
    assert a_mat.shape == (16, 16)
    assert float(np.trace(a_mat)) == 2.0 * (longley.n - 1)


def test_fixed_design_tail_sweep_strictly_inside_support(serial_cases) -> None:
    sweep = fixed_design_tail_sweep()
    assert len(sweep) == 14
    for pt in sweep:
        case = serial_cases[pt.case_id]
        assert case.eigenvalues[0] < pt.d_value < case.eigenvalues[-1]
        assert pt.tail in ("lower", "upper")


def test_independent_mpmath_cross_check_and_helstrom_accuracy(serial_cases) -> None:
    # Verify both real axis Imhof and Bromwich agree on small and medium designs
    for cid in ("longley_nist", "freeny_static"):
        case = serial_cases[cid]
        w = signed_chi2_weights(case.eigenvalues, case.d_obs, tail="lower")
        ref = compute_reference(w, dps=40, verify_dps=60, also_imhof=True)
        assert ref.cross_check_rel_diff < 1e-25

        h = eval_helstrom(w)
        assert h.native_code == 0
        assert abs(h.prob - ref.prob) / ref.prob < 1e-13

        # Sign flip and complement identities
        w_upper = signed_chi2_weights(case.eigenvalues, case.d_obs, tail="upper")
        h_upper = eval_helstrom(w_upper)
        assert abs((h.prob + h_upper.prob) - 1.0) < 1e-14
        p_sf = helstrom.chi2_sum_sf(0.0, w, [1.0] * len(w))
        assert abs(p_sf - h_upper.prob) < 1e-14


def test_helstrom_deep_observed_tails_match_independent_reference(serial_cases) -> None:
    # Seatbelts static (p ~ 3.2e-18) and Macrodata levels (p ~ 8.8e-37)
    for cid in ("seatbelts_seasonal", "seatbelts_static", "macrodata_cons_levels"):
        case = serial_cases[cid]
        w = signed_chi2_weights(case.eigenvalues, case.d_obs, tail="lower")
        ref = compute_reference(w, dps=30, verify_dps=40, also_imhof=False)
        assert ref.cross_check_rel_diff < 1e-25

        h = eval_helstrom(w)
        assert h.native_code == 0
        assert h.log_prob is not None
        assert abs(h.log_prob - ref.log_prob) < 1e-11
        assert abs(h.prob - ref.prob) / ref.prob < 1e-11


def test_external_solvers_agreement_and_documented_failure_modes(serial_cases) -> None:
    if not chi2comb_lib_path().exists():
        pytest.skip("Build the optional chi2comb comparison first")
    c2 = Chi2CombLibrary()

    # 1. Small sample center: Longley (all solvers agree)
    longley = serial_cases["longley_nist"]
    w_l = signed_chi2_weights(longley.eigenvalues, longley.d_obs, tail="lower")
    h_l = eval_helstrom(w_l)
    c2_l = c2.cdf_at_zero(w_l, lim=100000, abstol=1e-12, solver_name="chi2comb_tight")
    im_l = eval_imhof_quadpack(
        w_l, epsabs=1e-13, epsrel=1e-13, limit=10000, solver_name="imhof_tight"
    )
    assert c2_l.native_code == 0
    assert im_l.native_code == 0
    assert abs(c2_l.prob - h_l.prob) < 1e-10
    assert abs(im_l.prob - h_l.prob) < 1e-11

    # 2. Deep observed tail: US Macrodata levels (p ~ 8.8e-37)
    macro_lvl = serial_cases["macrodata_cons_levels"]
    w_m = signed_chi2_weights(macro_lvl.eigenvalues, macro_lvl.d_obs, tail="lower")
    c2_m = c2.cdf_at_zero(w_m, lim=100000, abstol=1e-12, solver_name="chi2comb_tight")
    im_m = eval_imhof_quadpack(
        w_m, epsabs=1e-13, epsrel=1e-13, limit=10000, solver_name="imhof_tight"
    )
    norm_m = eval_dw_normal_approx(
        macro_lvl.d_obs, macro_lvl.dw_mean, macro_lvl.dw_var, tail="lower"
    )
    assert c2_m.native_code == 0
    assert abs(c2_m.prob - eval_helstrom(w_m).prob) <= 1e-12
    assert abs(im_m.prob - eval_helstrom(w_m).prob) <= 1e-13
    assert norm_m.status == "approx_only"
    assert norm_m.log_prob is not None

    # 3. Authentic CRAN lmtest pan.f (when compiled with gfortran)
    if pan_lib_path().exists():
        pan = PanLibrary()
        p_l = pan.eval_tail(
            longley.d_obs,
            longley.eigenvalues,
            tail="lower",
            iterations=15,
            reflect_upper=False,
            solver_name="pan_default",
        )
        assert p_l.native_code == 0
        assert abs(p_l.prob - h_l.prob) < 1e-12

        macro_diff = serial_cases["macrodata_cons_diff"]
        p_md = pan.eval_tail(
            macro_diff.d_obs,
            macro_diff.eigenvalues,
            tail="lower",
            iterations=15,
            reflect_upper=False,
            solver_name="pan_default",
        )
        # Roundoff in Pan depends on the compiler and the numerical backend.
        if not 0 <= p_md.prob <= 1:
            assert p_md.native_code != 0
            assert p_md.status == "lmtest_out_of_unit_interval_fallback"
        else:
            assert p_md.native_code == 0


def test_exact_median_ci_and_timing_summary() -> None:
    for n in (6, 15, 25, 31, 51):
        lo, hi, cov = exact_median_ci_indices(n, confidence=0.95)
        assert 0 <= lo < hi < n
        assert lo + hi == n - 1
        assert cov >= 0.95

    samples = [10.0 + 0.5 * i for i in range(31)]
    stats = summarize_timings(samples, inner_repeats=4, confidence=0.95)
    assert stats.samples == 31
    assert stats.inner_repeats == 4
    assert stats.ci_lo_us <= stats.median_us <= stats.ci_hi_us
    assert stats.iqr_lo_us <= stats.median_us <= stats.iqr_hi_us
    assert stats.ci_coverage >= 0.95
