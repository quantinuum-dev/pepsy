"""Physical consistency and explicit provenance of overlap reconstruction."""

import sys

import numpy as np
import pytest

from examples import ccs_hubbard
from pepsy.optimizers import FermionicCoreResult, FermionicCoreSimulator


def _chain(size):
    return FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 3, core_size=size, t=1, U=-2, formula="mirrored"
    )


def test_compare_uses_distinct_mode_pairs_and_all_spin_correlations():
    sites = ("left", "right")
    n = np.full(4, 0.5)
    joint = np.outer(n, n)
    np.fill_diagonal(joint, n)
    reference = FermionicCoreResult(sites, n, joint, {})
    delta = np.zeros_like(joint)
    # A change in all four cross-site spin channels adds coherently in ZZ.
    delta[:2, 2:] = delta[2:, :2] = [[0.01, -0.01], [-0.01, 0.01]]
    delta[0, 1] = delta[1, 0] = 0.015
    other = FermionicCoreResult(sites, n, joint + delta, {})
    expected = dict(max_error=0.04, pair_rmse=np.sqrt((4 * 0.01**2 + 0.015**2) / 6))
    assert other.compare(reference) == pytest.approx(expected)
    assert reference.compare(other) == pytest.approx(expected)
    assert other.compare(other) == {"max_error": 0.0, "pair_rmse": 0.0}


def test_compare_rejects_misalignment_broadcasting_and_nonfinite_inputs():
    row = _chain(4).run(0.2)
    with pytest.raises(TypeError, match="FermionicCoreResult"):
        row.compare(row.joint_occupations)
    with pytest.raises(ValueError, match="same order"):
        row.compare(
            FermionicCoreResult(row.sites[::-1], row.occupations, row.joint_occupations, {})
        )
    with pytest.raises(ValueError, match="two spin modes"):
        row.compare(FermionicCoreResult(row.sites, np.zeros(1), np.zeros((1, 1)), {}))
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        row.compare(
            FermionicCoreResult(row.sites, row.occupations * np.nan, row.joint_occupations, {})
        )


def test_parent_and_overlap_identify_their_estimator():
    sim = _chain(4)
    overlap = sim.run(0.2)
    parent = sim.run_parent(0.2, [0, 1])
    assert overlap.info["estimator"] == "overlap"
    assert overlap.info["core_size"] == 4
    assert parent.info["estimator"] == "fixed-parent"


def test_project_signed_overlap_preserves_means_and_number_nullspace():
    raw = _chain(3).run(0.2, steps=5)
    before = raw.joint_occupations.copy()
    checks = raw.diagnostics()
    assert checks["min_covariance_eigenvalue"] < -0.15
    assert checks["min_pair_probability"] < -0.02
    out = raw.project_covariance()
    np.testing.assert_array_equal(raw.joint_occupations, before)
    assert raw.info["estimator"] == "overlap" and "projection" not in raw.info
    assert out.info["estimator"] == "projected-overlap"
    record = out.info["projection"]
    assert record["raw_min_eigenvalue"] == pytest.approx(checks["min_covariance_eigenvalue"])
    assert record["correction_frobenius"] == pytest.approx(
        np.linalg.norm(out.covariance - raw.covariance)
    )
    assert record["residual"] <= 1e-11
    np.testing.assert_array_equal(out.occupations, raw.occupations)
    np.testing.assert_array_equal(out.joint_occupations.diagonal(), raw.occupations)
    np.testing.assert_allclose(out.covariance, out.covariance.T, atol=1e-14)
    for spin in (0, 1):
        np.testing.assert_allclose(out.covariance[:, spin::2].sum(axis=1), 0, atol=2e-11)
    assert out.diagnostics()["min_pair_probability"] >= -1e-14
    assert out.diagnostics()["min_covariance_eigenvalue"] >= -1e-11


def test_full_sector_and_fock_product_are_fixed_points():
    for r in _chain(6).run_trajectory(0.2, steps=5, read_steps=[0, 5]).values():
        projected = r.project_covariance()
        np.testing.assert_allclose(
            projected.joint_occupations, r.joint_occupations, atol=1e-14, rtol=0
        )
        assert projected.info["projection"]["iterations"] == 1


def test_preserve_all_on_site_probabilities_while_correcting_cross_site_pairs():
    raw = _chain(3).run(0.2, steps=5)
    free = raw.project_covariance()
    fixed = raw.project_covariance(preserve_doublons=True)
    assert not free.info["projection"]["preserve_doublons"]
    assert fixed.info["projection"]["preserve_doublons"]
    assert np.max(abs(free.double_occupancy - raw.double_occupancy)) > 1e-3
    np.testing.assert_array_equal(fixed.occupations, raw.occupations)
    np.testing.assert_array_equal(fixed.double_occupancy, raw.double_occupancy)
    np.testing.assert_array_equal(fixed.holon_density, raw.holon_density)
    np.testing.assert_array_equal(fixed.joint_occupations, fixed.joint_occupations.T)
    assert fixed.diagnostics()["min_covariance_eigenvalue"] > -1e-11
    assert fixed.diagnostics()["min_pair_probability"] > -1e-14
    assert max(map(abs, fixed.diagnostics()["number_variances"])) <= 1e-11
    for spin in (0, 1):
        np.testing.assert_allclose(fixed.covariance[:, spin::2].sum(1), 0, atol=2e-11)
    # A smaller feasible set cannot decrease the minimum distance.
    assert (
        fixed.info["projection"]["correction_frobenius"]
        >= free.info["projection"]["correction_frobenius"]
    )


def test_invalid_or_incompatible_fixed_doublons_are_never_silently_relaxed():
    n = np.full(4, 0.5)
    raw = np.diag(n)
    r = FermionicCoreResult((0, 1), n, raw, {"estimator": "overlap"})
    with pytest.raises(TypeError, match="preserve_doublons"):
        r.project_covariance(preserve_doublons="false")
    for d in [-0.1, 0.55]:
        raw[2, 3] = raw[3, 2] = d
        with pytest.raises(ValueError, match="site index 1"):
            r.project_covariance(preserve_doublons=True)
    # With one particle of each spin on two half-filled sites, their
    # double occupancies must agree. Both individual bounds still hold.
    raw[2, 3] = raw[3, 2] = 0.2
    with pytest.raises(RuntimeError, match="incompatible"):
        r.project_covariance(preserve_doublons=True, max_iterations=50)
    assert r.project_covariance().diagnostics()["min_covariance_eigenvalue"] > -1e-11


def test_two_site_fixed_number_projection_has_analytic_solution():
    # One particle per spin and half-filled modes leave a single free
    # covariance c. Least squares averages the four signed cross terms,
    # then restricts c to [-1/4, 1/4].
    n = np.full(4, 0.5)
    signs = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for guess, expected in [(0.07, 0.07), (0.4, 0.25), (-0.3, -0.25)]:
        raw = np.diag(n)
        raw[::2, 1::2] = 0.25 + guess * signs + np.array([[0.02, 0.02], [0.03, 0.03]])
        raw[1::2, ::2] = raw[::2, 1::2].T
        result = FermionicCoreResult((0, 1), n, raw, {"estimator": "overlap"})
        out = result.project_covariance()
        np.testing.assert_allclose(out.covariance[::2, 1::2], expected * signs, atol=1e-11, rtol=0)
        np.testing.assert_allclose(out.covariance[::2, ::2], 0.25 * signs, atol=1e-11, rtol=0)


def test_reject_impossible_means_baths_and_unfinished_projections():
    with pytest.raises(ValueError, match="outside"):
        _chain(2).run(0.2, steps=5).project_covariance()
    with pytest.raises(ValueError, match="overlap"):
        _chain(3).run_parent(0.2, (1, 2), bath_order=1).project_covariance()
    r = _chain(3).run(0.2, steps=5)
    with pytest.raises(RuntimeError, match="did not converge"):
        r.project_covariance(max_iterations=1)
    for kwargs in [dict(tol=np.nan), dict(tol=0), dict(max_iterations=0)]:
        with pytest.raises(ValueError):
            r.project_covariance(**kwargs)


@pytest.mark.parametrize("flag", ["--project-covariance", "--preserve-doublons"])
def test_hubbard_archive_keeps_raw_and_reconstructed_moments(monkeypatch, tmp_path, flag):
    name = tmp_path / "square.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ccs_hubbard",
            "--case",
            "square4",
            "--time",
            "0.3",
            "--core-size",
            "4",
            flag,
            "--storage",
            "int12",
            "--scale-block",
            "32",
            "--output",
            str(name),
        ],
    )
    ccs_hubbard.main()
    with np.load(name, allow_pickle=False) as data:
        assert data["estimator"] == "projected-overlap"
        assert data["storage"] == "int12" and data["block_size"] == 32
        np.testing.assert_array_equal(data["raw_occupations"], data["occupations"])
        change = data["joint_occupations"] - data["raw_joint_occupations"]
        assert data["preserve_doublons"] == (flag == "--preserve-doublons")
        if data["preserve_doublons"]:
            np.testing.assert_array_equal(change[:, ::2, 1::2].diagonal(axis1=1, axis2=2), 0)
        assert np.linalg.norm(change) > 1e-6
        np.testing.assert_allclose(data["correction_frobenius"], np.linalg.norm(change))
