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


def test_hubbard_archive_keeps_raw_and_reconstructed_moments(monkeypatch, tmp_path):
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
            "--project-covariance",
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
        assert np.linalg.norm(change) > 1e-6
        np.testing.assert_allclose(data["correction_frobenius"], np.linalg.norm(change))
