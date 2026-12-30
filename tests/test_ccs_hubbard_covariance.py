"""Checks for signed versus diagonal covariance errors in Hubbard overlaps."""

import csv
from itertools import combinations, product
import sys

import numpy as np
import pytest

from examples import ccs_hubbard, ccs_hubbard_covariance as scorer
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreResult, FermionicCoreSimulator


def _chain(width):
    return FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 4, core_size=width, t=1, U=-2, formula="mirrored"
    )


def test_bernoulli_diagonal_alone_breaks_positivity_for_one_particle():
    # Both two-site cores leave the center occupied with probability
    # 3/4. The single-site intersection has zero occupation variance.
    sim = FermionicCoreSimulator([(0, 0), (1, 0), (0, 0)], core_size=2, t=1, U=0)
    row = sim.run(np.pi / 6)
    np.testing.assert_allclose(row.occupations[::2], [0.25, 0.50, 0.25])
    np.testing.assert_allclose(row.covariance[::2, ::2].sum(1), [0, -0.125, 0], atol=1e-14)
    checks = row.overlap_diagnostics()
    assert checks["max_abs_diagonal_shift"] == pytest.approx(1 / 8)
    assert checks["min_signed_eigenvalue"] > -1e-14
    assert checks["min_covariance_eigenvalue"] < -0.04
    i, j = np.triu_indices(6, 1)
    # In a one-particle sector every distinct joint probability is zero.
    assert checks["joint_pair_rmse_lower_bound"] == pytest.approx(
        np.sqrt(np.mean(row.joint_occupations[i, j] ** 2))
    )


@pytest.mark.parametrize("counts", [(0, 0), (2, 0), (1, 1), (2, 3), (4, 4)])
def test_joint_bound_for_fock_mixtures_in_small_sectors(counts):
    rng = np.random.default_rng(102)
    sites = tuple(range(4))
    states = []
    for up, down in product(*(combinations(sites, k) for k in counts)):
        states.append([bit for i in sites for bit in (i in up, i in down)])
    states = np.asarray(states, float)
    probabilities = rng.dirichlet(np.ones(len(states)))
    joint = states.T @ (probabilities[:, None] * states)
    i, j = np.triu_indices(8, 1)

    def check(n, pairs):
        row = FermionicCoreResult(sites, n, pairs, {"estimator": "overlap"})
        return row.overlap_diagnostics()["joint_pair_rmse_lower_bound"]

    n = joint.diagonal().copy()
    assert check(n, joint) < 1e-13
    n[0] += 0.1
    assert check(n, joint) is None
    n[2] -= 0.1
    # An exact pair vector still has zero lower bound when approximate
    # means are biased but conserve the populations.
    assert check(n, joint) < 1e-13
    for scale in (1e-4, 0.1, 1):
        perturbation = rng.normal(size=len(i)) * scale
        biased = joint.copy()
        biased[i, j] = biased[j, i] = joint[i, j] + perturbation
        np.fill_diagonal(biased, n)
        bound = check(n, biased)
        assert 0 < bound <= np.sqrt(np.mean(perturbation**2)) + 1e-13


@pytest.mark.parametrize("options", [{}, {"dtype": "complex64"}, {"storage": "int12"}])
def test_signed_covariance_matches_explicit_regional_sum_for_disconnected_cover(options):
    lattice = ClusterLattice(8, ((0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)))
    sim = FermionicCoreSimulator(
        [(1, 1), (1, 0), (0, 0), (0, 1), (1, 0), (0, 0), (1, 0), (1, 1)],
        lattice=lattice,
        t=1,
        U=3,
        core_size=5,
        regions=((0, 1, 2, 4, 5), (1, 2, 3, 5, 6), (5, 6, 7)),
        **options,
    )
    row = sim.run(0.3, steps=4)
    before = row.joint_occupations.copy()
    report = row.overlap_diagnostics()
    np.testing.assert_array_equal(before, row.joint_occupations)
    signed = np.zeros((16, 16))
    for region, weight in sim.region_weights.items():
        local = sim.run_parent(0.3, region, steps=4)
        assert np.linalg.eigvalsh(local.covariance)[0] >= -1e-13
        modes = [2 * i + s for i in local.sites for s in (0, 1)]
        signed[np.ix_(modes, modes)] += weight * local.covariance
    shift = row.covariance.diagonal() - signed.diagonal()
    x = np.asarray(report["min_covariance_direction"])
    assert np.linalg.norm(x) == pytest.approx(1)
    np.testing.assert_allclose(
        row.covariance @ x, x * report["min_covariance_eigenvalue"], atol=1e-13
    )
    expected = {
        "min_signed_eigenvalue": np.linalg.eigvalsh(signed)[0],
        "signed_contribution": x @ signed @ x,
        "diagonal_contribution": (x**2) @ shift,
        "max_abs_diagonal_shift": np.max(abs(shift)),
        "max_abs_cross_spin_residual": 0.0,
    }
    for name, value in expected.items():
        assert report[name] == pytest.approx(value, abs=1e-13)


def test_both_sources_of_indefiniteness_and_lower_bound_against_full_circuit():
    exact = _chain(8).run_trajectory(0.2, steps=12, read_steps=range(13))
    rows = _chain(3).run_trajectory(0.2, steps=12, read_steps=range(13))
    for k in rows:
        checks = rows[k].overlap_diagnostics()
        minimum = checks["min_covariance_eigenvalue"]
        assert checks["signed_contribution"] + checks["diagonal_contribution"] == pytest.approx(
            minimum, abs=1e-14
        )
        cov = rows[k].covariance
        # An independent construction of the nearest PSD matrix with
        # both number null vectors verifies the all-entry normalization.
        p = np.kron(np.eye(8) - 1 / 8, np.eye(2))
        vals, vecs = np.linalg.eigh(p @ cov @ p)
        nearest = (vecs * np.maximum(vals, 0)) @ vecs.T
        bound = checks["covariance_rmse_lower_bound"]
        assert bound == pytest.approx(np.sqrt(np.mean((cov - nearest) ** 2)), abs=1e-14)
        assert bound <= np.sqrt(np.mean((cov - exact[k].covariance) ** 2)) + 1e-14
        i, j = np.triu_indices(len(cov), 1)
        delta = (rows[k].joint_occupations - exact[k].joint_occupations)[i, j]
        assert checks["joint_pair_rmse_lower_bound"] <= np.sqrt(np.mean(delta**2)) + 1e-14
        assert exact[k].overlap_diagnostics()["covariance_rmse_lower_bound"] < 1e-13
    signed = rows[5].overlap_diagnostics()
    assert signed["signed_contribution"] < -0.3 and signed["diagonal_contribution"] > 0
    diagonal = rows[12].overlap_diagnostics()
    assert diagonal["min_signed_eigenvalue"] > -1e-13
    assert diagonal["min_covariance_eigenvalue"] < -0.5


def test_psd_does_not_imply_fixed_spin_counts():
    # Covariance I/4 has no negative eigenvalues. Removing both number
    # directions costs sqrt(2)/4 in Frobenius norm.
    n = np.full(4, 0.5)
    joint = np.outer(n, n) + np.eye(4) / 4
    raw = FermionicCoreResult((0, 1), n, joint, {"estimator": "overlap"})
    checks = raw.overlap_diagnostics()
    assert checks["min_covariance_eigenvalue"] == pytest.approx(0.25)
    assert checks["covariance_rmse_lower_bound"] == pytest.approx(np.sqrt(2) / 16)
    joint[0, 1] = joint[1, 0] = 0.26
    assert raw.overlap_diagnostics()["max_abs_cross_spin_residual"] == pytest.approx(0.01)
    joint[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        raw.overlap_diagnostics()


def test_reject_estimators_without_the_signed_region_identity():
    sim = _chain(3)
    raw = sim.run(0.2, steps=2)
    for row in (
        raw.project_covariance(),
        sim.run_parent(0.2, (0, 1), bath_order=1),
        FermionicCoreResult(
            raw.sites, raw.occupations, raw.joint_occupations, {"estimator": "hybrid"}
        ),
    ):
        with pytest.raises(ValueError, match="raw overlap"):
            row.overlap_diagnostics()


def test_covariance_archive_command_and_reference_validation(tmp_path, monkeypatch, capsys):
    path = tmp_path / "overlap.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--case", "square4", "--core-size", "3", "--time", "0", "--output", str(path)],
    )
    ccs_hubbard.main()
    capsys.readouterr()
    # At time zero the Fock input is independent of the cover.
    with np.load(path, allow_pickle=False) as saved:
        full = dict(saved)
    control = tmp_path / "control.npz"
    full["core_size"] = 16
    np.savez(control, **full)
    monkeypatch.setattr(sys, "argv", ["score", str(path), "--reference", str(control)])
    scorer.main()
    [result] = csv.DictReader(capsys.readouterr().out.splitlines())
    assert result["series"] == path.name and result["width"] == "3"
    assert float(result["covariance_rmse"]) == float(result["covariance_rmse_lower_bound"]) == 0
    assert float(result["joint_pair_rmse"]) == float(result["joint_pair_rmse_lower_bound"]) == 0
    with pytest.raises(ValueError, match="full-system"):
        list(scorer.records([path], path))
    for changes, message in [
        (dict(sites=full["sites"][::-1]), "order"),
        (dict(estimator="hybrid"), "raw overlap"),
        (dict(time=[0.2]), "times"),
        (dict(occupations=1 - full["occupations"]), "moments"),
    ]:
        np.savez(control, **{**full, **changes})
        with pytest.raises(ValueError, match=message):
            list(scorer.records([path], control))


def test_outer_interval_bands_count_both_orders_and_all_spin_pairs(tmp_path):
    row = _chain(4).run(0.2, steps=8)
    path = tmp_path / "intervals.npz"
    np.savez(
        path,
        case="chain8",
        sites=row.sites,
        core_size=4,
        estimator="overlap",
        time=[1.6],
        occupations=[row.occupations],
        joint_occupations=[row.joint_occupations],
    )
    [summary] = scorer.records([path])
    x = np.asarray(row.overlap_diagnostics()["min_covariance_direction"]).reshape(-1, 2)
    for offset in (1, 2):
        distance = 4 - offset
        expected = 0
        for i in range(8 - distance):
            j = i + distance
            block = row.covariance[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
            expected += 2 * x[i] @ block @ x[j]
        assert summary[f"separation_w_minus_{offset}"] == pytest.approx(expected)
