"""Independent checks for the optional hybrid of two Hubbard estimators."""

import sys

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import AdaptiveHybridReport, FermionicCoreSimulator, FermionicMpsSimulator

pytest.importorskip("symmray")


_CHAIN = dict(initial_state=[(0, 1), (1, 0)] * 3, t=1, U=-2, formula="mirrored")
_A = ((0, 1), (2, 3), (4, 5))
_B = ((0,), (1, 2), (3, 4), (5,))


def _mps(blocks=_A, chi=8, **changes):
    return FermionicMpsSimulator(**{**_CHAIN, **changes}, blocks=blocks, chi=chi, cutoff=1e-14)


def _overlap(width=4, **changes):
    return FermionicCoreSimulator(**{**_CHAIN, **changes}, core_size=width)


def test_connected_tail_and_on_site_constraints():
    model, core = _mps(), _overlap()
    raw = model.run(0.2, steps=5)
    assert raw.info["estimator"] == "mps"
    overlap_row = core.run(0.2, steps=5)
    saved = model.optimizer
    results, report = model.run_hybrid(0.2, steps=5, overlap=core, mps_from=2)
    assert model.optimizer is saved and model.info == raw.info
    assert core.info == overlap_row.info
    assert report["mps_convergence"] is report["hybrid_convergence"] is None
    np.testing.assert_array_equal(report["mps"][5].joint_occupations, raw.joint_occupations)
    np.testing.assert_array_equal(
        report["overlap"][5].joint_occupations, overlap_row.joint_occupations
    )
    r = results[5]
    assert r.info["estimator"] == "hybrid"
    assert r.info["core_size"] == 4 and r.info["mps_from"] == 2
    assert r.info["projection"]["preserve_doublons"]
    np.testing.assert_array_equal(r.occupations, overlap_row.occupations)
    np.testing.assert_array_equal(r.double_occupancy, overlap_row.double_occupancy)
    assert r.diagnostics()["min_covariance_eigenvalue"] > -1e-11
    assert r.diagnostics()["min_pair_probability"] > -1e-14
    # Form the unprojected correlations independently, by site pair.
    n = overlap_row.occupations
    expected = overlap_row.joint_occupations.copy()
    for i, j in np.ndindex(expected.shape):
        if abs(i // 2 - j // 2) >= 2:
            expected[i, j] = (
                raw.joint_occupations[i, j] - raw.occupations[i] * raw.occupations[j] + n[i] * n[j]
            )
    np.testing.assert_allclose(
        np.linalg.norm(r.joint_occupations - expected),
        r.info["projection"]["correction_frobenius"],
        atol=1e-14,
    )
    assert not np.allclose(
        r.joint_occupations,
        overlap_row.project_covariance(preserve_doublons=True).joint_occupations,
    )


def test_mobile_bath_and_linear_crossover_are_separate_options():
    sim, core = _mps(), _overlap()
    opts = dict(overlap=core, steps=4, mps_from=3, mps_until=4)
    rows, report = sim.run_hybrid(0.2, **opts, bath_sites=2)
    assert sim.optimizer is None and core.info == {}
    raw = core.run_spin_bath(0.2, steps=4, bath_sites=2)[4]
    np.testing.assert_array_equal(report["overlap"][4].joint_occupations, raw.joint_occupations)
    mps = report["mps"][4]
    expected = raw.joint_occupations.copy()
    for i, j in np.ndindex(expected.shape):
        d = abs(i // 2 - j // 2)
        share = 1 if d >= 4 else 0.5 if d == 3 else 0
        expected[i, j] += share * (mps.covariance[i, j] - raw.covariance[i, j])
    assert rows[4].info["bath_sites"] == 2 and rows[4].info["mps_until"] == 4
    np.testing.assert_allclose(
        np.linalg.norm(rows[4].joint_occupations - expected),
        rows[4].info["projection"]["correction_frobenius"],
        atol=1e-14,
    )
    np.testing.assert_array_equal(rows[4].double_occupancy, raw.double_occupancy)
    mixture, report = sim.run_hybrid(0.2, **opts, alternate_blocks=_B)
    assert mixture[4].info["mps_until"] == 4 and "bath_sites" not in mixture[4].info
    assert report["overlap"][4].info["estimator"] == "overlap"
    for bad in (2, 5):
        with pytest.raises(ValueError, match="mps_until"):
            sim.run_hybrid(0.2, overlap=core, mps_from=3, mps_until=bad)
    with pytest.raises(ValueError, match="bath_sites"):
        sim.run_hybrid(0.2, **opts, bath_sites=-1)


@pytest.mark.parametrize("depth", [0, 2])
def test_hybrid_density_width_metadata_and_constraints(depth):
    sim, core = _mps(), _overlap()
    opts = dict(steps=4, read_steps=[0, 4], bath_sites=depth, mps_from=3, mps_until=4)
    original, _ = sim.run_hybrid(0.2, overlap=core, **opts)
    rows, report = sim.run_hybrid(0.2, overlap=core, density_width=5, alternate_blocks=_B, **opts)
    assert sim.info == {} and core.info == {}
    target = _overlap(5).run(0.2, steps=4)
    assert rows[4].info["density_width"] == 5
    assert report["overlap"][4].info["statevector_bytes"] == (120 if depth else 100) * 16
    assert rows[4].info["density_max_change"] == pytest.approx(
        np.max(np.abs(original[4].occupations - target.occupations))
    )
    np.testing.assert_allclose(rows[4].occupations, target.occupations, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(rows[4].double_occupancy, original[4].double_occupancy)
    np.testing.assert_allclose(rows[4].diagnostics()["number_variances"], 0, atol=1e-11)


def test_hybrid_rank_sweep_runs_core_once_and_reports_each_estimator(monkeypatch):
    model, core = _mps(), _overlap()
    calls = []
    run = FermionicCoreSimulator.run_trajectory

    def count(self, *args, **kwargs):
        calls.append(self)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(FermionicCoreSimulator, "run_trajectory", count)
    rows, report = model.run_hybrid(
        0.2,
        steps=5,
        read_steps=iter([5, 0]),
        overlap=core,
        mps_from=2,
        lower_chis=(4, 6),
        alternate_blocks=_B,
        atol=1e-7,
    )
    assert list(rows) == [0, 5] and len(calls) == 1
    assert model.optimizer is None and core.info == {}
    assert rows[5].info["estimator"] == "hybrid-mixture"
    assert report["mps"][5].info["estimator"] == "layout-mixture"
    for name in ["mps_convergence", "hybrid_convergence"]:
        stats = report[name]
        assert stats["stable_by_step"] == {0: True, 5: False}
        assert stats["history"][8][5]["layout_spread"] > 0
    first, _ = model.run_hybrid(0.2, steps=5, overlap=core, mps_from=2)
    second, _ = _mps(_B).run_hybrid(0.2, steps=5, overlap=core, mps_from=2)
    np.testing.assert_allclose(
        rows[5].joint_occupations, (first[5].joint_occupations + second[5].joint_occupations) / 2
    )
    err = abs(first[5].spin_correlations - second[5].spin_correlations).max()
    assert report["hybrid_convergence"]["history"][8][5]["layout_spread"] >= err - 1e-14
    np.testing.assert_array_equal(rows[0].occupations, np.ravel(_CHAIN["initial_state"]))


def test_exact_short_time_and_frozen_sites():
    opts = dict(t=[1, 0, -0.7, 0, 1.3], peierls_angle=0.61)
    # No hop crosses a pair boundary, so both approximations are exact.
    model = _mps(**opts)
    core = _overlap(**opts)
    expected = _overlap(6, **opts).run(0.2, steps=3)
    rows, _ = model.run_hybrid(0.2, steps=3, overlap=core, mps_from=1)
    np.testing.assert_allclose(
        rows[3].joint_occupations, expected.joint_occupations, atol=5e-14, rtol=0
    )


def test_ten_site_mirrored_quench_against_full_sector():
    # A finite-rank control with a known full-sector reference. This
    # comparison is specific to this time, width and distance.
    args = dict(initial_state=[(0, 1), (1, 0)] * 5)
    blocks = [(i, i + 1) for i in range(0, 10, 2)]
    exact = _overlap(10, **args).run(0.2, steps=12)
    model = _mps(blocks=blocks, chi=16, **args)
    rows, report = model.run_hybrid(0.2, steps=12, overlap=_overlap(8, **args), mps_from=4)
    pairs = np.triu_indices(20, 1)

    def error(row):
        diff = row.joint_occupations - exact.joint_occupations
        return np.sqrt(np.mean(diff[pairs] ** 2))

    assert error(rows[12]) < 0.01
    assert error(rows[12]) < error(report["mps"][12])
    assert error(rows[12]) < error(report["overlap"][12])


def test_bad_on_site_moments_fail_before_mps_replay(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an impossible local constraint should fail before the MPS sweep")

    monkeypatch.setattr(FermionicMpsSimulator, "run_trajectory", unexpected)
    with pytest.raises(ValueError, match="Invalid overlap at step 5"):
        _mps().run_hybrid(0.2, steps=5, read_steps=[0, 5], overlap=_overlap(2), mps_from=1)


def test_reject_mismatched_circuits_and_missing_intervals_before_replay(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("should reject before evolution")

    monkeypatch.setattr(FermionicCoreSimulator, "run_trajectory", unexpected)
    monkeypatch.setattr(FermionicMpsSimulator, "run_trajectory", unexpected)
    model = _mps()
    for options in [
        dict(t=2),
        dict(U=3),
        dict(peierls_angle=0.5),
        dict(formula="symmetric"),
        dict(initial_state=_CHAIN["initial_state"][::-1]),
    ]:
        with pytest.raises(ValueError, match="same ordered circuit"):
            model.run_hybrid(0.2, overlap=_overlap(**options), mps_from=2)
    for distance in [0, 5]:
        with pytest.raises(ValueError, match="mps_from"):
            model.run_hybrid(0.2, overlap=_overlap(), mps_from=distance)
    with pytest.raises(TypeError, match="mps_from"):
        model.run_hybrid(0.2, overlap=_overlap(), mps_from=True)
    with pytest.raises(TypeError, match="FermionicCoreSimulator"):
        model.run_hybrid(0.2, overlap=model, mps_from=2)
    with pytest.raises(ValueError, match="full-sector"):
        model.run_hybrid(0.2, overlap=_overlap(6), mps_from=2)
    incomplete = _overlap(regions=[(0, 1, 2, 3), (2, 3, 4, 5)])
    with pytest.raises(ValueError, match="interval cover"):
        model.run_hybrid(0.2, overlap=incomplete, mps_from=2)
    opts = dict(lattice=ClusterLattice.square(2, 3), formula="square")
    with pytest.raises(ValueError, match="open chain"):
        _mps(**opts).run_hybrid(0.2, overlap=_overlap(**opts), mps_from=2)


def test_cli_records_both_estimators_and_sector_backend(tmp_path, monkeypatch):
    from examples.ccs_hubbard import main

    path = tmp_path / "hybrid.npz"
    run = FermionicMpsSimulator.run_hybrid

    def short_run(self, dt, **kwargs):
        assert kwargs["steps"] == 30 and tuple(kwargs["read_steps"]) == tuple(range(31))
        kwargs.update(steps=2, read_steps=[0, 2])
        return run(self, dt, **kwargs)

    monkeypatch.setattr(FermionicMpsSimulator, "run_hybrid", short_run)
    args = [
        "ccs_hubbard",
        "--case",
        "chain16",
        "--hybrid",
        "4",
        "2",
        "--storage",
        "int12",
        "--scale-block",
        "32",
        "--output",
        str(path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(sys, "argv", args + ["--block-size", "2", "--chi", "8"])
    main()
    with np.load(path, allow_pickle=False) as data:
        assert data["estimator"] == "hybrid"
        assert data["core_size"] == 4 and data["mps_from"] == 2
        assert data["overlap_storage"] == "int12" and data["overlap_block_size"] == 32
        assert data["backend"] == "symmray" and data["block_size"] == 2
        np.testing.assert_array_equal(data["occupations"], data["overlap_occupations"])
        for prefix in ("", "overlap_", "mps_"):
            z = data[prefix + "joint_occupations"]
            np.testing.assert_array_equal(
                z.diagonal(axis1=1, axis2=2), data[prefix + "occupations"]
            )


def test_adaptive_rank_distance_and_unstable_fallback(monkeypatch):
    model, wide, narrow, full = _mps(chi=16), _overlap(5), _overlap(4), _overlap(6)
    expected = full.run(0.2, steps=6)
    before = full.info.copy()
    calls = []
    run = FermionicCoreSimulator.run_trajectory

    def count(self, *args, **kwargs):
        calls.append((self.core_size, tuple(kwargs["read_steps"])))
        return run(self, *args, **kwargs)

    monkeypatch.setattr(FermionicCoreSimulator, "run_trajectory", count)
    rows, report = model.run_adaptive_hybrid(
        0.2,
        steps=6,
        read_steps=iter([6, 0]),
        overlap=wide,
        smaller_overlap=narrow,
        lower_chis=[2, 4, 8],
        alternate_blocks=_B,
        atol=1e-8,
        check_cutoff=0,
        full_fallback=full,
    )
    assert calls == [(5, (0, 6)), (4, (0, 6)), (6, (6,))]
    assert list(rows) == [0, 6]
    assert model.optimizer is None and wide.info == narrow.info == {} and full.info == before
    assert report["by_step"][0]["chi"] == 8
    assert list(report["history"][16]) == [6]
    assert report["stable_by_step"] == {0: True, 6: False}
    assert report["fallback_steps"] == (6,)
    assert report.keys() == AdaptiveHybridReport.__required_keys__
    assert rows[6].info["fallback_for"] == "adaptive-hybrid"
    assert rows[6].info["estimator"] == "overlap"
    assert rows[6].info["core_size"] == 6
    assert "fallback_for" not in report["hybrid"][6].info
    assert "fallback_for" not in rows[0].info
    assert rows[0] is report["hybrid"][0]
    np.testing.assert_allclose(rows[6].joint_occupations, expected.joint_occupations, atol=1e-14)
    choice = report["by_step"][6]
    assert choice["chi"] == 16 and len(choice["scores"]) == 4
    assert "cutoff_change" in choice["checks"] and "layout_spread" in choice["checks"]
    assert choice["scores"][choice["mps_from"] - 1] == min(choice["scores"])
    hybrid = report["hybrid"][6]
    np.testing.assert_array_equal(hybrid.double_occupancy, report["overlap"][6].double_occupancy)
    assert hybrid.diagnostics()["min_covariance_eigenvalue"] > -1e-10
    # Match a completely independent fixed-distance replay at the selected rank.
    fixed, _ = model.run_hybrid(
        0.2, steps=6, overlap=wide, alternate_blocks=_B, mps_from=choice["mps_from"]
    )
    np.testing.assert_allclose(hybrid.joint_occupations, fixed[6].joint_occupations, atol=1e-12)


def test_distance_score_uses_width_changes_inside_and_both_rank_increments_outside():
    from pepsy.optimizers.ccs.fermionic_mps import _switch
    from pepsy.optimizers import FermionicCoreResult

    # A single spin channel per distance suffices to distinguish the three
    # candidates. Include a late layout disagreement at distance three.
    def source(a, b, c):
        joint = np.zeros((8, 8))
        joint[0, 2::2] = joint[2::2, 0] = (a, b, c)
        return FermionicCoreResult(tuple(range(4)), np.zeros(8), joint, {})

    pos = np.arange(8) // 2
    distances = abs(pos[:, None] - pos)
    zero = source(0, 0, 0)
    ranks = [(source(5, 0, 0), zero), (zero, zero), (source(0, 2, 2), source(0, 2, -2))]
    cut, costs = _switch(source(1, 3, 7), zero, ranks, distances, 3)
    # Width squares are 1, 9, 49. The MPS squares are 25, 4, 16.
    # The symmetric entries contribute twice.
    assert costs == (90, 42, 52)
    assert cut == 2
    assert _switch(zero, zero, [(zero,)] * 3, distances, 3)[0] == 3


def test_adaptive_stops_at_first_stable_rank_and_checks_both_inputs(monkeypatch):
    model = _mps(chi=16)
    opts = dict(overlap=_overlap(5), smaller_overlap=_overlap(4), lower_chis=[2, 4, 8])
    for invalid in (
        dict(smaller_overlap=_overlap(5)),
        dict(smaller_overlap=_overlap(3, U=0)),
        dict(full_fallback=_overlap(4)),
        dict(full_fallback=_overlap(6, t=0)),
        dict(lower_chis=[4, 4]),
        dict(check_cutoff=1e-4),
    ):
        with pytest.raises(ValueError):
            model.run_adaptive_hybrid(0.2, **{**opts, **invalid})
    ranks = []
    run = FermionicMpsSimulator.run_trajectory

    def count(self, *args, **kwargs):
        ranks.append(self.chi)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(FermionicMpsSimulator, "run_trajectory", count)
    rows, report = model.run_adaptive_hybrid(0, steps=0, **opts)
    assert ranks == [2, 4, 8]
    assert report["stable"] and report["fallback_steps"] == ()
    assert rows[0].info["mps_from"] == 4
    assert report["hybrid"][0] is rows.pop(0)
    assert 0 in report["hybrid"]


@pytest.mark.parametrize("name", ["overlap", "smaller_overlap", "full_fallback"])
def test_invalid_sector_argument_identifies_input(name):
    options = dict(overlap=_overlap(5), smaller_overlap=_overlap(4), lower_chis=[2, 4])
    options[name] = object()
    with pytest.raises(TypeError, match=name):
        _mps().run_adaptive_hybrid(0.2, **options)


def test_adaptive_cli_separates_reference_and_fallback(tmp_path):
    from examples.ccs_hubbard_adaptive import study

    dest = tmp_path / "adaptive.npz"
    rows = list(study(6, [4, 5], [2, 4, 8], 4, 1e-7, False, "full", dest, 1024, "native"))
    assert rows[-1]["full_sector"] and not rows[-1]["stable"] and rows[-1]["accurate"]
    with np.load(dest, allow_pickle=False) as data:
        assert data["mps_backend"] == "symmray" and data["mps_array_backend"] == "numpy"
        assert data["overlap_backend"] == "numpy"
        assert data["fallback_steps"][-1] == 4
        assert data["source"].tolist() == ["hybrid" if ok else "overlap" for ok in data["stable"]]
        assert data["joint_occupations"].shape == (5, 12, 12)
        assert not np.allclose(data["raw_joint_occupations"][-1], data["joint_occupations"][-1])


def test_adaptive_mps_placement_is_independent_of_the_overlap(tmp_path):
    pytest.importorskip("torch")
    from examples.ccs_hubbard_adaptive import study

    dest = tmp_path / "adaptive-torch.npz"
    rows = list(study(
        4, [2, 3], [2, 4, 8], 1, 1e-3, False, "full", dest, 1024,
        mps_backend="torch-cpu", mps_dtype="complex64",
    ))
    assert len(rows) == 2
    with np.load(dest, allow_pickle=False) as data:
        assert data["mps_array_backend"] == "torch" and data["mps_device"] == "cpu"
        assert data["mps_dtype"] == "complex64"
        assert data["overlap_backend"] == "numpy" and data["overlap_dtype"] == "complex128"


def test_adaptive_cli_protects_its_reference_before_evolution(tmp_path, monkeypatch):
    from examples.ccs_hubbard_adaptive import study

    def unexpected(*args, **kwargs):
        pytest.fail("a reference collision should fail before evolution")

    monkeypatch.setattr(FermionicMpsSimulator, "run_adaptive_hybrid", unexpected)
    ref = tmp_path / "exact.npz"
    ref.write_bytes(b"original")
    for dest in (ref, ref.with_suffix("")):
        with pytest.raises(ValueError, match="output and reference"):
            list(study(6, [4, 5], [2, 4, 8], 4, 1e-7, False, ref, dest, 1024))
        assert ref.read_bytes() == b"original"
