"""Check observed rank stability against a fresh cutoff and the full circuit."""

import csv
from io import StringIO
import sys

import numpy as np
import pytest

from examples.ccs_hubbard_convergence import discrepancy, main, partition, study
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator


_CHAIN = dict(initial_state=[(0, 1), (1, 0)] * 3, t=1, U=-2, formula="mirrored")
_PAIRS = partition(6, "pairs")


def test_cutoff_probe_rejects_rank_plateau_and_keeps_primary_estimate():
    pytest.importorskip("symmray")
    model = FermionicMpsSimulator(**_CHAIN, blocks=_PAIRS, chi=64, cutoff=1e-4)
    saved = model.run(0.2, steps=3)
    optimizer = model.optimizer
    opts = dict(steps=3, lower_chis=[16, 32], read_steps=(1, 3), atol=1e-3)
    _, original = model.run_convergence(0.2, **opts)
    rows, checked = model.run_convergence(0.2, **opts, check_cutoff=1e-14)
    assert model.optimizer is optimizer and model.info == saved.info
    assert original["stable"] and "cutoff_check" not in original
    assert original["history"] == checked["history"]
    comparison = checked["cutoff_check"]
    assert comparison["stable_before_check_by_step"] == original["stable_by_step"]
    assert comparison["cutoff"] == 1e-14
    assert not checked["stable"] and checked["stable_by_step"] == {1: True, 3: False}
    # Every inter-block Schmidt rank fits under 16 here. The fixed cutoff
    # keeps fewer states and yields identical estimates at all three ranks.
    assert checked["history"][64][3]["max_change"] == 0
    np.testing.assert_array_equal(rows[3].joint_occupations, saved.joint_occupations)
    exact = FermionicCoreSimulator(**_CHAIN, core_size=6).run(0.2, steps=3)
    error = discrepancy(saved, exact)
    assert error["max_error"] > 3e-3
    check = comparison["by_step"][3]
    assert check["max_change"] == pytest.approx(error["max_error"], abs=1e-11)
    assert check["pair_rms_change"] == pytest.approx(error["pair_rmse"], abs=1e-11)
    assert check["layout_spread"] is None


def test_probe_measures_each_layout_and_checks_tighter_spread():
    pytest.importorskip("symmray")
    alt = partition(6, "shifted")
    model = FermionicMpsSimulator(**_CHAIN, blocks=_PAIRS, chi=8, cutoff=1e-3)
    rows, report = model.run_convergence(
        0.2, steps=3, lower_chis=(4, 6), alternate_blocks=alt, check_cutoff=0
    )
    assert rows[3].info["cutoff"] == 1e-3
    change = report["cutoff_check"]["by_step"][3]
    tight, expected = [], []
    for blocks in (_PAIRS, alt):
        a, b = (
            FermionicMpsSimulator(**_CHAIN, blocks=blocks, chi=8, cutoff=c).run(0.2, steps=3)
            for c in (1e-3, 0)
        )
        tight.append(b)
        expected.append(discrepancy(a, b))
    assert change["peak_bonds"] == tuple(r.info["peak_step_bond"] for r in tight)
    assert change["max_change"] == pytest.approx(max(e["max_error"] for e in expected))
    assert change["pair_rms_change"] == pytest.approx(max(e["pair_rmse"] for e in expected))
    assert change["layout_spread"] == pytest.approx(discrepancy(*tight)["max_error"])


def test_probe_rejects_invalid_or_non_decreasing_cutoff_before_replay():
    pytest.importorskip("symmray")
    model = FermionicMpsSimulator(**_CHAIN, blocks=_PAIRS, chi=8, cutoff=1e-5)
    for cutoff in (-1, True, False, "1e-6", np.inf, np.nan, 1e-5, 1e-3):
        with pytest.raises(ValueError, match="check_cutoff"):
            model.run_convergence(0.2, lower_chis=[2, 4], check_cutoff=cutoff)


def test_width_checks_use_two_changes_and_distinct_pairs(capsys, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["study", "--length", "6", "--steps", "2", "--widths", "2", "3", "5", "--layouts"],
    )
    main()
    rows = list(csv.DictReader(StringIO(capsys.readouterr().out)))
    assert [r["step"] for r in rows] == ["1", "2"] * 3
    assert rows[0]["max_change"] == rows[2]["stable"] == ""
    assert rows[-1]["stable"] == str(max(float(rows[i]["max_change"]) for i in (3, 5)) <= 1e-3)
    candidate = FermionicCoreSimulator(**_CHAIN, core_size=5).run(0.2, steps=2)
    target = FermionicCoreSimulator(**_CHAIN, core_size=6).run(0.2, steps=2)
    delta = candidate.joint_occupations - target.joint_occupations
    pair_error = np.linalg.norm(np.tril(delta, -1)) / np.sqrt(66)
    assert float(rows[-1]["pair_rmse"]) == pytest.approx(pair_error)
    staggered = np.tile([-1, 1], 3) @ (candidate.spin_density - target.spin_density) / 6
    assert float(rows[-1]["staggered_error"]) == pytest.approx(abs(staggered))


def test_study_uses_the_requested_layout_and_terminal_rank():
    pytest.importorskip("symmray")
    assert partition(8, "outer3") == ((0, 1, 2), (3, 4), (5, 6, 7))
    assert partition(8, "center4") == ((0,), (1,), (2, 3, 4, 5), (6,), (7,))
    loose, tight = study(6, -2, 1, [], ["pairs"], [64], [1e-4, 1e-14], 1e-5)
    assert loose["stable_before_check"] and not loose["stable"] and not loose["accurate"]
    assert loose["cutoff_change"] == pytest.approx(loose["max_error"], abs=1e-11)
    assert tight["stable"] and tight["accurate"] and tight["cutoff_change"] is None
    assert tight["layout"] == "pairs" and tight["width"] == 2 and tight["chi"] == 64
    with pytest.raises(ValueError, match="widths"):
        list(study(6, -2, 1, [3, 2], [], [16], [1e-14], 1e-3))


def test_center_block_reaches_exact_limit_at_the_one_site_rank():
    pytest.importorskip("symmray")
    # One spinful site lies outside each cut. Both Schmidt ranks fit in four.
    model = FermionicMpsSimulator(**_CHAIN, blocks=partition(6, "center4"), chi=4, cutoff=0)
    result = model.run(0.2, steps=3)
    exact = FermionicCoreSimulator(**_CHAIN, core_size=6).run(0.2, steps=3)
    assert result.info["peak_step_bond"] == 4
    np.testing.assert_allclose(
        result.joint_occupations, exact.joint_occupations, atol=2e-12, rtol=0
    )


def test_archive_matches_fresh_sweep_and_rejects_other_circuits(tmp_path):
    reference = tmp_path / "reference.npz"
    model = FermionicCoreSimulator(**_CHAIN, core_size=6)
    rows = model.run_trajectory(0.2, steps=3, read_steps=range(4)).values()
    archive = dict(
        case="chain6",
        sites=np.arange(6),
        core_size=6,
        estimator="overlap",
        dtype="complex128",
        time=np.arange(4) * 0.2,
        occupations=[row.occupations for row in rows],
        joint_occupations=[row.joint_occupations for row in rows],
    )
    np.savez(reference, **archive)

    def sweep(interaction=-2, **kwargs):
        return list(study(6, interaction, 2, [3, 4, 5], [], [16], [1e-14], 1e-3, **kwargs))

    assert sweep(reference=reference) == sweep()
    with pytest.raises(ValueError, match="matching chain"):
        sweep(8, reference=reference)
    for key, replacement in (("case", "chain60"), ("time", np.arange(4) * 0.25)):
        np.savez(reference, **{**archive, key: replacement})
        with pytest.raises(ValueError, match="matching chain"):
            sweep(reference=reference)
    for key in ("occupations", "joint_occupations"):
        archive[key][0] = archive[key][1]
    np.savez(reference, **archive)
    with pytest.raises(ValueError, match="matching chain"):
        sweep(reference=reference)
