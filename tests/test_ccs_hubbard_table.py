"""Offline tests for the fixed 60-site TDVP comparison."""

import pickle
import sys

import numpy as np
import pytest

from examples import ccs_hubbard_table
from examples.ccs_hubbard_table import _series, observables, references, trajectory


def test_public_archive_format_and_spin_labels(tmp_path):
    first, second = np.arange(30, dtype="<f8"), -np.arange(30, dtype="<f8")
    payload = pickle.dumps({(0, "down", 3, "up"): first, (1, "up", 2, "down"): second}, protocol=4)
    result = dict(_series(payload, 2, 30))
    assert set(result) == {(1, 6), (2, 5)}
    np.testing.assert_array_equal(result[1, 6], first)
    np.testing.assert_array_equal(result[2, 5], second)
    path = tmp_path / "Archive.zip"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Archive.zip"):
        references(path)


def test_score_matches_table_iii_read_window_and_normalization(tmp_path):
    path = tmp_path / "run.npz"
    n = np.tile([0, 1, 1, 0], 30)
    joint = np.broadcast_to(np.outer(n, n), (31, 120, 120)).astype(float)
    joint[26, 0, 1] = joint[26, 1, 0] = 0.25
    joint[27:] = 0
    args = dict(case="chain60", sites=np.arange(60), time=0.2 * np.arange(31))
    np.savez(path, joint_occupations=joint, **args)
    ms, spin, d, local_d, occupation, pairs, cov = observables(trajectory(path))
    np.testing.assert_array_equal(ms, np.ones(26))
    np.testing.assert_array_equal(spin[0], np.tile([-1, 1], 30))
    assert d[-1] == pytest.approx(0.25 / 60)
    assert local_d[-1, 0] == 0.25 and occupation.shape == (26, 120)
    assert pairs.shape == cov.shape == (26, 7140)
    assert np.count_nonzero(cov) == 1 and cov[-1, 0] == 0.25
    args["time"][26] += 0.2
    np.savez(path, joint_occupations=joint, **args)
    with pytest.raises(ValueError, match="chain60"):
        trajectory(path)


def test_score_rejects_corrupted_inputs_but_keeps_signed_moments(tmp_path):
    path = tmp_path / "moments.npz"
    n = np.tile([0, 1, 1, 0], (27, 30))
    joint = n[:, :, None] * n[:, None, :].astype(float)
    args = dict(case="chain60", sites=np.arange(60), time=0.2 * np.arange(27), occupations=n)
    joint[1, 1, 0] = joint[1, 0, 1] = -0.01
    np.savez(path, joint_occupations=joint, **args)
    assert trajectory(path)[0, 0, 1] == -0.01
    np.savez(path, joint_occupations=joint + 1j, **args)
    with pytest.raises(ValueError, match="chain60"):
        trajectory(path)
    joint[1, 1, 0] = 0
    np.savez(path, joint_occupations=joint, **args)
    with pytest.raises(ValueError, match="symmetric"):
        trajectory(path)
    joint[1, 1, 0] = -0.01
    n[2, 0] = 1
    np.savez(path, joint_occupations=joint, **args)
    with pytest.raises(ValueError, match="diagonal"):
        trajectory(path)
    joint[0, 1, 2] = joint[0, 2, 1] = 0
    np.savez(path, joint_occupations=joint, **args)
    with pytest.raises(ValueError, match="chain60"):
        trajectory(path)


def test_score_projection_and_raw_archive_independently(tmp_path):
    path = tmp_path / "reconstructed.npz"
    n = np.tile([0, 1, 1, 0], (27, 30))
    joint = n[:, :, None] * n[:, None, :].astype(float)
    args = dict(
        case="chain60",
        sites=np.arange(60),
        time=0.2 * np.arange(27),
        occupations=n,
        joint_occupations=joint,
    )
    np.savez(path, **args)
    with pytest.raises(ValueError, match="No raw"):
        trajectory(path, raw=True)
    raw = joint.copy()
    raw[1, 1, 0] = raw[1, 0, 1] = -0.02
    np.savez(path, raw_joint_occupations=raw, raw_occupations=n, **args)
    assert trajectory(path)[0, 0, 1] == 0
    assert trajectory(path, raw=True)[0, 0, 1] == -0.02
    np.savez(path, raw_joint_occupations=raw, raw_occupations=1 - n, **args)
    with pytest.raises(ValueError, match="diagonal"):
        trajectory(path, raw=True)


def test_include_raw_scores_both_hybrid_inputs(tmp_path, monkeypatch, capsys):
    path = tmp_path / "hybrid.npz"
    n = np.tile([0, 1, 1, 0], (27, 30))
    joint = n[:, :, None] * n[:, None, :].astype(float)
    mps = joint.copy()
    mps[1, 0, 1] = mps[1, 1, 0] = 0.012
    np.savez(
        path,
        case="chain60",
        sites=np.arange(60),
        time=0.2 * np.arange(27),
        joint_occupations=joint,
        overlap_joint_occupations=joint,
        mps_joint_occupations=mps,
    )
    monkeypatch.setattr(ccs_hubbard_table, "references", lambda p: (joint[1:], joint[1:]))
    monkeypatch.setattr(sys, "argv", ["score", "Archive.zip", str(path), "--include-raw"])
    ccs_hubbard_table.main()
    rows = capsys.readouterr().out.splitlines()
    assert [row.split(",")[0] for row in rows[-3:]] == [
        "hybrid.npz",
        "hybrid.npz (overlap)",
        "hybrid.npz (mps)",
    ]
    assert float(rows[-2].split(",")[-1]) == 0
    assert float(rows[-1].split(",")[-1]) > 0
