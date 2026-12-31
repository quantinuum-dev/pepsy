"""Offline checks for the published vacancy and square time series."""

import json
import sys

import numpy as np
import pytest

from examples import ccs_hubbard_dynamics as dynamics
from examples.ccs_hubbard import quench
from pepsy.optimizers import FermionicCoreResult


def test_publication_grids_are_distinct():
    np.testing.assert_allclose(dynamics.times("chain60-hole"), np.arange(31) * 0.2)
    np.testing.assert_array_equal(dynamics.times("chain60"), dynamics.times("chain60-hole"))
    np.testing.assert_allclose(dynamics.times("square6-F4"), [1.2])
    for family in ("F0", "F1", "F2"):
        np.testing.assert_allclose(dynamics.times(f"square6-{family}"), np.arange(7) * 0.2)
    for case in ("square6-F3", "square4-F2", "square4-full"):
        np.testing.assert_allclose(
            dynamics.times(case), [0, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9, 1.0, 1.2]
        )
    with pytest.raises(ValueError, match="Unknown"):
        dynamics.times("chain16")


def test_controlled_square_sweep_uses_all_families(monkeypatch):
    from examples import ccs_hubbard_square as square

    calls = []

    def small(case, width, cap, *, family, device):
        calls.append((width, family))
        return quench(case, 2, device=device)

    monkeypatch.setattr(square, "quench", small)
    records = list(square.study(times=[0.2, 0.4]))
    assert calls == [(16, None), *((None, f"F{i}") for i in range(5))]
    assert [r["time"] for r in records] == [0.2] * 5 + [0.4] * 5
    for row in records:
        assert row["max_change"] == (None if row["family"] == "F0" else 0)
        assert row["max_error"] == row["staggered_spin_error"] == 0


def test_second_moment_includes_diagonal_and_holon_distance_is_unnormalized():
    sites = tuple(np.ndindex(4, 4))
    n = np.array([(1, 0) if sum(p) % 2 == 0 else (0, 1) for p in sites], float)
    n[sites.index((1, 1))] = 0
    # Move one fermion onto an occupied neighbor. The new hole is at
    # squared distance 5, and only 13 sites retain a nonzero local spin.
    n[sites.index((3, 2))] = 0
    n[sites.index((3, 3))] = 1
    row = FermionicCoreResult(sites, n.ravel(), np.outer(n, n), {})
    result = dynamics.square_observables([row])[:, 0]
    np.testing.assert_allclose(result, [1 / 16, np.sqrt(5), 13 / 16, (13 / 16) ** 2])


@pytest.mark.parametrize("case", ["chain60", "chain60-hole", "square4-F2", "square4-full"])
def test_save_and_reload_raw_moments(monkeypatch, tmp_path, case, capsys):
    # Use the real circuit and time grid with a small cover for the CPU check.
    def small(lattice, width, cap, *, family=None, device):
        if case.startswith("chain"):
            assert (width, family) == (14, None)
        elif case == "square4-full":
            assert (width, family, cap) == (16, None, 2**28)
        else:
            assert (width, family) == (None, "F2")
        return quench(lattice, 2, device=device)

    monkeypatch.setattr(dynamics, "quench", small)
    path = tmp_path / "run.npz"
    rows, cost = dynamics.simulate(case, "cpu", path)
    json.dumps(cost, allow_nan=False)
    assert cost["statevector_bytes"] > 0
    loaded = dynamics.load_rows(case, path)
    for row, original in zip(loaded, rows, strict=True):
        np.testing.assert_array_equal(row.joint_occupations, original.joint_occupations)
        np.testing.assert_array_equal(row.occupations, original.occupations)
    if case.startswith("chain"):
        vacancy = int(case == "chain60-hole")
        assert rows[0].holon_density[29] == vacancy
        np.testing.assert_allclose(
            rows[-1].occupations.reshape(-1, 2).sum(axis=0), [30 - vacancy, 30]
        )
    else:
        # Restart at t/3 for each point, including the two extra Figure 7 times.
        model, _ = quench("square4", 2)
        initial = model.run(0, steps=3)
        np.testing.assert_array_equal(rows[0].joint_occupations, initial.joint_occupations)
        assert cost["evolutions"] == 8 * cost["distinct_circuits"]
        np.testing.assert_allclose(rows[2].occupations, model.run(0.1, steps=3).occupations)
        np.testing.assert_allclose(rows[6].occupations, model.run(0.3, steps=3).occupations)
    monkeypatch.setattr(sys, "argv", ["runner", case, "--archive", str(path)])
    dynamics.main()
    assert json.loads(capsys.readouterr().out)["time"] == dynamics.times(case).tolist()
    with np.load(path) as source:
        original = dict(source)
    for key in ("sites", "time", "occupations"):
        np.savez(path, **{**original, key: original[key][::-1]})
        with pytest.raises(ValueError, match="Invalid"):
            dynamics.load_rows(case, path)
    # Swapping spin labels leaves the diagonal and pair symmetry intact.
    modes = np.arange(original["occupations"].shape[1]) ^ 1
    np.savez(
        path,
        **{
            **original,
            "occupations": original["occupations"][:, modes],
            "joint_occupations": original["joint_occupations"][:, modes][:, :, modes],
        },
    )
    with pytest.raises(ValueError, match="Invalid"):
        dynamics.load_rows(case, path)
    with pytest.raises(ValueError, match="arXiv"):
        dynamics.compare(case, rows, path)


def test_marker_translations_and_subbyte_palette_cells():
    generic = pytest.importorskip("pypdf.generic")
    obj = generic.DecodedStreamObject()
    obj.set_data(b"1 0 0 1 12 30 cm /M0 Do 1 0 0 1 2 -4 cm /M0 Do 1 0 0 1 4 7 cm /M1 Do")
    offsets = dynamics._markers(obj)
    np.testing.assert_array_equal(offsets["/M0"], [30, 26])
    np.testing.assert_array_equal(offsets["/M1"], [7])
    # Three pixels per row. Both the high and low nibble occur, then padding.
    palette = np.arange(12, dtype=np.uint8).reshape(4, 3)
    obj.set_data(bytes([0x12, 0x30, 0x20, 0x10]))
    obj[generic.NameObject("/Width")] = generic.NumberObject(3)
    obj[generic.NameObject("/Height")] = generic.NumberObject(2)
    obj[generic.NameObject("/BitsPerComponent")] = generic.NumberObject(4)
    obj[generic.NameObject("/DecodeParms")] = generic.DictionaryObject()
    obj[generic.NameObject("/ColorSpace")] = generic.ArrayObject(
        [generic.NullObject()] * 3 + [generic.ByteStringObject(palette.tobytes())]
    )
    form = {"/Resources": {"/XObject": {"/I1": obj}}}
    np.testing.assert_array_equal(dynamics._cells(form, 1, 2, 3), palette[[[1, 2, 3], [2, 0, 1]]])


def test_paper_color_limits_include_both_central_bins_and_clipped_values():
    pytest.importorskip("matplotlib")
    values = np.array([-0.11, -0.0001, 0.0001, 0.11])
    rgb = dynamics._rgb(values, 0.1, dynamics.DOUBLON_COLORS)
    lo, hi = dynamics._bounds(rgb, dynamics.DOUBLON_COLORS, 0.1)
    np.testing.assert_array_equal(rgb[1], rgb[2])
    assert np.all(lo <= values) and np.all(values <= hi)
    assert lo[0] == -np.inf and hi[-1] == np.inf
    with pytest.raises(ValueError, match="Unrecognized"):
        dynamics._bounds(np.array([[0, 0, 0]]), dynamics.SPIN_COLORS, 1)
