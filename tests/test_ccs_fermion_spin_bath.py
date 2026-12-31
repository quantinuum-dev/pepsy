"""Independent full Fock-space checks for mobile spin environments."""

import sys

import numpy as np
import pytest
from scipy.linalg import expm

from examples import ccs_hubbard
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator

_INITIAL = [(1, 0), (0, 1), (0, 0), (1, 0), (0, 1), (1, 0)]
_T = [1.2, -0.8, 0.6, 0.9, 0.4]
_U = [2, -0.5, 1, -2.1, 0.3, 0.8]
_PHASE = [0.4, -0.2, 0.3, 0.8, -0.5]


def _dense(legs):
    # Use all bit strings of the two active legs, in spin-major order.
    # Adjacent hops along one leg have no intervening fermion parity.
    modes = [2 * i + s for s, leg in enumerate(legs) for i in leg]
    bits = (np.arange(2 ** len(modes))[:, None] >> np.arange(len(modes))) & 1
    state = np.all(bits == np.ravel(_INITIAL)[modes], axis=1).astype(complex)
    potential = np.zeros(len(state))
    density = np.broadcast_to(np.mean(_INITIAL, axis=0), (len(state), 6, 2)).copy()
    layers = [[], []]
    for k, m in enumerate(modes):
        i, s = divmod(m, 2)
        density[:, i, s] = bits[:, k]
        if i + 1 not in legs[s]:
            continue
        hop = -_T[i] * np.exp(1j * _PHASE[i])
        gate = expm(-0.23j * np.array([[0, hop], [hop.conjugate(), 0]]))
        a = np.flatnonzero((bits[:, k] == 1) & (bits[:, k + 1] == 0))
        pair = np.array([a, a ^ (3 << k)])
        layers[(i + s) % 2].append((pair, gate))
    for i in set(legs[0]) | set(legs[1]):
        potential += _U[i] * density[:, i].prod(axis=1)
    for step in range(3):
        for pair, gate in layers[step % 2]:
            state[pair] = gate @ state[pair]
        state *= np.exp(-0.23j * potential)
        for pair, gate in layers[1 - step % 2]:
            state[pair] = gate @ state[pair]
    prob = np.abs(state) ** 2
    mean = prob @ bits
    return modes, bits.T @ (prob[:, None] * bits) - np.outer(mean, mean)


def _cover(sites, width):
    windows = [sites[i : i + width] for i in range(len(sites) - width + 1)]
    yield from ((w, 1) for w in windows)
    yield from ((w[1:], -1) for w in windows[:-1])


def test_nested_covariance_against_dense_unequal_fillings_and_mirrored_layers():
    sim = FermionicCoreSimulator(
        _INITIAL, core_size=3, t=_T, U=_U, peierls_angle=_PHASE, formula="mirrored"
    )
    base = sim.run(0.23, steps=3)
    expected = base.covariance
    for width in (4, 5):
        for outer, a in _cover(range(6), width):
            for inner, b in _cover(outer, 3):
                for legs in ((outer, inner), (inner, outer)):
                    modes, covariance = _dense(legs)
                    expected[np.ix_(modes, modes)] += a * b * covariance / 2
    expected /= 3
    expected += np.outer(base.occupations, base.occupations)
    np.fill_diagonal(expected, base.occupations)
    rows = sim.run_spin_bath(0.23, steps=3, bath_sites=2, read_steps=iter([3, 0, 3]))
    assert list(rows) == [0, 3] and sim.info == rows[3].info
    np.testing.assert_array_equal(rows[0].joint_occupations, np.outer(_INITIAL, _INITIAL))
    np.testing.assert_array_equal(rows[3].occupations, base.occupations)
    np.testing.assert_allclose(rows[3].joint_occupations, expected, atol=2e-14, rtol=0)
    assert rows[3].info["bath_sites"] == 2
    assert rows[3].info["distinct_bath_circuits"] > 0


def _chain(**opts):
    return FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 3, core_size=4, t=1, U=-2, formula="mirrored", **opts
    )


def test_projection_and_ket_cap_before_evolution(monkeypatch):
    row = _chain().run_spin_bath(0.2, steps=4, bath_sites=2)[4]
    assert row.info["statevector_bytes"] == 20 * 6 * 16
    assert row.info["estimator"] == "spin-bath"
    fixed = row.project_covariance(preserve_doublons=True)
    assert fixed.info["estimator"] == "projected-spin-bath"
    np.testing.assert_array_equal(fixed.double_occupancy, row.double_occupancy)
    np.testing.assert_allclose(fixed.diagnostics()["number_variances"], 0, atol=1e-11)
    with pytest.raises(ValueError, match="raw overlap"):
        row.overlap_diagnostics()

    def unexpected(*args, **kwargs):
        pytest.fail("sector capacity must be checked before any evolution")

    monkeypatch.setattr(FermionicCoreSimulator, "_overlap", unexpected)
    with pytest.raises(ValueError, match="120 amplitudes"):
        _chain(max_sector_size=119).run_spin_bath(0.2, bath_sites=2)
    for invalid in (0, 3, -1):
        with pytest.raises(ValueError, match="bath_sites"):
            _chain().run_spin_bath(0.2, bath_sites=invalid)
    with pytest.raises(TypeError, match="bath_sites"):
        _chain().run_spin_bath(0.2, bath_sites=True)
    with pytest.raises(ValueError, match="native storage"):
        _chain(storage="int12").run_spin_bath(0.2)
    with pytest.raises(ValueError, match="interval cover"):
        _chain(regions=[(0, 1, 2, 3), (2, 3, 4, 5)]).run_spin_bath(0.2)
    square = FermionicCoreSimulator(
        _INITIAL, core_size=4, t=1, U=-2, lattice=ClusterLattice.square(2, 3)
    )
    with pytest.raises(ValueError, match="open chain"):
        square.run_spin_bath(0.2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_spin_bath_precision(device, dtype):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount() or cp.cuda.runtime.is_hip:
                pytest.skip("CUDA unavailable")
        except RuntimeError:
            pytest.skip("CUDA unavailable")
    expected = _chain().run_spin_bath(0.2, steps=5)[5]
    row = _chain(device=device, dtype=dtype).run_spin_bath(0.2, steps=5)[5]
    assert row.info["dtype"] == dtype
    assert row.info["statevector_bytes"] == 10 * 6 * np.dtype(dtype).itemsize
    assert row.compare(expected)["max_error"] < (2e-6 if dtype == "complex64" else 2e-14)
    wider = _chain(device=device, dtype=dtype).run_spin_bath(0.2, steps=5, density_width=5)[5]
    target = _chain().run_spin_bath(0.2, steps=5, density_width=5)[5]
    assert wider.compare(target)["max_error"] < (2e-6 if dtype == "complex64" else 2e-14)
    assert wider.info["statevector_bytes"] == 100 * np.dtype(dtype).itemsize


@pytest.mark.parametrize("density", [False, True])
def test_spin_bath_archive(monkeypatch, tmp_path, capsys, density):
    output = tmp_path / "bath.npz"
    args = ["quench", "--core-size", "4", "--bath-sites", "1", "--output", str(output)]
    if density:
        args.extend(["--density-width", "5"])
    monkeypatch.setattr(sys, "argv", args)
    ccs_hubbard.main()
    capsys.readouterr()
    with np.load(output) as data:
        assert data["bath_sites"] == 1
        if density:
            assert data["estimator"] == "density-spin-bath"
            assert data["statevector_bytes"] == 100 * 16
            assert data["density_width"] == 5
            assert data["density_max_change"].shape == (31,)
            assert data["density_max_change"][0] == 0
        else:
            assert data["estimator"] == "spin-bath"
            assert data["statevector_bytes"] == 60 * 16
            assert "density_width" not in data and "density_max_change" not in data
        assert data["joint_occupations"].shape == (31, 32, 32)


@pytest.mark.parametrize("bath", [False, True])
@pytest.mark.parametrize("formula", ["mirrored", "symmetric"])
def test_independent_density_cover_preserves_doublons_and_offsite_covariance(bath, formula):
    args = dict(initial_state=_INITIAL, t=_T, U=_U, peierls_angle=_PHASE, formula=formula)
    sim = FermionicCoreSimulator(**args, core_size=3)
    run = sim.run_spin_bath if bath else sim.run_trajectory
    original = run(0.23, steps=4)[4]
    rows = run(0.23, steps=4, read_steps=iter([4, 0, 2]), density_width=5)
    assert list(rows) == [0, 2, 4]
    assert sim.info == rows[4].info
    np.testing.assert_array_equal(rows[0].occupations, np.ravel(_INITIAL))
    wider = FermionicCoreSimulator(**args, core_size=5).run(0.23, steps=4)
    result = rows[4]
    assert result.info["estimator"] == ("density-spin-bath" if bath else "density-overlap")
    assert result.info["density_width"] == 5
    difference = np.max(np.abs(wider.occupations - original.occupations))
    assert difference > 1e-8
    assert result.info["density_max_change"] == pytest.approx(difference)
    np.testing.assert_allclose(result.occupations, wider.occupations, atol=3e-14, rtol=0)
    np.testing.assert_array_equal(result.joint_occupations.diagonal(), result.occupations)
    np.testing.assert_array_equal(result.double_occupancy, original.double_occupancy)
    p = np.arange(12) // 2
    mask = p[:, None] != p
    np.testing.assert_allclose(
        result.covariance[mask], original.covariance[mask], atol=2e-15, rtol=0
    )
    with pytest.raises(ValueError, match="raw overlap"):
        result.overlap_diagnostics()


def test_shared_width_reuses_circuits_and_skips_unneeded_pairs(monkeypatch):
    from pepsy.optimizers.ccs import _fermion_sector

    sim = _chain()
    reference = FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 3, core_size=5, t=1, U=-2, formula="mirrored"
    ).run(0.2, steps=4)
    lengths = []
    moments = _fermion_sector._moments

    def measured(state, up, down, xp):
        lengths.append(up.shape[1])
        return moments(state, up, down, xp)

    monkeypatch.setattr(_fermion_sector, "_moments", measured)
    row = sim.run_trajectory(0.2, steps=4, density_width=5)[4]
    assert sorted(lengths) == [3, 4]
    assert row.info["distinct_circuits"] == 3
    assert row.info["statevector_bytes"] == 100 * 16
    assert sim.statevector_bytes == 36 * 16
    np.testing.assert_allclose(row.occupations, reference.occupations, atol=2e-14, rtol=0)
    fixed = row.project_covariance(preserve_doublons=True)
    np.testing.assert_array_equal(fixed.double_occupancy, row.double_occupancy)
    np.testing.assert_allclose(fixed.diagnostics()["number_variances"], 0, atol=1e-11)


def test_density_width_checked_before_evolution(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("preflight should precede the first region solve")

    monkeypatch.setattr(FermionicCoreSimulator, "_evolve", unexpected)
    sim = _chain(max_sector_size=99)
    for run in (sim.run_trajectory, sim.run_spin_bath):
        for width in (0, 3, 4, 7):
            with pytest.raises(ValueError, match="density_width"):
                run(0.2, density_width=width)
        with pytest.raises(TypeError, match="density_width"):
            run(0.2, density_width=True)
        with pytest.raises(ValueError, match="100 amplitudes"):
            run(0.2, density_width=5)
    assert sim.info == {}
    with pytest.raises(ValueError, match="interval cover"):
        _chain(regions=[(0, 1, 2, 3), (2, 3, 4, 5)]).run_trajectory(0.2, density_width=5)


@pytest.mark.parametrize("storage", ["int12", "scaled-fp16"])
def test_packed_density_keeps_the_selected_storage(storage):
    opts = dict(storage=storage, block_size=32, repack="spin")
    out = _chain(**opts).run_trajectory(0.2, steps=4, density_width=5)[4]
    wide = FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 3, core_size=5, t=1, U=-2, formula="mirrored", **opts
    )
    assert out.info["storage"] == storage
    assert out.info["statevector_bytes"] == wide.statevector_bytes
    np.testing.assert_allclose(
        out.occupations, wide.run(0.2, steps=4).occupations, atol=1e-14, rtol=0
    )
