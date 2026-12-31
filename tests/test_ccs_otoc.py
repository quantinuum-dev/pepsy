"""Independent physical-frame echoes, correlated contacts and cut insertions."""

import numpy as np
import pytest

from pepsy.operators import rx, ry, rz
from pepsy.optimizers import OtocCoreSimulator, OtocResult


X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
I = np.eye(2)


def test_swap_frame_echo_against_dense_physical_powers():
    phase = np.diag(np.exp(1j * np.array([0.2, 1.7, 1.9, -0.33])))
    gate = phase[[0, 2, 1, 3]]
    gates = [
        (rx(0.4), 0),
        (ry(1.2), 1),
        (gate, (0, 1)),
        (rz(-0.8), 0),
        (rx(-0.9), 1),
        (gate, (1, 2)),
        (ry(0.7), 2),
    ]
    u = (
        np.kron(np.eye(4), ry(0.7))
        @ np.kron(I, gate)
        @ np.kron(np.kron(rz(-0.8), rx(-0.9)), I)
        @ np.kron(gate, I)
        @ np.kron(np.kron(rx(0.4), ry(1.2)), I)
    )
    b = u.conj().T @ np.kron(X, np.kron(I, X)) @ u
    m = np.kron(I, np.kron(Z, I))
    sim = OtocCoreSimulator(3, gates, probe=1, butterfly=(0, 2), core=(2, 0, 1))
    assert sim.final_labels == (1, 2, 0)
    out = sim.run()
    for power in (2, 4):
        expected = np.linalg.matrix_power(b @ m, power)[0, 0]
        assert out[f"c{power}"] == pytest.approx(expected, abs=1e-13)
    assert abs(out["c2"]) < 0.99


def test_cluster_memory_and_conditional_echo():
    # Prepare a Bell pair. Measuring either bath spin determines both
    # later signs, even at contacts with a different physical endpoint.
    gates = [
        ("H", 1),
        ("H", 2),
        ("CZ", 1, 2),
        ("H", 2),
        ("ry", 0.6, 0),
        ("rzz", 0.8, 0, 1),
        ("rzz", 0.3, 2, 0),
        ("rzz", 0.2, 1, 0),
        ("rz", 0.4, 0),
    ]
    sim = OtocCoreSimulator(3, gates, probe=0, butterfly=0, core_size=1, bath_clusters=[(1, 2)])
    out = sim.run(histories=8, seed=12)
    assert sim.core == (0,)
    signs = np.array([[s for _, _, s in h] for h in out["contacts"]])
    np.testing.assert_array_equal(signs[:, 0], signs[:, 1])
    np.testing.assert_array_equal(signs[:, 0], signs[:, 2])
    assert signs.sum() == 0
    for sample, sign in zip(out["samples"], signs[:, 0]):
        u = rz(0.4 + sign * 1.3) @ ry(0.6)
        bm = u.conj().T @ X @ u @ Z
        np.testing.assert_allclose(sample, [(bm @ bm)[0, 0], (bm @ bm @ bm @ bm)[0, 0]], atol=1e-13)
    assert np.ptp(out["samples"][:, 0]) > 0.01
    # Project the two bath qubits separately at their mutual contact.
    separate = OtocCoreSimulator(3, gates, probe=0, butterfly=0, core_size=1)
    contacts = separate.run(histories=4)["contacts"]
    assert all(len(h) == 5 and h[0][0] == h[1][0] == 2 for h in contacts)


def test_pauli_pair_diagonal_and_seeded_sampling():
    gates = [("ry", 0.4, 0), ("rz", 0.9, 0), ("rx", 1.5, 0)]
    sim = OtocCoreSimulator(1, gates, probe=0, butterfly=0)
    result = sim.run(seed=14, cut=1, pauli_pairs=24)
    rng = np.random.default_rng(np.random.SeedSequence(14).spawn(2)[1])
    matrices = [I, X, 1j * X @ Z, Z]
    u = ry(0.4)
    v = rx(1.5) @ rz(0.9)
    twisted = [u.conj().T @ p @ v.conj().T @ X @ v @ p @ u for p in matrices]
    terms = []
    for _ in range(24):
        a, b = (twisted[i] for i in rng.integers(4, size=2))
        terms.append((a @ Z @ b @ Z @ b @ Z @ a)[0, 0])
    assert result["c4_diag"] == pytest.approx(np.mean(terms), abs=1e-13)
    assert result["c4_off"] == pytest.approx(result["c4"] - np.mean(terms), abs=1e-13)
    final = sim.run(cut=len(gates), pauli_pairs=5)
    assert abs(final["c4_off"]) < 1e-13


@pytest.mark.parametrize("swap", [True, False])
@pytest.mark.parametrize("angle", [0.0, 0.37])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_local_phases_across_boundary_preserve_bath_interference_and_cut(swap, angle, dtype):
    # With zero angle, H twice leaves the bath in |0>. A spurious
    # measurement between the two gates would randomize its next contact.
    local = np.kron(rz(-angle), rz(angle)).astype(dtype)
    if swap:
        local = local[[0, 2, 1, 3]]

    def circuit(i, j, middle):
        gates = [("ry", 0.6, 0), ("H", 1), *middle, ("H", j), ("rzz", 0.8, i, j), ("rz", 0.4, i)]
        return OtocCoreSimulator(2, gates, probe=0, butterfly=i, core=(0,))

    combined = circuit(int(swap), int(not swap), [(local, (0, 1))])
    separate = circuit(0, 1, [("rz", -angle, 0), ("rz", angle, 1)])
    settings = dict(histories=8, seed=12, pauli_pairs=4)
    result = combined.run(**settings, cut=3)
    expected = separate.run(**settings, cut=4)
    for key in ("samples", "diagonal_samples"):
        np.testing.assert_allclose(
            result[key], expected[key], atol=2e-6 if dtype == np.complex64 else 1e-13, rtol=0
        )
    for (contact,), (reference,) in zip(result["contacts"], expected["contacts"], strict=True):
        assert contact == (4, 1, reference[2])
        if angle == 0:
            assert contact[2] == 1
    with pytest.raises(ValueError, match="cut"):
        combined.run(cut=7, pauli_pairs=1)


@pytest.mark.parametrize("dtype,angle", [(np.complex64, 1e-5), (np.complex128, 1e-10)])
def test_resolved_weak_phase_still_measures_bath(dtype, angle):
    gate = np.diag([1, 1, 1, np.exp(1j * angle)]).astype(dtype)
    sim = OtocCoreSimulator(2, [(gate, (0, 1))], probe=0, butterfly=0, core=(0,))
    assert sim.run()["contacts"] == (((0, 1, 1),),)


@pytest.mark.parametrize("depth", [1000, 1800])
def test_core_influence_stays_on_connected_spins(depth):
    with np.errstate(all="raise"):
        sim = OtocCoreSimulator(5, [("CZ", 4, 3)] * depth, probe=4, butterfly=4, core_size=2)
    assert sim.core == (3, 4)


def test_core_influence_handles_widely_separated_paths():
    # The path through 0 has exponentially less influence than the one through 3.
    gates = [("CZ", 4, 0)] + [("CZ", 4, 3)] * 2000 + [("CZ", 4, 0)]
    with np.errstate(all="raise"):
        sim = OtocCoreSimulator(5, gates, probe=4, butterfly=4, core_size=2)
    assert sim.core == (3, 4)


def test_bath_draws_are_independent_of_pauli_sampling():
    sim = OtocCoreSimulator(2, [("H", 1), ("rzz", 0.6, 1, 0)], probe=0, butterfly=0, core_size=1)
    plain = sim.run(histories=8, sampling="random", seed=37)
    sampled = sim.run(histories=8, sampling="random", seed=37, pauli_pairs=2, cut=1)
    assert plain["contacts"] == sampled["contacts"]
    np.testing.assert_array_equal(plain["samples"], sampled["samples"])
    assert "c4_diag" not in plain
    assert plain.keys() == OtocResult.__required_keys__
    assert sampled.keys() == OtocResult.__required_keys__ | OtocResult.__optional_keys__


def test_reject_invalid_models_and_sampling():
    args = dict(size=3, gates=[("iswap", 0, 1)], probe=0, butterfly=0)
    for opts in (
        dict(core=(0,)),
        dict(core_size=1),
        dict(core_size=2, bath_clusters=[(1, 2)]),
        dict(max_qubits=2),
        dict(gates=[("CNOT", 1, 2)]),
        dict(butterfly=(0, 0)),
    ):
        with pytest.raises(ValueError):
            OtocCoreSimulator(**{**args, **opts})
    sim = OtocCoreSimulator(**args, core_size=2)
    for opts in (dict(histories=3), dict(cut=1), dict(cut=2, pauli_pairs=1), dict(seed=-1)):
        with pytest.raises(ValueError):
            sim.run(**opts)
    assert sim.run(histories=3, sampling="random")["samples"].shape == (3, 2)
