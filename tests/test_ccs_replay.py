"""Common Pepsy state, gate, layout and measurement contracts for OC-CCS."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import ClusterLattice, PauliMPO, rx, rzz, square_lattice_dmt_regions
from pepsy.optimizers import CoherentCoreSimulator, DmtOptimizer, MpsOptimizer, PauliDMT
from pepsy.optimizers.ccs import CoreResult
from pepsy.tensors import OneDMap, ps_to_mps


def test_chain_and_ring_inventory():
    psi = ps_to_mps(5)
    gates = [("H", 4), ("CNOT", 4, 0)]
    chain = CoherentCoreSimulator(psi, gates, core_size=3)
    assert chain.region_weights == {
        (0, 1, 2): 1,
        (1, 2, 3): 1,
        (2, 3, 4): 1,
        (1, 2): -1,
        (2, 3): -1,
    }
    assert chain.run().info["uncovered_gates"] == (1,)
    graph = ClusterLattice(5, chain.lattice.edges + ((4, 0),))
    ring = CoherentCoreSimulator(psi, gates, lattice=graph, core_size=3)
    assert ring.region_weights[(0, 3, 4)] == 1
    assert ring.region_weights[(0, 1, 4)] == 1
    assert ring.run().correlation_matrix[0, 4] == pytest.approx(1)
    branched = ClusterLattice(5, graph.edges + ((0, 2),))
    with pytest.raises(ValueError, match="Provide regions"):
        CoherentCoreSimulator(psi, gates, lattice=branched, core_size=3)


def test_grid_default_and_named_state_require_size():
    mapper = OneDMap(2, 3)
    sim = CoherentCoreSimulator("plus", mapper=mapper, core_size=3)
    assert sim.lattice.sites == tuple(mapper.build()[0].values())
    assert len(sim.lattice.edges) == 7
    with pytest.raises(ValueError, match="lattice or mapper"):
        CoherentCoreSimulator("plus", core_size=3)


def _check_moments(result, probabilities):
    n = len(result.z)
    bits = np.arange(2**n)[:, None] >> np.arange(n)[::-1]
    spins = 1 - 2 * (bits & 1)
    expected_z = probabilities @ spins
    expected_zz = (spins.T * probabilities) @ spins
    np.testing.assert_allclose(result.z, expected_z, atol=2e-12, rtol=0)
    np.testing.assert_allclose(result.correlation_matrix, expected_zz, atol=2e-12, rtol=0)
    assert result.z_sq == pytest.approx(expected_zz.mean(), abs=2e-12)
    assert result.z_mag == pytest.approx(expected_z.mean(), abs=2e-12)


def test_same_queue_across_pepsy_drivers():
    graph = ClusterLattice.square(2, 2)
    psi = ps_to_mps(4)
    zero = np.array([0.5, 0.0, 0.0, 0.5])[None, None, :]
    rho = PauliMPO.from_pauli_cores([zero] * 4)
    gates = [(("ry", 0.6), 3), ("rx", -0.4, 0), ("H", 1)]
    sim = CoherentCoreSimulator(psi, gates, lattice=graph, core_size=4)
    mps = MpsOptimizer(psi, gates, chi=1, mode="exact-batch")
    pauli = PauliDMT(rho, gates, max_bond=16)
    fit = DmtOptimizer(
        psi,
        gates,
        chi=4,
        mode="gate-exact",
        patches=((0, 1),),
        solver="dmrg",
        n_steps=0,
        contraction_opt="greedy",
    )
    extra = [(rzz(0.73), (3, 0)), ("CNOT", 3, 1), ("ry", -0.22, 2), ("rx-0.1", 1)]
    for opt in (sim, mps, pauli, fit):
        opt.add_gates(extra)
    for peer in (pauli, fit):
        for (a, i), (b, j) in zip(sim.gate_stream, peer.gate_stream, strict=True):
            assert i == j
            np.testing.assert_allclose(a.reshape(-1), b.reshape(-1))
    for k in (1, 2):
        mps.run()
        pauli.run()
        fit.run(gate_batch_size=1)
        result, info = sim.run(return_info=True)
        assert isinstance(result, CoreResult)
        snapshot = sim.state
        assert tuple(snapshot) == (graph.sites,)
        np.testing.assert_allclose(
            snapshot[graph.sites], np.asarray(mps.to_dense()).ravel(), atol=1e-12
        )
        snapshot[graph.sites][:] = 0
        np.testing.assert_allclose(sim.measure().z, result.z, atol=1e-12)
        assert sim.info == info
        assert info["gates"] == k * len(sim.gate_stream) == pauli.summary.gates
        assert info["max_norm_error"] < 1e-12
        _check_moments(result, abs(np.asarray(mps.to_dense()).ravel()) ** 2)
        _check_moments(result, abs(np.asarray(fit.to_dense()).ravel()) ** 2)
        _check_moments(result, np.diag(pauli.physical_state.to_dense()).real)


def test_repeated_and_segmented_runs_own_state_and_input():
    lattice = ClusterLattice.square(2, 3)
    psi = ps_to_mps(6, theta=0.25)
    original = np.asarray(psi.to_dense()).copy()
    gate = np.asarray(rx(0.35)).copy()
    gates = [(gate, 0), ("rzz", 0.46, 0, 3), ("CNOT", 3, 0)]
    sim = CoherentCoreSimulator(psi, gates, lattice=lattice, core_size=4, diagnostics=True)
    assert sim.info is None
    first = sim.run_trajectory(steps=3, read_steps=(1, 0, 1))
    assert list(first) == [0, 1]
    assert sim.info["step"] == 3 and sim.info["gates"] == 9
    assert first[1].info["gates"] == 3
    assert first[0].z_mag == pytest.approx(np.cos(0.5))
    np.testing.assert_array_equal(psi.to_dense(), original)
    answer = sim.measure()
    gate[:] = 0
    sim.gate_stream[0][0][:] = 0
    psi[0].data[:] = 0
    first[1].correlation_matrix[:] = 0
    answer.info["failures"]["other"] = "test"
    assert "other" not in sim.info["failures"]
    assert sim.reset() is sim
    assert sim.info is None
    sim.run()
    again = sim.run(steps=2)
    np.testing.assert_allclose(again.correlation_matrix, answer.correlation_matrix, atol=1e-14)
    assert again.info["gates"] == 9
    sim.set_gates([])
    still = sim.run()
    np.testing.assert_allclose(still.z, answer.z, atol=1e-14)
    assert sim.gate_stream == () and still.info["gates"] == 9


def test_mapper_and_dmt_regions_follow_chain_order():
    graph = ClusterLattice.square(2, 3)
    mapper = OneDMap(2, 3, mode="snake")
    forward, backward = mapper.build()
    positions = square_lattice_dmt_regions(2, 3, region_size=3, mapper=mapper)
    coords = [tuple(forward[i] for i in group) for group in positions]
    kwargs = dict(lattice=graph, core_size=3, mapper=mapper)
    sim = CoherentCoreSimulator(ps_to_mps(6), regions=positions, **kwargs)
    ref = CoherentCoreSimulator(ps_to_mps(6), regions=coords, **kwargs)
    assert sim.lattice.sites == tuple(forward.values())
    assert sim.region_weights == ref.region_weights
    # Dense gates take nested physical coordinates. Named gates use positions.
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    loc = (1, 0)
    result = sim.apply_gate(flip, (loc,))
    z = np.ones(6)
    z[backward[loc]] = -1
    np.testing.assert_array_equal(result.z, z)
    np.testing.assert_array_equal(ref.set_gates([("X", backward[loc])]).run().z, z)
    assert sim.gate_stream == ()
    with pytest.raises(ValueError, match="mapper"):
        CoherentCoreSimulator("plus", lattice=graph, mapper=OneDMap(3, 2), core_size=3)


def test_gate_cut_rule_overlap_and_uncovered_supports():
    graph = ClusterLattice(4, ((0, 1), (1, 2), (2, 3)))
    sim = CoherentCoreSimulator(
        ps_to_mps(4),
        [("X", 0), ("CNOT", 0, 1), ("CNOT", 0, 3)],
        lattice=graph,
        regions=[(0, 1, 2), (1, 2, 3)],
        core_size=3,
        diagnostics=True,
    )
    result = sim.run()
    assert result.info["uncovered_gates"] == (2,)
    assert result.info["uncovered_pairs"] == 1
    assert result.info["max_overlap_disagreement"] == pytest.approx(2)
    assert result.info["statevector_bytes"] == 16 * (8 + 8 + 4)
    assert result.info["regions"] == 3
    assert result.correlation_matrix[0, 3] == 0
    assert result.correlation_matrix[1, 2] == pytest.approx(-1)
    assert result.z[3] == pytest.approx(1)
    assert set(result.failures) == {"inverse", "log"}


def test_shared_ising_stream_matches_schedule_with_mapper():
    lattice = ClusterLattice.square(2, 3, cyclic=(False, True))
    mapper = OneDMap(2, 3)
    kwargs = dict(
        lattice=lattice, core_size=4, mapper=mapper, initial_state=ps_to_mps(6, theta=0.27)
    )
    bonds = np.linspace(-1, 0.7, len(lattice.edges))
    sim = CoherentCoreSimulator(**kwargs, hamiltonian=bonds, diagnostics=True)
    schedule = [(0, 0.6, 0.02), (0.05, 0.15, 0.65), (0.08, 0, 0.9)]
    gates = list(sim.ising_gates(schedule, 0.02))
    replay = CoherentCoreSimulator(**kwargs, gates=gates, diagnostics=True)
    actual = replay.run()
    for _ in range(2):
        expected, info = sim.run(schedule, 0.02, return_info=True)
        assert info["time"] == pytest.approx(0.08)
        assert info["statevector_bytes"] == 16 * 2**4
        np.testing.assert_allclose(actual.z, expected.z, atol=2e-13, rtol=0)
        for name in expected.matrices:
            np.testing.assert_allclose(actual.matrices[name], expected.matrices[name], atol=1e-12)
        assert actual.info["max_overlap_disagreement"] == pytest.approx(
            info["max_overlap_disagreement"]
        )


def test_gate_replay_preserves_coherence_across_separate_runs():
    graph = ClusterLattice.square(1, 2)
    sim = CoherentCoreSimulator(ps_to_mps(2), [("H", 0)], lattice=graph, core_size=2)
    np.testing.assert_allclose(sim.state[graph.sites], [1, 0, 0, 0])
    assert sim.measure().z_sq == pytest.approx(1)
    assert sim.info is None
    sim.run()
    phase = np.diag([1.0, -1.0])
    middle = sim.apply_gate(phase, 0)
    assert middle.z[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(sim.run().z, [-1, 1], atol=1e-14)
    assert sim.info["gates"] == 3


def test_16_spin_quench_replay_matches_annealing_trajectory():
    graph = ClusterLattice.square(4, 4, cyclic=True)
    model = CoherentCoreSimulator(
        ps_to_mps(16, theta=np.pi / 36), lattice=graph, hamiltonian=-1, core_size=16
    )
    period = [[t, -1 / np.pi, 1 / (2 * np.pi)] for t in (0, 0.25)]
    stream = model.ising_gates(period, dt=0.25)
    sim = CoherentCoreSimulator(
        ps_to_mps(16, theta=np.pi / 36), stream, lattice=graph, core_size=16
    )
    observed = sim.run_trajectory(steps=3, read_steps=[1, 2, 3])
    ref = model.run_trajectory([period[0], [0.75, *period[1][1:]]], dt=0.25, read_steps=[1, 2, 3])
    for i in observed:
        np.testing.assert_allclose(observed[i].z, ref[i].z, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            observed[i].correlation_matrix, ref[i].matrices["linear"], atol=1e-12, rtol=0
        )


@pytest.mark.parametrize(
    "gate",
    [
        ("measure", 1),
        ("CNOT", 1, 1),
        (np.eye(2), 4),
        (np.eye(4), (1,)),
        (np.ones((2, 2)), 2),
        (np.full((2, 2), np.nan), 0),
        (np.eye(8), (0, 1, 2)),
        ((np.eye(2), None), (1,)),
    ],
)
def test_invalid_queue_does_not_replace_or_partially_append(gate):
    sim = CoherentCoreSimulator(
        ps_to_mps(4), [("X", 2)], lattice=ClusterLattice.square(2, 2), core_size=3
    )
    sim.run()
    for install in (sim.add_gates, sim.set_gates):
        with pytest.raises((TypeError, ValueError)):
            install([("H", 0), gate])
        assert len(sim.gate_stream) == 1 and sim.info["gates"] == 1
    np.testing.assert_allclose(sim.run().z, np.ones(4))


def test_failed_readout_keeps_all_core_states(monkeypatch):
    from pepsy.optimizers.ccs import _replay

    real_replay = _replay.replay
    sim = CoherentCoreSimulator(
        ps_to_mps(4), [("X", 0), ("X", 3)], lattice=ClusterLattice.square(2, 2), core_size=3
    )
    before = sim.run()
    calls = 0

    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise FloatingPointError("failed second core")
        return real_replay(*args)

    with monkeypatch.context() as m:
        m.setattr(_replay, "replay", fail_second)
        with pytest.raises(FloatingPointError):
            sim.run()
        assert sim.info == before.info
    np.testing.assert_array_equal(sim.measure().z, before.z)


def test_reject_mixed_modes_bad_states_and_boolean_steps():
    graph = ClusterLattice.square(2, 2)
    options = dict(lattice=graph, core_size=2)
    for bad in (True, -1, 1.5):
        with pytest.raises(ValueError):
            CoherentCoreSimulator("plus", **options).run(steps=bad)
    with pytest.raises(ValueError, match="bond-one"):
        CoherentCoreSimulator(qtn.MPS_rand_state(4, 2, seed=4), **options)
    with pytest.raises(ValueError, match="conditional"):
        CoherentCoreSimulator("plus", bath="conditional", **options)
    with pytest.raises(ValueError, match="Hamiltonian"):
        CoherentCoreSimulator("plus", **options).run([(0, 1, 1), (1, 0, 1)], 0.1)
    with pytest.raises(ValueError, match="gate queue"):
        CoherentCoreSimulator("plus", [("X", 0)], hamiltonian=1, **options)
    sim = CoherentCoreSimulator(hamiltonian=1, **options)
    with pytest.raises(ValueError, match="without hamiltonian"):
        sim.add_gates([("H", 0)])
    with pytest.raises(TypeError, match="integers"):
        sim.run_trajectory([(0, 1, 1), (1, 0, 1)], 0.1, read_steps=[1, True])
