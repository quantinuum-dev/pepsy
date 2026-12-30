"""Independent checks of frozen and reciprocal Ising mean fields."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from pepsy.operators import ClusterLattice, rx, rzz
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import OneDMap, ps_to_mps

X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
Z0, Z1 = np.kron(Z, np.eye(2)), np.kron(np.eye(2), Z)
GRAPH = ClusterLattice(4, ((0, 1), (2, 0), (1, 2), (3, 1), (2, 3)))
BONDS = (0.8, -0.55, 0.7, -0.31, 1.2)
ANGLES = np.array([0.22, -0.69, 0.91, 0.45])
KETS = np.column_stack((np.cos(ANGLES), np.exp(1j * np.arange(4)) * np.sin(ANGLES)))
SCHEDULE = [(0, 0.9, 0.4), (0.18, 0.23, 1.1), (0.3, 0.61, 0.78)]


def _cluster(bath, **kwargs):
    return CoherentCoreSimulator(
        KETS,
        lattice=GRAPH,
        regions=[(0, 1), (2, 3)],
        core_size=2,
        hamiltonian=BONDS,
        bath=bath,
        reconstruction="linear",
        **kwargs,
    )


def _moment(v, op):
    return np.vdot(v, op @ v).real


def _reference(fixed):
    # A two-spin entangled core with two distinct pure exterior spins.
    # Both core sites see spin 2. Spin 3 and spin 2 also drive one another.
    core, a, b = np.kron(*KETS[:2]), KETS[2], KETS[3]
    j, u, v, w, k = BONDS
    for t in (np.arange(5) + 0.5) * 0.06:
        times, x, zz = np.transpose(SCHEDULE)
        half = expm(1j * np.pi * 0.06 * np.interp(t, times, x) * X)
        pair = np.kron(half, half)
        phase = -2j * np.pi * 0.06 * np.interp(t, times, zz)
        core, a, b = pair @ core, half @ a, half @ b
        m0, m1 = _moment(core, Z0), _moment(core, Z1)
        ma, mb = (_moment(a, Z), _moment(b, Z)) if fixed is None else fixed[2:]
        field = j * np.kron(Z, Z) + u * ma * Z0 + (v * ma + w * mb) * Z1
        core = pair @ expm(phase * field) @ core
        a = half @ expm(phase * (u * m0 + v * m1 + k * mb) * Z) @ a
        b = half @ expm(phase * (w * m1 + k * ma) * Z) @ b
        yield [_moment(core, op) for op in (Z0, Z1, np.kron(Z, Z))]


@pytest.mark.parametrize("bath", ["mean-field", "self-consistent"])
def test_cut_feedback_and_exterior_bonds_against_dense_clusters(bath):
    sim = _cluster(bath)
    fixed = [_moment(ket, Z) for ket in KETS] if bath == "mean-field" else None
    path = sim.run_trajectory(SCHEDULE, dt=0.06, read_steps=range(1, 6))
    for result, expected in zip(path.values(), _reference(fixed), strict=True):
        actual = [*result.z[:2], result.correlation_matrix[0, 1]]
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
        assert result.info["bath"] == bath
        assert result.info["max_norm_error"] < 1e-13
    # A fresh run fuses adjacent transverse half steps across omitted reads.
    final = sim.run(SCHEDULE, dt=0.06)
    np.testing.assert_allclose(final.z, path[5].z, atol=1e-14, rtol=0)
    np.testing.assert_allclose(final.correlation_matrix, path[5].correlation_matrix, atol=1e-14)


def test_continuous_two_spin_mean_field_is_second_order():
    # Independent integration of the nonlinear time-dependent Schroedinger
    # equations. Each spin sees the instantaneous Z of the other.
    def rhs(t, vector):
        a, b = vector.reshape(2, 2)
        return (
            -2j
            * np.pi
            * np.concatenate(
                [
                    (-0.4 * X + 0.7 * _moment(partner, Z) * Z) @ site
                    for site, partner in ((a, b), (b, a))
                ]
            )
        )

    solution = solve_ivp(rhs, (0, 0.3), KETS[:2].flatten(), atol=1e-14, rtol=1e-12, method="DOP853")
    assert solution.success
    expected = [_moment(v, Z) for v in solution.y[:, -1].reshape(2, 2)]
    sim = CoherentCoreSimulator(KETS[:2], core_size=1, hamiltonian=0.7, bath="self-consistent")
    schedule = [(t, 0.4, 1) for t in (0, 0.3)]
    errors = [np.linalg.norm(sim.run(schedule, dt).z - expected) for dt in (0.02, 0.01, 0.005)]
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.02)


def test_explicit_frozen_moments_are_copied_and_can_break_parity():
    fields = np.array([-0.1, 0.2, -0.7, 0.43])
    frozen = _cluster("mean-field", bath_magnetization=fields)
    expected = list(_reference(fields))[-1]
    fields[:] = 0
    result = frozen.run(SCHEDULE, 0.06)
    np.testing.assert_allclose(
        [*result.z[:2], result.correlation_matrix[0, 1]], expected, atol=1e-14
    )
    options = dict(
        lattice=ClusterLattice(2, ((0, 1),)), core_size=1, bath="mean-field", hamiltonian=1
    )
    polarized = CoherentCoreSimulator("plus", bath_magnetization=0.7, **options).run(SCHEDULE, 0.06)
    assert not polarized.info["zero_field_by_symmetry"]
    assert abs(polarized.z_mag) > 0.1


@pytest.mark.parametrize("bath", ["mean-field", "self-consistent"])
@pytest.mark.parametrize("initial", ["plus", "ground"])
def test_symmetric_preparation_has_zero_field(initial, bath):
    options = dict(lattice=ClusterLattice.square(2, 3), core_size=4, hamiltonian=-1)
    sim = CoherentCoreSimulator(initial, bath=bath, **options)
    actual = sim.run(SCHEDULE, 0.06)
    isolated = CoherentCoreSimulator(initial, **options).run(SCHEDULE, 0.06)
    assert actual.info["zero_field_by_symmetry"]
    np.testing.assert_allclose(actual.z, 0, atol=1e-13)
    assert actual.failures == isolated.failures
    assert actual.matrices.keys() == isolated.matrices.keys()
    for name, matrix in isolated.matrices.items():
        np.testing.assert_allclose(actual.matrices[name], matrix, atol=1e-13)
    if initial == "plus":
        explicit = np.full((6, 2), 1 / np.sqrt(2))
        # Force the explicit exterior update as the full-space reference.
        simulated = CoherentCoreSimulator(
            explicit, bath=bath, spin_flip_symmetry=False, **options
        ).run(SCHEDULE, 0.06)
        assert not simulated.info["zero_field_by_symmetry"]
        np.testing.assert_allclose(
            simulated.matrices["linear"], actual.matrices["linear"], atol=1e-13
        )


@pytest.mark.parametrize("bath", ["mean-field", "self-consistent"])
def test_mapped_gate_replay_and_persistent_bath_match_schedule(bath):
    options = dict(mapper=OneDMap(2, 3), core_size=3, bath=bath, reconstruction="linear")
    psi = ps_to_mps(6, theta=0.38)
    model = CoherentCoreSimulator(psi, hamiltonian=np.linspace(-1, 1.2, 7), **options)
    expected = model.run_trajectory(SCHEDULE, 0.06, read_steps=[0, 2, 5])
    queue = list(model.ising_gates(SCHEDULE, 0.06))
    split = 2 * (12 + 7)
    replay = CoherentCoreSimulator(psi, queue[:split], **options)
    for i, result in zip((0, 2), replay.run_trajectory(read_steps=[0, 1]).values(), strict=True):
        np.testing.assert_allclose(result.z, expected[i].z, atol=2e-14)
    replay.set_gates(queue[split:])
    replay.run(steps=0)
    replay.run()
    np.testing.assert_allclose(replay.measure().z, expected[5].z, atol=2e-14)
    for matrix, ref in zip(
        replay.measure().matrices.values(), expected[5].matrices.values(), strict=True
    ):
        np.testing.assert_allclose(matrix, ref, atol=5e-13)
    again = replay.set_gates(queue).reset().run()
    np.testing.assert_allclose(again.z, expected[5].z, atol=2e-14)


@pytest.mark.parametrize("descriptor", ["rzz", "embedded", "bundled", "rot"])
def test_generator_angle_is_preserved_across_a_cut(descriptor):
    angle = 4 * np.pi + 0.13
    entry = {
        "rzz": ("rzz", angle, 0, 1),
        "embedded": (f"rzz-{angle}", 0, 1),
        "bundled": (("rzz", angle), (0, 1)),
        "rot": ("rot", angle, "ZZ", (0, 1)),
    }[descriptor]
    stream = entry if descriptor == "bundled" else [entry]
    sim = CoherentCoreSimulator(KETS[:2], stream, core_size=1, bath="self-consistent")
    result = sim.run()
    assert result.info["uncovered_gates"] == (0,)
    for i in range(2):
        expected = expm(-0.5j * angle * _moment(KETS[1 - i], Z) * Z) @ KETS[i]
        np.testing.assert_allclose(sim.state[(i,)], expected, atol=2e-14)


def test_dynamic_gate_bath_tracks_symmetry_breaking_and_dense_gates():
    graph = ClusterLattice(2, ((0, 1),))
    sim = CoherentCoreSimulator(
        "plus", [("H", 1)], lattice=graph, core_size=1, bath="self-consistent"
    )
    sim.run()
    sim.apply_gate(rzz(0.84), (1, 0))
    result = sim.apply_gate(rx(np.pi / 2), 0)
    np.testing.assert_allclose(result.z, [np.sin(0.84), 1], atol=1e-14)
    assert result.info["gates"] == 3


def test_gates_inside_a_frozen_exterior_are_ignored_but_dynamic_ones_need_zz():
    options = dict(regions=[(0, 1), (2, 3)], core_size=2)
    gates = [("CNOT", 1, 0), ("rzz", 0.41, 1, 2)]
    with pytest.raises(ValueError, match="entry 0 requires an RZZ"):
        CoherentCoreSimulator(KETS, gates, bath="self-consistent", **options)
    sim = CoherentCoreSimulator(KETS, gates, bath="mean-field", bath_magnetization=0, **options)
    isolated = CoherentCoreSimulator(KETS, gates, **options)
    sim.run()
    isolated.run()
    for sites, ket in isolated.state.items():
        np.testing.assert_allclose(sim.state[sites], ket, atol=1e-14)


def test_cut_gate_validation_and_failed_run_preserve_both_sides(monkeypatch):
    from pepsy.optimizers.ccs import _replay

    queue = [("ry", 0.47, 1), ("rzz", -1.2, 0, 1), ("rx", 0.89, 0)]
    sim = CoherentCoreSimulator(KETS[:2], queue, core_size=1, bath="self-consistent")
    first = sim.run()
    with pytest.raises(ValueError, match="RZZ"):
        sim.set_gates([("CNOT", 0, 1)])
    original = _replay.replay

    def fail_after_one(region, *args):
        if region == (1,):
            raise FloatingPointError("second region")
        return original(region, *args)

    with monkeypatch.context() as m:
        m.setattr(_replay, "replay", fail_after_one)
        with pytest.raises(FloatingPointError, match="second region"):
            sim.run()
    assert sim.info == first.info
    expected = CoherentCoreSimulator(KETS[:2], queue, core_size=1, bath="self-consistent")
    np.testing.assert_allclose(sim.run().z, expected.run(steps=2).z, atol=1e-14)


@pytest.mark.parametrize("bath", ["mean-field", "self-consistent"])
def test_full_core_needs_no_projection(bath):
    queue = [("CNOT", 1, 0), ("rx", 0.53, 1)]
    actual = CoherentCoreSimulator(KETS[:2], queue, core_size=2, bath=bath).run()
    exact = CoherentCoreSimulator(KETS[:2], queue, core_size=2).run()
    np.testing.assert_allclose(actual.z, exact.z, atol=1e-14)


@pytest.mark.parametrize("field", [1.01, -2, np.nan, [0.3], 0.1j, [0.2, np.inf]])
def test_reject_bad_fields(field):
    with pytest.raises(ValueError, match="bath_magnetization"):
        CoherentCoreSimulator(KETS[:2], core_size=1, bath="mean-field", bath_magnetization=field)


@pytest.mark.parametrize("bath", ["isolated", "conditional", "self-consistent"])
def test_only_frozen_bath_accepts_custom_fields(bath):
    with pytest.raises(ValueError, match="bath_magnetization"):
        CoherentCoreSimulator(KETS[:2], core_size=1, bath=bath, bath_magnetization=0.3)
