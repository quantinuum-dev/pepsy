"""References for reciprocal coupling of coherent exterior clusters."""

import autoray as ar
import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.backends import build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import OneDMap


GRAPH = ClusterLattice(5, ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 4), (1, 4)))
BONDS = np.array([0.51, -0.71, 0.66, 0.33, 0.47, -0.81, 0.28])
GROUPS = ((0, 1), (2, 3), (4,))
OPTIONS = dict(
    lattice=GRAPH, core_size=2, regions=GROUPS, bath="self-consistent", reconstruction="linear"
)
CLUSTERS = ((1, 0), (3, 2))
THETA = np.linspace(-0.4, 1.15, 5)
KETS = np.stack((np.cos(THETA), 1j * np.sin(THETA)), axis=1)
DT = 0.07
SCHEDULE = [(0.0, 0.65, 0.83), (5 * DT, 0.65, 0.83)]


@pytest.mark.parametrize(
    "clusters, message",
    [
        (((),), "nonempty"),
        (((0, 1), (1, 2)), "disjoint"),
        (((0, 0),), "distinct"),
        (((0, 7),), "Unknown site"),
    ],
)
def test_invalid_bath_groups(clusters, message):
    with pytest.raises(ValueError, match=message):
        CoherentCoreSimulator(KETS, bath_clusters=clusters, **OPTIONS)


@pytest.mark.parametrize("bath", ["isolated", "mean-field", "conditional"])
def test_clusters_require_reciprocal_evolution(bath):
    with pytest.raises(ValueError, match="self-consistent"):
        CoherentCoreSimulator(
            KETS, hamiltonian=BONDS, bath_clusters=CLUSTERS, **(OPTIONS | dict(bath=bath))
        )


def test_mapper_resolves_aliases_before_checking_disjointness():
    mapper = OneDMap(2, 3, mode="snake")
    labels, _ = mapper.build()
    options = dict(mapper=mapper, core_size=3, bath="self-consistent")
    sim = CoherentCoreSimulator("plus", bath_clusters=((labels[3], 0), (5,)), **options)
    assert sim.bath_clusters == ((labels[0], labels[3]), (labels[5],))
    for groups, message in [
        (((labels[0], 0),), "distinct"),
        (((0, 1), (labels[1], 2)), "disjoint"),
        (((0, (2, 3)),), "outside the mapper"),
        (((0, 6),), "outside the mapper"),
    ]:
        with pytest.raises(ValueError, match=message):
            CoherentCoreSimulator("plus", bath_clusters=groups, **options)


def test_explicit_singletons_reproduce_default_bath():
    model = CoherentCoreSimulator(KETS, hamiltonian=BONDS, **OPTIONS)
    assert model.bath_clusters == ()
    solo = CoherentCoreSimulator(KETS, hamiltonian=BONDS, bath_clusters=((4,), (0,)), **OPTIONS)
    expected = model.run(SCHEDULE, DT)
    actual = solo.run(SCHEDULE, DT)
    np.testing.assert_array_equal(actual.z, expected.z)
    np.testing.assert_array_equal(actual.correlation_matrix, expected.correlation_matrix)


def _dense_clusters(bonds, kets=KETS):
    """Two four-dimensional systems and one spin, integrated together."""
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    za, zb = np.kron(z, np.eye(2)), np.kron(np.eye(2), z)
    zz = np.kron(z, z)
    half = expm(1j * np.pi * DT * 0.65 * x)
    pair = np.kron(half, half)
    phase = -2j * np.pi * DT * 0.83
    a, b, c = np.kron(*kets[:2]), np.kron(*kets[2:4]), kets[4]
    j01, j02, j03, j12, j23, j34, j14 = bonds

    def mean(ket, op):
        return np.vdot(ket, op @ ket).real

    def moments():
        return np.array([mean(a, za), mean(a, zb), mean(b, za), mean(b, zb), mean(c, z)])

    for _ in range(5):
        a, b, c = pair @ a, pair @ b, half @ c
        m0, m1, m2, m3, m4 = moments()
        ha = j01 * zz + (j02 * m2 + j03 * m3) * za + (j12 * m2 + j14 * m4) * zb
        hb = j23 * zz + (j02 * m0 + j12 * m1) * za + (j03 * m0 + j34 * m4) * zb
        hc = (j14 * m1 + j34 * m3) * z
        a = pair @ expm(phase * ha) @ a
        b = pair @ expm(phase * hb) @ b
        c = half @ expm(phase * hc) @ c
        yield moments(), np.array([mean(a, zz), mean(b, zz)])


def test_independent_cluster_reference_and_live_replay():
    model = CoherentCoreSimulator(KETS, hamiltonian=BONDS, bath_clusters=CLUSTERS, **OPTIONS)
    path = model.run_trajectory(SCHEDULE, DT, read_steps=range(1, 6))
    period = list(model.ising_gates([(0, 0.65, 0.83), (DT, 0.65, 0.83)], DT))
    sim = CoherentCoreSimulator(KETS, period, bath_clusters=CLUSTERS, **OPTIONS)
    for step, (z, zz) in enumerate(_dense_clusters(BONDS), 1):
        for result in (path[step], sim.run()):
            np.testing.assert_allclose(result.z, z, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                result.correlation_matrix[[0, 2], [1, 3]], zz, atol=1e-14, rtol=0
            )
    np.testing.assert_allclose(sim.reset().run(steps=5).z, path[5].z, atol=1e-14, rtol=0)
    singles = CoherentCoreSimulator(KETS, hamiltonian=BONDS, **OPTIONS).run(SCHEDULE, DT)
    assert np.max(abs(singles.z - path[5].z)) > 1e-4


def test_failed_replay_keeps_previous_cluster_states(monkeypatch):
    from pepsy.optimizers.ccs import _replay

    model = CoherentCoreSimulator(KETS, hamiltonian=BONDS, **OPTIONS)
    gates = list(model.ising_gates([(0, 0.65, 0.83), (DT, 0.65, 0.83)], DT))
    sim = CoherentCoreSimulator(KETS, gates, bath_clusters=CLUSTERS, **OPTIONS)
    first = sim.run()
    replay = _replay.replay
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return replay(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_replay, "replay", fail_second)
        with pytest.raises(RuntimeError, match="interrupted"):
            sim.run()
    np.testing.assert_allclose(sim.measure().z, first.z, atol=1e-14, rtol=0)
    expected = list(_dense_clusters(BONDS))[1][0]
    np.testing.assert_allclose(sim.run().z, expected, atol=1e-14, rtol=0)


def test_cover_intersections_restrict_the_exterior_and_preserve_generator_angles():
    # The declared triple is clipped differently by each core and by the overlap.
    options = OPTIONS | dict(regions=((0, 1), (1, 2), (2, 3), (3, 4)), bath_clusters=((1, 2, 3),))
    schedule = [(0, 0.46, 1.2), (0.16, -0.76, 0.91)]
    bonds = BONDS * 18
    model = CoherentCoreSimulator(KETS, hamiltonian=bonds, **options)
    expected = model.run(schedule, 0.04)
    gates = list(model.ising_gates(schedule, 0.04))
    assert any(name == "rzz" and abs(angle) > 2 * np.pi for name, angle, *_ in gates)
    sim = CoherentCoreSimulator(KETS, gates, **options)
    actual = sim.run()
    np.testing.assert_allclose(actual.z, expected.z, atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        actual.correlation_matrix, expected.correlation_matrix, atol=2e-12, rtol=0
    )
    with pytest.raises(ValueError, match="RZZ"):
        sim.set_gates([("CNOT", 1, 2)])
    np.testing.assert_allclose(sim.measure().z, expected.z, atol=2e-12, rtol=0)


def test_exterior_cnot_is_exact_and_respects_operand_order():
    # In the solve for core (0, 1), the CNOT in (2, 3) changes the field seen by 0.
    kets = KETS.copy()
    kets[0] = 1 / np.sqrt(2)
    kets[3] = [0, 1]
    angle = 4 * np.pi + 0.41
    gates = [("CNOT", 3, 2), ("rzz", angle, 2, 0), ("rx", np.pi / 2, 0)]
    sim = CoherentCoreSimulator(kets, gates, bath_clusters=CLUSTERS, **OPTIONS)
    expected = np.sin(-angle * np.cos(2 * THETA[2]))
    assert sim.run().z[0] == pytest.approx(expected, abs=1e-13)
    with pytest.raises(ValueError, match="RZZ"):
        sim.add_gates([("CNOT", 3, 4)])


@pytest.mark.parametrize("initial", ["plus", "ground"])
def test_clustered_spin_flip_shortcut(initial):
    options = OPTIONS | dict(hamiltonian=BONDS)
    clustered = CoherentCoreSimulator(initial, bath_clusters=CLUSTERS, **options)
    isolated = CoherentCoreSimulator(initial, **(options | dict(bath="isolated")))
    actual = clustered.run(SCHEDULE, DT)
    assert actual.info["zero_field_by_symmetry"]
    np.testing.assert_allclose(
        actual.correlation_matrix, isolated.run(SCHEDULE, DT).correlation_matrix, atol=1e-14
    )


@pytest.mark.optional
def test_symmetric_trainable_kets_retain_cross_cluster_response():
    torch = pytest.importorskip("torch")
    # The primal is exactly +X, but tilting site 3 changes the field at 0.
    # Use equal amplitudes rather than rounded trigonometric values at pi/4.
    kets = np.ones((5, 2), dtype=complex) / np.sqrt(2)
    variation = np.zeros_like(kets)
    variation[3] = [-1, 1]

    def objective(delta):
        initial = kets + delta * variation
        initial /= np.linalg.norm(initial, axis=1, keepdims=True)
        return list(_dense_clusters(BONDS, initial))[-1][0][0]

    delta = 1e-6
    expected = (objective(delta) - objective(-delta)) / (2 * delta)
    assert abs(expected) > 1e-3
    step = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    initial = torch.tensor(kets) + step * torch.tensor(variation)
    options = OPTIONS | dict(bath_clusters=CLUSTERS)
    model = CoherentCoreSimulator(initial, hamiltonian=BONDS, **options)
    assert not model.spin_flip_symmetry
    replay = CoherentCoreSimulator(initial, list(model.ising_gates(SCHEDULE, DT)), **options)
    for result in (model.run(SCHEDULE, DT), replay.run()):
        assert abs(result.z[0].item()) < 1e-13
        (grad,) = torch.autograd.grad(result.z[0], step, retain_graph=True)
        assert grad.item() == pytest.approx(expected, abs=2e-9)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cluster_feedback_gradients_match_dense_differences(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    convert = build_backend(device, torch.complex128, set_default=False)
    bonds = torch.tensor(BONDS, device=device, requires_grad=True)
    options = OPTIONS | dict(to_backend=convert, bath_clusters=CLUSTERS)
    model = CoherentCoreSimulator(KETS, hamiltonian=bonds, **options)
    queue = list(model.ising_gates(SCHEDULE, DT))
    replay = CoherentCoreSimulator(KETS, queue, **options)
    delta = 1e-6

    def objective(values):
        return list(_dense_clusters(values))[-1][0][0]

    expected = [
        (objective(BONDS + d) - objective(BONDS - d)) / (2 * delta)
        for d in np.eye(len(bonds)) * delta
    ]
    for result in [model.run(SCHEDULE, DT), replay.run()]:
        assert result.z.device == bonds.device
        (grad,) = torch.autograd.grad(result.z[0], bonds, retain_graph=True)
        np.testing.assert_allclose(ar.to_numpy(grad), expected, rtol=2e-6, atol=2e-9)
