"""Independent references for overlapping-core Ising dynamics."""

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import ClusterLattice, rx, rzz
from pepsy.optimizers import CoherentCoreSimulator, MpsOptimizer
from pepsy.optimizers.ccs import _evolution
from pepsy.optimizers.ccs._reconstruction import Reconstruction
from pepsy.tensors import OneDMap


def _pairs(prob, n):
    signs = 1 - 2 * ((np.arange(len(prob))[:, None] >> np.arange(n)[::-1]) & 1)
    return (signs.T * prob) @ signs


@pytest.mark.parametrize("cap,count,missing", [(16, 693, 376), (20, 781, 224)])
def test_cylinder_paper_geometry(cap, count, missing):
    lattice = ClusterLattice.square(8, 8, cyclic=(False, True))
    for bath in ("isolated", "conditional"):
        sim = CoherentCoreSimulator(lattice=lattice, core_size=cap, hamiltonian=1, bath=bath)
        assert len(sim.region_weights) == count
        assert sim.uncovered_pairs == missing
        assert max(map(len, sim.region_weights)) == cap


def test_torus_keeps_disconnected_intersections_and_higher_orders():
    lattice = ClusterLattice.square(4, 4, cyclic=True)
    sim = CoherentCoreSimulator(
        lattice=lattice,
        core_size=12,
        hamiltonian=-1,
        bath="conditional",
        initial_state=np.tile([1, 0], (16, 1)),
    )
    weights = sim.region_weights
    assert len(weights) == 224
    assert weights[tuple(site for site in lattice.sites if site[0] % 2 == 0)] == -1
    for r in weights:
        assert sum(w for s, w in weights.items() if set(r) <= set(s)) == 1


@pytest.mark.parametrize("n", [4, 9])
def test_full_core_matches_pepsy_exact_batch(n):
    # An irregular graph, unequal bonds and complex product kets check ordering.
    graph = ClusterLattice(n, tuple((i, (i + 1) % n) for i in range(n)))
    bonds = np.linspace(-0.7, 0.53, n)
    kets = np.array([[np.cos(i), 1j * np.sin(i)] for i in range(n)])
    schedule = np.array([[0, 1, 0.1], [0.04, 0.21, 0.6], [0.06, 0, 0.7]])
    sim = CoherentCoreSimulator(
        lattice=graph,
        core_size=n,
        hamiltonian=bonds,
        regions=[graph.sites],
        bath="conditional",
        initial_state=kets,
    )
    dt = 0.02
    gates = []
    for t in [0.01, 0.03, 0.05]:
        gamma, scale = [np.interp(t, schedule[:, 0], row) for row in schedule.T[1:]]
        half = [(rx(-2 * np.pi * gamma * dt), (i,)) for i in range(n)]
        gates.extend(half)
        gates.extend((rzz(4 * np.pi * scale * dt * j), e) for e, j in zip(graph.edges, bonds))
        gates.extend(reversed(half))
    exact = MpsOptimizer(qtn.MPS_product_state(kets), gates, chi=1, mode="exact-batch")
    exact.run()
    ref = _pairs(np.abs(np.asarray(exact.to_dense()).ravel()) ** 2, n)
    final = sim.run(schedule, dt)
    assert not final.failures
    for c in final.matrices.values():
        np.testing.assert_allclose(c, ref, atol=1e-12, rtol=0)
    stream = sim.run_trajectory(schedule, dt, read_steps=[0, 1, 2, 3])
    np.testing.assert_allclose(stream[3].correlation_matrix, ref, atol=1e-12)


@pytest.mark.parametrize("gamma", [0.11, 5.596])
def test_ground_preparation_uses_internal_hamiltonian(gamma):
    graph = ClusterLattice.square(2, 2)
    sim = CoherentCoreSimulator(lattice=graph, core_size=4, hamiltonian=1.5)
    initial = sim.run_trajectory([[0, gamma, 0.113], [1, 0, 1]], 1, read_steps=[0])[0]
    h = np.zeros((16, 16))
    basis = np.arange(16)
    for i in range(4):
        h[basis, basis ^ (1 << i)] = -gamma
    for a, b in graph.edges:
        i, j = map(graph.sites.index, (a, b))
        h[basis, basis] += 0.113 * 1.5 * (1 - 2 * (((basis >> i) ^ (basis >> j)) & 1))
    _, vec = np.linalg.eigh(h)
    np.testing.assert_allclose(initial.correlation_matrix, _pairs(vec[:, 0] ** 2, 4), atol=1e-12)


def test_conditional_dynamics_against_joint_hamiltonian_projection():
    # Three core sites share one bath spin. Another touches only site zero.
    # Diagonalize the entire four-dimensional bath separately for each z.
    graph = ClusterLattice(5, ((0, 1), (0, 3), (1, 3), (2, 3), (0, 4)))
    js = [-0.3, 0.72, 0.58, -0.48, 0.86]
    gamma, b, dt = 0.64, 0.8, 0.17
    sim = CoherentCoreSimulator(
        lattice=graph,
        core_size=3,
        hamiltonian=js,
        regions=[(0, 1, 2), (3, 4)],
        bath="conditional",
        initial_state="plus",
    )
    basis = np.arange(32)
    joint = np.zeros((32, 32))
    for i in range(5):
        joint[basis, basis ^ (1 << i)] = -gamma
    for (a, c), j in zip(graph.edges, js):
        joint[basis, basis] += b * j * (1 - 2 * (((basis >> a) ^ (basis >> c)) & 1))
    iso = np.zeros((32, 8))
    for z in range(8):
        _, vectors = np.linalg.eigh(joint[z::8, z::8])
        iso[z::8, z] = np.abs(vectors[:, 0])
    projected = iso.T @ joint @ iso
    flips = []
    for i in range(3):
        flip = np.zeros_like(projected)
        low = np.arange(8)
        high = low ^ (1 << i)
        flip[low, high] = projected[low, high]
        flips.append(expm(-1j * np.pi * dt * flip))
    phase = np.exp(-2j * np.pi * dt * np.diag(projected))
    psi = np.ones(8) / np.sqrt(8)
    for _ in range(2):
        for gate in flips:
            psi = gate @ psi
        psi *= phase
        for gate in reversed(flips):
            psi = gate @ psi
    ref = _pairs(abs(psi) ** 2, 3)[::-1, ::-1]
    result = sim.run([[0, gamma, b], [2 * dt, gamma, b]], dt)
    np.testing.assert_allclose(result.matrices["linear"][:3, :3], ref, atol=2e-14)


def test_overlap_transform_order_and_missing_pair():
    # For consistent AB and BC blocks, the precision completion gives Cac = Cab*Cbc.
    recon = Reconstruction(3)
    recon.add((0, 1), 1, np.array([[1, 0.4], [0.4, 1]]))
    recon.add((1, 2), 1, np.array([[1, -0.5], [-0.5, 1]]))
    recon.add((1,), -1, np.eye(1))
    result = recon.finish("inverse")
    assert result.matrices["linear"][0, 2] == 0
    assert result.correlation_matrix[0, 2] == pytest.approx(-0.2)
    assert np.min(np.linalg.eigvalsh(result.matrices["log"])) > 0
    assert np.allclose(np.diag(result.matrices["log"]), 1)


def test_indefinite_kernel_does_not_hide_other_outputs():
    # Each triplet predicts zero correlation in their overlap. Evolving
    # that pair on its own gives a large, inconsistent correlation.
    recon = Reconstruction(4)
    recon.add((0, 1, 2), 1, np.eye(3))
    recon.add((1, 2, 3), 1, np.eye(3))
    recon.add((1, 2), -1, np.array([[1, -0.9], [-0.9, 1]]))
    result = recon.finish("inverse")
    assert result.inverse_min_eigenvalue < 0
    assert set(result.matrices) == {"linear", "log"}
    with pytest.raises(ValueError, match="Inverse kernel"):
        _ = result.correlation_matrix


def test_singular_local_and_zero_field_readout():
    sim = CoherentCoreSimulator(
        lattice=ClusterLattice.square(1, 2),
        core_size=2,
        hamiltonian=1,
        initial_state=[[1, 0], [1, 0]],
        reconstruction="linear",
    )
    final = sim.run([[0, 0, 1], [1, 0, 1]], 0.1)
    assert set(final.failures) == {"log", "inverse"}
    np.testing.assert_array_equal(final.correlation_matrix, np.ones((2, 2)))


def test_two_neighbor_overlap_and_no_numba(monkeypatch):
    monkeypatch.setattr(_evolution, "_cpu_kernels", lambda: None)
    graph = ClusterLattice(10, ((0, 9), (1, 9)))
    sim = CoherentCoreSimulator(
        lattice=graph,
        regions=[range(9), [9]],
        core_size=9,
        hamiltonian=[1, -0.4],
        bath="conditional",
        initial_state="plus",
    )
    dt, g, b = 0.1, 1.2, 0.4
    result = sim.run([[0, g, b], [2 * dt, g, b]], dt)
    # Independent two-configuration bath energies, one per ZZ eigenvalue.
    angles = np.arctan(np.array([0.6, 1.4]) * b / g)
    factors = np.cos((angles[0] + np.array([1, -1]) * angles[1]) / 2)
    half = np.kron(*(rx(-2 * np.pi * dt * g * f) for f in factors))
    phase = np.exp(2j * np.pi * dt * np.hypot(g, b * np.array([0.6, 1.4, 1.4, 0.6])))
    psi = np.linalg.matrix_power(half @ np.diag(phase) @ half, 2) @ (np.ones(4) / 2)
    np.testing.assert_allclose(
        result.matrices["linear"][:2, :2], _pairs(abs(psi) ** 2, 2), atol=1e-13
    )


def test_reject_invalid_cover_and_time_grid():
    graph = ClusterLattice(3, ((0, 1), (1, 2)))
    with pytest.raises(ValueError, match="cover every"):
        CoherentCoreSimulator(lattice=graph, core_size=2, regions=[[1, 2]], hamiltonian=1)
    sim = CoherentCoreSimulator(lattice=graph, core_size=2, regions=graph.edges, hamiltonian=1)
    with pytest.raises(ValueError, match="integer multiple"):
        sim.run([[0, 1, 0], [1, 0, 1]], 0.3)


@pytest.mark.parametrize("site", [False, 0.0])
def test_regions_reject_noninteger_aliases(site):
    graph = ClusterLattice(2, ((0, 1),))
    with pytest.raises(TypeError, match="integer"):
        CoherentCoreSimulator(lattice=graph, core_size=2, regions=[(site, 1)], hamiltonian=1)
    with pytest.raises(TypeError, match="integer"):
        CoherentCoreSimulator(
            lattice=ClusterLattice.square(1, 2),
            core_size=2,
            regions=[((0, site), (0, 1))],
            hamiltonian=1,
        )


def test_regions_reject_repeated_sites_including_mapped_aliases():
    graph = ClusterLattice(2, ((0, 1),))
    with pytest.raises(ValueError, match="distinct"):
        CoherentCoreSimulator(lattice=graph, core_size=2, regions=[(0, 0), (1,)], hamiltonian=1)
    with pytest.raises(ValueError, match="distinct"):
        CoherentCoreSimulator(
            mapper=OneDMap(2, 2),
            core_size=2,
            regions=[(0, (0, 0)), (1, 2), (2, 3)],
            hamiltonian=1,
        )


def test_custom_cover_keeps_correlated_disconnected_overlap_in_label_order():
    labels = ("a", (1, 2), 9, "d")
    a, b, c, d = labels
    graph = ClusterLattice(labels, [(a, b), (a, c), (b, d), (c, d)])
    sim = CoherentCoreSimulator(
        lattice=graph,
        core_size=3,
        regions=[(a, b, c), (b, c, d)],
        hamiltonian=1,
        initial_state=[[1, 0], [1, 0], [0, 1], [0, 1]],
        reconstruction="linear",
    )
    assert sim.region_weights == {(a, b, c): 1, (b, c, d): 1, (b, c): -1}
    c0 = sim.run_trajectory([[0, 1, 1], [1, 0, 1]], 0.1, read_steps=[0])[0]
    assert c0.correlation_matrix[1, 2] == -1
    assert c0.correlation_matrix[0, 3] == 0


@pytest.mark.parametrize(
    "name,n,q,count,largest",
    [
        ("diamond", 50, 24, 89, 24),
        ("dimer", 54, 20, 186, 18),
    ],
)
def test_paper_grouped_covers(name, n, q, count, largest):
    from examples.ccs_annealing import grouped_boxes

    # Geometry alone fixes the weights, independently of the disorder.
    sim = CoherentCoreSimulator(
        lattice=ClusterLattice(n, ()),
        core_size=q,
        hamiltonian=1,
        bath="conditional",
        regions=grouped_boxes(name, q),
    )
    assert len(sim.region_weights) == count
    assert max(map(len, sim.region_weights)) == largest


def test_figure_scores_separate_reference_error_from_prediction_difference():
    from examples.ccs_annealing import score

    # The upper triangle is in lexicographic order. Its first entry
    # differs from the MPS reference by 0.1 and from the plot by 0.05.
    pairs = np.array([[1, 0.4, 0.4], [0.4, 1, 0], [0.4, 0, 1]])
    reference = np.array([0.3, 0.4, 0])
    predicted = np.array([0.35, 0.4, 0])
    scores = score({"linear": pairs, "log": pairs}, reference, {"log": predicted})
    assert scores["log"] == pytest.approx(
        dict(error_percent=20, figure_error_percent=10, max_abs_vs_figure=0.05, min_G1=0.2)
    )
    assert scores["linear"] == pytest.approx(dict(error_percent=20, min_G1=0.2))


def test_paper_runner_rejects_single_precision_at_two_ns(tmp_path):
    from examples.ccs_annealing import FOLDERS, benchmark
    from pepsy.backends import backend_numpy

    lattice = ClusterLattice.square(8, 8, cyclic=(False, True))
    ends = np.array([[8 * x + y for x, y in edge] for edge in lattice.edges])
    folder = tmp_path / "instances" / FOLDERS["cylinder"]
    folder.mkdir(parents=True)
    np.savez(folder / "seed00.npz", i=ends[:, 0], j=ends[:, 1], Jij=np.ones(len(ends)))
    target = tmp_path / "correlations" / "mps" / FOLDERS["cylinder"] / "2ns" / "chi1024"
    target.mkdir(parents=True)
    np.savez(target / "correlations_uppertriangular_20_seeds.npz", corrs=np.ones((1, 2016)))
    np.savetxt(tmp_path / "ADV1.csv", [[0, 5.596, 0.113], [1, 0, 1]])
    with pytest.raises(ValueError, match="double-precision"):
        benchmark(tmp_path, core_size=1, precision="paper", to_backend=backend_numpy(np.complex64))


def test_archived_torus_one_step_and_frequency_convention():
    sim = CoherentCoreSimulator(
        lattice=ClusterLattice.square(4, 4, cyclic=True),
        core_size=16,
        hamiltonian=-1,
        initial_state=np.tile([np.cos(np.pi / 36), np.sin(np.pi / 36)], (16, 1)),
    )
    schedule = [[t, -2 / (2 * np.pi), 1 / (2 * np.pi)] for t in (0, 0.25)]
    zz = sim.run(schedule, 0.25).correlation_matrix
    assert zz.mean() == pytest.approx(0.5695307041093736, abs=1e-13)
