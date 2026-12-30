"""Check spin sectors against interleaved Jordan-Wigner and native fermion circuits."""

from functools import reduce
from itertools import combinations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from pepsy.operators import ClusterLattice
from pepsy.optimizers import (
    FermionicCoreResult,
    FermionicCoreSimulator,
    FermionicMpsSimulator,
    MpsOptimizer,
)
from pepsy.tensors import Fermion, OneDMap, SymGateStream, ps_to_mps


_INITIAL = ((1, 0), (0, 1), (1, 0), (0, 0))


def _jw_reference(initial, dt, steps, layers, interaction, *, mirrored=False):
    """Full Fock space, site-major ordering and independent matrix exponentials."""
    n = 2 * len(initial)
    identity = sp.eye(2)
    z = sp.diags([1.0, -1.0])
    lower = sp.csr_matrix([[0, 1], [0, 0]])
    c = [reduce(sp.kron, [z] * p + [lower] + [identity] * (n - p - 1)) for p in range(n)]
    numbers = [a.T @ a for a in c]
    onsite = sum(u * numbers[2 * i] @ numbers[2 * i + 1] for i, u in enumerate(interaction))
    ket = reduce(np.kron, np.eye(2)[np.ravel(initial)]).astype(complex)
    gates = []
    for layer in layers:
        seq = []
        for i, j, spin, strength in layer:
            term = strength * c[2 * i + spin].T @ c[2 * j + spin]
            seq.append(1j * dt * (term + term.conj().T))
        gates.append(seq)
    for depth in range(steps):
        k = depth % 2 if mirrored else 0
        for generator in (*gates[k], -1j * dt * onsite, *gates[1 - k]):
            ket = expm_multiply(generator, ket)
    table = np.array([number.diagonal() for number in numbers])
    probability = abs(ket) ** 2
    return table @ probability, (table * probability) @ table.T


@pytest.mark.parametrize("formula", ["symmetric", "first-order"])
def test_flux_ring_against_full_jordan_wigner(formula):
    lattice = ClusterLattice(4, ((2, 1), (1, 0), (2, 3), (0, 3)))
    t = np.array([1, -1.2, 0.75, 1.1])
    phi = np.array([0.35, 0.17, 0, -0.25])
    interaction = [1.3, 0.0, 0.7, -1.2]
    sim = FermionicCoreSimulator(
        _INITIAL,
        core_size=4,
        lattice=lattice,
        t={edge[::-1]: v for edge, v in zip(lattice.edges, t)},
        peierls_angle={edge[::-1]: -a for edge, a in zip(lattice.edges, phi)},
        U=interaction.__getitem__,
        formula=formula,
    )
    assert sim.sector_shapes == {(0, 1, 2, 3): (6, 4)}
    assert sim.statevector_bytes == 24 * 16
    assert sim.backend_info()["dtype"] == "complex128"
    scale = 0.5 if formula == "symmetric" else 1
    layer = [
        (i, j, spin, scale * v * np.exp(1j * a))
        for (i, j), v, a in zip(lattice.edges, t, phi)
        for spin in (0, 1)
    ]
    layers = (layer, layer[::-1] if formula == "symmetric" else [])
    expected, joint = _jw_reference(_INITIAL, 0.43, 3, layers, interaction)
    result, info = sim.run(0.43, steps=3, return_info=True)
    assert isinstance(result, FermionicCoreResult)
    diagnostics = result.diagnostics()
    np.testing.assert_allclose(diagnostics["particle_numbers"], (2, 1), atol=1e-13)
    np.testing.assert_allclose(diagnostics["number_variances"], 0, atol=1e-13)
    assert diagnostics["min_pair_probability"] >= -1e-13
    assert diagnostics["min_covariance_eigenvalue"] >= -1e-13
    assert info == sim.info and info["step"] == 3
    np.testing.assert_allclose(result.occupations, expected, atol=1e-13)
    np.testing.assert_allclose(result.joint_occupations, joint, atol=1e-13)
    spin = np.kron(np.eye(4), [[1, -1]])
    np.testing.assert_allclose(result.spin_density, spin @ expected, atol=1e-13)
    np.testing.assert_allclose(result.spin_correlations, spin @ joint @ spin.T, atol=1e-13)
    np.testing.assert_allclose(
        result.holon_density,
        1 - expected.reshape(4, 2).sum(axis=1) + np.diag(joint, 1)[::2],
        atol=1e-13,
    )


def test_blocked_odd_particle_flux_ring_against_full_jordan_wigner():
    pytest.importorskip("symmray")
    # Cross the middle block with a reversed hop and break time reversal.
    edges = ((3, 0), (0, 1), (2, 1), (2, 3))
    angles = (0.2, 0, -0.4, 0.15)
    interaction = [2, -1, 0.5, 1]
    hops = [
        (i, j, spin, 0.5 * np.exp(1j * angle))
        for (i, j), angle in zip(edges, angles)
        for spin in (0, 1)
    ]
    mean, joint = _jw_reference(_INITIAL, 0.37, 3, (hops, hops[::-1]), interaction)
    sim = FermionicMpsSimulator(
        _INITIAL,
        t=1,
        U=interaction,
        lattice=ClusterLattice(4, edges),
        peierls_angle=angles,
        blocks=((0,), (1, 2), (3,)),
        chi=16,
    )
    result = sim.run(0.37, steps=3)
    np.testing.assert_allclose(result.occupations, mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.joint_occupations, joint, atol=1e-12, rtol=0)


def test_mirrored_chain_overlaps_restrict_global_short_long_layers():
    sim = FermionicCoreSimulator(_INITIAL, core_size=3, t=1, U=-2, formula="mirrored")
    assert sim.region_weights == {(0, 1, 2): 1, (1, 2, 3): 1, (1, 2): -1}
    series = sim.run_trajectory(0.37, steps=5, read_steps=[3, 1, 0, 1])
    assert list(series) == [0, 1, 3]
    np.testing.assert_array_equal(series[0].occupations, np.ravel(_INITIAL))
    for depth in (1, 3):
        mean, covariance = np.zeros(8), np.zeros((8, 8))
        for a, b, sign in ((0, 3, 1), (1, 4, 1), (1, 3, -1)):
            layers = [[(i - a, i - a + 1, (i + k) % 2, 1) for i in range(a, b - 1)] for k in (0, 1)]
            n, nn = _jw_reference(_INITIAL[a:b], 0.37, depth, layers, [-2] * (b - a), mirrored=True)
            sl = slice(2 * a, 2 * b)
            mean[sl] += sign * n
            covariance[sl, sl] += sign * (nn - np.outer(n, n))
        expected = covariance + np.outer(mean, mean)
        np.fill_diagonal(expected, mean)
        result = series[depth]
        np.testing.assert_allclose(result.occupations, mean, atol=2e-14)
        np.testing.assert_allclose(result.joint_occupations, expected, atol=2e-14)
        np.testing.assert_allclose(result.covariance[:2, 6:], 0, atol=2e-14)
        np.testing.assert_allclose(result.occupations.reshape(-1, 2).sum(0), [2, 1])
    assert series[3].joint_occupations.min() < 0  # preserve finite-cover failures
    assert series[3].diagnostics()["min_pair_probability"] < 0
    np.testing.assert_array_equal(
        sim.run(0.37, steps=1).joint_occupations, series[1].joint_occupations
    )


def test_square_pi_flux_and_swap_order_under_mapping():
    lattice = ClusterLattice.square(2, 2)
    mapper = OneDMap(2, 2, mode="snake")
    pattern = dict(zip(lattice.sites, _INITIAL))
    signs = [(-1) ** i if i == k else 1 for (i, _), (k, _) in lattice.edges]
    sim = FermionicCoreSimulator(
        pattern, core_size=4, lattice=lattice, mapper=mapper, t=signs, U=8, formula="square"
    )
    # The vertical hop at x=1 precedes the two horizontal hops, then x=0.
    bonds = [(2, 3, -1), (0, 2, 1), (1, 3, 1), (0, 1, 1)]
    forward = [(i, j, spin, sign / 2) for i, j, sign in bonds for spin in (0, 1)]
    expected, joint = _jw_reference(_INITIAL, 0.23, 3, (forward, forward[::-1]), [8] * 4)
    result = sim.run(0.23, steps=3)
    order = [2 * lattice.sites.index(site) + s for site in result.sites for s in range(2)]
    np.testing.assert_allclose(result.occupations, expected[order], atol=5e-14)
    np.testing.assert_allclose(result.joint_occupations, joint[np.ix_(order, order)], atol=5e-14)


@pytest.mark.parametrize("length", [3, 4, 6])
def test_square_rectangle_cover_conserves_spin_with_vacancy(length):
    lattice = ClusterLattice.square(length, length)
    initial = {s: (1, 0) if sum(s) % 2 == 0 else (0, 1) for s in lattice.sites}
    initial[(0, 0)] = (0, 0)
    sim = FermionicCoreSimulator(initial, core_size=4, lattice=lattice, t=1, U=8, formula="square")
    assert max(map(len, sim.region_weights)) == 4
    result = sim.run(0.15, steps=3)
    np.testing.assert_allclose(
        result.occupations.reshape(-1, 2).sum(0), np.sum(list(initial.values()), axis=0), atol=1e-12
    )


@pytest.mark.optional
@pytest.mark.parametrize(
    "formula,symmetry",
    [
        ("mirrored", "U1U1"),
        ("symmetric", "Z2Z2"),
        ("square", "U1"),
        ("first-order", "Z2"),
    ],
)
def test_native_stream_replays_asymmetric_product_in_mps(formula, symmetry):
    pytest.importorskip("symmray")
    lattice = ClusterLattice.square(2, 2) if formula == "square" else None
    sim = FermionicCoreSimulator(
        _INITIAL, core_size=4, lattice=lattice, t=1, U=-2, peierls_angle=0.37, formula=formula
    )
    fermion = Fermion(symmetry=symmetry)
    state = ps_to_mps(4, fermion=fermion, occupations=_INITIAL, dtype="complex128", seed=7)
    stream = sim.hubbard_gates(0.2, steps=2, fermion=fermion)
    assert isinstance(stream, SymGateStream)
    assert stream.order == (1 if formula == "first-order" else 2)
    out = MpsOptimizer(state, stream, chi=16, mode="swap").run(
        progbar=False, cutoff=1e-13, stabilize_unitary=False
    )
    norm, ket, bra = out.make_norm(return_all=True)
    denominator = norm.contract(all, optimize="greedy")
    observed = []
    for i in range(4):
        for name in ("number_up", "number_down", "double"):
            probe = ket.copy()
            probe.gate_(fermion.observable(name), (i,), contract=False)
            observed.append((bra | probe).contract(all, optimize="greedy") / denominator)
    result = sim.run(0.2, steps=2)
    expected = np.column_stack((result.occupations.reshape(-1, 2), result.double_occupancy))
    np.testing.assert_allclose(np.reshape(observed, (4, 3)), expected, atol=2e-12)


def test_fixed_parent_first_order_and_full_bath_are_direct_observable_sums():
    sim = FermionicCoreSimulator(_INITIAL, core_size=2, t=1, U=3)
    pieces = []
    for a, b in ((0, 3), (1, 4), (1, 3), (0, 4)):
        hops = [(i, i + 1, spin, 0.5) for i in range(b - a - 1) for spin in (0, 1)]
        mean, joint = _jw_reference(_INITIAL[a:b], 0.45, 3, (hops, hops[::-1]), [3] * (b - a))
        sl = slice(2 * (1 - a), 2 * (3 - a))
        pieces.append((mean[sl], joint[sl, sl]))
    bare = sim.run_parent(0.45, (2, 1), steps=3)
    assert bare.sites == (1, 2)
    np.testing.assert_allclose(bare.joint_occupations, pieces[2][1], atol=1e-14)
    corrected = sim.run_parent(0.45, (1, 2), steps=3, bath_order=1)
    assert corrected.info["regions"] == 3
    for k, actual in enumerate((corrected.occupations, corrected.joint_occupations)):
        expected = pieces[0][k] + pieces[1][k] - pieces[2][k]
        np.testing.assert_allclose(actual, expected, atol=1e-14)
    full, info = sim.run_parent(
        0.45, (1, 2), steps=3, bath_order=2, max_regions=1, return_info=True
    )
    assert info["regions"] == 1
    np.testing.assert_allclose(full.joint_occupations, pieces[3][1], atol=1e-14)


def test_bath_boundary_pruning_matches_all_second_order_subsets():
    lattice = ClusterLattice.square(2, 3)
    initial = dict(zip(lattice.sites, (*_INITIAL, (1, 1), (0, 1))))
    parent = ((0, 0), (0, 1))
    bath = [i for i in lattice.sites if i not in parent]
    sim = FermionicCoreSimulator(
        initial, lattice=lattice, core_size=2, t=1, U=2, mapper=OneDMap(2, 3)
    )
    result = sim.run_parent(0.32, parent, steps=2, bath_order=2)
    expected = np.zeros((4, 4))
    # Four bath sites. The alternating sums in Eq. 10 give coefficients
    # 1-4+6, 1-3 and 1 for all isolated, one-site and two-site runs.
    for k, weight in enumerate((3, -2, 1)):
        for subset in combinations(bath, k):
            sites = (*result.sites, *subset)
            graph = ClusterLattice(
                sites, [(i, j) for i, j in lattice.edges if i in sites and j in sites]
            )
            reference = FermionicCoreSimulator(
                {s: initial[s] for s in sites}, lattice=graph, core_size=len(sites), t=1, U=2
            ).run(0.32, steps=2)
            expected += weight * reference.joint_occupations[:4, :4]
    assert result.info["regions"] < 11
    np.testing.assert_allclose(result.joint_occupations, expected, atol=1e-14)


def test_parent_size_and_bath_budget_guards():
    sim = FermionicCoreSimulator(_INITIAL, core_size=2, t=1, U=0, max_sector_size=9)
    with pytest.raises(ValueError, match="max_sector_size"):
        sim.run_parent(0.1, (1, 2), bath_order=2)
    with pytest.raises(ValueError, match="max_regions"):
        sim.run_parent(0.1, (1, 2), bath_order=1, max_regions=2)
    with pytest.raises(ValueError, match="bath_order"):
        sim.run_parent(0.1, (1, 2), bath_order=3)
    with pytest.raises(ValueError, match="distinct"):
        sim.run_parent(0.1, (1, 1))
    with pytest.raises(ValueError, match="parent"):
        sim.run_parent(0.1, (1, 2, 3))


def test_invalid_inputs_and_sector_cap_precede_execution():
    with pytest.raises(TypeError, match="initial_state"):
        FermionicCoreSimulator({False: (0, 0), 1: (1, 0)}, core_size=2, t=1, U=0)
    with pytest.raises(ValueError, match="Occupation keys"):
        FermionicCoreSimulator({1: (0, 0), 2: (1, 0)}, core_size=2, t=1, U=0)
    with pytest.raises(ValueError, match="max_sector_size"):
        FermionicCoreSimulator(_INITIAL, core_size=4, t=1, U=0, max_sector_size=23)
    with pytest.raises(TypeError, match="integer"):
        FermionicCoreSimulator([(0.5, 0)], core_size=1, t=1, U=0)
    with pytest.raises(ValueError, match="binary"):
        FermionicCoreSimulator([(0, 2)], core_size=1, t=1, U=0)
    with pytest.raises(ValueError, match="peierls_angle"):
        FermionicCoreSimulator(_INITIAL, core_size=2, t=1, U=0, peierls_angle=np.nan)
    with pytest.raises(ValueError, match="cover"):
        FermionicCoreSimulator(_INITIAL, core_size=3, t=1, U=0, regions=[(0, 1)])
    with pytest.raises(ValueError, match="open square"):
        FermionicCoreSimulator(_INITIAL, core_size=3, t=1, U=0, formula="square")
    sim = FermionicCoreSimulator(_INITIAL, core_size=2, t=1, U=0)
    with pytest.raises(ValueError, match="read_steps"):
        sim.run_trajectory(0.23, steps=1, read_steps=[2])
    with pytest.raises(TypeError, match="steps"):
        sim.run(0.1, steps=True)
    with pytest.raises(TypeError, match="spinful"):
        sim.hubbard_gates(0.2, fermion=Fermion(spinful=False))


def test_translated_circuits_reuse_identical_dynamics_only():
    # Same geometry and sectors, distinct orientation and interaction history.
    initial = [(0, 1), (1, 0)] * 5
    uniform = FermionicCoreSimulator(initial, core_size=4, t=1, U=-2, formula="mirrored")
    unique = FermionicCoreSimulator(
        initial, core_size=4, t=1, U=np.arange(10) - 5, formula="mirrored"
    )
    for sim, count in ((uniform, 2), (unique, 13)):
        result = sim.run(0.2, steps=3)
        assert result.info["distinct_circuits"] == count
        occupations = np.zeros_like(result.occupations)
        covariance = np.zeros_like(result.covariance)
        for region, weight in sim.region_weights.items():
            values = sim.run_parent(0.2, region, steps=3)
            modes = [2 * i + s for i in region for s in (0, 1)]
            occupations[modes] += weight * values.occupations
            covariance[np.ix_(modes, modes)] += weight * values.covariance
        np.fill_diagonal(covariance, occupations * (1 - occupations))
        np.testing.assert_allclose(occupations, result.occupations, rtol=0, atol=3e-15)
        np.testing.assert_allclose(covariance, result.covariance, rtol=0, atol=3e-15)


def test_large_sector_rotation_matches_numpy_for_both_spin_axes(monkeypatch):
    pytest.importorskip("numba")
    from pepsy.optimizers.ccs import _fermion_sector as sectors

    sim = FermionicCoreSimulator(
        [(0, 1), (1, 0)] * 6, core_size=12, t=1, U=-2, peierls_angle=0.3, formula="mirrored"
    )
    optimized = sim.run(0.2, steps=2)
    monkeypatch.setattr(sectors, "_rotation_kernel", lambda: sectors._rotate)
    reference = sim.run(0.2, steps=2)
    np.testing.assert_allclose(
        optimized.joint_occupations, reference.joint_occupations, rtol=0, atol=2e-14
    )
