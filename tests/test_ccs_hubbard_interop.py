"""The same pi-flux Hubbard circuit in Dirac, determinant and graded tensor bases."""

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import (
    FermionicCoreSimulator,
    MpoOptimizer,
    MpsOptimizer,
    PepsOptimizer,
    blocked_fermion_mps,
    blocked_fermion_operator,
)
from pepsy.tensors import Fermion, measure_obs, ps_to_mpo, ps_to_mps, ps_to_peps, trace_mpo


SITES = ((0, 0), (0, 1), (1, 0), (1, 1))
INITIAL = dict(zip(SITES, [(1, 0), (0, 1), (0, 0), (1, 0)], strict=True))


def _plaquette():
    # Preserve the horizontal-then-vertical chronology in the Julia replay.
    edges = [(SITES[i], SITES[j]) for i, j in [(0, 1), (2, 3), (0, 2), (1, 3)]]
    return FermionicCoreSimulator(
        INITIAL,
        lattice=ClusterLattice.from_edges(SITES, edges),
        core_size=4,
        t=[1, 1, 1, -1],
        U=8,
        formula="first-order",
    )


def _readout(result):
    return np.column_stack((result.occupations.reshape(4, 2), result.double_occupancy))


def test_full_plaquette_matches_independent_patchwork_hubbard_example():
    # The last four exact_* rows from examples/patchwork_hubbard.jl. These
    # use an independent 256-amplitude occupation-state replay in Julia.
    expected = [
        [0.7129464941397837, 0.06086346169826416, 0.019086354221572056],
        [0.09441524924764548, 0.8605550219691424, 0.013770821527373554],
        [0.5197732328078893, 0.010436944072039383, 0.003233543195202136],
        [0.6728650238046766, 0.06814457226055158, 0.019909363066664406],
    ]
    result = _plaquette().run(0.15, steps=4)
    assert result.sites == SITES
    np.testing.assert_allclose(_readout(result), expected, rtol=0, atol=1e-13)


def test_fermionic_peps_replays_coordinate_gates():
    torch = pytest.importorskip("torch")
    pytest.importorskip("symmray")
    from pepsy.backends import backend_torch

    backend = backend_torch("cpu", dtype=torch.complex128)
    model = Fermion(spinful=True, symmetry="U1U1", to_backend=backend)
    peps = ps_to_peps(2, 2, fermion=model, occupations=INITIAL, to_backend=backend)
    sim = _plaquette()
    gates = sim.hubbard_gates(0.15, fermion=model, format="peps")
    opt = PepsOptimizer(
        peps,
        gates,
        chi=16,
        normalize_initial=False,
        boundary_convergence=False,
        contraction_opt="greedy",
    )
    # One gate per edge. The two-site spinful operator has rank up to 16.
    state = opt.run(
        k_2q_batch=1,
        optimize=False,
        measure_infidelity=False,
        normalize_final=False,
        cutoff=1e-14,
    )
    measured = [
        [
            complex(
                state.local_expectation_exact(model.observable(name), (site,), optimize="greedy")
            )
            for name in ("number_up", "number_down", "doublon")
        ]
        for site in SITES
    ]
    np.testing.assert_allclose(measured, _readout(sim.run(0.15)), atol=1e-12, rtol=0)


@pytest.mark.parametrize("symmetry", ["U1U1", "Z2Z2", "U1", "Z2"])
def test_same_flux_circuit_in_core_mps_blocks_and_mpo_dmt(symmetry):
    pytest.importorskip("symmray")
    # Complex hopping and an occupied spectator expose grading and orientation.
    initial = [(1, 0), (0, 1), (0, 0)]
    model = Fermion(spinful=True, symmetry=symmetry)
    sim = FermionicCoreSimulator(
        initial,
        core_size=3,
        t=[1, 0.9, -0.7],
        U=3,
        peierls_angle=[0.2, 0.3, -0.1],
        lattice=ClusterLattice(3, [(0, 1), (1, 2), (2, 0)]),
    )
    gates = sim.hubbard_gates(0.25, fermion=model)
    reference = sim.run(0.25)
    # Deliberately insert the dictionary in reverse physical order.
    by_site = {i: initial[i] for i in reversed(range(3))}
    ket = ps_to_mps(3, fermion=model, occupations=by_site)
    rho = ps_to_mpo(3, fermion=model, occupations=by_site)
    blocks = [(0, 1), (2,)]
    ordinary = MpsOptimizer(ket, gates, chi=16, mode="svd", contraction_opt="greedy")
    blocked = blocked_fermion_mps(ket, gates, blocks, chi=16)
    dmt = MpoOptimizer(rho, gates, chi=16, mode="dmt", contraction_opt="greedy")
    psi = ordinary.run(cutoff=0, progbar=False)
    grouped = blocked.run(cutoff=0, progbar=False)
    result = dmt.run(
        progbar=False,
        cutoff=0,
        dmt_variant="density",
        dmt_regions=[(i,) for i in range(3)],
        dmt_check_regions=True,
        dmt_diagnostics=True,
    )
    assert trace_mpo(result) == pytest.approx(1, abs=2e-13)
    assert result.max_bond() <= 16
    assert len(dmt.get_dmt_reports()) == len(gates)
    for i in range(3):
        for name, expected in (
            ("number_up", reference.occupations[2 * i]),
            ("number_down", reference.occupations[2 * i + 1]),
            ("doublon", reference.double_occupancy[i]),
        ):
            value = trace_mpo(result, model.observable(name), i)
            assert value == pytest.approx(expected, abs=2e-13)
    for where in ((0, 2), (2, 1), (1, 0)):
        hop = model.hopping_operator(peierls_angle=0.32)
        lifted, support = blocked_fermion_operator(hop, where, blocks)
        kwargs = dict(ind_id="k{}", contraction_opt="greedy")
        expected = measure_obs(psi, hop, where, **kwargs)
        assert abs(expected) > 1e-3
        assert trace_mpo(result, hop, where) == pytest.approx(expected, abs=2e-13)
        assert measure_obs(grouped, lifted, support, **kwargs) == pytest.approx(expected, abs=2e-13)


@pytest.mark.parametrize(
    "family,width,regions",
    [("F0", 12, 15), ("F1", 12, 17), ("F2", 13, 21), ("F3", 14, 11), ("F4", 15, 15)],
)
def test_table_i_region_families(family, width, regions):
    from examples.ccs_hubbard import quench, square_regions

    sim, signs = quench("square4", None, 2**26, family=family)
    assert sim.core_size == width
    assert len(sim.region_weights) == regions
    assert signs.shape == (16,)
    cover = square_regions(6, family)
    assert max(map(len, cover)) == width
    assert len(set().union(*cover)) == 36


def test_square_quench_reproduces_table_i_staggered_spin_error():
    from examples.ccs_hubbard import quench, readouts

    sim, signs = quench("square4", None, 2**22, family="F0")
    (result,) = readouts(sim, target_time=1.2)
    # Full 16-site sector replay, recorded in the Hubbard validation note.
    reference = 0.6092188111599722
    error = abs(np.mean(signs * result.spin_density) - reference)
    assert error == pytest.approx(2.99e-4, abs=5e-7)
    np.testing.assert_allclose(result.diagnostics()["particle_numbers"], [7, 8], atol=1e-11, rtol=0)
