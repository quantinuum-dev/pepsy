"""Cross-check CCS gate exports against independent density evolution."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.backends import build_backend
from pepsy.optimizers import CoherentCoreSimulator, MpoOptimizer
from pepsy.tensors import OneDMap


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("precision", ["complex128", "complex64"])
@pytest.mark.parametrize("attenuation", [1.0, 0.9999])
def test_ising_export_to_mpo(device, precision, attenuation):
    """Three RZZs in native chain order must act as a density conjugation."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    convert = build_backend(device, dtype=getattr(torch, precision), set_default=False)
    rng = np.random.default_rng(42)
    kets = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    kets /= np.linalg.norm(kets, axis=1, keepdims=True)
    sim = CoherentCoreSimulator(
        kets,
        core_size=4,
        mapper=OneDMap(2, 2),
        hamiltonian=[-0.4, 0.2, -0.8, 0.9],
        to_backend=convert,
    )
    stream = sim.ising_gates(
        [(0, 1.1, 0.6), (0.05, 0.3, 1.1)], time_grid=[0, 0.015, 0.05], format="dense"
    )
    gates = [(gate, sites) for gate, sites in stream if len(sites) == 2][:3]
    assert [sites for _, sites in gates] == [(0, 3), (0, 1), (1, 2)]
    # A real norm change must still take the nonunitary target path.
    last, where = gates[-1]
    gates[-1] = last * attenuation, where
    assert MpoOptimizer._is_unitary_gate(gates[-1][0]) == (attenuation == 1.0)
    ket = np.kron(np.kron(kets[0], kets[1]), np.kron(kets[2], kets[3]))
    for gate, sites in gates:
        matrix = gate.detach().cpu().numpy().reshape(4, 4)
        front = np.moveaxis(ket.reshape((2,) * 4), sites, (0, 1))
        update = matrix @ front.reshape(4, -1)
        ket = np.moveaxis(update.reshape(front.shape), (0, 1), sites).ravel()
    rho = qtn.MPO_product_operator([np.outer(k, k.conj()) for k in kets])
    rho.apply_to_arrays(convert)
    opt = MpoOptimizer(rho, gates, chi=16, mode="svd", contraction_opt="greedy")
    opt.run(cutoff=0.0, progbar=False)
    np.testing.assert_allclose(
        opt.p.to_dense().detach().cpu().numpy(),
        np.outer(ket, ket.conj()),
        rtol=0,
        atol=1e-5 if precision == "complex64" else 2e-12,
    )


@pytest.mark.parametrize("mode", ["dmt", "svd"])
@pytest.mark.parametrize("edge", [(0, 2), (2, 0)])
def test_native_nonlocal_hops_preserve_density(mode, edge):
    """Every cut of a three-site spinless operator has rank at most four."""
    pytest.importorskip("symmray")
    from pepsy.tensors import Fermion, ps_to_mpo, trace_mpo

    model = Fermion(spinful=False, symmetry="U1")
    rho = ps_to_mpo(3, fermion=model, occupations=[1, 0, 0])
    edges = [edge, (0, 1), (1, 2)]
    gate = model.hopping_gate(0.35, t=1.0)
    gates = [(gate, edge) for edge in edges]
    opt = MpoOptimizer(rho, gates, chi=4, mode=mode, contraction_opt="greedy")
    options = (
        dict(dmt_variant="density", dmt_regions=[(i,) for i in range(3)])
        if mode == "dmt"
        else {}
    )
    out = opt.run(cutoff=0.0, progbar=False, **options)
    # Evolve an independent three-dimensional single-particle wavefunction.
    psi = np.array([1.0, 0.0, 0.0], dtype=complex)
    for i, j in edges:
        psi[[i, j]] = np.cos(0.35) * psi[[i, j]] + 1j * np.sin(0.35) * psi[[j, i]]
    values = [trace_mpo(out, model.observable("number"), i) for i in range(3)]
    np.testing.assert_allclose(
        [trace_mpo(out), *values], [1.0, *abs(psi) ** 2], rtol=0, atol=2e-12
    )
    assert not out[0].bonds(out[2])


@pytest.mark.parametrize("side", ["ket", "bra", "both"])
def test_native_nonlocal_svd_layer_order_and_compression(side):
    """A rank-one cap keeps the largest component after conjugating a projector."""
    pytest.importorskip("symmray")
    from pepsy.tensors import Fermion, ps_to_mpo, trace_mpo

    model = Fermion(spinful=False, symmetry="U1")
    rho = ps_to_mpo(3, fermion=model, occupations=[1, 0, 0])
    gate = model.hopping_gate(0.35, t=1.0)
    pair = {"ket": (gate, None), "bra": (None, gate), "both": gate}[side]
    chi = 1 if side == "both" else 4
    opt = MpoOptimizer(rho, [(pair, (0, 2))], chi=chi, mode="svd", contraction_opt="greedy")
    out = opt.run(cutoff=1e-12, progbar=False)
    # One-sided evolution retains the original amplitude in the trace.
    # The largest two-sided Schmidt component carries its squared modulus.
    expected = np.cos(0.35) ** (2 if side == "both" else 1)
    np.testing.assert_allclose(trace_mpo(out), expected, rtol=0, atol=2e-12)
    assert not out[0].bonds(out[2])
    assert max(out.bond_sizes()) <= chi


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_graded_flux_replay_on_torch(device, precision):
    """A directed triangle exercises a reversed nonlocal hop with nonzero phase."""
    pytest.importorskip("symmray")
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    from pepsy.operators import ClusterLattice
    from pepsy.optimizers import FermionicCoreSimulator
    from pepsy.tensors import Fermion, ps_to_mpo, trace_mpo

    initial = [(1, 0), (0, 1), (0, 0)]
    sim = FermionicCoreSimulator(
        initial, core_size=3, t=[1, 0.9, -0.7], U=3, peierls_angle=[0.2, 0.3, -0.1],
        lattice=ClusterLattice(3, [(0, 1), (1, 2), (2, 0)]),
    )
    convert = build_backend(device, dtype=getattr(torch, precision), set_default=False)
    model = Fermion(spinful=True, symmetry="U1U1", dtype=precision, to_backend=convert)
    rho = ps_to_mpo(3, fermion=model, occupations=initial, dtype=precision, to_backend=convert)
    gates = sim.hubbard_gates(0.25, fermion=model)
    opt = MpoOptimizer(rho, gates, chi=16, mode="svd", contraction_opt="greedy")
    out = opt.run(cutoff=0, progbar=False)
    assert opt.backend_info()["device"].split(":")[0] == device
    values = [
        complex(trace_mpo(out, model.observable(name), i))
        for i in range(3)
        for name in ("number_up", "number_down")
    ]
    np.testing.assert_allclose(
        values, sim.run(0.25).occupations, rtol=0, atol=1e-5 if precision == "complex64" else 2e-12
    )
    assert not out[0].bonds(out[2])


@pytest.mark.parametrize("mode", ["dmt", "svd"])
def test_exported_hubbard_hops_match_sector(mode):
    """Spinful version using the public CCS export and an exact sector oracle."""
    pytest.importorskip("symmray")
    from pepsy.operators import ClusterLattice
    from pepsy.optimizers import FermionicCoreSimulator
    from pepsy.tensors import Fermion, ps_to_mpo, trace_mpo

    initial = [(1, 0), (0, 1), (0, 0)]
    model = Fermion(spinful=True, symmetry="U1U1")
    sim = FermionicCoreSimulator(
        initial, core_size=3, t=1, U=3, formula="first-order",
        lattice=ClusterLattice(3, [(0, 2), (0, 1), (1, 2)]),
    )
    rho = ps_to_mpo(3, fermion=model, occupations=initial)
    gates = sim.hubbard_gates(0.35, fermion=model)
    opt = MpoOptimizer(rho, gates, chi=16, mode=mode, contraction_opt="greedy")
    options = (
        dict(dmt_variant="density", dmt_regions=[(i,) for i in range(3)])
        if mode == "dmt"
        else {}
    )
    out = opt.run(cutoff=0.0, progbar=False, **options)
    values = [
        trace_mpo(out, model.observable(name), i)
        for i in range(3)
        for name in ("number_up", "number_down")
    ]
    np.testing.assert_allclose(
        [trace_mpo(out), *values], [1.0, *sim.run(0.35).occupations], rtol=0, atol=2e-12
    )
    assert not out[0].bonds(out[2])
