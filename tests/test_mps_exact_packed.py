"""Exact grouped-charge replay against independent existing replay paths."""

from math import comb

import numpy as np
import pytest
import quimb.tensor as qtn

import pepsy as py
from pepsy.optimizers.mps import _exact_packed


@pytest.mark.parametrize("symmetry", ["U1", "U1U1", "Z2"])
@pytest.mark.parametrize("mode", ["exact-charge", "exact-batch-charge"])
def test_packed_native_fermions_replay_seam_copy_and_readout(symmetry, mode):
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=True, symmetry=symmetry, dtype="complex128")
    sites = 6
    state = py.ps_to_mps(sites, fermion=fermion, occupations=[(1, 0), (0, 1)] * 3)
    state.exponent = 0.125
    gates = list(
        fermion.gate_stream(
            [(i, (i + 1) % sites) for i in range(sites)],
            0.13,
            sites=range(sites),
            order=2,
            t=1.0,
            U=2.0,
        )
    )
    seam_gate = fermion.hopping_gate(0.27, t=0.8, peierls_angle=0.19)
    gates.append((seam_gate, (0, sites - 1)))

    target = py.MpsOptimizer(state, gates, chi=4, mode="exact", contraction_opt="greedy")
    target.run()
    packed = py.MpsOptimizer(state, gates[:4], chi=1, mode=mode, contraction_opt="greedy")
    assert packed.mode == mode
    packed.run()
    snapshot = packed.to_dense().to_dense().copy()
    replay = packed.copy()
    replay.set_mode("exact-charge" if mode == "exact-batch-charge" else "exact-batch-charge")
    replay.set_gates(gates[4:])
    output = replay.run()

    np.testing.assert_array_equal(packed.to_dense().to_dense(), snapshot)
    np.testing.assert_allclose(
        replay.to_dense().to_dense(), target.to_dense().to_dense(), atol=2e-12, rtol=0.0
    )
    np.testing.assert_allclose(output.norm(), target.p.norm(), atol=2e-12, rtol=0.0)
    assert len(output.tensors[0].data.blocks) == 1
    assert output.tensors[0].data.backend == "numpy"
    assert output.tensors[0].data.charge == target.p.tensors[0].data.charge
    sector_sizes = {"U1": comb(2 * sites, sites), "U1U1": comb(sites, 3) ** 2, "Z2": 4**sites // 2}
    assert output.stored_amplitudes <= sector_sizes[symmetry]

    # Only open the seam for an observable. The untouched sites remain fused.
    partial = output.to_tensor_network(("k0", f"k{sites - 1}"))
    assert len(partial.outer_inds()) < sites
    where = (0, sites - 1)
    local = py.measure_obs(partial, seam_gate, where, ind_id="k{}", contraction_opt="greedy")
    reference = py.measure_obs(target.p, seam_gate, where, ind_id="k{}", contraction_opt="greedy")
    np.testing.assert_allclose(local, reference, atol=2e-12, rtol=0.0)

    replay.set_mode("svd")
    np.testing.assert_allclose(
        replay.to_dense().to_dense().ravel(),
        target.to_dense().to_dense().ravel(),
        atol=2e-12,
        rtol=0.0,
    )


@pytest.mark.parametrize("layout", ["sparse", "flat", "packed"])
def test_packed_z2_preserves_odd_fermion_parity_through_number_changing_seam(layout):
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=False, symmetry="Z2", dtype="complex128")
    state = py.ps_to_mps(5, fermion=fermion, occupations=[0, 1, 1, 1, 0])
    pair_gate = fermion.pairing_gate(0.31, edge=(4, 0), phase=0.23)
    hop_gate = fermion.hopping_gate(0.19, t=1.0, peierls_angle=0.17)
    gates = [(pair_gate, (4, 0)), (hop_gate, (0, 1)), (hop_gate, (3, 1))]
    target = py.MpsOptimizer(state, gates, chi=1, mode="exact")
    if layout != "sparse":
        if not hasattr(pair_gate, f"to_{layout}"):
            pytest.skip(f"Symmray {layout} storage is unavailable")

        def convert(array):
            array = array.copy()
            array.fill_missing_blocks()
            return getattr(array, f"to_{layout}")()

        state = state.copy()
        for tensor in state.tensors:
            tensor.modify(data=convert(tensor.data))
        gates = [(convert(gate), where) for gate, where in gates]
    packed = py.MpsOptimizer(state, gates, chi=1, mode="exact-batch-charge")
    target.run()
    packed.run()
    assert packed.p.tensors[0].data.charge == 1
    np.testing.assert_allclose(
        packed.to_dense().to_dense(), target.to_dense().to_dense(), atol=2e-12, rtol=0.0
    )


def test_packed_bosonic_cyclic_input_matches_dense_ring_and_stores_one_block():
    symmray = pytest.importorskip("symmray")
    sites = 6
    ring = [(i, (i + 1) % sites) for i in range(sites)]
    state = symmray.TN_abelian_from_edges_rand(
        "U1",
        ring,
        bond_dim=4,
        phys_dim=2,
        seed=27,
        dtype="complex128",
        site_ind_id="k{}",
        site_tag_id="I{}",
        site_charge=py.site_charge_from_occupations([0, 1] * 3),
    )
    state.view_as_(
        qtn.MatrixProductState, L=sites, site_ind_id="k{}", site_tag_id="I{}", cyclic=True
    )
    singlet = np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2.0)
    matrix = np.eye(4) + np.expm1(0.39j) * np.outer(singlet, singlet)
    gate = py.symm_operator_from_dense(matrix, {0: 1, 1: 1}, symmetry="U1", sites=2, charge=0)
    locations = ring + [(0, 5)]
    optimizer = py.MpsOptimizer(
        state,
        [(gate, where) for where in locations],
        chi=1,
        mode="exact-batch-charge",
    )
    inds = tuple(f"k{i}" for i in range(sites))
    reference = state.contract(all, output_inds=inds).data.to_dense()
    assert reference.shape == (2,) * sites
    for where in locations:
        order = (*where, *(i for i in range(sites) if i not in where))
        updated = matrix @ reference.transpose(order).reshape(4, -1)
        reference = updated.reshape((2,) * sites).transpose(np.argsort(order))
    output = optimizer.run()
    value = output.to_tensor_network().tensors[0].transpose(*inds).data.to_dense()
    np.testing.assert_allclose(value, reference, atol=2e-12, rtol=0.0)
    assert output.stored_amplitudes == comb(sites, sites // 2)
    assert len(output.tensors[0].data.blocks) == 1


def test_packed_batch_reuses_paths_and_folds_unused_groups(monkeypatch):
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=True, symmetry="U1U1", dtype="complex128")
    state = py.ps_to_mps(6, fermion=fermion, occupations=[(1, 0), (0, 1)] * 3)
    hop = fermion.hopping_gate(0.21, t=0.8, peierls_angle=0.19)
    onsite = fermion.onsite_gate(0.13, U=2.4)
    gates = [(hop, where) for where in [(5, 0), (0, 5), (0, 1), (1, 2)]]
    gates += [(onsite, (2,)), (hop, (3, 4)), (hop, (4, 5)), (hop, (5, 0))]
    fusions = []
    native_fuse = _exact_packed._fuse

    def track_fuse(tensor, group):
        fusions.append(group.index)
        native_fuse(tensor, group)

    monkeypatch.setattr(_exact_packed, "_fuse", track_fuse)
    reference = py.MpsOptimizer(state, gates, chi=1, mode="exact-charge")
    reference.run()
    reference_fusions = len(fusions)
    fusions.clear()

    applied = []
    native_gate = qtn.tensor_network_gate_inds

    def track_gate(network, gate, inds, **kwargs):
        expected = reference.p.to_tensor_network(inds).outer_inds()
        assert set(network.outer_inds()) == set(expected)
        applied.append(tuple(inds))
        return native_gate(network, gate, inds, **kwargs)

    monkeypatch.setattr(qtn, "tensor_network_gate_inds", track_gate)
    packed = py.MpsOptimizer(state, gates, chi=1, mode="exact-batch-charge")
    output = packed.run()
    assert applied == [tuple(f"k{i}" for i in where) for _, where in gates]
    assert len(fusions) < reference_fusions
    assert len(output.outer_inds()) == 1
    np.testing.assert_allclose(
        packed.to_dense().to_dense(), reference.to_dense().to_dense(), atol=2e-12, rtol=0.0
    )


@pytest.mark.parametrize("mode", ["exact", "exact-batch"])
def test_packed_replay_matches_native_torch_gradient(mode):
    pytest.importorskip("symmray")
    torch = pytest.importorskip("torch")
    convert = py.backend_torch(dtype=torch.complex128)
    fermion = py.Fermion(spinful=True, symmetry="U1U1", to_backend=convert)
    state = py.ps_to_mps(4, fermion=fermion, occupations=[(1, 0), (0, 1)] * 2, to_backend=convert)

    def value_and_grad(packed):
        angle = torch.tensor(0.21, dtype=torch.float64, requires_grad=True)
        live = fermion.hopping_gate(angle, t=0.8)
        fixed = fermion.hopping_gate(0.17, t=0.5)
        replay = py.MpsOptimizer(
            state,
            [(live, (3, 0)), (fixed, (1, 2)), (live, (2, 3))],
            chi=1,
            mode=f"{mode}-charge" if packed else mode,
        )
        out = replay.run().tensors[0].data
        native = replay.to_dense().to_dense()
        weights = torch.arange(native.numel(), dtype=torch.float64, device=native.device)
        value = (native.abs().square() * weights).sum()
        assert out.backend == "torch"
        return value.detach(), torch.autograd.grad(value, angle)[0]

    reference_value, reference_grad = value_and_grad(False)
    packed_value, packed_grad = value_and_grad(True)
    assert reference_grad.abs() > 1e-6
    torch.testing.assert_close(packed_value, reference_value, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(packed_grad, reference_grad, atol=1e-12, rtol=1e-12)


def test_packed_replay_matches_native_jitted_jax_gradient():
    pytest.importorskip("symmray")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    with jax.enable_x64():

        def convert(array):
            return jnp.asarray(array, dtype=jnp.complex128)

        fermion = py.Fermion(spinful=True, symmetry="U1U1", to_backend=convert)
        state = py.ps_to_mps(4, fermion=fermion, to_backend=convert)
        fixed = fermion.hopping_gate(0.12, t=0.83)

        def objective(angle, packed):
            live = fermion.hopping_gate(angle, t=0.72)
            gates = [(live, (3, 0)), (fixed, (1, 2)), (live, (2, 3))]
            opt = py.MpsOptimizer(
                state,
                gates,
                chi=1,
                mode="exact-batch-charge" if packed else "exact-batch",
                contraction_opt="greedy",
            )
            opt.run()
            psi = opt.to_dense().to_dense().reshape(-1)
            return jnp.sum(jnp.abs(psi) ** 2 * jnp.arange(psi.size))

        reference = jax.jit(jax.value_and_grad(lambda x: objective(x, False)))(0.17)
        packed = jax.jit(jax.value_and_grad(lambda x: objective(x, True)))(0.17)
        assert abs(reference[1]) > 1e-6
        np.testing.assert_allclose(packed, reference, atol=1e-11, rtol=1e-11)


def test_packing_rejects_charge_changing_gate_before_replacing_the_state():
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=False, symmetry="U1", dtype="complex128")
    state = py.ps_to_mps(3, fermion=fermion, occupations=[1, 0, 1])
    valid = fermion.hopping_gate(0.17, t=1.0)
    charged = py.symm_operator_from_dense(
        fermion.dense_operator("create"),
        fermion.physical_sectors,
        symmetry="U1",
        charge=1,
        fermionic=True,
        sites=1,
        label=1,
    )
    optimizer = py.MpsOptimizer(state, [(valid, (2, 0)), (charged, 1)], chi=1, mode="exact-charge")
    previous = optimizer.p
    with pytest.raises(ValueError, match="total charge"):
        optimizer.run()
    assert optimizer.p is previous


def test_named_charge_modes_switch_back_to_plain_exact_and_retain_readout():
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=False, symmetry="U1", dtype="complex128")
    state = py.ps_to_mps(4, fermion=fermion, occupations=[1, 0, 1, 0])
    gates = [(fermion.hopping_gate(0.27, t=1.0), (3, 0))]
    optimizer = py.MpsOptimizer(state, gates, chi=1, mode="exact")
    assert {"exact-charge", "exact-batch-charge"} <= set(optimizer.supported_modes())
    assert optimizer.progress_style("exact-batch-charge") == optimizer.progress_style("exact-batch")
    with pytest.raises(ValueError, match="deterministic gate streams only"):
        optimizer.run(mode="exact-batch-charge", shots=2)
    assert optimizer.mode == "exact"
    packed = optimizer.run(mode="exact-batch-charge", timing=True)
    assert "exact-batch-charge.replay" in optimizer.get_run_timing()["stages"]
    target = optimizer.to_dense().to_dense()
    optimizer.set_mode("exact-batch")
    assert set(optimizer.p.outer_inds()) == set(packed.physical_inds)
    np.testing.assert_allclose(optimizer.to_dense().to_dense(), target, atol=2e-12, rtol=0.0)
    optimizer.run(mode="exact-charge")
    reference = py.MpsOptimizer(state, gates * 2, chi=1, mode="exact")
    reference.run()
    np.testing.assert_allclose(
        optimizer.to_dense().to_dense(), reference.to_dense().to_dense(), atol=2e-12, rtol=0.0
    )
    restarted = py.MpsOptimizer(packed.to_tensor_network(), gates, chi=1, mode="exact-charge")
    restarted.run()
    np.testing.assert_allclose(
        restarted.to_dense().to_dense(), reference.to_dense().to_dense(), atol=2e-12, rtol=0.0
    )
