"""Graded blocked MPS replay against native fermion gates and exact occupations."""

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import (
    FermionicCoreSimulator,
    MpsOptimizer,
    blocked_fermion_mps,
    blocked_fermion_operator,
)
from pepsy.tensors import Fermion, measure_obs, ps_to_mps


pytest.importorskip("symmray")
PAIRS = ((0, 1), (2, 3))
SINGLETONS = ((0,), (1,), (2,), (3,))


def _expect(state, operator, where, blocks=None):
    if blocks is not None:
        operator, where = blocked_fermion_operator(operator, where, blocks)
    return measure_obs(state, operator, where, ind_id="k{}", contraction_opt="greedy")


@pytest.mark.parametrize(
    "symmetry,blocks",
    [
        ("U1U1", PAIRS),
        ("U1U1", SINGLETONS),
        ("U1", ((0,), (1, 2), (3,))),
        ("Z2", PAIRS),
        ("Z2Z2", ((0, 1, 2, 3),)),
    ],
)
def test_native_blocked_hubbard_replay(symmetry, blocks):
    initial = [(1, 0), (0, 1), (0, 0), (1, 0)]
    model = Fermion(spinful=True, symmetry=symmetry, dtype="complex128")
    state = ps_to_mps(4, fermion=model, occupations=initial)
    state.exponent = 0.125
    state[2].add_tag("CUSTOM")
    circuit = FermionicCoreSimulator(
        initial,
        lattice=ClusterLattice(4, ((1, 0), (2, 3), (0, 2), (3, 1))),
        core_size=4,
        t=[1, 1, 1, -1],
        U=8,
        peierls_angle=[0.2, 0, 0, -0.3],
        formula="first-order",
    )
    stream = circuit.hubbard_gates(0.15, steps=2, fermion=model)
    optimizer = blocked_fermion_mps(state, iter(stream), blocks, chi=16)
    assert isinstance(optimizer, MpsOptimizer)
    assert optimizer.p.L == len(blocks)
    # In SVD mode canonicalization prunes unused physical sectors. Inspect
    # the complete retained charge basis before that sweep in exact mode.
    grouped = blocked_fermion_mps(state, [], blocks, chi=1, mode="exact").p
    assert [grouped.phys_dim(i) for i in range(len(blocks))] == [4 ** len(b) for b in blocks]
    assert "CUSTOM" in optimizer.p.tags
    assert optimizer.p.exponent == pytest.approx(0.125)
    assert state.L == 4 and state.max_bond() == 1
    out = optimizer.run(cutoff=0, progbar=False, stabilize_unitary=False)
    for tensor in out:
        assert tensor.data.fermionic
        tensor.data.check()

    observed = [
        [
            _expect(out, model.observable(name), (s,), blocks)
            for name in ("number_up", "number_down", "doublon")
        ]
        for s in range(4)
    ]
    result = circuit.run(0.15, steps=2)
    expected = np.column_stack((result.occupations.reshape(4, 2), result.double_occupancy))
    np.testing.assert_allclose(observed, expected, atol=2e-12, rtol=0)
    reference = MpsOptimizer(state, stream, chi=1, mode="exact", contraction_opt="greedy").run()
    for edge in ((3, 1), (1, 0)):
        hop = model.hopping_operator(spin="up", peierls_angle=0.39)
        np.testing.assert_allclose(
            _expect(out, hop, edge, blocks), _expect(reference, hop, edge), atol=2e-12, rtol=0
        )


@pytest.mark.parametrize("symmetry,mode", [("U1", "svd"), ("Z2", "exact-batch-charge")])
def test_spinless_exchange_sign_across_a_spectator_block(symmetry, mode):
    model = Fermion(spinful=False, symmetry=symmetry)
    state = ps_to_mps(5, fermion=model, occupations=[1, 1, 0, 0, 1])
    # The first hop crosses occupied site 1. Omitting its exchange sign
    # reverses the final interference, leaving the hole on site 0.
    stream = [
        (model.hopping_gate(np.pi / 4, t=1), (3, 0)),
        (model.hopping_gate(np.pi / 2, t=1), (1, 3)),
        (model.hopping_gate(np.pi / 4, t=1, peierls_angle=np.pi / 2), (0, 1)),
    ]
    blocks = ((0, 1), (2,), (3, 4))
    out = blocked_fermion_mps(state, stream, blocks, chi=4, mode=mode).run(cutoff=0)
    if mode == "exact-batch-charge":
        out = out.to_tensor_network()
    n = model.observable("number")
    np.testing.assert_allclose(
        [_expect(out, n, (s,), blocks) for s in range(5)], [1, 0, 0, 1, 1], atol=1e-12, rtol=0
    )


def test_torch_pairing_keeps_odd_parity_precision_and_gradient():
    torch = pytest.importorskip("torch")
    from pepsy.backends import backend_torch

    backend = backend_torch("cpu", dtype=torch.complex64)
    model = Fermion(spinful=False, symmetry="Z2", dtype="complex64", to_backend=backend)
    state = ps_to_mps(
        4, fermion=model, occupations=[0, 1, 0, 0], dtype="complex64", to_backend=backend
    )
    dt = torch.tensor(0.37, dtype=torch.float32, requires_grad=True)
    stream = [(model.pairing_gate(dt, edge=(0, 3)), (0, 3))]
    opt = blocked_fermion_mps(state, stream, PAIRS, chi=1, mode="exact")
    out = opt.run(progbar=False, stabilize_unitary=False)
    value = _expect(out, model.observable("number"), 0, PAIRS)
    assert value.dtype == torch.complex64 and value.device.type == "cpu"
    torch.testing.assert_close(value.real, dt.sin() ** 2)
    torch.testing.assert_close(torch.autograd.grad(value.real, dt)[0], (2 * dt).sin())
    assert out.tensors[0].data.charge == 1


def test_rejects_invalid_blocks_gates_and_excessive_expansion():
    model = Fermion(spinful=True, symmetry="U1U1")
    state = ps_to_mps(4, fermion=model, occupations=model.half_filled_occupations(4))
    hop = model.hopping_gate(0.12, t=1)
    for blocks in (((1, 0), (2, 3)), ((0, 1), (2,)), ((), *PAIRS), ((0, 1), (1, 2, 3))):
        with pytest.raises(ValueError, match="partition"):
            blocked_fermion_mps(state, [], blocks, chi=4)
    with pytest.raises(TypeError, match="Symmray"):
        blocked_fermion_mps(state, [(np.eye(4), 0)], PAIRS, chi=4)
    with pytest.raises(ValueError, match="outside"):
        blocked_fermion_operator(hop, (0, 4), PAIRS)
    with pytest.raises(ValueError, match="distinct"):
        blocked_fermion_operator(hop, (2, 2), PAIRS)
    with pytest.raises(ValueError, match="max_elements"):
        blocked_fermion_mps(state, [(hop, (0, 2))], PAIRS, chi=4, max_elements=65535)
    with pytest.raises(ValueError, match="max_elements"):
        blocked_fermion_mps(state, [], PAIRS, chi=4, max_elements=255)
    with pytest.raises(ValueError, match="conserve"):
        blocked_fermion_operator(model.observable("pair_create"), (0,), PAIRS)
