"""Normalize owned DMT inputs before building exact and compressed targets."""

import autoray as ar
import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _evolve_dense_qubits
from pepsy.optimizers import DmtOptimizer


pytestmark = pytest.mark.mps


def _numpy_dense(state):
    copy = state.copy()
    copy.apply_to_arrays(ar.to_numpy)
    return copy.to_dense()


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("scale,exponent", [(7., 400.), (1e250, -400.), (1e-310, 0.)])
def test_owned_input_normalization_handles_backend_scale_limits_without_mutation(backend, operator, scale, exponent):
    if operator:
        local = np.array([[.7, .1j], [-.1j, .3]])
        state = qtn.MPO_product_operator([local] * 4)
    else:
        state = qtn.MPS_product_state([np.array([.6 + .2j, .3])] * 4)
    original = state.to_dense()
    reference = original / (np.trace(original) if operator else np.linalg.norm(original))
    state[0].modify(data=state[0].data * scale)
    state.exponent = exponent
    flushes_subnormal = False
    if backend == "torch":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(torch.as_tensor)
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        with jax.enable_x64():
            state.apply_to_arrays(jax.numpy.asarray)
            # Some XLA devices flush subnormal arithmetic to zero. Check the
            # backend capability and require rejection instead of silent NaNs.
            ratio = float(jax.numpy.asarray(scale) / jax.numpy.asarray(scale))
            flushes_subnormal = not np.isfinite(ratio) or ratio != 1.
    before = [ar.to_numpy(tensor.data).copy() for tensor in state]
    tags, ranks = tuple(tensor.tags.copy() for tensor in state), tuple(state.bond_sizes())
    if flushes_subnormal:
        with pytest.raises(ValueError, match="positive"):
            DmtOptimizer(state, chi=2, contraction_opt="greedy")
    else:
        opt = DmtOptimizer(state, chi=2, contraction_opt="greedy")
        actual = _numpy_dense(opt.p)
        np.testing.assert_allclose(actual, reference, atol=3e-12, rtol=3e-12)
        assert opt.p.exponent == 0.
        assert tuple(opt.p.bond_sizes()) == ranks
        assert tuple(tensor.tags for tensor in opt.p) == tags
        assert ar.infer_backend(opt.p[0].data) == backend
        assert ar.get_dtype_name(opt.p[0].data) == "complex128"
    assert state.exponent == exponent
    for tensor, saved in zip(state, before):
        np.testing.assert_array_equal(ar.to_numpy(tensor.data), saved)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
def test_canceling_extreme_core_gauges_preserve_normalized_input(operator):
    state = (qtn.MPO_rand_herm(4, 2, dtype="complex128", seed=18) if operator else
             qtn.MPS_rand_state(4, 2, dtype="complex128", seed=18))
    if operator:
        state = state + qtn.MPO_identity(4) * (2 * np.linalg.norm(state.to_dense()))
    original = state.to_dense()
    reference = original / (np.trace(original) if operator else np.linalg.norm(original))
    state[0].modify(data=state[0].data * 1e250)
    state[1].modify(data=state[1].data / 1e250)
    opt = DmtOptimizer(state, chi=2, contraction_opt="greedy")
    np.testing.assert_allclose(_numpy_dense(opt.p), reference, atol=3e-12)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_fit_step_normalizes_input_before_conversion_to_complex64(operator, scale):
    state = (qtn.MPO_product_operator([np.diag([1., 0.])] * 3) if operator else
             qtn.MPS_computational_state("000", dtype="float64"))
    opt = DmtOptimizer(state, chi=2, dtype="complex64", solver="dmrg", n_steps=0, contraction_opt="greedy")
    scaled = state.copy()
    scaled[0].modify(data=scaled[0].data * scale)

    with np.errstate(over="raise", invalid="raise"):
        out = opt.fit_step(scaled)
    assert ar.get_dtype_name(out[0].data) == "complex64"
    np.testing.assert_allclose(out.to_dense(), state.to_dense(), atol=2e-6)


def test_tiny_mpo_trace_does_not_overflow_traceless_bond_channels():
    left = np.array([[[1e-310, 0.], [0., 0.]], [[0., 1.], [1., 0.]]])
    right = np.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 0.]]])
    state = qtn.MatrixProductOperator([left, right], shape="lrud")
    with np.errstate(over="raise", invalid="raise"):
        opt = DmtOptimizer(state, chi=2, contraction_opt="greedy")

    assert opt.p.bond_sizes() == state.bond_sizes()
    assert all(np.isfinite(tensor.data).all() for tensor in opt.p)
    np.testing.assert_allclose(opt.to_dense(), np.diag([1., 0., 0., 0.]), atol=3e-12)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("scale", [1e-250, 1e250])
@pytest.mark.parametrize(("route", "reference_cap"), [("global_target", None), ("mpo", None), ("mpo", 2)])
def test_fit_normalizes_references_and_rescales_evolution_before_downcast(operator, scale, route, reference_cap):
    if operator:
        zero, one = np.diag([1., 0.]), np.diag([0., 1.])
        state = qtn.MPO_product_operator([zero] * 3)
        target = qtn.MPO_product_operator([zero, one, zero])
    else:
        state = qtn.MPS_computational_state("000", dtype="float64")
        target = qtn.MPS_computational_state("010", dtype="float64")
    identity = np.eye(2)
    # A traceless, nonunitary MPO is valid for evolution, and its scale
    # cancels in the normalized target.
    step = qtn.MPO_product_operator([identity, np.array([[0., 2.], [1., 0.]]), identity])
    operand = (target if route == "global_target" else step).copy()
    operand[1].modify(data=operand[1].data * scale)
    operand.exponent = 400.
    saved = operand[1].data.copy()
    observable = 3. * qtn.MPO_product_operator([identity, np.diag([1., -1.]), identity])
    opt = DmtOptimizer(state, chi=2, dtype="complex64", solver="dmrg", n_steps=0,
                       contraction_opt="greedy", mps_cumulative_fidelity=None,
                       observables=((observable, 1., -3.),))
    with np.errstate(over="raise", invalid="raise"):
        result, info = opt.run(**{route: operand}, reference_max_bond=reference_cap, return_info=True)

    np.testing.assert_allclose(result.to_dense(), target.to_dense(), atol=2e-6)
    assert info["loss"] == pytest.approx(0., abs=2e-6)
    np.testing.assert_array_equal(operand[1].data, saved)
    assert operand.exponent == 400.


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("scales", [(1e6,) * 8, (1e-6,) * 8, (1e6,) * 4 + (1e-6,) * 4],
                         ids=["large-product", "small-product", "canceling-gauges"])
def test_evolution_rescales_accumulated_mpo_core_factors(operator, scales):
    if operator:
        zero, one = np.diag([1., 0.]), np.diag([0., 1.])
        state = qtn.MPO_product_operator([zero] * 8)
        target = qtn.MPO_product_operator([zero] * 7 + [one])
    else:
        state = qtn.MPS_computational_state("00000000", dtype="float64")
        target = qtn.MPS_computational_state("00000001", dtype="float64")
    gates = [np.eye(2)] * 7 + [np.array([[0., 2.], [1., 0.]])]
    step = qtn.MPO_product_operator([scale * gate for scale, gate in zip(scales, gates, strict=True)])
    opt = DmtOptimizer(state, chi=2, dtype="complex64", solver="dmrg", n_steps=0,
                       contraction_opt="greedy", mps_cumulative_fidelity=None, patches=((0,), (7,)))

    with np.errstate(over="raise", invalid="raise"):
        result, info = opt.run(mpo=step, return_info=True)
    np.testing.assert_allclose(result.to_dense(), target.to_dense(), atol=2e-6)
    assert info["loss"] == pytest.approx(0., abs=2e-6)


def test_evolution_scale_estimate_uses_complex_moduli_for_unitary_phases():
    from pepsy.optimizers.dmt._normalization import rescale_dmt_evolution

    phase = np.exp(.25j * np.pi)
    mpo = qtn.MPO_product_operator([phase * np.eye(2)] * 80)
    prepared = rescale_dmt_evolution(mpo, "complex64")
    for source, scaled in zip(mpo.tensors, prepared.tensors, strict=True):
        np.testing.assert_allclose(scaled.data, source.data, atol=1e-15, rtol=0.)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("route", ["gate-exact", "gate-compressed", "mpo"])
def test_targets_built_from_normalized_inputs(operator, route, monkeypatch):
    import pepsy.optimizers.dmt._fit as fitting

    state = (qtn.MPO_product_operator([np.array([[.7, .1j], [-.1j, .3]])] * 4) if operator else
             qtn.MPS_rand_state(4, 2, dtype="complex128", seed=21))
    state[0].modify(data=state[0].data * 7.)
    x = np.array([[0., 1.], [1., 0.]])
    gate = np.cos(.31) * np.eye(4) + 1j * np.sin(.31) * np.kron(x, x)
    captured = []
    original = fitting._DmtFit._fit

    def inspect(self, target, *args, **kwargs):
        read = fitting._trace_and_densities if operator else fitting._norm_and_densities
        norm, _ = read(target, (), "greedy")
        captured.append(float(norm))
        return original(self, target, *args, **kwargs)

    monkeypatch.setattr(fitting._DmtFit, "_fit", inspect)
    opt = DmtOptimizer(
        state, [(gate, (0, 3))] if route != "mpo" else None,
        chi=8, mode=route if route != "mpo" else "gate-exact", n_steps=0, solver="dmrg",
        contraction_opt="greedy", mps_cumulative_fidelity=None,
    )
    if route == "mpo":
        unitary = np.column_stack([_evolve_dense_qubits(v, [(gate, (0, 3))], 4) for v in np.eye(16)])
        step = qtn.MatrixProductOperator.from_dense(unitary, dims=[2] * 4)
        opt.run(mpo=step)
        opt.fit_step(state, mpo=step)
    else:
        opt.run()
        opt.fit_step(state, gates=[(gate, (0, 3))], gate_mode=route)
    assert captured
    np.testing.assert_allclose(captured, 1., atol=3e-12)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
def test_nonunitary_mpo_still_normalizes_target_and_output(operator):
    state = (qtn.MPO_product_operator([np.array([[.7, .1j], [-.1j, .3]])] * 3) if operator else
             qtn.MPS_rand_state(3, 2, dtype="complex128", seed=22))
    step = qtn.MPO_product_operator([np.diag([1., 2.])] * 3)
    dense_step = step.to_dense()
    source = state.to_dense()
    if operator:
        target = dense_step @ source @ dense_step.conj().T
        assert np.trace(target).real != pytest.approx(1.)
        target /= np.trace(target)
    else:
        target = dense_step @ source
        assert np.linalg.norm(target) != pytest.approx(1.)
        target /= np.linalg.norm(target)
    opt = DmtOptimizer(state, chi=4, n_steps=0, solver="dmrg", contraction_opt="greedy",
                       mps_cumulative_fidelity=None)
    result, info = opt.run(mpo=step, return_info=True)
    np.testing.assert_allclose(result.to_dense(), target, atol=3e-12)
    assert info["hilbert_schmidt_error" if operator else "loss"] == pytest.approx(0., abs=3e-12)


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
def test_zero_input_is_rejected(operator):
    state = qtn.MPO_zeros(3) if operator else qtn.MPS_computational_state("000")
    state[0].modify(data=state[0].data * 0.)
    with pytest.raises(ValueError, match="positive"):
        DmtOptimizer(state, chi=2, contraction_opt="greedy")


@pytest.mark.parametrize("local", [np.diag([1., -1.]), -np.eye(2), 1j * np.eye(2)])
def test_density_input_requires_positive_real_trace(local):
    state = qtn.MPO_product_operator([local, np.eye(2), np.eye(2)])
    with pytest.raises(ValueError, match="positive real trace"):
        DmtOptimizer(state, chi=2, contraction_opt="greedy")


def test_density_input_requires_square_physical_legs():
    state = qtn.MPO_product_operator([np.ones((2, 3))] * 3)
    with pytest.raises(ValueError, match="equal ket and bra"):
        DmtOptimizer(state, chi=2, contraction_opt="greedy")


@pytest.mark.parametrize("operator", [False, True], ids=["mps", "mpo"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, complex(0., np.nan)])
def test_nonfinite_input_components_are_rejected_even_with_finite_trace(operator, bad):
    state = (qtn.MPO_product_operator([np.array([[.5, bad], [0., .5]])] * 3) if operator else
             qtn.MPS_product_state([np.array([1., bad])] * 3))
    with pytest.raises(ValueError, match="finite"):
        DmtOptimizer(state, chi=2, contraction_opt="greedy")
