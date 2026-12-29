"""Batched ZZ mean fields against independent one-region evolution."""

import autoray as ar
import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers.ccs._arrays import CoreArrays
from pepsy.optimizers.ccs._batch_field import BatchField
from pepsy.optimizers.ccs._bath import Bath
from pepsy.optimizers.ccs.simulator import _neighbors


@pytest.fixture(
    params=[
        "numpy",
        pytest.param("cpu", marks=pytest.mark.optional),
        pytest.param("cuda", marks=pytest.mark.optional),
    ]
)
def device(request):
    if request.param != "numpy":
        torch = pytest.importorskip("torch")
        if request.param == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
    return request.param


def _kets(rng, rows, width=2):
    z = rng.normal(size=(rows, width)) + 1j * rng.normal(size=(rows, width))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize("name", ["mean-field", "self-consistent"])
def test_batch_field_across_steps_and_gradients(device, precision, name):
    if device == "numpy":
        convert = backend_numpy(np.dtype(precision))
    else:
        torch = pytest.importorskip("torch")
        convert = build_backend(device, getattr(torch, precision), set_default=False)
    arrays = CoreArrays("plus", convert)
    rng = np.random.default_rng(11)
    # A shared neighbor, a hub, a missing bond, and an isolated site. The
    # order within each region fixes the bit positions in the dense ket.
    edges = ((0, 1), (0, 2), (3, 0), (0, 4), (5, 0), (3, 1), (2, 4), (3, 4))
    lattice = ClusterLattice(7, edges)
    regions = ((3, 0, 2), (4, 5, 6), (1, 3, 4))
    bonds = arrays.real(np.linspace(-0.81, 0.49, len(edges)), "bonds")
    bonds[3] = 0
    initial = arrays.complex(_kets(rng, 7)) if name == "self-consistent" else "plus"
    fixed = arrays.real(np.linspace(-0.99, 0.81, 7), "Z") if name == "mean-field" else None
    state = arrays.complex(_kets(rng, len(regions), 8))
    half = arrays.real(0.37, "half")
    scale = arrays.real(-0.67, "scale")
    parameters = (bonds, state, half, scale, initial if fixed is None else fixed)
    if device != "numpy":
        for p in parameters:
            p.requires_grad_()

    neighbors = _neighbors(lattice, bonds)
    bath = Bath.build(name, initial, 7, fixed, arrays)
    batch = BatchField(bath, regions, neighbors, initial)
    # Store at most one column per directed edge, including at the hub.
    slots = sum(np.prod(index.shape) for index, _ in batch.groups)
    assert slots <= 2 * len(edges) * len(regions)
    single = [bath.environment(region, 7, initial) for region in regions]
    reference = list(state)
    atol = 2e-5 if precision == "complex64" else 2e-13
    for factor in (1.0, -0.71, 0.41):
        angle = half * factor
        actual = batch.advance(state, angle, scale)
        assert actual.dtype == state.dtype
        if device != "numpy":
            assert actual.device == state.device
        for i, env in enumerate(single):
            env.transverse(angle)
            reference[i] = env.interact(reference[i], env.interactions(neighbors), scale)
            env.transverse(angle)
            np.testing.assert_allclose(
                ar.to_numpy(actual[i]), ar.to_numpy(reference[i]), atol=atol, rtol=0
            )
            if bath.dynamic:
                np.testing.assert_allclose(
                    ar.to_numpy(batch.kets[i]), ar.to_numpy(env.kets), atol=atol, rtol=0
                )
        # Mix amplitudes to change the incoming core Z moments at the next layer.
        state = ar.do("flip", actual, axis=1)
        reference = [ar.do("flip", ket, axis=0) for ket in reference]

    if device != "numpy":
        # A frozen bath is independent of the exterior transverse angle.
        active = parameters if bath.dynamic else (bonds, parameters[1], scale, fixed)
        got = torch.autograd.grad(state.real.sum(), active, retain_graph=True)
        want = torch.autograd.grad(torch.stack(reference).real.sum(), active)
        for g, ref in zip(got, want, strict=True):
            torch.testing.assert_close(g, ref, rtol=atol, atol=atol)


def test_one_spin_core_with_no_edges():
    arrays = CoreArrays("plus", backend_numpy(np.complex128))
    initial = np.array([[1, 0], [0, 1]], dtype=complex)
    bath = Bath.build("self-consistent", initial, 2, None, arrays)
    field = BatchField(bath, ((0,),), ((), ()), initial)
    np.testing.assert_array_equal(field.advance(initial[:1], 0.2, 1), initial[:1])
    np.testing.assert_allclose(field.kets[0, 0], [1j * np.sin(0.4), np.cos(0.4)])


@pytest.mark.optional
@pytest.mark.parametrize("target", ["cpu", "cuda"])
def test_differentiable_zero_frozen_field(target):
    torch = pytest.importorskip("torch")
    if target == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    arrays = CoreArrays("plus", build_backend(target, torch.complex128, set_default=False))
    fixed = arrays.real([0.0, 0.0], "Z").requires_grad_()
    bath = Bath.build("mean-field", "plus", 2, fixed, arrays)
    coupling = arrays.real(0.7, "J")
    field = BatchField(bath, ((0,), (1,)), (((1, coupling),), ((0, coupling),)), "plus")
    state = arrays.complex(np.ones((2, 2)) / np.sqrt(2))
    out = field.advance(state, 0.0, 0.8)
    # d exp(-i scale J m_b) / dm_b = -i scale J at the origin.
    (grad,) = torch.autograd.grad(out[0, 0].imag, fixed)
    torch.testing.assert_close(grad, arrays.real([0.0, -0.8 * 0.7 / np.sqrt(2)], "expected"))
