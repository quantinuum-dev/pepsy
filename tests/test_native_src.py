"""Native SRC projector, window, RNG and derivative contracts."""

import autoray as ar
import numpy as np
import pytest

import pepsy as py
from pepsy.optimizers.mps.native_src import native_src_guess


def _target(symmetry, backend, dtype, device="cpu"):
    pytest.importorskip("symmray")
    converter = None
    if backend == "torch":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        converter = py.backend_torch(device=device, dtype=getattr(torch, dtype))
    fermion = py.Fermion(symmetry=symmetry, spinful=True, dtype=dtype, to_backend=converter)
    state = py.ps_to_mps(
        6, fermion=fermion, occupations=fermion.half_filled_occupations(6),
        dtype=dtype, to_backend=converter,
    )
    stream = list(fermion.strang_gate_stream(
        ((0, 5), (1, 2), (3, 4), (0, 1), (2, 3), (4, 5)), .19,
        sites=range(6), t=1., U=3., peierls_angle=.23,
    )) * 2
    # Six spinful sites have maximal Schmidt rank 4**3=64. Materialize
    # without truncation; mode="exact" instead returns a layered target TN.
    return py.MpsOptimizer(state, stream, chi=64, mode="direct").run(
        cutoff=0., progbar=False,
    )


@pytest.mark.parametrize("symmetry", ["U1", "U1U1"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_native_src_preserves_window_metadata_rng_and_exact_limit(symmetry, backend, dtype, monkeypatch):
    target = _target(symmetry, backend, dtype)
    original = target.copy(deep=True)
    array_type = type(target[0].data)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Native SRC must use graded contractions/QR without densification or SVD")

    for method in ("svd", "svd_truncated", "svd_rand_truncated", "to_dense"):
        monkeypatch.setattr(array_type, method, forbidden)
    numpy_rng = np.random.get_state()
    if backend == "torch":
        import torch

        torch_rng = torch.random.get_rng_state().clone()
    first = native_src_guess(target, span=(1, 4), chi=4, seed=29, optimize="greedy")
    repeated = native_src_guess(target, span=(1, 4), chi=4, seed=29, optimize="greedy")
    different = native_src_guess(target, span=(1, 4), chi=4, seed=30, optimize="greedy")
    exact = native_src_guess(target, span=(1, 4), chi=64, seed=29, optimize="greedy")
    one = native_src_guess(target, span=(0, 5), chi=1, seed=29, optimize="greedy")
    assert one.max_bond() == 1
    assert float(abs(one.norm())) > 0
    for actual, expected in zip(np.random.get_state(), numpy_rng):
        np.testing.assert_array_equal(actual, expected)
    if backend == "torch":
        assert torch.equal(torch.random.get_rng_state(), torch_rng)
    tolerance = 3e-5 if dtype == "complex64" else 1e-10
    for other in (original, exact):
        assert float(np.real(py.tn_fidelity(target, other, contraction_opt="greedy"))) == pytest.approx(1., abs=tolerance)
    assert float(np.real(py.tn_fidelity(first, repeated, contraction_opt="greedy"))) == pytest.approx(1., abs=tolerance)
    assert float(np.real(py.tn_fidelity(first, different, contraction_opt="greedy"))) < 1. - 1e-6
    for site in range(6):
        before, after = original[site], first[site]
        assert target[site].inds == before.inds
        for sector, block in before.data.blocks.items():
            if backend == "torch":
                torch.testing.assert_close(target[site].data.blocks[sector], block, rtol=0, atol=0)
            else:
                np.testing.assert_array_equal(target[site].data.blocks[sector], block)
        after.data.check()
        assert after.tags == before.tags
        assert after.data.dummy_modes == before.data.dummy_modes
        assert after.data.charge == before.data.charge
        for block in after.data.blocks.values():
            assert ar.get_dtype_name(block) == dtype
            if backend == "torch":
                assert block.device.type == "cpu"
        if site in (0, 5):
            assert after.inds == before.inds
            for sector in before.data.blocks:
                if backend == "torch":
                    torch.testing.assert_close(after.data.blocks[sector], before.data.blocks[sector], rtol=0, atol=0)
                else:
                    np.testing.assert_array_equal(after.data.blocks[sector], before.data.blocks[sector])
    assert all(first.bond_size(site, site + 1) <= 4 for site in range(1, 4))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_src_torch_keeps_gradients_and_device(device):
    torch = pytest.importorskip("torch")
    target = _target("U1U1", "torch", "complex128", device)
    generator = torch.Generator(device=device).manual_seed(31)
    leaves = []
    # Generic blocks avoid rank-deficient gate-created QR factors in this
    # derivative test. The graph still includes the native contractions/QR.
    for tensor in target:
        blocks = {}
        for sector, block in tensor.data.blocks.items():
            leaf = torch.randn(block.shape, dtype=block.dtype, device=block.device,
                               generator=generator, requires_grad=True)
            blocks[sector] = leaf
            leaves.append(leaf)
        tensor.modify(data=tensor.data.copy_with(blocks=blocks))
    before = torch.random.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone() if device == "cuda" else None
    guess = native_src_guess(target, span=(0, 5), chi=64, seed=11, optimize="greedy")
    value = guess.norm(squared=True, optimize="greedy").real
    reference = target.norm(squared=True, optimize="greedy").real
    actual = torch.autograd.grad(value, leaves, retain_graph=True)
    expected = torch.autograd.grad(reference, leaves)
    torch.testing.assert_close(value, reference, rtol=1e-10, atol=1e-10)
    for got, want in zip(actual, expected):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)
    assert torch.equal(torch.random.get_rng_state(), before)
    if cuda_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_before)
    assert all(block.device.type == device for tensor in guess for block in tensor.data.blocks.values())


def test_native_src_long_complex64_sampling_does_not_underflow():
    """Normalize sketch environments before long product overlaps underflow."""
    pytest.importorskip("symmray")
    fermion = py.Fermion(spinful=True, symmetry="U1", dtype="complex64")
    target = py.ps_to_mps(
        256, fermion=fermion, occupations=fermion.half_filled_occupations(256),
        dtype="complex64",
    )
    guess = native_src_guess(target, span=(0, 255), chi=1, seed=29, optimize="greedy")
    for tensor in guess:
        for block in tensor.data.blocks.values():
            assert np.isfinite(block).all()
    # Both states have rank-one bonds, so their physical fidelity factorizes.
    # Avoid a generic 512-tensor path whose intermediate outer products can
    # exceed NumPy's axis-count limit even though every virtual size is one.
    overlap = 1.
    for before, after in zip(target, guess):
        assert len(before.data.blocks) == len(after.data.blocks) == 1
        expected = next(iter(before.data.blocks.values())).reshape(-1)
        actual = next(iter(after.data.blocks.values())).reshape(-1)
        norm = np.vdot(actual, actual).real
        assert norm > .9
        overlap *= abs(np.vdot(expected, actual))**2 / (np.vdot(expected, expected).real * norm)
    assert float(overlap) == pytest.approx(1., abs=3e-5)
