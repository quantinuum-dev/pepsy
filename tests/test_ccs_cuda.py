"""Device and bit-order checks for the optional fused Ising update."""

import numpy as np
import pytest

from pepsy.optimizers.ccs import _cuda


def test_fused_transverse_leaves_host_arrays_alone():
    x = np.ones((2, 8), dtype=complex)
    assert _cuda.fused_transverse(x, np.zeros((2, 3))) is None
    np.testing.assert_array_equal(x, 1)


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA unavailable")
    return torch


def _reference(torch, state, angles, phase):
    # X flips a single computational-basis bit. Gather the partner of
    # every amplitude independently of the CUDA tiling and pair layout.
    indices = torch.arange(state.shape[1], device=state.device)
    for bit, angle in enumerate(angles.T):
        flipped = state[:, indices ^ (1 << bit)]
        state = angle.cos()[:, None] * state + 1j * angle.sin()[:, None] * flipped
    if phase is not None:
        state = state * torch.exp(1j * phase)
    return state


@pytest.mark.optional
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize(
    "n,batch,with_phase",
    [
        (1, 1, True),
        (4, 3, False),
        (10, 2, True),
        (11, 3, True),
        (16, 2, False),
        (16, 3, True),
        (17, 1, True),
    ],
)
def test_fused_transverse_matches_bit_flip_reference(cuda, precision, n, batch, with_phase):
    torch = cuda
    pytest.importorskip("cupy")
    generator = torch.Generator(device="cuda").manual_seed(713)
    x = torch.randn(
        (batch, 1 << n), device="cuda", dtype=getattr(torch, precision), generator=generator
    )
    angles = torch.randn((batch, n), device="cuda", dtype=x.real.dtype, generator=generator)
    phase = (
        torch.randn(x.shape, device="cuda", dtype=x.real.dtype, generator=generator)
        if with_phase
        else None
    )
    initial = x.clone()
    result = _cuda.fused_transverse(x, angles, phase)
    assert result is not None
    assert result.data_ptr() != x.data_ptr()
    torch.testing.assert_close(x, initial, atol=0, rtol=0)
    tol = 3e-6 if precision == "complex64" else 1e-13
    torch.testing.assert_close(
        result, _reference(torch, initial, angles, phase), atol=tol, rtol=tol
    )


@pytest.mark.optional
def test_fused_transverse_uses_current_stream_and_final_pass_for_phase(cuda, monkeypatch):
    torch = cuda
    pytest.importorskip("cupy")
    stream = torch.cuda.Stream()
    launches = []
    with torch.cuda.stream(stream):
        x = torch.ones((1, 1 << 16), dtype=torch.complex128, device="cuda")
        angles = torch.full((1, 16), 0.1, dtype=x.real.dtype, device=x.device)
        phase = torch.full(x.shape, -0.9, dtype=x.real.dtype, device=x.device)
        cp, raw = _cuda._kernel(x.device.index, True)

        def record(grid, block, args, *, stream):
            launches.append((stream.ptr, int(args[3])))
            raw(grid, block, args, stream=stream)

        monkeypatch.setattr(_cuda, "_kernel", lambda *args: (cp, record))
        actual = _cuda.fused_transverse(x, angles, phase)
        # The uniform state is an X eigenstate with eigenvalue +1 on every bit.
        expected = torch.exp(1j * (phase + angles.sum()))
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)
    assert launches == [(stream.cuda_stream, 0), (stream.cuda_stream, phase.data_ptr())]


@pytest.mark.optional
def test_fused_transverse_fallback_preserves_inputs(cuda, monkeypatch):
    torch = cuda
    x = torch.ones((2, 8), dtype=torch.complex64, device="cuda")
    angles = torch.ones((2, 3), device=x.device, dtype=x.real.dtype)
    phase = torch.ones(x.shape, device=x.device, dtype=x.real.dtype)
    operands = (x, angles, phase)

    def unexpected(*args):
        pytest.fail("Unsupported arrays must fall back before compiling a kernel")

    monkeypatch.setattr(_cuda, "_kernel", unexpected)
    for index in range(3):
        tracked = list(operands)
        tracked[index] = tracked[index].clone().requires_grad_()
        assert _cuda.fused_transverse(*tracked) is None
    for bad in (
        (x.cpu(), angles, phase),
        (x, angles.cpu(), phase),
        (x, angles, phase.cpu()),
        (x.conj(), angles, phase),
        (x.real.contiguous(), angles, phase),
        (x, angles.double(), phase),
        (x, angles, phase.double()),
        (x, angles, phase[:, :4].contiguous()),
        (x, angles[:, :2].contiguous(), phase),
        (x[:, :6].contiguous(), angles, None),
        (x.T.contiguous().T, angles, phase),
        (x, angles.T.contiguous().T, phase),
        (x, angles, phase.T.contiguous().T),
    ):
        assert _cuda.fused_transverse(*bad) is None
    monkeypatch.setattr(_cuda, "_kernel", lambda *args: None)
    assert _cuda.fused_transverse(*operands) is None
    for value in operands:
        torch.testing.assert_close(value, torch.ones_like(value), atol=0, rtol=0)
