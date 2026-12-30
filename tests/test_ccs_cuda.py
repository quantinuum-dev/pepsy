"""Device and bit-order checks for the optional fused Ising update."""

import numpy as np
import pytest

from pepsy.optimizers.ccs import _cuda


def test_fused_transverse_leaves_host_arrays_alone():
    x = np.ones((2, 8), dtype=complex)
    assert _cuda.fused_transverse(x, np.zeros((2, 3))) is None
    np.testing.assert_array_equal(x, 1)


def test_fast_phase_is_a_schedule_only_opt_in():
    from pepsy.optimizers import CoherentCoreSimulator

    with pytest.raises(TypeError, match="cuda_fast_phase"):
        CoherentCoreSimulator("plus", core_size=2, cuda_fast_phase=1)
    with pytest.raises(ValueError, match="schedule"):
        CoherentCoreSimulator("plus", core_size=2, cuda_fast_phase=True)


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
def test_fast_phase_only_affects_single_precision_diagonal(cuda, precision):
    torch = cuda
    pytest.importorskip("cupy")
    generator = torch.Generator(device="cuda").manual_seed(78)
    x = torch.randn((3, 2048), device="cuda", dtype=getattr(torch, precision), generator=generator)
    angles = torch.randn((3, 11), device="cuda", dtype=x.real.dtype, generator=generator)
    phase = torch.linspace(-2.0, 2.0, x.numel(), device=x.device, dtype=x.real.dtype).reshape(
        x.shape
    )
    for phi in (None, phase):
        normal = _cuda.fused_transverse(x, angles, phi)
        fast = _cuda.fused_transverse(x, angles, phi, fast_phase=True)
        assert fast is not None and normal is not None
        if phi is None or precision == "complex128":
            torch.testing.assert_close(normal, fast, atol=0, rtol=0)
        else:
            torch.testing.assert_close(
                fast, _reference(torch, x, angles, phi), atol=4e-6, rtol=4e-6
            )


@pytest.mark.optional
@pytest.mark.parametrize("precision", ["single", "mixed", "double"])
@pytest.mark.parametrize("width,even", [(3, False), (11, True)])
@pytest.mark.parametrize("fast", [False, True])
def test_fused_ising_scale_matches_materialized_phase(cuda, precision, width, even, fast):
    torch = cuda
    pytest.importorskip("cupy")
    dtype = torch.complex128 if precision == "double" else torch.complex64
    energy_dtype = torch.float32 if precision == "single" else torch.float64
    generator = torch.Generator(device="cuda").manual_seed(303)
    x = torch.randn((3, 1 << width), dtype=dtype, device="cuda", generator=generator)
    angles = torch.randn(
        (3, width + int(even)), dtype=x.real.dtype, device=x.device, generator=generator
    )
    energy = torch.randn(x.shape, dtype=energy_dtype, device=x.device, generator=generator)
    scale = torch.tensor(1.32, dtype=energy_dtype, device=x.device)
    step = -2 * np.pi * 0.005
    opts = dict(spin_flip=even, fast_phase=fast)
    phase = (step * (scale * energy)).to(x.real.dtype)
    original = _cuda.fused_transverse(x, angles, phase, **opts)
    actual = _cuda.fused_transverse(x, angles, scaled_phase=(energy, scale, step), **opts)
    assert original is not None and actual is not None
    torch.testing.assert_close(actual, original, atol=0, rtol=0)


@pytest.mark.optional
def test_scaled_phase_falls_back_with_gradients(cuda):
    from pepsy.optimizers.ccs._batch_schedule import _transverse

    torch = cuda
    x = torch.ones((2, 8), device="cuda", dtype=torch.complex64)
    angles = torch.zeros((2, 3), device="cuda", dtype=torch.float32)
    energy = torch.ones(x.shape, device="cuda", dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(0.81, device="cuda", dtype=torch.float64, requires_grad=True)
    args = (energy, scale, -0.13)
    assert _cuda.fused_transverse(x, angles, scaled_phase=args) is None
    out = _transverse(x, angles, None, None, True, {}, False, False, scaled_phase=args)
    ref = torch.exp(1j * (-0.13 * (scale * energy)).float())
    torch.testing.assert_close(out, ref)
    actual = torch.autograd.grad(out.imag.sum(), (energy, scale))
    expected = torch.autograd.grad(ref.imag.sum(), (energy, scale))
    torch.testing.assert_close(actual, expected)


@pytest.mark.optional
def test_report_only_executed_fast_layers(cuda, monkeypatch):
    from pepsy.backends import build_backend
    from pepsy.operators import ClusterLattice
    from pepsy.optimizers import CoherentCoreSimulator

    pytest.importorskip("cupy")
    options = dict(
        lattice=ClusterLattice(3, [(0, 1), (1, 2)]),
        core_size=3,
        hamiltonian=-1,
        to_backend=build_backend("cuda", cuda.complex128, set_default=False),
    )
    schedule = [(0, 1.1, 0.3), (0.04, 0.8, 0.6)]

    def solve(**kwargs):
        sim = CoherentCoreSimulator("plus", **options, **kwargs)
        return sim.run(schedule, 0.01).info["execution_plan"]

    assert "fast_phase_layers" not in solve(precision="mixed")
    assert solve(cuda_fast_phase=True)["fast_phase_layers"] == 0
    assert solve(cuda_fast_phase=True, precision="mixed")["fast_phase_layers"] == 4
    monkeypatch.setattr(_cuda, "_kernel", lambda *args: None)
    assert solve(cuda_fast_phase=True, precision="mixed")["fast_phase_layers"] == 0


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
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize(
    "q,with_phase", [(2, True), (11, False), (12, True), (16, True), (20, False), (20, True)]
)
def test_even_sector_matches_expanded_evolution(cuda, precision, q, with_phase):
    torch = cuda
    pytest.importorskip("cupy")
    generator = torch.Generator(device="cuda").manual_seed(391)
    width = 1 << (q - 1)
    x = torch.randn((2, width), device="cuda", dtype=getattr(torch, precision), generator=generator)
    angles = torch.randn((2, q), device=x.device, dtype=x.real.dtype, generator=generator)
    phase = (
        torch.randn(x.shape, device=x.device, dtype=x.real.dtype, generator=generator)
        if with_phase
        else None
    )
    # Expand the symmetric wavefunction and apply q ordinary bit flips.
    # This checks complement indexing, batch stride and phase order.
    full = torch.cat((x, x.flip(1)), dim=1) / 2**0.5
    full_phase = torch.cat((phase, phase.flip(1)), dim=1) if phase is not None else None
    expected = _reference(torch, full, angles, full_phase)[:, :width] * 2**0.5
    saved = x.clone()
    actual = _cuda.fused_transverse(x, angles, phase, spin_flip=True)
    assert actual is not None and actual.data_ptr() != x.data_ptr()
    torch.testing.assert_close(saved, x, atol=0, rtol=0)
    tol = 3e-6 if precision == "complex64" else 1e-13
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.optional
@pytest.mark.parametrize("spin_flip", [False, True])
def test_fused_transverse_uses_current_stream_and_final_pass_for_phase(
    cuda, monkeypatch, spin_flip
):
    torch = cuda
    pytest.importorskip("cupy")
    stream = torch.cuda.Stream()
    launches = []
    with torch.cuda.stream(stream):
        x = torch.ones((1, 1 << (16 - int(spin_flip))), dtype=torch.complex128, device="cuda")
        angles = torch.full((1, 16), 0.1, dtype=x.real.dtype, device=x.device)
        phase = torch.full(x.shape, -0.9, dtype=x.real.dtype, device=x.device)
        cp, raw = _cuda._kernel(x.device.index, True)

        def record(grid, block, args, *, stream):
            launches.append((stream.ptr, int(args[3])))
            raw(grid, block, args, stream=stream)

        monkeypatch.setattr(_cuda, "_kernel", lambda *args: (cp, record))
        actual = _cuda.fused_transverse(x, angles, phase, spin_flip=spin_flip)
        # The uniform state is an X eigenstate with eigenvalue +1 on every bit.
        expected = torch.exp(1j * (phase + angles.sum()))
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)
    assert launches == [(stream.cuda_stream, 0), (stream.cuda_stream, phase.data_ptr())]


@pytest.mark.optional
@pytest.mark.parametrize("spin_flip", [False, True])
def test_fused_transverse_fallback_preserves_inputs(cuda, monkeypatch, spin_flip):
    torch = cuda
    x = torch.ones((2, 8), dtype=torch.complex64, device="cuda")
    angles = torch.ones((2, 3 + int(spin_flip)), device=x.device, dtype=x.real.dtype)
    phase = torch.ones(x.shape, device=x.device, dtype=x.real.dtype)
    operands = (x, angles, phase)

    def unexpected(*args):
        pytest.fail("Unsupported arrays must fall back before compiling a kernel")

    monkeypatch.setattr(_cuda, "_kernel", unexpected)
    assert _cuda.fused_transverse(*operands, spin_flip=not spin_flip) is None
    assert (
        _cuda.fused_transverse(x[:, :1].contiguous(), angles[:, :1].contiguous(), spin_flip=True)
        is None
    )
    for index in range(3):
        tracked = list(operands)
        tracked[index] = tracked[index].clone().requires_grad_()
        assert _cuda.fused_transverse(*tracked, spin_flip=spin_flip) is None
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
        assert _cuda.fused_transverse(*bad, spin_flip=spin_flip) is None
    monkeypatch.setattr(_cuda, "_kernel", lambda *args: None)
    assert _cuda.fused_transverse(*operands, spin_flip=spin_flip) is None
    for value in operands:
        torch.testing.assert_close(value, torch.ones_like(value), atol=0, rtol=0)
