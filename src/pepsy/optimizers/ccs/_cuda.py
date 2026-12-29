"""Optional blockwise CUDA update for owned batches of dense Ising cores."""

from functools import lru_cache

import numpy as np


_SOURCE = r"""
typedef SCALAR Real;
typedef VECTOR Pair;

__device__ __forceinline__ Pair phase_mul(Pair v, Real angle) {
    Real s, c;
    SINCOS(angle, &s, &c);
    return Pair{c * v.x - s * v.y, c * v.y + s * v.x};
}

extern "C" __global__ void transverse(
    const Pair* src, Pair* dst, const Real* angles, const Real* phase,
    int n, int first, int count, int pad
) {
    // Each block owns a disjoint subcube. Place pad inactive low bits
    // beside the active ones to coalesce global loads on high-bit passes.
    const unsigned long long block = blockIdx.x;
    const int i = threadIdx.x;
    const int idle = first - pad;
    const int batch = block >> (n - count - pad);
    const unsigned long long base = ((block >> idle) << (first + count))
        | ((block & ((1ULL << idle) - 1)) << pad);
    const unsigned long long a = base | ((i >> pad) * (1ULL << first))
        | (i & ((1 << pad) - 1));
    const unsigned long long b = a | (1ULL << (first + count - 1));

    __shared__ Pair tile[1024];
    __shared__ Pair trig[10];
    tile[i] = src[a];
    tile[i + blockDim.x] = src[b];
    if (i < count) {
        SINCOS(angles[(unsigned long long)batch * n + first + i], &trig[i].y, &trig[i].x);
    }
    for (int k = 0; k < count; ++k) {
        // Insert a zero at the target bit. Each thread now owns a pair
        // differing only at that bit and can update both values together.
        const int bit = 1 << (pad + k);
        const int low = (i & (bit - 1)) | ((i & ~(bit - 1)) << 1);
        const int high = low | bit;
        __syncthreads();
        const Pair u = tile[low], v = tile[high], cs = trig[k];
        tile[low] = Pair{cs.x*u.x - cs.y*v.y, cs.x*u.y + cs.y*v.x};
        tile[high] = Pair{cs.x*v.x - cs.y*u.y, cs.x*v.y + cs.y*u.x};
    }
    // The final pair lies at offsets i and i + blockDim.x. Its owner
    // writes both amplitudes directly, folding in the signed ZZ phase.
    Pair u = tile[i], v = tile[i + blockDim.x];
    if (phase) {
        u = phase_mul(u, phase[a]);
        v = phase_mul(v, phase[b]);
    }
    dst[a] = u;
    dst[b] = v;
}
"""


@lru_cache(maxsize=8)
def _kernel(device, double):
    """Compile once on the active Torch device, leaving CuPy optional."""
    try:
        import cupy as cp
    except (ImportError, OSError, RuntimeError):
        return None
    try:
        real, vec, trig = (
            ("double", "double2", "sincos") if double else ("float", "float2", "sincosf")
        )
        code = _SOURCE.replace("SCALAR", real).replace("VECTOR", vec).replace("SINCOS", trig)
        with cp.cuda.Device(device):
            kernel = cp.RawKernel(code, "transverse", options=("--std=c++11",))
            kernel.compile()
        return cp, kernel
    except (OSError, RuntimeError, cp.cuda.compiler.CompileException):
        return None


def fused_transverse(state, angles, phase=None):
    """Return a fresh batch after exp(+i angle X) on every bit and exp(+i phase).

    All operands must be contiguous Torch CUDA arrays on one device. The
    optional phase has one signed real angle per amplitude. Return None for
    unsupported inputs so the caller can use the differentiable array path.
    """
    if not getattr(state, "is_cuda", False):
        return None
    import torch

    if torch.version.hip is not None:
        return None
    operands = (state, angles) if phase is None else (state, angles, phase)
    if any(
        not isinstance(x, torch.Tensor)
        or x.device != state.device
        or x.requires_grad
        or x.is_conj()
        or x.is_neg()
        or not x.is_contiguous()
        for x in operands
    ):
        return None
    if state.ndim != 2 or state.dtype not in (torch.complex64, torch.complex128):
        return None
    batch, width = state.shape
    n = width.bit_length() - 1
    if batch == 0 or n < 1 or width != 1 << n:
        return None
    if angles.shape != (batch, n) or angles.dtype != state.real.dtype:
        return None
    if phase is not None and (phase.shape != state.shape or phase.dtype != state.real.dtype):
        return None

    tile = min(10, n)
    blocks = state.numel() >> tile
    if blocks >= 1 << 31:
        return None
    compiled = _kernel(state.device.index, state.dtype == torch.complex128)
    if compiled is None:
        return None

    cp, kernel = compiled
    # RawKernel accepts scalar pointer arguments. Torch owns every allocation
    # and the launches use its current stream, including non-default streams.
    output = torch.empty_like(state)
    src = np.uint64(state.data_ptr())
    dst = np.uint64(output.data_ptr())
    theta = np.uint64(angles.data_ptr())
    with cp.cuda.Device(state.device.index):
        current = torch.cuda.current_stream(state.device)
        if hasattr(cp.cuda.Stream, "from_external") and hasattr(current, "__cuda_stream__"):
            stream = cp.cuda.Stream.from_external(current)
        else:
            stream = cp.cuda.ExternalStream(current.cuda_stream)
        first = 0
        while first < n:
            count = tile if first == 0 else min(6, n - first)
            apply_phase = phase is not None and first + count == n
            phi = np.uint64(phase.data_ptr() if apply_phase else 0)
            dims = (np.int32(n), np.int32(first), np.int32(count), np.int32(tile - count))
            kernel((blocks,), (1 << (tile - 1),), (src, dst, theta, phi, *dims), stream=stream)
            # A block reads its entire subcube before writing. Later passes
            # can reuse the destination without any overlapping writes.
            src = dst
            first += count
    return output
