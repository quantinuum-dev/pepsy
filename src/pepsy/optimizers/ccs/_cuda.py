"""Optional blockwise CUDA update for owned batches of dense Ising cores."""

from functools import lru_cache

import numpy as np

from ._arrays import torch_transform_active, tracks_grad

_SOURCE = r"""
typedef SCALAR Real;
typedef ENERGY Energy;
typedef VECTOR Pair;

__device__ __forceinline__ Pair phase_mul(Pair v, Real angle) {
    Real s, c;
    PHASE_TRIG(angle, &s, &c);
    return Pair{c * v.x - s * v.y, c * v.y + s * v.x};
}

__device__ __forceinline__ Pair rotate(Pair u, Pair v, Pair cs) {
    return Pair{cs.x*u.x - cs.y*v.y, cs.x*u.y + cs.y*v.x};
}

extern "C" __global__ void transverse(
    const Pair* src, Pair* dst, const Real* angles, const Energy* phase,
    int n, int first, int count, int pad, int spin_flip,
    const Energy* scale, Energy step
) {
    // Each block owns a disjoint subcube. Place pad inactive low bits
    // beside the active ones to coalesce global loads on high-bit passes.
    const unsigned long long block = blockIdx.x;
    const int i = threadIdx.x;
    const int idle = first - pad;
    const int batch = block >> (n - count - pad);
    const Real* row = angles + (unsigned long long)batch * (n + spin_flip);
    const unsigned long long base = ((block >> idle) << (first + count))
        | ((block & ((1ULL << idle) - 1)) << pad);
    const unsigned long long a = base | ((i >> pad) * (1ULL << first))
        | (i & ((1 << pad) - 1));
    const unsigned long long b = a | (1ULL << (first + count - 1));

    __shared__ Pair tile[1024];
    __shared__ Pair trig[10];
    if (i < count) {
        SINCOS(row[first + i], &trig[i].y, &trig[i].x);
    }
    if (spin_flip && first == 0) {
        // Flipping the omitted spin moves to the complementary stored
        // word. Only the first pass reads an immutable, disjoint source,
        // so its partner may safely belong to a different thread block.
        __shared__ Pair last;
        if (i == 0) {
            SINCOS(row[n], &last.y, &last.x);
        }
        const unsigned long long mask = (1ULL << n) - 1;
        const Pair left = src[a], right = src[b];
        const Pair left_flip = src[a ^ mask], right_flip = src[b ^ mask];
        __syncthreads();
        tile[i] = rotate(left, left_flip, last);
        tile[i + blockDim.x] = rotate(right, right_flip, last);
    } else {
        tile[i] = src[a];
        tile[i + blockDim.x] = src[b];
    }
    for (int k = 0; k < count; ++k) {
        // Insert a zero at the target bit. Each thread now owns a pair
        // differing only at that bit and can update both values together.
        const int bit = 1 << (pad + k);
        const int low = (i & (bit - 1)) | ((i & ~(bit - 1)) << 1);
        const int high = low | bit;
        __syncthreads();
        const Pair u = tile[low], v = tile[high], cs = trig[k];
        tile[low] = rotate(u, v, cs);
        tile[high] = rotate(v, u, cs);
    }
    // The final pair lies at offsets i and i + blockDim.x. Its owner
    // writes both amplitudes directly, folding in the signed ZZ phase.
    Pair u = tile[i], v = tile[i + blockDim.x];
    if (phase) {
        // Match the two Torch multiplications before rounding the angle
        // to propagation precision. The field stays on the current stream.
        Energy x = phase[a], y = phase[b];
        if (scale) {
            x = (scale[0] * x) * step;
            y = (scale[0] * y) * step;
        }
        u = phase_mul(u, Real(x));
        v = phase_mul(v, Real(y));
    }
    dst[a] = u;
    dst[b] = v;
}
"""


@lru_cache(maxsize=8)
def _kernel(device, double, fast_phase=False, double_energy=False):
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
        code = code.replace("ENERGY", "double" if double_energy else real)
        # Restrict approximate trigonometry to each amplitude's diagonal
        # phase. A global fast-math flag also changes the X rotations.
        code = code.replace("PHASE_TRIG", "__sincosf" if fast_phase and not double else trig)
        with cp.cuda.Device(device):
            kernel = cp.RawKernel(code, "transverse", options=("--std=c++11",))
            kernel.compile()
        return cp, kernel
    except (OSError, RuntimeError, cp.cuda.compiler.CompileException):
        return None


def fused_transverse(
    state, angles, phase=None, *, spin_flip=False, fast_phase=False, scaled_phase=None
):
    """Return a fresh batch after exp(+i angle X) on every bit and exp(+i phase).

    All operands must be contiguous Torch CUDA arrays on one device. The
    optional phase has one signed real angle per stored amplitude. Instead,
    scaled_phase=(energy, scale, step) applies (scale * energy) * step
    without materializing a batch of angles. With
    spin_flip=True the even sector stores only the high-bit-zero words.
    The final angle acts by complementing all the stored bits. Return None
    for unsupported inputs so the caller can use the differentiable path.
    """
    if not getattr(state, "is_cuda", False):
        return None
    import torch

    if torch.version.hip is not None or torch_transform_active(state):
        return None
    scale, step = None, 0.0
    if scaled_phase is not None:
        if phase is not None:
            return None
        phase, scale, step = scaled_phase
        operands = (state, angles, phase, scale)
    else:
        operands = (state, angles) if phase is None else (state, angles, phase)
    if any(
        not isinstance(x, torch.Tensor)
        or x.device != state.device
        or tracks_grad(x)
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
    if not isinstance(spin_flip, bool):
        return None
    if angles.shape != (batch, n + int(spin_flip)) or angles.dtype != state.real.dtype:
        return None
    if phase is not None and phase.shape != state.shape:
        return None
    if scaled_phase is not None:
        if (
            scale.ndim != 0
            or scale.dtype != phase.dtype
            or phase.dtype not in (state.real.dtype, torch.float64)
        ):
            return None
    elif phase is not None and phase.dtype != state.real.dtype:
        return None

    tile = min(10, n)
    blocks = state.numel() >> tile
    if blocks >= 1 << 31:
        return None
    double = state.dtype == torch.complex128
    wide = phase is not None and phase.dtype == torch.float64 and not double
    compiled = _kernel(
        state.device.index, double, fast_phase and not double and phase is not None, wide
    )
    if compiled is None:
        return None

    cp, kernel = compiled
    # RawKernel accepts scalar pointer arguments. Torch owns every allocation
    # and the launches use its current stream, including non-default streams.
    output = torch.empty_like(state)
    src = np.uint64(state.data_ptr())
    dst = np.uint64(output.data_ptr())
    theta = np.uint64(angles.data_ptr())
    factor = np.uint64(scale.data_ptr() if scale is not None else 0)
    step = np.float64(step) if double or wide else np.float32(step)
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
            dims = (
                np.int32(n),
                np.int32(first),
                np.int32(count),
                np.int32(tile - count),
                np.int32(spin_flip),
            )
            kernel(
                (blocks,),
                (1 << (tile - 1),),
                (src, dst, theta, phi, *dims, factor, step),
                stream=stream,
            )
            # A block reads its entire subcube before writing. Later passes
            # can reuse the destination without any overlapping writes.
            src = dst
            first += count
    return output
