"""CUDA evolution of row-block scaled determinant amplitudes.

The ket stays packed through the evolution. Gates mixing up determinants
update disjoint rows in place. Gates mixing down determinants need a
scratch slab because paired columns can use different scales.
"""

from functools import lru_cache

import numpy as np

from ._fermion_packed import _rotations, spin_sweep, validate_packing
from ._fermion_sector import _Basis, _cuda_rotation_kernel


_SOURCE = r"""
#include <cuda_fp16.h>

// The caller compiles one row block per CUDA block. Index the ket in
// 64 bits even though the determinant numbers fit in 32 bits.
#if INT12
struct sample { unsigned char lo, mid, hi; };
#else
typedef __half2 sample;
#endif

__device__ float2 read_amp(const sample *ket, const float *scale,
                           int row, int col, int cols, int groups) {
    const sample a = ket[(long long)row * cols + col];
    const float s = scale[(long long)row * groups + col / B];
#if INT12
    int x = a.lo | ((a.mid & 15) << 8);
    int y = (a.mid >> 4) | (a.hi << 4);
    return make_float2(((x ^ 2048) - 2048) * s, ((y ^ 2048) - 2048) * s);
#else
    float2 v = __half22float2(a);
    return make_float2(v.x * s, v.y * s);
#endif
}

__device__ void write_block(sample *ket, float *scale, int row, int col,
                            int cols, int groups, float2 v) {
    // Inactive lanes in the last partial block contribute zero.
    __shared__ float maxima[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float m = fmaxf(fabsf(v.x), fabsf(v.y));
    for (int h=16; h; h>>=1)
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, h));
    if (!lane) maxima[warp] = m;
    __syncthreads();
    m = 0;
    for (int k=0; k<B/32; ++k) m = fmaxf(m, maxima[k]);
    // All warps must finish reading before the second output of a row pair.
    __syncthreads();
    const float limit = INT12 ? 2047.f : 32768.f;
    const float s = m == 0 ? 0 : fmaxf(m / limit, 1.1754943508222875e-38f);
    if (!threadIdx.x) scale[(long long)row * groups + col / B] = s;
    if (col < cols) {
        const float re = s ? v.x / s : 0;
        const float im = s ? v.y / s : 0;
        const long long p = (long long)row * cols + col;
#if INT12
        int x = __float2int_rn(re) & 4095, y = __float2int_rn(im) & 4095;
        ket[p].lo = x;
        ket[p].mid = (x >> 8) | (y << 4);
        ket[p].hi = y >> 4;
#else
        ket[p] = __floats2half2_rn(re, im);
#endif
    }
}

__device__ float2 mix(float2 a, float2 b, float d, float2 c) {
    return make_float2(d*a.x + c.x*b.x - c.y*b.y,
                       d*a.y + c.x*b.y + c.y*b.x);
}

extern "C" __global__ void up_gate(
    sample *ket, float *scales, int cols, int groups,
    const int *rows, const int *partners, const float2 *coeff, float d) {
    int k = blockIdx.x / groups, col = (blockIdx.x % groups)*B + threadIdx.x;
    int i = rows[k], j = partners[k];
    float2 a = make_float2(0, 0), b = a, c = coeff[k];
    if (col < cols) {
        a = read_amp(ket, scales, i, col, cols, groups);
        b = read_amp(ket, scales, j, col, cols, groups);
    }
    write_block(ket, scales, i, col, cols, groups, mix(a, b, d, c));
    write_block(ket, scales, j, col, cols, groups, mix(b, a, d, make_float2(-c.x, c.y)));
}

extern "C" __global__ void down_gate(
    const sample *ket, const float *scales, int cols, int groups,
    const int *partner, const float2 *coeff, float d, sample *out, float *out_scales) {
    int i = blockIdx.x / groups, j = (blockIdx.x % groups)*B + threadIdx.x;
    float2 a = make_float2(0, 0);
    if (j < cols) {
        a = read_amp(ket, scales, i, j, cols, groups);
        int k = partner[j];
        if (k >= 0) a = mix(a, read_amp(ket, scales, i, k, cols, groups), d, coeff[j]);
    }
    write_block(out, out_scales, i, j, cols, groups, a);
}

extern "C" __global__ void interaction(
    sample *ket, float *scales, int cols, int groups, int *um, int *dm,
    const double *angles, const float2 *phases, int uniform) {
    int i = blockIdx.x / groups, j = (blockIdx.x % groups)*B + threadIdx.x;
    float2 v = make_float2(0, 0);
    if (j < cols) {
        unsigned int both = um[i] & dm[j];
        v = read_amp(ket, scales, i, j, cols, groups);
        float2 phase;
        if (uniform) {
            phase = phases[__popc(both)];
        } else {
            double theta = 0, re, im;
            while (both) {
                theta -= angles[__ffs(both)-1];
                both &= both-1;
            }
            sincos(theta, &im, &re);
            phase = make_float2(re, im);
        }
        v = mix(make_float2(0,0), v, 0, phase);
    }
    write_block(ket, scales, i, j, cols, groups, v);
}

extern "C" __global__ void probability(
    const sample *ket, const float *scales, int cols, int groups, double *out) {
    int i = blockIdx.x / groups, j = (blockIdx.x % groups)*B + threadIdx.x;
    if (j < cols) {
        float2 v = read_amp(ket, scales, i, j, cols, groups);
        out[(long long)i * cols + j] = (double)v.x*v.x + (double)v.y*v.y;
    }
}

// A strip spans all rows or all columns. Its first column is always
// aligned to a scale group and only the last strip can end mid-group.
extern "C" __global__ void transfer(
    sample *ket, float *scales, int cols, int groups, int row, int col,
    int width, int blocks, float2 *tile, int encode) {
    int i = blockIdx.x / blocks, j = (blockIdx.x % blocks)*B + threadIdx.x;
    long long k = (long long)i * width + j;
    if (encode) {
        float2 v = j < width ? tile[k] : make_float2(0, 0);
        write_block(ket, scales, row+i, col+j, cols, groups, v);
    } else if (j < width) {
        tile[k] = read_amp(ket, scales, row+i, col+j, cols, groups);
    }
}
"""


@lru_cache(maxsize=4)
def _kernels(storage, block_size):
    import cupy as cp

    # Define the macros after CUDA headers to avoid collisions with templates.
    source = _SOURCE.replace(
        "#include <cuda_fp16.h>",
        f"#include <cuda_fp16.h>\n#define B {block_size}\n#define INT12 {int(storage == 'int12')}",
    )
    return tuple(
        cp.RawKernel(source, name)
        for name in ("up_gate", "down_gate", "interaction", "probability", "transfer")
    )


def _rotation(cp, basis, spin, rotation):
    rows, partners, d, coeff = rotation
    c = coeff[:, 0]
    if spin == 0:
        return (
            0,
            len(rows),
            (
                cp.asarray(rows, dtype=cp.int32),
                cp.asarray(partners, dtype=cp.int32),
                cp.asarray(c),
                np.float32(d),
            ),
        )
    dest = np.full(len(basis.positions), -1, dtype=np.int32)
    factor = np.zeros(len(dest), dtype=np.complex64)
    dest[rows], dest[partners] = partners, rows
    factor[rows], factor[partners] = c, -c.conj()
    return 1, 0, (cp.asarray(dest), cp.asarray(factor), np.float32(d))


def _read(cp, kernel, block, ket, scales, dims, occ, slab):
    up, down = occ
    n = up.shape[1]
    nr, nc = len(up), len(down)
    prob = cp.empty((slab, nc), dtype=cp.float64)
    mean = cp.zeros(2 * n, dtype=cp.float64)
    joint = cp.zeros((2 * n, 2 * n), dtype=cp.float64)
    dn = cp.zeros(nc, dtype=cp.float64)
    for start in range(0, nr, slab):
        rows = slice(start, start + slab)
        u = up[rows]
        p = prob[: len(u)]
        kernel((len(u) * scales.shape[1],), block, (ket[rows], scales[rows], *dims, p))
        mass = p.sum(axis=1)
        dn += p.sum(axis=0)
        mean[::2] += mass @ u
        joint[::2, ::2] += u.T @ (mass[:, None] * u)
        joint[::2, 1::2] += u.T @ (p @ down)
    mean[1::2] = dn @ down
    joint[1::2, 1::2] = down.T @ (dn[:, None] * down)
    joint[1::2, ::2] = joint[::2, 1::2].T
    norm = float(dn.sum())
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Invalid packed fermionic sector norm.")
    return cp.asnumpy(mean) / norm, cp.asnumpy(joint) / norm


def _strip_io(cp, kernel, block_size, ket, scales, dims):
    def transfer(rows, cols, tile, encode):
        height, width = tile.shape
        blocks = (width + block_size - 1) // block_size
        bounds = tuple(map(np.int32, (rows.start, cols.start, width, blocks)))
        kernel(
            (height * blocks,), (block_size,),
            (ket, scales, *dims, *bounds, tile, np.int32(encode)),
        )

    def load(rows, cols):
        tile = cp.empty((rows.stop - rows.start, cols.stop - cols.start), dtype=cp.complex64)
        transfer(rows, cols, tile, False)
        return tile

    def store(rows, cols, tile):
        transfer(rows, cols, tile, True)

    return load, store


def evolve_cuda(circuit, reads, mirrored, *, storage, block_size, device, repack="gate"):
    """Advance a packed ket with bounded scratch for either rounding schedule."""
    import cupy as cp

    initial, layers, interaction = circuit
    validate_packing(storage, block_size)
    if len(initial) > 32:
        raise ValueError("Packed CUDA currently supports at most 32 sites per region.")
    ctx = cp.cuda.Device(int(device.split(":")[1]))
    with ctx:
        up_gate, down_gate, onsite, read, transfer = _kernels(storage, block_size)
        block = (block_size,)
        bases = tuple(_Basis(spin) for spin in zip(*initial))
        nr, nc = (len(b.positions) for b in bases)
        groups = (nc + block_size - 1) // block_size
        if nr * groups >= 2**31:
            raise ValueError("Packed sector exceeds the CUDA grid limit.")
        dims = np.int32(nc), np.int32(groups)
        # Up to 64 MiB for a probability slab and 32 MiB for hopping scratch
        # at width 18. Cap the slab even on smaller cases to exercise tiling.
        slab = min(max(1, nr // 2), max(1, (1 << 23) // nc))
        width, limit = (3, 2047) if storage == "int12" else (4, 32768)
        ket = cp.zeros((nr, nc, width), dtype=cp.uint8)
        scales = cp.zeros((nr, groups), dtype=cp.float32)
        r, c = (b.initial for b in bases)
        # Little-endian component encodings of (limit, 0), before scaling.
        one = [255, 7, 0] if width == 3 else np.array([limit, 0], dtype="<f2").view(np.uint8)
        ket[r, c] = cp.asarray(one, dtype=cp.uint8)
        scales[r, c // block_size] = 1.0 / limit
        occ = tuple(cp.asarray(b.occupations) for b in bases)
        if repack == "spin":
            sweep = spin_sweep(
                cp, _rotations(layers, *bases), occ, interaction, block_size,
                _cuda_rotation_kernel(), *_strip_io(cp, transfer, block_size, ket, scales, dims),
            )
        else:
            temp = cp.empty_like(ket[:slab])
            temp_scales = cp.empty_like(scales[:slab])
            masks = tuple(cp.asarray(list(b.positions), dtype=cp.uint32) for b in bases)
            uniform = np.int32(len(set(interaction)) == 1)
            phases = cp.asarray(
                np.exp(-1j * np.arange(len(initial) + 1) * interaction[0]), dtype=cp.complex64
            )
            angles = cp.asarray(interaction, dtype=cp.float64)
            rotations = [
                [_rotation(cp, bases[spin], spin, rot) for spin, rot in layer if len(rot[0])]
                for layer in _rotations(layers, *bases)
            ]

    def apply(layer):
        for spin, pairs, args in layer:
            if spin == 0:
                up_gate((pairs * groups,), block, (ket, scales, *dims, *args))
            else:
                for start in range(0, nr, slab):
                    rows = slice(start, start + slab)
                    count = len(ket[rows])
                    down_gate(
                        (count * groups,),
                        block,
                        (ket[rows], scales[rows], *dims, *args, temp, temp_scales),
                    )
                    ket[rows] = temp[:count]
                    scales[rows] = temp_scales[:count]

    depth = 0
    for step in reads:
        with ctx:
            while depth < step:
                if repack == "spin":
                    sweep(mirrored and depth % 2)
                    depth += 1
                    continue
                first = (depth % 2) if mirrored else 0
                apply(rotations[first])
                if any(interaction):
                    onsite(
                        (nr * groups,), block, (ket, scales, *dims, *masks, angles, phases, uniform)
                    )
                apply(rotations[1 - first])
                depth += 1
            moments = _read(cp, read, block, ket, scales, dims, occ, slab)
        yield step, moments
