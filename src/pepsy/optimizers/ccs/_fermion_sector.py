"""Exact evolution in the two fixed spin-number spaces of a coherent region."""

from contextlib import nullcontext
from functools import lru_cache
from itertools import combinations
from math import comb, cos, sin

import numpy as np


def _backend(device):
    if not isinstance(device, str):
        raise TypeError("device must be 'cpu', 'cuda' or 'cuda:N'.")
    if device == "cpu":
        return np, nullcontext()
    kind, sep, index = device.partition(":")
    if kind != "cuda" or (sep and not (index.isascii() and index.isdigit())):
        raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'.")
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise ImportError("CUDA fermionic sectors require a CUDA build of CuPy.") from exc
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if not count or cp.cuda.runtime.is_hip:
            raise RuntimeError("No CUDA devices.")
        ordinal = int(index) if sep else cp.cuda.runtime.getDevice()
    except RuntimeError as exc:
        raise RuntimeError("CUDA fermionic sectors require an available CUDA device.") from exc
    if ordinal >= count:
        raise ValueError(f"CUDA device {ordinal} is outside the {count} visible devices.")
    return cp, cp.cuda.Device(ordinal)


def _precision(dtype):
    try:
        dtype = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("dtype must be complex64 or complex128.") from exc
    if dtype not in (np.dtype("complex64"), np.dtype("complex128")):
        raise ValueError("dtype must be complex64 or complex128.")
    return dtype


def validate_execution(device, dtype):
    """Resolve a concrete device before planning and reject unintended casts."""
    dtype = _precision(dtype)
    xp, context = _backend(device)
    return ("cpu" if xp is np else f"cuda:{context.id}"), dtype.name


def sector_shape(initial):
    """Count coefficients before allocating any occupation table."""
    return tuple(comb(len(initial), sum(spin)) for spin in zip(*initial))


class _Basis:
    """Occupation table and inverse bit-string map for one spin species."""

    def __init__(self, spin):
        n = len(spin)
        self.positions = {
            sum(1 << i for i in sites): row
            for row, sites in enumerate(combinations(range(n), sum(spin)))
        }
        self.initial = self.positions[sum(bit << i for i, bit in enumerate(spin))]
        self.occupations = np.fromiter(
            ((bits >> i) & 1 for bits in self.positions for i in range(n)),
            dtype=float,
            count=len(self.positions) * n,
        ).reshape(-1, n)

    def rotation(self, i, j, angle, phase):
        """Pair rows differing by c_i^dagger c_j, with the exterior-algebra sign."""
        target = np.flatnonzero((self.occupations[:, i] == 1) & (self.occupations[:, j] == 0))
        mask = (1 << i) | (1 << j)
        source = np.fromiter(
            (self.positions[bits ^ mask] for bits in self.positions if bits & mask == 1 << i),
            dtype=np.intp,
            count=len(target),
        )
        lo, hi = sorted((i, j))
        # All up modes precede all down modes internally. Crossing the
        # opposite species twice cancels, including on a periodic seam.
        parity = self.occupations[target, lo + 1 : hi].sum(axis=1) % 2
        factor = (1j * sin(angle) * np.exp(1j * phase)) * (1 - 2 * parity[:, None])
        return target, source, cos(angle), factor


def _rotate(state, rotation):
    """Update disjoint pairs in a matrix or its transposed view."""
    rows, partners, diagonal, coeff = rotation
    left, right = state[rows], state[partners]
    state[rows] = diagonal * left + coeff * right
    state[partners] = diagonal * right - coeff.conj() * left


@lru_cache(maxsize=1)
def _rotation_kernel():
    """Optionally rotate large sectors in place without allocating paired slabs."""
    try:
        from numba import njit
    except ImportError:
        return _rotate

    @njit(inline="always")
    def pair(view, i, j, col, diagonal, coeff):
        left, right = view[i, col], view[j, col]
        view[i, col] = diagonal * left + coeff * right
        view[j, col] = diagonal * right - coeff.conjugate() * left

    @njit(nogil=True)
    def rotate(view, rotation):
        rows, partners, diagonal, coeff = rotation
        # Traverse the fast axis innermost for both spin species. All
        # determinant pairs at one hopping gate are disjoint.
        if view.strides[1] == view.itemsize:
            for k in range(len(rows)):
                for col in range(view.shape[1]):
                    pair(view, rows[k], partners[k], col, diagonal, coeff[k, 0])
        else:
            for col in range(view.shape[1]):
                for k in range(len(rows)):
                    pair(view, rows[k], partners[k], col, diagonal, coeff[k, 0])

    return rotate


def _marginals(state, up, down, xp):
    """Compute both determinant marginals and site-major means once."""
    if state.dtype == np.complex64:
        # Square in double before summation. Remove accumulated ket norm
        # drift only at readout, before forming any signed cover weights.
        prob = xp.square(state.real, dtype=xp.float64)
        prob += xp.square(state.imag, dtype=xp.float64)
        norm = prob.sum()
        if not (xp.isfinite(norm) & (norm > 0)):
            raise FloatingPointError("Invalid fermionic sector norm.")
        prob /= norm
    else:
        prob = xp.abs(state) ** 2
    u, d = prob.sum(axis=1), prob.sum(axis=0)
    mean = xp.stack((u @ up, d @ down), axis=1).ravel()
    return prob, u, d, mean


def density_readout(state, up, down, xp):
    """Skip all pair contractions on regions used only for the densities."""
    mean = _marginals(state, up, down, xp)[-1]
    return (mean if xp is np else xp.asnumpy(mean)), None


def _moments(state, up, down, xp=np):
    """Return first and second moments in site-major order."""
    prob, u, d, mean = _marginals(state, up, down, xp)
    joint = xp.empty((mean.size, mean.size), dtype=xp.float64)
    joint[::2, ::2] = up.T @ (u[:, None] * up)
    joint[1::2, 1::2] = down.T @ (d[:, None] * down)
    joint[::2, 1::2] = up.T @ prob @ down
    joint[1::2, ::2] = joint[::2, 1::2].T
    if xp is np:
        return mean, joint
    # Only compact moments cross the device boundary. The public result
    # and accumulation over different coherent regions remain NumPy.
    return xp.asnumpy(mean), xp.asnumpy(joint)


@lru_cache(maxsize=1)
def _cuda_rotation_kernel():
    """Rotate a disjoint pair per thread, including a transposed spin view."""
    import cupy as cp

    kernel = cp.ElementwiseKernel(
        "raw int64 rows, raw int64 partners, raw T coeff, T diagonal, "
        "int64 width, int64 count, bool by_col",
        "raw T ket",
        """
        const long long row = by_col ? i % count : i / width;
        const long long col = by_col ? i / count : i % width;
        const long long a = rows[row] * width + col;
        const long long b = partners[row] * width + col;
        const T x = ket[a], y = ket[b], c = coeff[row];
        ket[a] = diagonal.real() * x + c * y;
        ket[b] = diagonal.real() * y - conj(c) * x;
        """,
        "pepsy_fermion_rotate",
    )

    def rotate(view, rotation):
        rows, partners, diagonal, coeff = rotation
        # Empty or completely occupied spin sectors have no allowed hops.
        if rows.size:
            kernel(
                rows,
                partners,
                coeff,
                diagonal,
                view.shape[1],
                rows.size,
                view.strides[1] != view.itemsize,
                view,
                size=rows.size * view.shape[1],
            )

    return rotate


def restrict_circuit(initial, region, layers, interaction):
    """Key a restricted circuit by its complete ordered dynamics and input."""
    local = {site: i for i, site in enumerate(region)}
    hops = tuple(
        tuple(
            (local[i], local[j], angles, phase)
            for i, j, angles, phase in layer
            if i in local and j in local
        )
        for layer in layers
    )
    return tuple(initial[i] for i in region), hops, tuple(interaction[i] for i in region)


def exchange_spins(circuit):
    """Globally exchange the two species, including spin-selective hops."""
    initial, layers, interaction = circuit
    exchanged = tuple(
        tuple((i, j, angles[::-1], phase) for i, j, angles, phase in layer) for layer in layers
    )
    return tuple(pair[::-1] for pair in initial), exchanged, interaction


def _prepare(circuit, xp, dtype, bath=None):
    initial, layers, interaction = circuit
    left, right, filling = (0, len(initial), 0.0) if bath is None else bath
    up_bits, down_bits = zip(*initial)
    up, down = _Basis(up_bits), _Basis(down_bits[left:right])
    state = xp.zeros((len(up.positions), len(down.positions)), dtype=dtype)
    state[up.initial, down.initial] = 1
    u, d = xp.asarray(up.occupations), xp.asarray(down.occupations)
    if bath is not None:
        # Only the mobile down-spin interval enters the determinant basis.
        # Pad its density table for the on-site phase and discard all
        # padded readouts before summing connected moments.
        density = xp.full((d.shape[0], len(initial)), filling, dtype=d.dtype)
        density[:, left:right] = d
        d = density
    energy = (u * xp.asarray(interaction)) @ d.T
    phase = xp.exp(-1j * energy).astype(dtype, copy=False)
    del energy

    def rotation(basis, i, j, angle, phi):
        rows, partners, diagonal, coeff = basis.rotation(i, j, angle, phi)
        if xp is np and state.dtype == np.complex128:
            return rows, partners, diagonal, coeff
        return (
            xp.asarray(rows, dtype=xp.int64),
            xp.asarray(partners, dtype=xp.int64),
            state.real.dtype.type(diagonal),
            xp.asarray(coeff, dtype=dtype),
        )

    rotations = []
    for k, layer in enumerate(layers):
        if k == 1 and layer == layers[0][::-1]:
            # The symmetric half steps share the same determinant pairs.
            rotations.append(rotations[0][::-1])
            continue
        gates = []
        for i, j, (a, b), phi in layer:
            if a:
                gates.append((state, rotation(up, i, j, a, phi)))
            if b and left <= i < right and left <= j < right:
                gates.append((state.T, rotation(down, i - left, j - left, b, phi)))
        rotations.append(gates)
    return state, phase, rotations, u, d


def evolve_region(
    circuit,
    reads,
    mirrored,
    *,
    device="cpu",
    dtype="complex128",
    readout=None,
    bath=None,
    after_step=None,
):
    """Advance one circuit. Only the optional step update may modify the live ket."""
    if readout is None:
        readout = _moments
    dtype = _precision(dtype)
    xp, context = _backend(device)
    with context:
        state, phase, rotations, up, down = _prepare(circuit, xp, dtype, bath)
        if xp is np:
            rotate = _rotation_kernel() if state.size >= 2**18 else _rotate
        else:
            rotate = _cuda_rotation_kernel()
    depth = 0
    for read in reads:
        # Leave the device context before yielding, including on early exit.
        with context:
            while depth < read:
                first, last = rotations
                if mirrored and depth % 2:
                    first, last = last, first
                for view, rotation in first:
                    rotate(view, rotation)
                state *= phase
                for view, rotation in last:
                    rotate(view, rotation)
                depth += 1
                if after_step is not None:
                    after_step(state, up, down, xp, depth)
            moments = readout(state, up, down, xp)
        yield read, moments
