"""Exact evolution in the two fixed spin-number spaces of a coherent region."""

from functools import lru_cache
from itertools import combinations
from math import comb, cos, sin

import numpy as np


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


def _moments(state, up, down):
    """Return first and second moments in site-major order."""
    prob = np.abs(state) ** 2
    u, d = prob.sum(axis=1), prob.sum(axis=0)
    mean = np.stack((u @ up, d @ down), axis=1).ravel()
    joint = np.empty((mean.size, mean.size))
    joint[::2, ::2] = up.T @ (u[:, None] * up)
    joint[1::2, 1::2] = down.T @ (d[:, None] * down)
    joint[::2, 1::2] = up.T @ prob @ down
    joint[1::2, ::2] = joint[::2, 1::2].T
    return mean, joint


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


def evolve_region(circuit, reads, mirrored):
    """Advance one representative of identical restricted circuits."""
    initial, layers, interaction = circuit
    up, down = (_Basis(spin) for spin in zip(*initial))
    state = np.zeros((len(up.positions), len(down.positions)), dtype=complex)
    state[up.initial, down.initial] = 1
    energy = (up.occupations * interaction) @ down.occupations.T
    phase = np.exp(-1j * energy)
    del energy
    rotations = []
    for k, layer in enumerate(layers):
        if k == 1 and layer == layers[0][::-1]:
            # The symmetric half steps share the same determinant pairs.
            rotations.append(rotations[0][::-1])
            continue
        rotations.append(
            [
                (view, basis.rotation(i, j, angle, phi))
                for i, j, angles, phi in layer
                for view, basis, angle in zip((state, state.T), (up, down), angles)
                if angle
            ]
        )
    rotate = _rotation_kernel() if state.size >= 2**18 else _rotate
    depth = 0
    for read in reads:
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
        yield read, _moments(state, up.occupations, down.occupations)
