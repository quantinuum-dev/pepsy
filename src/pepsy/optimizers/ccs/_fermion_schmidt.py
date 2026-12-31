"""Finite-sector control for an exact center coupled to two Schmidt baths."""

from math import comb

import numpy as np


def _groups(occupations, width, right, xp):
    """Collect determinants by exterior particle count in lexicographic order."""
    edge = occupations[:, -width:] if right else occupations[:, :width]
    charges = edge.sum(axis=1)
    return [
        (comb(width, q), indices)
        for q in range(width + 1)
        if (indices := xp.flatnonzero(charges == q)).size
    ]


def _matrix(state, rows, cols, shape, transpose):
    # All up modes precede down modes. Reordering them by spatial half
    # gives a constant sign at fixed half charges, which cancels in P psi.
    block = state[rows[:, None], cols].reshape(shape)
    matrix = block.transpose(0, 2, 1, 3).reshape(shape[0] * shape[2], -1)
    return matrix.T if transpose else matrix


def _truncate(state, groups, chi, xp):
    """Project one cut in place with a single rank budget across both charges."""
    spectra = []
    for rows, cols, shape, transpose in groups:
        a = _matrix(state, rows, cols, shape, transpose)
        spectrum, vectors = xp.linalg.eigh(a @ a.conj().T)
        spectra.append((spectrum, vectors))
        del a
    weights = xp.concatenate([s for s, _ in spectra])
    weights = weights if xp is np else xp.asnumpy(weights)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0 or weights.min() < -1e-10 * total:
        raise FloatingPointError("Invalid fermionic bath Schmidt spectrum.")
    # Keep whole numerical multiplets. Cutting a spin doublet in half
    # makes an initially symmetric calculation depend on the eigenbasis.
    threshold = np.sort(weights)[-min(chi, weights.size)]
    if threshold <= 0:
        # A roundoff-sized negative eigenvalue of the Gram matrix can
        # hide a small, genuine amplitude. Leave the ket intact here.
        return weights.size, 0.0
    keep = weights >= threshold * (1 - 1e-10)
    lost = float(np.maximum(weights[~keep], 0).sum() / total)
    offset = 0
    for (rows, cols, shape, transpose), (values, vectors) in zip(groups, spectra, strict=True):
        end = offset + len(values)
        rank = int(keep[offset:end].sum())
        offset = end
        if rank == len(values):
            continue
        if not rank:
            state[rows[:, None], cols] = 0
            continue
        a = _matrix(state, rows, cols, shape, transpose)
        if rank * 2 < len(values):
            v = vectors[:, -rank:]
            a = v @ (v.conj().T @ a)
        else:
            v = vectors[:, :-rank]
            a -= v @ (v.conj().T @ a)
        b = a.T if transpose else a
        block = b.reshape(shape[0], shape[2], shape[1], shape[3]).transpose(0, 2, 1, 3)
        state[rows[:, None], cols] = block.reshape(len(rows), len(cols))
    state /= np.sqrt(total * (1 - lost))
    return int(keep.sum()), lost


class SchmidtBath:
    """Compress the left and right bath links after every complete circuit step."""

    def __init__(self, widths, chi):
        self.widths = widths
        self.chi = chi
        self.groups = {}
        self.history = []

    def __call__(self, state, up, down, xp, depth):
        record = {}
        # Alternate the sweep order to avoid permanently favoring either end.
        for side in (0, 1) if depth % 2 else (1, 0):
            width = self.widths[side]
            if not width:
                continue
            if side not in self.groups:
                self.groups[side] = []
                down_groups = _groups(down, width, side, xp)
                for u, rows in _groups(up, width, side, xp):
                    for d, cols in down_groups:
                        shape = (u, len(rows) // u, d, len(cols) // d)
                        if side:
                            shape = (shape[1], u, shape[3], d)
                        # Even a short bath can contain every particle, leaving
                        # a single complementary determinant. Use the smaller
                        # Gram matrix within each charge block. Projecting the
                        # transposed matrix gives the same truncated ket.
                        left = shape[0] * shape[2]
                        right = shape[1] * shape[3]
                        transpose = left > right or (left == right and side == 1)
                        self.groups[side].append((rows, cols, shape, transpose))
            record["right" if side else "left"] = _truncate(state, self.groups[side], self.chi, xp)
        self.history.append(record)
