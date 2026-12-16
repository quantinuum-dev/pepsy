"""Exact CPU fusion for gate runs with an identity net bit permutation."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def monomial_columns(matrix):
    """Return each column's unique nonzero row and weight, if it exists."""
    if matrix is None:
        return None
    nonzero = matrix != 0
    if not np.all(nonzero.sum(axis=0) == 1) or not np.all(nonzero.sum(axis=1) == 1):
        return None
    columns = np.arange(len(matrix))
    rows = nonzero.argmax(axis=0)
    return rows, matrix[rows, columns].astype(np.complex128)


@dataclass(frozen=True)
class ExactAffinePhaseBatch:
    """A diagonal factor recovered from ordinary one- and two-site gates."""

    inds: tuple
    coefficients: dict
    locations: tuple
    bounded_cpu: bool = False

    def apply(self, tensor):
        import torch

        sites = tuple(ix for ix in tensor.inds if ix in self.inds)
        width = len(sites)
        strides = tuple(1 << (width - 1 - sites.index(ix)) for ix in self.inds)
        masks = [sum(bit for k, bit in enumerate(strides) if mask & (1 << k))
                 for mask in self.coefficients]
        phase = torch.zeros(1 << width, dtype=tensor.data.dtype, device=tensor.data.device)
        phase[masks] = phase.new_tensor(list(self.coefficients.values()))
        # The unnormalized Walsh transform evaluates every parity polynomial
        # value using additions. The input state and its aliases stay intact.
        for k in range(width):
            even, odd = phase.view(-1, 2, 1 << k).unbind(dim=1)
            total = even + odd
            odd.neg_().add_(even)
            even.copy_(total)
            del total
        phase.exp_()
        factor = phase.view(tuple(2 if ix in sites else 1 for ix in tensor.inds))
        if width == len(tensor.inds) and not tensor.data.requires_grad:
            data = factor.mul_(tensor.data)
        else:
            data = tensor.data * factor
        tensor.modify(data=data, left_inds=None)


def affine_phase_batch(entries, columns):
    """Track the bit permutation and pull every weight to the input basis."""
    inds = tuple(dict.fromkeys(ix for _, where, _ in entries for ix in where))
    initial = {ix: (1 << k, 0) for k, ix in enumerate(inds)}
    bits = initial.copy()
    coefficients = defaultdict(complex)
    magnitude_bound = 0.0
    for (_, where, _), (rows, weights) in zip(entries, columns, strict=True):
        mapping = [bits[ix] for ix in where]
        cardinality = len(rows)
        logarithms = np.log(weights)
        magnitude_bound += max(abs(logarithms.real))
        if magnitude_bound > 32:
            return None
        for word in range(cardinality):
            signs = np.array([(-1) ** ((value & word).bit_count()) for value in range(cardinality)])
            coeff = signs @ logarithms / cardinality
            if coeff != 0:
                mask, offset = 0, 0
                for k, (source, shift) in enumerate(mapping):
                    if word & (1 << (len(where) - 1 - k)):
                        mask ^= source
                        offset ^= shift
                coefficients[mask] += (-1) ** offset * coeff
        for j, ix in enumerate(where):
            values = (rows >> (len(where) - 1 - j)) & 1
            mask, offset = 0, int(values[0])
            for k, (source, shift) in enumerate(mapping):
                if values[1 << (len(where) - 1 - k)] != values[0]:
                    mask ^= source
                    offset ^= shift
            bits[ix] = (mask, offset)

    # Every permutation of one or two bits is affine over GF(2).
    if bits != initial:
        return None
    return ExactAffinePhaseBatch(inds, dict(coefficients), tuple(entry[2] for entry in entries))
