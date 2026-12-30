"""Longitudinal moments from two sweeps of the open blocked MPS."""

from math import sqrt

import autoray as ar
import numpy as np

from ._arrays import indices
from ._blocked_gates import _parities
from ._evolution import _walsh


def _restore_physical_spaces(state, blocks):
    """Keep unoccupied Z2 sectors available on the public MPS physical legs."""
    import symmray as sr

    for i, block in enumerate(blocks):
        tensor = state[i]
        axis = tensor.inds.index(state.site_ind(i))
        legs = list(tensor.data.indices)
        if len(legs[axis].chargemap) == 1:
            # A split can drop a whole physical parity at chi=1 or on an
            # isolated block. Declare its dimension without storing zeros.
            half = 1 << (block.n - 1)
            legs[axis] = sr.BlockIndex({0: half, 1: half}, dual=legs[axis].dual)
            tensor.modify(data=tensor.data.copy_with(indices=tuple(legs)))


def _z_tensors(state, blocks, symmetry):
    """Unpack one site at a time. Only the physical leg changes basis."""
    for i, block in enumerate(blocks):
        left = [state.bond(i - 1, i)] if i else []
        right = [state.bond(i, i + 1)] if i + 1 < state.L else []
        tensor = state[i].transpose(*left, *right, state.site_ind(i))
        data = tensor.data
        if symmetry:
            # Symmray packs equal charges contiguously on each leg. Keep
            # bonds packed and restore just the physical X-word order.
            data = data.to_dense()
            order = np.argsort(_parities(data.shape[-1]), kind="stable")
            data = data[..., indices(data, np.argsort(order))]
        data = ar.astype(data, "complex128")
        size = data.shape[-1]
        ket = _walsh(data, block.n) / sqrt(size)
        yield ket.reshape(data.shape[0] if left else 1, -1, size)


def measure_blocks(state, model):
    """Contract Z and ZZ without forming any full statevector or two-site RDM."""
    if model.symmetry:
        _restore_physical_spaces(state, model.blocks)
    tensors = list(_z_tensors(state, model.blocks, model.symmetry))
    one = ar.do("ones", (1, 1), like=tensors[0])
    right = [one]
    for ket in reversed(tensors):
        # ket[left, right, physical], environments[ket bond, bra bond].
        tmp = ar.do("einsum", "acs,cd->ads", ket, right[-1])
        right.append(ar.do("einsum", "ads,bds->ab", tmp, ar.do("conj", ket)))
    norm = right.pop()[0, 0].real
    if not ar.do("isfinite", norm) or norm <= 0:
        raise FloatingPointError("Blocked MPS has zero or nonfinite norm.")

    # Row zero propagates identity. Each subsequent row has one Z insertion
    # to the left of this block. The diagonal physical marginal also yields
    # every same-block pair, including the unit diagonal.
    left = one[None, :, :]
    z, rows, order = [], [], []
    for ket, block in zip(tensors, model.blocks, strict=True):
        bra = ar.do("conj", ket)
        signs = ar.astype(block.signs, "float64")
        tmp = ar.do("einsum", "kab,acs->kbcs", left, ket)
        rhs = ar.do("einsum", "bds,cd->bcs", bra, right.pop())
        marginals = ar.do("einsum", "kbcs,bcs->ks", tmp, rhs).real / norm
        moments = marginals @ signs
        z.append(moments[0])
        within = (signs.T * marginals[0]) @ signs
        rows.append(ar.do("concatenate", (moments[1:], within), axis=0))
        order.extend(block.positions)
        if right:
            prop = ar.do("einsum", "kbcs,bds->kcd", tmp, bra)
            insert = ar.do("einsum", "bcs,si->ibcs", tmp[0], ar.astype(signs, "complex128"))
            new = ar.do("einsum", "ibcs,bds->icd", insert, bra)
            left = ar.do("concatenate", (prop, new), axis=0)

    result = ar.do("zeros", (len(order), len(order)), like=norm)
    start = 0
    for row in rows:
        stop = start + row.shape[1]
        result[:stop, start:stop] = row
        result[start:stop, :start] = row[:start].T
        start = stop
    perm = indices(result, np.argsort(order))
    return ar.do("concatenate", z)[perm], result[perm][:, perm], norm
