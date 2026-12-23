"""Batched reduced simple-update splits on tensor-disjoint bonds."""

from collections import defaultdict

import autoray as ar


def _stack_gauges(gauges, indices):
    """Missing weights are identities, including on the first sweep."""
    vectors = [gauges.get(ix) for ix in indices]
    sample = next((v for v in vectors if v is not None), None)
    if sample is None:
        return None
    if any(v is None for v in vectors):
        one = ar.do("ones_like", sample)
        vectors = [one if v is None else v for v in vectors]
    return ar.do("stack", vectors)


def _dress(tensors, axis, outer, *, left):
    """Insert spectator gauges and expose the active bond as a matrix axis."""
    data = ar.do("stack", [t.data for t in tensors])
    factors = []
    for i in range(tensors[0].ndim):
        if i == axis:
            continue
        values = _stack_gauges(outer, (t.inds[i] for t in tensors))
        if values is not None:
            shape = [len(tensors)] + [1] * tensors[0].ndim
            shape[i + 1] = values.shape[1]
            factor = ar.do("reshape", values, tuple(shape))
            data = data * factor
            factors.append(factor)
    bond_axis = -1 if left else 1
    data = ar.do("moveaxis", data, axis + 1, bond_axis)
    moved_shape = data.shape
    d = moved_shape[bond_axis]
    matrix = ar.do("reshape", data, (len(tensors), -1, d) if left else (len(tensors), d, -1))

    def restore(matrix):
        # Thin QR can shrink the bond at a leaf or on an irregular graph.
        shape = list(moved_shape)
        shape[bond_axis] = matrix.shape[bond_axis]
        result = ar.do("moveaxis", ar.do("reshape", matrix, tuple(shape)), bond_axis, axis + 1)
        for factor in factors:
            result = result / factor
        for tensor, array in zip(tensors, result, strict=True):
            tensor.modify(data=array)

    return matrix, restore


def _groups(tn, color):
    # Group at the start of each color since a previous split can change sizes.
    groups = defaultdict(list)
    for ix in color:
        a, b = (tn.tensor_map[tid] for tid in tn.ind_map[ix])
        key = (a.inds.index(ix), b.inds.index(ix), a.shape, b.shape, a.dtype, b.dtype)
        groups[key].append((ix, a, b))
    return groups


def batched_simple_gauge_sweep(tn, gauges, colors, *, batch_size, smudge=1e-12,
                               power=1.0, equalize_norms=False):
    """Apply one color at a time with batched QR, LQ and untruncated SVD."""
    from quimb.tensor.decomp import array_split

    def condition(s):
        if smudge:
            s = s + smudge * ar.do("max", s, axis=-1, keepdims=True)
        else:
            # A zero spectator weight has no effect on the represented
            # network. Use an invertible factor on this unused subspace.
            s = ar.do("where", s == 0, 1, s)
        return s if power == 1 else s**power

    # Only the outer weights are regularized. The shared bond always carries
    # its original weight exactly once so that the split preserves the state.
    outer = {ix: condition(v) for ix, v in gauges.items()}
    exponents, differences = [], []
    for color in colors:
        for (ia, ib, *_), edges in _groups(tn, color).items():
            for start in range(0, len(edges), batch_size):
                indices, left, right = zip(*edges[start:start + batch_size], strict=True)
                a, restore_a = _dress(left, ia, outer, left=True)
                b, restore_b = _dress(right, ib, outer, left=False)
                old = _stack_gauges(gauges, indices)
                if old is not None:
                    a = a * old[:, None, :]
                q, _, r = array_split(a, method="qr", absorb="right")
                l, _, p = array_split(b, method="qr", absorb="left")
                u, s, vh = array_split(r @ l, method="svd", absorb=None, cutoff=0.0)
                # Normalize per pair without squaring large singular values.
                # For a zero pair keep a finite gauge and put zero in the core.
                peak = s[:, :1]
                zero = peak == 0
                peak = ar.do("where", zero, 1, peak)
                s = ar.do("where", zero, 1, s / peak)
                norms = ar.do("linalg.norm", s, axis=-1, keepdims=True)
                s = s / norms
                log_scale = ar.do("log10", peak) + ar.do("log10", norms)
                exponents.append(ar.do("sum", ar.do("where", zero, 0, log_scale)))
                restore_a(q @ ar.do("where", zero[:, :, None], 0, u))
                restore_b(vh @ p)
                if old is None or old.shape != s.shape:
                    old = 1.0
                differences.append(ar.do("max", ar.do("linalg.norm", s - old, axis=-1)))
                gauges.update(zip(indices, s, strict=True))
                outer.update(zip(indices, condition(s), strict=True))
        if equalize_norms:
            for ix in color:
                for tid in tn.ind_map[ix]:
                    tn.strip_exponent(tid, check_zero=True)

    if not exponents:
        return -1.0
    exponent = ar.do("sum", ar.do("stack", exponents))
    if equalize_norms:
        tn.exponent += float(ar.do("to_numpy", exponent))
    else:
        tn.multiply_each_(10 ** (exponent / tn.num_tensors))
    return float(ar.do("to_numpy", ar.do("max", ar.do("stack", differences))))
