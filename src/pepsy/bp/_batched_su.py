"""Batched reduced simple-update splits on tensor-disjoint bonds."""

from collections import defaultdict
from functools import lru_cache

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


def _normalize_batch(data, exponents, *, unit_norm=False):
    """Remove a positive scale per matrix, including for very large entries."""
    shape = data.shape
    flat = ar.do("reshape", data, (shape[0], -1))
    scale = ar.do("max", ar.do("abs", flat), axis=-1, keepdims=True)
    scale = ar.do("where", scale == 0, 1, scale)
    flat = flat / scale
    log_scale = ar.do("log10", scale)
    if unit_norm:
        norms = ar.do("linalg.norm", flat, axis=-1, keepdims=True)
        norms = ar.do("where", norms == 0, 1, norms)
        flat = flat / norms
        log_scale = log_scale + ar.do("log10", norms)
    exponents.append(ar.do("sum", log_scale))
    return ar.do("reshape", flat, shape)


def _dress(tensors, axis, outer, *, left, scales):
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
        if scales is not None:
            result = _normalize_batch(result, scales, unit_norm=True)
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
        # Relative regularization leaves an all-zero warm start unchanged.
        # Keep spectator dressing invertible even on this unused subspace.
        s = ar.do("where", s == 0, 1, s)
        return s if power == 1 else s**power

    # Only the outer weights are regularized. The shared bond always carries
    # its original weight exactly once so that the split preserves the state.
    outer = {ix: condition(v) for ix, v in gauges.items()}
    exponents, differences = [], []
    scales = exponents if equalize_norms else None
    for color in colors:
        for (ia, ib, *_), edges in _groups(tn, color).items():
            for start in range(0, len(edges), batch_size):
                indices, left, right = zip(*edges[start:start + batch_size], strict=True)
                a, restore_a = _dress(left, ia, outer, left=True, scales=scales)
                b, restore_b = _dress(right, ib, outer, left=False, scales=scales)
                old = _stack_gauges(gauges, indices)
                if old is not None:
                    a = a * old[:, None, :]
                if equalize_norms:
                    # The reduced product can overflow before its SVD even
                    # when both inputs and the final mantissa are finite.
                    a = _normalize_batch(a, scales)
                    b = _normalize_batch(b, scales)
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
    if not exponents:
        return -1.0
    exponent = ar.do("sum", ar.do("stack", exponents))
    if equalize_norms:
        tn.exponent = tn.exponent + exponent
    else:
        tn.multiply_each_(10 ** (exponent / tn.num_tensors))
    return ar.do("max", ar.do("stack", differences))


@lru_cache(maxsize=32)
def _jax_kernel(inds, colors, batch_size, steps, options):
    """Cache only static geometry. Tensor data and warm starts are arguments."""
    import jax
    import jax.numpy as jnp
    from quimb.tensor import Tensor, TensorNetwork

    def sweep(state):
        arrays, weights, exponent = state
        # These temporary wrappers exist only at trace time. Keep the caller's
        # tensor ids, tags and network subclass outside the compiled function.
        tn = TensorNetwork([Tensor(x, inds=ix) for x, ix in zip(arrays, inds, strict=True)])
        tn.exponent = exponent
        updated = weights.copy()
        raw = batched_simple_gauge_sweep(
            tn, updated, colors, batch_size=batch_size, **dict(options),
        )
        return (tn.arrays, updated, tn.exponent), jnp.asarray(raw)

    @jax.jit
    def run(state, tol):
        # Thin QR may propagate a rank reduction across multiple colors or
        # sweeps. A scan carry must have fixed keys, shapes and dtypes.
        prefix = []
        for _ in range(steps):
            updated, raw = sweep(state)
            same = state[1].keys() == updated[1].keys() and all(
                v.shape == updated[1][ix].shape for ix, v in state[1].items()
            )
            state = updated
            prefix.append(jnp.stack((raw, jnp.maximum(raw, 0) if same else jnp.inf)))
            if same:
                break

        def advance(carry, _):
            state, last, count = carry

            def step():
                updated, raw = sweep(state)
                return updated, jnp.stack((raw, jnp.maximum(raw, 0))), count + 1

            carry = jax.lax.cond((tol > 0) & (last[1] <= tol), lambda: carry, step)
            return carry, carry[1]

        history = jnp.stack(prefix)
        count = len(prefix)
        if count < steps:
            (state, _, count), tail = jax.lax.scan(
                advance, (state, prefix[-1], count), None, length=steps - count,
            )
            history = jnp.concatenate((history, tail))
        return state, count, history

    return run


def jax_simple_gauge_sweeps(tn, gauges, colors, batch_size, steps, tol, options):
    """Run direct SU on device and materialize eager diagnostics only once."""
    import jax

    run = _jax_kernel(
        tuple(t.inds for t in tn.tensors), colors, batch_size, steps, tuple(sorted(options.items())),
    )
    (arrays, weights, exponent), count, history = run((tn.arrays, gauges, tn.exponent), tol)
    for t, x in zip(tn.tensors, arrays, strict=True):
        t.modify(data=x)
    gauges.update(weights)
    if options.get("equalize_norms"):
        tn.exponent = exponent
    if isinstance(history, jax.core.Tracer):
        # Traced histories have a fixed length. Only the first count entries
        # represent executed iterations. The tail holds the last residual.
        return count, history[:, 0], history[:, 1]
    count, history = jax.device_get((count, history))
    return int(count), history[:count, 0].tolist(), history[:count, 1].tolist()
