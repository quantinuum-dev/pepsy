"""Pairwise BP coordinates for sparse scalar and PEPS squared-norm sweeps."""

from math import isqrt, prod
from numbers import Real

import numpy as np

from .._internal.validation import normalize_integer
from ..bp._compression_utils import CompressionBudgetError


BLOCK_BASES = {"block_bp": "bp", "block_gram": "gram"}


def bp_frontier_options(options):
    result = dict(norm="1norm", ranking="environment", window=1, alpha=0.8, cost_weight=1.e-7,
                  env_k=options.get("max_states"), tie_order=None)
    if options["basis"] in BLOCK_BASES:
        result["max_block_entries"] = None
    unknown = set(options) - result.keys() - {"basis", "max_states"}
    if unknown:
        raise ValueError(f"Unknown BP frontier_options: {unknown}")
    result.update(options)
    if result["tie_order"] is not None:
        result["tie_order"] = tuple(result["tie_order"])
    if result["basis"] not in ("bp", "gram", "parity", *BLOCK_BASES):
        raise ValueError("basis must be 'bp', 'gram', 'parity', 'block_bp' or 'block_gram'")
    if result["norm"] not in ("1norm", "2norm"):
        raise ValueError("norm must be '1norm' or '2norm'")
    if result["ranking"] not in ("magnitude", "environment"):
        raise ValueError("ranking must be 'magnitude' or 'environment'")
    if "max_states" not in result:
        raise ValueError("frontier_options must specify max_states")
    limits = ["max_states", "env_k", "window"]
    if result.get("max_block_entries") is not None:
        limits.append("max_block_entries")
    for key in limits:
        result[key] = normalize_integer(result[key], name=key)
        if result[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("alpha", "cost_weight"):
        x = result[key]
        if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        result[key] = float(x)
    if result["alpha"] > 1:
        raise ValueError("alpha must be at most one")
    return result


def check_tie_order(order, indices):
    if order is not None and (len(order) != len(indices) or set(order) != indices.keys()):
        raise ValueError("tie_order must list each virtual index of the working network exactly once")


def geometry(tn, options):
    """Validate before any conversion. Order search needs only the virtual graph."""
    from ..bp.gauges import _validate_d1_graph, _validate_d2_graph

    double = options["norm"] == "2norm"
    if double:
        _validate_d2_graph(tn)
        if not tn.outer_inds():
            raise ValueError("2norm needs a ket with dangling physical legs. Use 1norm for a fused norm.")
    else:
        _validate_d1_graph(tn)
    sizes = {ix: tn.ind_size(ix)**(2 if double else 1)
             for ix, tids in tn.ind_map.items() if len(tids) == 2}
    # A block plan orders the fused bonds, which only exist after contraction.
    if options["basis"] not in BLOCK_BASES:
        check_tie_order(options["tie_order"], sizes)
    if options["basis"] == "parity" and any(isqrt(d)**2 != d for d in sizes.values()):
        raise ValueError("parity needs square fused dimensions in ket-bra order")
    inputs = []
    for tensor in tn.tensors:
        a = tensor.data
        if not isinstance(a, (np.ndarray, np.generic)) or a.dtype.kind not in "fc":
            raise TypeError("BP Frontier requires real or complex floating-point NumPy arrays")
        if options["basis"] == "parity" and np.iscomplexobj(a):
            raise TypeError("parity requires a real PEPS norm")
        if len(set(tensor.inds)) != tensor.ndim:
            raise ValueError("BP Frontier does not support repeated indices on a tensor")
        if not np.isfinite(a).all() or not a.size:
            raise ValueError("BP Frontier needs finite nonempty tensors")
        inputs.append(tuple(ix for ix in tensor.inds if ix in sizes))
    return tuple(inputs), sizes


def prepare_network(tn, options, *, blocks=(), copy_data=False):
    """Keep tensor IDs and tags while closing each physical leg on its own site."""
    inputs, sizes = geometry(tn, options)
    limit = options.get("max_block_entries")
    if limit is not None:
        # Count each crossing bond once, using squared dimensions for a ket.
        # Check the whole partition before materializing even the local norms.
        for step, patch in enumerate(blocks):
            entries = prod(int(sizes[ix]) for tid in patch for ix in tn.tensor_map[tid].inds
                           if ix in sizes and not patch.issuperset(tn.ind_map[ix]))
            if entries > limit:
                raise CompressionBudgetError(
                    f"Frontier block {step} needs {entries} dense entries, exceeding max_block_entries={limit}"
                )
    double = options["norm"] == "2norm"
    work = tn.copy(deep=copy_data and not double)
    if double:
        work.exponent *= 2
    for t, virtual in zip(work.tensors, inputs, strict=True):
        a = np.asarray(t.data, dtype=np.result_type(t.data.dtype, float))
        if double:
            axes = [i for i, ix in enumerate(t.inds) if ix not in sizes]
            a = np.tensordot(a, a.conj(), axes=(axes, axes))
            n = len(virtual)
            paired = np.arange(2*n).reshape(2, n).T.ravel()
            a = a.transpose(paired).reshape(tuple(sizes[ix] for ix in virtual))
            if not np.isfinite(a).all():
                raise FloatingPointError("Nonfinite local norm tensor")
        t.modify(data=a, inds=virtual)
    return work


def _messages(tn, messages, bp_options):
    from ..bp.relay import one_norm_bp

    opts = dict(tol=1.e-10, diis=False)
    opts.update(bp_options)
    solve = opts.pop("run_bp", messages is None)
    if not isinstance(solve, (bool, np.bool_)):
        raise TypeError("run_bp must be a boolean")
    if opts.pop("method", "d1bp") != "d1bp" or {"init_messages", "messages"} & opts.keys():
        raise ValueError("BP Frontier uses d1bp and accepts messages via contract(tn, messages=...)")
    if messages is not None:
        expected = {(ix, tid) for ix, tids in tn.ind_map.items() for tid in tids}
        if set(messages) != expected:
            raise ValueError("Supply both incoming D1BP messages per virtual bond")
        for (ix, _), x in messages.items():
            if not isinstance(x, np.ndarray) or x.dtype.kind not in "fc":
                raise TypeError("Supply floating-point NumPy BP messages")
            if x.shape != (tn.ind_size(ix),) or not np.isfinite(x).all():
                raise ValueError("Expected finite D1BP vectors in the working bond dimensions")
        if any(np.iscomplexobj(x) for x in messages.values()) and not any(
                np.iscomplexobj(t.data) for t in tn.tensors):
            raise ValueError("Real networks require real BP messages")
    if not solve:
        if messages is None:
            raise ValueError("run_bp=False requires messages")
        return messages, {}
    if not tn.ind_map:
        return {}, {}
    opts.setdefault("tol_abs", opts["tol"])
    result = one_norm_bp(tn, method="d1bp", init_messages=messages, **opts)
    if not result.converged:
        raise RuntimeError(f"D1BP failed to converge after {result.iterations} iterations "
                           f"(max_mdiff={result.max_mdiff})")
    return result.messages, dict(frontier_bp_iterations=result.iterations,
                                 frontier_bp_max_mdiff=result.max_mdiff)


def _cap(vector):
    # Frozen caps can arrive with arbitrary scales. Avoid over/underflow
    # in the overlap without perturbing already normalized BP messages.
    vector = vector.astype(np.result_type(vector, float), copy=False)
    peak = np.max(abs(vector))
    if not peak or not np.isfinite(peak):
        raise ValueError("Degenerate BP message pair")
    return vector / peak if peak < 1.e-100 or peak > 1.e100 else vector


def _dual(u, v):
    """Return frames F and H with F @ H.T = I, including for complex bonds."""
    if np.isrealobj(u) and np.isrealobj(v) and np.all(u > 0) and np.all(v > 0):
        # Balance the two ends using the square root of the edge belief.
        overlap = u @ v
        if not overlap:
            raise ValueError("Degenerate BP message pair")
        z = np.sqrt(u * v / overlap)
        z[0] += 1.
        q = np.eye(len(z)) - 2 * np.outer(z, z) / (z @ z)
        q[:, 0] *= -1
        with np.errstate(over="ignore", under="ignore"):
            ratio = np.sqrt(u / v)[:, None]
        if not np.isfinite(ratio).all() or not ratio.all():
            raise ValueError("Ill-conditioned positive BP message pair")
        return q * ratio, q / ratio

    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    overlap = u @ v
    if not np.isfinite(overlap) or abs(overlap) < 1.e-12:
        raise ValueError("Degenerate BP message pair")
    if np.isrealobj(overlap) and overlap < 0:
        u, overlap = -u, -overlap
    # Complete the first column in the kernel of v.T. Remove the u.T
    # component of the conjugate columns to construct the opposite dual.
    z = v.conj().copy()
    z[0] += z[0] / abs(z[0]) if z[0] else 1.
    q = (np.eye(len(z)) - 2*np.outer(z, z.conj()) / np.vdot(z, z))[:, 1:]
    u, v = u / np.sqrt(overlap), v / np.sqrt(overlap)
    dual = q.conj() - np.outer(v, u @ q.conj())
    return np.column_stack((u, q)), np.column_stack((v, dual))


def _parity(frame):
    """Separate the real symmetric and antisymmetric ket-bra combinations."""
    d = isqrt(len(frame))
    first = frame[:, 0].reshape(d, d)
    if not np.allclose(first, first.T, atol=1.e-10, rtol=1.e-9):
        raise ValueError("parity needs exchange-symmetric real BP vectors")
    i, j = np.triu_indices(d, 1)
    a, b = d*i + j, d*j + i
    out = frame.copy()
    out[:, a] = (frame[:, a] + frame[:, b]) / np.sqrt(2.)
    out[:, b] = (frame[:, a] - frame[:, b]) / np.sqrt(2.)
    return out


def _transform(tn, frames):
    arrays = {}
    for tid, t in tn.tensor_map.items():
        data = t.data
        for ix in t.inds:
            data = np.tensordot(data, frames[ix, tid], axes=(0, 0))
        arrays[tid] = data
    return arrays


def _excited(tn, arrays, ix, tid):
    data = arrays[tid]
    if not data.flat[0]:
        raise ValueError("Gram rotation requires nonzero local BP vacuum amplitudes")
    rows = np.moveaxis(data, tn.tensor_map[tid].inds.index(ix), 0)
    return rows[1:].reshape(len(rows) - 1, -1) / data.flat[0]


def rotated_arrays(tn, basis, messages, bp_options):
    """Choose all residual rotations simultaneously, leaving digit zero fixed."""
    basis = BLOCK_BASES.get(basis, basis)
    messages, info = _messages(tn, messages, bp_options)
    frames = {}
    for ix, (a, b) in tn.ind_map.items():
        left, right = _dual(_cap(messages[ix, a]), _cap(messages[ix, b]))
        if basis == "parity":
            left, right = _parity(left), _parity(right)
        frames[ix, a], frames[ix, b] = left, right
    arrays = _transform(tn, frames)
    if basis == "gram":
        for ix, (a, b) in tn.ind_map.items():
            if tn.ind_size(ix) == 1:
                continue
            x, y = (_excited(tn, arrays, ix, tid) for tid in (a, b))
            # Site coefficients transform as U.T @ x and U.conj().T @ y.
            # These conjugate rotations preserve the bilinear edge pairing.
            gram = x.conj() @ x.T + y @ y.conj().T
            rotation = np.linalg.eigh(gram)[1][:, ::-1]
            for tid, r in ((a, rotation), (b, rotation.conj())):
                frame = frames[ix, tid]
                # Frozen real caps on complex data can yield complex rotations.
                frames[ix, tid] = np.column_stack((frame[:, 0], frame[:, 1:] @ r))
        arrays = _transform(tn, frames)
    return arrays, info
