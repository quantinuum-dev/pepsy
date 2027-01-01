"""Single-layer trace environments and rank-capped active-pair preservation."""

import numpy as np
import quimb.tensor as qtn

from ..operators._pauli_dmt import _norm
from ..operators.pauli_mpo import _truncate_rank
from ._pepo_plaquette import _contract, _open_pair, _pair_maps, _readout
from .sweep.environments import QuimbMpsBoundaryStore


def _strip(messages, sites, replaces, report):
    """Absorb both exteriors up to the row or column containing the gate."""
    tn = messages.traced
    axis = 0 if sites[0][0] == sites[1][0] else 1
    cut = sites[0][axis]
    size = (tn.Lx, tn.Ly)[axis]
    name = "xy"[axis]
    chi = messages.options.boundary_chi
    tensors = []
    hits = 0
    for side, start, direction, end in ((-1, 0, "left", "min"), (1, size - 1, "right", "max")):
        if start == cut:
            continue
        key = axis, cut, side
        if key in messages.boundaries:
            hits += 1
        else:
            # Arbitrary gate order rules out assuming a complete half sweep.
            # Keep only the side maps for planes still unchanged in this run.
            store = QuimbMpsBoundaryStore(chi=chi, layer_tags=None, cutoff=0.0)
            for plane in range(start, cut, -side):
                store.advance_sweep(tn, plane, axis=name, update_side=direction)
                messages.boundaries[axis, plane - side, side] = store.envs[name + end, plane - side]
        tensors.extend(messages.boundaries[key])
    report.update(boundary_chi=chi, boundary_axis=name, boundary_hits=hits)
    for site in tn.gen_site_coos():
        if site[axis] == cut:
            (tid,) = tn.tag_map[tn.site_tag(site)]
            tensors.append(replaces.get(tid, tn.tensor_map[tid]))
    return qtn.TensorNetwork(tensors)


def _trace_map(messages, sites, outer, report):
    outputs, replaces = _open_pair(outer)
    opts = messages.options
    if opts.trace_environment == "boundary-mps":
        layer = _strip(messages, sites, replaces, report)
    else:
        layer = qtn.TensorNetwork(
            [replaces.get(tid, t) for tid, t in messages.traced.tensor_map.items()]
        )
    if set(layer.outer_inds()) != set(outputs):
        raise ValueError("Single-layer PEPO boundary did not close the exterior")
    linear, peak = _contract(
        layer, outputs, opts.loop_max_elements, "trace", opts.trace_environment
    )
    report["trace_peak_log2"] = peak
    return linear


def _pair(linear, matrix):
    # The two physical changes of basis are invertible. Solve the equality
    # here before undoing the weights, then check its physical residual.
    l, r = linear.shape
    return np.einsum("ij,ipjq->pq", linear, matrix.reshape(l, 4, r, 4))


def _repair(linear, target, seed, fixed):
    """Minimum Frobenius change at a fixed orthonormal right span."""
    l, r = linear.shape
    k = fixed.shape[1]
    # Only four equations per physical row. The trace map is linear even
    # when the PEPO cores have a complex, nonunitary virtual gauge.
    op = np.einsum("ij,jqt->qit", linear, fixed.reshape(r, 4, k)).reshape(4, l * k)
    defect = target - _pair(linear, seed)
    change = np.linalg.lstsq(op, defect.T, rcond=None)[0]
    change = change.reshape(l, k, 4).transpose(0, 2, 1).reshape(4 * l, k)
    return seed + change @ fixed.T


def _construct(svd, target, k, rank):
    """Realize up to k independent physical terms in each exterior mode."""
    u, s, vh = svd
    p, w, qh = np.linalg.svd(target, full_matrices=False)
    a = np.zeros((len(u), 4, k), dtype=target.dtype)
    b = np.zeros((vh.shape[1], 4, k), dtype=target.dtype)
    # Distinct exterior singular vectors vanish against each other under
    # T, so their contributions can share the same virtual channel.
    for n in range(min(len(w), k * rank)):
        h, channel = divmod(n, k)
        weight = np.sqrt(w[n] / s[h])
        a[:, :, channel] += weight * np.outer(u[:, h].conj(), p[:, n])
        b[:, :, channel] += weight * np.outer(vh[h].conj(), qh[n])
    return a.reshape(-1, k) @ b.reshape(-1, k).T


def joint_split(messages, sites, outer, matrix, cap, cutoff, cutoff_mode, exact_only):
    """Constrain all 16 coefficients, without freezing either product border."""
    opts = messages.options
    scale = _norm(matrix)
    if not scale or not np.isfinite(scale):
        raise ValueError("Unresolved target for joint PEPO protection")
    m = matrix / scale
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    eps = max(m.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(s > eps * s[0]))
    if exact_only and rank > cap:
        raise ValueError("pauli_weight is too small for reliable truncation")
    report = dict(
        target_rank=rank, protected_rank_cost=None, residual_rank_budget=None, border_residual=None
    )
    linear = _trace_map(messages, sites, outer, report)
    maps = _pair_maps(linear, messages.readout)
    svd = np.linalg.svd(linear, full_matrices=False)
    spectrum = svd[1]
    modes = int(np.count_nonzero(spectrum > max(linear.shape) * np.finfo(float).eps * spectrum[0]))
    target = _pair(linear, m)
    pair_rank = int(np.linalg.matrix_rank(target))
    k = rank
    if rank > cap:
        keep = _truncate_rank(s * scale, cutoff=cutoff, cutoff_mode=cutoff_mode, max_bond=cap)
        # A single bond direction can contribute one outer product for
        # each resolved exterior mode, even in a complex virtual gauge.
        needed = (pair_rank + modes - 1) // modes
        k = min(cap, max(keep, needed))
    report.update(
        kept_rank=k,
        trace_map_rank=modes,
        trace_rank_one_error=float(_norm(spectrum[1:]) / _norm(spectrum)),
    )
    seed = (u[:, :k] * s[:k]) @ vh[:k]
    limit = opts.max_weighted_norm_ratio
    best = None
    rejected_ratio = None

    def consider(x, solver):
        nonlocal best, rejected_ratio
        p, w, qh = np.linalg.svd(x, full_matrices=False)
        w = w[:k] * scale
        a, b = p[:, :k] * np.sqrt(w), qh[:k].T * np.sqrt(w)
        actual = (a @ b.T) / scale
        diff = actual - m
        stats = _readout(maps, m, diff)
        if not all(np.isfinite(v) and v <= 1e-9 for v in stats.values()):
            return
        ratio = float(_norm(actual))
        if limit is not None and ratio > limit * (1 + 8 * eps):
            rejected_ratio = min(rejected_ratio or ratio, ratio)
            return
        error = float(_norm(diff))
        if best is None or error < report["weighted_pair_error"]:
            report.update(
                solver=solver,
                weighted_pair_error=error,
                weighted_norm_ratio=ratio,
                protected_residual=stats["pair_residual"],
                **stats,
            )
            best = a, b, w

    if rank <= cap:
        consider(seed, "unweighted-exact" if exact_only else "exact")
    else:
        consider(_repair(linear, target, seed, vh[:k].T), "joint-left")
        consider(_repair(linear.T, target.T, seed.T, u[:, :k]).T, "joint-right")
        if best is None or k < 4:
            consider(_construct(svd, target, k, modes), "joint-construct")
    if best is None:
        if rejected_ratio is not None:
            raise FloatingPointError(
                f"Joint PEPO weighted norm ratio {rejected_ratio:.8g} exceeds max_weighted_norm_ratio={limit}"
            )
        if pair_rank > k * modes:
            raise ValueError(
                f"Joint PEPO pair rank {pair_rank} exceeds chi * trace map rank = {k * modes}"
            )
        raise FloatingPointError("Joint PEPO split lost pair or trace precision")
    return (*best, report, maps)
