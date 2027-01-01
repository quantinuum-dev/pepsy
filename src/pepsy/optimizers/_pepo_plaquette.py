"""Refine a PEPO split with correlated SU or BP environments."""

import numpy as np
import quimb.tensor as qtn

from ..bp._compression_utils import contract_with_preflight
from ..bp.reduced_update import _OpenCluster
from ..operators._pauli_dmt import _norm
from ._pepo_protected import _FrozenPrecisionError, _frozen_errors


def _squares(network, sites):
    """Include both adjacent squares in one patch, with no repeated endpoints."""
    (x, y), (u, v) = sites
    for sign in (-1, 1):
        dx, dy = sign * (y - v), sign * (u - x)
        p, q = (x + dx, y + dy), (u + dx, v + dy)
        if not (0 <= p[0] < network.Lx and 0 <= p[1] < network.Ly):
            continue
        if all(network[a].bonds(network[b]) for a, b in ((sites[0], p), (p, q), (q, sites[1]))):
            yield p, q


def _patch(network, sites, opts):
    """Grow by edge-adjacent squares, deduplicating sites and return paths."""
    if opts.loop_correction == "full":
        selected = tuple(network.gen_site_coos())
        # Count each complete square once from its lower horizontal edge.
        count = sum(
            p[0] > x
            for x in range(network.Lx - 1)
            for y in range(network.Ly - 1)
            if network[x, y].bonds(network[x, y + 1])
            for p, _ in _squares(network, ((x, y), (x, y + 1)))
        )
        return selected, count
    selected = dict.fromkeys(sites)
    seen = set()
    edges = [sites]
    for _ in range(opts.loop_radius + 1):
        frontier = []
        for a, b in edges:
            for p, q in _squares(network, (a, b)):
                square = frozenset((a, b, p, q))
                if square in seen:
                    continue
                seen.add(square)
                selected.update(dict.fromkeys((p, q)))
                frontier.extend(((a, p), (p, q), (q, b)))
        if not frontier:
            break
        edges = frontier
    return tuple(selected), len(seen)


def _contract(tn, outputs, limit, kind, scope="plaquette"):
    tensor, cost = contract_with_preflight(
        tn,
        output_inds=outputs,
        optimize="greedy",
        cost_check=True,
        max_flops_log10=None,
        max_peak_memory_log2=np.log2(limit),
        on_budget="raise",
        label=f"PEPO {scope} {kind}",
    )
    data = tensor.data
    scale = np.max(np.abs(data))
    if not np.isfinite(scale) or not scale:
        raise FloatingPointError(f"Unresolved {scope} {kind} environment")
    return data / scale, cost["peak_memory_log2"]


def _open_pair(outer):
    # The active physical indices are free names once Q replaces each
    # active tensor. They now label the reduced legs in gate order.
    outputs = tuple(physical for _, _, physical in outer.values())
    replaces = {
        tid: qtn.Tensor(q, inds=(*exterior, physical))
        for tid, (q, exterior, physical) in outer.items()
    }
    return outputs, replaces


def _pair_maps(linear, readout):
    # Tracing is linear. Undo both physical weights on the open pair.
    maps = np.einsum("ij,ap,bq->abipjq", linear, readout, readout)
    return maps.reshape(16, 4 * linear.shape[0], 4 * linear.shape[1])


def _environments(messages, outer, patch, joint, report):
    """Leave both QR legs open. Their joint norm need not be a product."""
    network = messages.weighted
    opts = messages.options
    limit = opts.loop_max_elements
    tids = [next(iter(network.tag_map[network.site_tag(site)])) for site in patch]
    outputs, replaces = _open_pair(outer)
    gauges, norm = None, messages.norm
    if opts.environment == "su":
        # The endpoint cores already contain sqrt(lambda). Let the shared
        # BP cluster code close every cut with diag(lambda) exactly once.
        norm = None
        gauges = {
            ix: messages.spectra.get(ix, np.ones(network.ind_size(ix)))
            for ix in network.inner_inds()
        }
    cluster = _OpenCluster(network, gauges, norm, outputs, replacements=replaces)
    double, cuts = cluster.network(tids)
    report.update(loop_cuts=len(cuts), loop_boundary=opts.environment if cuts else None)
    data, peak = _contract(double, cluster.outputs, limit, "norm", opts.loop_correction)
    # The open cluster returns ket then bra. A Gram matrix acts on the
    # ket, so its rows must be the bra indices, including in complex gauges.
    n = data.shape[0] * data.shape[1]
    gram = data.reshape(n, n).T
    gram = (gram + gram.conj().T) * 0.5
    # Use a scale invariant under rotations of either reduced basis.
    gram /= _norm(gram) / np.sqrt(n)
    if messages.traced is None:
        return gram, None, peak, None
    if joint is not None:
        return gram, joint, peak, report["trace_rank_one_error"]

    tensors = [replaces[t] if t in replaces else messages.traced.tensor_map[t] for t in tids]
    layer = qtn.TensorNetwork(tensors)
    for ix in layer.outer_inds():
        if ix in outputs:
            continue
        (inside,) = (tid for tid in network.ind_map[ix] if tid in tids)
        layer.add_tensor(qtn.Tensor(messages.trace[ix, inside], inds=(ix,)))
    linear, trace_peak = _contract(layer, outputs, limit, "trace", opts.loop_correction)
    # The discarded singular tail is the minimum relative error of any
    # product trace environment in these reduced coordinates.
    spectrum = np.linalg.svd(linear, compute_uv=False)
    product_error = float(_norm(spectrum[1:]) / _norm(spectrum))
    return (
        gram,
        _pair_maps(linear, messages.readout),
        max(peak, trace_peak),
        product_error,
    )


def _apply(gram, x):
    # The metric is the identity on both weighted physical legs. Avoid
    # forming the 16-times-larger matrix acting on all coefficients.
    l, r = x.shape[0] // 4, x.shape[1] // 4
    y = x.reshape(l, 4, r, 4).transpose(0, 2, 1, 3).reshape(l * r, 16)
    return (gram @ y).reshape(l, r, 4, 4).transpose(0, 2, 1, 3).reshape(x.shape)


def _allowed(basis, rows):
    if rows is None:
        return basis
    # Restrict changes to the null space of the retained product borders.
    _, s, vh = np.linalg.svd(rows @ basis, full_matrices=True)
    rank = np.count_nonzero(s > max(basis.shape) * np.finfo(float).eps * _norm(rows))
    return basis @ vh[rank:].conj().T


def _directions(u, v, gradient, maps, delta):
    """Projected descent with a minimum-norm repair of the joint readout."""
    z = -(u.conj().T @ gradient @ v)
    if maps is not None:
        # For a change U Z V† the linear coefficient map acts with U^T
        # and conjugate(V). There are at most 16 independent equations.
        jac = (u.T @ maps @ v.conj()).reshape(len(maps), -1)
        defect = maps.reshape(len(maps), -1) @ delta.ravel()
        # Relative to the original map, a vanishing Jacobian on a tree
        # is roundoff. Never invert it to repair a roundoff-sized defect.
        p, s, vh = np.linalg.svd(jac, full_matrices=False)
        keep = s > np.sqrt(np.finfo(float).eps) * _norm(maps)
        if keep.any():
            rows = vh[keep]
            z -= (rows.conj().T @ (rows @ z.ravel())).reshape(z.shape)
            repair = rows.conj().T @ ((p[:, keep].conj().T @ defect) / s[keep])
            yield u @ (z - repair.reshape(z.shape)) @ v.conj().T
    # A costly or infeasible repair must not force an increase in norm error.
    yield u @ z @ v.conj().T


def _readout(maps, matrix, delta):
    if maps is None:
        return {}
    op = maps.reshape(16, -1)
    target, defect = op @ matrix.ravel(), op @ delta.ravel()
    if abs(target[0]) <= 32 * np.finfo(float).eps * _norm(op[0]) * _norm(matrix):
        raise ValueError("Unresolved trace in joint PEPO environment")
    return dict(
        pair_residual=float(_norm(defect) / _norm(target)),
        trace_error=float(abs(defect[0] / target[0])),
    )


def _proposals(gram, delta, x, k, fl, fr, change_left, selected):
    # Holding one span fixed keeps every trial at rank <= k.
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    u = _allowed(np.eye(x.shape[0]) if change_left else u[:, :k], fl)
    v = _allowed(vh[:k].conj().T if change_left else np.eye(x.shape[1]), fr)
    if not u.size or not v.size:
        return
    gradient = _apply(gram, delta)
    for d in _directions(u, v, gradient, selected, delta):
        slope = np.vdot(d, gradient).real
        if slope >= 0:
            continue
        curvature = np.vdot(d, _apply(gram, d)).real
        if curvature <= 0:
            continue
        # Minimize the quadratic along the trial direction. A unit step
        # attempts the full linear repair. Backtrack for the other guards.
        step = min(1.0, -slope / curvature)
        for _ in range(12):
            yield x + step * d
            step *= 0.5


def refine(messages, sites, outer, matrix, left, right, a, b, s, report, joint=None):
    """Improve the seed in the correlated norm while retaining its rank and guards."""
    opts = messages.options
    patch, count = _patch(messages.weighted, sites, opts)
    report.update(
        loop_correction=opts.loop_correction,
        loop_plaquettes=count,
        loop_sites=len(patch),
        loop_updates=0,
    )
    empty = not count and opts.loop_correction == "plaquette"
    if empty or report["target_rank"] <= report["kept_rank"]:
        report["loop_status"] = "no-plaquette" if empty else "lossless"
        return a, b, s

    gram, maps, peak, product_error = _environments(messages, outer, patch, joint, report)
    if maps is not None:
        report["loop_trace_rank_one_error"] = product_error
    full_left, full_right = left, right
    level = report.get("effective_protection", opts.protection)
    projected = opts.truncation == "projected" or level == "projected-pair"
    protect = level not in (None, "none")
    selected = maps if protect else None
    if level == "trace":
        left, right, selected = left[:1], right[:1], maps[:1]
    fl = left if protect and not projected else None
    fr = right.conj() if protect and right is not None else None

    scale = _norm(matrix)
    m = matrix / scale
    x = (a @ b.T) / scale
    k = len(s)
    norm = np.vdot(m, _apply(gram, m)).real
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Invalid plaquette target norm")

    def cost(delta):
        value = np.vdot(delta, _apply(gram, delta)).real
        if not np.isfinite(value) or value < -1e-12 * norm:
            raise FloatingPointError("Invalid plaquette norm residual")
        return float(np.sqrt(max(0.0, value) / norm))

    slack = 8 * max(m.shape) * np.finfo(float).eps
    growth = opts.max_weighted_norm_ratio
    bound = None
    if opts.protection == "adaptive":
        bound = opts.max_weighted_error_ratio * report["weighted_svd_error"]

    def within_limits(trial):
        return (growth is None or _norm(trial) <= growth + slack) and (
            bound is None or _norm(trial - m) <= bound + slack
        )

    def checked(trial):
        if not within_limits(trial):
            return None
        # Recheck the actual rebalanced factors before replacing the seed.
        p, w, q = np.linalg.svd(trial, full_matrices=False)
        w = w[:k] * scale
        aa, bb = p[:, :k] * np.sqrt(w), q[:k].T * np.sqrt(w)
        trial = (aa @ bb.T) / scale
        diff = trial - m
        if not within_limits(trial):
            return None
        trial_error = cost(diff)
        if trial_error >= error - slack:
            return None
        stats = _readout(maps, m, diff)
        extra = {}
        if joint is not None:
            if not all(np.isfinite(x) and x <= 1e-9 for x in stats.values()):
                return None
            extra.update(protected_residual=stats["pair_residual"], **stats)
        elif protect:
            if stats["trace_error"] > local["trace_error"] + slack:
                return None
            if level != "trace" and stats["pair_residual"] > local["pair_residual"] + slack:
                return None
            try:
                extra = _frozen_errors(m, diff, left, right, left @ m @ right.T, projected)
            except _FrozenPrecisionError:
                return None
        if opts.protection == "adaptive":
            # Even a relaxed product pair remains a diagnostic.
            target = full_left @ m @ full_right.T
            defect = full_left @ diff @ full_right.T
            extra["pair_residual"] = float(_norm(defect) / _norm(target))
            if not protect:
                extra["trace_error"] = float(abs(defect[0, 0] / target[0, 0]))
        extra.update(
            weighted_pair_error=float(_norm(diff)), weighted_norm_ratio=float(_norm(trial))
        )
        return (aa, bb, w), trial, trial_error, stats, extra

    error = cost(x - m)
    local = _readout(maps, m, x - m)
    report.update(
        loop_peak_log2=peak,
        loop_initial_error=error,
        **{f"loop_initial_{key}": value for key, value in local.items()},
    )
    result = a, b, s
    for _ in range(opts.loop_sweeps):
        previous = error
        for change_left in (True, False):
            for trial in _proposals(gram, x - m, x, k, fl, fr, change_left, selected):
                accepted = checked(trial)
                if accepted is not None:
                    result, x, error, local, extra = accepted
                    report.update(extra)
                    report["loop_updates"] += 1
                    break
        if previous == error:
            break

    if report["loop_updates"]:
        report["solver"] += "+" + opts.loop_correction
    report.update(
        loop_status="refined" if report["loop_updates"] else "seed",
        loop_error=error,
        **{f"loop_{key}": value for key, value in local.items()},
    )
    return result
