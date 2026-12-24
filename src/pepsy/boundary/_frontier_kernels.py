"""Sparse delta contractions for a boundary with one shared state index."""

from math import log2, prod

import numpy as np
import quimb.tensor as qtn


def _groups(rows):
    """Return one representative per distinct column, and the inverse gather."""
    n = rows.shape[1]
    if not len(rows):
        return np.array([0]), np.zeros(n, dtype=np.intp)
    # No mixed-radix encoding. The joint dimension can exceed 64 bits.
    order = np.lexsort(rows[::-1])
    keys = rows[:, order]
    starts = np.r_[True, (keys[:, 1:] != keys[:, :-1]).any(axis=0)]
    inverse = np.empty(n, dtype=np.intp)
    inverse[order] = starts.cumsum() - 1
    return order[starts], inverse


def _condition(inds, data, positions, labels, state):
    """Apply the incoming copy tensors by gathering all touched legs together."""
    read = [i for i, ix in enumerate(inds) if ix in positions]
    if not read:
        return inds, data
    free = [i for i, ix in enumerate(inds) if ix not in positions]
    keys = tuple(labels[positions[inds[i]]] for i in read)
    return (state, *(inds[i] for i in free)), data.transpose(*read, *free)[keys]


def _local(tn, arrays, added, before, labels, fresh, marginals, paths):
    """Contract a patch once, keeping the shared conditioning index open."""
    positions = {ix: i for i, ix in enumerate(before)}
    state = "_frontier_state"
    while state in tn.ind_map:
        state += "_"
    tensors = [(tn.tensor_map[tid].inds, arrays[tid]) for tid in added]
    touched = tuple(dict.fromkeys(positions[ix] for inds, _ in tensors
                                  for ix in inds if ix in positions))
    if len(tensors) == 1:
        # A single operand without a local trace only needs a gather/transpose.
        inds, data = _condition(*tensors[0], positions, labels, state)
        out = (state, *fresh) if touched else fresh
        if len(inds) == len(out):
            result = data.transpose(tuple(inds.index(ix) for ix in out))
            count = len(_groups(labels[list(touched)])[0]) if paths is not None else 0
            return result.reshape(labels.shape[1] if touched else 1, -1), count

    # Identical incoming assignments can share the whole interior contraction.
    unique, inverse = _groups(labels[list(touched)])
    sub = labels[:, unique]
    conditioned = [_condition(ix, a, positions, sub, state) for ix, a in tensors]
    local = qtn.TensorNetwork([qtn.Tensor(data, inds=inds) for inds, data in conditioned])
    out = (state, *fresh) if touched else fresh
    result = marginals(local, (out,), None, paths, backend="numpy")[out]
    result = np.asarray(result).reshape(len(unique), -1)
    return (result[inverse] if touched else result), len(unique)


def advance(tn, arrays, added, before, after, labels, weights, marginals, report, *, signed=False):
    """Contract input assignments, then sum all branches with equal outputs."""
    positions = {ix: i for i, ix in enumerate(before)}
    fresh = tuple(ix for ix in after if ix not in positions)
    shape = tuple(tn.ind_size(ix) for ix in fresh)
    carry = [positions[ix] for ix in after if ix in positions]
    paths = [] if report else None
    data, count = _local(tn, arrays, added, before, labels, fresh, marginals, paths)
    if not np.isfinite(data).all():
        raise FloatingPointError("Nonfinite patch contraction, use smaller patches")
    # C[g,y] = sum_a delta[g, carry(a)] w[a] A[a,y]. BP coordinates
    # must interfere before selection. Only nonnegative inputs use log space.
    # y contains only new legs. Never allocate a dense array over old legs.
    with np.errstate(divide="ignore"):
        mass = weights[:, None] * data if signed else weights[:, None] + np.log2(data)
    accumulate = np.add if signed else np.logaddexp2
    if len(carry) == len(before):
        kept = labels[carry]
    elif not carry:
        kept = labels[:0, :1]
        mass = accumulate.reduce(mass, axis=0, keepdims=True)
    else:
        kept = labels[carry]
        reps, inverse = _groups(kept)
        if len(reps) < len(weights):
            merged = np.full((len(reps), mass.shape[1]), 0 if signed else -np.inf, dtype=mass.dtype)
            accumulate.at(merged, inverse, mass)
            mass, kept = merged, kept[:, reps]

    if signed and not np.isfinite(mass).all():
        raise FloatingPointError("Nonfinite BP frontier coefficients")
    group, branch = np.nonzero(mass if signed else np.isfinite(mass))
    outgoing = np.empty((len(after), len(group)), dtype=np.intp)
    carry_rows = [i for i, ix in enumerate(after) if ix in positions]
    if carry_rows:
        outgoing[carry_rows] = kept[:, group]
    if fresh:
        outgoing[[i for i, ix in enumerate(after) if ix not in positions]] = np.unravel_index(branch, shape)
    cost = None
    if report:
        peak = max((int(p.peak_size()) for p in paths), default=data.size)
        cost = (count, sum(int(p.total_flops()) for p in paths), peak, len(weights) * prod(shape))
    return outgoing, mass[group, branch], cost


def future_scores(tn, arrays, pending, frontier, labels, weights, alpha):
    """Evaluate all local continuations as batched diagonal factors."""
    positions = {ix: i for i, ix in enumerate(frontier)}
    near = dict.fromkeys(tid for ix in frontier for tid in tn.ind_map[ix] if tid in pending)
    groups = {}
    scores = weights.copy()
    with np.errstate(divide="ignore"):
        for tid in near:
            inds = tn.tensor_map[tid].inds
            free = tuple(ix for ix in inds if ix not in positions)
            if len(free) > 1:
                continue
            _, data = _condition(inds, arrays[tid], positions, labels, None)
            factor = np.log2(data)
            if not free:
                scores += alpha * factor
            elif free in groups:
                # Factors on the same free leg must multiply before summation.
                groups[free] += factor
            else:
                groups[free] = factor
        for joint in groups.values():
            scores += alpha * np.logaddexp2.reduce(joint, axis=1)
    return scores


def _sample(ordered_scores, k, rng):
    """Systematic sampling, returning row indices and inverse log probabilities."""
    # A common integer unit avoids rounding small positive intervals to zero.
    # Python integers are intentional here, including inside the prefix sums.
    powers = np.floor(ordered_scores).astype(np.int64)
    base = int(powers[-1])
    significands = (np.exp2(ordered_scores - powers) * (1 << 52)).astype(np.int64)
    tickets = np.left_shift(significands.astype(object), powers - base)
    prefix = np.cumsum(tickets, dtype=object)
    total = prefix[-1]
    # Take every head row with inclusion probability one, then draw all
    # remaining rows from the same random offset on an integer lattice.
    slots = np.arange(k, 0, -1, dtype=object)
    remaining = total - prefix[:k] + tickets[:k]
    head = int(np.flatnonzero(tickets[:k] * slots < remaining)[0])
    tail = remaining[head]
    n = k - head
    ends = (prefix[head:] - (total - tail)) * n
    points = rng.randrange(tail) + np.arange(n, dtype=object) * tail
    drawn = head + np.searchsorted(ends, points, side="right")
    threshold = log2(tail) + (base - 52) - log2(n)
    return np.concatenate((np.arange(head), drawn)), threshold - ordered_scores[drawn]


def project(labels, weights, scores, k, rng):
    """Apply a sparse row projector. Reweight the original mass, not the score."""
    live = np.flatnonzero(np.isfinite(scores))
    sampled = 0
    if len(live) <= k:
        chosen = live
    else:
        # Lexicographic ties are independent of the traversal of input rows.
        ranked = live[np.lexsort((*labels[::-1, live], -scores[live]))]
        if rng is None:
            chosen = ranked[:k]
        else:
            rows, correction = _sample(scores[ranked], k, rng)
            chosen = ranked[rows]
            sampled = len(correction)
    output = weights[chosen]
    if sampled:
        output[-sampled:] += correction
    return labels[:, chosen], output, chosen, sampled
