"""Original dictionary sweep kept as a small-network numerical reference for tests."""

from collections import defaultdict
from math import exp2, floor, fsum, isfinite, log2
from random import Random

import numpy as np

from pepsy.boundary.frontier import validate_network


def _future_scores(tn, pending, frontier, table, alpha):
    """Score cheap local continuations without contracting the remaining network."""
    position = {ix: i for i, ix in enumerate(frontier)}
    groups = defaultdict(list)
    near = dict.fromkeys(tid for ix in frontier for tid in tn.ind_map[ix] if tid in pending)
    for tid in near:
        tensor = tn.tensor_map[tid]
        unknown = [ix for ix in tensor.inds if ix not in position]
        if len(unknown) > 1:
            continue
        read = tuple(position[ix] for ix in tensor.inds if ix in position)
        # Products must share the same free bit before summing it. Multiplying
        # separate marginal sums would erase correlations between these factors.
        if unknown:
            ix = unknown[0]
            groups[(ix,)].append((read, np.moveaxis(tensor.data, tensor.inds.index(ix), -1)))
        else:
            groups[()].append((read, tensor.data[..., None]))

    scores = table.copy()
    with np.errstate(divide="ignore"):
        for factors in groups.values():
            positions = tuple(dict.fromkeys(i for read, _ in factors for i in read))
            cache = {}
            for label in scores:
                key = tuple(label[i] for i in positions)
                if key not in cache:
                    joint = sum(np.log2(data[tuple(label[i] for i in read)], dtype=float)
                                for read, data in factors)
                    cache[key] = float(np.logaddexp2.reduce(joint))
                scores[label] += alpha * cache[key]
    # A zero local sum proves this label cannot contribute on a nonnegative TN.
    return {x: score for x, score in scores.items() if isfinite(score)}


def _select(table, scores, k, rng):
    """Return the sparse projection and number of randomly selected labels."""
    if len(scores) <= k:
        return {x: table[x] for x in scores}, 0
    ordered = sorted(scores, key=lambda x: (-scores[x], x))
    if rng is None:
        return {x: table[x] for x in ordered[:k]}, 0

    # Represent binary log weights by 53-bit significands with a common
    # exponent. Integer intervals keep tiny positive tails reachable even
    # when dividing by the largest weight would underflow in float64.
    base = floor(scores[ordered[-1]])
    tickets = []
    for x in ordered:
        power = floor(scores[x])
        significand = int(exp2(scores[x] - power) * (1 << 52))
        tickets.append(significand << (power - base))
    total = sum(tickets)
    slots = k
    kept = {}
    for x, weight in zip(ordered, tickets, strict=True):
        if weight * slots < total:
            break
        kept[x] = table[x]
        total -= weight
        slots -= 1

    # Each remaining interval is shorter than one stride. Inclusion probability
    # is slots * score / total. Correct the original mass, never the score.
    threshold = log2(total) + (base - 52) - log2(slots)
    offset = rng.randrange(total)
    end = 0
    for i in range(len(kept), len(ordered)):
        end += tickets[i] * slots
        if offset < end:
            x = ordered[i]
            kept[x] = table[x] + (threshold - scores[x])
            offset += total
    return kept, slots


def _advance(work, before, after, table, marginals):
    """Contract one patch per distinct assignment of its incoming indices."""
    touched = tuple(ix for ix in before if ix in work.ind_map)
    fresh = tuple(ix for ix in after if ix not in before)
    read = tuple(before.index(ix) for ix in touched)
    joint = before + fresh
    emit = tuple(joint.index(ix) for ix in after)
    groups = defaultdict(list)
    for label, weight in table.items():
        groups[tuple(label[i] for i in read)].append((label, weight))

    # A singleton with no internal traces is just a slice. For larger patches
    # Cotengra sums internal indices exactly, using the existing path cache.
    direct = None
    if work.num_tensors == 1:
        tensor = work.tensors[0]
        if len(tensor.inds) == len(touched) + len(fresh):
            direct = tensor.transpose(*touched, *fresh).data
    candidates = {}
    for key, rows in groups.items():
        if direct is not None:
            data = direct[key]
        else:
            local = work.isel(dict(zip(touched, key, strict=True))) if touched else work
            data = marginals(local, (fresh,), None, backend="numpy")[fresh]
        data = np.asarray(data)
        for assignment, value in np.ndenumerate(data):
            if not value:
                continue
            if not isfinite(value):
                raise FloatingPointError("Nonfinite patch contraction, use smaller patches")
            factor = log2(value)
            for label, weight in rows:
                full = label + assignment
                out = tuple(full[j] for j in emit)
                mass = weight + factor
                if out in candidates:
                    other = candidates[out]
                    mass = float(np.logaddexp2(mass, other))
                candidates[out] = mass
    return candidates


def reference_contract(runner, tn):
    """Evaluate the pre-vectorization sweep on the runner's order."""
    steps, _ = runner._sweep_steps(tn, runner._topology(tn), ())
    options = runner.frontier_options
    validate_network(tn)
    dtype = np.result_type(*(t.data.dtype for t in tn.tensors))
    if dtype.kind != "f":
        dtype = np.dtype(float)
    k = options["max_states"]
    rng = Random(options["seed"]) if options["selection"] == "reweighted" else None
    # Add log weights across patches. Normalizing a linear table can lose a
    # small prefix whose continuation later makes it the dominant contribution.
    table = {(): 0.0}
    previous = ()
    pending = set(tn.tensor_map)
    scales = [float(tn.exponent) * log2(10)]
    for added, after in steps:
        if not added:
            continue
        pending.difference_update(added)
        work = tn._select_tids(added, virtual=False)
        # Count the parent exponent only once, even on overlapping patches.
        work.exponent = 0.0
        for tensor in work.tensors:
            data = np.asarray(tensor.data, dtype=np.float64)
            if len(added) > 1:
                # Normalize dense patch operands only when doing so preserves
                # their positive entries. A singleton goes directly to log space.
                scale = float(np.max(data, initial=0.0))
                if scale and (scale <= 1 or np.min(data, where=data > 0, initial=np.inf)
                              >= scale * np.finfo(float).tiny):
                    scales.append(log2(scale))
                    data = data / scale
            tensor.modify(data=data)

        candidates = _advance(work, previous, after, table, runner._marginals)
        selected = candidates
        if len(candidates) > k:
            scores = candidates
            if options["lookahead"]:
                scores = _future_scores(tn, pending, after, candidates, options["lookahead"])
            selected, _ = _select(candidates, scores, k, rng)
        if not selected:
            # An extinct stochastic realization contributes zero to the mean.
            return dtype.type(0)
        table = selected
        previous = after
    scales.append(table[()])
    return dtype.type(exp2(fsum(scales)))
