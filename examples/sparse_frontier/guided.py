"""Two-sided BP-basis pruning and bounded search over single-site sweeps."""
from dataclasses import dataclass
from math import fsum, log10
from numbers import Real

import numpy as np
from bp_basis import gauges, solve
from k_chi import merge_strings, select_strings
from sparse_paths import _check, _cut_sorter, _positive, _site_array


@dataclass(frozen=True)
class Trial:
    tid: int
    width: int
    branches: int
    candidates: int
    retained: int
    loss: float
    objective: float


@dataclass(frozen=True)
class _Table:
    legs: tuple
    keys: np.ndarray
    weights: np.ndarray
    approximate: bool = False


def _absorb(table, inds, data, sort, d):
    """Route only the stored labels, even if a trial touches distant digits."""
    old = tuple(ix for ix in table.legs if ix in inds)
    after = tuple(sort(set(table.legs).symmetric_difference(inds)))
    if d**len(after) > np.iinfo(np.int64).max:
        raise ValueError("Packed BP assignments require int64 labels")
    new = tuple(ix for ix in after if ix in inds)
    block = data.transpose([inds.index(ix) for ix in old + new]).reshape(-1, d**len(new))
    place = {ix: d**j for j, ix in enumerate(reversed(after))}
    rows = np.zeros_like(table.keys)
    kept = np.zeros_like(table.keys)
    for j, ix in enumerate(table.legs):
        digit = table.keys // d**(len(table.legs) - 1 - j) % d
        if ix in place:
            kept += digit * place[ix]
        else:
            rows = d * rows + digit
    cols = np.arange(block.shape[1])
    fresh = np.zeros_like(cols)
    for j, ix in enumerate(reversed(new)):
        fresh += (cols // d**j % d) * place[ix]
    labels, weights = merge_strings(kept[:, None] + fresh, table.weights[:, None] * block[rows])
    if not np.all(np.isfinite(weights)):
        raise FloatingPointError("Nonfinite BP coefficients")
    return _Table(after, labels, weights, table.approximate), len(rows) * len(cols)


def _keep(table, scores, k):
    ids, scale = select_strings(table.weights, scores, k)
    pruned = np.count_nonzero(table.weights) > k
    weights = table.weights[ids] / scale
    if not np.all(np.isfinite(weights)):
        raise FloatingPointError("Nonfinite BP weights after vacuum normalization")
    return _Table(table.legs, table.keys[ids], weights, table.approximate or pruned), ids, scale


def _environment(table, right):
    """Magnitude of the correlated continuation on the *same* cut labels."""
    if table.legs != right.legs:
        raise ValueError("Suffix and prefix must meet on the same ordered cut")
    # Both frames are dual. Pair equal digits directly, without conjugating
    # the coefficients or contracting independent BP caps on excited legs.
    result = np.zeros(len(table.keys))
    pos = np.searchsorted(table.keys, right.keys)
    valid = np.flatnonzero(pos < len(table.keys))
    valid = valid[table.keys[pos[valid]] == right.keys[valid]]
    mag = abs(right.weights)
    if right.approximate:
        # Absence from a pruned suffix does not certify zero. Assign missing
        # labels the smallest retained magnitude, so K_right=1 is neutral.
        result.fill(mag.min())
    result[pos[valid]] = mag[valid]
    return result / mag.max()


def _project(table, right, k, alpha):
    """Use the environment for ranking only. Preserve signed prefix weights."""
    mag = abs(table.weights)
    env = _environment(table, right)
    scores = mag * env**alpha if alpha else mag
    kept, ids, scale = _keep(table, scores, k)
    mass = (mag / mag.max()) * env
    if not mass.any():
        mass = mag / mag.max()
    total = mass.sum()
    # Directly sum the tail, since 1 - retained/total loses small differences.
    mass[ids] = 0.
    return kept, scale, float(mass.sum() / total)


def _choices(tn, legs, pending, width):
    """Moving one site to the front must leave a feasible completion.

    Only cuts before that site's old position can change. Testing them all
    keeps the original peak width attainable even after repeated reordering.
    """
    yield pending[0]
    for j, tid in enumerate(pending[1:], 1):
        inds = tn.tensor_map[tid].inds
        if set(legs).isdisjoint(inds):
            continue
        cut = set(legs).symmetric_difference(inds)
        for earlier in pending[:j]:
            if len(cut) > width:
                break
            cut.symmetric_difference_update(tn.tensor_map[earlier].inds)
        else:
            yield tid


def guided_strings(tn, plan, messages=None, *, ranking="environment", window=1,
                   env_k=None, alpha=0.8, cost_weight=1.e-7):
    """Contract a BP + K plan with a reverse guide and optional order search.

    Supply converged D1BP messages for this input or let the example solve.
    A window of one replays the plan. Larger windows try adjacent candidates
    among the next pending sites. Return the scalar and one tuple of trials
    per step, with the winner first. The first site is always the plan seed.
    """
    window = _positive(window, "window")
    env_k = plan.k if env_k is None else _positive(env_k, "env_k")
    if ranking not in ("magnitude", "environment"):
        raise ValueError("Choose magnitude or environment ranking")
    for name, value in (("alpha", alpha), ("cost_weight", cost_weight)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite nonnegative number")
    if alpha > 1:
        raise ValueError("alpha must be at most one")
    if _check(tn) != plan.d or plan._signature(tn) != plan.topology:
        raise ValueError("The ordered operand topology changed")
    if messages is None:
        messages = solve(tn).messages
    frames = gauges(tn, messages)
    sites = {i: _site_array(tn, i, frames) for i in plan.order}
    spatial = _cut_sorter(tn, plan.axis)
    rank = {ix: i for i, ix in enumerate(tn.ind_map)}
    empty = _Table((), np.array([0]), np.ones(1))

    def sort(cut):
        # Break midpoint ties (e.g. parallel bonds) the same way in both sweeps.
        return spatial(sorted(cut, key=rank.__getitem__))

    def absorb(table, tid):
        return _absorb(table, tn.tensor_map[tid].inds, sites[tid], sort, plan.d)

    def extend_right(table, tid):
        expanded, _ = absorb(table, tid)
        return _keep(expanded, abs(expanded.weights), env_k)[0]

    # suffix[j] contains exactly the sites order[j:] even as the forward
    # sweep changes order inside its window. Its overall scale cancels.
    n = len(plan.order)
    width = max(m.before for m in plan.layout)
    suffix = [None] * n + [empty]
    for j in range(n - 1, 0, -1):
        suffix[j] = extend_right(suffix[j + 1], plan.order[j])

    def continuation(tid, pending, end):
        # Reuse the longest untouched suffix. Only sites delayed within the
        # current window need to be absorbed again for this particular trial.
        others = [i for i in pending if i != tid]
        while others and others[-1] == plan.order[end - 1]:
            others.pop()
            end -= 1
        right = suffix[end]
        for other in reversed(others):
            right = extend_right(right, other)
        return right

    left, scales, trace = empty, [float(tn.exponent)], []
    pending = list(plan.order[:window])
    for step in range(n):
        end = min(step + window, n)
        trials = []
        for tid in _choices(tn, left.legs, pending, width):
            candidate, branches = absorb(left, tid)
            if np.count_nonzero(candidate.weights) <= plan.k:
                kept, _, scale = _keep(candidate, abs(candidate.weights), plan.k)
                loss = 0.
            else:
                right = continuation(tid, pending, end)
                power = alpha if ranking == "environment" else 0.
                kept, scale, loss = _project(candidate, right, plan.k, power)
            trials.append((tid, kept, scale, branches, len(candidate.keys), loss))
        peak = max(t[3] for t in trials)
        scored = []
        for tid, kept, scale, branches, count, loss in trials:
            objective = loss + cost_weight * (branches / peak)
            stats = Trial(tid, len(kept.legs), branches, count, len(kept.keys), loss, objective)
            scored.append((stats, kept, scale))
        # Stable ties follow the supplied Cotengra or user order.
        scored.sort(key=lambda item: item[0].objective)
        winner, left, scale = scored[0]
        trace.append(tuple(item[0] for item in scored))
        scales.append(log10(scale))
        pending.remove(winner.tid)
        if end < n:
            pending.append(plan.order[end])
    return left.weights[0].item() * 10.**fsum(scales), tuple(trace)
