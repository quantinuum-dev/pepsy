"""Signed K-state sweeps with reverse environments and bounded patch reordering."""

from dataclasses import dataclass
from math import fsum, log10, prod

import numpy as np

from ._frontier_basis import rotated_arrays
from ._frontier_kernels import _groups, advance
from .frontier import FrontierStats, FrontierTrial


@dataclass(frozen=True)
class _Table:
    legs: tuple
    labels: np.ndarray
    weights: np.ndarray
    approximate: bool = False


def _environment(left, right):
    """Match full assignments on dual cuts. Missing pruned rows have unknown weight."""
    if left.legs != right.legs:
        raise ValueError("BP suffix and prefix must meet on the same cut")
    if not len(right.weights):
        return np.ones(len(left.weights))
    keys, inverse = _groups(np.concatenate((left.labels, right.labels), axis=1))
    mag = abs(right.weights)
    values = np.full(len(keys), mag.min() if right.approximate else 0.)
    n = len(left.weights)
    values[inverse[n:]] = mag
    return values[inverse[:n]] / mag.max()


def _project(table, k, right=None, power=0.):
    """Keep the vacuum if present. Scores never replace the signed coefficients."""
    mag = abs(table.weights)
    if not len(mag):
        return table, 1., 0., 0.
    relative = mag / mag.max()
    loss, fraction = 0., 1.
    labels, weights = table.labels, table.weights
    pruned = len(mag) > k
    if pruned:
        env = _environment(table, right) if right is not None else 1.
        scores = mag * env**power if power else mag.copy()
        scores[~labels.any(axis=0)] = np.inf
        keep = np.lexsort((*labels[::-1], -scores))[:k]
        # Sum the discarded tail directly to resolve small differences in loss.
        mass = relative * env
        if not mass.any():
            mass = relative.copy()
        total = mass.sum()
        mass[keep] = 0.
        loss = float(mass.sum() / total)
        fraction = float(relative[keep].sum() / relative.sum())
        labels, weights = labels[:, keep], weights[keep]
    # Normalize by a positive real scale, including when the vacuum cancels.
    scale = float(abs(weights).max())
    kept = _Table(table.legs, labels, weights / scale, table.approximate or pruned)
    return kept, scale, loss, fraction


def _choices(ports, legs, pending, width):
    """Moving one patch earlier must keep every intervening cut within the width."""
    yield pending[0]
    for j, step in enumerate(pending[1:], 1):
        if ports[step].isdisjoint(legs):
            continue
        cut = set(legs) ^ ports[step]
        for earlier in pending[:j]:
            if len(cut) > width:
                break
            cut.symmetric_difference_update(ports[earlier])
        else:
            yield step


def contract_bp_frontier(tn, steps, options, marginals, bp_options, messages, *, return_report):
    """Replay a fixed patch ownership partition, optionally moving entire blocks."""
    arrays, info = rotated_arrays(tn, options["basis"], messages, bp_options)
    k, window = options["max_states"], options["window"]
    power = options["alpha"] if options["ranking"] == "environment" else 0.
    rank = {ix: i for i, ix in enumerate(options["tie_order"] or tn.ind_map)}
    order = tuple(i for i, (added, _) in enumerate(steps) if added)
    width = max(len(steps[i][1]) for i in order)
    ports, before = {}, ()
    for i in order:
        after = steps[i][1]
        ports[i] = set(before).symmetric_difference(after)
        before = after

    empty = _Table((), np.empty((0, 1), dtype=np.intp), np.ones(1))

    def absorb(table, i, record=False):
        after = tuple(sorted(ports[i].symmetric_difference(table.legs), key=rank.__getitem__))
        if not len(table.weights):
            return _Table(after, np.empty((len(after), 0), dtype=np.intp),
                          table.weights, table.approximate), (0, 0, 0, 0)
        labels, weights, cost = advance(
            tn, arrays, steps[i][0], table.legs, after, table.labels, table.weights,
            marginals, record, signed=True,
        )
        if cost is None:
            branches = len(table.weights) * prod(tn.ind_size(ix) for ix in after if ix not in table.legs)
            cost = (0, 0, 0, branches)
        return _Table(after, labels, weights, table.approximate), cost

    reverse_branches = 0

    def extend_right(table, i):
        nonlocal reverse_branches
        expanded, cost = absorb(table, i)
        reverse_branches += cost[-1]
        return _project(expanded, options["env_k"])[0]

    # Each suffix uses the original order. Only the pending window differs
    # between a trial and the untouched tail, even after repeated moves.
    n = len(order)
    suffix = [None] * n + [empty]
    guided = power > 0 or window > 1
    if guided:
        for j in range(n - 1, 0, -1):
            suffix[j] = extend_right(suffix[j + 1], order[j])

    def continuation(step, pending, end):
        others = [i for i in pending if i != step]
        while others and others[-1] == order[end - 1]:
            others.pop()
            end -= 1
        right = suffix[end]
        for other in reversed(others):
            right = extend_right(right, other)
        return right

    left, scales, stats = empty, [float(tn.exponent)], []
    pending = list(order[:window])
    for j in range(n):
        end = min(j + window, n)
        trials = []
        for i in _choices(ports, left.legs, pending, width):
            candidate, cost = absorb(left, i, return_report)
            count = len(candidate.weights)
            right = continuation(i, pending, end) if guided and count > k else None
            kept, scale, loss, fraction = _project(candidate, k, right, power)
            trials.append((i, kept, cost, count, scale, loss, fraction))
        peak = max(trial[2][-1] for trial in trials)
        scored = []
        for i, kept, cost, count, scale, loss, fraction in trials:
            objective = loss + options["cost_weight"] * (cost[-1] / peak)
            detail = FrontierTrial(i, len(kept.legs), cost[-1], count, len(kept.weights), loss, objective)
            scored.append((detail, kept, cost, scale, fraction))
        # Stable ties prefer the supplied schedule.
        scored.sort(key=lambda item: item[0].objective)
        winner, left, cost, scale, fraction = scored[0]
        if return_report:
            detail = FrontierStats(winner.step, winner.width, winner.branches, winner.candidates,
                                   winner.retained, 0, fraction, tuple(item[0] for item in scored))
            stats.append((winner.step, *cost[:3], detail))
        if not len(left.weights):
            break
        scales.append(log10(scale))
        pending.remove(winner.step)
        if end < n:
            pending.append(order[end])
    info["frontier_reverse_branches"] = reverse_branches
    value = left.weights[0] * 10.**fsum(scales) if len(left.weights) else 0.
    return value, stats, info
