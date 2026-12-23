"""Turn candidate Cotengra trees into one sparse boundary sweep."""

from collections import Counter
from math import log2

import cotengra as ctg

from .._internal.validation import normalize_integer
from .frontier import validate_network


class _SweepOrder:
    """Score topology only. No tensor values or exact contraction needed."""

    def __init__(self, inputs, size_dict, max_states):
        self.k = max_states
        self.ports = tuple(map(frozenset, inputs))
        self.dims = {ix: int(d) for ix, d in size_dict.items()}
        self.degree = Counter(ix for ports in self.ports for ix in ports)
        self.incident = {ix: [] for ix in self.degree}
        for i, ports in enumerate(self.ports):
            for ix in ports:
                self.incident[ix].append(i)

    def _change(self, remaining, v):
        # A hyperindex enters at the first site and exits only at the last.
        # Purely local traces never occupy a boundary slot.
        fresh = closed = 1
        for ix in self.ports[v]:
            if self.degree[ix] > 1:
                if remaining[ix] == self.degree[ix]:
                    fresh *= self.dims[ix]
                elif remaining[ix] == 1:
                    closed *= self.dims[ix]
        return fresh, closed

    def _walk(self, order):
        """Grow a connected region, resolving equal costs in tree leaf order."""
        rank = {v: i for i, v in enumerate(order)}
        remaining = self.degree.copy()
        unseen = set(order)
        adjacent = set()

        def priority(v):
            fresh, closed = self._change(remaining, v)
            return log2(fresh) - log2(closed), fresh, rank[v]

        walk = []
        while unseen:
            v = min(adjacent or unseen, key=priority)
            walk.append(v)
            unseen.remove(v)
            adjacent.discard(v)
            for ix in self.ports[v]:
                if remaining[ix] == self.degree[ix]:
                    adjacent.update(u for u in self.incident[ix] if u in unseen)
                remaining[ix] -= 1
        return tuple(walk)

    def _score(self, order):
        remaining = self.degree.copy()
        size = peak = kept = 1
        work = area = peak_work = 0
        for v in order:
            fresh, closed = self._change(remaining, v)
            remaining.subtract(self.ports[v])
            size = size * fresh // closed
            peak = max(size, peak)
            proposals = fresh * kept
            work += proposals
            peak_work = max(peak_work, proposals)
            kept = min(proposals, self.k, size)
            area += log2(size)
        # The peak number of proposals can exceed K even on a narrow cut.
        # Penalize both transient workspace and total expansion work.
        return (log2(peak) + 0.1 * log2(1 + work / (len(order) * self.k))
                + 0.1 * log2(1 + peak_work / self.k) + 0.01 * area / len(order))

    def resolve(self, tree):
        forward = tuple(tree.node_to_input(node) for node in tree.get_leaves_ordered())
        reverse = forward[::-1]
        orders = (forward, reverse, self._walk(forward), self._walk(reverse))
        return min((self._score(order), order) for order in orders)

    def __call__(self, trial):
        # HyperOptimizer also records the usual dense FLOP, write and size fields.
        ctg.scoring.FlopsObjective()(trial)
        return self.resolve(trial["tree"])[0]


def search_order(inputs, size_dict, max_states, optimize, max_repeats):
    """Search over Cotengra trees using only the ordered operand topology."""
    max_repeats = normalize_integer(max_repeats, name="max_repeats")
    if max_repeats < 1:
        raise ValueError("max_repeats must be positive")
    if not inputs:
        raise ValueError("Cannot order an empty tensor network")
    if len(inputs) <= 2:
        return tuple(range(len(inputs)))
    objective = _SweepOrder(inputs, size_dict, max_states)
    if optimize is None:
        # Reconfiguring for dense FLOPs after scoring would discard our objective.
        optimize = ctg.HyperOptimizer(
            methods=["greedy"], minimize=objective, parallel=False, max_repeats=max_repeats,
            optlib="random", reconf_opts=None, slicing_reconf_opts=None,
            simulated_annealing_opts=None, slicing_opts=None, on_trial_error="raise",
        )
    tree = ctg.array_contract_tree(inputs, output=(), size_dict=size_dict, optimize=optimize)
    _, order = objective.resolve(tree)
    return order


def frontier_order(tn, max_states, optimize, max_repeats):
    """Generate singleton patches in tensor-ID space, not leaf-position space."""
    validate_network(tn)
    ids = tuple(tn.tensor_map)
    order = search_order(tuple(t.inds for t in tn.tensors), tn.ind_sizes(),
                         max_states, optimize, max_repeats)
    return tuple(ids[i] for i in order)
