"""Ordered patch contractions and correlated boundaries for tensor networks."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
from threading import RLock

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer
from ..backends.config import _ensure_dense_backend_dispatch
from ..bp._compression_utils import ContractionPlanCache
from ..bp.cluster import ScalarClusterCache, loop_cluster_expand


def _frontier_plan(tn, patches, output_inds):
    """Plan unique absorption and the surviving indices at each step."""
    seen = set()
    steps = []
    positions = {tid: position for position, tid in enumerate(tn.tensor_map)}
    index_order = {ix: position for position, ix in enumerate(tn.ind_map)}
    remaining = {ix: len(tids) for ix, tids in tn.ind_map.items()}
    output_set = set(output_inds)
    active = set()
    if len(output_inds) != len(output_set) or output_set - index_order.keys():
        raise ValueError("output_inds must be distinct indices of the network")
    for patch in patches:
        if patch - positions.keys():
            raise ValueError("A patch contains unknown tensor ids")
        added = tuple(sorted(patch - seen, key=positions.__getitem__))
        if not added:
            steps.append(((), ()))
            continue
        seen.update(added)
        for tid in added:
            for ix in set(tn.tensor_map[tid].inds):
                remaining[ix] -= 1
                if remaining[ix] or ix in output_set:
                    active.add(ix)
                else:
                    active.discard(ix)
        frontier = tuple(sorted(active, key=index_order.__getitem__))
        steps.append((added, frontier))
    if seen != positions.keys() or not positions:
        raise ValueError("An ordered patch sweep must cover a nonempty tensor network")
    # Honour the caller's output order at the final absorption, including if
    # subsequent patch entries are wholly contained in earlier patches.
    last = max(i for i, (added, _) in enumerate(steps) if added)
    steps[last] = (steps[last][0], output_inds)
    return tuple(steps), last


def _entropy(values):
    positive = values[values > 0]
    return float(-np.sum(positive * np.log(positive)))


def _pair_cmi(data):
    """Conditional MI between the first and last axes given the middle axes."""
    values = np.asarray(ar.do("to_numpy", data))
    mass = values.sum()
    if mass == 0:
        return 0.0
    p = values / mass
    return max(0.0, _entropy(p.sum(axis=0)) + _entropy(p.sum(axis=-1))
               - _entropy(p.sum(axis=(0, p.ndim - 1))) - _entropy(p))


def _divide(values, denominator, *, fallback=0):
    positive = denominator > 0
    return ar.do("where", positive,
                 values / ar.do("where", positive, denominator, 1), fallback)


class PatchContract:
    """Reuse a patch schedule, connectivity and contraction paths.

    ``patches`` is an ordered iterable of sets of tensor ids. Exact and CMI
    sweeps absorb each tensor once in schedule order and retain ``output_inds``.
    ``boundary='bp'`` uses the scalar loop-cluster product with those regions.

    A CMI sweep uses nonnegative tensors and represents a frontier by two
    overlapping marginals. ``boundary_groups`` can override the candidate
    covers per patch step; each cover contains two ordered sets of indices
    whose union is that step's frontier. An explicit empty list keeps the
    joint boundary at that step. Where multiple covers are supplied, the
    largest pairwise CMI across their unshared parts selects a cover.

    Each instance caches topology and paths, never tensor values. ``workers``
    controls independent exact marginal or BP region contractions. Sweeps
    advance sequentially because each step consumes the preceding boundary.
    """

    def __init__(self, patches, *, boundary="exact", max_overlap_size=2,
                 optimize="greedy", workers=1, bp_options=None):
        if boundary == "conditional":
            boundary = "cmi"
        if boundary not in {"exact", "cmi", "bp"}:
            raise ValueError("boundary must be 'exact', 'cmi', or 'bp'")
        self._patches = tuple(frozenset(patch) for patch in patches)
        if not self.patches or any(not patch for patch in self.patches):
            raise ValueError("patches must contain nonempty tensor-id sets")
        self.boundary = boundary
        self.max_overlap_size = normalize_integer(max_overlap_size, name="max_overlap_size")
        self.workers = normalize_integer(workers, name="workers")
        if self.max_overlap_size < 0 or self.workers < 1:
            raise ValueError("max_overlap_size must be nonnegative and workers positive")
        self.optimize = optimize
        self.bp_options = dict(bp_options or {})
        self._lock = RLock()
        self._stages = {}
        self._cluster_caches = {}
        self._paths = ContractionPlanCache()

    @property
    def patches(self):
        """The ordered, immutable patch schedule."""
        return self._patches

    @classmethod
    def from_connected_regions(cls, tn, max_region_size, *, max_regions=None, **kwargs):
        """Build a BP region expansion with all connected supports up to L."""
        size = normalize_integer(max_region_size, name="max_region_size")
        if size < 1:
            raise ValueError("max_region_size must be positive")
        if max_regions is not None:
            max_regions = normalize_integer(max_regions, name="max_regions")
            if max_regions < 1:
                raise ValueError("max_regions must be positive")
        neighbors = tn.get_tid_neighbor_map()
        order = {tid: i for i, tid in enumerate(tn.tensor_map)}
        current = dict.fromkeys(frozenset((tid,)) for tid in order)
        regions = []
        for level in range(min(size, len(order))):
            if max_regions is not None and len(regions) + len(current) > max_regions:
                raise ValueError("Connected region count exceeds max_regions")
            regions.extend(current)
            if level + 1 == size or not current:
                break
            next_level = {}
            for region in current:
                adjacent = set().union(*(set(neighbors.get(tid, ())) for tid in region))
                for tid in sorted(adjacent - region, key=order.__getitem__):
                    next_level[region | {tid}] = None
                    if max_regions is not None and len(regions) + len(next_level) > max_regions:
                        raise ValueError("Connected region count exceeds max_regions")
            current = next_level
        return cls(regions, boundary="bp", **kwargs)

    def cache_info(self):
        """Return the number of compiled sweeps, region plans and tree hits."""
        with self._lock:
            return {**self._paths.snapshot(), "sweeps": len(self._stages),
                    "region_plans": sum(len(cache.counted_regions)
                                        for cache in self._cluster_caches.values())}

    @staticmethod
    def _topology(tn):
        return tuple((tid, tuple(t.inds), tuple(t.shape)) for tid, t in tn.tensor_map.items())

    def _marginals(self, work, outputs, executor):
        # Plan outside the worker pool. The same path can be used with new
        # values, but tree planning and cache counters belong to the caller.
        with self._lock:
            jobs = [(inds, self._paths.plan_for(work, output_inds=inds, optimize=self.optimize)[0])
                    for inds in dict.fromkeys(outputs)]

        def evaluate(job):
            inds, path = job
            value = work.contract(output_inds=inds, optimize=path, backend=work.backend)
            return inds, value.data if isinstance(value, qtn.Tensor) else value

        return dict(map(evaluate, jobs) if executor is None else executor.map(evaluate, jobs))

    def _covers(self, frontier, output_inds, supplied):
        if supplied is None:
            pinned = tuple(ix for ix in frontier if ix in output_inds)
            rest = tuple(ix for ix in frontier if ix not in pinned)
            width = min(self.max_overlap_size, max(0, len(rest) - 2))
            if len(rest) < 2:
                return ()
            start = (len(rest) - width) // 2
            supplied = ((rest[:start+width] + pinned, rest[start:] + pinned),)
        covers = []
        for left, right in supplied:
            left, right = frozenset(left), frozenset(right)
            if left | right != frozenset(frontier):
                raise ValueError("Each CMI cover must span exactly the step's frontier")
            if not set(output_inds).intersection(frontier) <= left & right:
                raise ValueError("Open output indices on a CMI boundary must occur in both groups")
            covers.append((tuple(ix for ix in frontier if ix in left - right),
                           tuple(ix for ix in frontier if ix in left & right),
                           tuple(ix for ix in frontier if ix in right - left)))
        return tuple(covers)

    def _conditional(self, work, covers, support, executor):
        if len(covers) > 1:
            probes = [tuple((a, *common, b) for a, b in product(left, right))
                      for left, common, right in covers]
            values = self._marginals(work, (probe for group in probes for probe in group), executor)
            scores = {probe: _pair_cmi(value) for probe, value in values.items()}
            choice = min(range(len(covers)), key=lambda i: max((scores[p] for p in probes[i]), default=0))
        else:
            choice = 0
        left, common, right = covers[choice]
        first, second = left + common, common + right
        values = self._marginals(work, (first, second), executor)
        joined = values[second]
        trailing = (1,) * len(right)
        mass = (ar.do("sum", joined, axis=tuple(range(len(common), len(second))))
                if right else joined)
        shape = tuple(joined.shape[:len(common)]) + trailing
        fallback = 1 / np.prod(joined.shape[len(common):], dtype=int)
        conditional = _divide(joined, ar.do("reshape", mass, shape), fallback=fallback)
        factors = qtn.TensorNetwork((qtn.Tensor(values[first], inds=first),
                                     qtn.Tensor(conditional, inds=second)))
        if support:
            frontier = set(first + second)
            support_network = qtn.TensorNetwork(support)
            if set(support_network.outer_inds()) - frontier:
                raise ValueError("Boundary support has open indices outside the frontier")
            factors = factors | support_network
            current = self._marginals(factors, (common,), executor)[common]
            removed = ar.do("to_numpy", (mass > 0) & (current <= 0))
            if np.any(removed):
                raise ValueError("Boundary support removed a positive shared marginal")
            factors |= qtn.Tensor(_divide(mass, current), inds=common)
        return factors

    def contract(self, tn, *, output_inds=(), boundary_groups=None, boundary_support=None,
                 messages=None):
        """Contract a network using the reusable patch schedule.

        Optional mappings ``boundary_groups`` and ``boundary_support`` are
        keyed by zero-based patch step. Support factors are nonnegative and
        act on frontier indices only; the selected shared marginal is kept.
        A mapping entry with no covers requests exact propagation at that cut.
        """
        output_inds = tuple(output_inds)
        topology = self._topology(tn)
        _ensure_dense_backend_dispatch(tn.backend)
        if (boundary_groups is not None or boundary_support is not None) and self.boundary != "cmi":
            raise ValueError("Boundary groups and support are only used for CMI boundaries")
        if self.boundary == "bp":
            if output_inds or tn.outer_inds():
                raise ValueError("BP patch contraction requires a closed scalar network")
            options = dict(self.bp_options)
            if messages is not None:
                options.setdefault("run_bp", False)
                messages = dict(messages)
            with self._lock:
                cache = self._cluster_caches.setdefault(topology, ScalarClusterCache())
                return loop_cluster_expand(
                    tn, self.patches, norm="1norm", messages=messages, cache=cache,
                    optimize=self.optimize, workers=self.workers, contraction_cache=self._paths,
                    **options).estimate
        if messages is not None:
            raise ValueError("Explicit BP messages require boundary='bp'")
        if self.boundary == "cmi":
            for tensor in tn.tensors:
                values = ar.do("to_numpy", tensor.data)
                if np.iscomplexobj(values) or not np.all(np.isfinite(values) & (values >= 0)):
                    raise ValueError("CMI boundary contraction requires finite nonnegative real tensors")
        key = (topology, output_inds)
        with self._lock:
            if key not in self._stages:
                self._stages[key] = _frontier_plan(tn, self.patches, output_inds)
            steps, last = self._stages[key]
        intermediate = {i for i, (added, _) in enumerate(steps[:last]) if added}
        for name, values in (("boundary_groups", boundary_groups), ("boundary_support", boundary_support)):
            if values is not None and (not isinstance(values, Mapping) or values.keys() - intermediate):
                raise ValueError(f"{name} must map intermediate absorption steps to their boundary data")
        support = boundary_support or {}
        pool = ThreadPoolExecutor(max_workers=self.workers) if self.workers > 1 else nullcontext()
        carried = qtn.TensorNetwork(())
        with pool as executor:
            for step, (added, frontier) in enumerate(steps):
                if not added:
                    continue
                work = carried | tn._select_tids(added, virtual=False)
                if step == last:
                    value = self._marginals(work, (frontier,), executor)[frontier] * 10**tn.exponent
                    return qtn.Tensor(value, inds=frontier) if frontier else value
                covers = ()
                if self.boundary == "cmi":
                    groups = None if boundary_groups is None else boundary_groups.get(step, ())
                    covers = self._covers(frontier, output_inds, groups)
                if covers:
                    carried = self._conditional(work, covers, tuple(support.get(step, ())), executor)
                else:
                    if step in support:
                        work |= qtn.TensorNetwork(tuple(support[step]))
                    value = self._marginals(work, (frontier,), executor)[frontier]
                    carried = qtn.TensorNetwork((qtn.Tensor(value, inds=frontier),))

    def contract_batch(self, networks, *, output_inds=(), batch_ind="_patch_batch"):
        """Vectorize an exact sweep over networks with identical topology.

        A leading index is carried through the same contraction kernels, so
        slices of the batch never interact. The return tensor's first index
        is ``batch_ind``. Adaptive CMI and BP choose per-network boundaries.
        """
        if self.boundary != "exact":
            raise ValueError("Vectorized contraction batches require boundary='exact'")
        output_inds = tuple(output_inds)
        networks = tuple(networks)
        if not networks:
            raise ValueError("A contraction batch must contain a network")
        first = networks[0]
        topology = self._topology(first)
        if any(self._topology(tn) != topology for tn in networks[1:]):
            raise ValueError("Vectorized contraction batches require identical topology")
        if batch_ind in first.ind_map:
            raise ValueError("batch_ind is already an index of the input networks")
        batched = first.copy()
        batched.exponent = 0.0
        for tid, tensor in batched.tensor_map.items():
            arrays = [tn.tensor_map[tid].data for tn in networks]
            tensor.modify(data=ar.do("stack", arrays, axis=0, like=arrays[0]),
                          inds=(batch_ind, *tensor.inds))
        result = self.contract(batched, output_inds=(batch_ind, *output_inds))
        if any(tn.exponent for tn in networks):
            scales = ar.do("array", [10**tn.exponent for tn in networks],
                           dtype=ar.get_dtype_name(result.data), like=result.data)
            result.modify(data=result.data * ar.do("reshape", scales, (-1,) + (1,) * len(output_inds)))
        return result
