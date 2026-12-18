"""Ordered patch contractions and correlated boundaries for tensor networks."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from itertools import chain, product
from math import log2, log10, prod
from threading import RLock

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import is_strict_integer, normalize_integer, normalize_integer_tuple
from ..backends.config import _ensure_dense_backend_dispatch
from ..bp._compression_utils import ContractionPlanCache
from ..bp.cluster import LoopClusterResult, ScalarClusterCache, loop_cluster_expand
from ..bp.gauges import _validate_d1_graph
from ..tensors._batch import MappedContractions, stack_columns


_SCALAR_REGION_BOUNDARIES = {"bp", "uniform", "bp-one-step"}


def _fixed_scalar_messages(tn, boundary):
    """Seed all bond directions uniformly and optionally update them once."""
    _validate_d1_graph(tn)
    messages = {
        (ix, tid): ar.do("ones", (tn.ind_size(ix),), like=tn.tensor_map[tid].data)
        for ix, tids in tn.ind_map.items()
        for tid in tids
    }
    if boundary == "uniform" or not messages:
        return messages

    from quimb.tensor.belief_propagation import D1BP

    bp = D1BP(tn, messages=messages.copy(), update="parallel", distance=lambda *_: 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        bp.iterate()
    for ix, (a, b) in tn.ind_map.items():
        key_a, key_b = (ix, a), (ix, b)
        left, right = bp.messages[key_a], bp.messages[key_b]
        # A vanishing overlap or self-contraction prevents pair normalization.
        scale = (left @ right) * (left @ left) * (right @ right)
        valid = ar.do("isfinite", scale) & (scale != 0)
        bp.messages[key_a] = ar.do("where", valid, left, messages[key_a])
        bp.messages[key_b] = ar.do("where", valid, right, messages[key_b])
    return bp.messages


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


def _connected_regions(tn, max_region_size, max_regions=None):
    size = normalize_integer(max_region_size, name="max_region_size")
    if size < 1:
        raise ValueError("max_region_size must be positive")
    if max_regions is not None:
        max_regions = normalize_integer(max_regions, name="max_regions")
        if max_regions < 1:
            raise ValueError("max_regions must be positive")
    order = {tid: i for i, tid in enumerate(tn.tensor_map)}
    current = dict.fromkeys(frozenset((tid,)) for tid in order)
    emitted = 0
    size = min(size, len(order))

    @cache
    def neighbors(tid):
        # Expand incidence only as needed. A shared index on many tensors
        # would otherwise materialize its entire clique before the cap runs.
        return frozenset().union(*(tn.ind_map[ix] for ix in tn.tensor_map[tid].inds))

    for level in range(size):
        emitted += len(current)
        if max_regions is not None and emitted > max_regions:
            raise ValueError("Connected region count exceeds max_regions")
        yield from current
        if level + 1 == size or not current:
            break
        next_level = {}
        for region in current:
            adjacent = set().union(*(neighbors(tid) for tid in region))
            for tid in sorted(adjacent - region, key=order.__getitem__):
                next_level[region | {tid}] = None
                if max_regions is not None and emitted + len(next_level) > max_regions:
                    raise ValueError("Connected region count exceeds max_regions")
        current = next_level


def _lattice_coordinates(tn, coordinates):
    if coordinates is None:
        sites, site_tag = getattr(tn, "gen_site_coos", None), getattr(tn, "site_tag", None)
        if not callable(sites) or not callable(site_tag):
            raise ValueError("Supply tensor-id coordinates for a network without lattice site tags")
        coordinates = {}
        for coordinate in sites():
            for tid in tn.tag_map.get(site_tag(*coordinate), ()):
                if tid in coordinates:
                    raise ValueError("A tensor has multiple lattice site tags; supply coordinates explicitly")
                coordinates[tid] = coordinate
    if not isinstance(coordinates, Mapping) or set(coordinates) != set(tn.tensor_map) or not coordinates:
        raise ValueError("coordinates must map every tensor id of a nonempty network to a lattice site")
    coords = {tid: normalize_integer_tuple(site, name="coordinate", allow_scalar=False)
              for tid, site in coordinates.items()}
    dimensions = {len(site) for site in coords.values()}
    if len(dimensions) != 1 or 0 in dimensions:
        raise ValueError("coordinates must have a common positive dimension")
    return coords


def _window_axes(value, ndim, name):
    sizes = ((int(value),) * ndim if is_strict_integer(value)
             else normalize_integer_tuple(value, name=name, allow_scalar=False))
    if len(sizes) != ndim or any(size < 1 for size in sizes):
        raise ValueError(f"{name} must supply a positive size for each of the {ndim} axes")
    return sizes


def _sliding_patches(coords, window_shape, stride):
    starts = []
    for positions, width, step in zip(zip(*coords.values(), strict=True), window_shape, stride, strict=True):
        lo, end = min(positions), max(positions) - width + 1
        if end < lo:
            raise ValueError("window_shape must fit within the lattice extent")
        origins = list(range(lo, end + 1, step))
        if origins[-1] != end:
            origins.append(end)
        starts.append(origins)

    windows = defaultdict(set)
    for tid, site in coords.items():
        covering = [origins[bisect_right(origins, position - width):bisect_right(origins, position)]
                    for origins, position, width in zip(starts, site, window_shape, strict=True)]
        if any(not axis for axis in covering):
            raise ValueError("Sliding windows leave tensors uncovered; reduce stride or increase window_shape")
        for origin in product(*covering):
            windows[origin].add(tid)
    return tuple(dict.fromkeys(frozenset(windows[origin]) for origin in sorted(windows)))


def _graph_sweep_order(tn):
    """Greedily grow a connected prefix with a small weighted cut."""
    positions = {tid: i for i, tid in enumerate(tn.tensor_map)}
    incidents = {ix: tids for ix, tids in tn.ind_map.items() if len(tids) > 1}
    remaining = {ix: len(tids) for ix, tids in incidents.items()}
    weights = {ix: log2(max(1, tn.ind_size(ix))) for ix in incidents}
    bonds = {tid: tuple(ix for ix in dict.fromkeys(t.inds) if ix in incidents)
             for tid, t in tn.tensor_map.items()}
    pending = set(positions)
    frontier = set()

    def priority(tid):
        # A new cut increases the boundary volume, and the last incident
        # tensor closes it. Hyperedges stay open until all sites are seen.
        change = sum(-weights[ix] if remaining[ix] == 1 else weights[ix]
                     for ix in bonds[tid] if remaining[ix] == 1 or ix not in frontier)
        return change, positions[tid]

    order = []
    while pending:
        adjacent = set().union(*(incidents[ix] for ix in frontier)) & pending
        tid = min(adjacent or pending, key=priority)
        pending.remove(tid)
        order.append(tid)
        for ix in bonds[tid]:
            remaining[ix] -= 1
            if remaining[ix]:
                frontier.add(ix)
            else:
                frontier.remove(ix)
    return tuple(order)


def _entropy(values, first_axis):
    log_values = ar.do("log", ar.do("where", values > 0, values, 1))
    entropy = -values * log_values
    axes = tuple(range(first_axis, values.ndim))
    return ar.do("sum", entropy, axis=axes) if axes else entropy


def _pair_cmi(data, batched):
    """Conditional MI per input, with the optional first axis kept independent."""
    first = int(batched)
    p = _divide(data, ar.do("sum", data, axis=tuple(range(first, data.ndim)), keepdims=True))
    score = (_entropy(ar.do("sum", p, axis=first), first)
             + _entropy(ar.do("sum", p, axis=-1), first)
             - _entropy(ar.do("sum", p, axis=(first, p.ndim - 1)), first) - _entropy(p, first))
    return ar.do("where", score > 0, score, 0)


def _divide(values, denominator, *, fallback=0):
    positive = denominator > 0
    return ar.do("where", positive,
                 values / ar.do("where", positive, denominator, 1), fallback)


def _valid_cmi_values(*arrays):
    checks = tuple(ar.do("all", ar.do("isfinite", x) & (x >= 0)) for x in arrays)
    return ar.do("all", ar.do("stack", checks, like=checks[0]))


def _is_jax_tracer(value):
    if ar.infer_backend(value) != "jax":
        return False
    from jax.core import Tracer

    return isinstance(value, Tracer)


@cache
def _cmi_value_validator(backend):
    if backend == "jax":
        from jax import jit

        return jit(_valid_cmi_values)
    return _valid_cmi_values


def _validate_cmi_tensors(tensors, check_values):
    by_backend = defaultdict(list)
    for tensor in tensors:
        data = tensor.data
        backend = ar.infer_backend(data)
        if backend == "symmray":
            raise ValueError("CMI boundaries require dense nonnegative real tensors")
        if ar.get_dtype_name(data).startswith("complex"):
            raise ValueError("CMI boundary contraction requires finite nonnegative real tensors")
        if check_values:
            by_backend[backend].append(data)
    for backend, arrays in by_backend.items():
        if backend == "jax" and any(map(_is_jax_tracer, arrays)):
            raise ValueError("Use validate_cmi=False with trusted nonnegative inputs under JAX tracing.")
        # Bound the arity of the JAX validation executable on large graphs.
        # Reduce every chunk to a device scalar before reading back a result.
        width = 64 if backend == "jax" else len(arrays)
        validate = _cmi_value_validator(backend)
        checks = tuple(validate(*arrays[i:i + width]) for i in range(0, len(arrays), width))
        valid = checks[0] if len(checks) == 1 else ar.do("all", ar.do("stack", checks, like=checks[0]))
        if not bool(ar.do("to_numpy", valid)):
            raise ValueError("CMI boundary contraction requires finite nonnegative real tensors")


@dataclass(frozen=True)
class PatchRegionCost:
    """Contraction-tree work attributed to one patch or BP region."""

    tensor_ids: frozenset
    contractions: int
    flops: int
    peak_entries: int

    @property
    def flops_log10(self):
        return log10(max(self.flops, 1))

    @property
    def peak_memory_log2(self):
        return log2(self.peak_entries) if self.peak_entries else -np.inf


@dataclass(frozen=True)
class PatchContractionReport:
    """Per-call estimates from the contraction trees used during a sweep.

    FLOPs use Cotengra's cost convention. Peak memory is the largest estimated
    live size in entries across dispatches, accounting for the lanes in each.
    """

    input_patches: int
    region_costs: tuple[PatchRegionCost, ...]
    batch_sizes: tuple[int, ...] = ()
    batch_peak_entries: int = 0

    @property
    def regions_contracted(self):
        return len(self.region_costs)

    @property
    def contractions(self):
        return sum(region.contractions for region in self.region_costs)

    @property
    def batches(self):
        return len(self.batch_sizes) if self.batch_sizes else self.contractions

    @property
    def flops_log10(self):
        return log10(max(sum(region.flops for region in self.region_costs), 1))

    @property
    def peak_memory_log2(self):
        peak = max((region.peak_entries for region in self.region_costs), default=0)
        peak = max(peak, self.batch_peak_entries)
        return log2(peak) if peak else -np.inf


def _region_cost(region, paths):
    return PatchRegionCost(
        tensor_ids=frozenset(region),
        contractions=len(paths),
        flops=sum(int(path.total_flops()) for path in paths),
        peak_entries=max((int(path.peak_size()) for path in paths), default=0),
    )


def _merge_sweep_reports(reports):
    costs = tuple(
        PatchRegionCost(
            regions[0].tensor_ids,
            sum(region.contractions for region in regions),
            sum(region.flops for region in regions),
            max(region.peak_entries for region in regions),
        )
        for regions in zip(*(report.region_costs for report in reports), strict=True)
    )
    sizes = tuple(size for report in reports
                  for size in (report.batch_sizes or (1,) * report.contractions))
    return PatchContractionReport(reports[0].input_patches, costs, sizes,
                                  max(report.batch_peak_entries for report in reports))


def _stack_aligned_networks(networks, batch_ind):
    batched = networks[0].copy()
    batched.exponent = 0.0
    for tid, tensor in batched.tensor_map.items():
        arrays = tuple(tn.tensor_map[tid].data for tn in networks)
        tensor.modify(data=ar.do("stack", arrays, axis=0, like=arrays[0]),
                      inds=(batch_ind, *tensor.inds))
    return batched


def _select_lanes(tn, batch_ind, lanes):
    picked = tn.copy()
    indices = np.asarray(lanes, dtype=np.intp)
    for tensor in picked.tensors:
        if batch_ind in tensor.inds:
            axis = tensor.inds.index(batch_ind)
            tensor.modify(data=tensor.data[(slice(None),) * axis + (indices,)])
    return picked


def _merge_lanes(groups, batch_ind):
    if len(groups) == 1:
        return groups[0]
    members, networks = zip(*groups, strict=True)
    members = np.concatenate(members)
    order = np.argsort(members)
    merged = networks[0].copy()
    for tensor, *sources in zip(merged.tensors, *(tn.tensors for tn in networks), strict=True):
        if batch_ind in tensor.inds:
            axis = tensor.inds.index(batch_ind)
            arrays = tuple(source.data for source in sources)
            data = ar.do("concatenate", arrays, axis=axis, like=arrays[0])
            tensor.modify(data=data[(slice(None),) * axis + (order,)])
    return members[order], merged


def _cmi_probes(cover, batch_ind):
    left, common, right = cover
    prefix = () if batch_ind is None else (batch_ind,)
    shared = common if batch_ind is None else tuple(ix for ix in common if ix != batch_ind)
    return tuple((*prefix, a, *shared, b) for a, b in product(left, right))


def _prepare_boundary_support(tn, frontier, tensors, batch_ind):
    if not tensors:
        return None
    support = qtn.TensorNetwork(tensors)
    allowed = set(frontier)
    if set(support.outer_inds()) - allowed:
        raise ValueError("Boundary support has open indices outside the frontier")
    occupied = set(tn.ind_map) | support.ind_map.keys() | {batch_ind}
    mapping = {}
    for ix in support.ind_map:
        if ix in tn.ind_map and ix not in allowed:
            # Support auxiliaries are local to the cut, even if the caller
            # reused the name of an original bond elsewhere in the network.
            label = f"_patch_support_{len(mapping)}"
            while label in occupied:
                label += "_"
            mapping[ix] = label
            occupied.add(label)
    return support.reindex_(mapping) if mapping else support


class PatchContract:
    """Reuse a patch schedule, connectivity and contraction paths.

    ``patches`` is an ordered iterable of sets of tensor ids. Exact and CMI
    sweeps absorb each tensor once in schedule order and retain ``output_inds``.
    Scalar region contractions use the same cluster product with converged
    BP messages (``boundary='bp'``), all-ones messages (``'uniform'``), or one
    parallel D1BP update from all-ones messages (``'bp-one-step'``).
    :meth:`contract_bp` runs a BP expansion over the same patches and returns
    the estimate, messages and convergence information.

    A CMI sweep uses nonnegative tensors and represents a frontier by two
    overlapping marginals. ``boundary_groups`` can override the candidate
    covers per patch step; each cover contains two ordered sets of indices
    whose union is that step's frontier. An explicit empty list keeps the
    joint boundary at that step. Where multiple covers are supplied, choose
    the one with the smallest maximum pairwise CMI across its unshared parts.
    ``max_frontier_entries`` optionally caps materialized sweep boundaries
    and CMI probes per input.

    Each instance caches topology and paths, never tensor values. ``workers``
    controls independent exact marginal or BP region contractions on the
    scalar route. ``batch_size`` caps aligned sweep inputs per chunk and
    compatible Torch or JAX BP region jobs per dispatch. Sweeps consume the
    preceding boundary sequentially.
    """

    def __init__(self, patches, *, boundary="exact", max_overlap_size=2, max_frontier_entries=None,
                 optimize="greedy", workers=1, batch_size=32, bp_options=None):
        if boundary == "conditional":
            boundary = "cmi"
        if boundary not in {"exact", "cmi"} | _SCALAR_REGION_BOUNDARIES:
            raise ValueError("boundary must be 'exact', 'cmi', 'bp', 'uniform', or 'bp-one-step'")
        self._patches = tuple(frozenset(patch) for patch in patches)
        if not self.patches or any(not patch for patch in self.patches):
            raise ValueError("patches must contain nonempty tensor-id sets")
        self._patch_tids = frozenset().union(*self.patches)
        self._connected_incidence = None
        self.boundary = boundary
        self.max_overlap_size = normalize_integer(max_overlap_size, name="max_overlap_size")
        self.max_frontier_entries = (None if max_frontier_entries is None else
                                     normalize_integer(max_frontier_entries, name="max_frontier_entries"))
        if self.max_frontier_entries is not None and self.max_frontier_entries < 1:
            raise ValueError("max_frontier_entries must be positive")
        self.workers = normalize_integer(workers, name="workers")
        self.batch_size = normalize_integer(batch_size, name="batch_size")
        if self.max_overlap_size < 0 or self.workers < 1 or self.batch_size < 1:
            raise ValueError("max_overlap_size must be nonnegative and workers and batch_size positive")
        self.optimize = optimize
        self.bp_options = dict(bp_options or {})
        self._lock = RLock()
        self._stages = {}
        self._cluster_caches = {}
        self._paths = ContractionPlanCache()
        self._mapped = MappedContractions()

    @property
    def patches(self):
        """The ordered, immutable patch schedule."""
        return self._patches

    @classmethod
    def from_connected_regions(cls, tn, max_region_size, *, max_regions=None,
                               boundary="bp", **kwargs):
        """Build a patch cover over every connected support of sizes 1 to L.

        ``max_region_size=L`` counts tensor sites. Two sites are adjacent when
        they share a TN index, regardless of their lattice coordinates.
        The default boundary selects scalar BP for :meth:`contract`. Rebuild
        the plan if the tensor IDs or shared-index incidence change.
        """
        plan = cls(_connected_regions(tn, max_region_size, max_regions), boundary=boundary, **kwargs)
        plan._connected_incidence = plan._shared_index_incidence(tn)
        return plan

    @classmethod
    def from_sliding_windows(cls, tn, window_shape, *, stride=1, coordinates=None,
                             tensor_order=None, cover_region_size=None, max_regions=None,
                             boundary="bp", **kwargs):
        """Build an ordered patch cover from translated open-boundary windows.

        ``window_shape`` is the width in lattice sites along each axis and
        ``stride`` is the spacing between window origins. A scalar repeats
        the same value along each axis.
        ``coordinates`` maps tensor ids to integer lattice coordinates and
        defaults to the network's site tags. The last window on each axis is
        anchored at the far edge, and identical tensor supports are stored
        once. By default the windows seed the BP inclusion-exclusion product.

        ``cover_region_size=L`` optionally verifies that every connected
        support of 1 through L tensors is contained in a window. ``max_regions``
        bounds the enumeration used for this check. The contraction uses the
        windows, including when coverage is checked.

        For a network without lattice coordinates, a scalar window size counts
        tensors along a graph-based sweep order. Pass ``tensor_order`` to use a
        specific permutation of the tensor IDs, including on a lattice.
        """
        if max_regions is not None and cover_region_size is None:
            raise ValueError("max_regions bounds the cover_region_size check; supply cover_region_size")
        graph_order = tensor_order is not None or (
            coordinates is None and not all(callable(getattr(tn, attr, None))
                                            for attr in ("gen_site_coos", "site_tag"))
        )
        if graph_order:
            if coordinates is not None:
                raise ValueError("Supply either coordinates or tensor_order")
            order = _graph_sweep_order(tn) if tensor_order is None else tuple(tensor_order)
            if not order or len(order) != len(tn.tensor_map) or set(order) != tn.tensor_map.keys():
                raise ValueError("tensor_order must be a permutation of the tensor IDs")
            coords = {tid: (pos,) for pos, tid in enumerate(order)}
        else:
            coords = _lattice_coordinates(tn, coordinates)
        ndim = len(next(iter(coords.values())))
        shape = _window_axes(window_shape, ndim, "window_shape")
        stride = _window_axes(stride, ndim, "stride")
        patches = _sliding_patches(coords, shape, stride)
        if cover_region_size is not None:
            by_tensor = defaultdict(set)
            for i, patch in enumerate(patches):
                for tid in patch:
                    by_tensor[tid].add(i)
            for region in _connected_regions(tn, cover_region_size, max_regions):
                if not set.intersection(*(by_tensor[tid] for tid in region)):
                    raise ValueError("Sliding windows leave a connected region uncovered; "
                                     "reduce stride or increase window_shape")
        plan = cls(patches, boundary=boundary, **kwargs)
        if graph_order:
            plan._connected_incidence = plan._shared_index_incidence(tn)
        return plan

    def cache_info(self):
        """Return sweep, region, contraction tree and mapped kernel cache counts."""
        with self._lock:
            return {**self._paths.snapshot(), "sweeps": len(self._stages),
                    "mapped_kernels": len(self._mapped.kernels),
                    "region_plans": sum(len(cache.counted_regions)
                                        for cache in self._cluster_caches.values())}

    @staticmethod
    def _topology(tn):
        return tuple((tid, tuple(t.inds), tuple(t.shape)) for tid, t in tn.tensor_map.items())

    @staticmethod
    def _shared_index_incidence(tn):
        # Connected supports depend on which tensors share an index, independently
        # of bond labels, dimensions, parallel bonds and dangling indices.
        return frozenset(frozenset(tids) for tids in tn.ind_map.values() if len(tids) > 1)

    def _check_connected_topology(self, tn):
        if self._connected_incidence is not None and (
            self._patch_tids != tn.tensor_map.keys()
            or self._connected_incidence != self._shared_index_incidence(tn)
        ):
            raise ValueError("Tensor-network connectivity changed; rebuild the patch plan")

    def _sweep_steps(self, tn, topology, output_inds):
        key = (topology, output_inds)
        with self._lock:
            if key not in self._stages:
                self._stages[key] = _frontier_plan(tn, self.patches, output_inds)
            return self._stages[key]

    def _marginals(self, work, outputs, executor, paths=None, *, backend=None, batch_ind=None):
        # Plan outside the worker pool. The same path can be used with new
        # values, but tree planning and cache counters belong to the caller.
        if batch_ind is not None:
            return self._mapped_marginals(work, outputs, executor, paths, batch_ind)
        with self._lock:
            jobs = [(inds, self._paths.plan_for(work, output_inds=inds, optimize=self.optimize)[0])
                    for inds in dict.fromkeys(outputs)]
        if paths is not None:
            paths.extend(plan for _, plan in jobs)
        if backend is None:
            backend = work.backend

        def evaluate(job):
            inds, path = job
            value = work.contract(output_inds=inds, optimize=path, backend=backend)
            return inds, value.data if isinstance(value, qtn.Tensor) else value

        return dict(map(evaluate, jobs) if executor is None else executor.map(evaluate, jobs))

    def _mapped_marginals(self, work, outputs, executor, paths, batch_ind):
        tensors = work.tensors
        arrays = tuple(t.data for t in tensors)
        axes = tuple(t.inds.index(batch_ind) if batch_ind in t.inds else None for t in tensors)
        preset = isinstance(self.optimize, str)
        labels = {}

        def label(ix):
            return labels.setdefault(ix, f"ix{len(labels)}") if preset else ix

        # Contraction planning uses lane shapes only. A zero-stride host view
        # supplies that geometry without slicing an operand on the device.
        # Equivalent preset plans also share JIT kernels across named cuts.
        template = qtn.TensorNetwork(tuple(
            qtn.Tensor(
                np.broadcast_to(0.0, tuple(d for i, d in enumerate(t.shape) if i != axis)),
                inds=tuple(label(ix) for ix in t.inds if ix != batch_ind), tags=None if preset else t.tags,
            )
            for t, axis in zip(tensors, axes, strict=True)
        ))
        with self._lock:
            jobs = [(inds, self._paths.plan_for(
                template, output_inds=tuple(label(ix) for ix in inds if ix != batch_ind),
                optimize=self.optimize,
            )[0]) for inds in dict.fromkeys(outputs)]
        if paths is not None:
            paths.extend(tree for _, tree in jobs)
        backend = work.backend
        lanes = work.ind_size(batch_ind)

        def evaluate(job):
            inds, tree = job
            if tree.sliced_inds:
                columns = tuple(
                    (x,) * lanes if axis is None else ar.do("moveaxis", x, axis, 0)
                    for x, axis in zip(arrays, axes, strict=True)
                )
                value = self._mapped.contract_sliced(tree, zip(*columns, strict=True), backend)
            else:
                value = self._mapped.contract(tree, arrays, axes, backend)
            return inds, ar.do("moveaxis", value, 0, inds.index(batch_ind))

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

    def _choose_cmi_covers(self, work, covers, probes, marginals, batch_ind):
        """Group eager inputs by the cover chosen independently for each lane."""
        if len(covers) == 1 or not any(probes):
            return ((covers[0], None),)
        values = marginals(work, (probe for group in probes for probe in group))
        batched = batch_ind is not None
        measures = ar.do("stack", tuple(_pair_cmi(value, batched) for value in values.values()))
        if _is_jax_tracer(measures):
            raise ValueError("JAX tracing requires at most one CMI cover per step.")
        measures = ar.do("to_numpy", measures)
        scores = dict(zip(values, measures, strict=True))
        choices = np.argmin([np.maximum.reduce([scores[p] for p in group]) if group
                             else np.zeros(measures.shape[1:]) for group in probes], axis=0)
        if not batched or np.all(choices == choices[0]):
            return ((covers[int(np.ravel(choices)[0])], None),)
        return tuple((covers[choice], np.flatnonzero(choices == choice)) for choice in np.unique(choices))

    def _conditional(self, work, cover, support, marginals, validate_cmi):
        left, common, right = cover
        first, second = left + common, common + right
        values = marginals(work, (first, second))
        joined = values[second]
        trailing = (1,) * len(right)
        mass = (ar.do("sum", joined, axis=tuple(range(len(common), len(second))))
                if right else joined)
        shape = tuple(joined.shape[:len(common)]) + trailing
        fallback = 1 / prod(joined.shape[len(common):])
        conditional = _divide(joined, ar.do("reshape", mass, shape), fallback=fallback)
        factors = qtn.TensorNetwork((qtn.Tensor(values[first], inds=first),
                                     qtn.Tensor(conditional, inds=second)))
        if support:
            factors = factors.combine(support, virtual=True, check_collisions=False)
            current = marginals(factors, (common,))[common]
            if validate_cmi and bool(ar.do("to_numpy", ar.do("any", (mass > 0) & (current <= 0)))):
                raise ValueError("Boundary support removed a positive shared marginal")
            factors |= qtn.Tensor(_divide(mass, current), inds=common)
        return factors

    def _check_frontier_size(self, tn, step, outputs, batch_ind=None):
        limit = self.max_frontier_entries
        if limit is None:
            return
        for inds in outputs:
            entries = prod(tn.ind_size(ix) for ix in inds if batch_ind is None or ix != batch_ind)
            if entries > limit:
                raise ValueError(f"Patch step {step} needs {entries} frontier entries per input, "
                                 f"exceeding max_frontier_entries={limit}")

    def contract_bp(self, tn, *, norm: str = "2norm", messages=None, run_bp: bool | None = None,
                    **bp_options) -> LoopClusterResult:
        """Estimate a contraction with BP and this plan's patch cover.

        Pass the original state for ``norm="2norm"`` to get its squared norm
        estimate, or a closed scalar network for ``norm="1norm"``. The result
        exposes ``estimate``, ``messages`` and BP convergence diagnostics.

        BP runs by default, using supplied ``messages`` as a warm start. Set
        ``run_bp=False`` to expand with those messages directly. Per-call
        options, such as ``bp_runner`` or ``tol``, override ``bp_options`` from
        construction and are forwarded to :func:`pepsy.bp.loop_cluster_expand`.
        The plan's worker and batch settings apply to 1-norm regions.
        """
        options = {**self.bp_options, **bp_options}
        if run_bp is not None:
            options["run_bp"] = run_bp
        return self._run_bp(tn, norm=norm, messages=messages, options=options)

    def _run_bp(self, tn, *, norm, messages, options, boundary="bp"):
        self._check_connected_topology(tn)
        norm = str(norm).lower()
        if norm == "1norm" and tn.outer_inds():
            raise ValueError("BP patch contraction requires a closed scalar network. "
                             "Use contract_bp(state) for a squared norm.")
        if not self._patch_tids.issubset(tn.tensor_map):
            raise ValueError("A patch contains unknown tensor ids")
        backend = tn.backend
        _ensure_dense_backend_dispatch(backend)
        if messages is not None:
            messages = dict(messages)
        options.setdefault("optimize", self.optimize)
        if norm != "1norm":
            return loop_cluster_expand(tn, self.patches, norm=norm, messages=messages, **options)
        if backend == "symmray" and any(t.isfermionic() for t in tn.tensors):
            # D1BP densifies Symmray arrays and loses the graded phases.
            raise ValueError("Use exact patch boundaries for native fermionic tensors. "
                             "Use contract_bp(state, norm='2norm') for a fermionic squared norm.")

        if boundary != "bp":
            if backend == "symmray":
                raise ValueError(f"boundary={boundary!r} requires a dense scalar network")
            messages = _fixed_scalar_messages(tn, boundary)
            options["run_bp"] = False
        options.setdefault("workers", self.workers)
        options.setdefault("contraction_cache", self._paths)
        if self.batch_size > 1:
            options.setdefault("_region_batch", (self.batch_size, self._mapped))
        with self._lock:
            if "cache" not in options:
                # Region counts only depend on bond incidence. The contraction
                # tree cache accounts for dimensions separately.
                topology = ScalarClusterCache._signature(tn)
                options["cache"] = self._cluster_caches.setdefault(topology, ScalarClusterCache())
            return loop_cluster_expand(tn, self.patches, norm=norm, messages=messages, **options)

    def contract(self, tn, *, output_inds=(), boundary_groups=None, boundary_support=None,
                 messages=None, return_report=False, validate_cmi=True):
        """Contract a network using the boundary selected at construction.

        For exact and CMI sweeps, ``output_inds`` gives the retained index order.
        CMI accepts ``boundary_groups`` and ``boundary_support`` mappings keyed
        by zero-based intermediate patch step. Support factors are nonnegative
        and act on frontier indices. An empty list of covers keeps the joint
        boundary at that cut. For trusted finite nonnegative inputs, set
        ``validate_cmi=False`` to trace a fixed cover with JAX.

        With ``boundary="bp"``, return the 1-norm BP estimate. Supplied messages
        close the regions directly unless ``bp_options["run_bp"]`` is enabled.
        With ``"uniform"`` or ``"bp-one-step"``, generate the fixed messages
        from the input and use them to close the scalar regions.
        Use :meth:`contract_bp` for the full BP result or a squared norm.
        With ``return_report=True``, return ``(value, PatchContractionReport)``.
        The report covers planned region contractions and CMI probes.
        """
        output_inds = tuple(output_inds)
        if (boundary_groups is not None or boundary_support is not None) and self.boundary != "cmi":
            raise ValueError("Boundary groups and support are only used for CMI boundaries")
        if self.boundary in _SCALAR_REGION_BOUNDARIES:
            if output_inds:
                raise ValueError("BP patch contraction requires a closed scalar network. "
                                 "Use boundary='exact' for open outputs.")
            options = dict(self.bp_options)
            if self.boundary != "bp" and (messages is not None or options.get("run_bp")):
                raise ValueError("Use boundary='bp' for explicit messages or a BP solve.")
            if messages is not None:
                options.setdefault("run_bp", False)
            if not return_report:
                return self._run_bp(tn, norm="1norm", messages=messages, options=options,
                                    boundary=self.boundary).estimate
            region_costs = []
            batch_sizes = []
            batch_peak = 0

            def record(regions, path, sizes):
                nonlocal batch_peak
                cost = _region_cost(regions[0], (path,))
                region_costs.extend(PatchRegionCost(tids, 1, cost.flops, cost.peak_entries) for tids in regions)
                batch_sizes.extend(sizes)
                batch_peak = max(batch_peak, cost.peak_entries * max(sizes))

            options["_record_region_batch"] = record
            result = self._run_bp(tn, norm="1norm", messages=messages, options=options,
                                  boundary=self.boundary)
            report = PatchContractionReport(len(self.patches), tuple(region_costs),
                                            tuple(batch_sizes), batch_peak)
            return result.estimate, report
        if messages is not None:
            raise ValueError("Explicit BP messages require boundary='bp' in contract(). "
                             "Use contract_bp() to run BP with any patch plan.")
        self._check_connected_topology(tn)
        schedule = self._sweep_schedule(tn, output_inds, boundary_groups, boundary_support)
        return self._contract_sweep(tn, output_inds, schedule, return_report, validate_cmi=validate_cmi)

    def _sweep_schedule(self, tn, output_inds, boundary_groups, boundary_support, batch_ind=None):
        steps, last = self._sweep_steps(tn, self._topology(tn), output_inds)
        intermediate = {i for i, (added, _) in enumerate(steps[:last]) if added}
        for name, values in (("boundary_groups", boundary_groups), ("boundary_support", boundary_support)):
            if values is not None and (not isinstance(values, Mapping) or values.keys() - intermediate):
                raise ValueError(f"{name} must map intermediate absorption steps to their boundary data")
        support = boundary_support or {}
        schedule = []
        for step, (added, frontier) in enumerate(steps):
            if not added:
                continue
            covers = ()
            if self.boundary == "cmi" and step != last:
                groups = None if boundary_groups is None else boundary_groups.get(step, ())
                covers = self._covers(frontier, output_inds, groups)
            if batch_ind is not None:
                # The lane axis is shared by both groups on every cut.
                frontier = (batch_ind, *frontier)
                covers = tuple((left, (batch_ind, *common), right) for left, common, right in covers)
            if self.max_frontier_entries is not None:
                outputs = ((frontier,) if not covers else tuple(
                    inds for left, common, right in covers for inds in (left + common, common + right)
                ))
                self._check_frontier_size(tn, step, outputs, batch_ind)
            probes = tuple(_cmi_probes(cover, batch_ind) for cover in covers) if len(covers) > 1 else ()
            self._check_frontier_size(tn, step, (p for group in probes for p in group), batch_ind)
            step_support = _prepare_boundary_support(tn, frontier, tuple(support.get(step, ())), batch_ind)
            schedule.append((step, added, frontier, covers, probes, step_support))
        return schedule, last

    def _contract_sweep(self, tn, output_inds, sweep, return_report,
                        *, validate_cmi=True, batch_ind=None, mapped=False):
        schedule, last = sweep
        region_costs = []
        batch_sizes = []
        backend = tn.backend
        _ensure_dense_backend_dispatch(backend)
        if self.boundary == "cmi":
            support_tensors = (tensor for *_, support in schedule if support is not None
                               for tensor in support.tensors)
            _validate_cmi_tensors(chain(tn.tensors, support_tensors), validate_cmi)
        parallel = self.workers > 1 and not any(_is_jax_tracer(t.data) for t in tn.tensors)
        pool = ThreadPoolExecutor(max_workers=self.workers) if parallel else nullcontext()
        # A closed graded frontier is a plain scalar. Keep Symmray dispatch
        # for later steps even when this scalar is the first operand.
        sweep_backend = backend if backend == "symmray" else None
        lanes = tn.ind_size(batch_ind) if batch_ind is not None else 1
        current = [(np.arange(lanes), qtn.TensorNetwork(()))]
        finished = []

        with pool as executor:
            for step, added, frontier, covers, probes, step_support in schedule:
                costs = []

                def marginals(work, outputs):
                    paths = [] if return_report else None
                    values = self._marginals(work, outputs, executor, paths, backend=sweep_backend,
                                             batch_ind=batch_ind if mapped else None)
                    if return_report:
                        width = work.ind_size(batch_ind) if batch_ind is not None else 1
                        for tree in paths:
                            size = 1 if mapped and tree.sliced_inds else width
                            dispatches = width // size
                            costs.append((dispatches, int(tree.total_flops()) * (width if mapped else 1),
                                          int(tree.peak_size()) * (size if mapped else 1)))
                            if batch_ind is not None:
                                batch_sizes.extend((size,) * dispatches)
                    return values

                following = defaultdict(list)
                added_tn = tn._select_tids(added, virtual=False)
                for members, carried in current:
                    added_group = (added_tn if len(members) == lanes else
                                   _select_lanes(added_tn, batch_ind, members))
                    # A shared original hyperedge, including the batch index,
                    # can be inner on both sides and must keep its identity.
                    work = carried.combine(added_group, virtual=True, check_collisions=False)
                    if step == last:
                        finished.append((members, marginals(work, (frontier,))[frontier]))
                    elif covers:
                        for cover, selection in self._choose_cmi_covers(work, covers, probes, marginals, batch_ind):
                            selected_work = work if selection is None else _select_lanes(work, batch_ind, selection)
                            selected_members = members if selection is None else members[selection]
                            boundary = self._conditional(selected_work, cover, step_support, marginals, validate_cmi)
                            following[cover].append((selected_members, boundary))
                    else:
                        if step_support:
                            work = work.combine(step_support, virtual=True, check_collisions=False)
                        value = marginals(work, (frontier,))[frontier]
                        following[None].append((members, qtn.TensorNetwork((qtn.Tensor(value, inds=frontier),))))
                current = [_merge_lanes(group, batch_ind) for group in following.values()]
                if return_report:
                    counts, flops, peaks = zip(*costs, strict=True)
                    region_costs.append(PatchRegionCost(self.patches[step], sum(counts), sum(flops), max(peaks)))

        if len(finished) == 1:
            value = finished[0][1]
        else:
            members, arrays = zip(*finished, strict=True)
            value = ar.do("concatenate", arrays, axis=0, like=arrays[0])[np.argsort(np.concatenate(members))]
        value = value * 10**tn.exponent
        output = qtn.Tensor(value, inds=output_inds) if output_inds else value
        if return_report:
            return output, PatchContractionReport(len(self.patches), tuple(region_costs), tuple(batch_sizes))
        return output

    def _contract_native_batch(self, networks, topology, output_inds, batch_ind, return_report):
        backend = networks[0].backend
        _ensure_dense_backend_dispatch(backend)
        steps, _ = self._sweep_steps(networks[0], topology, output_inds)
        if self.max_frontier_entries is not None:
            for step, (added, frontier) in enumerate(steps):
                if added:
                    self._check_frontier_size(networks[0], step, (frontier,))
        batch_sizes, results, region_costs = [], [], {}
        for start in range(0, len(networks), self.batch_size):
            chunk = networks[start:start + self.batch_size]
            carried = None
            previous = ()
            for step, (added, frontier) in enumerate(steps):
                if not added:
                    continue
                work = chunk[0]._select_tids(added, virtual=False)
                columns = tuple(tuple(tn.tensor_map[tid].data for tn in chunk) for tid in work.tensor_map)
                if carried is not None:
                    incoming = qtn.Tensor(carried[0], inds=previous)
                    work = qtn.TensorNetwork((incoming,)) | work
                with self._lock:
                    tree = self._paths.plan_for(work, output_inds=frontier, optimize=self.optimize)[0]
                if tree.sliced_inds:
                    if carried is not None:
                        columns = (carried, *columns)
                    carried = self._mapped.contract_sliced(tree, zip(*columns, strict=True), backend)
                    sizes = (1,) * len(chunk)
                else:
                    args, axes = stack_columns(columns, mapped=carried is not None)
                    if carried is not None:
                        args, axes = (carried, *args), (0, *axes)
                    carried = self._mapped.contract(tree, args, axes, backend)
                    sizes = (len(chunk),)
                previous = frontier
                if return_report:
                    count, flops, peak = region_costs.get(step, (0, 0, 0))
                    region_costs[step] = (count + len(sizes), flops + len(chunk) * int(tree.total_flops()),
                                          max(peak, max(sizes) * int(tree.peak_size())))
                    batch_sizes.extend(sizes)
            results.append(carried)
        data = results[0] if len(results) == 1 else ar.do("concatenate", results, axis=0, like=results[0])
        result = qtn.Tensor(data, inds=(batch_ind, *output_inds))
        if not return_report:
            return result, None
        costs = tuple(PatchRegionCost(self.patches[step], *cost) for step, cost in region_costs.items())
        return result, PatchContractionReport(len(self.patches), costs, tuple(batch_sizes))

    def _contract_separate_batch(self, networks, batch_ind, output_inds, return_report, **options):
        evaluated = [self.contract(tn, output_inds=output_inds, return_report=return_report,
                                   **options) for tn in networks]
        if return_report:
            values, reports = zip(*evaluated, strict=True)
            report = _merge_sweep_reports(reports)
        else:
            values, report = evaluated, None
        arrays = tuple(value.data if isinstance(value, qtn.Tensor) else value for value in values)
        result = qtn.Tensor(ar.do("stack", arrays, axis=0, like=arrays[0]), inds=(batch_ind, *output_inds))
        return (result, report) if return_report else result

    def _contract_stacked_batch(self, networks, output_inds, batch_ind, return_report, *,
                                boundary_groups, boundary_support, validate_cmi, mapped):
        batch_output = (batch_ind, *output_inds)
        schedule = self._sweep_schedule(networks[0], output_inds, boundary_groups, boundary_support, batch_ind)
        arrays, reports = [], []
        for start in range(0, len(networks), self.batch_size):
            chunk = networks[start:start + self.batch_size]
            batched = _stack_aligned_networks(chunk, batch_ind)
            result = self._contract_sweep(
                batched, batch_output, schedule, return_report,
                validate_cmi=validate_cmi, batch_ind=batch_ind, mapped=mapped,
            )
            if return_report:
                result, report = result
                reports.append(report)
            arrays.append(result.data)
        data = arrays[0] if len(arrays) == 1 else ar.do("concatenate", arrays, axis=0, like=arrays[0])
        return qtn.Tensor(data, inds=batch_output), _merge_sweep_reports(reports) if reports else None

    def contract_batch(self, networks, *, output_inds=(), batch_ind="_patch_batch", return_report=False,
                       boundary_groups=None, boundary_support=None, validate_cmi=True):
        """Run an exact or CMI sweep over aligned networks with identical topology.

        Torch and JAX map each sweep step over chunks of at most ``batch_size``
        networks, reusing JAX-jitted kernels. Other dense backends carry an
        explicit batch index. Symmray batches run individual scalar sweeps and
        stack the results. The return tensor's first index is ``batch_ind``.

        CMI maps fixed covers over the batch. Given multiple candidate covers,
        eager execution batches the probes and groups lanes by the cover they select. Set
        ``validate_cmi=False`` to trace fixed covers on trusted nonnegative inputs.
        """
        if self.boundary not in {"exact", "cmi"}:
            raise ValueError("Vectorized contraction batches require boundary='exact' or 'cmi'")
        if self.boundary != "cmi" and (boundary_groups is not None or boundary_support is not None):
            raise ValueError("Boundary groups and support are only used for CMI boundaries")
        output_inds = tuple(output_inds)
        networks = tuple(networks)
        if not networks:
            raise ValueError("A contraction batch must contain a network")
        first = networks[0]
        self._check_connected_topology(first)
        topology = self._topology(first)
        if any(self._topology(tn) != topology for tn in networks[1:]):
            raise ValueError("Vectorized contraction batches require identical topology")
        if batch_ind in first.ind_map:
            raise ValueError("batch_ind is already an index of the input networks")
        backend = first.backend
        if backend == "symmray":
            if self.boundary == "cmi":
                raise ValueError("CMI boundaries require dense nonnegative real tensors")
            if output_inds:
                raise ValueError("Symmray contraction batches require scalar outputs. "
                                 "Use contract() for open outputs.")
            return self._contract_separate_batch(networks, batch_ind, output_inds, return_report)
        mapped = backend in {"torch", "jax"} and all(ar.infer_backend(t.data) == backend
                                                     for tn in networks for t in tn.tensors)
        if self.boundary == "cmi":
            if boundary_support is not None:
                if not isinstance(boundary_support, Mapping):
                    raise ValueError("boundary_support must map intermediate absorption steps to their boundary data")
                boundary_support = {step: tuple(tensors) for step, tensors in boundary_support.items()}
                if any(batch_ind in tensor.inds for tensors in boundary_support.values() for tensor in tensors):
                    raise ValueError("batch_ind is already an index of the boundary support")
            if boundary_groups is not None:
                if not isinstance(boundary_groups, Mapping):
                    raise ValueError("boundary_groups must map intermediate absorption steps to their boundary data")
                boundary_groups = {
                    step: tuple((tuple(left), tuple(right)) for left, right in covers)
                    for step, covers in boundary_groups.items()
                }
        if self.boundary == "exact" and mapped:
            result, report = self._contract_native_batch(networks, topology, output_inds, batch_ind, return_report)
        else:
            result, report = self._contract_stacked_batch(
                networks, output_inds, batch_ind, return_report, boundary_groups=boundary_groups,
                boundary_support=boundary_support, validate_cmi=validate_cmi, mapped=mapped,
            )
        if any(tn.exponent for tn in networks):
            # Apply each scalar on the lane's device with the same dtype
            # promotion as an individual contraction.
            values = tuple(data * 10**tn.exponent for data, tn in zip(result.data, networks, strict=True))
            result.modify(data=ar.do("stack", values, axis=0, like=result.data))
        return (result, report) if return_report else result
