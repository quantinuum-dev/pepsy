"""Build and share tensor-network patch geometry independently of contraction."""

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping
from functools import cache
from itertools import chain, product
from math import log2
from threading import RLock

from .._internal.validation import is_strict_integer, normalize_integer, normalize_integer_tuple


def _incidence(tn, positions):
    return frozenset(tuple(sorted(positions[tid] for tid in tids))
                     for tids in tn.ind_map.values() if len(tids) > 1)


def _connected_neighbors(incidence):
    by_site = defaultdict(list)
    for bond in incidence:
        for site in bond:
            by_site[site].append(bond)

    @cache
    def neighbors(site):
        return frozenset().union(*by_site[site])

    return neighbors


def _connected_level(count, neighbors, previous, remaining):
    if not previous:
        if remaining is not None and count > remaining:
            raise ValueError("Connected region count exceeds max_regions")
        return tuple(frozenset((site,)) for site in range(count))

    regions = {}
    for region in previous:
        adjacent = set().union(*(neighbors(site) for site in region))
        for site in sorted(adjacent - region):
            regions[region | {site}] = None
            if remaining is not None and len(regions) > remaining:
                raise ValueError("Connected region count exceeds max_regions")
    return tuple(regions)


def _region_limits(count, size, max_regions):
    size = normalize_integer(size, name="max_region_size")
    if size < 1:
        raise ValueError("max_region_size must be positive")
    if max_regions is not None:
        max_regions = normalize_integer(max_regions, name="max_regions")
        if max_regions < 1:
            raise ValueError("max_regions must be positive")
    return min(size, count), max_regions


def _uses_graph_order(tn, coordinates, tensor_order):
    return tensor_order is not None or (
        coordinates is None and not all(callable(getattr(tn, attr, None))
                                        for attr in ("gen_site_coos", "site_tag"))
    )


def _lattice_coordinates(tn, tids, coordinates):
    if coordinates is None:
        coordinates = {}
        for coordinate in tn.gen_site_coos():
            for tid in tn.tag_map.get(tn.site_tag(*coordinate), ()):
                if tid in coordinates:
                    raise ValueError("A tensor has multiple lattice site tags; supply coordinates explicitly")
                coordinates[tid] = coordinate
    if not isinstance(coordinates, Mapping) or set(coordinates) != tn.tensor_map.keys():
        raise ValueError("coordinates must map every tensor id of a nonempty network to a lattice site")
    coords = tuple(normalize_integer_tuple(coordinates[tid], name="coordinate", allow_scalar=False)
                   for tid in tids)
    dimensions = {len(site) for site in coords}
    if len(dimensions) != 1 or 0 in dimensions:
        raise ValueError("coordinates must have a common positive dimension")
    return coords


def _window_axes(value, ndim, name):
    sizes = ((int(value),) * ndim if is_strict_integer(value)
             else normalize_integer_tuple(value, name=name, allow_scalar=False))
    if len(sizes) != ndim or any(size < 1 for size in sizes):
        raise ValueError(f"{name} must supply a positive size for each of the {ndim} axes")
    return sizes


def _window_shapes(value, ndim):
    """Accept one width, one axis tuple or an ordered family of axis tuples."""
    if isinstance(value, Iterable):
        value = tuple(value)
        if value and all(isinstance(v, Iterable) and not isinstance(v, str) for v in value):
            return tuple(dict.fromkeys(_window_axes(v, ndim, "window_shape") for v in value))
    return (_window_axes(value, ndim, "window_shape"),)


def _sliding_patches(coords, window_shape, stride, periodic):
    starts = []
    for positions, width, step, wrap in zip(zip(*coords, strict=True), window_shape, stride,
                                            periodic, strict=True):
        lo, end = min(positions), max(positions) - width + 1
        if end < lo:
            raise ValueError("window_shape must fit within the lattice extent")
        period = max(positions) - lo + 1 if wrap else 0
        origins = list(range(lo, lo + period if wrap else end + 1, step))
        if not wrap and origins[-1] != end:
            origins.append(end)
        starts.append((origins, period))

    windows = defaultdict(set)
    for pos, site in enumerate(coords):
        covering = []
        for (origins, period), x, width in zip(starts, site, window_shape, strict=True):
            options = origins[bisect_right(origins, x - width):bisect_right(origins, x)]
            if period:
                options += origins[bisect_right(origins, x + period - width):]
            covering.append(options)
        for origin in product(*covering):
            windows[origin].add(pos)
    for origin in sorted(windows):
        yield frozenset(windows[origin])


def _window_cover(coords, shapes, stride, periodic):
    # An orientation may fill a gap in another. Coverage and intersection
    # counting both apply to the union of all translated supports.
    patches = tuple(dict.fromkeys(patch for shape in shapes
                                  for patch in _sliding_patches(coords, shape, stride, periodic)))
    if len(frozenset().union(*patches)) != len(coords):
        raise ValueError("Sliding windows leave tensors uncovered; reduce stride or increase window_shape")
    return patches


def _disjoint_patches(coords, shape):
    # Anchoring the last full window at the far edge would count sites twice.
    # Keep partial edge blocks and skip empty blocks on lattices with holes.
    start = tuple(map(min, zip(*coords, strict=True)))
    blocks = defaultdict(set)
    for pos, site in enumerate(coords):
        key = tuple((x - lo) // width for x, lo, width in zip(site, start, shape, strict=True))
        blocks[key].add(pos)
    return tuple(frozenset(blocks[key]) for key in sorted(blocks))


def _graph_sweep_order(count, links):
    """Greedily grow a connected prefix with a small weighted cut."""
    incidents = tuple(sites for sites, _ in links)
    remaining = [len(sites) for sites in incidents]
    weights = [log2(max(1, dim)) for _, dim in links]
    bonds = [[] for _ in range(count)]
    for ix, sites in enumerate(incidents):
        for site in sites:
            bonds[site].append(ix)
    pending = set(range(count))
    frontier = set()

    def priority(site):
        # Opening an index increases the cut volume. A hyperedge closes
        # only when the last incident tensor has been absorbed.
        change = sum(-weights[ix] if remaining[ix] == 1 else weights[ix]
                     for ix in bonds[site] if remaining[ix] == 1 or ix not in frontier)
        return change, site

    order = []
    while pending:
        adjacent = set().union(*(incidents[ix] for ix in frontier)) & pending
        site = min(adjacent or pending, key=priority)
        pending.remove(site)
        order.append(site)
        for ix in bonds[site]:
            remaining[ix] -= 1
            if remaining[ix]:
                frontier.add(ix)
            else:
                frontier.remove(ix)
    return tuple(order)


def _network_positions(tn):
    tids = tuple(tn.tensor_map)
    if not tids:
        raise ValueError("Patch geometry requires a nonempty tensor network")
    return tids, {tid: i for i, tid in enumerate(tids)}


def _with_tensor_ids(tids, patches):
    if all(type(tid) is int and tid == pos for pos, tid in enumerate(tids)):
        return tuple(patches)
    resolve = tids.__getitem__
    return tuple(frozenset(map(resolve, patch)) for patch in patches)


class PatchGeometryCache:
    """A bounded cache for connected supports, graph orders and patch windows.

    Cache entries use ordered tensor positions. Independently built networks
    with the same positional topology can reuse geometry after tensor IDs or
    index labels change. The cache holds no arrays, numerical results, or
    contraction paths. Share one instance between patch factories to reuse it.

    ``max_entries`` bounds stored entries. ``max_cached_memberships`` also
    bounds tensor positions stored in keys and geometry. An oversized entry
    can be returned without retaining it. Use zero entries to disable reuse.
    """

    def __init__(self, *, max_entries=32, max_cached_memberships=500_000):
        self._max_entries = normalize_integer(max_entries, name="max_entries")
        self._max_memberships = normalize_integer(max_cached_memberships, name="max_cached_memberships")
        if self._max_entries < 0 or self._max_memberships < 0:
            raise ValueError("Cache limits must be nonnegative")
        self._entries = OrderedDict()
        self._memberships = 0
        self._hits = self._misses = 0
        self._lock = RLock()

    def _get(self, key):
        if key not in self._entries:
            self._misses += 1
            return None
        self._entries.move_to_end(key)
        self._hits += 1
        return self._entries[key][0]

    def _store(self, key, value, memberships):
        if self._max_entries == 0 or memberships > self._max_memberships:
            return
        if key in self._entries:
            self._memberships -= self._entries.pop(key)[1]
        self._entries[key] = value, memberships
        self._memberships += memberships
        while len(self._entries) > self._max_entries or self._memberships > self._max_memberships:
            _, (_, removed) = self._entries.popitem(last=False)
            self._memberships -= removed

    def cache_info(self):
        """Report retained entries, memberships, and lookup counts."""
        with self._lock:
            return {"entries": len(self._entries), "cached_memberships": self._memberships,
                    "hits": self._hits, "misses": self._misses}

    def clear(self):
        """Release retained geometry and reset lookup statistics."""
        with self._lock:
            self._entries.clear()
            self._memberships = self._hits = self._misses = 0

    def _region_levels(self, count, incidence, size, max_regions, verify=None):
        key = ("connected", count, incidence)
        saved = self._get(key) or ()
        levels = list(saved[:size])
        emitted = 0
        for level_size, regions in enumerate(levels, start=1):
            emitted += len(regions)
            if max_regions is not None and emitted > max_regions:
                raise ValueError("Connected region count exceeds max_regions")
            if verify is not None:
                verify(level_size, regions)

        neighbors = None
        while len(levels) < size and (not levels or levels[-1]):
            # Expand shared-index incidence only for visited sites, avoiding
            # a full clique for a large hyperedge before the discovery cap.
            if levels and neighbors is None:
                neighbors = _connected_neighbors(incidence)
            remaining = None if max_regions is None else max_regions - emitted
            regions = _connected_level(count, neighbors, levels[-1] if levels else (), remaining)
            levels.append(regions)
            emitted += len(regions)
            if verify is not None:
                verify(len(levels), regions)

        if len(levels) > len(saved):
            memberships = sum(map(len, incidence)) + sum(i * len(level) for i, level in enumerate(levels, 1))
            self._store(key, tuple(levels), memberships)
        return levels

    def connected_regions(self, tn, max_region_size, *, max_regions=None):
        """Return all connected supports through the requested size, in tensor IDs."""
        tids, positions = _network_positions(tn)
        size, limit = _region_limits(len(tids), max_region_size, max_regions)
        incidence = _incidence(tn, positions)
        with self._lock:
            levels = self._region_levels(len(tids), incidence, size, limit)
        return _with_tensor_ids(tids, chain.from_iterable(levels))

    def _graph_coordinates(self, tn, tids, positions, tensor_order):
        if tensor_order is None:
            links = tuple(sorted((tuple(sorted(positions[tid] for tid in sites)), tn.ind_size(ix))
                                 for ix, sites in tn.ind_map.items() if len(sites) > 1))
            key = ("order", len(tids), links)
            order = self._get(key)
            if order is None:
                order = _graph_sweep_order(len(tids), links)
                self._store(key, order, len(tids) + sum(len(sites) for sites, _ in links))
        else:
            tensor_order = tuple(tensor_order)
            if len(tensor_order) != len(tids) or set(tensor_order) != positions.keys():
                raise ValueError("tensor_order must be a permutation of the tensor IDs")
            order = tuple(positions[tid] for tid in tensor_order)
        coords = [None] * len(tids)
        for i, site in enumerate(order):
            coords[site] = (i,)
        return tuple(coords)

    def _check_coverage(self, window_key, patches, count, incidence, size, limit, coordinates_weight):
        key = ("coverage", window_key, incidence)
        verified_size, counts = self._get(key) or (0, ())
        if size <= verified_size:
            # Honor a later discovery cap even if the underlying region lists
            # have been evicted since this coverage check.
            if limit is not None and sum(counts[:size]) > limit:
                raise ValueError("Connected region count exceeds max_regions")
            return
        by_site = None

        def verify(level_size, regions):
            nonlocal by_site
            if level_size <= verified_size:
                return
            if by_site is None:
                by_site = defaultdict(set)
                for i, patch in enumerate(patches):
                    for site in patch:
                        by_site[site].add(i)
            for region in regions:
                if not set.intersection(*(by_site[site] for site in region)):
                    raise ValueError("Sliding windows leave a connected region uncovered; "
                                     "reduce stride or increase window_shape")

        levels = self._region_levels(count, incidence, size, limit, verify)
        counts = tuple(map(len, levels))
        self._store(key, (size, counts), coordinates_weight + sum(map(len, incidence)) + len(counts))

    def sliding_windows(self, tn, window_shape, *, stride=None, coordinates=None, periodic=False,
                        tensor_order=None, cover_region_size=None, max_regions=None, block_shape=None):
        """Return translated windows or a disjoint tiling when block_shape is set.

        A sequence of shapes shares a stride and one coverage check. The
        default stride is one for windows and the full width for blocks.
        A tiling requires one matching window, stride and block size.
        """
        tids, positions = _network_positions(tn)
        if max_regions is not None and cover_region_size is None:
            raise ValueError("max_regions bounds the cover_region_size check; supply cover_region_size")
        if tensor_order is not None and coordinates is not None:
            raise ValueError("Supply either coordinates or tensor_order")
        with self._lock:
            if _uses_graph_order(tn, coordinates, tensor_order):
                coords = self._graph_coordinates(tn, tids, positions, tensor_order)
            else:
                coords = _lattice_coordinates(tn, tids, coordinates)
            ndim = len(coords[0])
            if isinstance(periodic, bool):
                periodic = (periodic,) * ndim
            if (not isinstance(periodic, (tuple, list)) or len(periodic) != ndim
                    or not all(isinstance(x, bool) for x in periodic)):
                raise ValueError("periodic requires a bool or one bool per axis")
            periodic = tuple(periodic)
            shapes = _window_shapes(window_shape, ndim)
            tiled = block_shape is not None
            if stride is None:
                stride = shapes[0] if tiled else 1
            strides = _window_axes(stride, ndim, "stride")
            if tiled:
                if any(periodic):
                    raise ValueError("Disjoint blocks do not support periodic windows")
                if len(shapes) != 1:
                    raise ValueError("Disjoint blocks require a single window_shape")
                shape = shapes[0]
                # The inferred block shape may be the same one-shot iterable.
                if block_shape is not window_shape:
                    block_shape = _window_axes(block_shape, ndim, "block_shape")
                else:
                    block_shape = shape
                if strides != shape or block_shape != shape:
                    raise ValueError("Disjoint blocks require block_shape and stride to match window_shape")
            key = ("blocks" if tiled else "windows", coords, shapes, strides, periodic)
            coordinates_weight = len(tids) * ndim
            patches = self._get(key)
            if patches is None:
                patches = (_disjoint_patches(coords, shapes[0]) if tiled
                           else _window_cover(coords, shapes, strides, periodic))
                self._store(key, patches, coordinates_weight + sum(map(len, patches)))
            if cover_region_size is not None:
                size, limit = _region_limits(len(tids), cover_region_size, max_regions)
                self._check_coverage(key, patches, len(tids), _incidence(tn, positions),
                                     size, limit, coordinates_weight)
        return _with_tensor_ids(tids, patches)


_DEFAULT_PATCH_GEOMETRY_CACHE = PatchGeometryCache()
