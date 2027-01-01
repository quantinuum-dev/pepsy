"""Physical-region inventories for Pauli-MPO DMT."""

from collections import Counter
from functools import lru_cache
from itertools import product
import json
from numbers import Integral, Real


def _reserve_rank(max_bond, fraction):
    """Round a requested fraction up identically in planning and live splits."""
    from fractions import Fraction
    import math

    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not 0 <= fraction <= 1:
        raise ValueError("tier_reserve_fraction must be a real number between 0 and 1.")
    # Rounding the binary product can turn 0.07 * 100 into 7.000000000000001.
    return math.ceil(int(max_bond) * Fraction(str(fraction)))


def _tier_groups(regions, region_tiers, nsites, constraint_mode):
    """Keep each optional group distinct for remapping and cumulative protection."""
    try:
        groups = iter(region_tiers)
    except TypeError as exc:
        raise ValueError("region_tiers must be a sequence of region groups.") from exc
    for group in groups:
        if not regions or constraint_mode != "strict":
            raise ValueError("region_tiers requires explicit mandatory regions and strict constraints.")
        extra = _normalize_regions(group, nsites)
        if not extra:
            raise ValueError("Each entry in region_tiers must contain regions.")
        yield extra


def _tier_limits(max_bond, fraction, string_limit, *, has_tiers, preplanned):
    reserve = _reserve_rank(max_bond, fraction)
    if reserve and not has_tiers:
        raise ValueError("tier_reserve_fraction requires optional region_tiers.")
    if string_limit is not None:
        if (not has_tiers or isinstance(string_limit, bool)
                or not isinstance(string_limit, Integral) or string_limit < 1):
            raise ValueError("tier_string_limit requires a positive integer and region_tiers.")
        if not preplanned:
            raise ValueError("tier_string_limit requires preplanned smallest or min_cover tiers.")
    return reserve


def complete_dmt_regions(nsites, regions, *, required):
    """Cover explicit required supports without retaining contained requests.

    All sites are MPO storage positions. The returned maximal inventory
    preserves every input region and required support by partial tracing;
    overlapping parents do not imply protection of their union. Supply the
    default chain triples explicitly if those are also required.
    """
    if isinstance(nsites, bool) or not isinstance(nsites, Integral) or nsites < 1:
        raise ValueError('nsites must be a positive integer.')
    try:
        combined = tuple(regions) + tuple(required)
    except TypeError as exc:
        raise ValueError('regions and required must be iterables of site sequences.') from exc
    return _maximal_regions(_normalize_regions(combined, int(nsites)))


def select_dmt_regions(nsites, regions, *, required):
    """Select a deterministic greedy cover of requested measurement supports.

    Candidates and supports use MPO storage positions. Candidates may be
    connected ell-spin regions from ``square_lattice_dmt_regions``; selection
    keeps their original shape/size. Every required support must be contained
    in one selected parent. This minimizes neither numerical protected rank
    nor globally optimal cover size. Empty requirements select no regions.
    """
    if isinstance(nsites, bool) or not isinstance(nsites, Integral) or nsites < 1:
        raise ValueError("nsites must be a positive integer.")
    candidates = _normalize_regions(regions, int(nsites), allow_empty=True)
    supports = _normalize_regions(required, int(nsites), allow_empty=True)
    if candidates is None or supports is None:
        raise ValueError("regions and required must be explicit iterables.")
    return _select_region_cover(candidates, supports)


@lru_cache(maxsize=128)
def _select_region_cover(candidates, supports):
    remaining = set(supports)
    covers = {r: {s for s in supports if set(s) <= set(r)} for r in candidates}
    chosen = []
    while remaining:
        best = min(candidates, key=lambda r: (-len(covers[r] & remaining), len(r), r), default=None)
        if best is None or not covers[best] & remaining:
            raise ValueError("No candidate region covers every required support; increase region_size or supply explicit regions.")
        chosen.append(best)
        remaining.difference_update(covers[best])
    return _maximal_regions(chosen)


def square_lattice_dmt_regions(
    lx, ly, *, region_size=3, mapper=None, map_mode="snake", site_order=None, periodic=False,
    max_clusters=100_000, required_supports=None, region_shape=None,
):
    """Return physical square-lattice regions as tuples of MPO site indices.

    ``region_size=ell`` means every connected region of exactly ``ell``
    spins (default three), including straight, bent, branched and cyclic
    shapes. Connectivity uses physical nearest-neighbor edges, not chain
    distance. For triples, ``region_shape="L"`` retains only right-angle
    corners, including wrapped ones. ``max_clusters`` bounds the intermediate inventory
    of connected subsets up to that size; exceeding it raises rather than
    silently omitting regions. An explicit mapper takes precedence over ``map_mode``.
    ``site_order`` optionally maps each MPO storage position to a logical
    site label, like ``MpsOptimizer.logical_order``. The mapper maps lattice
    coordinates to those logical labels. Without ``site_order``, mapper labels
    are MPO positions. ``periodic=True`` wraps both physical axes. The
    result still uses storage positions of an open-chain MPO.
    The result selects preservation constraints, not an evolution schedule.
    Immutable inventories are cached automatically in a bounded in-memory
    cache keyed by canonical JSON geometry, size, mapping, order and budget.
    JSON configurations can be passed as ``**json.loads(config)`` using
    ``map_mode`` and ``site_order`` instead of a mapper object. No evolving
    tensor data or numerical protected bases are cached here.
    ``required_supports`` selects a greedy cover of those storage-index
    supports instead of returning every connected region. Each requested
    support must fit in one connected ell-spin candidate.
    """
    from pepsy.tensors import OneDMap

    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (lx, ly)):
        raise ValueError("lattice dimensions must be positive integers.")
    if (isinstance(region_size, bool) or not isinstance(region_size, Integral)
            or not 1 <= region_size <= lx * ly):
        raise ValueError("region_size must be an integer between one and the lattice site count.")
    if isinstance(max_clusters, bool) or not isinstance(max_clusters, Integral) or max_clusters < 1:
        raise ValueError("max_clusters must be a positive integer.")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be True or False.")
    if region_shape is not None and (region_shape != "L" or region_size != 3 or min(lx, ly) < 2):
        raise ValueError("region_shape='L' requires region_size=3 and two nontrivial axes.")
    if mapper is None:
        mapper = OneDMap(int(lx), int(ly), mode=map_mode)
    if not isinstance(mapper, OneDMap) or mapper.shape != (lx, ly):
        raise ValueError("mapper must be a OneDMap with the requested lattice shape.")
    _, indices = mapper.build()
    nsites = int(lx) * int(ly)
    order = tuple(range(nsites))
    if site_order is not None:
        try:
            order = tuple(site_order)
        except TypeError as exc:
            raise ValueError("site_order must be a permutation of logical site indices.") from exc
        if (len(order) != nsites
                or any(isinstance(i, bool) or not isinstance(i, Integral) for i in order)
                or set(order) != set(range(nsites))):
            raise ValueError("site_order must be a permutation of logical site indices.")
    geometry = dict(
        schema_version=1, lattice="square", shape=[int(lx), int(ly)],
        periodic=periodic, region_size=int(region_size), max_clusters=int(max_clusters),
        logical_sites=[int(indices[x, y]) for x in range(lx) for y in range(ly)],
        site_order=[int(i) for i in order],
    )
    if region_shape is not None:
        geometry["region_shape"] = region_shape
    if required_supports is not None:
        geometry["required_supports"] = _normalize_regions(required_supports, nsites, allow_empty=True)
    return _square_lattice_regions_json(json.dumps(geometry, sort_keys=True, separators=(",", ":")))


@lru_cache(maxsize=128)
def _square_lattice_regions_json(geometry_json):
    """Plan only immutable geometry; tensor-dependent data belongs to each cut."""
    geometry = json.loads(geometry_json)
    lx, ly = geometry["shape"]
    if "required_supports" in geometry:
        required = geometry.pop("required_supports")
        if not required:
            return ()
        # Different measurements share the same connected candidate inventory.
        # Keep support selection outside its geometry-only cache key.
        regions = _square_lattice_regions_json(json.dumps(geometry, sort_keys=True, separators=(",", ":")))
        return select_dmt_regions(lx * ly, regions, required=required)

    from .cluster_plan import ClusterPlan
    from .pepo_dense import ClusterLattice

    size, periodic = geometry["region_size"], geometry["periodic"]
    if size == lx * ly:
        # The connected square graph has exactly one whole-lattice region.
        regions = (tuple(range(lx * ly)),)
    else:
        lattice = ClusterLattice.square(lx, ly, cyclic=(periodic and lx > 1, periodic and ly > 1))
        plan = ClusterPlan(lattice, cluster_size=size, max_clusters=geometry["max_clusters"])
        positions = {logical: position for position, logical in enumerate(geometry["site_order"])}
        indices = {(x, y): positions[geometry["logical_sites"][x * ly + y]]
                   for x in range(lx) for y in range(ly)}
        clusters = (region for region in plan.index_clusters if len(region) == size)
        if geometry.get("region_shape") == "L":
            # Connected triples spanning both physical axes have one turn.
            # Test before mapping to the possibly permuted storage order.
            clusters = (r for r in clusters if all(
                len({lattice.sites[i][axis] for i in r}) == 2 for axis in (0, 1)
            ))
        regions = tuple(sorted(tuple(sorted(indices[lattice.sites[i]] for i in region))
                               for region in clusters))
    return regions


def _normalize_regions(regions, nsites, *, allow_empty=False):
    if regions is None:
        return None
    try:
        regions = tuple(regions)
    except TypeError as exc:
        raise ValueError("regions must be a nonempty iterable of site sequences.") from exc
    if not regions:
        if allow_empty:
            return ()
        raise ValueError("regions must contain at least one region.")
    normalized = set()
    for region in regions:
        try:
            sites = tuple(region)
        except TypeError as exc:
            raise ValueError("each region must be a nonempty sequence of site indices.") from exc
        if not sites or any(isinstance(s, bool) or not isinstance(s, Integral) or not 0 <= s < nsites
                            for s in sites) or len(set(sites)) != len(sites):
            raise ValueError("region sites must be unique integer MPO indices in range.")
        normalized.add(tuple(sorted(int(s) for s in sites)))
    return tuple(sorted(normalized))


def _maximal_regions(regions):
    """Remove contained requests: their densities follow by partial tracing."""
    ordered = sorted(set(regions), key=lambda r: (-len(r), r))
    if not ordered or len(ordered[0]) == len(ordered[-1]):
        return tuple(ordered)
    kept, sets = [], []
    for region in ordered:
        sites = set(region)
        if not any(sites <= parent for parent in sets):
            kept.append(region)
            sets.append(sites)
    return tuple(sorted(kept))


def _memberships(parts):
    """Map each site to a bit mask of the crossing regions containing it."""
    memberships = {}
    for row, sites in enumerate(parts):
        for site in sites:
            memberships[site] = memberships.get(site, 0) | (1 << row)
    return memberships


def _string_weights(memberships, physical_dim):
    """Count nonidentity strings without enumerating their supports or labels."""
    weights = Counter()
    labels = physical_dim - 1
    for mask in memberships.values():
        # Identity keeps existing counts. Each other label starts a string
        # or extends one in every region shared by the old and new sites.
        added = Counter({mask: labels})
        for previous, count in weights.items():
            shared = previous & mask
            if shared:
                added[shared] += labels * count
        weights.update(added)
    return weights


def _cover_flow(crossing, physical_dim, *, count_only=False):
    """Solve the same weighted bipartite cover for planning and live splits."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    # Two strings form a required product exactly when some region contains
    # both supports. Equal membership masks therefore have identical neighbors.
    lm = _memberships(l for l, _ in crossing)
    rm = _memberships(r for _, r in crossing)
    left = _string_weights(lm, physical_dim)
    right = _string_weights(rm, physical_dim)
    # Picking the smaller side of each region is a feasible cover even
    # when *both* whole sides exceed the sparse solver's capacity range.
    # An edge costing more than this bound can never be cut.
    bound = sum(physical_dim ** min(len(l), len(r)) - 1 for l, r in crossing)
    inf = 1 + min(bound, sum(left.values()), sum(right.values()))
    if inf > np.iinfo(np.int32).max:
        raise OverflowError("DMT string cover exceeds the sparse flow capacity range.")
    source, sink = 0, len(left) + len(right) + 1
    li = {s: i for i, s in enumerate(left, 1)}
    ri = {s: i for i, s in enumerate(right, len(left) + 1)}
    arcs = [(source, i, min(inf, left[s])) for s, i in li.items()]
    arcs.extend((i, sink, min(inf, right[s])) for s, i in ri.items())
    arcs.extend((i, j, inf) for l, i in li.items() for r, j in ri.items() if l & r)
    rows, cols, capacities = zip(*arcs)
    graph = csr_matrix((capacities, (rows, cols)), shape=(sink + 1, sink + 1))
    flow = maximum_flow(graph, source, sink)
    if count_only:
        return int(flow.flow_value)
    residual = graph - flow.flow
    residual.eliminate_zeros()
    reached = set(breadth_first_order(residual, source, return_predecessors=False))
    return (lm, {s for s, i in li.items() if i not in reached}), (rm, {s for s, i in ri.items() if i in reached})


def _support_cover(regions, bond, physical_dim, identity_label, *, reverse, supports_only=False):
    """Choose the fewest string endpoints that cover every crossing product.

    A product is protected if either endpoint is selected. Empty strings
    represent the two trace directions and are always added separately.
    Reversing the graph chooses the opposite side on ties.
    """
    import numpy as np

    crossing = []
    if physical_dim == 1:
        return ((),), ((),)
    for region in sorted(regions):
        ls = tuple(i for i in region if i <= bond)
        rs = tuple(i for i in region if i > bond)
        if not ls or not rs:
            continue
        # A single complete bipartite component already gives a lower
        # bound. Check capacity before enumerating exponentially many sets.
        if physical_dim ** min(len(ls), len(rs)) > np.iinfo(np.int32).max:
            raise OverflowError("DMT string cover exceeds the sparse flow capacity range.")
        crossing.append((ls, rs))
    if not crossing:
        return ((),), ((),)
    if len(crossing) == 1:
        # Near the end of a long interval the larger side can contain
        # almost the entire chain. Only expand the chosen side.
        ls, rs = crossing[0]
        take_left = len(ls) < len(rs) or (len(ls) == len(rs) and not reverse)
        sites = ls if take_left else rs
        if supports_only:
            panel = ((), tuple((s, 0) for s in sites))
            return (panel, ((),)) if take_left else (((),), panel)
        strings = ((),) + tuple(
            tuple((s, p) for s, p in zip(sites, digits) if p != identity_label)
            for digits in product(range(physical_dim), repeat=len(sites))
            if any(p != identity_label for p in digits))
        return (strings, ((),)) if take_left else (((),), strings)
    if reverse:
        crossing = [(r, l) for l, r in crossing]
    left, right = _cover_flow(crossing, physical_dim)
    labels = () if supports_only else tuple(i for i in range(physical_dim) if i != identity_label)

    def expand(memberships, selected, side):
        # Extending a string can only remove neighbors. If a prefix was
        # omitted, all its neighbors are covered on the opposite side.
        # No positive-cost extension of it belongs to a minimum cover.
        supports = [((), (1 << len(crossing)) - 1)]
        for site, mask in sorted(memberships.items()):
            if mask in selected:
                supports += [(prefix + (site,), shared) for prefix, previous in supports
                             if (shared := previous & mask) in selected]
        if supports_only:
            # Native panels span every labelling on a support, including
            # all its subsets. Keep the cover costs in physical units.
            maximal = _maximal_regions(sites for sites, _ in supports[1:])
            return ((),) + tuple(tuple((i, 0) for i in sites) for sites in maximal)
        ordered = []
        for support, mask in supports[1:]:
            # The lowest set bit identifies the first containing region.
            row = (mask & -mask).bit_length() - 1
            sites = crossing[row][side]
            for digits in product(labels, repeat=len(support)):
                string = tuple(zip(support, digits))
                lookup = dict(string)
                # Sort by the full first-occurrence labeling, including
                # identities, to preserve the ungrouped column order.
                key = tuple(lookup.get(j, identity_label) for j in sites)
                ordered.append((row, key, string))
        return ((),) + tuple(string for _, _, string in sorted(ordered))

    pair = expand(*left, 0), expand(*right, 1)
    return pair[::-1] if reverse else pair
