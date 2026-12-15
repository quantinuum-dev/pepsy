"""Physical-region inventories for Pauli-MPO DMT."""

from functools import lru_cache
import json
from numbers import Integral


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
    max_clusters=100_000, required_supports=None,
):
    """Return physical square-lattice regions as tuples of MPO site indices.

    ``region_size=ell`` means every connected region of exactly ``ell``
    spins (default three), including straight, bent, branched and cyclic
    shapes. Connectivity uses physical nearest-neighbor edges, not chain
    distance. ``max_clusters`` bounds the intermediate inventory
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
        regions = tuple(sorted(tuple(sorted(indices[lattice.sites[i]] for i in region))
                               for region in plan.index_clusters if len(region) == size))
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
    kept, sets = [], []
    for region in ordered:
        sites = set(region)
        if not any(sites <= parent for parent in sets):
            kept.append(region)
            sets.append(sites)
    return tuple(sorted(kept))
