"""Physical-region inventories for Pauli-MPO DMT."""

from itertools import combinations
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


def square_lattice_dmt_regions(
    lx, ly, *, kind="plaquettes", mapper=None, map_mode="snake", site_order=None, periodic=False,
):
    """Return physical square-lattice regions as tuples of MPO site indices.

    ``kind`` is ``'plaquettes'``, ``'triples'`` (straight and L-shaped), or
    ``'l_shapes'``. An explicit mapper takes precedence over ``map_mode``.
    ``site_order`` optionally maps each MPO storage position to a logical
    site label, like ``MpsOptimizer.logical_order``. The mapper maps lattice
    coordinates to those logical labels. Without ``site_order``, mapper labels
    are MPO positions. ``periodic=True`` wraps both physical axes. The
    result still uses storage positions of an open-chain MPO.
    The result selects preservation constraints, not an evolution schedule.
    """
    from pepsy.tensors import OneDMap

    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in (lx, ly)):
        raise ValueError("lattice dimensions must be positive integers.")
    if kind not in {"plaquettes", "triples", "l_shapes"}:
        raise ValueError("kind must be 'plaquettes', 'triples', or 'l_shapes'.")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be True or False.")
    if mapper is None:
        mapper = OneDMap(int(lx), int(ly), mode=map_mode)
    if not isinstance(mapper, OneDMap) or mapper.shape != (lx, ly):
        raise ValueError("mapper must be a OneDMap with the requested lattice shape.")
    _, indices = mapper.build()
    if site_order is not None:
        try:
            order = tuple(site_order)
        except TypeError as exc:
            raise ValueError("site_order must be a permutation of logical site indices.") from exc
        nsites = int(lx) * int(ly)
        if (len(order) != nsites
                or any(isinstance(i, bool) or not isinstance(i, Integral) for i in order)
                or set(order) != set(range(nsites))):
            raise ValueError("site_order must be a permutation of logical site indices.")
        positions = {int(logical): position for position, logical in enumerate(order)}
        indices = {coordinate: positions[logical] for coordinate, logical in indices.items()}
    regions = set()
    if kind == "plaquettes":
        if min(lx, ly) >= 2:
            for x in range(lx if periodic else lx - 1):
                for y in range(ly if periodic else ly - 1):
                    x1, y1 = (x + 1) % lx, (y + 1) % ly
                    regions.add(tuple(sorted(indices[p] for p in ((x, y), (x1, y), (x, y1), (x1, y1)))))
    else:
        for x in range(lx):
            for y in range(ly):
                adjacent = ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                if periodic:
                    neighbors = {(a % lx, b % ly) for a, b in adjacent} - {(x, y)}
                else:
                    neighbors = [(a, b) for a, b in adjacent if 0 <= a < lx and 0 <= b < ly]
                for a, b in combinations(neighbors, 2):
                    if kind == "l_shapes" and (a[0] == b[0] or a[1] == b[1]):
                        continue
                    regions.add(tuple(sorted(indices[p] for p in ((x, y), a, b))))
    return tuple(sorted(regions))


def _normalize_regions(regions, nsites):
    if regions is None:
        return None
    try:
        regions = tuple(regions)
    except TypeError as exc:
        raise ValueError("regions must be a nonempty iterable of site sequences.") from exc
    if not regions:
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
