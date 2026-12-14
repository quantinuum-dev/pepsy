"""Explicit fixed-shape fixtures for existing compression regressions.

The public geometry API selects all connected ell-spin regions. These smaller
inventories keep historical arbitrary-support numerical cases independent of
that API and its default size.
"""

from itertools import combinations

from pepsy.operators import square_lattice_dmt_regions
from pepsy.tensors import OneDMap


def fixed_square_regions(lx, ly, *, kind="plaquettes", mapper=None, map_mode="snake",
                         site_order=None, periodic=False):
    # Use the public validator for layout/geometry inputs, not its inventory.
    square_lattice_dmt_regions(lx, ly, region_size=1, mapper=mapper, map_mode=map_mode,
                              site_order=site_order, periodic=periodic)
    mapper = mapper if mapper is not None else OneDMap(lx, ly, mode=map_mode)
    _, labels = mapper.build()
    order = tuple(range(lx * ly)) if site_order is None else tuple(site_order)
    indices = {site: order.index(logical) for site, logical in labels.items()}
    regions = set()
    for x in range(lx):
        for y in range(ly):
            if kind == "plaquettes":
                if min(lx, ly) < 2 or not periodic and (x == lx - 1 or y == ly - 1):
                    continue
                support = ((x, y), ((x + 1) % lx, y), (x, (y + 1) % ly),
                           ((x + 1) % lx, (y + 1) % ly))
                regions.add(tuple(sorted(indices[p] for p in support)))
            else:
                adjacent = ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
                neighbors = ({(a % lx, b % ly) for a, b in adjacent} - {(x, y)} if periodic else
                             {(a, b) for a, b in adjacent if 0 <= a < lx and 0 <= b < ly})
                for a, b in combinations(neighbors, 2):
                    if kind == "l_shapes" and (a[0] == b[0] or a[1] == b[1]):
                        continue
                    regions.add(tuple(sorted(indices[p] for p in ((x, y), a, b))))
    return tuple(sorted(regions))
