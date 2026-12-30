"""Shared conversion of physical graph labels to one-dimensional replay positions."""

from .._internal.validation import is_strict_integer, normalize_integer_tuple


def _chain_support(sites, coordinate_to_site, name, *, allow_scalar=False):
    """Resolve each operand independently, preserving the supplied order."""
    if coordinate_to_site is None or is_strict_integer(sites):
        return normalize_integer_tuple(sites, name=name, allow_scalar=allow_scalar)
    try:
        labels = tuple(sites)
    except TypeError:
        return normalize_integer_tuple(sites, name=name, allow_scalar=allow_scalar)
    support = []
    for label in labels:
        if is_strict_integer(label):
            support.append(int(label))
            continue
        coordinate = normalize_integer_tuple(label, name=f"{name} coordinate", allow_scalar=False)
        if coordinate not in coordinate_to_site:
            raise ValueError(f"{name} contains coordinate {coordinate} outside the mapper.")
        support.append(coordinate_to_site[coordinate])
    return tuple(support)


def _lattice_in_chain_order(lattice, coordinate_to_site):
    """Change the site order while retaining the edge and coupling order."""
    if lattice is None:
        return None
    from ..operators import ClusterLattice

    if not isinstance(lattice, ClusterLattice):
        raise TypeError("lattice must be a ClusterLattice.")
    if coordinate_to_site is None:
        return lattice
    chain_sites = tuple(range(len(coordinate_to_site)))
    if set(lattice.sites) == coordinate_to_site.keys():
        chain_sites = tuple(sorted(lattice.sites, key=coordinate_to_site.__getitem__))
    elif set(lattice.sites) != set(chain_sites):
        raise ValueError("lattice.sites must match the mapper's coordinates or chain indices.")
    return ClusterLattice.from_edges(chain_sites, lattice.edges, name=lattice.name)
