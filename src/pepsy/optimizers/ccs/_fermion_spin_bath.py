"""Nested interval expansion with one mobile spin species in the exterior."""

from collections import Counter
from math import comb

import numpy as np

from pepsy._internal.validation import normalize_integer

from ._fermion_sector import evolve_region, exchange_spins, restrict_circuit


def _intervals(size, width):
    """Signed open cover in half-open coordinates, including intersections."""
    for start in range(size - width + 1):
        yield (start, start + width), 1
        if start and width > 1:
            yield (start, start + width - 1), -1


def _check_intervals(sim):
    sites = sim.lattice.sites
    if {frozenset(e) for e in sim.lattice.edges} != {frozenset(e) for e in zip(sites, sites[1:])}:
        raise ValueError("Expected an open chain in site order.")
    cover = {tuple(range(*span)): w for span, w in _intervals(len(sites), sim.core_size)}
    if sim._weights != cover:
        raise ValueError("Expected the complete interval cover.")


def density_cover(sim, density_width):
    """Build the wider signed cover in the original circuit's site order."""
    width = normalize_integer(density_width, name="density_width")
    size = len(sim._initial)
    if not sim.core_size < width <= size:
        raise ValueError("density_width must exceed core_size and fit the chain.")
    _check_intervals(sim)
    return {tuple(range(*span)): weight for span, weight in _intervals(size, width)}


def _placements(sim, dt, depth):
    width, size = sim.core_size, len(sim._initial)
    _check_intervals(sim)
    if width < 2 or not 1 <= depth <= size - width:
        raise ValueError("Require core_size >= 2 and 1 <= bath_sites <= sites - core_size.")
    if sim._storage != "native":
        raise ValueError("A spin bath requires native storage.")

    # Equal weight for each depth. Interior windows at consecutive depths
    # cancel exactly. Depth zero is handled by the ordinary overlap solver.
    outer = Counter()
    for length in range(width + 1, width + depth + 1):
        for span, weight in _intervals(size, length):
            outer[span] += weight

    layers, interaction = sim._circuit(dt)
    fillings = tuple(sum(bits) / size for bits in zip(*sim._initial))
    placements = {}
    for (a, b), weight in outer.items():
        if not weight:
            continue
        circuit = restrict_circuit(sim._initial, range(a, b), layers, interaction)
        for swap, oriented in enumerate((circuit, exchange_spins(circuit))):
            for (left, right), sign in _intervals(b - a, width):
                # Internally the long leg is always up. Exchange both the
                # ordered gates and the destination modes for the other leg.
                bath = (left, right, fillings[1 - swap])
                placements.setdefault((oriented, bath), []).append((a, swap, sign * weight))
    return placements


def spin_bath_covariances(sim, dt, reads, bath_sites, density_width):
    """Average connected moments before any independent density correction."""
    depth = normalize_integer(bath_sites, name="bath_sites")
    placements = _placements(sim, dt, depth)
    # Check every mobile sector before allocating even the depth-zero ket.
    largest = 0
    for (initial, _, _), (left, right, _) in placements:
        up, down = zip(*initial)
        amplitudes = comb(len(up), sum(up)) * comb(right - left, sum(down[left:right]))
        largest = max(largest, amplitudes)
    if largest > sim._cap:
        raise ValueError(
            f"Largest bath sector needs {largest} amplitudes, exceeding max_sector_size={sim._cap}."
        )

    base, densities = sim._overlap(dt, reads, density_width)
    covariances = {s: row.covariance for s, row in base.items()}
    for (circuit, bath), targets in placements.items():
        left, right, _ = bath
        active = np.r_[0 : 2 * len(circuit[0]) : 2, 2 * left + 1 : 2 * right : 2]
        source = np.ix_(active, active)
        destinations = []
        for offset, swap, sign in targets:
            modes = 2 * offset + (active ^ swap)
            destinations.append((np.ix_(modes, modes), sign / 2))
        for s, (mean, joint) in evolve_region(
            circuit,
            reads,
            sim.formula == "mirrored",
            device=sim._device,
            dtype=sim._dtype,
            bath=bath,
        ):
            connected = joint[source] - np.outer(mean[active], mean[active])
            for pairs, weight in destinations:
                covariances[s][pairs] += weight * connected

    info = dict(
        estimator="spin-bath",
        bath_sites=depth,
        distinct_bath_circuits=len(placements),
        statevector_bytes=max(
            base[reads[-1]].info["statevector_bytes"], largest * np.dtype(sim._dtype).itemsize
        ),
    )
    for covariance in covariances.values():
        covariance /= depth + 1
    return base, covariances, densities, info
