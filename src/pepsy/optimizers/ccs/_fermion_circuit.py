"""Logical Fermi-Hubbard schedules shared by sector and native gate evolution."""

from collections.abc import Mapping

import numpy as np

from pepsy.tensors.symmetric import _edge_angle_parameter, _edge_parameter, _node_parameter

from ._model import _peps_sites


def parameters(lattice, value, name):
    """Resolve real model parameters once, in their physical orientation."""
    size = len(lattice.sites if name == "U" else lattice.edges)
    if callable(value) or isinstance(value, Mapping):
        if name == "U":
            value = [_node_parameter(value, site) for site in lattice.sites]
        else:
            lookup = _edge_angle_parameter if name == "peierls_angle" else _edge_parameter
            value = [lookup(value, i, j) for i, j in lattice.edges]
    values = np.asarray(value)
    if (
        values.dtype.kind not in "iuf"
        or values.shape not in ((), (size,))
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"{name} must be a finite real scalar or a vector of length {size}.")
    return np.broadcast_to(values, (size,)).astype(float)


def _square_order(lattice):
    """Track the columns in the snake swap network of Alam et al., App. D.2."""
    if lattice.name != "square" or not all(
        isinstance(p, tuple) and len(p) == 2 for p in lattice.sites
    ):
        raise ValueError("formula='square' requires an open square lattice.")
    nx, ny = (1 + max(axis) for axis in zip(*lattice.sites))
    # Keep the original edge direction for its Peierls phase. Swaps only
    # determine chronology. The simulation itself stays in logical modes.
    pending = {frozenset(edge): k for k, edge in enumerate(lattice.edges)}
    columns = list(range(nx))
    order = []

    def emit(i, j):
        k = pending.pop(frozenset((i, j)), None)
        if k is not None:
            order.append(k)

    def vertical():
        for y in range(ny - 1):
            x = columns[-1 if y % 2 == 0 else 0]
            emit((x, y), (x, y + 1))

    vertical()
    for layer in range(2 * nx):
        for x in range(layer % 2, nx - 1, 2):
            a, b = columns[x : x + 2]
            if abs(a - b) == 1:
                for y in range(ny):
                    emit((a, y), (b, y))
            columns[x : x + 2] = b, a
        if layer % 2 == nx % 2:
            vertical()
        if not pending:
            break
    if pending or len(order) != (nx - 1) * ny + nx * (ny - 1):
        raise ValueError("formula='square' requires an open square lattice.")
    return order


def hopping_layers(lattice, formula, t, peierls_angle):
    """Return pre/post-interaction hopping parameters in physical gate order."""
    index = {site: k for k, site in enumerate(lattice.sites)}
    edges = [(index[i], index[j]) for i, j in lattice.edges]
    strengths = parameters(lattice, t, "t")
    phases = parameters(lattice, peierls_angle, "peierls_angle")
    if formula == "mirrored":
        if len(edges) != len(index) - 1 or any(abs(i - j) != 1 for i, j in edges):
            raise ValueError("formula='mirrored' requires an open chain in site order.")
        # Short hops in the pair-interleaved encoding (Hartnett et al.
        # Eqs. S.3-S.7) are up on even bonds and down on odd bonds.
        short, long = [], []
        for (i, j), value, phi in zip(edges, strengths, phases):
            pair = (value, 0.0) if min(i, j) % 2 == 0 else (0.0, value)
            short.append((i, j, pair, phi))
            long.append((i, j, pair[::-1], phi))
        return short, long
    if formula == "first-order":
        forward = [
            (i, j, (value, value), phi) for (i, j), value, phi in zip(edges, strengths, phases)
        ]
        return forward, []
    if formula not in ("symmetric", "square"):
        raise ValueError("Use 'symmetric', 'mirrored', 'square' or 'first-order' for formula.")
    order = _square_order(lattice) if formula == "square" else range(len(edges))
    forward = [(*edges[k], (strengths[k] / 2,) * 2, phases[k]) for k in order]
    return forward, forward[::-1]


def native_gates(sim, dt, steps, fermion, format):
    """Build a native stream without projecting or inserting explicit parity strings."""
    from pepsy.tensors import Fermion, SymGateStream

    if fermion is None:
        fermion = Fermion(spinful=True, symmetry="U1U1")
    if not isinstance(fermion, Fermion) or not fermion.spinful:
        raise TypeError("Use a spinful Fermion.")
    if format not in ("mps", "peps"):
        raise ValueError("format must be 'mps' or 'peps'.")
    targets = (
        _peps_sites(sim.lattice, sim._coordinates)
        if format == "peps"
        else range(len(sim.lattice.sites))
    )
    layers = [
        [
            (fermion.hopping_gate(dt, t=pair, peierls_angle=phi), (targets[i], targets[j]))
            for i, j, pair, phi in layer
        ]
        for layer in sim._layers
    ]
    onsite = [
        (fermion.interaction_gate(dt, U=value), targets[i])
        for i, value in enumerate(sim._interaction)
    ]
    mirrored = sim.formula == "mirrored"
    entries = []
    for depth in range(steps):
        k = depth % 2 if mirrored else 0
        entries.extend(layers[k])
        entries.extend(onsite)
        entries.extend(layers[1 - k])
    first_order = sim.formula == "first-order" or (mirrored and steps % 2)
    return SymGateStream(entries, dt=dt, order=1 if first_order else 2)
