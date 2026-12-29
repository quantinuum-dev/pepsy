"""Frozen and reciprocal ZZ fields for equally sized coherent cores."""

from collections import defaultdict

import autoray as ar

from ._arrays import indices
from ._bath import _magnetizations


def _core_z(state, q):
    """Read low bits first, marginalizing each bit before reading the next."""
    batch = len(state)
    prob = abs(state) ** 2
    moments = []
    for _ in range(q):
        pairs = prob.reshape(batch, -1, 2)
        marginal = ar.do("sum", pairs, axis=1)
        moments.append(marginal[:, 0] - marginal[:, 1])
        prob = ar.do("sum", pairs, axis=2)
    return ar.do("stack", moments, axis=1) / prob


def _diagonal(fields):
    """Expand sum_i field_i Z_i without a table of shape (q, 2**q)."""
    energy = ar.do("zeros_like", fields[:, :1])
    for i in range(fields.shape[1]):
        h = fields[:, i : i + 1]
        energy = ar.do("concatenate", (energy + h, energy - h), axis=1)
    return energy


class BatchField:
    """One independent single-spin exterior for each row of the core batch."""

    def __init__(self, bath, regions, neighbors, initial):
        self.q = len(regions[0])
        n = len(neighbors)
        # Group target sites by their number of noninternal neighbors.
        # Each field is one row reduction, avoiding both scatter-add races
        # and padding all rows to the degree of the largest hub.
        groups = defaultdict(list)
        outside = []
        for row, region in enumerate(regions):
            core = set(region)
            destinations = region
            if bath.dynamic:
                exterior = tuple(i for i in range(n) if i not in core)
                outside.append(exterior)
                destinations = region + exterior
                position = {i: row * n + k for k, i in enumerate(destinations)}
            for target, i in enumerate(destinations, start=row * len(destinations)):
                edges = [
                    (position[j] if bath.dynamic else j, coupling)
                    for j, coupling in neighbors[i]
                    if i not in core or j not in core
                ]
                groups[len(edges)].append((target, edges))

        like = initial.real if bath.dynamic else bath.fixed_z
        self.groups = []
        order = [0] * (len(regions) * (n if bath.dynamic else self.q))
        offset = 1  # Position zero is the field at any isolated site.
        for degree, rows in groups.items():
            if not degree:
                continue
            columns, weights = [], []
            for target, edges in rows:
                order[target] = offset
                offset += 1
                for source, coupling in edges:
                    columns.append(source)
                    weights.append(coupling)
            idx = indices(like, columns).reshape(-1, degree)
            self.groups.append((idx, ar.do("stack", weights).reshape(idx.shape)))
        self.order = indices(like, order).reshape(len(regions), -1)
        self.kets = None
        if bath.dynamic:
            self.kets = initial[indices(initial, outside)]
        else:
            self.fixed = _diagonal(self._fields(bath.fixed_z))

    def _fields(self, z):
        z = z.reshape(-1)
        parts = [ar.do("zeros_like", z[:1])]
        for source, weight in self.groups:
            parts.append(ar.do("sum", z[source] * weight, axis=1))
        return ar.do("concatenate", parts)[self.order]

    def advance(self, state, half, scale):
        """Apply a transverse half-step on each side of one reciprocal ZZ layer."""
        if self.kets is None:
            return state * ar.do("exp", (-1j * scale) * self.fixed)

        c, s = ar.do("cos", half), 1j * ar.do("sin", half)
        kets = c * self.kets + s * ar.do("flip", self.kets, axis=2)
        bath_z = _magnetizations(kets.reshape(-1, 2)).reshape(len(state), -1)
        z = ar.do("concatenate", (_core_z(state, self.q), bath_z), axis=1)
        fields = self._fields(z)
        phases = ar.do("exp", (-1j * scale) * fields[:, self.q :])
        kets = kets * ar.do("stack", (phases, phases.conj()), axis=2)
        self.kets = c * kets + s * ar.do("flip", kets, axis=2)
        return state * ar.do("exp", (-1j * scale) * _diagonal(fields[:, : self.q]))
