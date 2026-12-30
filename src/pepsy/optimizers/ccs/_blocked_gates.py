"""Compile the disjoint-block Ising Hamiltonian into local gates and star MPOs."""

from collections import defaultdict
from itertools import product
from math import pi, sqrt

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ._arrays import host_vector, indices
from ._evolution import _walsh
from ._regions import _region_positions


def block_positions(lattice, blocks):
    """Keep both the block order and the bit order chosen by the caller."""
    index = {label: i for i, label in enumerate(lattice.sites)}
    seen = set()
    positions = []
    for block in blocks:
        group = _region_positions(lattice.sites, index, block, "blocks")
        if not group or seen.intersection(group):
            raise ValueError("blocks must be nonempty and disjoint.")
        seen.update(group)
        positions.append(tuple(index[s] for s in block))
    if len(seen) != len(index):
        raise ValueError("blocks must cover every lattice site.")
    return tuple(positions)


def weighted_order(lattice, blocks, bonds):
    """Minimize weighted edge lengths locally, keeping each block intact."""
    n = len(blocks)
    block_of = {label: i for i, block in enumerate(blocks) for label in block}
    source, target = (
        np.asarray([(block_of[a], block_of[b]) for a, b in lattice.edges], dtype=int)
        .reshape(-1, 2)
        .T
    )
    weights = np.abs(host_vector(bonds)).astype(float)

    def cost(order):
        positions = np.argsort(order)
        return float(weights @ np.abs(positions[source] - positions[target]))

    def improve(order):
        # Use deterministic best improvement. Insertions can move one
        # block past a local minimum for adjacent exchanges.
        score = cost(order)
        while True:
            best, best_score = order, score
            for i in range(n):
                rest = order[:i] + order[i + 1 :]
                for j in range(n):
                    if i == j:
                        continue
                    moved = rest[:j] + (order[i],) + rest[j:]
                    value = cost(moved)
                    if value < best_score:
                        best, best_score = moved, value
            if best_score >= score:
                return order, score
            order, score = best, best_score

    original = tuple(range(n))
    order, value = improve(original)
    if n > 2 and value:
        # The Fiedler vector relaxes the discrete placement to a line.
        # Retain the original search on ties or a disconnected graph.
        graph = np.zeros((n, n))
        np.add.at(graph, (source, target), weights)
        graph += graph.T
        vals, vecs = np.linalg.eigh(np.diag(graph.sum(axis=0)) - graph)
        if vals[1] > 1e-12 * vals[-1] and vals[2] - vals[1] > 1e-12 * vals[-1]:
            start = tuple(map(int, np.argsort(vecs[:, 1], kind="stable")))
            other, score = improve(min(start, start[::-1]))
            if score < value:
                order, value = other, score
    return order, cost(original), value


def _min_span(edges, location):
    """Minimize total MPO bond count by assigning each edge to one endpoint."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    # Binary x_e selects the left endpoint. Pay once for the furthest
    # neighbor reached in each direction from a given spin.
    n, m = len(location), len(edges)
    rows, cols, values, upper = [], [], [], []
    ordered = []
    for k, (a, b, _) in enumerate(edges):
        if location[a] > location[b]:
            a, b = b, a
        ordered.append((a, b))
        distance = location[b] - location[a]
        rows.extend((2 * k, 2 * k, 2 * k + 1, 2 * k + 1))
        cols.extend((k, m + a, k, m + n + b))
        values.extend((distance, -1, -distance, -1))
        upper.extend((0, -distance))
    constraints = coo_matrix((values, (rows, cols)), shape=(2 * m, m + 2 * n))
    binary = np.arange(m + 2 * n) < m
    result = milp(
        c=(~binary).astype(float),
        integrality=binary,
        bounds=Bounds(0, np.where(binary, 1, np.inf)),
        constraints=LinearConstraint(constraints, ub=upper),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(f"Star assignment failed: {result.message}")
    return [a if x > 0.5 else b for (a, b), x in zip(ordered, result.x[:m], strict=True)]


def _stars(edges, location, grouping):
    if not edges:
        return ()
    if grouping == "edges":
        return tuple((a, ((b, k),)) for a, b, k in edges)
    groups = defaultdict(list)
    for (a, b, k), center in zip(edges, _min_span(edges, location), strict=True):
        groups[center].append((b if center == a else a, k))
    return tuple((center, tuple(leaves)) for center, leaves in groups.items())


def _parities(d):
    return tuple(i.bit_count() % 2 for i in range(d))


def _symmetric(array, duals):
    """Every open leg carries the parity of its X-basis word, including MPO bonds."""
    import symmray as sr

    return sr.Z2Array.from_dense(
        array,
        index_maps=tuple(map(_parities, array.shape)),
        duals=duals,
        charge=0,
        invalid_sectors="raise",
        tol=0,
    )


def _legs(site, length):
    # Left and right bonds have opposite orientation. Omit open ends.
    return (True,) * (site > 0) + (False,) * (site < length - 1)


class _ParityOperators:
    """Compile the fixed charge routing once for each block dimension."""

    def __init__(self, block):
        import symmray as sr

        d = len(block.eye)
        words = indices(block.eye, np.argsort(_parities(d), kind="stable"))
        self.order = words[:, None], words[None, :]
        self.width = d // 2
        self.layouts = {}
        physical = {0: self.width, 1: self.width}
        for virtual in ((), (True,), (False,), (True, False)):
            legs = tuple(sr.BlockIndex({0: 1, 1: 1}, dual=v) for v in virtual)
            legs += (sr.BlockIndex(physical, dual=False), sr.BlockIndex(physical, dual=True))
            # At an MPO site the incoming and outgoing branch parities
            # determine whether the operator preserves or flips local parity.
            sectors = []
            for prefix in product((0, 1), repeat=len(virtual)):
                for p in (0, 1):
                    q = p ^ (sum(prefix) % 2)
                    sectors.append((prefix + (p, q), p, q))
            self.layouts[virtual] = legs, sectors

    def build(self, matrix, virtual=()):
        import symmray as sr

        legs, sectors = self.layouts[virtual]
        w = self.width
        packed = matrix[self.order].reshape(2, w, 2, w)
        shape = (1,) * len(virtual) + (w, w)
        blocks = {k: packed[p, :, q, :].reshape(shape) for k, p, q in sectors}
        return sr.Z2Array(indices=legs, blocks=blocks, charge=0)


class _Block:
    """Small physical space, with the first spin at the most significant bit."""

    def __init__(self, positions, arrays):
        self.positions = positions
        self.n = len(positions)
        d = 1 << self.n
        words = indices(arrays.sample, d)
        self.xor = words[:, None] ^ words[None, :]
        self.eye = ar.do("eye", d, like=arrays.sample)
        self.signs = arrays.real(
            ar.do("stack", [1 - 2 * ((words >> i) & 1) for i in reversed(range(self.n))], axis=1),
            "signs",
        )
        self.transverse = self.signs.sum(axis=1)
        parity = indices(self.eye, _parities(d))
        self.parity = arrays.real(1 - (parity[:, None] ^ parity[None, :]), "parity")
        self.internal = None
        self.operators = None

    def ket(self, initial):
        if isinstance(initial, str):
            return self.eye[0]
        state = initial[self.positions[0]]
        for i in self.positions[1:]:
            state = (state[:, None] * initial[i]).reshape(-1)
        return _walsh(state, self.n) / sqrt(len(state))

    def in_x_basis(self, exponent):
        # H diag(f) H has entries Walsh(f)[i xor j] / d. Avoid a dense
        # matrix product and keep structural parity zeros exactly zero.
        values = ar.astype(ar.do("exp", exponent), ar.get_dtype_name(self.eye))
        coefficients = _walsh(values, self.n) / len(self.eye)
        return coefficients[self.xor]


class _Star:
    """Eq. 15 in the parity basis of the two MPO branches."""

    def __init__(self, center, leaves, blocks, location, bit, bonds):
        self.blocks = blocks
        self.center = location[center]
        block = blocks[self.center]
        mask = 1 << (block.n - 1 - bit[center])
        self.flip = block.eye[block.xor[mask]]
        self.fields = {}
        for spin, k in leaves:
            j = location[spin]
            self.fields[j] = self.fields.get(j, 0) + bonds[k] * blocks[j].signs[:, bit[spin]]
        support = (*self.fields, self.center)
        self.sites = tuple(range(min(support), max(support) + 1))
        self.template = None

    def _leaf(self, site, angle):
        block = self.blocks[site]
        op = block.in_x_basis(angle * self.fields[site])
        j = site - self.sites[0]
        if block.operators is not None:
            return block.operators.build(op, _legs(j, len(self.sites)))
        even, odd = op * block.parity, op * (1 - block.parity)
        row = ar.do("stack", (even, odd))
        if 0 < j < len(self.sites) - 1:
            row = ar.do("stack", (row, ar.do("stack", (odd, even))))
        return row

    def cached_event(self, angle):
        # Never retain field-dependent arrays or an autograd graph in the
        # template. Each event owns the Tensor objects it modifies.
        if self.template is None:
            from ..mps._star import GAP_TAG

            tensors = []
            for j, site in enumerate(self.sites):
                block = self.blocks[site]
                odd = self.flip if site == self.center else ar.do("zeros_like", block.eye)
                if block.operators is not None:
                    row = block.operators.build(block.eye + odd, _legs(j, len(self.sites)))
                else:
                    row = ar.do("stack", (block.eye, odd))
                    if 0 < j < len(self.sites) - 1:
                        row = ar.do("stack", (row, ar.do("stack", (odd, block.eye))))
                tensors.append(row)
            self.template = qtn.MatrixProductOperator(tensors, sites=self.sites, L=len(self.blocks))
            for site in self.sites:
                if site != self.center and site not in self.fields:
                    self.template[site].add_tag(GAP_TAG)
        mpo = self.template.copy()
        for site in self.fields:
            mpo[site].modify(data=self._leaf(site, angle))
        return ("submpo", mpo, self.sites)

    def event(self, angle, symmetry):
        tensors = []
        for j, site in enumerate(self.sites):
            block = self.blocks[site]
            if site == self.center:
                even, odd = block.eye, self.flip
            elif site in self.fields:
                op = block.in_x_basis(angle * self.fields[site])
                # Conjugating by X parity exchanges the two field signs.
                parity = block.parity
                even = op * parity
                odd = op * (1 - parity)
            else:
                even, odd = block.eye, ar.do("zeros_like", block.eye)
            row = ar.do("stack", (even, odd))
            if 0 < j < len(self.sites) - 1:
                row = ar.do("stack", (row, ar.do("stack", (odd, even))))
            if symmetry:
                row = _symmetric(row, _legs(j, len(self.sites)) + (False, True))
            tensors.append(row)
        mpo = qtn.MatrixProductOperator(tensors, sites=self.sites, L=len(self.blocks))
        return ("submpo", mpo, self.sites)


class BlockHamiltonian:
    """Static Ising tables shared by preparation and real-time evolution."""

    def __init__(self, lattice, positions, bonds, grouping, arrays, symmetry, *, cached=False):
        self.symmetry = symmetry
        self.cached = cached
        self.blocks = tuple(_Block(p, arrays) for p in positions)
        location, bit = {}, {}
        operators = {}
        for j, block in enumerate(self.blocks):
            if cached and symmetry:
                if block.n not in operators:
                    operators[block.n] = _ParityOperators(block)
                block.operators = operators[block.n]
            for k, i in enumerate(block.positions):
                location[i], bit[i] = j, k
        index = {label: i for i, label in enumerate(lattice.sites)}
        external = []
        for k, (a, b) in enumerate(lattice.edges):
            i, j = index[a], index[b]
            if location[i] != location[j]:
                external.append((i, j, k))
                continue
            block = self.blocks[location[i]]
            term = bonds[k] * block.signs[:, bit[i]] * block.signs[:, bit[j]]
            block.internal = term if block.internal is None else block.internal + term
        groups = _stars(external, location, grouping)
        self.stars = tuple(
            _Star(center, leaves, self.blocks, location, bit, bonds) for center, leaves in groups
        )
        self.star_edges = tuple(tuple(k for _, k in leaves) for _, leaves in groups)

    def initial_state(self, initial):
        kets = [b.ket(initial) for b in self.blocks]
        if not self.symmetry:
            return qtn.MPS_product_state(kets)
        tensors = []
        for i, ket in enumerate(kets):
            legs = _legs(i, len(kets))
            data = ket.reshape((1,) * len(legs) + (len(ket),))
            tensors.append(_symmetric(data, legs + (False,)))
        return qtn.MatrixProductState(tensors)

    def gates(self, gamma, scale, dt, *, imaginary=False, reverse=False):
        time = (pi if imaginary else 1j * pi) * dt
        angle = -2 * time * scale
        first, last = [], []
        for i, block in enumerate(self.blocks):
            half = ar.do("exp", time * gamma * block.transverse) * block.eye
            gate = half
            if block.internal is not None:
                gate = block.in_x_basis(angle * block.internal) * ar.do("diagonal", half)[None, :]
            if block.operators is not None:
                gate, half = block.operators.build(gate), block.operators.build(half)
            elif self.symmetry:
                gate = _symmetric(gate, (False, True))
                half = _symmetric(half, (False, True))
            first.append((gate, (i,)))
            last.append((half, (i,)))
        stars = reversed(self.stars) if reverse else self.stars
        events = (
            star.cached_event(angle) if self.cached else star.event(angle, self.symmetry)
            for star in stars
        )
        return [*first, *events, *reversed(last)]
