"""Exact MPS and density MPO patch targets for a symmetric Ising step."""

from functools import lru_cache, reduce

import cotengra as ctg
import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer, normalize_integer_tuple
from ..backends.convert import _check_backend_condition, _dense_backend_arrays
from ..tensors.contractions import build_optimizer
from .circuit_lightcone import _positive_real_condition


@lru_cache(maxsize=8)
def _basis_pairs(width):
    bits = (np.arange(2**width)[:, None] >> np.arange(width - 1, -1, -1)) & 1
    return bits.repeat(len(bits), axis=0), np.tile(bits, (len(bits), 1))


class IsingLightCone:
    """Compile exact RDM readouts for ``Rx @ ZZ @ Rx`` on a physical graph.

    The onsite operator is ``exp(-1j * x_angle * X)`` on either side of
    the commuting layer ``prod(exp(-1j * zz_angle * Z_i Z_j))``. Edge and
    patch indices refer to the input MPO's site order, including any periodic
    seams. Calling the plan returns normalized RDMs in the given patch order.

    The input is an open-boundary, dense NumPy, Torch or JAX qubit MPS or density MPO. Only the patch
    matrices are materialized. The normalized RDMs can be passed to
    ``DensityFit.run(..., rdm_targets=...)`` as fixed optimization data.

    ``contraction_opt`` selects the exact Cotengra path optimizer and defaults
    to a reusable hyper-optimizer, with a cheap greedy search for product MPOs.
    Compiled expressions are cached by topology and bond shape. Trace intervals
    and boundary transfers are rebuilt from the current MPO and shared across
    patches within each call.
    """

    def __init__(self, n_sites, edges, patches, *, x_angle, zz_angle, contraction_opt=None):
        self.n_sites = normalize_integer(n_sites, name="n_sites")
        x_angle, zz_angle = float(x_angle), float(zz_angle)
        if self.n_sites < 1 or not np.isfinite((x_angle, zz_angle)).all():
            raise ValueError("The Ising step requires a positive site count and finite angles.")
        neighbors = [set() for _ in range(self.n_sites)]
        seen = set()
        for edge in edges:
            pair = tuple(sorted(normalize_integer_tuple(edge, name="edge", allow_scalar=False)))
            if (len(pair) != 2 or not 0 <= pair[0] < pair[-1] < self.n_sites or pair in seen):
                raise ValueError(f"Invalid or repeated Ising edge {edge}.")
            i, j = pair
            neighbors[i].add(j)
            neighbors[j].add(i)
            seen.add(pair)

        self._edges = tuple(sorted(seen))
        self._zz_angle = zz_angle
        self._contraction_opt = contraction_opt
        self._mps_cone = None
        self._last_mps = False

        self.patches = tuple(normalize_integer_tuple(patch, name="patch", allow_scalar=False) for patch in patches)
        if not self.patches or len(set(self.patches)) != len(self.patches):
            raise ValueError("The Ising light cone requires a nonempty list of distinct patches.")
        self._rotation = np.array([[np.cos(x_angle), -1j * np.sin(x_angle)],
                                   [-1j * np.sin(x_angle), np.cos(x_angle)]])
        optimizer = (build_optimizer(parallel=False, max_repeats=24, max_time=.05)
                     if contraction_opt is None else contraction_opt)

        @lru_cache(maxsize=4096)
        def expression(inputs, output, shapes):
            # All virtual legs are size one on a product state. A general
            # hyper-search there adds startup cost without a large contraction.
            product = all(shape[-2:] == (1, 1) for shape in shapes)
            optimize = "greedy" if contraction_opt is None and product else optimizer
            return ctg.array_contract_expression(inputs, output, shapes=shapes, optimize=optimize, cache=False)

        self._expression = expression
        self._rotations = {}
        self._plans = []
        boundary_operands = set()
        trace_stops = [set() for _ in range(self.n_sites)]
        trace_stops[0].add(self.n_sites)
        for patch in self.patches:
            if not patch or len(set(patch)) != len(patch) or min(patch) < 0 or max(patch) >= self.n_sites:
                raise ValueError(f"Invalid Ising patch {patch}.")
            width = len(patch)
            if width not in self._rotations:
                self._rotations[width] = reduce(np.kron, (self._rotation,) * width)
            digits_a, digits_b = _basis_pairs(width)
            z_a, z_b = 1 - 2 * digits_a, 1 - 2 * digits_b
            positions = {site: k for k, site in enumerate(patch)}
            local = np.zeros(len(digits_a), dtype=int)
            boundary = set()
            for site, idx in positions.items():
                for neighbor in neighbors[site]:
                    if neighbor in positions:
                        if site < neighbor:
                            j = positions[neighbor]
                            local += z_a[:, idx] * z_a[:, j] - z_b[:, idx] * z_b[:, j]
                    else:
                        boundary.add(neighbor)

            operands, physical_legs = [], []
            cursor = 0
            for site in sorted(positions.keys() | boundary):
                if cursor < site:
                    operands.append(("trace", cursor, site))
                    physical_legs.append(())
                    trace_stops[cursor].add(site)
                if site in positions:
                    operands.append(("core", site))
                    physical_legs.append((positions[site],))
                else:
                    # A traced neighbor depends only on the open labels of the
                    # retained sites touching it, never on every patch label.
                    legs = tuple(sorted(positions[i] for i in neighbors[site] if i in positions))
                    key = (site, len(legs))
                    boundary_operands.add(key)
                    operands.append(("boundary", *key))
                    physical_legs.append(legs)
                cursor = site + 1
            if cursor < self.n_sites:
                operands.append(("trace", cursor, self.n_sites))
                physical_legs.append(())
                trace_stops[cursor].add(self.n_sites)

            # Give the chain bonds relative labels so identical decorated
            # chains can reuse an expression on different physical patches.
            inputs = tuple((*legs, width + i, width + i + 1) for i, legs in enumerate(physical_legs))
            phase = np.exp(-1j * zz_angle * local).reshape(2**width, 2**width)
            self._plans.append((tuple(operands), inputs, phase))

        self._trace_stops = tuple(tuple(sorted(stops)) for stops in trace_stops)
        self._boundary_operands = tuple(sorted(boundary_operands))
        self._boundary_weights = {}
        field = np.zeros(1)
        counts = {degree for _, degree in boundary_operands}
        for degree in range(1, max(counts, default=0) + 1):
            field = (field[:, None] + np.array([0., 2., -2., 0.])).reshape(-1)
            if degree in counts:
                self._boundary_weights[degree] = np.exp(-1j * zz_angle * field[:, None] * np.array([1., -1.]))

    def contraction_cache_info(self):
        """Return hits, misses, capacity, and size of the expression cache."""
        if self._last_mps:
            return self._mps_cone.contraction_cache_info()
        return self._expression.cache_info()

    def __call__(self, state):
        """Return the post-step patch matrices as ``{patch: RDM}``."""
        self._last_mps = isinstance(state, qtn.MatrixProductState)
        if self._last_mps:
            if self._mps_cone is None:
                self._mps_cone = self._build_mps_cone()
            return self._mps_cone(state)
        if (not isinstance(state, qtn.MatrixProductOperator) or state.L != self.n_sites
                or state.cyclic or state.isfermionic() or state.num_tensors != state.L
                or any(state.phys_dim(i, which=leg) != 2 for i in range(state.L) for leg in ("upper", "lower"))):
            raise TypeError("IsingLightCone requires a matching open-boundary bosonic qubit MPO.")
        with _dense_backend_arrays((tensor.data for tensor in state), complex_required=True) as prepared:
            arrays, convert, tolerance = prepared
            source = state.copy()
            iterator = iter(arrays)
            source.apply_to_arrays(lambda _: next(iterator))
            return self._evaluate_mpo(source, convert, tolerance)

    def _evaluate_mpo(self, state, convert, tolerance):
        rotation = convert(self._rotation)
        operands = {}
        diagonal = []
        for site in range(state.L):
            left = (state.bond(site - 1, site),) if site else ()
            right = (state.bond(site, site + 1),) if site + 1 < state.L else ()
            inds = (*left, *right, state.upper_ind(site), state.lower_ind(site))
            core = state[site].transpose(*inds).data
            dl, dr = (state.ind_size(side[0]) if side else 1 for side in (left, right))
            rotated = ar.do("einsum", "oi,abij,pj->opab", rotation, core.reshape(dl, dr, 2, 2), rotation.conj())
            operands["core", site] = rotated.reshape(4, dl, dr)
            diagonal.append(ar.do("stack", (rotated[0, 0], rotated[1, 1]), axis=0))
        traces = [ar.do("sum", core, axis=0) for core in diagonal]
        for start, stops in enumerate(self._trace_stops):
            if not stops:
                continue
            product = traces[start]
            cursor = start + 1
            for stop in stops:
                while cursor < stop:
                    product = product @ traces[cursor]
                    cursor += 1
                operands["trace", start, stop] = product
        trace = operands["trace", 0, self.n_sites].reshape(())
        valid = _positive_real_condition(trace, tolerance)

        for site, degree in self._boundary_operands:
            core = diagonal[site]
            boundary = convert(self._boundary_weights[degree]) @ core.reshape(2, -1)
            operands["boundary", site, degree] = boundary.reshape((4,) * degree + core.shape[1:])

        panels = {}
        rotations = {width: convert(value) for width, value in self._rotations.items()}
        for patch, (keys, inputs, phase) in zip(self.patches, self._plans):
            width = len(patch)
            arrays = tuple(operands[key] for key in keys)
            contract = self._expression(inputs, tuple(range(width)), shapes=tuple(x.shape for x in arrays))
            rotation = rotations[width]
            # Turn paired labels (ket_i, bra_i) into matrix row and column axes.
            order = (*range(0, 2 * width, 2), *range(1, 2 * width, 2))
            result = ar.do("transpose", contract(*arrays).reshape((2, 2) * width), order)
            panel = result.reshape(rotation.shape) * convert(phase) / trace
            panels[patch] = rotation @ panel @ rotation.conj().T
            valid = valid & ar.do("all", ar.do("isfinite", panels[patch]))
        _check_backend_condition(valid, "The input density MPO must have finite real positive trace and finite RDMs.")
        return panels

    def _build_mps_cone(self):
        from .circuit_lightcone import CircuitLightCone

        onsite = [(self._rotation, (i,)) for i in range(self.n_sites)]
        zz = np.diag(np.exp(-1j * self._zz_angle * np.array([1., -1., -1., 1.])))
        gates = onsite + [(zz, edge) for edge in self._edges] + onsite
        plan = CircuitLightCone(self.n_sites, gates, self.patches, contraction_opt=self._contraction_opt)
        cones = []
        for patch in self.patches:
            support = set(patch)
            bonds = [i for i, edge in enumerate(self._edges) if support.intersection(edge)]
            initial = support.union(*(self._edges[i] for i in bonds))
            # Commuting exterior ZZ gates cancel even if they touch a boundary
            # neighbor. Generic gate-by-gate cones would retain some of them.
            cones.append(tuple(sorted(initial)) + tuple(self.n_sites + i for i in bonds)
                         + tuple(self.n_sites + len(self._edges) + i for i in sorted(support)))
        plan._cones = tuple(cones)
        return plan
