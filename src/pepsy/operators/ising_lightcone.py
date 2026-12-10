"""Exact MPS and density MPO patch targets for a symmetric Ising step."""

from functools import lru_cache, reduce

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer, normalize_integer_tuple
from ..backends.convert import _check_backend_condition, _dense_backend_arrays
from .circuit_lightcone import _LightConeContractions, _normalized_rdm, _positive_real_condition


@lru_cache(maxsize=8)
def _basis_pairs(width):
    bits = (np.arange(2**width)[:, None] >> np.arange(width - 1, -1, -1)) & 1
    return bits.repeat(len(bits), axis=0), np.tile(bits, (len(bits), 1))


def _mps_indices(n_sites, patch, boundary_edges):
    """Label the two MPS layers and the diagonal factors across the patch boundary."""
    n_bonds = n_sites - 1
    ket = tuple(range(2 * n_bonds, 2 * n_bonds + n_sites))
    kept = set(patch)
    bra = tuple(label + n_sites if site in kept else label for site, label in enumerate(ket))
    inputs = tuple(
        (*bonds[max(site - 1, 0):site + 1], label)
        for bonds, physical in ((range(n_bonds), ket), (range(n_bonds, 2 * n_bonds), bra))
        for site, label in enumerate(physical)
    )
    factors = tuple((ket[i], bra[i], ket[j]) for i, j in boundary_edges)
    output = tuple(ket[i] for i in patch) + tuple(bra[i] for i in patch)
    return inputs + factors, output


class IsingLightCone:
    """Compile exact RDM readouts for ``Rx @ ZZ @ Rx`` on a physical graph.

    The onsite operator is ``exp(-1j * x_angle * X)`` on either side of
    the commuting layer ``prod(exp(-1j * zz_angle * Z_i Z_j))``. Edge and
    patch indices refer to the input state's site order, including any periodic
    seams. Calling the plan returns normalized RDMs in the given patch order.

    The input is an open-boundary, dense NumPy, Torch, JAX or CuPy qubit MPS or density MPO. Only the patch
    matrices are materialized. The normalized RDMs can be passed to
    ``DensityFit.run(..., rdm_targets=...)`` as fixed optimization data.

    The default uses 256 Cotengra random-greedy trials with subtree
    refinement and persists paths in the user cache directory. Supply
    ``cache_dir`` to choose a directory or ``False`` for memory-only caching.
    An explicit ``contraction_opt`` manages its own paths. MPS readouts absorb
    the first onsite rotation once and contract diagonal boundary factors
    between separate ket and bra layers. The final rotation acts on each
    reduced matrix. MPO readouts share trace intervals and boundary transfers
    across patches within each call.
    """

    def __init__(self, n_sites, edges, patches, *, x_angle, zz_angle, contraction_opt=None, cache_dir=None):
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

        self._last_mps = False

        self.patches = tuple(normalize_integer_tuple(patch, name="patch", allow_scalar=False) for patch in patches)
        if not self.patches or len(set(self.patches)) != len(self.patches):
            raise ValueError("The Ising light cone requires a nonempty list of distinct patches.")
        self._rotation = np.array([[np.cos(x_angle), -1j * np.sin(x_angle)],
                                   [-1j * np.sin(x_angle), np.cos(x_angle)]])
        self._contractions = _LightConeContractions(contraction_opt, cache_dir)
        self._mps_contractions = _LightConeContractions(contraction_opt, cache_dir)
        self._rotations = {}
        self._plans = []
        self._mps_plans = []
        self._mps_norm_inputs, _ = _mps_indices(self.n_sites, (), ())
        z = np.array([1., -1.])
        self._mps_boundary_phase = np.exp(-1j * zz_angle * (z[:, None] - z[None, :])[..., None] * z)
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
            boundary_edges = []
            for site, idx in positions.items():
                for neighbor in sorted(neighbors[site]):
                    if neighbor in positions:
                        if site < neighbor:
                            j = positions[neighbor]
                            local += z_a[:, idx] * z_a[:, j] - z_b[:, idx] * z_b[:, j]
                    else:
                        boundary.add(neighbor)
                        boundary_edges.append((site, neighbor))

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
            mps_inputs, mps_output = _mps_indices(self.n_sites, patch, boundary_edges)
            self._mps_plans.append((mps_inputs, mps_output, len(boundary_edges), phase))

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
        contractions = self._mps_contractions if self._last_mps else self._contractions
        return contractions.cache_info()

    def contraction_stats(self):
        """Return the last layout's Cotengra FLOPs and peak live tensor bytes.

        The report includes log10 FLOPs and log2 bytes. For an MPO input it
        covers the patch contractions. It returns ``None`` before evaluation.
        """
        contractions = self._mps_contractions if self._last_mps else self._contractions
        return contractions.stats()

    def __call__(self, state):
        """Return the post-step patch matrices as ``{patch: RDM}``."""
        mps = isinstance(state, qtn.MatrixProductState)
        if mps:
            if (state.L != self.n_sites or state.cyclic or state.isfermionic()
                    or state.num_tensors != state.L or any(state.phys_dim(i) != 2 for i in range(state.L))):
                raise TypeError("IsingLightCone requires a matching open-boundary bosonic qubit MPS.")
        elif (not isinstance(state, qtn.MatrixProductOperator) or state.L != self.n_sites
                or state.cyclic or state.isfermionic() or state.num_tensors != state.L
                or any(state.phys_dim(i, which=leg) != 2 for i in range(state.L) for leg in ("upper", "lower"))):
            raise TypeError("IsingLightCone requires a matching open-boundary bosonic qubit MPO.")
        with _dense_backend_arrays((tensor.data for tensor in state), complex_required=True) as prepared:
            arrays, convert, tolerance = prepared
            source = state.copy()
            iterator = iter(arrays)
            source.apply_to_arrays(lambda _: next(iterator))
            evaluate = self._evaluate_mps if mps else self._evaluate_mpo
            panels = evaluate(source, convert, tolerance)
            self._last_mps = mps
            return panels

    def _evaluate_mps(self, state, convert, tolerance):
        rotation_t = convert(self._rotation.T)
        ket = []
        for site in range(state.L):
            left = (state.bond(site - 1, site),) if site else ()
            right = (state.bond(site, site + 1),) if site < state.L - 1 else ()
            core = state[site].transpose(*left, *right, state.site_ind(site)).data
            ket.append(core @ rotation_t)
        layers = (*ket, *(core.conj() for core in ket))
        boundary_phase = convert(self._mps_boundary_phase)
        rotations = {width: convert(value) for width, value in self._rotations.items()}
        contractions = self._mps_contractions
        costs = []
        norm = contractions.contract(self._mps_norm_inputs, (), layers, costs).reshape(())
        valid = _positive_real_condition(norm, tolerance)

        panels = {}
        for patch, (inputs, output, boundary_count, phase) in zip(self.patches, self._mps_plans):
            # An exterior ZZ gate cancels under the trace. On a crossing edge
            # the traced site's ket/bra label is shared, so one rank-three
            # phase replaces the pair of dense two-qubit gates.
            arrays = layers + (boundary_phase,) * boundary_count
            rotation = rotations[len(patch)]
            matrix = contractions.contract(inputs, output, arrays, costs).reshape(rotation.shape)
            # Internal ZZ bonds act only on the open patch legs.
            panel = rotation @ (matrix * convert(phase)) @ rotation.conj().T
            panels[patch], panel_valid = _normalized_rdm(panel, tolerance)
            valid = valid & panel_valid
        _check_backend_condition(valid, "The input MPS must have finite positive norm and light-cone RDM traces.")
        contractions.record(costs)
        return panels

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

        panels, costs = {}, []
        rotations = {width: convert(value) for width, value in self._rotations.items()}
        for patch, (keys, inputs, phase) in zip(self.patches, self._plans):
            width = len(patch)
            arrays = tuple(operands[key] for key in keys)
            result = self._contractions.contract(inputs, tuple(range(width)), arrays, costs)
            rotation = rotations[width]
            # Turn paired labels (ket_i, bra_i) into matrix row and column axes.
            order = (*range(0, 2 * width, 2), *range(1, 2 * width, 2))
            result = ar.do("transpose", result.reshape((2, 2) * width), order)
            panel = result.reshape(rotation.shape) * convert(phase) / trace
            panels[patch] = rotation @ panel @ rotation.conj().T
            valid = valid & ar.do("all", ar.do("isfinite", panels[patch]))
        _check_backend_condition(valid, "The input density MPO must have finite real positive trace and finite RDMs.")
        self._contractions.record(costs)
        return panels
