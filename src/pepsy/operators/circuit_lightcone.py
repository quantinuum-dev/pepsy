"""Exact patch targets from unitary circuits over a dense MPS."""

from contextlib import contextmanager
from functools import cached_property, lru_cache
from math import log10, log2
from os import environ
from pathlib import Path

import autoray as ar
import cotengra as ctg
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer, normalize_integer_tuple
from ..backends.convert import _check_backend_condition, _dense_backend_arrays, _small_matrix_precision


class _LightConeOptimizer(ctg.ReusableRandomGreedyOptimizer):
    """Persist the refined tree so later runs skip both search stages."""

    def search(self, inputs, output, size_dict, **kwargs):
        _, missing = self.hash_query(inputs, output, size_dict)
        if not missing:
            return super().search(inputs, output, size_dict)
        greedy = ctg.RandomGreedyOptimizer(max_repeats=256, seed=42, parallel=False)
        tree = greedy.search(inputs, output, size_dict, **kwargs)
        if len(inputs) > 1:
            # Refine both hotspots and large intermediates. Score the exact
            # candidates for arithmetic and tensor writes, then live memory.
            by_work = tree.subtree_reconfigure(subtree_size=8, maxiter=96, seed=21, minimize="combo-64")
            by_size = tree.subtree_reconfigure(
                subtree_size=8, maxiter=96, seed=42, minimize="combo-64", weight_what="size",
            )
            tree = min((tree, by_work, by_size), key=lambda path: (path.get_score("combo-64"), path.peak_size()))
        self.update_from_tree(tree, overwrite=False)
        return tree


class _LightConeContractions:
    """Reuse exact expressions and their Cotengra tree estimates."""

    def __init__(self, contraction_opt, cache_dir):
        self._contraction_opt = contraction_opt
        self._cache_dir = cache_dir
        self._stats = None

        @lru_cache(maxsize=4096)
        def expression(inputs, output, shapes):
            reduced_shapes = None
            if any(1 in shape for shape in shapes):
                # A greedy path may accumulate size-one virtual axes on a
                # product state. Removing them before planning keeps the
                # resulting einsums within the backend's axis limits.
                kept = set(output)
                indices = tuple(
                    tuple((ix, dim) for ix, dim in zip(term, shape) if dim != 1 or ix in kept)
                    for term, shape in zip(inputs, shapes)
                )
                inputs = tuple(tuple(ix for ix, _ in term) for term in indices)
                shapes = reduced_shapes = tuple(tuple(dim for _, dim in term) for term in indices)
            tree = ctg.array_contract_tree(inputs, output, shapes=shapes, optimize=self.optimizer)
            contract = ctg.array_contract_expression(inputs, output, shapes=shapes, optimize=tree, cache=False)
            return contract, tree.total_flops(), tree.peak_size(), reduced_shapes

        self._expression = expression

    @cached_property
    def optimizer(self):
        if self._contraction_opt is not None:
            return self._contraction_opt
        directory = self._cache_dir
        if directory is None:
            root = Path(environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            directory = root / "pepsy" / "cotengra" / "lightcone-rg256"
        # A fixed, accelerated search budget avoids a short cold-start time
        # cutoff on the difficult patches while keeping a many-patch search practical.
        return _LightConeOptimizer(
            max_repeats=256, parallel=False, seed=42, hash_method="b",
            directory=None if directory is False else str(Path(directory).expanduser()),
        )

    def plan(self, inputs, output, arrays):
        shapes = tuple(array.shape for array in arrays)
        expression, flops, peak_elements, reduced_shapes = self._expression(inputs, output, shapes)
        dtype = np.dtype(ar.get_dtype_name(arrays[0]))
        # Use Cotengra's real/complex FLOP convention for the working dtype.
        cost = int(flops) * (4 if dtype.kind == "c" else 2), int(peak_elements) * dtype.itemsize
        return expression, reduced_shapes, cost

    def contract(self, inputs, output, arrays, costs):
        expression, reduced_shapes, cost = self.plan(inputs, output, arrays)
        costs.append(cost)
        if reduced_shapes is not None:
            arrays = tuple(array.reshape(shape) for array, shape in zip(arrays, reduced_shapes))
        return expression(*arrays)

    def record(self, costs):
        flops = sum(flops for flops, _ in costs)
        peak_bytes = max(peak for _, peak in costs)
        self._stats = dict(
            flops=flops, peak_memory_bytes=peak_bytes,
            log10_flops=log10(flops) if flops else float("-inf"),
            log2_peak_memory_bytes=log2(peak_bytes) if peak_bytes else float("-inf"),
        )

    def stats(self):
        return None if self._stats is None else self._stats.copy()

    def cache_info(self):
        return self._expression.cache_info()


def _positive_real_condition(value, tolerance):
    imaginary = value.imag if "complex" in ar.get_dtype_name(value) else 0.
    return ar.do("isfinite", value) & (value.real > 0) & (abs(imaginary) <= tolerance * value.real)


def _normalized_rdm(panel, tolerance):
    trace = ar.do("trace", panel)
    valid = _positive_real_condition(trace, tolerance) & ar.do("all", ar.do("isfinite", panel))
    # Restore exact Hermiticity/trace invariants after floating-point drift,
    # without projecting eigenvalues or transferring the matrix to the host.
    return ((panel + ar.do("transpose", panel.conj(), (1, 0))) * .5) / trace.real, valid


def _qubit_support(sites, n_sites, name):
    support = normalize_integer_tuple(sites, name=name, allow_scalar=True)
    if not support or len(set(support)) != len(support) or min(support) < 0 or max(support) >= n_sites:
        raise ValueError(f"Invalid {name}: {support}.")
    return support


def _prepare_qubit_gates(n_sites, gates, *, adjoint=False):
    """Snapshot unitary gates for light cones and independent MPS replay."""
    prepared = []
    for array, sites in gates:
        sites = _qubit_support(sites, n_sites, "gate sites")
        backend = ar.infer_backend(array)
        if backend not in {"numpy", "torch", "jax", "cupy"}:
            raise TypeError("CircuitLightCone requires dense NumPy, Torch, JAX, or CuPy gates.")
        dtype = np.dtype(ar.get_dtype_name(array))
        if dtype.kind not in "fc":
            raise TypeError("CircuitLightCone requires floating-point gates.")
        size = 2 ** len(sites)
        shape = (2,) * (2 * len(sites))
        if array.shape not in ((size, size), shape):
            raise ValueError("Gate shape must match its qubit support.")
        if backend == "torch":
            array = array.detach()
        with _dense_backend_arrays((array,)) as ((matrix,), convert, _):
            matrix = matrix.reshape(size, size)
            tolerance = min(128 * np.finfo(dtype).eps, 1e-5)
            identity = convert(np.eye(size, dtype=dtype))
            _check_backend_condition(ar.do("all", ar.do("isfinite", matrix)), "Gate entries must be finite.")
            with _small_matrix_precision(matrix) as checked:
                error = abs(checked.conj().T @ checked - identity)
                valid = ar.do("all", error <= tolerance * (1 + abs(identity)))
            _check_backend_condition(valid, "Light-cone cancellation requires unitary gates.")
            directed = (matrix.conj().T if adjoint else matrix).reshape(shape)
            copied = directed.clone() if backend == "torch" else directed.copy()
        prepared.append((copied, sites))
    return tuple(reversed(prepared) if adjoint else prepared)


def _convert_gate(gate, backend, convert):
    if ar.infer_backend(gate) not in {"numpy", backend}:
        gate = ar.to_numpy(gate)
    return convert(gate)


def _density_gate_factors(gates, site_tag_id):
    """Factor each unitary in chain order while keeping ket and bra separate."""
    for array, sites in gates:
        width = len(sites)
        order = tuple(sorted(range(width), key=sites.__getitem__))
        sites = tuple(sites[i] for i in order)
        factors = qtn.MatrixProductOperator.from_dense(
            ar.do("transpose", array, order + tuple(i + width for i in order)),
            dims=(2,) * width, sites=sites, site_tag_id=site_tag_id, method="qr",
        )
        inner = tuple(factors.lower_ind(i) for i in sites)
        outer = tuple(factors.upper_ind(i) for i in sites)
        yield sites, factors, factors.conj(mangle_inner=True), inner, outer


def _apply_density_gate(target, gate):
    sites, ket, bra, inner, outer = gate
    target.gate_inds_with_tn_(tuple(target.upper_ind(i) for i in sites), ket, inner, outer)
    target.gate_inds_with_tn_(tuple(target.lower_ind(i) for i in sites), bra, inner, outer)


def _is_diagonal_gate(gate):
    # Cancellation and reordering require exact zeros, even for gates with
    # off-diagonal entries smaller than the unitarity tolerance.
    if ar.infer_backend(gate) == "jax":
        from jax.core import Tracer

        if isinstance(gate, Tracer):
            # Traced values cannot determine the static contraction graph.
            return False
    size = 2 ** (gate.ndim // 2)
    with _dense_backend_arrays((gate,)) as ((gate,), _, _):
        matrix = gate.reshape(size, size)
        return bool(ar.do("count_nonzero", matrix) == ar.do("count_nonzero", ar.do("diagonal", matrix)))


def _backward_gate_cones(gates, patches):
    supports = tuple(sites for _, sites in gates)
    diagonal = tuple(_is_diagonal_gate(gate) for gate, _ in gates)
    return _backward_support_cones(supports, diagonal, patches)


@lru_cache(maxsize=128)
def _backward_support_cones(supports, diagonal, patches):
    cones = []
    for patch in patches:
        active, off_diagonal, selected = set(patch), set(patch), []
        for index in range(len(supports) - 1, -1, -1):
            sites = supports[index]
            # Sites added by a diagonal gate carry diagonal factors. Earlier
            # diagonal gates commute through those factors and cancel.
            required = off_diagonal if diagonal[index] else active
            if required.isdisjoint(sites):
                continue
            if not diagonal[index]:
                off_diagonal.update(sites)
            active.update(sites)
            selected.append(index)
        cones.append(tuple(reversed(selected)))
    return tuple(cones)


class CircuitLightCone:
    """Compile backward light cones for a unitary qubit gate list.

    ``gates`` contains ``(array, sites)`` pairs in execution order. Each array
    is a matrix or an output-then-input tensor in the declared site order.
    Gates and patches use the input MPS's site order, including 2D seams.
    Numerical gates are snapshotted and checked for unitarity. Backward
    propagation skips diagonal gates when their sites carry only diagonal
    factors of the patch observable.

    Calls accept dense NumPy, Torch, JAX or CuPy open-boundary MPSs and density MPOs and return
    RDMs on the same backend/device, using the state's working precision.
    Gates are checked and snapshotted on their input backend. Use the same
    backend for gates and state to keep all numerical contractions on device.
    Gate layers remain separate from the input tensors. Contraction expressions
    are reused across matching layouts while
    all state-dependent numerical operands are refreshed at each call.
    The default path search uses 256 Cotengra random-greedy trials and subtree
    refinement per layout. It stores paths under the user cache directory.
    Supply ``cache_dir`` to choose a directory, ``False`` for memory-only
    caching, or an explicit ``contraction_opt`` to manage the search and cache.
    """

    def __init__(self, n_sites, gates, patches, *, contraction_opt=None, cache_dir=None):
        self.n_sites = normalize_integer(n_sites, name="n_sites")
        if self.n_sites < 1:
            raise ValueError("n_sites must be positive.")
        self.patches = tuple(_qubit_support(patch, self.n_sites, "patch") for patch in patches)
        if not self.patches or len(set(self.patches)) != len(self.patches):
            raise ValueError("Supply a nonempty list of distinct patches.")
        self._gates = _prepare_qubit_gates(self.n_sites, gates)
        self._compile(contraction_opt, cache_dir)

    @classmethod
    def _from_prepared_gates(cls, n_sites, gates, patches, optimize):
        """Use the same validated gate snapshot for local and global targets."""
        cone = cls.__new__(cls)
        cone.n_sites = n_sites
        cone.patches = patches
        cone._gates = gates
        cone._compile(optimize, cache_dir=None)
        return cone

    def _compile(self, contraction_opt, cache_dir):
        self._cones = _backward_gate_cones(self._gates, self.patches)
        self._contractions = _LightConeContractions(contraction_opt, cache_dir)

    @property
    def cone_gate_counts(self):
        """Number of surviving gates for each patch, in patch order."""
        return tuple(map(len, self._cones))

    def contraction_cache_info(self):
        """Return expression-cache hits, misses, capacity and current size."""
        return self._contractions.cache_info()

    def contraction_stats(self):
        """Return the last layout's total FLOPs and peak live tensor bytes.

        The estimates include the norm and patch contractions, with log10
        FLOPs and log2 bytes. They describe sequential Cotengra contractions.
        Return ``None`` before the first evaluation.
        """
        return self._contractions.stats()

    @staticmethod
    def _contraction_operands(network, output):
        labels = {}
        inputs = tuple(tuple(labels.setdefault(ix, len(labels)) for ix in tensor.inds) for tensor in network)
        output = tuple(labels[ix] for ix in output)
        arrays = tuple(tensor.data for tensor in network)
        return inputs, output, arrays

    def _contract(self, network, costs, output=()):
        return self._contractions.contract(*self._contraction_operands(network, output), costs)

    def __call__(self, state):
        """Evaluate fixed circuit RDMs from the current input state."""
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        if (not isinstance(state, (qtn.MatrixProductState, qtn.MatrixProductOperator))
                or state.L != self.n_sites or state.cyclic or state.isfermionic() or state.num_tensors != state.L):
            raise TypeError("CircuitLightCone requires a matching open-boundary bosonic qubit MPS or density MPO.")
        legs = ("upper", "lower") if density_mpo else ()
        dims = (state.phys_dim(i, which=leg) for i in range(state.L) for leg in legs) if density_mpo else (
            state.phys_dim(i) for i in range(state.L)
        )
        if any(dim != 2 for dim in dims):
            raise TypeError("CircuitLightCone requires qubit physical dimensions.")
        with self._working_source(state) as (source, convert, tolerance):
            return self._evaluate_mpo(source, convert, tolerance) if density_mpo else self._evaluate(
                source, convert, tolerance,
            )

    @contextmanager
    def _working_source(self, state):
        complex_required = any("complex" in ar.get_dtype_name(gate) for gate, _ in self._gates)
        with _dense_backend_arrays((tensor.data for tensor in state), complex_required=complex_required) as prepared:
            arrays, convert, tolerance = prepared
            source = state.copy()
            iterator = iter(arrays)
            source.apply_to_arrays(lambda _: next(iterator))
            source.exponent = 0.
            yield source, convert, tolerance

    def _mpo_patch_networks(self, source, convert):
        backend = ar.infer_backend(source.tensors[0].data)
        gates = tuple(_density_gate_factors(
            ((_convert_gate(gate, backend, convert), sites) for gate, sites in self._gates), source.site_tag_id,
        ))
        targets = {}
        for patch, selected in zip(self.patches, self._cones):
            if selected not in targets:
                target = source.copy()
                for index in selected:
                    _apply_density_gate(target, gates[index])
                targets[selected] = target
            target = targets[selected].copy()
            target.reindex_({target.lower_ind(i): target.upper_ind(i) for i in range(source.L) if i not in patch})
            output = tuple(target.upper_ind(i) for i in patch) + tuple(target.lower_ind(i) for i in patch)
            yield patch, target, output

    def _plan_patch_contractions(self, trace, networks, stop_when):
        flops, peak = self._contractions.plan(*self._contraction_operands(trace, ()))[2]
        for _, network, output in networks:
            if stop_when is not None and stop_when(flops, peak):
                break
            work, live = self._contractions.plan(*self._contraction_operands(network, output))[2]
            flops += work
            peak = max(peak, live)
        return flops, peak

    def _plan_mpo_contractions(self, state, *, stop_when=None):
        with self._working_source(state) as (source, convert, _):
            trace = source.reindex(dict(zip(source.lower_inds, source.upper_inds)))
            return self._plan_patch_contractions(trace, self._mpo_patch_networks(source, convert), stop_when)

    def _evaluate_mpo(self, source, convert, tolerance):
        costs, result = [], {}
        trace = self._contract(source.reindex(dict(zip(source.lower_inds, source.upper_inds))), costs).reshape(())
        valid = _positive_real_condition(trace, tolerance)
        for patch, target, output in self._mpo_patch_networks(source, convert):
            size = 2 ** len(patch)
            result[patch], panel_valid = _normalized_rdm(self._contract(target, costs, output).reshape(size, size),
                                                         tolerance)
            valid = valid & panel_valid
        _check_backend_condition(valid, "The input density MPO and light-cone RDMs must have finite positive traces.")
        self._contractions.record(costs)
        return result

    def _mps_patch_networks(self, source, convert):
        backend = ar.infer_backend(source.tensors[0].data)
        gates = tuple((_convert_gate(gate, backend, convert), sites) for gate, sites in self._gates)
        targets = {}
        for patch, selected in zip(self.patches, self._cones):
            if selected not in targets:
                ket = source.copy()
                for index in selected:
                    gate, sites = gates[index]
                    ket.gate_(gate, sites, contract=len(sites) == 1)
                bra_tag = qtn.rand_uuid()
                targets[selected] = ket.make_norm(mangle_append=True, layer_tags=(qtn.rand_uuid(), bra_tag)), bra_tag
            norm, bra_tag = targets[selected]
            network = norm.copy()
            ket_inds = tuple(source.site_ind(site) for site in patch)
            bra_inds = tuple(qtn.rand_uuid() for _ in patch)
            network.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
            yield patch, network, ket_inds + bra_inds

    def _plan_mps_contractions(self, state, *, stop_when=None):
        """Read the same MPS light-cone trees without evaluating the RDMs."""
        with self._working_source(state) as (source, convert, _):
            return self._plan_patch_contractions(
                source.make_norm(), self._mps_patch_networks(source, convert), stop_when,
            )

    def _evaluate(self, source, convert, tolerance):
        costs = []
        norm = self._contract(source.make_norm(), costs).reshape(())
        valid = _positive_real_condition(norm, tolerance)
        result = {}
        for patch, network, output in self._mps_patch_networks(source, convert):
            size = 2 ** len(patch)
            panel = self._contract(network, costs, output).reshape(size, size)
            result[patch], panel_valid = _normalized_rdm(panel, tolerance)
            valid = valid & panel_valid
        # One compact validation transfer per call, rather than synchronizing
        # every patch or detaching a normalization factor from autodiff.
        _check_backend_condition(valid, "The input MPS must have finite positive norm and light-cone RDM traces.")
        self._contractions.record(costs)
        return result
