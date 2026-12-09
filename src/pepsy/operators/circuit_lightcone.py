"""Exact patch targets from unitary circuits over a dense MPS."""

from functools import lru_cache

import cotengra as ctg
import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer, normalize_integer_tuple
from ..backends.convert import _check_backend_condition, _dense_backend_arrays
from ..tensors.contractions import build_optimizer


def _positive_real_condition(value, tolerance):
    imaginary = value.imag if "complex" in ar.get_dtype_name(value) else 0.
    return ar.do("isfinite", value) & (value.real > 0) & (abs(imaginary) <= tolerance * value.real)


def _normalized_rdm(panel, tolerance):
    trace = ar.do("trace", panel)
    valid = _positive_real_condition(trace, tolerance) & ar.do("all", ar.do("isfinite", panel))
    # Restore exact Hermiticity/trace invariants after floating-point drift,
    # without projecting eigenvalues or transferring the matrix to the host.
    return ((panel + ar.do("transpose", panel.conj(), (1, 0))) * .5) / trace.real, valid


class CircuitLightCone:
    """Compile backward light cones for a unitary qubit gate list.

    ``gates`` contains ``(array, sites)`` pairs in execution order. Each array
    is a matrix or an output-then-input tensor in the declared site order.
    Gates and patches use the input MPS's site order, including 2D seams.
    Numerical gates are snapshotted and checked for unitarity: cancellation
    outside the cone is invalid for nonunitary gates.

    Calls accept dense NumPy, Torch or JAX open-boundary MPSs and return RDMs
    on the same backend/device, using the state's working precision. Fixed
    gates may use any of these backends and are snapshotted on the host once
    during construction; state arrays are never transferred to NumPy.
    Ket and bra MPS layers remain separate; no density MPO or evolved MPS is
    formed. Contraction expressions are reused across matching layouts while
    all state-dependent numerical operands are refreshed at each call.
    """

    def __init__(self, n_sites, gates, patches, *, contraction_opt=None):
        self.n_sites = normalize_integer(n_sites, name="n_sites")
        if self.n_sites < 1:
            raise ValueError("n_sites must be positive.")
        self.patches = tuple(self._support(patch, "patch") for patch in patches)
        if not self.patches or len(set(self.patches)) != len(self.patches):
            raise ValueError("Supply a nonempty list of distinct patches.")
        prepared = []
        for array, sites in gates:
            sites = self._support(sites, "gate sites")
            if ar.infer_backend(array) not in {"numpy", "torch", "jax"}:
                raise TypeError("CircuitLightCone requires dense NumPy, Torch or JAX gates.")
            array = np.asarray(ar.to_numpy(array))
            if array.dtype.kind not in "fc":
                raise TypeError("CircuitLightCone requires floating-point gates.")
            size = 2 ** len(sites)
            if array.shape not in ((size, size), (2,) * (2 * len(sites))) or not np.isfinite(array).all():
                raise ValueError("Gate shape must match its qubit support and all entries must be finite.")
            matrix = array.reshape(size, size)
            tolerance = min(128 * np.finfo(matrix.real.dtype).eps, 1e-5)
            checked = matrix.astype(np.result_type(matrix.dtype, np.float64))
            if not np.allclose(checked.conj().T @ checked, np.eye(size), atol=tolerance, rtol=tolerance):
                raise ValueError("Light-cone cancellation requires unitary gates.")
            copied = array.reshape((2,) * (2 * len(sites))).copy()
            copied.flags.writeable = False
            prepared.append((copied, sites))
        self._gates = tuple(prepared)
        cones = []
        for patch in self.patches:
            active, selected = set(patch), []
            for index in range(len(self._gates) - 1, -1, -1):
                sites = self._gates[index][1]
                if active.intersection(sites):
                    active.update(sites)
                    selected.append(index)
            cones.append(tuple(reversed(selected)))
        self._cones = tuple(cones)
        optimize = build_optimizer(parallel=False, max_repeats=16) if contraction_opt is None else contraction_opt

        @lru_cache(maxsize=4096)
        def expression(inputs, output, shapes):
            return ctg.array_contract_expression(inputs, output, shapes=shapes, optimize=optimize, cache=False)

        self._expression = expression

    def _support(self, sites, name):
        support = normalize_integer_tuple(sites, name=name, allow_scalar=True)
        if not support or len(set(support)) != len(support) or min(support) < 0 or max(support) >= self.n_sites:
            raise ValueError(f"Invalid {name}: {support}.")
        return support

    @property
    def cone_gate_counts(self):
        """Number of surviving gates for each patch, in patch order."""
        return tuple(map(len, self._cones))

    def contraction_cache_info(self):
        """Return expression-cache hits, misses, capacity and current size."""
        return self._expression.cache_info()

    def _contract(self, network, output=()):
        labels = {}
        inputs = tuple(tuple(labels.setdefault(ix, len(labels)) for ix in tensor.inds) for tensor in network)
        output = tuple(labels[ix] for ix in output)
        arrays = tuple(tensor.data for tensor in network)
        expression = self._expression(inputs, output, tuple(array.shape for array in arrays))
        return expression(*arrays)

    def __call__(self, state):
        """Evaluate fixed circuit RDMs from the current input MPS."""
        if (not isinstance(state, qtn.MatrixProductState) or state.L != self.n_sites
                or state.cyclic or state.isfermionic() or state.num_tensors != state.L
                or any(state.phys_dim(i) != 2 for i in range(state.L))):
            raise TypeError("CircuitLightCone requires a matching open-boundary bosonic qubit MPS.")
        complex_required = any(np.iscomplexobj(gate) for gate, _ in self._gates)
        with _dense_backend_arrays((tensor.data for tensor in state), complex_required=complex_required) as prepared:
            arrays, convert, tolerance = prepared
            source = state.copy()
            iterator = iter(arrays)
            source.apply_to_arrays(lambda _: next(iterator))
            source.exponent = 0.
            return self._evaluate(source, convert, tolerance)

    def _evaluate(self, source, convert, tolerance):
        gates = tuple((convert(gate), sites) for gate, sites in self._gates)
        norm = self._contract(source.make_norm()).reshape(())
        valid = _positive_real_condition(norm, tolerance)
        result = {}
        for patch, selected in zip(self.patches, self._cones):
            ket = source.copy()
            for index in selected:
                gate, sites = gates[index]
                ket.gate_(gate, sites, contract=False)
            bra_tag = qtn.rand_uuid()
            network = ket.make_norm(mangle_append=True, layer_tags=(qtn.rand_uuid(), bra_tag))
            ket_inds = tuple(ket.site_ind(site) for site in patch)
            bra_inds = tuple(qtn.rand_uuid() for _ in patch)
            network.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
            size = 2 ** len(patch)
            panel = self._contract(network, ket_inds + bra_inds).reshape(size, size)
            result[patch], panel_valid = _normalized_rdm(panel, tolerance)
            valid = valid & panel_valid
        # One compact validation transfer per call, rather than synchronizing
        # every patch or detaching a normalization factor from autodiff.
        _check_backend_condition(valid, "The input MPS must have finite positive norm and light-cone RDM traces.")
        return result
