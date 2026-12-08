"""Fit a pure MPS to an MPO step with local density and observable penalties."""

from contextlib import nullcontext
from math import isfinite, prod, sqrt

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from .._internal.validation import normalize_integer, normalize_integer_tuple
from ..backends.config import _patch_backend_string_namespace_key
from ..backends.convert import to_float
from ..operators import FirstDegreeMPO
from ..solvers.gradient import GradientOptimizer, _LossWithData
from ..tensors.contractions import build_optimizer
from .local import FIT


def _nonnegative(value, name):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def _working_arrays(state, networks):
    sample = state.tensors[0].data
    backend = ar.infer_backend(sample)
    arrays = tuple(tensor.data for tn in networks for tensor in tn)
    if backend not in {"numpy", "jax", "torch"} or any(
        ar.infer_backend(array) not in {"numpy", backend} for array in arrays
    ):
        raise TypeError("DensityFit requires dense NumPy, JAX, or Torch networks on a common backend.")
    dtype = np.result_type(*(ar.get_dtype_name(array) for array in arrays), np.float32)
    if backend == "torch":
        import torch

        torch_dtype = getattr(torch, dtype.name)

        def convert(array):
            return torch.as_tensor(array, dtype=torch_dtype, device=sample.device).detach()

        return nullcontext(), convert

    import jax
    import jax.numpy as jnp

    device = sample.device if backend == "jax" else None
    needs_x64 = dtype.name in {"float64", "complex128"} and not jax.config.x64_enabled
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        from jax.experimental import enable_x64

    return (
        enable_x64() if needs_x64 else nullcontext(),
        lambda array: jnp.asarray(array, dtype=dtype, device=device),
    )


def _validate_network(network, kind, dimensions=None):
    if not isinstance(network, kind) or network.cyclic or network.isfermionic():
        raise TypeError(f"DensityFit requires an open-boundary bosonic {kind.__name__}.")
    if network.num_tensors != network.L or any(
        len(network.select_tensors(tag)) != 1 for tag in network.site_tags
    ):
        raise ValueError("Each input network must have one tensor on every site.")
    if dimensions is not None:
        upper = tuple(network.phys_dim(i, which="upper") for i in range(network.L))
        lower = tuple(network.phys_dim(i, which="lower") for i in range(network.L))
        if upper != dimensions or lower != dimensions:
            raise ValueError("The MPS and each MPO must have matching physical dimensions.")


def _prepare(network, convert):
    network = network.copy()
    # Every term in the objective is normalized. Remove the network-wide
    # scale so intermediate contractions also stay in the same scale frame.
    network.exponent = 0.0
    network.apply_to_arrays(convert)
    return network


def _norm_and_densities(state, patches, optimize):
    """Contract normalized RDMs while keeping the state layers separate."""
    bra_tag = qtn.rand_uuid()
    norm = state.make_norm(mangle_append=True, layer_tags=(qtn.rand_uuid(), bra_tag))
    if not patches:
        return norm.contract(all, optimize=optimize).real, ()

    left = norm.compute_left_environments(optimize=optimize) if state.L > 1 else {}
    # Quimb's right sweep does not forward the optimizer on every bond.
    # Stop once the right environment of the earliest patch end is ready.
    right = {}
    for site in range(state.L - 1, min(map(max, patches)), -1):
        window = norm.select(state.site_tag(site))
        if site in right:
            window |= right[site]
        right[site - 1] = window.contract(all, optimize=optimize, drop_tags=True)
    last = norm.select(state.site_tag(state.L - 1))
    if state.L > 1:
        last |= left[state.L - 1]
    norm_squared = last.contract(all, optimize=optimize).real

    densities = []
    for patch in patches:
        start, stop = min(patch), max(patch)
        ket_inds = tuple(state.site_ind(i) for i in patch)
        bra_inds = tuple(qtn.rand_uuid() for _ in patch)
        window = norm.select(state.site_tags[start:stop + 1], which="any", virtual=False)
        window.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
        if start:
            window |= left[start]
        if stop < state.L - 1:
            window |= right[stop]
        matrix = window.contract(all, output_inds=ket_inds + bra_inds, optimize=optimize).data
        dim = prod(state.ind_size(ix) for ix in ket_inds)
        densities.append(matrix.reshape((dim, dim)) / norm_squared)
    return norm_squared, tuple(densities)


def _expectations(state, observables, norm_squared, optimize):
    return tuple(
        state.gate_with_op_lazy(op).make_overlap(state, layer_tags=None)
        .contract(all, optimize=optimize) / norm_squared
        for op, _ in observables
    )


def _square_norm(array):
    return ar.do("sum", (array.conj() * array).real)


def _network_layout(network):
    """Identify tensor axes and topology independently of virtual bond names."""
    outer = tuple(sorted(network.outer_inds()))
    indices = {ix: i for i, ix in enumerate(outer)}
    site_tags = set(network.site_tags)
    physical_formats = tuple(getattr(network, name, None) for name in (
        "site_ind_id", "upper_ind_id", "lower_ind_id",
    ))
    return (outer, network.site_tags, physical_formats), tuple(
        (tid, tensor.shape, str(tensor.data.dtype),
         tuple(indices.setdefault(ix, len(indices)) for ix in tensor.inds),
         tuple(tag for tag in tensor.tags if tag in site_tags))
        for tid, tensor in network.tensor_map.items()
    )


def _loss_parts(candidate_skeleton, target_skeleton, operator_skeletons, weights,
                patches, density_weight, optimize, local_first):
    def density_parts(candidate, target_densities):
        norm, densities = _norm_and_densities(candidate, patches, optimize)
        error = sum(_square_norm(a - b) for a, b in zip(densities, target_densities))
        return norm, error / max(1, len(densities))

    def parts(params, target_params, operator_params, target_norm, target_densities, target_values):
        candidate = qtn.unpack(params, candidate_skeleton)
        target = qtn.unpack(target_params, target_skeleton)
        observables = tuple(
            (qtn.unpack(arrays, skeleton), weight)
            for arrays, skeleton, weight in zip(operator_params, operator_skeletons, weights)
        )
        norm, density_error = density_parts(candidate, target_densities)
        overlap = target.make_overlap(candidate, layer_tags=None).contract(all, optimize=optimize)
        infidelity = 1 - _square_norm(overlap) / (norm * target_norm)
        values = _expectations(candidate, observables, norm, optimize)
        observable_error = sum(
            weight * _square_norm(value - reference)
            for weight, value, reference in zip(weights, values, target_values)
        )
        return infidelity, density_error, observable_error, norm

    if local_first:
        def loss(params, _target, _operators, _norm, target_densities, _values):
            candidate = qtn.unpack(params, candidate_skeleton)
            _, density_error = density_parts(candidate, target_densities)
            return density_weight * density_error
    else:
        def loss(params, *data):
            infidelity, density_error, observable_error, _ = parts(params, *data)
            return infidelity + density_weight * density_error + observable_error

    return parts, loss


def _recover_global_fit(reference, local_terms, warm, warm_terms, evaluate, limit):
    """Find a better feasible point along the path back to the ordinary FIT."""
    def score(terms):
        return terms[0] + terms[2]

    if warm_terms[1] <= limit:
        return (warm, warm_terms) if score(warm_terms) < score(local_terms) else (reference, local_terms)

    best, best_terms = reference, local_terms
    left, right = 0., 1.
    for _ in range(8):
        step = (left + right) / 2
        trial = {name: array + step * (warm[name] - array) for name, array in reference.items()}
        terms = evaluate(trial)
        if all(map(isfinite, terms)) and terms[3] > 0 and terms[1] <= limit:
            left = step
            if score(terms) < score(best_terms):
                best, best_terms = trial, terms
        else:
            right = step
    return best, best_terms


class DensityFit:
    """Fit a normalized MPS to a layered MPO–MPS time step.

    The objective combines pure-state infidelity, mean squared Frobenius
    error of the patch density matrices, and weighted squared errors of
    full-chain MPO expectations. ``observables`` contains ``(mpo, weight)``
    pairs. MPOs may be Quimb operators or Pepsy ``FirstDegreeMPO`` objects.
    ``patches=None`` selects sliding windows of width ``patch_size``
    (up to the chain length). Explicit patches contain distinct, zero-based
    MPS site indices and may be nonconsecutive.

    Ordinary FIT initializes the trial state. Autodiff refines its tensors
    at fixed ranks against the cached post-step targets. ``n_steps=0``
    returns the ordinary FIT baseline. NumPy inputs use JAX for optimization
    and return NumPy arrays. Native dense JAX and Torch inputs retain their
    backend. The operator and reference state are treated as fixed data.

    Set ``local_slack`` to a nonnegative fraction to fit densities first.
    A feasibility-checked search toward ordinary FIT then tries to recover
    fidelity within that fractional increase in the fitted density error.
    """

    def __init__(
        self, max_bond, *, patches=None, patch_size=3, density_weight=1.0,
        observables=(), fit_sweeps=2, n_steps=20, solver="scipy",
        solver_options=None, contraction_opt=None, local_slack=None,
    ):
        self.max_bond = normalize_integer(max_bond, name="max_bond")
        self.patch_size = normalize_integer(patch_size, name="patch_size")
        self.fit_sweeps = normalize_integer(fit_sweeps, name="fit_sweeps")
        self.n_steps = normalize_integer(n_steps, name="n_steps")
        if min(self.max_bond, self.patch_size, self.fit_sweeps) < 1 or self.n_steps < 0:
            raise ValueError("max_bond, patch_size and fit_sweeps must be positive and n_steps nonnegative.")
        self.patches = None if patches is None else tuple(
            normalize_integer_tuple(patch, name="patch", allow_scalar=False) for patch in patches
        )
        self.density_weight = _nonnegative(density_weight, "density_weight")
        self.local_slack = None if local_slack is None else _nonnegative(local_slack, "local_slack")
        if self.local_slack is not None and (not self.density_weight or self.patches == ()):
            raise ValueError("local_slack requires an active patch density loss.")
        self.observables = tuple((op, _nonnegative(weight, "observable weight")) for op, weight in observables)
        self.solver = solver
        self.solver_options = dict(solver_options or {})
        self.contraction_opt = (build_optimizer(parallel=False, max_repeats=16, max_time=None)
                                if contraction_opt is None else contraction_opt)
        self._loss_layout = None

    def run(self, state, mpo, *, return_info=False):
        """Return the fitted MPS, optionally with per-term losses and solver history."""
        _validate_network(state, qtn.MatrixProductState)
        dimensions = tuple(state.phys_dim(i) for i in range(state.L))
        observables = tuple((op, weight) for op, weight in self.observables if weight)
        operators = tuple(
            op.to_mpo() if isinstance(op, FirstDegreeMPO) else op
            for op in (mpo, *(op for op, _ in observables))
        )
        for op in operators:
            _validate_network(op, qtn.MatrixProductOperator, dimensions)
        width = min(self.patch_size, state.L)
        patches = self.patches
        if patches is None:
            patches = tuple(tuple(range(i, i + width)) for i in range(state.L - width + 1))
        for patch in patches:
            if not patch or len(set(patch)) != len(patch) or min(patch) < 0 or max(patch) >= state.L:
                raise ValueError(f"Invalid density patch {patch} for a chain of length {state.L}.")
        context, convert = _working_arrays(state, (state, *operators))
        _patch_backend_string_namespace_key()
        with context:
            source = _prepare(state, convert)
            prepared = tuple(_prepare(op, convert) for op in operators)
            for op in prepared:
                op.site_tag_id = source.site_tag_id
            observables = tuple((op, weight) for op, (_, weight) in zip(prepared[1:], observables))
            target = source.gate_with_op_lazy(prepared[0])
            result, info = self._fit(target, patches if self.density_weight else (), observables)
        if ar.infer_backend(state.tensors[0].data) == "numpy":
            result.apply_to_arrays(ar.to_numpy)
        return (result, info) if return_info else result

    def _fit(self, target, patches, observables):
        optimize = self.contraction_opt
        target_norm, target_densities = _norm_and_densities(target, patches, optimize)
        norm_value = to_float(target_norm)
        if not isfinite(norm_value) or norm_value <= 0:
            raise ValueError("The MPO–MPS target must have a finite, positive norm.")
        target_values = _expectations(target, observables, target_norm, optimize)

        if target.L == 1:
            guess = target.copy()
            guess.contract_tags_(target.site_tag(0), optimize=optimize)
        else:
            guess = qtn.tensor_network_1d_compress(
                target, method="zipup", max_bond=self.max_bond, cutoff=0.0,
                canonize=False, optimize=optimize,
            )
            fit = FIT(target, p=guess, cutoffs=0.0, contraction_opt=optimize, site_tag_id=guess.site_tag_id)
            fit.run_eff(n_iter=self.fit_sweeps, block_size=2, max_bond=self.max_bond,
                        cutoff=0.0, collect_split_diagnostics=False)
            guess = fit.p
        guess.exponent = 0.0
        for tensor in guess:
            tensor.modify(left_inds=None)
        initial, skeleton = qtn.pack(guess)
        target_params, target_skeleton = qtn.pack(target)
        packed_operators = tuple(qtn.pack(op) for op, _ in observables)
        weights = tuple(weight for _, weight in observables)
        local_first = self.local_slack is not None
        layout = (patches, weights, self.density_weight, id(optimize), local_first,
                  _network_layout(guess), _network_layout(target),
                  tuple(_network_layout(op) for op, _ in observables))
        cached = self._loss_layout
        reused = cached is not None and cached[0] == layout
        if reused:
            _, parts, loss = cached
        else:
            parts, loss = _loss_parts(
                skeleton, target_skeleton, tuple(shell for _, shell in packed_operators), weights,
                patches, self.density_weight, optimize, local_first,
            )
            self._loss_layout = (layout, parts, loss)
        data = (target_params, tuple(params for params, _ in packed_operators),
                target_norm, target_densities, target_values)

        def total(terms):
            return terms[0] + self.density_weight * terms[1] + terms[2]

        def evaluate(params):
            return tuple(map(to_float, parts(params, *data)))

        start = evaluate(initial)
        if not all(map(isfinite, start)) or start[3] <= 0:
            raise FloatingPointError("The ordinary FIT warm start has invalid norm or loss.")
        result, end, history = guess, start, []
        solver_reason = None
        local_terms, limit = start, None
        if self.n_steps and (patches or observables):
            solve = GradientOptimizer(
                solver=self.solver, options=self.solver_options, n_steps=self.n_steps,
            ).run(params_init=initial, loss_fn=_LossWithData(loss, data))
            arrays, history, solver_reason = solve.params, solve.history, solve.convergence_reason
            terms = evaluate(arrays)
            valid = all(map(isfinite, terms)) and terms[3] > 0
            if local_first:
                if valid and terms[1] < start[1]:
                    local_terms = terms
                else:
                    arrays = initial
                limit = local_terms[1] * (1 + self.local_slack)
                final, end = _recover_global_fit(arrays, local_terms, initial, start, evaluate, limit)
                result = qtn.unpack(final, skeleton)
            elif valid and total(terms) <= total(start):
                result, end = qtn.unpack(arrays, skeleton), terms
        result[0].modify(data=result[0].data / sqrt(end[3]))
        info = {
            "initial_loss": total(start),
            "loss": total(end),
            "initial_fidelity": 1 - start[0],
            "fidelity": 1 - end[0],
            "initial_density_error": start[1],
            "density_error": end[1],
            "initial_observable_error": start[2],
            "observable_error": end[2],
            "history": history,
            "solver_reason": solver_reason,
            "reused_loss_layout": reused,
        }
        if limit is not None:
            info.update(local_reference_fidelity=1 - local_terms[0],
                        local_reference_density_error=local_terms[1], local_density_limit=limit)
        return result, info
