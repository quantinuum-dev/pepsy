"""Fit a pure MPS or density MPO with local density and observable controls."""

from collections.abc import Mapping
from contextlib import nullcontext
from functools import lru_cache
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
from ._density_mpo import _batched_qubit_mpo_densities, _operator_vectors, _rdm_coordinates, _real_mpo_guess, _restore_mpo
from ._density_refine import _refine_density_fit
from ._density_warmup import _warmup_environments
from .local import FIT


def _nonnegative(value, name):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


@lru_cache(maxsize=16)
def _patch_supports(length, width, explicit, lattice):
    if explicit is not None:
        for patch in explicit:
            if not patch or len(set(patch)) != len(patch) or min(patch) < 0 or max(patch) >= length:
                raise ValueError(f"Invalid density patch {patch} for a chain of length {length}.")
        return explicit
    width = min(width, length)
    if lattice is None:
        return tuple(tuple(range(i, i + width)) for i in range(length - width + 1))
    order = {site: i for i, site in enumerate(lattice.sites)}
    return tuple(tuple(sorted(order[site] for site in shape.sites))
                 for shape in lattice.connected_cluster_shapes(width, min_sites=width))


def _working_arrays(state, networks, *, complex_required=False):
    sample = state.tensors[0].data
    backend = ar.infer_backend(sample)
    arrays = tuple(tensor.data for tn in networks for tensor in tn)
    if backend not in {"numpy", "jax", "torch"} or any(
        ar.infer_backend(array) not in {"numpy", backend} for array in arrays
    ):
        raise TypeError("DensityFit requires dense NumPy, JAX, or Torch networks on a common backend.")
    dtype = np.result_type(*(ar.get_dtype_name(array) for array in arrays), np.float32)
    if complex_required:
        dtype = np.result_type(dtype, np.complex64)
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
        if isinstance(network, qtn.MatrixProductState):
            if tuple(network.phys_dim(i) for i in range(network.L)) != dimensions:
                raise ValueError("The state and global target must have matching physical dimensions.")
            return
        upper = tuple(network.phys_dim(i, which="upper") for i in range(network.L))
        lower = tuple(network.phys_dim(i, which="lower") for i in range(network.L))
        if upper != dimensions or lower != dimensions:
            raise ValueError("The state and each MPO must have matching physical dimensions.")


def _prepare(network, convert, *, normalize=True):
    network = network.copy()
    network.apply_to_arrays(convert)
    if normalize:
        # The state and propagation step only enter normalized readouts.
        network.exponent = 0.0
    elif network.exponent:
        network.distribute_exponent()
    return network


def _align_site_indices(network, site_ind_id):
    """Align physical outputs without merging them with reference internals."""
    desired = {site_ind_id.format(i) for i in range(network.L)}
    # A caller's MPO physical legs become internal after vectorization, and
    # arbitrary reference bonds can also use the candidate's output names.
    # Rename those contracted legs before changing the open physical format.
    network.reindex_({ix: qtn.rand_uuid() for ix in network.inner_inds() if ix in desired})
    network.site_ind_id = site_ind_id


def _window_environments(network, patches, optimize):
    if not patches:
        return {}, {}, network.contract(all, optimize=optimize).real
    left = network.compute_left_environments(optimize=optimize) if network.L > 1 else {}
    # Quimb's right sweep does not forward the optimizer on every bond.
    # Stop once the right environment of the earliest patch end is ready.
    right = {}
    for site in range(network.L - 1, min(map(max, patches)), -1):
        window = network.select(network.site_tag(site))
        if site in right:
            window |= right[site]
        right[site - 1] = window.contract(all, optimize=optimize, drop_tags=True)
    last = network.select(network.site_tag(network.L - 1))
    if network.L > 1:
        last |= left[network.L - 1]
    return left, right, last.contract(all, optimize=optimize).real


def _norm_and_densities(state, patches, optimize):
    """Contract normalized RDMs while keeping the state layers separate."""
    bra_tag = qtn.rand_uuid()
    norm = state.make_norm(mangle_append=True, layer_tags=(qtn.rand_uuid(), bra_tag))
    left, right, norm_squared = _window_environments(norm, patches, optimize)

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


def _trace_and_densities(state, patches, optimize):
    """Trace identity coordinates and leave retained RDM coefficients open."""
    # A site has d**2 basis coefficients and Tr(B_0) = sqrt(d).
    factors = {ix: sqrt(sqrt(state.ind_size(ix))) for ix in state.site_inds}
    traced = state.isel(dict.fromkeys(factors, 0))
    left, right, identity = _window_environments(traced, patches, optimize)
    trace = identity * prod(factors.values())
    densities = []
    for patch in patches:
        start, stop = min(patch), max(patch)
        physical = tuple(state.site_ind(i) for i in patch)
        window = state.select(state.site_tags[start:stop + 1], which="any", virtual=False)
        window.isel_({state.site_ind(i): 0 for i in range(start, stop + 1) if i not in patch})
        if start:
            window |= left[start]
        if stop < state.L - 1:
            window |= right[stop]
        coefficients = window.contract(all, output_inds=physical, optimize=optimize).data.real
        # Identity is I / sqrt(d), so the trace factors on retained sites
        # are absent from the patch contraction but present in the norm.
        retained_factor = prod(factors[ix] for ix in physical)
        densities.append(coefficients / (identity * retained_factor))
    return trace, tuple(densities)


def _expectations(state, operators, norm_squared, optimize, references=None):
    references = (None,) * len(operators) if references is None else references
    return tuple(
        reference if reference is not None else
        state.gate_with_op_lazy(op).make_overlap(state, layer_tags=None)
        .contract(all, optimize=optimize) / norm_squared
        for op, reference in zip(operators, references)
    )


def _mpo_expectations(state, operators, trace, optimize, references=None):
    references = (None,) * len(operators) if references is None else references
    return tuple(
        reference if reference is not None else
        op.make_overlap(state, layer_tags=None).contract(all, optimize=optimize) / trace
        for op, reference in zip(operators, references)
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


def _read_target(target, operators, patches, optimize, references, density_mpo, read_densities, global_enabled=True):
    normalization, densities = read_densities(target, patches, optimize)
    if density_mpo:
        squared_norm = (target.make_overlap(target, layer_tags=None).contract(all, optimize=optimize).real
                        if global_enabled else 0.)
        values = _mpo_expectations(target, operators, normalization, optimize, references)
        return (normalization, squared_norm), densities, values
    return normalization, densities, _expectations(target, operators, normalization, optimize, references)


def _target_readout(target_skeleton, operator_skeletons, patches, optimize, density_mpo, read_densities,
                    global_enabled=True):
    def read(target_params, operator_params, references):
        target = qtn.unpack(target_params, target_skeleton)
        operators = tuple(qtn.unpack(arrays, skeleton) for arrays, skeleton in zip(
            operator_params, operator_skeletons,
        ))
        return _read_target(target, operators, patches, optimize, references, density_mpo, read_densities,
                            global_enabled)

    return read


def _prepare_rdm_targets(targets, patches, dimensions, convert, *, density_mpo=True):
    if not isinstance(targets, Mapping) or set(targets) != set(patches):
        raise ValueError("rdm_targets must map each configured patch, in its declared site order, to one RDM.")
    prepared = {}
    for patch, values in targets.items():
        if ar.infer_backend(values) not in {"numpy", "jax", "torch"}:
            raise TypeError("rdm_targets must contain dense NumPy, JAX, or Torch arrays.")
        matrix = np.asarray(ar.to_numpy(values))
        dims = tuple(dimensions[site] for site in patch)
        if matrix.shape != (prod(dims),) * 2 or matrix.dtype.kind not in "fc" or not np.isfinite(matrix).all():
            raise ValueError(f"RDM for patch {patch} must be a finite floating-point matrix of the physical dimensions.")
        tol = 64 * np.finfo(matrix.real.dtype).eps
        if (not np.allclose(matrix, matrix.conj().T, rtol=tol, atol=tol)
                or not np.isclose(matrix.trace(), 1., rtol=0., atol=tol)):
            raise ValueError(f"RDM for patch {patch} must be Hermitian and have trace one.")
        prepared[patch] = (convert(_rdm_coordinates(matrix, dims)).real if density_mpo
                           else convert(matrix))
    return tuple(prepared[patch] for patch in patches)


def _loss_parts(candidate_skeleton, target_skeleton, operator_skeletons, patches, refine_patches, optimize,
                local_first, density_constrained, constraint_count, density_mpo, read_densities):
    all_patches = patches + refine_patches
    n_local = len(patches)

    def mean_error(densities, target_densities):
        if target_skeleton is None and densities:
            delta = ar.do("concatenate", tuple((a - b).reshape(-1) for a, b in zip(densities, target_densities)))
            error = _square_norm(delta)
        else:
            error = sum(_square_norm(a - b) for a, b in zip(densities, target_densities))
        return error / max(1, len(densities))

    def local_error(params, _target, _operators, _norm, target_densities, _values, _weight, _weights, _bounds,
                    _global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        _, densities = read_densities(candidate, patches, optimize)
        return mean_error(densities, target_densities[:n_local])

    def match_dtype(candidate, target_params):
        if density_mpo:
            # Torch contractions require a common dtype. Optimized cores remain real.
            dtype = ar.get_dtype_name(next(iter(target_params.values())))
            candidate.apply_to_arrays(lambda array: ar.do("astype", array, dtype))

    def global_error(candidate, target, norm, target_norm, target_params):
        if density_mpo:
            trace, squared_norm = target_norm
            candidate_squared = candidate.make_overlap(candidate, layer_tags=None).contract(all, optimize=optimize)
            match_dtype(candidate, target_params)
            overlap = target.make_overlap(candidate, layer_tags=None).contract(all, optimize=optimize)
            error = squared_norm / trace**2 + candidate_squared.real / norm**2 - 2 * overlap.real / (trace * norm)
            return ar.do("clip", error, 0., None, like=error)
        overlap = target.make_overlap(candidate, layer_tags=None).contract(all, optimize=optimize)
        return 1 - _square_norm(overlap) / (norm * target_norm)

    def measure(candidate, operator_params, norm, target_values, count):
        if density_mpo and count:
            match_dtype(candidate, operator_params[0])
        operators = tuple(qtn.unpack(arrays, skeleton) for arrays, skeleton in zip(
            operator_params[:count], operator_skeletons,
        ))
        expect = _mpo_expectations if density_mpo else _expectations
        values = expect(candidate, operators, norm, optimize)
        return tuple(_square_norm(value - reference) for value, reference in zip(values, target_values))

    def parts(params, target_params, operator_params, target_norm, target_densities, target_values,
              _density_weight, weights, _bounds, _global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        norm, densities = read_densities(candidate, all_patches, optimize)
        density_error = mean_error(densities[:n_local], target_densities[:n_local])
        distance = 0.
        if target_skeleton is not None:
            target = qtn.unpack(target_params, target_skeleton)
            distance = global_error(candidate, target, norm, target_norm, target_params)
        errors = measure(candidate, operator_params, norm, target_values, len(operator_params))
        observable_error = sum(weight * error for weight, error in zip(weights, errors))
        terms = (distance, density_error, observable_error, norm, *errors[len(weights):])
        if refine_patches:
            terms += (mean_error(densities[n_local:], target_densities[n_local:]),)
        return terms

    def refine_score(terms, global_weight):
        return (terms[-1] if refine_patches else global_weight * terms[0]) + terms[2]

    def refine_loss(params, target_params, operator_params, target_norm, target_densities, target_values,
                    _density_weight, weights, _bounds, global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        norm, densities = read_densities(candidate, refine_patches, optimize)
        if refine_patches:
            score = mean_error(densities, target_densities[n_local:])
        else:
            target = qtn.unpack(target_params, target_skeleton)
            score = global_weight * global_error(candidate, target, norm, target_norm, target_params)
        errors = measure(candidate, operator_params, norm, target_values, len(weights))
        return score + sum(weight * error for weight, error in zip(weights, errors))

    if density_constrained or constraint_count:
        def loss(params, target_params, operator_params, target_norm, target_densities, target_values,
                 density_weight, weights, bounds, global_weight):
            terms = parts(params, target_params, operator_params, target_norm, target_densities,
                          target_values, density_weight, weights, bounds, global_weight)
            errors = (terms[1], *terms[4:]) if density_constrained else terms[4:]
            # Aim slightly inside the bounds so finite solver tolerances
            # can still produce a point that passes the exact checks below.
            return sum(ar.do("clip", error / limit - .95, 0., None, like=error) ** 2
                       for error, limit in zip(errors, bounds))
    elif local_first:
        def loss(params, *data):
            return data[5] * local_error(params, *data)
    else:
        def loss(params, target_params, operator_params, target_norm, target_densities, target_values,
                 density_weight, weights, bounds, global_weight):
            distance, density_error, observable_error, _ = parts(
                params, target_params, operator_params, target_norm, target_densities, target_values,
                density_weight, weights, bounds, global_weight,
            )
            return global_weight * distance + density_weight * density_error + observable_error

    return parts, loss, local_error, refine_loss, refine_score


def _recover_global_fit(reference, local_terms, warm, warm_terms, evaluate, feasible, global_weight=1.):
    """Find a better feasible point along the path back to the ordinary FIT."""
    def score(terms):
        return global_weight * terms[0] + terms[2]

    if feasible(warm_terms):
        return (warm, warm_terms) if score(warm_terms) < score(local_terms) else (reference, local_terms)

    best, best_terms = reference, local_terms
    left, right = 0., 1.
    for _ in range(8):
        step = (left + right) / 2
        trial = {name: array + step * (warm[name] - array) for name, array in reference.items()}
        terms = evaluate(trial)
        if all(map(isfinite, terms)) and terms[3] > 0 and feasible(terms):
            left = step
            if score(terms) < score(best_terms):
                best, best_terms = trial, terms
        else:
            right = step
    return best, best_terms


class DensityFit:
    """Fit a pure MPS or a Hermitian, trace-one density MPO at bounded rank.

    An evolution MPO ``W`` gives a layered target ``W @ psi`` for an MPS or
    ``W @ rho @ W†`` for a density MPO. The corresponding global losses are
    pure-state infidelity and squared Hilbert–Schmidt error after trace
    normalization. The density MPO uses real Hermitian coordinates. Its
    compression can yield negative eigenvalues. Both objectives also use
    mean squared Frobenius error of the patch densities and squared errors of
    full-chain MPO expectations. ``observables`` contains ``(mpo, weight)``
    pairs. MPOs may be Quimb operators or Pepsy ``FirstDegreeMPO`` objects.
    ``patches=None`` selects sliding windows of width ``patch_size``
    (up to the chain length). Explicit patches contain distinct, zero-based
    MPS site indices and may be nonconsecutive.

    Ordinary FIT is the default initializer. Autodiff refines the tensors
    at fixed ranks against the cached post-step targets. ``n_steps=0``
    evaluates the initial candidate with the default refinement budget.
    NumPy inputs use JAX for optimization and return NumPy arrays. Native
    dense JAX and Torch inputs retain their backend. The operator and
    reference state are treated as fixed data.

    Set ``local_slack=0`` to fit densities first and then refine the global
    score with the fitted patch error as an upper bound. Positive slack
    permits a fractional increase. ``refine_patch_size`` or ``refine_patches``
    selects a second set of RDMs as the refinement objective. ``refine_steps=0``
    runs the RDM fit alone. ``initial_guess='previous'`` starts from the input
    state, and ``lattice`` selects connected shapes in its site order.
    ``warmup_sweeps`` adds fixed-rank one-site RDM passes before autodiff.
    ``global_weight`` scales global agreement; zero omits its contractions
    and diagnostics. ``run(..., global_target=...)`` accepts a separate
    reference without changing supplied RDMs or evolution-MPO local targets.
    ``density_tolerance`` sets an absolute mean squared patch error bound.
    Each ``expectation_constraints`` entry is ``(mpo, reference, tolerance)``.
    ``None`` uses the current post-MPO expectation as the reference. A fixed
    reference can enforce the energy of the initial state. The constrained
    search raises if it cannot produce a feasible candidate.
    """

    # Small-system benchmarks can substitute an exact readout while sharing
    # both objectives, normalization, solver dispatch, and layout caching.
    _read_mps_densities = staticmethod(_norm_and_densities)

    def __init__(
        self, max_bond, *, patches=None, patch_size=3, density_weight=1.0,
        observables=(), fit_sweeps=2, n_steps=20, solver="scipy",
        solver_options=None, contraction_opt=None, local_slack=None,
        density_tolerance=None, expectation_constraints=(),
        initial_guess="fit", lattice=None, refine_patch_size=None, refine_patches=None, refine_steps=None,
        warmup_sweeps=0, global_weight=1.0,
    ):
        self.max_bond = normalize_integer(max_bond, name="max_bond")
        self.patch_size = normalize_integer(patch_size, name="patch_size")
        self.fit_sweeps = normalize_integer(fit_sweeps, name="fit_sweeps")
        self.n_steps = normalize_integer(n_steps, name="n_steps")
        self.warmup_sweeps = normalize_integer(warmup_sweeps, name="warmup_sweeps")
        if self.warmup_sweeps < 0:
            raise ValueError("warmup_sweeps must be nonnegative.")
        if min(self.max_bond, self.patch_size, self.fit_sweeps) < 1 or self.n_steps < 0:
            raise ValueError("max_bond, patch_size and fit_sweeps must be positive and n_steps nonnegative.")
        self.patches = None if patches is None else tuple(
            normalize_integer_tuple(patch, name="patch", allow_scalar=False) for patch in patches
        )
        self.density_weight = _nonnegative(density_weight, "density_weight")
        self.global_weight = _nonnegative(global_weight, "global_weight")
        self.local_slack = None if local_slack is None else _nonnegative(local_slack, "local_slack")
        if self.local_slack is not None and (not self.density_weight or self.patches == ()):
            raise ValueError("local_slack requires an active patch density loss.")
        if initial_guess not in {"fit", "previous"}:
            raise ValueError("initial_guess must be 'fit' or 'previous'.")
        if lattice is not None:
            from ..operators import ClusterLattice

            if not isinstance(lattice, ClusterLattice):
                raise TypeError("lattice must be a ClusterLattice in state site order.")
        if self.local_slack is None and any(value is not None for value in (
            refine_patch_size, refine_patches, refine_steps,
        )):
            raise ValueError("Refinement options require local_slack.")
        if refine_patch_size is not None and refine_patches is not None:
            raise ValueError("Choose either refine_patch_size or refine_patches.")
        self.initial_guess = initial_guess
        self.lattice = lattice
        self.refine_patch_size = (None if refine_patch_size is None else
                                  normalize_integer(refine_patch_size, name="refine_patch_size"))
        self.refine_patches = None if refine_patches is None else tuple(
            normalize_integer_tuple(patch, name="refine_patch", allow_scalar=False) for patch in refine_patches
        )
        self.refine_steps = None if refine_steps is None else normalize_integer(refine_steps, name="refine_steps")
        if (self.refine_patch_size is not None and self.refine_patch_size < 1) or self.refine_patches == ():
            raise ValueError("Refinement requires a positive patch size or a nonempty patch list.")
        if self.refine_steps is not None and self.refine_steps < 0:
            raise ValueError("refine_steps must be nonnegative.")
        self.observables = tuple((op, _nonnegative(weight, "observable weight")) for op, weight in observables)
        self.density_tolerance = (None if density_tolerance is None else
                                  _nonnegative(density_tolerance, "density_tolerance"))
        self.expectation_constraints = tuple(
            (op, None if reference is None else complex(reference), _nonnegative(tolerance, "expectation tolerance"))
            for op, reference, tolerance in expectation_constraints
        )
        if self.local_slack is not None and (self.density_tolerance is not None or self.expectation_constraints):
            raise ValueError("Choose either local_slack or explicit constraints for a fit.")
        if self.density_tolerance == 0 or (self.density_tolerance is not None and self.patches == ()):
            raise ValueError("density_tolerance requires a positive bound and active patches.")
        if any(tol <= 0 or (ref is not None and not (isfinite(ref.real) and isfinite(ref.imag)))
               for _, ref, tol in self.expectation_constraints):
            raise ValueError("Expectation constraints require positive tolerances and finite references.")
        self.solver = solver
        self.solver_options = dict(solver_options or {})
        self.contraction_opt = (build_optimizer(parallel=False, max_repeats=16, max_time=None)
                                if contraction_opt is None else contraction_opt)
        self._target_layout = None
        self._loss_layout = None

    def run(self, state, mpo=None, *, adjoint=False, return_info=False, rdm_targets=None, global_target=None):
        """Fit a post-step state or externally computed RDMs.

        ``rdm_targets`` maps the configured short and refinement patches to
        normalized density matrices in each patch's declared site order.
        Targets are fixed data, independent of the input candidate. An optional
        ``global_target`` supplies the MPS or density MPO used for global
        agreement. With an evolution MPO, local targets still come from its
        uncompressed action. Without a global target or evolution MPO,
        externally supplied RDMs select a local-only fit.
        """
        density_mpo = isinstance(state, qtn.MatrixProductOperator)
        _validate_network(state, qtn.MatrixProductOperator if density_mpo else qtn.MatrixProductState)
        if density_mpo:
            dimensions = tuple(state.phys_dim(i, which="upper") for i in range(state.L))
            if dimensions != tuple(state.phys_dim(i, which="lower") for i in range(state.L)):
                raise ValueError("A density MPO requires equal ket and bra dimensions.")
        else:
            dimensions = tuple(state.phys_dim(i) for i in range(state.L))
        if global_target is not None:
            _validate_network(global_target, qtn.MatrixProductOperator if density_mpo else qtn.MatrixProductState,
                              dimensions)
        observables = tuple((op, weight) for op, weight in self.observables if weight)
        constraints = self.expectation_constraints
        steps = () if mpo is None else (mpo,)
        operators = tuple(
            op.to_mpo() if isinstance(op, FirstDegreeMPO) else op
            for op in (*steps, *(op for op, _ in observables), *(op for op, _, _ in constraints))
        )
        for op in operators:
            _validate_network(op, qtn.MatrixProductOperator, dimensions)
        if self.lattice is not None and len(self.lattice.sites) != state.L:
            raise ValueError("The lattice and state must have the same number of sites.")
        patches = _patch_supports(state.L, self.patch_size, self.patches, self.lattice)
        if self.lattice is not None and self.patches is None and not patches:
            raise ValueError("The lattice has no connected density patches of the requested size.")
        refine_patches = ()
        if self.refine_patch_size is not None or self.refine_patches is not None:
            refine_patches = _patch_supports(state.L, self.refine_patch_size, self.refine_patches, self.lattice)
            if not refine_patches:
                raise ValueError("The lattice has no connected refinement patches of the requested size.")
        active_patches = patches if self.density_weight or self.density_tolerance is not None else ()
        needs_patches = self.local_slack is not None or self.density_tolerance is not None or self.warmup_sweeps
        if needs_patches and not active_patches:
            raise ValueError("RDM-first fitting, a patch bound, and one-site warm-up require active density patches.")
        global_enabled = bool(self.global_weight and (rdm_targets is None or steps or global_target is not None))
        if (rdm_targets is not None and not steps and global_target is None
                and (observables or any(ref is None for _, ref, _ in constraints))):
            raise ValueError("Post-step observable targets require an evolution MPO or global reference; "
                             "RDM-only fits may use explicit expectation references.")
        if (self.local_slack is not None and self.refine_steps and not refine_patches and not global_enabled):
            raise ValueError("Refinement requires a global target or refinement patches, or refine_steps=0.")
        references = () if global_target is None else (global_target,)
        context, convert = _working_arrays(state, (state, *operators, *references),
                                           complex_required=density_mpo or rdm_targets is not None)
        _patch_backend_string_namespace_key()
        with context:
            source = _prepare(state, convert)
            prepared = tuple(_prepare(op, convert, normalize=i < len(steps)) for i, op in enumerate(operators))
            for op in prepared:
                op.site_tag_id = source.site_tag_id
            step = prepared[0] if steps else None
            if adjoint and step is not None:
                step = step.H.partial_transpose(range(step.L))
            measured = prepared[len(steps):]
            previous = self.initial_guess == "previous"
            supplied_rdms = rdm_targets is not None
            if supplied_rdms:
                rdm_targets = _prepare_rdm_targets(rdm_targets, active_patches + refine_patches, dimensions, convert,
                                                   density_mpo=density_mpo)
            seed_previous = previous or (supplied_rdms and not steps and global_target is None)
            if density_mpo:
                target, measured, bases, guess = _operator_vectors(
                    source, step, measured, dimensions, convert, previous=seed_previous,
                )
            else:
                target = source if step is None else source.gate_with_op_lazy(step)
                guess = source.copy() if seed_previous else None
            if global_target is not None:
                # Preserve circuit/MPO local targets even when the global
                # reference was compressed more aggressively or independently.
                if not supplied_rdms and step is not None:
                    read = _trace_and_densities if density_mpo else self._read_mps_densities
                    _, rdm_targets = read(target, active_patches + refine_patches, self.contraction_opt)
                reference = _prepare(global_target, convert)
                reference.site_tag_id = source.site_tag_id
                if density_mpo:
                    reference_vector, _, _, _ = _operator_vectors(reference, None, (), dimensions, convert)
                    # Each vectorization avoids its own physical-index names.
                    # Independently supplied MPOs may therefore choose different
                    # coefficient names; align them before forming overlaps.
                    _align_site_indices(reference_vector, target.site_ind_id)
                    target = reference_vector
                else:
                    _align_site_indices(reference, source.site_ind_id)
                    target = reference
            result, info = self._fit(target, active_patches, refine_patches, measured,
                                     tuple(w for _, w in observables), guess=guess, density_mpo=density_mpo,
                                     rdm_targets=rdm_targets, global_enabled=global_enabled)
            if density_mpo:
                result = _restore_mpo(result, source, bases)
            elif global_target is not None:
                # The reference initializes numerical cores, not the output's
                # physical site metadata or user tags.
                for site in range(source.L):
                    result[site].modify(tags=source[site].tags)
        if ar.infer_backend(state.tensors[0].data) == "numpy":
            result.apply_to_arrays(ar.to_numpy)
        info.update(local_target_source=("supplied_rdms" if supplied_rdms else "evolution_mpo" if steps else
                                         "supplied_reference" if global_target is not None else "state"),
                    global_target_source=("supplied_reference" if global_target is not None else
                                          "evolution_mpo" if steps else "state") if global_enabled else None)
        return (result, info) if return_info else result

    def _fit(self, target, patches, refine_patches, operators, observable_weights, *, guess, density_mpo,
             rdm_targets=None, global_enabled=True):
        optimize = self.contraction_opt
        read_densities = _trace_and_densities if density_mpo else self._read_mps_densities
        read_target_densities = read_densities
        backend = ar.infer_backend(target.tensors[0].data)
        if (density_mpo and rdm_targets is not None and backend == "jax"
                and all(target.ind_size(ix) == 4 for ix in target.site_inds)):
            read_densities = _batched_qubit_mpo_densities
        compiled_readout = backend == "jax" and bool(patches or operators or density_mpo or global_enabled)
        if compiled_readout:
            import jax

        target_params, target_skeleton = qtn.pack(target) if global_enabled else (None, None)
        packed_operators = tuple(qtn.pack(op) for op in operators)
        operator_params = tuple(params for params, _ in packed_operators)
        operator_skeletons = tuple(shell for _, shell in packed_operators)
        weights = tuple(float(weight) for weight in observable_weights)
        density_weight = float(self.density_weight)
        global_weight = float(self.global_weight)
        density_constrained = self.density_tolerance is not None
        constraint_count = len(self.expectation_constraints)
        references = (None,) * len(weights) + tuple(ref for _, ref, _ in self.expectation_constraints)
        bounds = ((self.density_tolerance,) if density_constrained else ()) + tuple(
            tol ** 2 for _, _, tol in self.expectation_constraints
        )
        all_patches = patches + refine_patches
        target_layout = (patches, refine_patches, id(optimize), backend, density_mpo, read_densities,
                         _network_layout(target), global_enabled, rdm_targets is not None,
                         tuple(_network_layout(op) for op in operators))
        cached_target = self._target_layout
        read_patches = all_patches if rdm_targets is None else ()
        # Read local targets separately from the optional global overlap data.
        # Local-only mode omits the density-target Hilbert--Schmidt norm and
        # candidate-target global overlap, including in diagnostics.
        read_params, read_skeleton = qtn.pack(target)
        if compiled_readout and cached_target is not None and cached_target[0] == target_layout:
            target_norm, target_densities, target_values = cached_target[1](read_params, operator_params, references)
        else:
            target_norm, target_densities, target_values = _read_target(
                target, operators, read_patches, optimize, references, density_mpo, read_target_densities, global_enabled,
            )
            if compiled_readout:
                read_target = _target_readout(read_skeleton, operator_skeletons, read_patches, optimize,
                                              density_mpo, read_target_densities, global_enabled)
                self._target_layout = (target_layout, jax.jit(read_target))
        if rdm_targets is not None:
            target_densities = rdm_targets
        norm_value = to_float(target_norm[0] if density_mpo else target_norm)
        if not isfinite(norm_value) or norm_value <= 0:
            if density_mpo:
                raise ValueError("The density MPO target must have a finite, positive trace.")
            raise ValueError("The MPS target must have a finite, positive norm.")

        if guess is not None:
            if density_mpo:
                for tag in guess.site_tags:
                    guess.contract_tags_(tag, optimize=optimize)
            elif guess.L > 1 and guess.max_bond() > self.max_bond:
                guess = qtn.tensor_network_1d_compress(
                    guess, method="direct", max_bond=self.max_bond, cutoff=0.0, optimize=optimize,
                )
        elif target.L == 1:
            guess = target.copy()
            guess.contract_tags_(target.site_tag(0), optimize=optimize)
        else:
            guess = qtn.tensor_network_1d_compress(
                target, method="zipup", max_bond=self.max_bond, cutoff=0.0,
                canonize=False, optimize=optimize,
            )
            if density_mpo:
                guess.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                               site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
            fit = FIT(target, p=guess, cutoffs=0.0, contraction_opt=optimize, site_tag_id=guess.site_tag_id)
            fit.run_eff(n_iter=self.fit_sweeps, block_size=2, max_bond=self.max_bond,
                        cutoff=0.0, collect_split_diagnostics=False)
            guess = fit.p
        guess.exponent = 0.0
        if density_mpo:
            guess = _real_mpo_guess(guess, self.max_bond, optimize)
            trace, _ = _trace_and_densities(guess, (), optimize)
            trace = to_float(trace)
            precision = np.finfo(ar.get_dtype_name(guess.tensors[0].data)).eps
            if not isfinite(trace) or trace <= precision * norm_value:
                # Rank truncation can discard the entire trace sector, e.g.
                # when a prior fit has made the density operator indefinite.
                _, local = _trace_and_densities(target, tuple((i,) for i in range(target.L)), optimize)
                guess = qtn.MPS_product_state(local, site_tag_id=target.site_tag_id,
                                              site_ind_id=target.site_ind_id)
        warmup_errors = []
        if self.warmup_sweeps:
            local_targets = target_densities[:len(patches)]

            def warmup_error(candidate):
                norm, densities = read_densities(candidate, patches, optimize)
                norm = to_float(norm)
                if not isfinite(norm) or norm <= 0:
                    return float("inf")
                return to_float(sum(_square_norm(a - b) for a, b in zip(densities, local_targets))) / len(patches)

            if not isinstance(guess, qtn.MatrixProductState):
                guess.view_as_(qtn.MatrixProductState, L=target.L, cyclic=False,
                               site_tag_id=target.site_tag_id, site_ind_id=target.site_ind_id)
            fit = FIT(target, p=guess, contraction_opt=optimize, site_tag_id=guess.site_tag_id)
            warmup_errors = fit._run_one_site_warmup(
                self.warmup_sweeps,
                _warmup_environments(guess.L, patches, local_targets, optimize, density_mpo),
                warmup_error,
            )
            guess = fit.p
        for tensor in guess:
            tensor.modify(left_inds=None)
        initial, skeleton = qtn.pack(guess)
        local_first = self.local_slack is not None
        layout = (target_layout, local_first, density_constrained, constraint_count, _network_layout(guess))
        cached = self._loss_layout
        reused = cached is not None and cached[0] == layout
        if reused:
            _, parts, loss, local_error, refine_loss, refine_score, compiled_parts = cached
        else:
            parts, loss, local_error, refine_loss, refine_score = _loss_parts(
                skeleton, target_skeleton, operator_skeletons, patches, refine_patches, optimize, local_first,
                density_constrained, constraint_count, density_mpo, read_densities,
            )
            compiled_parts = None
            if compiled_readout:
                compiled_parts = jax.jit(lambda params, *args: jax.numpy.stack(parts(params, *args)))
            self._loss_layout = (layout, parts, loss, local_error, refine_loss, refine_score, compiled_parts)
        data = (target_params, operator_params, target_norm, target_densities, target_values,
                density_weight, weights, bounds, global_weight)

        def total(terms):
            return global_weight * terms[0] + density_weight * terms[1] + terms[2]

        def evaluate(params):
            if compiled_parts is not None and (reused or rdm_targets is not None):
                return tuple(jax.device_get(compiled_parts(params, *data)).tolist())
            return tuple(map(to_float, parts(params, *data)))

        def feasible(terms):
            errors = (terms[1], *terms[4:]) if density_constrained else terms[4:]
            return all(error <= bound for error, bound in zip(errors, bounds))

        start = evaluate(initial)
        if not all(map(isfinite, start)) or start[3] <= 0:
            raise FloatingPointError("The DensityFit initial guess has invalid norm or loss.")
        result, end, history = guess, start, []
        solver_reason = None
        local_terms, local_arrays = start, initial
        constrained = bool(bounds)
        if self.n_steps and (patches or operators or density_mpo or global_enabled) and (not constrained or not feasible(start)):
            solve = GradientOptimizer(
                solver=self.solver, options=self.solver_options, n_steps=self.n_steps,
            ).run(params_init=initial, loss_fn=_LossWithData(loss, data))
            arrays, history, solver_reason = solve.params, solve.history, solve.convergence_reason
            terms = evaluate(arrays)
            valid = all(map(isfinite, terms)) and terms[3] > 0
            if constrained:
                if valid and feasible(terms):
                    final, end = _recover_global_fit(arrays, terms, initial, start, evaluate, feasible, global_weight)
                    result = qtn.unpack(final, skeleton)
                else:
                    end = terms
            elif local_first:
                if valid and terms[1] < start[1]:
                    local_terms, local_arrays = terms, arrays
            elif valid and total(terms) <= total(start):
                result, end = qtn.unpack(arrays, skeleton), terms
        if constrained and not (all(map(isfinite, end)) and end[3] > 0 and feasible(end)):
            errors = tuple(sqrt(error) if error >= 0 else float("nan") for error in end[4:])
            raise RuntimeError(f"DensityFit found no feasible fit. Patch error={end[1]:.6g}, expectation errors={errors}.")
        if local_first:
            limit = local_terms[1] * (1 + self.local_slack)
            refine_steps = self.n_steps if self.refine_steps is None else self.refine_steps
            if not global_enabled and not refine_patches:
                refine_steps = 0
            final, end = local_arrays, local_terms
            refine_history, refine_reason = [], None
            if refine_steps:
                arrays, refine_history, refine_reason = _refine_density_fit(
                    local_arrays, _LossWithData(refine_loss, data), _LossWithData(local_error, data),
                    limit=limit, n_steps=refine_steps,
                )
                terms = evaluate(arrays)
                if (all(map(isfinite, terms)) and terms[3] > 0 and terms[1] <= limit
                        and refine_score(terms, global_weight) < refine_score(end, global_weight)):
                    final, end = arrays, terms
            result = qtn.unpack(final, skeleton)
        normalization = end[3] if density_mpo else sqrt(end[3])
        result[0].modify(data=result[0].data / normalization)
        info = {
            "initial_loss": total(start),
            "loss": total(end),
            "initial_density_error": start[1],
            "density_error": end[1],
            "initial_observable_error": start[2],
            "observable_error": end[2],
            "history": history,
            "solver_reason": solver_reason,
            "reused_loss_layout": reused,
            "warmup_density_errors": warmup_errors,
        }
        if global_enabled:
            if density_mpo:
                info.update(initial_hilbert_schmidt_error=start[0], hilbert_schmidt_error=end[0])
            else:
                info.update(initial_fidelity=1 - start[0], fidelity=1 - end[0])
        if local_first:
            if global_enabled:
                if density_mpo:
                    info["local_reference_hilbert_schmidt_error"] = local_terms[0]
                else:
                    info["local_reference_fidelity"] = 1 - local_terms[0]
            info.update(local_reference_density_error=local_terms[1], local_density_limit=limit,
                        refinement_accepted=final is not local_arrays,
                        refinement_history=refine_history,
                        refinement_solver_reason=refine_reason)
            if global_enabled or refine_patches:
                info.update(local_reference_refinement_error=refine_score(local_terms, global_weight),
                            refinement_error=refine_score(end, global_weight))
        if constrained:
            info.update(constraints_met=True, expectation_errors=tuple(sqrt(error) for error in end[4:]))
        return result, info
