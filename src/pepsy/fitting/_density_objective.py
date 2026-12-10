"""Normalized tensor-network readouts and differentiable DensityFit objectives."""

from math import prod, sqrt

import autoray as ar
import quimb.tensor as qtn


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
    return _overlap_and_densities(norm, state, patches, optimize, bra_tag, normalize=True)


def _overlap_and_densities(overlap, state, patches, optimize, bra_tag, *, normalize=False):
    """Read patch matrices from a ket and bra with aligned sites."""
    left, right, scalar = _window_environments(overlap, patches, optimize)

    densities = []
    for patch in patches:
        start, stop = min(patch), max(patch)
        ket_inds = tuple(state.site_ind(i) for i in patch)
        bra_inds = tuple(qtn.rand_uuid() for _ in patch)
        window = overlap.select(state.site_tags[start:stop + 1], which="any", virtual=False)
        window.select(bra_tag).reindex_(dict(zip(ket_inds, bra_inds)))
        if start:
            window |= left[start]
        if stop < state.L - 1:
            window |= right[stop]
        matrix = window.contract(all, output_inds=ket_inds + bra_inds, optimize=optimize).data
        dim = prod(state.ind_size(ix) for ix in ket_inds)
        matrix = matrix.reshape((dim, dim))
        densities.append(matrix / scalar if normalize else matrix)
    return scalar, tuple(densities)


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


def _trace_normalized_overlap(ket, bra, ket_trace, bra_trace, optimize):
    # Applying the scales to the copied layers keeps their raw second
    # moments from overflowing or underflowing before normalization.
    network, ket_layer, bra_layer = ket.make_overlap(bra, layer_tags=None, return_all=True)
    for layer, trace in ((ket_layer, ket_trace), (bra_layer, bra_trace)):
        tensor = layer.tensors[0]
        tensor.modify(data=tensor.data / trace)
    return network.contract(all, optimize=optimize).real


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
        squared_norm = (_trace_normalized_overlap(target, target, normalization, normalization, optimize)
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


def _loss_parts(candidate_skeleton, target_skeleton, operator_skeletons, patches, refine_patches, optimize,
                local_first, density_constrained, constraint_count, density_mpo, read_densities):
    all_patches = patches + refine_patches
    n_local = len(patches)

    def mean_error(densities, target_densities):
        if hasattr(densities, "shape") and hasattr(target_densities, "shape"):
            error = _square_norm(densities - target_densities)
        elif target_skeleton is None and len(densities):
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
            candidate_squared = _trace_normalized_overlap(candidate, candidate, norm, norm, optimize)
            match_dtype(candidate, target_params)
            overlap = _trace_normalized_overlap(target, candidate, trace, norm, optimize)
            error = squared_norm + candidate_squared - 2 * overlap
            return ar.do("clip", error, 0., None, like=error)
        overlap = target.make_overlap(candidate, layer_tags=None).contract(all, optimize=optimize)
        # Take the ratio before squaring. Both norms and the overlap can be
        # finite even when the squared overlap or product of norms overflows.
        amplitude = overlap / (ar.do("sqrt", norm) * ar.do("sqrt", target_norm))
        error = 1 - _square_norm(amplitude)
        # Independent overlap and norm contractions can round the fidelity
        # above one, particularly for an already converged complex64 fit.
        return ar.do("clip", error, 0., None, like=error)

    def measure(candidate, operator_params, norm, target_values, start, stop):
        if density_mpo and start < stop:
            match_dtype(candidate, operator_params[start])
        operators = tuple(qtn.unpack(arrays, skeleton) for arrays, skeleton in zip(
            operator_params[start:stop], operator_skeletons[start:stop],
        ))
        expect = _mpo_expectations if density_mpo else _expectations
        values = expect(candidate, operators, norm, optimize)
        return tuple(_square_norm(value - reference) for value, reference in zip(values, target_values[start:stop]))

    def parts(params, target_params, operator_params, target_norm, target_densities, target_values,
              _density_weight, weights, _bounds, _global_weight):
        candidate = qtn.unpack(params, candidate_skeleton)
        norm, densities = read_densities(candidate, all_patches, optimize)
        density_error = mean_error(densities[:n_local], target_densities[:n_local])
        distance = 0.
        if target_skeleton is not None:
            target = qtn.unpack(target_params, target_skeleton)
            distance = global_error(candidate, target, norm, target_norm, target_params)
        errors = measure(candidate, operator_params, norm, target_values, 0, len(operator_params))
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
        score = 0.
        if refine_patches:
            score = mean_error(densities, target_densities[n_local:])
        elif target_skeleton is not None:
            target = qtn.unpack(target_params, target_skeleton)
            score = global_weight * global_error(candidate, target, norm, target_norm, target_params)
        errors = measure(candidate, operator_params, norm, target_values, 0, len(weights))
        return score + sum(weight * error for weight, error in zip(weights, errors))

    def expectation_constraint(offset):
        def expectation_error(params, _target, operator_params, _norm, _densities, target_values,
                              _density_weight, weights, _bounds, _global_weight):
            candidate = qtn.unpack(params, candidate_skeleton)
            norm, _ = read_densities(candidate, (), optimize)
            index = len(weights) + offset
            return measure(candidate, operator_params, norm, target_values, index, index + 1)[0]

        return expectation_error

    if density_constrained or constraint_count:
        def loss(params, _target, operator_params, _norm, target_densities, target_values,
                 _density_weight, weights, bounds, _global_weight):
            candidate = qtn.unpack(params, candidate_skeleton)
            norm, densities = read_densities(candidate, patches if density_constrained else (), optimize)
            errors = measure(candidate, operator_params, norm, target_values, len(weights), len(operator_params))
            if density_constrained:
                errors = (mean_error(densities, target_densities[:n_local]), *errors)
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

    constraints = ((local_error,) if density_constrained else ()) + tuple(
        expectation_constraint(index) for index in range(constraint_count)
    )
    return parts, loss, local_error, refine_loss, refine_score, constraints
