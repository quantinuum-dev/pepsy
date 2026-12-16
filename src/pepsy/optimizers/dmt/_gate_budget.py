"""Shape-based budgets for exact MPS gate batches."""

from contextlib import ExitStack
from hashlib import blake2b
from math import log10

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ...fitting._density_objective import _network_layout, _swap_replica_windows
from ...operators import FirstDegreeMPO
from ...operators.circuit_lightcone import CircuitLightCone, _LightConeContractions


def _within_budget(cost, limits):
    log_flops, peak_bytes = limits
    return ((log_flops is None or cost["log10_flops"] < log_flops)
            and (peak_bytes is None or cost["peak_memory_bytes"] <= peak_bytes))


def _gate_signature(gates):
    # Diagonality and the rank of a split gate can depend on its entries.
    result = []
    for gate, sites in gates:
        array = np.ascontiguousarray(ar.to_numpy(gate))
        result.append((sites, array.shape, array.dtype.str, blake2b(array, digest_size=16).digest()))
    return tuple(result)


def _scalar_cost(networks, optimize):
    flops, peak = 0, 0
    for network in networks:
        tree = network.contraction_tree(optimize=optimize, output_inds=())
        dtype = np.dtype(ar.get_dtype_name(network.tensors[0].data))
        flops += (4 if dtype.kind == "c" else 2) * int(tree.total_flops())
        peak = max(peak, dtype.itemsize * int(tree.peak_size()))
    return flops, peak


def _scalar_networks(state, operators):
    yield state.make_overlap(state, layer_tags=None)
    for operator in operators:
        acted = state.gate_with_op_lazy(operator)
        yield acted.make_overlap(state, layer_tags=None)


def _uncontracted_patch_replicas(state, patches):
    # Keep the uncontracted exteriors in the cost graph. Planning must not
    # execute potentially over-budget contractions to build the environments.
    ket_tag, bra_tag = qtn.rand_uuid(), qtn.rand_uuid()
    norm = state.make_norm(mangle_append=True, layer_tags=(ket_tag, bra_tag))
    return tuple((norm, tuple(state.site_ind(site) for site in patch), bra_tag) for patch in patches)


def _scalar_patch_cost(first, second, optimize):
    pairs = (_swap_replica_windows(a, b) for a, b in zip(first, second, strict=True))
    return _scalar_cost(((left | right).squeeze() for left, right in pairs), optimize)


def _contraction_cost(target, forward, rdm=(0, 0)):
    components = target, forward, rdm
    flops = sum(work for work, _ in components)
    return dict(flops=flops, log10_flops=log10(flops) if flops else float("-inf"),
                peak_memory_bytes=max(peak for _, peak in components),
                rdm_target_flops=rdm[0], global_target_flops=target[0],
                fit_forward_flops=forward[0])


def plan_exact_gate_batches(fitter, state, gates, cap, limits):
    """Choose consecutive prefixes from the fixed MPS layout and gate topology."""
    from ._fit import (
        _align_site_tags,
        _layered_gate_target,
        _observable_terms,
        _order_network_cores,
        _patch_supports,
        _prepare,
        _rename_colliding_bonds,
        _validate_network,
        _working_arrays,
    )

    patches = ()
    if fitter.density_weight or fitter.density_tolerance is not None:
        patches = _patch_supports(state.L, fitter.patch_size, fitter.patches, fitter.lattice)
    if fitter.refine_patch_size is not None or fitter.refine_patches is not None:
        patches += _patch_supports(state.L, fitter.refine_patch_size, fitter.refine_patches, fitter.lattice)
    patches = tuple(dict.fromkeys(patches))
    measured = [(term[0], len(term) == 2 or term[2] is None)
                for term in _observable_terms(fitter.observables) if term[1]]
    measured.extend((op, reference is None) for op, reference, _ in fitter.expectation_constraints)
    operators = tuple(op.to_mpo() if isinstance(op, FirstDegreeMPO) else op for op, _ in measured)
    for op in operators:
        _validate_network(op, qtn.MatrixProductOperator, (2,) * state.L)
    readout = tuple(use for _, use in measured)
    optimize = fitter.contraction_opt
    weighted_global = bool(fitter.global_weight)
    scalar_patches = fitter._use_scalar_rdms(getattr(fitter, "_patch_plan", None) is not None) and bool(patches)
    layered = scalar_patches or weighted_global or any(readout) or fitter.initial_guess == "fit"
    sample = state.tensors[0].data
    dmrg = isinstance(fitter.solver, str) and fitter.solver.strip().lower() == "dmrg"
    preserve_numpy = dmrg or fitter.fit_init_strategy == "guess-src"
    fit_dtype = fitter._fit_dtype()
    signature = (id(optimize), ar.infer_backend(sample), str(getattr(sample, "device", None)),
                 _network_layout(state), _gate_signature(gates), cap, limits, patches, readout,
                 tuple(map(_network_layout, operators)), weighted_global, layered, scalar_patches,
                 fit_dtype, preserve_numpy)
    cache = fitter._gate_budget_plans
    if signature in cache:
        cache.move_to_end(signature)
        return cache[signature], True

    context, convert = _working_arrays(state, (state, *operators), complex_required=True,
                                       dtype=fit_dtype, preserve_numpy=preserve_numpy)
    with ExitStack() as stack:
        stack.enter_context(context)
        source = fitter._prepare_state(state, convert)
        rdm_source = state
        if patches and not scalar_patches and (fit_dtype is not None or fitter._normalize_input):
            rdm_context, to_rdm = _working_arrays(state, (state,), dtype=fit_dtype, preserve_numpy=True)
            stack.enter_context(rdm_context)
            rdm_source = fitter._prepare_state(state, to_rdm)
        measured = tuple(_order_network_cores(_prepare(op, convert, normalize=False), "lrud") for op in operators)
        for op in measured:
            _align_site_tags(op, source.site_tag_id)
            _rename_colliding_bonds(op, set(source.outer_inds()))
        target_ops = tuple(op for op, use in zip(measured, readout, strict=True) if use)
        contractions = _LightConeContractions(optimize, cache_dir=None)
        # Candidate-only contractions have the same shape for every prefix.
        candidate = _scalar_cost(_scalar_networks(source, measured), optimize)
        if scalar_patches:
            candidate_windows = _uncontracted_patch_replicas(source, patches)
            purity = _scalar_patch_cost(candidate_windows, candidate_windows, optimize)
            candidate = candidate[0] + purity[0], max(candidate[1], purity[1])
        schedule = []
        start = 0
        while start < len(gates):
            accepted = None
            stop = len(gates) if cap is None else min(start + cap, len(gates))
            for end in range(start + 1, stop + 1):
                batch = gates[start:end]
                target = _layered_gate_target(source, batch, convert) if layered else source
                target_cost = _scalar_cost(_scalar_networks(target, target_ops), optimize)
                overlap = (_scalar_cost((target.make_overlap(source, layer_tags=None),), optimize)
                           if weighted_global else (0, 0))
                fit_cost = candidate[0] + overlap[0], max(candidate[1], overlap[1])
                total = _contraction_cost(target_cost, fit_cost)
                if not _within_budget(total, limits):
                    break
                if scalar_patches:
                    target_windows = _uncontracted_patch_replicas(target, patches)
                    rdm_cost = _scalar_patch_cost(target_windows, target_windows, optimize)
                    cross = _scalar_patch_cost(candidate_windows, target_windows, optimize)
                    fit_cost = fit_cost[0] + cross[0], max(fit_cost[1], cross[1])
                    total = _contraction_cost(target_cost, fit_cost, rdm_cost)
                elif patches:
                    cone = CircuitLightCone._from_prepared_gates(source.L, batch, patches, optimize)
                    cone._contractions = contractions
                    total = _contraction_cost(target_cost, fit_cost, cone._plan_mps_contractions(rdm_source))
                if not _within_budget(total, limits):
                    break
                accepted = end, total
            if accepted is None:
                raise ValueError(f"Post-handoff gate at offset {start} exceeds the exact DMT contraction budget "
                                 f"(at least {total['flops']} FLOPs, {total['peak_memory_bytes']} peak bytes).")
            end, cost = accepted
            schedule.append((start, end, cost))
            start = end
    result = tuple(schedule)
    cache[signature] = result
    if len(cache) > 4:
        cache.popitem(last=False)
    return result, False
