"""Shape-based budgets for exact MPS gate batches."""

from contextlib import ExitStack
from functools import lru_cache
from hashlib import blake2b
from itertools import groupby
from math import log10, log2, prod

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ...fitting._density_mpo import _operator_vectors
from ...fitting._density_objective import (
    _contraction_layout,
    _network_layout,
    _select_identity_coordinates,
    _swap_replica_windows,
)
from ...operators import FirstDegreeMPO
from ...operators.circuit_lightcone import (
    CircuitLightCone,
    _backward_support_cones,
    _is_diagonal_gate,
    _LightConeContractions,
)


class _DmtContractionBudgetError(ValueError):
    """The planned contraction costs cannot satisfy the supplied limits."""


@lru_cache(maxsize=128)
def _compiled_gate_order(supports, diagonal, order, coordinates, shape, periodic, patch_masks):
    """Compile a topology-only order for the commuting two-site blocks."""
    def sweep_key(index):
        left, right = sorted(supports[index])
        return left, right - left

    def chain_key(index):
        left, span = sweep_key(index)
        return span, left

    def lattice_key(index):
        a, b = (coordinates[i] for i in supports[index])
        delta = tuple(abs(x - y) for x, y in zip(a, b, strict=True))
        axes = tuple(i for i, distance in enumerate(delta) if distance)
        if len(axes) == 1:
            axis = axes[0]
            seam = periodic and shape[axis] > 2 and delta[axis] == shape[axis] - 1
            if delta[axis] == 1 or seam:
                return seam, axis
        return False, len(shape)

    def lattice_block(block):
        # Keep axial layers and periodic seams distinct. Prefer the axis
        # whose gates are shorter in this particular MPS ordering.
        buckets = {}
        for index in block:
            buckets.setdefault(lattice_key(index), []).append(index)

        def bucket_key(item):
            (seam, axis), indices = item
            mean_span = sum(sweep_key(i)[1] for i in indices) / len(indices)
            return seam, axis == len(shape), mean_span, axis

        for _, indices in sorted(buckets.items(), key=bucket_key):
            pending = sorted(indices, key=sweep_key)
            # Restrict the lookahead to nearby gates in chain order. Within
            # it, share active RDM patches with the provisional batch.
            footprints = {i: patch_masks[supports[i][0]] | patch_masks[supports[i][1]] for i in indices}
            for start in range(len(pending)):
                if start % 8 == 0:
                    active = 0
                nearest = range(min(4, len(pending)))
                choice = (min(nearest, key=lambda j: ((footprints[pending[j]] & ~active).bit_count(), j))
                          if active else 0)
                index = pending.pop(choice)
                active |= footprints[index]
                yield index

    result = []
    for commute, block in groupby(range(len(supports)), key=diagonal.__getitem__):
        if not commute:
            result.extend(block)
        elif order == "lattice":
            result.extend(lattice_block(block))
        else:
            result.extend(sorted(block, key=chain_key if order == "chain" else sweep_key))
    return tuple(result)


def _fitting_patches(fitter, state):
    from ._fit import _patch_supports

    patches = ()
    if fitter.density_weight or fitter.density_tolerance is not None:
        patches = _patch_supports(state.L, fitter.patch_size, fitter.patches, fitter.lattice)
    if fitter.refine_patch_size is not None or fitter.refine_patches is not None:
        patches += _patch_supports(state.L, fitter.refine_patch_size, fitter.refine_patches, fitter.lattice)
    return tuple(dict.fromkeys(patches))


def select_gate_batch_order(fitter, state, gates, cap, limits, *, gate_order, cost_scope, backoff, order_search):
    """Compare commuting orders, validating screened plans with the configured planner."""
    mapper = fitter.mapper
    shape = tuple(getattr(mapper, "shape", ()))
    mapped = len(shape) == 2 and fitter._coordinate_to_site is not None
    if gate_order == "lattice" and not mapped:
        raise ValueError("gate_order='lattice' requires a 2D mapper.")
    coords = (tuple(sorted(fitter._coordinate_to_site, key=fitter._coordinate_to_site.__getitem__))
              if mapped else ())
    orders = (("input", "chain", "sweep", "lattice") if mapped else ("input", "chain", "sweep"))
    if gate_order != "auto":
        orders = (gate_order,)
    supports = tuple(sites for _, sites in gates)
    patches = _fitting_patches(fitter, state)
    full_diagonal = tuple(_is_diagonal_gate(gate) if patches or len(sites) == 2 else False for gate, sites in gates)
    diagonal = tuple(len(sites) == 2 and flag for sites, flag in zip(supports, full_diagonal, strict=True))
    masks = [0] * state.L
    for i, patch in enumerate(patches):
        for site in patch:
            masks[site] |= 1 << i
    masks = tuple(masks)
    estimates, seen, orders_by_name, failure = [], set(), {}, None
    for name in orders:
        order = (tuple(range(len(gates))) if name == "input" else
                 _compiled_gate_order(supports, diagonal, name, coords, shape, fitter._gate_periodic, masks))
        if order in seen:
            continue
        seen.add(order)
        orders_by_name[name] = order

    def attempt(name, order, *, screening=False, preferred_widths=None):
        nonlocal failure
        ordered = tuple(gates[i] for i in order)
        stage = "screening" if screening else "configured"
        try:
            schedule, reused = plan_exact_gate_batches(
                fitter, state, ordered, cap, limits, backoff=backoff, cost_scope=cost_scope,
                path_optimizer="greedy" if screening else None, preferred_widths=preferred_widths,
            )
        except _DmtContractionBudgetError as exc:
            if not screening and failure is None:
                failure = exc
            estimates.append(dict(gate_order=name, stage=stage, feasible=False, diagnostic=str(exc)))
            return None
        sizes = tuple(stop - start for start, stop, _ in schedule)
        flops = sum(cost["flops"] for _, _, cost in schedule)
        peak = max(cost["peak_memory_bytes"] for _, _, cost in schedule)
        if patches:
            with_cones = []
            for start, stop, cost in schedule:
                cones = _backward_support_cones(
                    tuple(supports[i] for i in order[start:stop]),
                    tuple(full_diagonal[i] for i in order[start:stop]), patches,
                )
                with_cones.append((start, stop, dict(
                    cost, rdm_cone_gate_counts=tuple(map(len, cones)), distinct_rdm_cones=len(set(cones)),
                    rdm_cone_gate_indices=tuple(tuple(order[start + i] for i in cone) for cone in cones),
                )))
            schedule = tuple(with_cones)
        distinct_cones = sum(cost.get("distinct_rdm_cones", 0) for _, _, cost in schedule)
        estimates.append(dict(gate_order=name, stage=stage, feasible=True, batch_sizes=sizes, total_flops=flops,
                              peak_memory_bytes=peak, total_distinct_rdm_cones=distinct_cones))
        score = (len(schedule), flops, peak, distinct_cones) if backoff else (flops, distinct_cones, len(schedule), peak)
        return score, name, order, schedule, reused

    use_screen = (gate_order == "auto" and cost_scope == "gates" and
                  (order_search == "fast" or order_search == "auto" and len(gates) >= 64))
    best = None
    if use_screen:
        screened = [attempt(name, order, screening=True) for name, order in orders_by_name.items()]
        for score, name, order, schedule, _ in sorted(item for item in screened if item is not None):
            if best is not None and score[0] >= best[0][0]:
                break
            widths = {start: stop - start for start, stop, _ in schedule}
            candidate = attempt(name, order, preferred_widths=widths)
            if candidate is not None and (best is None or candidate[0] < best[0]):
                best = candidate
            if best is not None and (not backoff or best[0][0] <= score[0]):
                break
    if best is None:
        configured = [attempt(name, order) for name, order in orders_by_name.items()]
        best = min((item for item in configured if item is not None), default=None)
        if best is None:
            raise failure
    _, selected, order, schedule, reused = best
    return selected, order, schedule, reused, tuple(estimates)


def _backoff_ends(start, stop):
    size = stop - start
    while size:
        yield start + size
        size = (size + 1) // 2 if size > 1 else 0


def _within_budget(cost, limits):
    log_flops, peak_bytes = limits
    return ((log_flops is None or cost["log10_flops"] < log_flops)
            and (peak_bytes is None or cost["peak_memory_bytes"] <= peak_bytes))


def _budgeted_prefix(estimate, start, stop, width_hint, limits):
    """Bracket an affordable width, then test widths inside the bracket."""
    first_end = min(start + width_hint, stop)
    rejected = stop + 1
    for end in _backoff_ends(start, first_end):
        cost = estimate(start, end)
        if _within_budget(cost, limits):
            break
        rejected = end
    else:
        return None, cost
    while rejected > stop and end < stop:
        larger = min(start + 2 * (end - start), stop)
        larger_cost = estimate(start, larger)
        if not _within_budget(larger_cost, limits):
            rejected = larger
            break
        end, cost = larger, larger_cost
    while rejected <= stop and rejected - end > 1:
        probe = (end + rejected) // 2
        probe_cost = estimate(start, probe)
        if _within_budget(probe_cost, limits):
            end, cost = probe, probe_cost
        else:
            rejected = probe
    return (end, cost), cost


def _budget_summary(cost):
    return (f"{cost['flops']:,} FLOPs (log10 {cost['log10_flops']:.3f}), "
            f"{cost['peak_memory_bytes']:,} peak bytes (log2 {cost['log2_peak_memory_bytes']:.3f})")


def _gate_signature(gates):
    # Diagonality and the rank of a split gate can depend on its entries.
    result = []
    for gate, sites in gates:
        array = np.ascontiguousarray(ar.to_numpy(gate))
        result.append((sites, array.shape, array.dtype.str, blake2b(array, digest_size=16).digest()))
    return tuple(result)


def _gate_stream_fingerprint(gates):
    return blake2b(repr(_gate_signature(gates)).encode("ascii"), digest_size=16).hexdigest()


def _scalar_tree_cost(network, optimize):
    tree = network.contraction_tree(optimize=optimize, output_inds=())
    dtype = np.dtype(ar.get_dtype_name(network.tensors[0].data))
    cost = (4 if dtype.kind == "c" else 2) * int(tree.total_flops()), dtype.itemsize * int(tree.peak_size())
    return cost, tree


def _scalar_cost(networks, optimize):
    flops, peak = 0, 0
    for network in networks:
        (work, memory), _ = _scalar_tree_cost(network, optimize)
        flops += work
        peak = max(peak, memory)
    return flops, peak


def _scalar_networks(state, operators, *, density_mpo=False):
    yield state.make_overlap(state, layer_tags=None)
    for operator in operators:
        if density_mpo:
            yield operator.make_overlap(state, layer_tags=None)
        else:
            acted = state.gate_with_op_lazy(operator)
            yield acted.make_overlap(state, layer_tags=None)


def _uncontracted_patch_replicas(state, patches, *, density_mpo=False):
    # Keep the uncontracted exteriors in the cost graph. Planning must not
    # execute potentially over-budget contractions to build the environments.
    if density_mpo:
        result = []
        for patch in patches:
            reduced = state.copy()
            physical = tuple(state.site_ind(site) for site in patch)
            _select_identity_coordinates(reduced, set(state.site_inds) - set(physical))
            result.append((reduced, physical, None))
        return tuple(result)
    ket_tag, bra_tag = qtn.rand_uuid(), qtn.rand_uuid()
    norm = state.make_norm(mangle_append=True, layer_tags=(ket_tag, bra_tag))
    return tuple((norm, tuple(state.site_ind(site) for site in patch), bra_tag) for patch in patches)


def _scalar_patch_cost(first, second, optimize):
    pairs = (_swap_replica_windows(a, b) for a, b in zip(first, second, strict=True))
    return _scalar_cost(((left | right).squeeze() for left, right in pairs), optimize)


def _contraction_cost(target, forward, rdm=(0, 0), *, overlap_flops=0, candidate_norm_flops=0,
                      rdm_forward_flops=0, overlap_path=None, overlap_contraction=None):
    components = target, forward, rdm
    flops = sum(work for work, _ in components)
    peak_bytes = max(peak for _, peak in components)
    return dict(flops=flops, log10_flops=log10(flops) if flops else float("-inf"),
                peak_memory_bytes=peak_bytes,
                log2_peak_memory_bytes=log2(peak_bytes) if peak_bytes else float("-inf"),
                rdm_target_flops=rdm[0], global_target_flops=target[0],
                overlap_flops=overlap_flops, candidate_norm_flops=candidate_norm_flops,
                rdm_forward_flops=rdm_forward_flops, overlap_path=overlap_path,
                overlap_contraction=overlap_contraction,
                fit_forward_flops=forward[0])


def plan_exact_gate_batches(fitter, state, gates, cap, limits, *, backoff=False, cost_scope="fit",
                            path_optimizer=None, preferred_widths=None):
    """Choose consecutive prefixes from the fixed MPS layout and gate topology."""
    from ._fit import (
        _align_site_tags,
        _gate_replica_targets,
        _layered_gate_target,
        _observable_terms,
        _order_network_cores,
        _prepare,
        _rename_colliding_bonds,
        _validate_network,
        _working_arrays,
    )

    patches, measured = (), []
    if cost_scope == "fit":
        patches = _fitting_patches(fitter, state)
        measured = [(term[0], len(term) == 2 or term[2] is None)
                    for term in _observable_terms(fitter.observables) if term[1]]
        measured.extend((op, reference is None) for op, reference, _ in fitter.expectation_constraints)
    operators = tuple(op.to_mpo() if isinstance(op, FirstDegreeMPO) else op for op, _ in measured)
    for op in operators:
        _validate_network(op, qtn.MatrixProductOperator, (2,) * state.L)
    readout = tuple(use for _, use in measured)
    optimize = fitter.contraction_opt if path_optimizer is None else path_optimizer
    density_mpo = isinstance(state, qtn.MatrixProductOperator)
    dimensions = (2,) * state.L
    weighted_global = cost_scope == "gates" or bool(fitter.global_weight)
    scalar_target = getattr(fitter, "_patch_plan", None) is not None or density_mpo and fitter.rdm_loss == "scalar"
    scalar_patches = bool(patches) and fitter._use_scalar_rdms(scalar_target)
    layered = scalar_patches or weighted_global or any(readout) or fitter.initial_guess == "fit"
    sample = state.tensors[0].data
    fit_dtype = fitter._fit_dtype()
    signature = (id(optimize), ar.infer_backend(sample), str(getattr(sample, "device", None)),
                 _network_layout(state), _gate_signature(gates), cap, limits, backoff, cost_scope, patches, readout,
                 tuple(map(_network_layout, operators)), weighted_global, layered, scalar_patches,
                 fit_dtype, None if preferred_widths is None else tuple(preferred_widths.items()))
    cache = fitter._gate_budget_plans
    if signature in cache:
        cache.move_to_end(signature)
        return cache[signature], True

    # A NumPy preflight needs gate factors and tensor shapes, not a JAX device.
    context, convert = _working_arrays(state, (state, *operators), complex_required=True,
                                       dtype=fit_dtype, preserve_numpy=True)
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
        candidate_source = source
        if density_mpo:
            vector, measured, _, _ = _operator_vectors(source, None, measured, dimensions, convert)
            # A fitted MPO has one Hermitian-coordinate core per site.
            # The estimate needs only the candidate shape and dtype. Fuse
            # the MPO axes without moving or converting their arrays.
            cores = tuple(t.data.reshape(t.shape[:-2] + (prod(t.shape[-2:]),)) for t in source.tensors)
            candidate_source = qtn.MatrixProductState(
                cores, shape="lrp", site_tag_id=source.site_tag_id, site_ind_id=vector.site_ind_id,
            )
        target_ops = tuple(op for op, use in zip(measured, readout, strict=True) if use)
        contractions = _LightConeContractions(optimize, cache_dir=None)
        # Candidate-only contractions have the same shape for every prefix.
        candidate_networks = _scalar_networks(candidate_source, measured, density_mpo=density_mpo)
        norm_cost = _scalar_cost((next(candidate_networks).squeeze(),), optimize)
        observable_cost = _scalar_cost(candidate_networks, optimize)
        candidate = norm_cost[0] + observable_cost[0], max(norm_cost[1], observable_cost[1])
        purity = (0, 0)
        if scalar_patches:
            candidate_windows = _uncontracted_patch_replicas(candidate_source, patches, density_mpo=density_mpo)
            purity = _scalar_patch_cost(candidate_windows, candidate_windows, optimize)
            candidate = candidate[0] + purity[0], max(candidate[1], purity[1])
        floor = _contraction_cost((0, 0), candidate)
        if gates and not _within_budget(floor, limits):
            raise _DmtContractionBudgetError("Candidate-only work exceeds the exact DMT contraction budget "
                                            f"for every batch at chi={fitter.max_bond} ({_budget_summary(floor)}).")
        bounded = any(limit is not None for limit in limits)

        def estimate(start, end):
            batch = gates[start:end]
            if density_mpo and layered:
                target, _, _, _ = _operator_vectors(source, None, (), dimensions, convert, gates=batch)
                target.site_ind_id = candidate_source.site_ind_id
            else:
                target = _layered_gate_target(source, batch, convert) if layered else candidate_source
            # The gate-layer target has the same norm as the input by unitarity.
            # The fit estimate also accounts for its layered readouts.
            target_cost = ((0, 0) if cost_scope == "gates" else
                           _scalar_cost(_scalar_networks(target, target_ops, density_mpo=density_mpo), optimize))
            overlap, overlap_path, overlap_contraction = (0, 0), None, None
            if weighted_global:
                network = target.make_overlap(candidate_source, layer_tags=None).squeeze()
                overlap, tree = _scalar_tree_cost(network, optimize)
                overlap_path = "greedy" if isinstance(optimize, str) and optimize == "greedy" else "configured"
                # A plain path cannot represent slicing in the optimizer's tree.
                if not tree.sliced_inds:
                    overlap_contraction = dict(layout=_contraction_layout(network), path=tree.get_path())
            fit_cost = candidate[0] + overlap[0], max(candidate[1], overlap[1])
            breakdown = dict(overlap_flops=overlap[0], candidate_norm_flops=norm_cost[0],
                             overlap_path=overlap_path, overlap_contraction=overlap_contraction,
                             rdm_forward_flops=purity[0] if scalar_patches else None if patches else 0)
            total = _contraction_cost(target_cost, fit_cost, **breakdown)
            if not _within_budget(total, limits):
                return total
            if scalar_patches:
                groups, cone_counts = _gate_replica_targets(source, target, batch, patches, convert)
                by_patch = {
                    patch: window for supports, network in groups
                    for patch, window in zip(
                        supports, _uncontracted_patch_replicas(network, supports, density_mpo=density_mpo), strict=True,
                    )
                }
                target_windows = tuple(by_patch[patch] for patch in patches)
                rdm_cost = _scalar_patch_cost(target_windows, target_windows, optimize)
                rdm_preparation = _contraction_cost(target_cost, fit_cost, rdm_cost, **breakdown)
                if len(batch) > 1 and not _within_budget(rdm_preparation, limits):
                    return rdm_preparation
                cross = _scalar_patch_cost(candidate_windows, target_windows, optimize)
                fit_cost = fit_cost[0] + cross[0], max(fit_cost[1], cross[1])
                breakdown["rdm_forward_flops"] += cross[0]
                cost = _contraction_cost(target_cost, fit_cost, rdm_cost, **breakdown)
                return dict(cost, rdm_cone_gate_counts=cone_counts)
            if patches:
                cone = CircuitLightCone._from_prepared_gates(source.L, batch, patches, optimize)
                cone._contractions = contractions
                plan_contractions = cone._plan_mpo_contractions if density_mpo else cone._plan_mps_contractions

                def overspent(flops, peak):
                    return not _within_budget(_contraction_cost(target_cost, fit_cost, (flops, peak)), limits)

                # Keep the full single-gate diagnosis, but stop probing larger
                # batches as soon as their running cost is already too high.
                stop_when = overspent if bounded and len(batch) > 1 else None
                rdm_cost = plan_contractions(rdm_source, stop_when=stop_when)
                cost = _contraction_cost(target_cost, fit_cost, rdm_cost, **breakdown)
                return dict(cost, rdm_cone_gate_counts=cone.cone_gate_counts)
            return total

        schedule = []
        start = 0
        width_hint = 8
        while start < len(gates):
            stop = len(gates) if cap is None else min(start + cap, len(gates))
            if backoff and bounded:
                hint = width_hint if preferred_widths is None else preferred_widths.get(start, width_hint)
                accepted, total = _budgeted_prefix(estimate, start, stop, hint, limits)
            else:
                accepted = None
                ends = range(start + 1, stop + 1) if bounded else (stop,)
                for end in ends:
                    total = estimate(start, end)
                    if not _within_budget(total, limits):
                        break
                    accepted = end, total
            if accepted is None:
                raise _DmtContractionBudgetError(
                    f"Gate at ordered offset {start} exceeds the exact DMT contraction budget "
                    f"(single-gate estimate {_budget_summary(total)})."
                )
            end, cost = accepted
            width_hint = end - start
            schedule.append((start, end, cost))
            start = end
    result = tuple(schedule)
    cache[signature] = result
    if len(cache) > 4:
        cache.popitem(last=False)
    return result, False
