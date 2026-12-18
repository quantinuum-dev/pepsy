"""Shape-based budgets for exact MPS gate batches."""

from contextlib import ExitStack
from functools import lru_cache
from hashlib import blake2b
from itertools import chain, groupby
from math import log10, log2, prod

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ...fitting._density_mpo import _operator_vectors
from ...fitting._density_objective import (
    _chain_norm_network,
    _closed_scalar_network,
    _contraction_layout,
    _network_layout,
    _select_identity_coordinates,
    _swap_replica_windows,
)
from ...operators.circuit_lightcone import (
    CircuitLightCone,
    _backward_support_cones,
    _is_diagonal_gate,
    _LightConeContractions,
)
from ._overlap_budget import _can_retry_overlap, _retry_overlap_tree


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
    if fitter.density_weight or fitter.density_tolerance is not None or fitter.record_iteration_terms:
        patches = _patch_supports(state.L, fitter.patch_size, fitter.patches, fitter.lattice)
    if fitter.refine_patch_size is not None or fitter.refine_patches is not None:
        patches += _patch_supports(state.L, fitter.refine_patch_size, fitter.refine_patches, fitter.lattice)
    return tuple(dict.fromkeys(patches))


def select_gate_batch_order(fitter, state, gates, cap, limits, *, gate_order, cost_scope, backoff, order_search,
                            batch_search="fast", include_contraction_terms=False):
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
    estimates, seen, orders_by_name = [], set(), {}
    for name in orders:
        order = (tuple(range(len(gates))) if name == "input" else
                 _compiled_gate_order(supports, diagonal, name, coords, shape, fitter._gate_periodic, masks))
        if order in seen:
            continue
        seen.add(order)
        orders_by_name[name] = order

    def attempt(name, order, *, screening=False, preferred_widths=None):
        ordered = tuple(gates[i] for i in order)
        stage = "screening" if screening else "configured"
        try:
            schedule, reused = plan_exact_gate_batches(
                fitter, state, ordered, cap, limits, backoff=backoff, cost_scope=cost_scope,
                path_optimizer="greedy" if screening else None, preferred_widths=preferred_widths,
                batch_search=batch_search, include_contraction_terms=include_contraction_terms and not screening,
            )
        except _DmtContractionBudgetError as exc:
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
        score = ((len(schedule), flops, peak, distinct_cones) if backoff or batch_search == "exact"
                 else (flops, distinct_cones, len(schedule), peak))
        return score, name, order, schedule, reused

    use_screen = (batch_search == "fast" and gate_order == "auto" and (
        order_search == "fast" or order_search == "auto" and cost_scope == "gates" and len(gates) >= 64
    ))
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
            diagnostics = (f"{item['diagnostic']} The tested gate order was {item['gate_order']!r}."
                           for item in estimates if item["stage"] == "configured")
            raise _DmtContractionBudgetError(" ".join(diagnostics))
    _, selected, order, schedule, reused = best
    return selected, order, schedule, reused, tuple(estimates)


def _backoff_ends(start, stop):
    size = stop - start
    while size:
        yield start + size
        size = (size + 1) // 2 if size > 1 else 0


def _within_budget(cost, limits):
    log_flops, peak_bytes = limits
    return ((log_flops is None or cost["log10_flops"] <= log_flops)
            and (peak_bytes is None or cost["peak_memory_bytes"] <= peak_bytes))


def _budgeted_prefix(estimate, start, stop, width_hint, limits, *, grow=True):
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
    while grow and rejected > stop and end < stop:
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


def _optimal_batch_schedule(estimate, length, cap, limits):
    """Find the cheapest minimum-count partition of a fixed gate order."""
    width = length if cap is None else cap
    whole = estimate(0, length) if width >= length else None
    if whole is not None and _within_budget(whole, limits):
        return ((0, length, whole),)
    scores = {length: (0, 0, 0)}
    batches = {}
    blocking = None
    for start in reversed(range(length)):
        for end in range(start + 1, min(start + width, length) + 1):
            if end not in scores:
                continue
            cost = whole if whole is not None and start == 0 and end == length else estimate(start, end)
            if not _within_budget(cost, limits):
                if end == start + 1:
                    blocking = start, cost
                continue
            count, flops, peak = scores[end]
            score = count + 1, flops + cost["flops"], max(peak, cost["peak_memory_bytes"])
            if start not in scores or score < scores[start]:
                scores[start] = score
                batches[start] = (start, end, cost)
    if 0 not in batches:
        # If all single-gate prefixes fit, the all-single partition exists.
        start, cost = blocking
        raise _DmtContractionBudgetError(
            f"Single-gate estimate at ordered offset {start} was {_budget_summary(cost)}."
        )
    schedule = []
    start = 0
    while start < length:
        batch = batches[start]
        schedule.append(batch)
        start = batch[1]
    return tuple(schedule)


def _budget_summary(cost):
    summary = (f"log10 FLOPs {cost['log10_flops']:.3f}, "
               f"log2 peak tensor bytes {cost['log2_peak_memory_bytes']:.3f}")
    searches = cost.get("overlap_path_search", ())
    for search in searches:
        if search["reason"] is not None:
            summary += f". Budget-aware overlap search skipped because {search['reason']}"
        else:
            count, valid = search["trials"], search["valid_trials"]
            timing = f"{search['seconds']:.3f} s"
            source = f"reused from cache, originally {timing}" if search["cached"] else f"in {timing}"
            outcome = "found a feasible path" if search["feasible"] else "found no feasible path"
            summary += (f". Budget-aware {search['optimizer']} overlap retry evaluated {count} trials "
                        f"({valid} valid) {source} and {outcome}")
            for trial in search.get("objectives", ()):
                if trial["valid_trials"]:
                    summary += (f". The {trial['objective']} search reached batch log10 FLOPs "
                                f"{trial['log10_batch_flops']:.3f} and overlap log2 peak tensor bytes "
                                f"{trial['log2_overlap_peak_bytes']:.3f}")
    return summary


def _batch_budget_error(chi, limits, search, detail):
    log_flops, peak_bytes = limits
    flop_limit = "unbounded" if log_flops is None else f"<= {log_flops:g}"
    peak_limit = "unbounded" if peak_bytes is None else f"<= {log2(peak_bytes):g}"
    return _DmtContractionBudgetError(
        f"The {search} search found no feasible DMT gate batching at chi={chi} "
        f"for log10 FLOPs {flop_limit} and log2 peak tensor bytes {peak_limit}. {detail}"
    )


def _gate_signature(gates):
    # Diagonality and the rank of a split gate can depend on its entries.
    result = []
    for gate, sites in gates:
        array = np.ascontiguousarray(ar.to_numpy(gate))
        result.append((sites, array.shape, array.dtype.str, blake2b(array, digest_size=16).digest()))
    return tuple(result)


def _gate_stream_fingerprint(gates):
    return blake2b(repr(_gate_signature(gates)).encode("ascii"), digest_size=16).hexdigest()


def _tree_cost(network, tree):
    dtype = np.dtype(ar.get_dtype_name(network.tensors[0].data))
    return (4 if dtype.kind == "c" else 2) * int(tree.total_flops()), dtype.itemsize * int(tree.peak_size())


def _scalar_tree_cost(network, optimize):
    tree = network.contraction_tree(optimize=optimize, output_inds=())
    return _tree_cost(network, tree), tree


def _contraction_term(metadata, cost, tree):
    flops, peak = cost
    return dict(
        metadata, flops=flops, log10_flops=log10(flops) if flops else None,
        peak_memory_bytes=peak, log2_peak_memory_bytes=log2(peak) if peak else None,
        inputs=tuple(map(tuple, tree.inputs)), size_dict={ix: int(size) for ix, size in tree.size_dict.items()},
        path=tree.get_path(), sliced_indices={ix: info.project for ix, info in tree.sliced_inds.items()},
    )


def _scalar_cost(networks, optimize, *, terms=None):
    flops, peak = 0, 0
    for network, metadata in networks:
        (work, memory), tree = _scalar_tree_cost(network, optimize)
        flops += work
        peak = max(peak, memory)
        if terms is not None:
            terms.append(_contraction_term(metadata, (work, memory), tree))
    return flops, peak


def _observable_networks(state, operators, *, term, density_mpo=False):
    for index, operator in operators:
        if density_mpo:
            network = operator.make_overlap(state, layer_tags=None)
        else:
            acted = state.gate_with_op_lazy(operator)
            network = acted.make_overlap(state, layer_tags=None)
        yield network, dict(term=term, observable_index=index)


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


def _scalar_patch_cost(first, second, patches, optimize, *, term, terms=None):
    def networks():
        for patch, a, b in zip(patches, first, second, strict=True):
            left, right = _swap_replica_windows(a, b)
            yield _closed_scalar_network(left | right), dict(term=term, patch=patch)

    return _scalar_cost(networks(), optimize, terms=terms)


def _contraction_cost(target, forward, rdm=(0, 0), *, overlap_flops=0, candidate_norm_flops=0,
                      rdm_forward_flops=0, overlap_path=None, overlap_contraction=None, overlap_path_search=()):
    components = target, forward, rdm
    flops = sum(work for work, _ in components)
    peak_bytes = max(peak for _, peak in components)
    return dict(flops=flops, log10_flops=log10(flops) if flops else float("-inf"),
                peak_memory_bytes=peak_bytes,
                log2_peak_memory_bytes=log2(peak_bytes) if peak_bytes else float("-inf"),
                rdm_target_flops=rdm[0], global_target_flops=target[0],
                overlap_flops=overlap_flops, candidate_norm_flops=candidate_norm_flops,
                rdm_forward_flops=rdm_forward_flops, overlap_path=overlap_path,
                overlap_contraction=overlap_contraction, overlap_path_search=overlap_path_search,
                fit_forward_flops=forward[0])


def plan_exact_gate_batches(fitter, state, gates, cap, limits, *, backoff=False, cost_scope="fit",
                            path_optimizer=None, preferred_widths=None, batch_search="fast",
                            include_contraction_terms=False):
    """Choose consecutive prefixes from the fixed MPS layout and gate topology."""
    from ._fit import (
        _align_site_tags,
        _gate_replica_targets,
        _layered_gate_target,
        _order_network_cores,
        _prepare,
        _rename_colliding_bonds,
        _validate_network,
        _working_arrays,
    )

    _, fit_operators, references = fitter._expectation_inputs()
    for op in fit_operators:
        _validate_network(op, qtn.MatrixProductOperator, (2,) * state.L)
    fit_scope = cost_scope == "fit"
    patches = _fitting_patches(fitter, state) if fit_scope else ()
    operators = fit_operators if fit_scope else ()
    readout = tuple(reference is None for reference in references) if fit_scope else ()
    optimize = fitter.contraction_opt if path_optimizer is None else path_optimizer
    max_path_trials = fitter.budget_path_trials
    optlib = fitter.budget_path_optlib
    retry_overlap = _can_retry_overlap(optimize, max_path_trials)
    density_mpo = isinstance(state, qtn.MatrixProductOperator)
    dimensions = (2,) * state.L
    weighted_global = cost_scope == "gates" or bool(fitter.global_weight or fitter.record_iteration_terms)
    scalar_target = fitter._supports_scalar_gate_targets(density_mpo)
    scalar_patches = bool(patches) and fitter._use_scalar_rdms(scalar_target)
    if include_contraction_terms and patches and not scalar_patches:
        raise ValueError("Per-term RDM contraction trees require rdm_loss='scalar'.")
    layered = scalar_patches or weighted_global or any(readout) or fitter.initial_guess == "fit"
    sample = state.tensors[0].data
    fit_dtype = fitter._fit_dtype()
    working_dtype = fitter._gate_fit_dtype(state, fit_operators)
    signature = (id(optimize), ar.infer_backend(sample), str(getattr(sample, "device", None)),
                 _network_layout(state), _gate_signature(gates), cap, limits, backoff, cost_scope, patches, readout,
                 tuple(map(_network_layout, operators)), weighted_global, layered, scalar_patches,
                 fit_dtype, working_dtype, batch_search, max_path_trials, optlib, include_contraction_terms,
                 None if preferred_widths is None else tuple(preferred_widths.items()))
    cache = fitter._gate_budget_plans
    if signature in cache:
        cache.move_to_end(signature)
        return cache[signature], True

    # A NumPy preflight needs gate factors and tensor shapes, not a JAX device.
    context, convert = _working_arrays(state, (state, *fit_operators), dtype=working_dtype, preserve_numpy=True)
    with ExitStack() as stack:
        stack.enter_context(context)
        # Term estimates depend on layout and dtype. They can skip the input norm sweep.
        source = _prepare(state, convert) if include_contraction_terms else fitter._prepare_state(state, convert)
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
        target_ops = tuple((i, op) for i, (op, use) in enumerate(zip(measured, readout, strict=True)) if use)
        contractions = _LightConeContractions(optimize, cache_dir=None)
        # Candidate-only contractions have the same shape for every prefix.
        norm, norm_path = _chain_norm_network(candidate_source)
        if density_mpo:
            # The fitted Hermitian coefficients are real in this contraction.
            norm.apply_to_arrays(lambda array: array.real)
        norm_cost, norm_tree = _scalar_tree_cost(norm, norm_path)
        candidate_terms = None
        if include_contraction_terms:
            candidate_terms = [_contraction_term(dict(term="candidate_norm"), norm_cost, norm_tree)]
        candidate_observables = _observable_networks(
            candidate_source, enumerate(measured), term="candidate_observable", density_mpo=density_mpo,
        )
        observable_cost = _scalar_cost(candidate_observables, optimize, terms=candidate_terms)
        candidate = norm_cost[0] + observable_cost[0], max(norm_cost[1], observable_cost[1])
        purity = (0, 0)
        if scalar_patches:
            candidate_windows = _uncontracted_patch_replicas(candidate_source, patches, density_mpo=density_mpo)
            purity = _scalar_patch_cost(candidate_windows, candidate_windows, patches, optimize,
                                        term="candidate_purity", terms=candidate_terms)
            candidate = candidate[0] + purity[0], max(candidate[1], purity[1])
        floor = _contraction_cost((0, 0), candidate)
        if gates and not _within_budget(floor, limits):
            raise _batch_budget_error(
                fitter.max_bond, limits, batch_search,
                "Candidate-only work exceeds the exact DMT contraction budget "
                f"for every batch ({_budget_summary(floor)}).",
            )
        bounded = any(limit is not None for limit in limits)

        def estimate(start, end):
            batch = gates[start:end]
            terms = None if candidate_terms is None else candidate_terms.copy()
            gate_factors = {}
            if density_mpo and layered:
                target, _, _, _ = _operator_vectors(source, None, (), dimensions, convert, gates=batch)
                target.site_ind_id = candidate_source.site_ind_id
            else:
                target = (_layered_gate_target(source, batch, convert, gate_factors=gate_factors)
                          if layered else candidate_source)
            # The gate-layer target has the same norm as the input by unitarity.
            # The fit estimate also accounts for its layered readouts.
            if cost_scope == "gates":
                target_cost = (0, 0)
            else:
                target_norm = _closed_scalar_network(target.make_overlap(target, layer_tags=None))
                observables = _observable_networks(target, target_ops, term="target_observable", density_mpo=density_mpo)
                target_cost = _scalar_cost(chain(((target_norm, dict(term="target_norm")),), observables),
                                           optimize, terms=terms)
            network, tree, overlap = None, None, (0, 0)
            path_kind = None
            if weighted_global:
                network = _closed_scalar_network(target.make_overlap(candidate_source, layer_tags=None))
                overlap, tree = _scalar_tree_cost(network, optimize)
                path_kind = "greedy" if isinstance(optimize, str) and optimize == "greedy" else "configured"

            def assemble(rdm=(0, 0), cross=(0, 0), *, include_overlap=True, details=True):
                work = candidate[0] + cross[0]
                peak = max(candidate[1], cross[1])
                fixed = _contraction_cost(target_cost, (work, peak), rdm)
                if not include_overlap:
                    return fixed
                overlap_flops, overlap_peak = overlap
                forward = work + overlap_flops, max(peak, overlap_peak)
                if not details:
                    return _contraction_cost(target_cost, forward, rdm)
                selected, kind, searches = tree, path_kind, ()
                if (retry_overlap and tree is not None
                        and not _within_budget(_contraction_cost(target_cost, forward, rdm), limits)):
                    if _within_budget(fixed, limits):
                        selected, report = _retry_overlap_tree(
                            network, tree, fixed["flops"], limits, max_path_trials, fitter._gate_overlap_paths,
                            optlib=optlib,
                        )
                        searches = (dict(report, reason=report.get("reason")),)
                        if selected is not tree:
                            kind = "budget-search"
                            overlap_flops, overlap_peak = _tree_cost(network, selected)
                            forward = work + overlap_flops, max(peak, overlap_peak)
                    else:
                        searches = (dict(trials=0, valid_trials=0, feasible=False, reason=(
                            f"the other estimated contractions already exceed the limits ({_budget_summary(fixed)})"
                        )),)
                path = None
                # The saved pairwise path does not encode slicing.
                if selected is not None and not selected.sliced_inds:
                    path = dict(layout=_contraction_layout(network), path=selected.get_path())
                cost = _contraction_cost(
                    target_cost, forward, rdm, overlap_flops=overlap_flops, candidate_norm_flops=norm_cost[0],
                    rdm_forward_flops=purity[0] + cross[0] if scalar_patches else None if patches else 0,
                    overlap_path=kind, overlap_contraction=path, overlap_path_search=searches,
                )
                if terms is not None:
                    overlap_terms = () if selected is None else (
                        _contraction_term(dict(term="global_overlap"), (overlap_flops, overlap_peak), selected),
                    )
                    cost["terms"] = (*terms, *overlap_terms)
                return cost

            if not patches or not _within_budget(
                assemble(include_overlap=not retry_overlap, details=False), limits,
            ):
                return assemble()
            if scalar_patches:
                groups, cone_counts, purity_groups, purity_counts = _gate_replica_targets(
                    source, target, batch, patches, convert, gate_factors=gate_factors,
                )

                def ordered_windows(grouped_targets):
                    by_patch = {
                        patch: window for supports, network in grouped_targets
                        for patch, window in zip(
                            supports, _uncontracted_patch_replicas(network, supports, density_mpo=density_mpo), strict=True,
                        )
                    }
                    return tuple(by_patch[patch] for patch in patches)

                target_windows = ordered_windows(groups)
                purity_windows = target_windows if purity_groups is None else ordered_windows(purity_groups)
                rdm_cost = _scalar_patch_cost(purity_windows, purity_windows, patches, optimize,
                                              term="target_purity", terms=terms)
                partial = assemble(rdm_cost, include_overlap=not retry_overlap, details=False)
                if len(batch) > 1 and not _within_budget(partial, limits):
                    return assemble(rdm_cost)
                cross = _scalar_patch_cost(candidate_windows, target_windows, patches, optimize,
                                           term="cross_trace", terms=terms)
                return dict(assemble(rdm_cost, cross), rdm_cone_gate_counts=cone_counts,
                            rdm_purity_cone_gate_counts=purity_counts)

            cone = CircuitLightCone._from_prepared_gates(source.L, batch, patches, optimize)
            cone._contractions = contractions
            plan_contractions = cone._plan_mpo_contractions if density_mpo else cone._plan_mps_contractions

            def overspent(flops, peak):
                return not _within_budget(
                    assemble((flops, peak), include_overlap=not retry_overlap, details=False), limits,
                )

            # Keep the full single-gate diagnosis, but stop probing larger
            # batches as soon as their running cost is already too high.
            stop_when = overspent if bounded and len(batch) > 1 else None
            rdm_cost = plan_contractions(rdm_source, stop_when=stop_when)
            return dict(assemble(rdm_cost), rdm_cone_gate_counts=cone.cone_gate_counts)

        if batch_search == "whole" and gates:
            cost = estimate(0, len(gates))
            if not _within_budget(cost, limits):
                raise _batch_budget_error(fitter.max_bond, limits, batch_search,
                                          f"The full batch requires {_budget_summary(cost)}.")
            schedule = ((0, len(gates), cost),)
        elif batch_search == "exact" and gates:
            try:
                schedule = _optimal_batch_schedule(estimate, len(gates), cap, limits)
            except _DmtContractionBudgetError as exc:
                raise _batch_budget_error(fitter.max_bond, limits, batch_search, str(exc)) from None
        else:
            schedule = []
            start = 0
            width_hint = 8
            while start < len(gates):
                stop = len(gates) if cap is None else min(start + cap, len(gates))
                estimates = {}

                def probe(start, end):
                    if end not in estimates:
                        estimates[end] = estimate(start, end)
                    return estimates[end]
                if backoff and bounded:
                    screened_width = None if preferred_widths is None else preferred_widths.get(start)
                    hint = width_hint if screened_width is None else screened_width
                    accepted, total = _budgeted_prefix(probe, start, stop, hint, limits, grow=screened_width is None)
                else:
                    accepted = None
                    ends = range(start + 1, stop + 1) if bounded else (stop,)
                    for end in ends:
                        total = probe(start, end)
                        if not _within_budget(total, limits):
                            break
                        accepted = end, total
                if accepted is None and retry_overlap:
                    # A wider interval can have a cheaper contraction path.
                    for end in range(start + 2, stop + 1):
                        cost = probe(start, end)
                        if _within_budget(cost, limits):
                            accepted = end, cost
                            break
                if accepted is None:
                    raise _batch_budget_error(
                        fitter.max_bond, limits, batch_search,
                        f"Gate at ordered offset {start} exceeds the exact DMT contraction budget "
                        f"(single-gate estimate {_budget_summary(total)}).",
                    )
                end, cost = accepted
                width_hint = end - start
                schedule.append((start, end, cost))
                start = end
    result = tuple(schedule)
    cache[signature] = result
    # A single auto pass can screen four orders and try each configured
    # order both with and without the screened width hints.
    if len(cache) > 12:
        cache.popitem(last=False)
    return result, False
