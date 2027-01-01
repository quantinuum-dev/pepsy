"""Exact gate targets followed by protected ordinary-MPO compression."""

from dataclasses import dataclass
from numbers import Integral

import autoray as ar
from quimb.tensor import MatrixProductOperator, Tensor

from ...backends import infer_backend_converter_from_sample, infer_backend_signature
from ...operators.mpo_dmt import (
    _compress_mpo_dmt, _gate_interval, _gate_mpo_dmt, _gate_mpo_dmt_routed, _gate_mpo_dmt_single,
    _prepare_mpo_dmt, _transfer_mpo_dmt,
)
from ...operators._pauli_dmt import _ProtectedBudgetError, _options, _resolve_truncation
from ...operators._dmt_observables import normalize_observables
from ...operators.pauli_dmt_geometry import _normalize_regions
from ...operators.pauli_mpo import _array_state_token, _copy_array


def _state_token(p):
    return p.L, p.cyclic, p.exponent, p.site_tag_id, p.upper_ind_id, p.lower_ind_id


def _tensor_token(tensor):
    return tensor.inds, tensor.left_inds, _array_state_token(tensor.data)


@dataclass(frozen=True)
class _CanonicalCache:
    workspace: object
    state: object
    info: dict
    tensors: tuple
    arrays: tuple
    structure: tuple
    state_token: tuple
    options: tuple

    def matches(self, opt, options):
        if (self.state is not opt.p or self.info is not opt.info_c or self.options != options
                or opt.info_c.get("cur_orthog") != (self.workspace.center,) * 2
                or self.state_token != _state_token(opt.p)
                or len(self.tensors) != opt.p.num_tensors):
            return False
        for site, (old_tensor, old_array, structure) in enumerate(
                zip(self.tensors, self.arrays, self.structure)):
            tensor = opt.p[site]
            if (tensor is not old_tensor or tensor.data is not old_array
                    or _tensor_token(tensor) != structure):
                return False
        return True


def _cache_options(chi, cutoff, cutoff_mode, variant, regions, diagnostics, truncation,
                   max_refinement_sweeps, region_selection, constraint_mode,
                   constraint_weight, check_regions, preservation_check):
    return (chi, cutoff, cutoff_mode, variant, regions, diagnostics or constraint_mode == "relaxed",
            _resolve_truncation(truncation, regions), max_refinement_sweeps, region_selection, constraint_mode,
            constraint_weight, check_regions and preservation_check != "off", preservation_check)


def _remember(opt, workspace):
    tensors = tuple(opt.p[i] for i in range(opt.p.L))
    options = _cache_options(
        opt.chi, workspace.mpo_cutoff, workspace.cutoff_mode, workspace.variant,
        workspace.regions, workspace.diagnostics, workspace.truncation,
        workspace.max_refinement_sweeps, workspace.region_selection, workspace.constraint_mode,
        workspace.constraint_weight, workspace.check_regions, workspace.preservation_check)
    # Hold the objects themselves: bare ids can be recycled after a caller
    # replaces tensor data. Arrays are shared, not copied or densified.
    opt._dmt_canonical_cache = _CanonicalCache(
        workspace, opt.p, opt.info_c, tensors, tuple(t.data for t in tensors),
        tuple(_tensor_token(t) for t in tensors), _state_token(opt.p), options)


def _cached_workspace(opt, options, measure_errors):
    cache = opt._dmt_canonical_cache
    if cache is None or not cache.matches(opt, options):
        return None
    workspace = cache.workspace
    if workspace.measure_errors != measure_errors:
        # Measurement leaves the gauge and split policy intact. Preserve
        # the cached action path when toggling it between calls.
        workspace = workspace.copy()
        workspace.measure_errors = measure_errors
    return workspace


def validate_state(opt, regions, variant, protected_observables=()):
    if opt.p.cyclic:
        raise NotImplementedError("MPO DMT requires an open-boundary MPO")
    if variant not in {"density", "operator"}:
        raise ValueError("dmt_variant must be 'density' or 'operator'")
    if opt.ind_id_k != opt.p.upper_ind_id or opt.ind_id_b != opt.p.lower_ind_id:
        raise ValueError("DMT ind_id_k/ind_id_b must match the MPO physical index IDs")
    return _normalize_regions(regions, opt.p.L, allow_empty=bool(protected_observables))


def validate_replay(opt, regions, variant, *, target_cutoff, submpo_method,
                    compression_seed, fit_fallback, layout, protected_observables=()):
    regions = validate_state(opt, regions, variant, protected_observables)
    if target_cutoff != 0.0 or submpo_method is not None or compression_seed is not None:
        raise ValueError("DMT requires target_cutoff=0 and no ordinary compressor overrides")
    if fit_fallback is not None:
        raise ValueError("DMT cannot fall back to a compressor that drops protected data")
    if layout is not None and layout is not False:
        raise ValueError("Install a layout before DMT replay and map regions to its storage positions")
    from .optimizer import MpoChannelEvent

    native = opt._has_symmray_data(opt.p)
    for payload, where in opt._stream_plan.entries:
        if isinstance(payload, MpoChannelEvent):
            raise NotImplementedError("DMT gate replay does not yet support channel-sum events")
        if len(where) not in {1, 2}:
            raise NotImplementedError("DMT gate replay supports one- and two-site gates")
        if (len(set(where)) != len(where)
                or any(isinstance(i, bool) or not isinstance(i, Integral)
                       or not 0 <= i < opt.p.L for i in where)):
            raise ValueError("DMT gate sites must be distinct integer MPO positions in range")
        if native:
            from ...operators._symmetric_dmt import validate_gate

            for gate in opt._parse_gate_entry(payload, where)[:2]:
                if gate is not None:
                    validate_gate(opt.p, gate, where)
    return regions


def _promote(p, gates=()):
    """Align local gate constants using the shared native backend converter."""
    arrays = [t.data for t in p]
    backend = ar.infer_backend(arrays[0])
    if any(ar.infer_backend(a) != backend for a in arrays):
        raise TypeError("DMT requires one dense array backend")
    for gate in gates:
        if gate is not None and ar.infer_backend(gate) not in {"numpy", backend}:
            raise TypeError("DMT gates must use NumPy or the MPO's native backend")
    dtype = ar.get_common_dtype(*arrays, *(g for g in gates if g is not None))
    # NumPy astype copies even when its dtype is unchanged. Tensor wrappers
    # are already isolated; avoid full-chain array copies for uniform inputs.
    if any(ar.get_dtype_name(a) != dtype for a in arrays):
        p.apply_to_arrays(lambda a: a if ar.get_dtype_name(a) == dtype else ar.astype(a, dtype))
    convert = infer_backend_converter_from_sample(p[0].data)
    return tuple(None if g is None else convert(g) for g in gates)


def _compress(opt, candidate, *, cutoff, cutoff_mode, variant, regions, diagnostics,
              truncation=None, max_refinement_sweeps=8, region_selection="smallest",
              constraint_mode="strict", constraint_weight=100., check_regions=True,
              preservation_check="raise", measure_errors=False, density_norm_guard=False,
              protected_observables=(), observable_side="auto"):
    # The kernel writes only after the selected verification policy accepts
    # the candidate. Its wrappers are separate from the committed operator.
    if not opt._has_symmray_data(candidate):
        _promote(candidate)
    result = opt._timed_call(
        "dmt.compress", _compress_mpo_dmt, candidate, max_bond=opt.chi,
        cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant, regions=regions,
        inplace=True, return_report=diagnostics,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check, measure_errors=measure_errors,
        density_norm_guard=density_norm_guard, protected_observables=protected_observables, observable_side=observable_side,
    )
    return result


def _commit(opt, candidate, *, center=None):
    # Validate metadata before any write to the live state. Public Quimb
    # removal/addition keeps tensor owners, index maps and tags consistent.
    opt._backend_info_for(candidate)
    opt._dmt_canonical_cache = None
    if opt.inplace:
        for tid in tuple(opt.p.tensor_map):
            opt.p.pop_tensor(tid)
        opt.p.add_tensor_network(candidate, virtual=False, check_collisions=False)
        opt.p.exponent = candidate.exponent
        if hasattr(candidate, "compression_report") or hasattr(opt.p, "compression_report"):
            opt.p.compression_report = getattr(candidate, "compression_report", None)
        for name in ("pepsy_first_degree", "pepsy_block_plan", "pepsy_pauli_mpo"):
            if hasattr(opt.p, name):
                setattr(opt.p, name, None)
    else:
        opt.p = candidate
    center = opt.p.L - 1 if center is None else center
    opt.info_c.clear()
    opt.info_c["cur_orthog"] = (center, center)
    if opt._replay_rank_cache is not None:
        opt._replay_rank_cache.clear()
    opt.backend_info()
    opt._dmt_compression_seen = True


def _compress_and_commit(opt, candidate, *, variant, regions, return_report, **options):
    candidate, report, workspace = _compress(
        opt, candidate, variant=variant, regions=regions, diagnostics=return_report, **options,
    )
    _commit(opt, candidate, center=workspace.center if workspace is not None else None)
    if workspace is not None:
        _remember(opt, workspace)
    opt._dmt_reports = [report] if report is not None else []
    opt._append_norm_proxy_sample(opt.p)
    return (opt.p, report) if return_report else opt.p


def compress_current(opt, *, variant, regions, return_report, **options):
    regions = validate_state(opt, regions, variant, options.get("protected_observables", ()))
    return _compress_and_commit(
        opt, opt.p.copy(), variant=variant, regions=regions, return_report=return_report, **options,
    )


def sandwich_current(opt, operator, *, variant, regions, return_report, **options):
    """Materialize the complete U rho U† target before any protected split."""
    regions = validate_state(opt, regions, variant, options.get("protected_observables", ()))
    if not isinstance(operator, MatrixProductOperator):
        raise TypeError("DMT requires U to be a Quimb MatrixProductOperator.")
    if operator.cyclic or opt._has_symmray_data(operator) or opt._has_symmray_data(opt.p):
        raise NotImplementedError("DMT requires a dense open-boundary U.")
    if (operator.L != opt.p.L or operator.num_tensors != operator.L
            or tuple(operator.gen_sites_present()) != tuple(range(operator.L))):
        raise ValueError("U must have one tensor per site on the same chain as rho.")

    candidate, gate = opt.p.copy(), operator.copy()
    backend, _, device, *_ = infer_backend_signature(candidate[0].data)
    dimension = candidate.phys_dim(0, which="upper")
    gate_tensors = []
    for site in range(gate.L):
        tensor = gate[site]
        if not isinstance(tensor, Tensor):
            raise ValueError("U must have one tensor per site.")
        signature = infer_backend_signature(tensor.data)
        if signature[0] != backend or signature[2] != device:
            raise TypeError("U and rho must share the same array backend and device.")
        dimensions = (mpo.phys_dim(site, which=layer)
                      for mpo in (gate, candidate) for layer in ("upper", "lower"))
        if any(d != dimension for d in dimensions):
            raise ValueError("U and rho must have matching uniform square local physical dimensions.")
        # Group only corresponding sites, and preserve rho's auxiliary tags.
        tensor.modify(tags=(gate.site_tag(site),))
        gate_tensors.append(tensor)
    gate.retag_all_(candidate.site_tag_id)
    arrays = _promote(candidate, tuple(tensor.data for tensor in gate_tensors))
    for tensor, data in zip(gate_tensors, arrays):
        tensor.modify(data=data)
    candidate.gate_sandwich_with_op_lazy_(gate)
    for tag in candidate.site_tags:
        candidate.contract_tags_(tag, optimize=opt.contraction_opt)
    candidate.fuse_multibonds_()
    return _compress_and_commit(
        opt, candidate, variant=variant, regions=regions, return_report=return_report, **options,
    )


def transfer_current(opt, start, transfer_cores, *, absorb="auto", update="interval", cutoff, cutoff_mode,
                     variant="density", regions, return_report=False, truncation=None, max_refinement_sweeps=0,
                     region_selection="smallest", constraint_mode="strict", constraint_weight=100.,
                     check_regions=False, preservation_check="raise", measure_errors=False,
                     protected_observables=(), observable_side="auto", damping=None):
    if isinstance(start, bool) or not isinstance(start, Integral):
        raise ValueError('start must be an integer MPO storage position.')
    if not isinstance(measure_errors, bool):
        raise ValueError('measure_errors must be True or False.')
    protected_observables = normalize_observables(protected_observables)
    regions = validate_state(opt, regions, variant, protected_observables)
    if opt._has_symmray_data(opt.p):
        raise NotImplementedError("Symmray DMT requires native gates instead of dense transfer cores.")
    source = opt.p.copy()
    operators = _promote(source, tuple(transfer_cores))
    _, cutoff, cutoff_mode, variant = _options(
        opt.chi, cutoff, cutoff_mode, variant, ar.get_dtype_name(source[0].data))
    options = _cache_options(
        opt.chi, cutoff, cutoff_mode, variant, regions, return_report, truncation,
        max_refinement_sweeps, region_selection, constraint_mode, constraint_weight,
        check_regions, preservation_check)
    workspace = _cached_workspace(opt, options, measure_errors)
    if workspace is None or ar.get_dtype_name(source[0].data) != ar.get_dtype_name(workspace.cores[0]):
        # Exact preparation only: compressing before a nonlocal action would
        # let discarded source information contaminate the protected target.
        workspace, _ = _prepare_mpo_dmt(
            source, max_bond=opt.chi, cutoff=cutoff, cutoff_mode=cutoff_mode,
            variant=variant, regions=regions, diagnostics=return_report,
            truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
            region_selection=region_selection, constraint_mode=constraint_mode,
            constraint_weight=constraint_weight, check_regions=check_regions,
            preservation_check=preservation_check, measure_errors=measure_errors,
            protected_observables=protected_observables, observable_side=observable_side)
    else:
        workspace = workspace.copy()
        workspace.set_protected_observables(protected_observables, side=observable_side)
    if damping is None:
        candidate, report, workspace = _transfer_mpo_dmt(source, workspace, start, operators,
                                                       absorb=absorb, update=update)
    else:
        candidate, workspace, event = damping.protected(opt, 0, source, workspace, absorb=absorb, update=update)
        report = event["dmt_report"]
    _commit(opt, candidate, center=workspace.center)
    if damping is not None:
        opt._daoe_reports = [event]
    _remember(opt, workspace)
    opt._dmt_reports = [report] if report is not None else []
    opt._append_norm_proxy_sample(opt.p)
    return (opt.p, report) if return_report else opt.p


def _interval_transfer(plan, original, gate, bra_gate, where, source):
    """Reuse fixed qubit transfers across repeated calls and translated supports."""
    if (gate is not bra_gate or gate is None or getattr(gate, "requires_grad", False)
            or source[0].ind_size(source.upper_ind(0)) != 2
            or tuple(gate.shape) not in {(4, 4), (2,) * 4}):
        return _gate_interval(gate, bra_gate, where, source)

    # A layout can reverse the operands or change their separation. The
    # compiled factors also depend on the promoted precision and device.
    key = ("dmt.interval", id(original), where[1] - where[0], infer_backend_signature(gate))

    def valid(cached):
        # Dense inputs can be edited in place, including NumPy buffers
        # without version counters. Check only the 16 native gate entries.
        snapshot, _ = cached
        return snapshot.shape == gate.shape and bool(ar.do("all", snapshot == gate))

    def prepare():
        return _copy_array(gate), _gate_interval(gate, bra_gate, where, source)

    return plan.get_or_create(key, original, prepare, valid=valid)[1]


def replay(opt, gates, wheres, *, progbar, cutoff, cutoff_mode,
           fidelity_samples, finite_check, regions, variant, diagnostics,
           truncation=None, max_refinement_sweeps=0, region_selection="smallest",
           constraint_mode="strict", constraint_weight=100., check_regions=False,
           preservation_check="raise", update="interval", measure_errors=False,
           protected_observables=(), observable_side="auto", damping=None):
    from tqdm.auto import tqdm

    opt._dmt_reports = []
    options = _cache_options(
        opt.chi, cutoff, cutoff_mode, variant, regions, diagnostics, truncation,
        max_refinement_sweeps, region_selection, constraint_mode, constraint_weight,
        check_regions, preservation_check)
    workspace = _cached_workspace(opt, options, measure_errors) if update != "full" else None
    schedule = None
    if callable(protected_observables):
        # Resolve against the actual execution stream before any gate can
        # update the state. Only MPO inputs are scheduled. The numerical
        # maps must be built anew on the full post-gate target each time.
        schedule = tuple(
            normalize_observables(protected_observables(step, tuple(where)))
            for step, where in enumerate(wheres)
        )
        if regions == () and not all(schedule):
            raise ValueError("Empty regions require protected observables at every gate.")
        protected_observables = ()
    else:
        protected_observables = normalize_observables(protected_observables)
    split_options = dict(
        cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant, regions=regions, diagnostics=diagnostics,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection, constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check, measure_errors=measure_errors,
        protected_observables=protected_observables, observable_side=observable_side,
    )
    if workspace is not None:
        workspace = workspace.copy()
        workspace.set_protected_observables(protected_observables, side=observable_side)
    sample_steps = opt._sampling_steps(len(gates), fidelity_samples)
    native = opt._has_symmray_data(opt.p)
    with tqdm(total=len(gates), desc="dmt", disable=not progbar, leave=False) as bar:
        for step, (payload, where) in enumerate(zip(gates, wheres), 1):
            gate, bra_gate, where = opt._parse_gate_entry(payload, where)
            if schedule is not None:
                split_options["protected_observables"] = schedule[step - 1]
            original = gate
            source = opt.p.copy()
            if not native and gate is bra_gate:
                # Preserve conjugation through device/dtype conversion.
                gate, = _promote(source, (gate,))
                bra_gate = gate
            elif not native:
                gate, bra_gate = _promote(source, (gate, bra_gate))
            next_workspace = None
            if workspace is not None and ar.get_dtype_name(source[0].data) != ar.get_dtype_name(workspace.cores[0]):
                workspace = None
            transfer = None
            # Symmray always builds the complete target. Dense interval
            # transfers and their cached canonical cores lose charges.
            if not native and update == "interval" and len(where) == 2 and abs(where[0] - where[1]) > 1:
                transfer = _interval_transfer(opt._stream_plan, original, gate, bra_gate, where, source)
            if transfer is not None:
                # Prepare the source exactly even for a first distant gate.
                if workspace is None:
                    workspace, _ = _prepare_mpo_dmt(source, max_bond=opt.chi, **split_options)
                try:
                    candidate, report, next_workspace = opt._timed_call(
                        "dmt.interval", _transfer_mpo_dmt, source, workspace, min(where), transfer,
                    )
                except (_ProtectedBudgetError, FloatingPointError):
                    # The transfer can write back to its scratch MPO. Retry
                    # from the committed state even if the failure came late.
                    source = opt.p.copy()
                    gate, bra_gate = _promote(source, (gate, bra_gate))
            elif workspace is not None and update != "full":
                if len(where) == 1:
                    candidate, report, next_workspace = opt._timed_call(
                        "dmt.single", _gate_mpo_dmt_single, source, workspace, gate, bra_gate, where,
                    )
                elif abs(where[0] - where[1]) == 1:
                    candidate, report, next_workspace = opt._timed_call(
                        "dmt.local", _gate_mpo_dmt, source, workspace, gate, bra_gate, where,
                    )
                elif not protected_observables:
                    try:
                        candidate, report, next_workspace = opt._timed_call(
                            "dmt.routed", _gate_mpo_dmt_routed, source, workspace, gate, bra_gate, where,
                        )
                    except (ValueError, FloatingPointError) as exc:
                        # Temporary permutations can demand a larger protected
                        # budget or amplify roundoff. The unmodified source
                        # remains available for the full protected algorithm.
                        if isinstance(exc, ValueError) and "protected budget" not in str(exc):
                            raise
            if next_workspace is None:
                # Full replay also handles cold non-interval gates, failed
                # attempts and distant observable protections without a transfer.
                target = opt._timed_call(
                    "dmt.target", opt._build_mpo_target, source, gate, where,
                    bra_gate, cutoff=0.0, cutoff_mode="rel", gate_cutoff=0.0,
                )
                candidate, report, next_workspace = _compress(opt, target, **split_options)
            event = None
            if damping is not None and damping.due(step, len(gates)):
                # A failed filter must never publish just the gate, even
                # with atomic=False. Keep gate and filter reports separate.
                candidate, next_workspace, event = opt._timed_call(
                    "daoe.filter", damping.protected, opt, step, candidate, next_workspace,
                )
            opt._check_finite(finite_check, candidate)
            _commit(opt, candidate, center=next_workspace.center if next_workspace is not None else None)
            if next_workspace is not None:
                _remember(opt, next_workspace)
            workspace = next_workspace
            if report is not None:
                opt._dmt_reports.append(report)
            if event is not None:
                opt._daoe_reports.append(event)
            if step in sample_steps:
                opt._append_norm_proxy_sample(opt.p)
            bar.update()
