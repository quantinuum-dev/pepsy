"""Protected SVD compression of ordinary open-boundary Quimb MPOs."""

from __future__ import annotations

from dataclasses import replace
import math
from sys import float_info

import autoray as ar
from quimb.tensor import MatrixProductOperator, Tensor

from ._pauli_dmt import (
    PauliDMTBondReport,
    PauliDMTReport,
    _PauliDMTWorkspace,
    _ProtectedBudgetError,
    _compress_checked,
    _epsilon,
    _float,
    _norm,
    _options,
    _preservation_failure,
    _qr,
    _region_pattern,
    _relative_density_defect,
    _relative_scalar_defect,
    _rescale_norm,
    _region_trace_data,
    _trace_scalar_data,
    _traced,
    _two_site_transfer_mpo,
    _zz_transfer_mpo,
)
from .pauli_mpo import _copy_array, _create_like, _einsum, _reshape, _transpose, _zeros

__all__ = ["compress_mpo_dmt", "compress_mpo_dmt_variational", "MPODMTReport", "MPODMTBondReport"]

# Shared diagnostic schema; weights for matrix-unit cores are in physical
# Hilbert-Schmidt units, unlike the normalized Pauli coefficient weights.
MPODMTReport = PauliDMTReport
MPODMTBondReport = PauliDMTBondReport


def _extract_cores(mpo):
    if not isinstance(mpo, MatrixProductOperator):
        raise TypeError("compress_mpo_dmt requires a Quimb MatrixProductOperator")
    if mpo.cyclic:
        raise NotImplementedError("DMT requires an open-boundary MPO")
    if mpo.L < 1 or mpo.num_tensors != mpo.L:
        raise ValueError("DMT requires one tensor per MPO site")
    cores, layouts = [], []
    dimension = None
    for i in range(mpo.L):
        tensor = mpo[i]
        if not isinstance(tensor, Tensor):
            raise ValueError("DMT requires one tensor per MPO site")
        # Symmray must not be reshaped/densified before the capability guard.
        if ar.infer_backend(tensor.data) == "symmray":
            raise TypeError("DMT requires homogeneous dense backend arrays")
        physical = (mpo.upper_ind(i), mpo.lower_ind(i))
        d = tensor.ind_size(physical[0])
        if tensor.ind_size(physical[1]) != d or (dimension is not None and d != dimension):
            raise ValueError("DMT requires uniform square local operator dimensions")
        dimension = d
        bonds = (mpo.bond(i - 1, i),) if i > 0 else ()
        bonds += (mpo.bond(i, i + 1),) if i + 1 < mpo.L else ()
        order = bonds + physical
        if len(order) != len(tensor.inds) or set(order) != set(tensor.inds):
            raise ValueError("DMT requires a simple MPO chain with two physical legs per site")
        data = tensor.transpose(*order).data
        dl = tensor.ind_size(bonds[0]) if i else 1
        dr = tensor.ind_size(bonds[-1]) if i + 1 < mpo.L else 1
        cores.append(_copy_array(_reshape(data, (dl, dr, d * d))))
        layouts.append((tensor.inds, order))
    return cores, layouts, dimension


def compress_mpo_dmt(mpo, *, max_bond, cutoff="auto", cutoff_mode="auto",
                     variant="density", regions=None, inplace=False, return_report=False,
                     truncation=None, max_refinement_sweeps=8, region_selection="smallest",
                     constraint_mode="strict", constraint_weight=100., check_regions=True,
                     preservation_check="raise", measure_errors=False, protected_observables=(), observable_side="auto"):
    """Compress an open MPO while preserving local partial traces.

    The default protects every contiguous window of up to three sites.
    ``regions`` instead protects explicit sets of MPO positions (including
    noncontiguous positions for mapped lattices). The trace covector is
    ``delta[ket, bra]``: no Pauli conversion or dense global matrix is used.
    Both cutoff controls default to ``'auto'``: dtype-dependent residual
    tolerance with relative singular-value thresholding. Explicit zero opts out.
    The default ``truncation=None`` selects guarded Schur/alternating
    refinement with explicit regions and protected SVD for chain triples.
    Set ``'protected-svd'`` or ``'optimized'`` to choose the method explicitly.
    ``max_refinement_sweeps=0`` tries only feasible SVD seeds. Cutoffs apply
    to seeds; refinement may reuse rank up to the cap. ``region_selection``
    can be ``'min_cover'`` to share physical protection across regions.

    Dense arrays support NumPy, Torch and JAX. Neutral Symmray MPOs with
    NumPy blocks use sectorwise protected splits under one shared cap,
    including the physical trace for graded fermion tensors. This route
    requires strict constraints. Use native, matching MPO observables.
    ``truncation="paired-optimized"`` balances inverse charge ranks in
    Symmray density DMT and checks the output adjoint defect by default.
    ``"paired-stabilized"`` also tries to remove small accepted adjoint
    defects by recompressing the Hermitian average under the same cap.
    With complex blocks, singleton regions and no extra observables it
    can retain a Hermitian part of a tied neutral singular subspace.
    With explicit sites or pairs, ``truncation="paired"`` keeps whole
    residual spectral groups using left endpoint protection.
    Cutoffs and discarded norms use physical
    Hilbert-Schmidt units. Density DMT requires resolved nonzero trace;
    ``variant='operator'`` also handles traceless operators. Positivity and
    global Hermiticity are not guaranteed (complex degenerate cuts can break
    Hermiticity while preserving the protected reduced operators).
    An insufficient protected bond budget raises an error.
    ``preservation_check='raise'`` rejects failed preservation checks;
    ``'warn'`` commits finite candidates and records failures in
    ``compression_report.preservation_errors``. ``'off'`` skips outer
    verification, retaining the protected construction. Requested reports
    still compute diagnostics. In-place writes follow this policy; invalid
    numerical inputs and insufficient protected budgets still raise.
    Strict standalone compression checks the complete input/output regions
    once rather than after every bond. Density trace checks remain active
    with ``check_regions=False``.
    ``measure_errors=True`` records peak and RMS RDM errors and the global
    Hilbert–Schmidt distance for the complete sweep.
    ``protected_observables`` supplies ordinary or Pauli MPOs whose current
    expectation must survive compression. Their contracted channels augment
    the protected subspaces; ``observable_side='auto'`` chooses the smaller
    added numerical rank. Explicit left/right/both choices are supported.
    On native MPOs ``observable_side='adaptive'`` adds channels only for
    expectations that change in a trial split, retesting after each retry.
    ``observable_side='scalar'`` instead solves for the expectations in
    the retained center. An unresolved constraint raises before writeback.
    ``regions=()`` with nonempty observables protects only them and the trace.
    These exact constraints require strict mode, not finite penalty weights.
    For Torch autodiff through projected SVDs, use Pepsy's explicit
    ``TorchLinalgConfig(stabilized=True)`` policy.
    """
    result, report, _ = _compress_mpo_dmt(
        mpo, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode,
        variant=variant, regions=regions, inplace=inplace, return_report=return_report,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check, measure_errors=measure_errors,
        protected_observables=protected_observables, observable_side=observable_side,
    )
    return (result, report) if return_report else result


def compress_mpo_dmt_variational(mpo, *, max_bond, rdm_tolerance, regions=None, observables=(),
                                 n_steps=100, initial_mpo=None, dmt_seed_options=None, contraction_opt="greedy",
                                 return_report=False):
    """Call ``DmtOptimizer.compress_mpo_variational`` with ``max_bond`` as ``chi``."""
    from ..optimizers.dmt import DmtOptimizer

    return DmtOptimizer.compress_mpo_variational(
        mpo, chi=max_bond, rdm_tolerance=rdm_tolerance, regions=regions, observables=observables,
        n_steps=n_steps, initial_mpo=initial_mpo, dmt_seed_options=dmt_seed_options,
        contraction_opt=contraction_opt, return_report=return_report,
    )


def _prepare_mpo_dmt(mpo, *, max_bond, cutoff, cutoff_mode,
                      variant, regions, diagnostics, truncation=None,
                      max_refinement_sweeps=8, region_selection="smallest",
                      constraint_mode="strict", constraint_weight=100., check_regions=True,
                      preservation_check="raise", measure_errors=False, protected_observables=(), observable_side="auto"):
    """Own exact canonical cores without compressing the pre-gate source."""
    cores, layouts, d = _extract_cores(mpo)
    max_bond, cutoff, cutoff_mode, variant = _options(
        max_bond, cutoff, cutoff_mode, variant, ar.get_dtype_name(cores[0]),
    )
    # Quimb stores an external base-ten exponent. Keep it as metadata, while
    # translating absolute spectral cutoffs into the stored core units.
    log_scale = float(mpo.exponent) * math.log(10.)
    if not math.isfinite(log_scale):
        raise ValueError("DMT requires a finite MPO exponent")
    working_cutoff = cutoff
    if cutoff and cutoff_mode in {"abs", "sum1", "sum2"}:
        power = 2 if cutoff_mode == "sum2" else 1
        # Tiny physical scales can put the equivalent core-unit threshold
        # above float range. Saturate it as in the scaled bond kernel;
        # protected directions remain independent of this residual cutoff.
        working_cutoff = math.exp(min(math.log(cutoff) - power * log_scale, math.log(float_info.max)))
    trace_vector = _reshape(_create_like("eye", d, cores[0]), (-1,))
    workspace = _PauliDMTWorkspace(
        max_bond=max_bond, cutoff=working_cutoff, cutoff_mode=cutoff_mode, variant=variant,
        diagnostics=diagnostics, trace_guard=variant == "density", regions=regions,
        _cores=cores, _trace_vector=trace_vector,
        truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
        region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check,
        measure_errors=measure_errors, _measure_bond_errors=False,
        protected_observables=protected_observables, observable_side=observable_side,
    )
    workspace.mpo_layouts = layouts
    workspace.mpo_dimension = d
    workspace.mpo_log_scale = log_scale
    workspace.observable_log_scale = log_scale
    workspace.mpo_cutoff = cutoff
    return workspace, cores


def _unit_trace_defect(workspace):
    trace = _trace_scalar_data(workspace.cores, workspace.trace_vector)
    return _relative_scalar_defect((1., -workspace.mpo_log_scale), trace)


def _compress_mpo_dmt(mpo, *, max_bond, cutoff, cutoff_mode,
                      variant, regions, inplace, return_report, truncation=None,
                      max_refinement_sweeps=8, region_selection="smallest",
                      constraint_mode="strict", constraint_weight=100., check_regions=True,
                      preservation_check="raise", measure_errors=False, density_norm_guard=False,
                      protected_observables=(), observable_side="auto"):
    """Full protected sweep, retaining owned canonical state for replay."""
    if density_norm_guard is not None and not isinstance(density_norm_guard, bool):
        raise ValueError("density_norm_guard must be True, False, or None.")
    if density_norm_guard is True and variant != "density":
        raise ValueError("density_norm_guard requires variant='density'.")
    if (isinstance(mpo, MatrixProductOperator) and mpo.L and isinstance(mpo[0], Tensor)
            and ar.infer_backend(mpo[0].data) == "symmray"):
        from ._symmetric_dmt import compress_symmetric

        return compress_symmetric(
            mpo, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode,
            variant=variant, regions=regions, inplace=inplace, return_report=return_report,
            truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
            region_selection=region_selection, constraint_mode=constraint_mode,
            constraint_weight=constraint_weight, check_regions=check_regions,
            preservation_check=preservation_check, measure_errors=measure_errors,
            protected_observables=protected_observables, observable_side=observable_side,
            density_norm_guard=density_norm_guard,
        )
    workspace, cores = _prepare_mpo_dmt(
        mpo, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant,
        regions=regions, diagnostics=return_report, truncation=truncation,
        max_refinement_sweeps=max_refinement_sweeps, region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check, measure_errors=measure_errors,
        protected_observables=protected_observables, observable_side=observable_side)
    # Extracted cores are owned; canonicalization replaced entries rather than
    # changing their arrays, so the original copy remains the exact reference.
    density_norm_limit = None
    if density_norm_guard is not False and variant == "density":
        occupied_bond = min(workspace.max_bond, max(workspace.original_bonds, default=1))
        tolerance = 64 * max(len(cores), occupied_bond) * _epsilon(cores[0])
        defect = _unit_trace_defect(workspace)
        if defect <= tolerance:
            # The center represents the global Hilbert-Schmidt norm in stored
            # core units. Undo Quimb's external exponent when setting the bound.
            density_norm_limit = math.exp(math.log1p(tolerance) - workspace.mpo_log_scale)
        elif density_norm_guard is True:
            raise FloatingPointError(f"DMT density norm guard requires unit trace, with defect {defect:.3g}.")
    _compress_checked(workspace, cores, density_norm_limit=density_norm_limit)
    if density_norm_limit is not None:
        defect = _unit_trace_defect(workspace)
        if not defect <= tolerance:
            raise FloatingPointError(f"DMT output failed the unit-trace check, with defect {defect:.3g}.")
        if not _float(_norm(workspace.cores[workspace.center])) <= density_norm_limit:
            raise FloatingPointError("DMT output exceeds the Frobenius norm bound for a trace-one density MPO.")
    report = _physical_report(workspace) if return_report or _retain_report(workspace) else None
    result = _write_workspace(mpo if inplace else mpo.copy(), workspace, report)
    return result, report, workspace


def _compress_hermitian_dmt_cores(
    cores, *, max_bond, regions, cutoff="auto", cutoff_mode="auto", truncation=None,
    max_refinement_sweeps=8, region_selection="smallest", constraint_mode="strict",
    constraint_weight=100., check_regions=True, preservation_check="raise",
    protected_observables=(), observable_side="auto", _observable_basis=None,
):
    """Compress real orthonormal Hermitian cores with identity at label zero."""
    from ._dmt_observables import normalize_observables

    protected_observables = normalize_observables(protected_observables)
    if protected_observables and _observable_basis is None:
        raise ValueError("Observable protection on Hermitian coefficient cores requires their physical basis.")

    physical_dim = cores[0].shape[-1]
    d = math.isqrt(physical_dim)
    trace_start = _create_like("ones", 1, cores[0]) * math.sqrt(d)
    identity = ar.do("concatenate", (trace_start, _zeros((physical_dim - 1,), like=cores[0])), 0)
    workspace = _PauliDMTWorkspace(
        max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode, variant="density",
        diagnostics=True, trace_guard=True, regions=regions, _cores=cores,
        _trace_vector=identity, truncation=truncation,
        max_refinement_sweeps=max_refinement_sweeps, region_selection=region_selection,
        constraint_mode=constraint_mode, constraint_weight=constraint_weight,
        check_regions=check_regions, preservation_check=preservation_check,
        protected_observables=protected_observables, observable_side=observable_side,
        _observable_basis=_observable_basis,
    )
    _compress_checked(workspace, cores)
    return workspace.cores, workspace.report()


def _physical_report(workspace):
    report = workspace.report()

    def physical(value):
        return _rescale_norm(value, workspace.mpo_log_scale)

    def physical_errors(entry):
        errors = {
            name: physical(getattr(entry, name))
            for name in ("max_local_rdm_error", "rms_local_rdm_error", "global_hs_error")
            if getattr(entry, name) is not None
        }
        # Observable defects already combine state and observable exponents
        # inside the workspace, before either large scale is materialized.
        return errors

    return replace(report, cutoff=workspace.mpo_cutoff, **physical_errors(report), bond_reports=tuple(
            replace(b, discarded_weight=physical(b.discarded_weight),
                    support_discarded_weight=physical(b.support_discarded_weight),
                    constraint_error=None if b.constraint_error is None else physical(b.constraint_error),
                    **physical_errors(b))
            for b in report.bond_reports
    ))


def _retain_report(workspace):
    """Keep warning evidence even when full diagnostics were not requested."""
    return (workspace.measure_errors or bool(workspace.observable_environments) or workspace.constraint_mode == "relaxed" or bool(workspace.update_errors)
            or any(b.preservation_errors for b in workspace.reports))


def _write_workspace(result, workspace, report=None):
    """Prepare every array before writing, and record the actual gauge."""
    d = workspace.mpo_dimension
    updated_arrays = []
    for i, (core, (original_order, order)) in enumerate(zip(workspace.cores, workspace.mpo_layouts)):
        shape = (() if i == 0 else (core.shape[0],))
        shape += (() if i + 1 == result.L else (core.shape[1],)) + (d, d)
        data = _reshape(core, shape)
        permutation = tuple(order.index(ind) for ind in original_order)
        updated_arrays.append(_transpose(data, permutation))
    # Finish backend reshapes/transposes before committing any in-place data.
    for i, data in enumerate(updated_arrays):
        # Local replay moves the centre without a full-chain return sweep.
        # Quimb's isometry hints must describe that mixed canonical gauge.
        if i == workspace.center:
            left_inds = None
        else:
            outgoing = (result.bond(i, i + 1) if i < workspace.center
                        else result.bond(i - 1, i))
            left_inds = tuple(ind for ind in result[i].inds if ind != outgoing)
        result[i].modify(data=data, left_inds=left_inds)
    # Numerical truncation invalidates exact construction histories attached
    # by Pepsy's MPO builders; retaining them would describe the old operator.
    for name in ("pepsy_first_degree", "pepsy_block_plan", "pepsy_pauli_mpo"):
        if hasattr(result, name):
            setattr(result, name, None)
    if report is not None or hasattr(result, "compression_report"):
        result.compression_report = report
    return result


def _gate_mpo_dmt(mpo, previous, gate, bra_gate, where):
    """One adjacent protected update; previous canonical state is immutable.

    Only the acted-on bond can grow. A prior full protected sweep guarantees
    all other bonds already obey the cap, so revisiting them is unnecessary.
    Distant gates use an interval transfer or a separate routing pass.
    """
    workspace = _copy_workspace(previous)
    transfer = _mpo_gate_transfer(gate, bra_gate, where, workspace)
    # This split is the whole update. A canonical two-core residual supplies
    # the global distance directly, with no extra sweep or overlap.
    workspace._measure_bond_errors = True
    workspace.split_pair(min(where), transfer)
    workspace._measure_bond_errors = False
    report = _physical_report(workspace) if workspace.diagnostics or _retain_report(workspace) else None
    return _write_workspace(mpo, workspace, report), report, workspace


def _copy_workspace(previous):
    return previous.copy()


def _transfer_mpo_dmt(mpo, previous, start, operators, *, absorb='auto', update='interval'):
    """Transactional exact interval transfer in matrix-unit coordinates."""
    workspace = previous.copy()
    workspace.apply_window(start, operators, absorb=absorb, update=update, _cap_spectators=True)
    report = _physical_report(workspace) if workspace.diagnostics or _retain_report(workspace) else None
    return _write_workspace(mpo, workspace, report), report, workspace


def _gate_mpo_dmt_single(mpo, previous, gate, bra_gate, where):
    """Exact one-site action; only its canonical centre can lose isometry."""
    workspace = previous.copy()
    site, = where
    d = workspace.mpo_dimension

    def local_operator(operator):
        if operator is None:
            return _create_like("eye", d, workspace.cores[0])
        if tuple(operator.shape) != (d, d):
            raise ValueError(f"One-site DMT gate must have shape {(d, d)}")
        return operator

    transfer = _reshape(_einsum("Aa,Cc->ACac", local_operator(gate), ar.do("conj", local_operator(bra_gate))),
                        (d * d, d * d))
    workspace.move_center(site)
    value = _einsum("PQ,abQ->abP", transfer, workspace.cores[site])
    value_norm = _float(_norm(value))
    if not math.isfinite(value_norm):
        raise FloatingPointError("DMT produced nonfinite one-site gate data.")
    if workspace.variant == "density":
        # Exact local gates need no truncation, but the density construction
        # still requires a resolved nonzero trace for subsequent DMT steps.
        left, right = workspace.environments.at(site, site + 1)
        trace = left @ _traced(value, workspace.trace_vector) @ right
        bound = _float(_norm(left)) * value_norm * _float(_norm(right))
        if abs(trace.item()) <= 32 * max(value.shape) * _epsilon(value) * bound:
            raise ValueError("density DMT requires a numerically resolved nonzero trace.")
    workspace.cores[site] = value
    workspace._invalidate(site, site + 1)
    if workspace.measure_errors:
        workspace.window_errors = (0., 0., 0.)
    report = _physical_report(workspace) if workspace.diagnostics or _retain_report(workspace) else None
    return _write_workspace(mpo, workspace, report), report, workspace


def _mpo_gate_transfer(gate, bra_gate, where, workspace):
    d = workspace.mpo_dimension
    identity = _create_like("eye", d * d, workspace.cores[0])

    def ordered(operator):
        if operator is None:
            return _reshape(identity, (d,) * 4)
        if tuple(operator.shape) not in {(d * d, d * d), (d,) * 4}:
            raise ValueError(f"Two-site DMT gate must have shape {(d*d, d*d)} or {(d,) * 4}")
        # Align output and input site axes with the workspace's chain order.
        tensor = _reshape(operator, (d,) * 4)
        return _transpose(tensor, (1, 0, 3, 2)) if where[0] > where[1] else tensor

    ket, bra = ordered(gate), ordered(bra_gate)
    return _einsum("ABab,CDcd->ACBDacbd", ket, ar.do("conj", bra))


def _matrix_unit_endpoint(factors, _sign):
    # In matrix units the k,l channel is A_k ⊗ conj(A_l). Keep this
    # coordinate system throughout, including for all-real ordinary MPOs.
    panel = _einsum("kai,lbj->klabij", factors, ar.do("conj", factors))
    return _reshape(panel, (-1, 4, 4))


def _gate_interval(gate, bra_gate, where, mpo):
    """Compile fixed qubit conjugations and general diagonal gate pairs."""
    like = mpo[0].data
    if ar.infer_backend(like) not in {"numpy", "torch", "cupy", "jax"}:
        return None
    d = mpo[0].ind_size(mpo.upper_ind(0))
    if (d == 2 and gate is bra_gate and gate is not None
            and not getattr(gate, "requires_grad", False)
            and tuple(gate.shape) in {(4, 4), (2,) * 4}):
        if not bool(ar.do("all", ar.do("isfinite", gate))):
            return None
        zz = _zz_transfer_mpo(_reshape(gate, (4, 4)), where, like, None)
        if zz is not None:
            return zz
        return _two_site_transfer_mpo(gate, where, like, _matrix_unit_endpoint)

    # Independent ket/bra payloads and higher local dimensions keep their
    # exact diagonal construction whenever it applies.
    p = d * d
    weights = []
    for operator in (gate, bra_gate):
        if operator is None:
            diagonal = _create_like("ones", p, like)
        else:
            # A trainable gate can have off-diagonal derivatives even when its
            # current value is diagonal. Keep that gate on the general path.
            if getattr(operator, "requires_grad", False) or tuple(operator.shape) not in {(p, p), (d,) * 4}:
                return None
            matrix = _reshape(operator, (p, p))
            diagonal = ar.do("diag", matrix)
            if not bool(ar.do("all", (matrix == ar.do("diag", diagonal)) & ar.do("isfinite", matrix))):
                return None
        weight = _reshape(diagonal, (d, d))
        weights.append(_transpose(weight, (1, 0)) if where[0] > where[1] else weight)

    # The virtual channel carries the left endpoint's fused (ket, bra)
    # index across identity sites. The right endpoint supplies the exact
    # multiplier for the pair of endpoint indices.
    ket, bra = weights
    multiplier = _reshape(_einsum("ab,cd->acbd", ket, ar.do("conj", bra)), (p, p))
    eye = _create_like("eye", p, like)
    left = _einsum("xq,xr->xqr", eye, eye)[None]
    middle = _einsum("xy,qr->xyqr", eye, eye)
    right = _einsum("xq,qr->xqr", multiplier, eye)[:, None]
    return (left,) + (middle,) * (abs(where[0] - where[1]) - 1) + (right,)


def _apply_pair_exact(workspace, bond, transfer=None):
    """Exact physical SWAP (default) or gate, followed by an untruncated QR."""
    if not bond <= workspace.center <= bond + 1:
        workspace.move_center(bond if workspace.center < bond else bond + 1)
    a, b = workspace.cores[bond:bond + 2]
    p, dl, dr = workspace.physical_dim, a.shape[0], b.shape[1]
    if transfer is None:
        theta = _einsum("abp,bcq->aqpc", a, b)
    else:
        theta = _einsum("abp,bcq->apqc", a, b)
        theta = _einsum("PQpq,apqb->aPQb", _reshape(transfer, (p,) * 4), theta)
    left, right = _qr(_reshape(theta, (dl * p, p * dr)))
    rank = left.shape[1]
    workspace.cores[bond] = _transpose(_reshape(left, (dl, p, rank)), (0, 2, 1))
    workspace.cores[bond + 1] = _transpose(_reshape(right, (rank, p, dr)), (0, 2, 1))
    workspace._invalidate(bond, bond + 2)
    workspace.center = bond + 1


def _gate_mpo_dmt_routed(mpo, previous, gate, bra_gate, where):
    """Route exactly to a pair, then protect physical regions while undoing.

    No compression is allowed on the way to the physical gate: discarded
    data could enter its protected target. After the gate, remaining actions
    are pure permutations, so preserving the correspondingly permuted
    regions at each reverse SWAP preserves the final physical marginals.
    """
    if previous.observable_environments:
        raise ValueError("Protected observable MPOs require an exact full-target or interval update, without SWAP routing.")
    workspace = _copy_workspace(previous)
    n, p = len(workspace.cores), workspace.physical_dim
    original_regions, original_patterns = workspace.regions, workspace.region_patterns
    size = min(3, n)
    regions = original_regions or tuple(tuple(range(i, i + size)) for i in range(n - size + 1))
    order = list(range(n))
    a, b = sorted(where)
    transfer = _mpo_gate_transfer(gate, bra_gate, where, workspace)
    trace_reference = None
    if workspace.variant == "density" and workspace.preservation_check != "off":
        # Obtain the physical target trace before any routing QR. This small
        # two-site density also handles nonunitary and one-sided payloads.
        panel, log_scale = _region_trace_data(
            workspace.cores, [(a, b)], workspace.trace_vector,
        )[0]
        target = _reshape(transfer, (p * p, p * p)) @ panel
        trace_reference = _trace_panel(target, workspace.trace_vector), log_scale

    def temporary_split(bond, transfer=None):
        # A temporary ordering may need more protected directions than the
        # final physical ordering. Keep those directions rather than dropping
        # constraints; cap any enlarged bonds after restoring the order.
        cap = workspace.max_bond
        try:
            while True:
                try:
                    return workspace.split_pair(bond, transfer, absorb="left")
                except _ProtectedBudgetError as exc:
                    if exc.required_bond <= workspace.max_bond:
                        raise
                    workspace.max_bond = exc.required_bond
        finally:
            workspace.max_bond = cap

    def remap(bond):
        positions = {site: position for position, site in enumerate(order)}
        workspace.regions = tuple(tuple(sorted(positions[s] for s in r)) for r in regions)
        # Only this cut is split before the next permutation changes regions.
        workspace.region_patterns = [None] * (n - 1)
        if workspace.region_selection != "rank_aware":
            workspace.region_patterns[bond] = _region_pattern(
                workspace.regions, bond, p, selection=workspace.region_selection,
            )
        return positions

    for bond in range(a, b - 1):
        _apply_pair_exact(workspace, bond)
        order[bond], order[bond + 1] = order[bond + 1], order[bond]
    positions = remap(b - 1)
    _apply_pair_exact(workspace, b - 1, transfer)
    active = slice(a, b + 1)
    target_cores = workspace.cores[active] if workspace.measure_errors else None
    read_panels = workspace.check_regions or workspace.measure_errors
    reference = []
    if read_panels:
        before = _region_trace_data(workspace.cores, workspace.regions, workspace.trace_vector)
        # Restore the original physical order for the final region check.
        for region, (panel, log_scale) in zip(regions, before):
            temporary = sorted(region, key=positions.__getitem__)
            axes = tuple(temporary.index(site) for site in region)
            panel = _reshape(_transpose(_reshape(panel, (p,) * len(region)), axes), (-1,))
            reference.append((panel, log_scale))
    norm = _float(_norm(workspace.cores[workspace.center]))
    temporary_split(b - 1)
    identity = _create_like("eye", p * p, workspace.cores[0])
    swap = _transpose(_reshape(identity, (p,) * 4), (1, 0, 2, 3))
    for bond in range(b - 2, a - 1, -1):
        order[bond], order[bond + 1] = order[bond + 1], order[bond]
        remap(bond)
        temporary_split(bond, swap)
    workspace.regions, workspace.region_patterns = original_regions, original_patterns
    for bond in range(a, b):
        if workspace.cores[bond].shape[1] > workspace.max_bond:
            workspace.split_pair(bond)
    if trace_reference is not None:
        target_trace, target_log = trace_reference
        (panel, actual_log), = _region_trace_data(workspace.cores, regions[:1], workspace.trace_vector)
        actual_trace = _trace_panel(panel, workspace.trace_vector)
        if _float(_norm(actual_trace)) == 0:
            raise FloatingPointError("DMT routed trace is unresolved at this precision")
        correction = (target_trace / actual_trace) * math.exp(target_log - actual_log)
        defect = _float(_norm(correction - 1))
        if not math.isfinite(defect):
            raise FloatingPointError("DMT routed trace drift exceeds roundoff at this precision")
        if defect > 128 * n * _epsilon(workspace.cores[0]):
            message = _preservation_failure(workspace.preservation_check, "routed trace",
                f"DMT routed trace drift exceeds roundoff at this precision "
                f"(defect {defect:.3g} > {128 * n * _epsilon(workspace.cores[0]):.3g}).",
                workspace.warned_checks)
            last = workspace.reports[-1]
            workspace.reports[-1] = replace(last, preservation_errors=last.preservation_errors + (message,))
            # A large trace correction would alter the protected targets.
            # Warning mode keeps the actual candidate and reports its drift.
            correction = correction * 0 + 1
        # Remove only bounded accumulated QR/projection roundoff. The target
        # is the gate's actual trace, not unity. Native numerator/denominator
        # retain gradients; panel log scales cancel their detached normalizers.
        center = workspace.center
        workspace.cores[center] = workspace.cores[center] * correction
        workspace._invalidate(center, center + 1)
    if read_panels:
        after = _region_trace_data(workspace.cores, regions, workspace.trace_vector)
    if workspace.constraint_mode == "strict" and workspace.check_regions:
        workspace.check_marginals(reference, after, norm=norm)
    elif workspace.check_regions:
        workspace.relative_density_error = _relative_density_defect(reference, after)
    if workspace.measure_errors:
        # Undo the comparison's ordering difference on the capped output.
        # The exact target is already in that order and exterior isometries
        # are shared. Only the acted-on span enters the difference norm.
        comparison = workspace.copy()
        for bond in range(a, b - 1):
            _apply_pair_exact(comparison, bond)
        workspace._measure_update(target_cores, comparison.cores[active], reference, after)
    report = _physical_report(workspace) if workspace.diagnostics or _retain_report(workspace) else None
    return _write_workspace(mpo, workspace, report), report, workspace


def _trace_panel(panel, trace_vector):
    """Native trace of fused matrix-unit legs, retaining any scale factors."""
    value = _reshape(panel, (-1,))
    p = trace_vector.shape[0]
    while value.shape[0] > 1:
        value = _reshape(value, (-1, p)) @ trace_vector
    return _reshape(value, ())
