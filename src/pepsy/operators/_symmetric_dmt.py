"""Charge-resolved protected compression of open Symmray MPOs.

Only matrices within one charge sector reach the ordinary DMT split. Quimb
and Symmray retain the graded physical and virtual legs during all traces,
canonical sweeps and applications of the resulting changes of basis.
"""

from collections import Counter, defaultdict
import math

import autoray as ar
import numpy as np
from quimb.tensor import Tensor

from ..tensors.observables import _trace_mpo_site as _trace_site
from ._pauli_dmt import (
    PauliDMTBondReport,
    PauliDMTReport,
    _ProtectedBudgetError,
    _SchmidtCut,
    _SplitTarget,
    _epsilon,
    _norm,
    _options,
    _preservation_failure,
    _preservation_policy,
    _protected_residual,
    _refinement_options,
    _region_patterns,
    _rescale_norm,
    _resolve_truncation,
    _scaled_cutoff,
    _split,
)
from .pauli_dmt_geometry import _normalize_regions


def _validate_array(data, like):
    if (
        type(data) is not type(like)
        or ar.infer_backend(data) != "symmray"
        or data.symmetry != like.symmetry
    ):
        raise TypeError(
            "Symmray DMT requires matching Symmray array types, grading and symmetries."
        )
    if data.backend != "numpy":
        raise NotImplementedError("Symmray DMT currently requires NumPy blocks.")
    if ar.get_dtype_name(data) not in {"float32", "float64", "complex64", "complex128"}:
        raise TypeError("Symmray DMT requires floating or complex NumPy blocks.")
    if data.charge != data.symmetry.combine():
        raise NotImplementedError("Symmray DMT requires neutral site tensors and neutral gates.")
    if any(not np.isfinite(block).all() for block in data.blocks.values()):
        raise FloatingPointError("Symmray DMT requires finite blocks.")


def _physical_index(mpo, i, upper=True):
    site = mpo[i]
    name = mpo.upper_ind(i) if upper else mpo.lower_ind(i)
    return site.data.indices[site.inds.index(name)]


def validate_gate(mpo, gate, where):
    """Reject incompatible gates before the generic replay can adapt them."""
    _validate_array(gate, mpo[0].data)
    physical = tuple(_physical_index(mpo, i) for i in where)
    expected = physical + tuple(ind.conj() for ind in physical)
    if len(gate.indices) != len(expected) or any(
        a.dual != b.dual or a.chargemap != b.chargemap for a, b in zip(gate.indices, expected)
    ):
        raise ValueError("Symmray DMT gate physical charge maps and duals must match the MPO.")


def _join(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return first @ second


def _suffixes(mpo):
    suffixes = [None] * (mpo.L + 1)
    for i in reversed(range(mpo.L)):
        suffixes[i] = _join(_trace_site(mpo, i), suffixes[i + 1])
    return suffixes


def _panel(mpo, sites, start, stop, left, right):
    """Contract the retained physical legs between two trace environments."""
    for i in range(start, stop):
        left = _join(left, mpo[i] if i in sites else _trace_site(mpo, i))
    return _join(left, right)


def _panels(mpo, regions):
    suffixes = _suffixes(mpo)
    prefixes = [None]
    for i in range(mpo.L - 1):
        prefixes.append(_join(prefixes[-1], _trace_site(mpo, i)))
    for sites in regions:
        start, stop = sites[0], sites[-1] + 1
        panel = _panel(mpo, sites, start, stop, prefixes[start], suffixes[stop])
        inds = tuple(k for i in sites for k in (mpo.upper_ind(i), mpo.lower_ind(i)))
        yield _synced(panel.transpose(*inds).data)


def _synced(data):
    return data.phase_sync() if data.fermionic else data


def _vectors(mpo, bond, patterns, prefixes, suffixes, *, left):
    """Gather independent physical columns without merging charge sectors."""
    cut = bond + 1
    name = mpo.bond(bond, cut)
    columns = defaultdict(list)
    for pattern in patterns:
        sites = tuple(i for i, _ in pattern)
        if left:
            start = sites[0] if sites else bond
            panel = _panel(mpo, sites, start, cut, prefixes[start], None)
        else:
            stop = sites[-1] + 1 if sites else cut + 1
            panel = _panel(mpo, sites, cut, stop, None, suffixes[stop])
        data = _synced(panel.transpose(name, *(k for k in panel.inds if k != name)).data)
        for sector, block in data.blocks.items():
            rows = block.reshape(block.shape[0], -1)
            columns[sector[0]].append(rows.conj() if left else rows)
    return columns


def _budget(target, lv, rv, density):
    """Reserve the protected border before comparing free spectra globally."""
    cut = _SchmidtCut(target.scaled, lv, rv, target=target)
    _, _, _, m, lv, rv = cut.projected
    tol = max(target.matrix.shape) * _epsilon(m)
    ql, qr = cut.bases(tol)
    trace = ()
    if density:
        a, b = lv[:, :1], rv[:, :1]
        tau = a.conj().T @ m @ b
        if abs(tau.item()) <= 32 * tol * _norm(a) * _norm(m) * _norm(b):
            raise ValueError("density DMT requires a numerically resolved nonzero trace.")
        trace = a, b, tau
    p, q = ql.shape[1], qr.shape[1]
    required = min(p + q, len(m))
    free = len(m) - required
    if not free:
        return p, q, required, ()
    residual = _protected_residual(m, ql, qr, *trace)
    return p, q, required, np.linalg.svd(residual, compute_uv=False)[:free] * target.value


def _allocate(scores, available, cutoff, mode, log_scale):
    """Compare every sector in common physical units, breaking ties stably."""
    scores.sort(key=lambda item: -item[0])
    if scores and cutoff:
        s = np.array([value for value, _ in scores])
        scale = float(s[0]) or 1.0
        s /= scale
        threshold = _scaled_cutoff(cutoff, mode, scale, 0, log_scale)
        if mode in {"rel", "abs"}:
            available = min(available, np.count_nonzero(s > threshold))
        else:
            tail = np.cumsum(s[::-1] ** (2 if mode.endswith("2") else 1))
            if mode.startswith("r"):
                threshold *= tail[-1]
            available = min(available, len(s) - np.searchsorted(tail, threshold, side="right"))
    return Counter(sector for _, sector in scores[:available])


def _exact_support(cuts):
    """Recognize redundant target channels before rejecting a small cap.

    A gate acting on the vacuum can create a large set of roundoff-only
    charge sectors. Only accept their removal when the *whole* spectrum
    already fits to working precision. Retained sectors must still pass
    the usual protected split checks.
    """
    scale = max(float(target.factors[1][0]) * target.value for target, *_ in cuts.values())
    tolerance = max(max(t.matrix.shape) * _epsilon(t.matrix) for t, *_ in cuts.values())
    return Counter(
        {
            sector: int(np.count_nonzero(target.factors[1] > tolerance * (scale / target.value)))
            for sector, (target, *_) in cuts.items()
        }
    )


def _split_center(
    center,
    left,
    right,
    *,
    bond,
    max_bond,
    cutoff,
    cutoff_mode,
    variant,
    truncation,
    max_refinement_sweeps,
    preservation_check,
    log_scale,
):
    center = _synced(center)
    if not center.blocks:
        raise ValueError("Symmray DMT requires a nonempty canonical bond.")
    zero = center.symmetry.combine()
    if variant == "density" and (zero, zero) not in center.blocks:
        raise ValueError("density DMT requires a numerically resolved nonzero trace.")
    scores, cuts, ranks = [], {}, Counter()
    p = q = 0
    for sector, matrix in center.blocks.items():
        charge, other = sector
        if charge != other:
            raise ValueError("Symmray DMT requires a charge-diagonal canonical center.")
        target = _SplitTarget(matrix, bond)
        lv, rv = (
            np.concatenate(columns[charge], axis=1)
            if columns[charge]
            else np.zeros((size, 1), dtype=matrix.dtype)
            for columns, size in zip((left, right), matrix.shape)
        )
        density = variant == "density" and charge == zero
        pl, pr, required, free = _budget(target, lv, rv, density)
        p += pl
        q += pr
        ranks[sector] = required
        scores.extend((value, sector) for value in free)
        cuts[sector] = target, lv, rv, density
    required = ranks.total()
    if required > max_bond:
        ranks = _exact_support(cuts)
        if variant == "density":
            ranks[zero, zero] = max(1, ranks[zero, zero])
        if ranks.total() > max_bond:
            raise _ProtectedBudgetError(bond, p, q, max_bond, required_bond=required)
        required = ranks.total()
        scores.clear()
    ranks.update(_allocate(scores, max_bond - required, cutoff, cutoff_mode, log_scale))
    if not ranks.total():
        # A zero operator still needs a nonempty virtual leg.
        ranks[next(iter(cuts))] = 1

    left_blocks, right_blocks, reports, losses = {}, {}, [], []
    for sector, (target, lv, rv, density) in cuts.items():
        if ranks[sector] == 0:
            losses.append(_rescale_norm(float(_norm(target.matrix)), log_scale))
            continue
        x, y, report = _split(
            target,
            lv,
            rv,
            max_bond=ranks[sector],
            cutoff=0.0,
            absorb="right",
            variant="density" if density else "operator",
            bond=bond,
            diagnostics=True,
            truncation=truncation,
            max_refinement_sweeps=max_refinement_sweeps,
            _strict_basis=True,
            preservation_check=preservation_check,
            monitor_trace=density,
            log_scale=log_scale,
        )
        left_blocks[sector], right_blocks[sector] = x, y
        reports.append(report)
        losses.append(report.discarded_weight)
    sizes = {key[0]: value.shape[1] for key, value in left_blocks.items()}
    a, b = center.indices
    index = b.copy_with(chargemap=sizes, subinfo=None)
    x = center.copy_with(indices=(a, index), blocks=left_blocks)
    y = center.copy_with(indices=(index.conj(), b), blocks=right_blocks)
    if center.fermionic and not index.dual:
        # Contracting the new ket-to-bra bond contributes (-1)^parity.
        # Cancel it so the two factors reconstruct the original center.
        y = y.phase_flip(0)
    final = sum(sizes.values())
    return (
        x,
        y,
        PauliDMTBondReport(
            bond=bond,
            input_rank=sum(min(m.shape) for m in center.blocks.values()),
            protected_left_rank=p,
            protected_right_rank=q,
            final_bond=final,
            residual_rank=None if truncation == "optimized" else final - required,
            discarded_weight=math.hypot(*losses),
            support_discarded_weight=math.hypot(*(r.support_discarded_weight for r in reports)),
            constraint_error=max(r.constraint_error for r in reports),
            relative_constraint_error=max(r.relative_constraint_error for r in reports),
            trace_relative_error=next(
                (r.trace_relative_error for r in reports if r.trace_relative_error is not None),
                None,
            ),
            preservation_errors=tuple(e for r in reports for e in r.preservation_errors),
            truncation_method="optimized" if truncation == "optimized" else "paper",
            refinement_sweeps=max(r.refinement_sweeps for r in reports),
            protected_rank_cost=required,
            residual_rank_budget=max_bond - required,
        ),
    )


def _sweep(mpo, regions, **options):
    # One label is enough to enumerate supports. Each native panel already
    # includes every physical string on its retained sites.
    plans = _region_patterns(regions, mpo.L, physical_dim=1, identity_label=None)
    mpo.right_canonize()
    suffixes, prefixes = _suffixes(mpo), [None]
    for i, (lplan, rplan) in enumerate(plans):
        bond = mpo.bond(i, i + 1)
        a, b = mpo[i], mpo[i + 1]
        q, r = a.split(left_inds=None, right_inds=[bond], method="qr", get="tensors")
        q.reindex_({r.inds[0]: bond})
        a.modify(data=q.transpose(*a.inds).data)
        left = _vectors(mpo, i, lplan, prefixes, suffixes, left=True)
        right = _vectors(mpo, i, rplan, prefixes, suffixes, left=False)
        x, y, report = _split_center(r.data, left, right, bond=i, **options)
        inner = r.inds[0]
        new_left = (q @ Tensor(x, inds=(bond, inner))).reindex_({inner: bond})
        new_right = (Tensor(y, inds=(inner, bond)) @ b).reindex_({inner: bond})
        a.modify(
            data=new_left.transpose(*a.inds).data, left_inds=tuple(k for k in a.inds if k != bond)
        )
        b.modify(data=new_right.transpose(*b.inds).data, left_inds=None)
        prefixes.append(_join(prefixes[-1], _trace_site(mpo, i)))
        yield report


def _difference_norm(mpo, candidate):
    """Norm of a direct-sum difference without subtracting large overlaps.

    Quimb's general tensor direct sum pads whole axes. Here each virtual
    charge needs separate offsets, including sectors on only one side.
    """
    difference = mpo.copy()
    for i in range(mpo.L):
        original, result = _synced(mpo[i].data), _synced(candidate[i].data)
        physical = {mpo.upper_ind(i), mpo.lower_ind(i)}
        virtual = {axis for axis, name in enumerate(mpo[i].inds) if name not in physical}
        indices = list(original.indices)
        for axis in virtual:
            a, b = original.indices[axis], result.indices[axis]
            if a.dual != b.dual:
                raise ValueError("Symmray DMT distance requires matching virtual orientations.")
            sizes = Counter(a.chargemap) + Counter(b.chargemap)
            indices[axis] = a.copy_with(chargemap=sizes, subinfo=None)
        blocks = {}
        for subtract, data in ((False, original), (True, result)):
            for key, block in data.blocks.items():
                if key not in blocks:
                    shape = tuple(index.chargemap[q] for index, q in zip(indices, key))
                    blocks[key] = np.zeros(
                        shape, dtype=np.result_type(original.dtype, result.dtype)
                    )
                start = [0] * data.ndim
                if subtract:
                    for axis in virtual:
                        start[axis] = original.indices[axis].chargemap.get(key[axis], 0)
                selection = tuple(slice(pos, pos + width) for pos, width in zip(start, block.shape))
                blocks[key][selection] += -block if subtract and i == 0 else block
        difference[i].modify(
            data=original.copy_with(indices=tuple(indices), blocks=blocks), left_inds=None
        )
    difference.right_canonize()
    return math.hypot(*(_norm(block) for block in difference[0].data.blocks.values()))


def _region_errors(mpo, candidate, regions):
    defects, reference = [], 0.0
    for old, new in zip(_panels(mpo, regions), _panels(candidate, regions)):
        # Truncation can drop empty charge sectors. Compare the union of
        # present blocks, treating missing blocks as zero.
        errors = (
            _norm(old.blocks.get(k, 0.0) - new.blocks.get(k, 0.0))
            for k in old.blocks.keys() | new.blocks.keys()
        )
        defect = math.hypot(*errors)
        if not np.isfinite(defect):
            raise FloatingPointError("Symmray DMT produced a nonfinite region defect.")
        defects.append(defect)
        reference = max(reference, math.hypot(*(_norm(block) for block in old.blocks.values())))
    largest = max(defects)
    return largest / (reference or 1.0), largest, math.hypot(*defects) / math.sqrt(len(defects))


def compress_symmetric(
    mpo,
    *,
    max_bond,
    cutoff,
    cutoff_mode,
    variant,
    regions,
    inplace,
    return_report,
    truncation,
    max_refinement_sweeps,
    region_selection,
    constraint_mode,
    constraint_weight,
    check_regions,
    preservation_check,
    measure_errors,
    protected_observables,
    density_norm_guard,
):
    """Prepare and verify the whole sweep before touching a caller-owned MPO."""
    if mpo.cyclic or mpo.num_tensors != mpo.L:
        raise NotImplementedError("Symmray DMT requires one tensor per site on an open MPO.")
    for i in range(mpo.L):
        if not isinstance(mpo[i], Tensor):
            raise ValueError("Symmray DMT requires one tensor per site.")
        _validate_array(mpo[i].data, mpo[0].data)
        upper = _physical_index(mpo, i)
        lower = _physical_index(mpo, i, False)
        if upper.dual or not lower.dual or upper.chargemap != lower.chargemap:
            raise ValueError("Symmray DMT requires matching ket and dual bra charge maps.")
    _preservation_policy(preservation_check)
    regions = _normalize_regions(regions, mpo.L)
    truncation = _resolve_truncation(truncation, regions)
    _refinement_options(
        truncation, max_refinement_sweeps, region_selection, constraint_mode, constraint_weight
    )
    if (
        protected_observables
        or density_norm_guard
        or constraint_mode != "strict"
        or region_selection != "smallest"
    ):
        raise NotImplementedError(
            "Symmray DMT requires strict smallest-side region selection without "
            "extra MPO observables or density norm guards."
        )
    if not isinstance(check_regions, bool):
        raise ValueError("check_regions must be True or False.")
    if not isinstance(measure_errors, bool):
        raise ValueError("measure_errors must be True or False.")
    dtype = ar.get_dtype_name(mpo[0].data)
    max_bond, cutoff, cutoff_mode, variant = _options(max_bond, cutoff, cutoff_mode, variant, dtype)
    if regions is None:
        width = min(3, mpo.L)
        regions = tuple(tuple(range(i, i + width)) for i in range(mpo.L - width + 1))
    log_scale = float(mpo.exponent) * math.log(10.0)
    if not math.isfinite(log_scale):
        raise ValueError("DMT requires a finite MPO exponent.")
    candidate = mpo.copy()
    before = _suffixes(mpo)[0] if variant == "density" else None
    if before is not None and (not np.isfinite(before) or before == 0):
        raise ValueError("density DMT requires a numerically resolved nonzero trace.")
    reports = tuple(
        _sweep(
            candidate,
            regions,
            max_bond=max_bond,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            variant=variant,
            truncation=truncation,
            max_refinement_sweeps=max_refinement_sweeps,
            preservation_check=preservation_check,
            log_scale=log_scale,
        )
    )
    tolerance = 32 * math.sqrt(_epsilon(mpo[0].data))
    errors = []
    check_regions = check_regions and preservation_check != "off"
    if before is not None and preservation_check != "off":
        defect = abs((_suffixes(candidate)[0] - before) / before)
        if not np.isfinite(defect):
            raise FloatingPointError("Symmray DMT produced nonfinite trace data.")
        if defect > tolerance:
            errors.append(
                _preservation_failure(
                    preservation_check,
                    "trace",
                    f"Symmray DMT trace defect {defect:.3g} exceeds {tolerance:.3g}.",
                )
            )
    relative = maximum = rms = distance = None
    if check_regions or measure_errors:
        relative, peak, average = _region_errors(mpo, candidate, regions)
        tolerance = 128 * mpo.L * _epsilon(mpo[0].data)
        if check_regions and relative > tolerance:
            errors.append(
                _preservation_failure(
                    preservation_check,
                    "density",
                    f"Symmray DMT region defect {relative:.3g} exceeds {tolerance:.3g}.",
                )
            )
        if measure_errors:
            maximum = _rescale_norm(peak, log_scale)
            rms = _rescale_norm(average, log_scale)
            distance = _rescale_norm(_difference_norm(mpo, candidate), log_scale)
    report = None
    if return_report or measure_errors or errors or any(r.preservation_errors for r in reports):
        report = PauliDMTReport(
            variant,
            max_bond,
            cutoff,
            tuple(mpo.bond_sizes()),
            tuple(candidate.bond_sizes()),
            reports,
            cutoff_mode=cutoff_mode,
            relative_density_error=relative,
            preservation_check=preservation_check,
            check_regions=check_regions,
            update_errors=tuple(errors),
            max_local_rdm_error=maximum,
            rms_local_rdm_error=rms,
            global_hs_error=distance,
        )
    if inplace:
        for i in range(mpo.L):
            mpo[i].modify(data=candidate[i].data, left_inds=candidate[i].left_inds)
        candidate = mpo
    for name in (
        "pepsy_mpo_symmetry",
        "pepsy_mpo_physical_charges",
        "pepsy_mpo_physical_dimension",
    ):
        if hasattr(mpo, name):
            setattr(candidate, name, getattr(mpo, name))
    for name in ("pepsy_first_degree", "pepsy_block_plan", "pepsy_pauli_mpo"):
        if hasattr(candidate, name):
            setattr(candidate, name, None)
    if report is not None or hasattr(candidate, "compression_report"):
        candidate.compression_report = report
    return candidate, report, None
