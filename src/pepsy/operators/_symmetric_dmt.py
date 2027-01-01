"""Charge-resolved protected compression of open Symmray MPOs.

Only matrices within one charge sector reach the ordinary DMT split. Quimb
and Symmray retain the graded physical and virtual legs during all traces,
canonical sweeps and applications of the resulting changes of basis.
"""

from collections import Counter, defaultdict
from dataclasses import replace
import math

import autoray as ar
import numpy as np
from quimb.tensor import MatrixProductOperator, MatrixProductState, Tensor, rand_uuid

from ..tensors.observables import _physical_trace_tensor, _trace_mpo_site
from ._dmt_observables import _PreparedObservable, augment_vectors, normalize_observables
from ._pauli_dmt import (
    PauliDMTBondReport,
    PauliDMTReport,
    _ProtectedBudgetError,
    _ProtectionPrecisionError,
    _SchmidtCut,
    _SplitTarget,
    _basis,
    _constraints,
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
from .pauli_dmt_geometry import _maximal_regions, _normalize_regions, _support_cover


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


def _trace_site(mpo, i):
    if isinstance(mpo, MatrixProductState):
        # Majorana coefficients use an orthonormal basis with I/sqrt(d)
        # at label zero. The trace covector occupies only the even block.
        name = mpo.site_ind(i)
        data = mpo[i].data
        physical = data.indices[mpo[i].inds.index(name)]
        zero = data.symmetry.combine()
        row = np.zeros(physical.chargemap[zero], dtype=data.dtype)
        # Canonicalization may prune empty odd sectors. All parity sectors
        # have equal size in the full local Majorana basis.
        row[0] = (len(row) * (4 if zero == (0, 0) else 2)) ** 0.25
        trace = data.copy_with(indices=(physical.conj(),), blocks={(zero,): row})
        return mpo[i] @ Tensor(trace, inds=(name,))
    return _trace_mpo_site(mpo, i)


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
        if isinstance(mpo, MatrixProductState):
            inds = tuple(mpo.site_ind(i) for i in sites)
        else:
            inds = tuple(k for i in sites for k in (mpo.upper_ind(i), mpo.lower_ind(i)))
        yield _synced(panel.transpose(*inds).data)


def _synced(data):
    return data.phase_sync() if data.fermionic else data


def _balance_observable(weights, bonds):
    """Equilibrate charge channels before contracting either environment.

    Reciprocal virtual gauges can exceed the dynamic range of a ratio,
    even when all entries and expectations are finite. Working in powers
    of two also avoids taking a complex reciprocal of a subnormal scale.
    """

    def powers(site, name):
        axis = site.inds.index(name)
        axes = tuple(j for j in range(site.ndim) if j != axis)
        peaks = {}
        for key, block in site.data.blocks.items():
            c = key[axis]
            peak = np.max(abs(block), axis=axes)
            peaks[c] = np.maximum(peaks.get(c, 0), peak)
        return {c: np.frexp(peak)[1] for c, peak in peaks.items()}

    def shifts(i):
        a, b = (powers(weights[j], bonds[i]) for j in (i, i + 1))
        return {c: (b[c] - a[c]) // 2 for c in a.keys() & b.keys()}

    def rescale(site, shift):
        blocks = {}
        for key, block in site.data.blocks.items():
            exponent = shift(key)
            scaled = np.empty_like(block)
            np.ldexp(block.real, exponent, out=scaled.real)
            if np.iscomplexobj(block):
                np.ldexp(block.imag, exponent, out=scaled.imag)
            if not np.isfinite(scaled).all() or np.any((block != 0) & (scaled == 0)):
                raise FloatingPointError("Cannot resolve protected observable at this precision.")
            blocks[key] = scaled
        site.modify(data=site.data.copy_with(blocks=blocks))

    # As in dense DMT, undo the largest channel mismatch first.
    scores = [
        max((np.max(abs(s)) for s in shifts(i).values()), default=0) for i in range(len(bonds))
    ]
    for i in sorted(range(len(bonds)), key=scores.__getitem__, reverse=True):
        changes = shifts(i)
        if not any(np.any(s) for s in changes.values()):
            continue
        for site, sign in ((weights[i], 1), (weights[i + 1], -1)):
            axis = site.inds.index(bonds[i])
            shape = [1] * site.ndim
            shape[axis] = -1
            updates = {c: sign * s.reshape(shape) for c, s in changes.items()}
            rescale(site, lambda key: updates.get(key[axis], 0))

    total = 0
    for site in weights:
        peak = max((np.max(abs(block)) for block in site.data.blocks.values()), default=0)
        if peak:
            power = math.frexp(peak)[1] - 1
            if power:
                rescale(site, lambda key: -power)
                total += power
    return total * math.log(2.0)


class _Observable:
    """A native Tr(rho O) contraction with independent virtual indices."""

    def __init__(self, mpo, operator):
        if isinstance(operator, _PreparedObservable):
            operator = operator._operator
        if not isinstance(operator, MatrixProductOperator) or isinstance(mpo, MatrixProductState):
            raise TypeError("Symmray DMT requires native MPO observables.")
        if operator.cyclic or operator.L != mpo.L or operator.num_tensors != mpo.L:
            raise ValueError("Protected observables must have the same open chain as the state.")
        self.log_scale = float(operator.exponent) * math.log(10.0)
        if not math.isfinite(self.log_scale):
            raise ValueError("Protected observable exponents must be finite.")
        names = {name: rand_uuid() for name in operator.inner_inds()}
        for i in range(mpo.L):
            _validate_array(operator[i].data, mpo[i].data)
            for upper in (True, False):
                a = _physical_index(mpo, i, upper)
                b = _physical_index(operator, i, upper)
                # A sparse observable can omit, e.g., both single-particle
                # sectors on the endpoints of a pair-transfer operator.
                if a.dual != b.dual or any(a.chargemap.get(c) != n for c, n in b.chargemap.items()):
                    raise ValueError("Protected observable physical charges must match the state.")
            names[operator.upper_ind(i)] = mpo.lower_ind(i)
            names[operator.lower_ind(i)] = mpo.upper_ind(i)
        self.weights = tuple(operator[i].reindex(names) for i in range(mpo.L))
        self.bonds = tuple(names[operator.bond(i, i + 1)] for i in range(mpo.L - 1))
        self.log_scale += _balance_observable(self.weights, self.bonds)

    def site(self, mpo, i):
        return _physical_trace_tensor(mpo[i], (mpo.upper_ind(i),)) @ self.weights[i]

    def read(self, mpo):
        value = None
        for i in range(mpo.L):
            value = _join(value, self.site(mpo, i))
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite native protected expectation.")
        return value

    def prepare(self, mpo):
        self.prefix = None
        self.suffixes = [None] * (mpo.L + 1)
        for i in range(mpo.L - 1, 0, -1):
            self.suffixes[i] = _join(self.site(mpo, i), self.suffixes[i + 1])

    def vectors(self, mpo, i, *, scalar_index=None):
        # Both environments are neutral two-leg tensors, so the state
        # charge fixes the observable charge. Sector phases do not affect
        # the column spaces. Only the left constraint uses a dagger.
        bond = mpo.bond(i, i + 1)
        left = _join(self.prefix, self.site(mpo, i))
        right = self.suffixes[i + 1]
        if scalar_index is not None:
            # Leave the center open. Unlike channel spans, a scalar
            # equation needs the relative signs between charge blocks.
            gradient = (left.reindex({bond: scalar_index}) @ right).transpose(scalar_index, bond)
            data = gradient.data
            if data.fermionic:
                return _synced(data.conj(phase_dual=True)).blocks
            return data.conj().blocks
        a, b = (_synced(t.transpose(bond, self.bonds[i]).data) for t in (left, right))
        return {
            key[0]: (a.blocks[key].conj(), b.blocks[key])
            for key in a.blocks.keys() & b.blocks.keys()
        }


def _protect_observables(center, left, right, vectors, side):
    """Use a common side per observable, including opposite charges."""
    for channels in vectors:
        additions = {}
        extra = [0, 0]
        for (c, _), matrix in center.blocks.items():
            if c not in channels:
                continue
            ol, opr = channels[c]
            lv, rv = (
                np.concatenate(cols[c], axis=1) if cols[c] else np.empty((size, 0), matrix.dtype)
                for cols, size in zip((left, right), matrix.shape)
            )
            pair = augment_vectors(lv, rv, [(ol, opr, None)], matrix=matrix, side="both")
            additions[c] = pair
            if side == "auto":
                tol = max(matrix.shape) * _epsilon(matrix)
                for j, (old, new) in enumerate(zip((lv, rv), pair)):
                    extra[j] += _basis(new, tol).shape[1] - _basis(old, tol).shape[1]
        chosen = ("left" if extra[0] <= extra[1] else "right") if side == "auto" else side
        for c, (lv, rv) in additions.items():
            if chosen in {"left", "both"}:
                left[c] = [lv]
            if chosen in {"right", "both"}:
                right[c] = [rv]


def _correct_scalars(cuts, x, y, gradients, *, bond, rtol):
    """Restore Tr(rho O) with one minimum-norm solve over the retained sectors."""
    from ._dmt_refine import _pinv

    # The left factors X are isometries. Project each change D to the
    # right factor onto lv^dagger X D = 0 and D rv = 0.
    bases, residuals = {}, {}
    for key, (target, lv, rv, _) in cuts.items():
        residuals[key] = target.matrix
        if key in x:
            bases[key] = _basis(x[key].conj().T @ lv, rtol), _basis(rv, rtol)
            residuals[key] = target.matrix - x[key] @ y[key]

    def project(key, value):
        a, b = bases[key]
        value = value - a @ (a.conj().T @ value)
        return value - (value @ b) @ b.conj().T

    equations, rhs = [], []
    for gradient in gradients:
        norm = math.hypot(*(_norm(g) for key, g in gradient.items() if key in cuts))
        if not norm:
            continue
        rows, target = [], 0.0
        for key, residual in residuals.items():
            if key in gradient:
                g = gradient[key] / norm
                target += np.vdot(g, residual)
                if key in x:
                    rows.append(project(key, x[key].conj().T @ g).conj().ravel())
            elif key in x:
                rows.append(np.zeros(y[key].size, dtype=y[key].dtype))
        equations.append(np.concatenate(rows))
        rhs.append(target)
    if not equations:
        return
    dtype = next(iter(y.values())).dtype
    design, targets = np.stack(equations), np.asarray(rhs)
    if dtype.kind != "c":
        design = np.vstack((design.real, design.imag))
        targets = np.concatenate((targets.real, targets.imag))
    design = design.astype(dtype, copy=False)
    targets = targets.astype(dtype, copy=False)
    delta = _pinv(design, 8 * rtol, scale=1.0) @ targets
    offset = 0
    for key, block in y.items():
        part = delta[offset : offset + block.size].reshape(block.shape)
        part[:] = project(key, part)
        y[key] = block + part
        offset += block.size
    norm = math.hypot(*(_norm(t.matrix) for t, *_ in cuts.values()))
    if not _norm(design @ delta - targets) <= 32 * rtol * norm:
        raise _ProtectionPrecisionError(
            f"DMT bond {bond} cannot resolve scalar observable constraints in the "
            "retained sectors. Increase max_bond or use observable_side='auto'."
        )


def _region_transfers(mpo, regions):
    """Charges that can cross a cut in at least one requested marginal.

    With neutral site tensors the two halves must transfer opposite
    charges. Each set of ket-minus-bra charges is closed under inversion,
    so the intersection works for either virtual orientation. A region
    consisting of an up mode and a down mode can only use the zero block
    of U(1) x U(1), even if both modes are entangled with other sites.
    """
    if isinstance(mpo, MatrixProductState):
        return (None,) * (mpo.L - 1)
    symmetry = mpo[0].data.symmetry
    zero = symmetry.combine()
    allowed = [{zero} for _ in range(mpo.L - 1)]
    local = {}

    def extend(charges, site):
        if site not in local:
            labels = _physical_index(mpo, site).chargemap
            local[site] = {
                symmetry.combine(a, symmetry.sign(b, True)) for a in labels for b in labels
            }
        return {symmetry.combine(a, b) for a in charges for b in local[site]}

    for region in _maximal_regions(regions):
        if len(region) < 2:
            continue
        suffix = [{zero}]
        for site in reversed(region[1:]):
            suffix.append(extend(suffix[-1], site))
        prefix = {zero}
        for i, site in enumerate(region[:-1]):
            prefix = extend(prefix, site)
            common = prefix & suffix[-1 - i]
            for bond in range(site, region[i + 1]):
                allowed[bond].update(common)
    return allowed


def _vectors(mpo, bond, patterns, prefixes, suffixes, *, left, allowed):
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
            if allowed is not None and sector[0] not in allowed:
                continue
            rows = block.reshape(block.shape[0], -1)
            columns[sector[0]].append(rows.conj() if left else rows)
    return columns


def _budget(target, lv, rv, density, truncation):
    """Reserve the protected border before comparing free spectra globally."""
    cut = _SchmidtCut(target.scaled, lv, rv, target=target)
    _, spectrum, _, m, lv, rv = cut.projected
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
    if truncation == "optimized":
        # Optimize the allocation as well as the individual blocks. A
        # shared pivot costs rank once. The score of another channel is a
        # singular value *after* the two protected strips have been fitted.
        from ._dmt_refine import _schur_border, _schur_free, _schur_parts

        if not (p or q):
            return p, q, 0, spectrum * target.value
        parts = _schur_parts(
            m, ql, qr, border=_schur_border(m, ql, qr), norm=float(_norm(m)), rtol=tol
        )
        if parts is not None:
            base, _, left, right, schur, _ = parts
            cost = base.shape[1] + left.shape[1] + right.shape[0]
            if cost == len(m):
                return p, q, cost, ()
            if 0 < cost < len(m):
                _, _, residual = _schur_free(m - schur, ql, qr, left, right, need_free=True)
                values = np.linalg.svd(residual, compute_uv=False)
                return p, q, cost, values[: len(m) - cost] * target.value
        # Unresolved pivots retain the conservative paper allocation.
    required = p if truncation == "paired" and density else min(p + q, len(m))
    free = len(m) - required
    if not free:
        return p, q, required, ()
    residual = _protected_residual(m, ql, qr, *trace)
    return p, q, required, np.linalg.svd(residual, compute_uv=False)[:free] * target.value


def _paired_ranks(scores, cap, eligible, symmetry, tie_tol, split_neutral=False):
    """Maximize retained squared weight over adjoint-closed sector prefixes."""
    # Each inverse pair contributes the same number of vectors on each
    # side. Keep tied subspaces intact unless a neutral split will be
    # checked in physical Hermitian coordinates below.
    spectra = defaultdict(list)
    for index, (value, sector) in enumerate(scores):
        spectra[sector].append((value, index))
    # A small but resolved last channel can lie below sqrt(eps) times
    # the leading score. Compare sums of squares in exact common binary
    # units so that adding its weight still changes the objective.
    values = [float(value) for value, _ in scores[:eligible]]
    order = spectra
    if split_neutral:
        # Independent SVDs can permute an equal score between q=0 and
        # q=+/-2. Compare roundoff ties at their own scale and process
        # the neutral sector first. Retain the original cutoff decisions.
        anchor = values[0]
        for i, value in enumerate(values):
            if anchor - value > min(tie_tol, 512 * math.ulp(anchor)):
                anchor = value
            values[i] = anchor
        order = sorted(spectra, key=lambda k: (k[0] != symmetry.combine(), k))
    ratios = [value.as_integer_ratio() for value in values]
    unit = max(den for _, den in ratios)
    weights = [(num * (unit // den)) ** 2 for num, den in ratios]
    best = {0: (0, Counter())}
    visited = set()
    for sector in order:
        if sector in visited:
            continue
        inverse = (symmetry.sign(sector[0], True),) * 2
        group = (sector,) if inverse == sector else (sector, inverse)
        visited.update(group)
        partners = [spectra.get(key, ()) for key in group]
        candidates = best.copy()
        weight = 0
        for k in range(1, min(len(v) for v in partners) + 1):
            cost = k * len(group)
            if cost > cap or any(v[k - 1][1] >= eligible for v in partners):
                break
            weight += sum(weights[v[k - 1][1]] for v in partners)
            can_split = (
                split_neutral
                and sector[0] == symmetry.combine()
                and partners[0][k - 1][0] > tie_tol
            )
            if not can_split and any(
                k < len(v) and v[k - 1][0] - v[k][0] <= tie_tol for v in partners
            ):
                continue
            for used, (score, ranks) in best.items():
                total = used + cost
                if total > cap or (total in candidates and candidates[total][0] >= score + weight):
                    continue
                updated = ranks.copy()
                updated.update({key: k for key in group})
                candidates[total] = score + weight, updated
        best = candidates
    return max(best.values(), key=lambda item: item[0])[1]


def _allocate(
    scores,
    available,
    cutoff,
    mode,
    log_scale,
    *,
    symmetry=None,
    tie_tol=0.0,
    optimize_pairs=False,
    split_neutral=False,
):
    """Compare free spectra globally, optionally keeping adjoint partners."""
    scores.sort(key=lambda item: -item[0])
    eligible = len(scores)
    if scores and cutoff:
        s = np.array([value for value, _ in scores])
        scale = float(s[0]) or 1.0
        s /= scale
        threshold = _scaled_cutoff(cutoff, mode, scale, 0, log_scale)
        if mode in {"rel", "abs"}:
            eligible = np.count_nonzero(s > threshold)
        else:
            tail = np.cumsum(s[::-1] ** (2 if mode.endswith("2") else 1))
            if mode.startswith("r"):
                threshold *= tail[-1]
            eligible = len(s) - np.searchsorted(tail, threshold, side="right")
        available = min(available, eligible)
    if symmetry is not None and 0 < available < len(scores):
        if optimize_pairs:
            return _paired_ranks(scores, available, eligible, symmetry, tie_tol, split_neutral)
        # After many gates, opposite charges can differ by more than the
        # local SVD tolerance. Require equal counts at q and -q explicitly.
        # Self-inverse charges still need the spectral gap test. Choose the
        # longest complete prefix, leaving an already fitting input intact.
        counts, unmatched = Counter(), set()
        limit = 0
        for i, (value, sector) in enumerate(scores[:available], start=1):
            charge = sector[0]
            inverse = symmetry.sign(charge, True)
            counts[charge] += 1
            if counts[charge] == counts[inverse]:
                unmatched.discard(charge)
                unmatched.discard(inverse)
            else:
                unmatched.add(charge)
            if not unmatched and value - scores[i][0] > tie_tol:
                limit = i
        available = limit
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


def _neutral_adjoint(mpo, bond):
    """Return J with adjoint(v) = J conj(v) in the neutral left isometry.

    For left basis operators L_i the entries are conj(Tr(L_i L_j)).
    Only the two virtual indices remain open. The second copy needs its
    own virtual names and the physical trace phase on the first copy.
    """
    env = None
    mirrors = {mpo.bond(i, i + 1): rand_uuid() for i in range(bond + 1)}
    for i in range(bond + 1):
        upper, lower = mpo.upper_ind(i), mpo.lower_ind(i)
        site = mpo[i]
        rename = {name: mirrors[name] for name in site.inds if name in mirrors}
        rename.update({upper: lower, lower: upper})
        env = _join(env, _physical_trace_tensor(site, (upper,)) @ site.reindex(rename))
    name = mpo.bond(bond, bond + 1)
    data = _synced(env.transpose(name, mirrors[name]).data)
    zero = data.symmetry.combine()
    return data.blocks[zero, zero].conj()


def _local_hermitian_modes(mpo, bond, basis, count):
    """Select a real span from local matrix elements in physical order.

    Using eigenvector order inside a tie makes the answer depend on the
    virtual gauge. Probe the last site, then the adjacent pair. Resolve
    imaginary (current) components before real ones within each entry.
    """
    name = mpo.bond(bond, bond + 1)
    zero = mpo[0].data.symmetry.combine()
    chosen = []
    for width in range(1, min(2, bond + 1) + 1):
        start = bond + 1 - width
        sites = tuple(range(start, bond + 1))
        panel = _panel(mpo, sites, 0, bond + 1, None, None)
        axes = [mpo.upper_ind(i) for i in sites] + [mpo.lower_ind(i) for i in reversed(sites)]
        data = _synced(panel.transpose(name, *axes).data)
        for sector, block in sorted(data.blocks.items()):
            if sector[0] != zero:
                continue
            rows = block.reshape(len(basis), -1).T
            threshold = math.sqrt(_epsilon(block)) * _norm(rows)
            for row in rows @ basis:
                for vector in (row.imag, row.real):
                    for previous in chosen:
                        vector = vector - (vector @ previous) * previous
                    size = _norm(vector)
                    if size > threshold:
                        chosen.append(vector / size)
                        if len(chosen) == count:
                            return basis @ np.stack(chosen, axis=1)
    return None


def _neutral_tie(mpo, bond, cut, count, tie_tol, log_scale):
    """Resolve a partial neutral multiplet of the connected density SVD.

    With only the two trace borders fixed, removing their shared rank-one
    pivot leaves an ordinary rank-(chi-1) approximation. Inside a tied
    singular subspace choose a projector invariant under physical adjoint.
    """
    target, a, b, _ = cut
    m = target.scaled
    col, row = m @ b, a.conj().T @ m
    tau = (a.conj().T @ col).item()
    connected = m - col @ (row / tau)
    u, s, _ = np.linalg.svd(connected, full_matrices=False)
    gap = tie_tol / target.value
    if s[count - 1] - s[count] > gap:
        return None
    start, stop = count - 1, count + 1
    while start and s[start - 1] - s[start] <= gap:
        start -= 1
    while stop < len(s) and s[stop - 1] - s[stop] <= gap:
        stop += 1
    if s[stop - 1] <= gap:
        return None
    group = u[:, start:stop]
    adjoint = _neutral_adjoint(mpo, bond)
    action = group.conj().T @ adjoint @ group.conj()
    # The +1 eigenspace of this real matrix solves action @ conj(v) = v.
    # A Hermitian basis inside the tie lets us keep any number of modes.
    real, imag = action.real, action.imag
    _, basis = np.linalg.eigh(np.block([[real, imag], [imag, -real]]))
    width = stop - start
    fixed = basis[:, -width:]
    hermitian = group @ (fixed[:width] + 1j * fixed[width:])
    modes = _local_hermitian_modes(mpo, bond, hermitian, count - start)
    rtol = max(m.shape) * _epsilon(m)
    if modes is None or not _norm(adjoint @ modes.conj() - modes) <= math.sqrt(_epsilon(m)):
        return None
    kept = np.hstack((u[:, :start], modes))
    x, r = np.linalg.qr(np.hstack((col, kept)))
    y = r @ np.vstack((row / tau, kept.conj().T @ connected))
    error, relative, backward = _constraints(x, y, m, a, b, return_normwise=True)
    trace_error = abs(((a.conj().T @ x) @ (y @ b)).item() - tau) / abs(tau)
    loss = _norm(m - x @ y)
    if not (
        backward <= 16 * rtol
        and trace_error <= 32 * math.sqrt(_epsilon(m))
        and loss <= _norm(s[count:]) + 64 * rtol * _norm(m)
    ):
        return None
    scale = log_scale + math.log(target.value)
    return (
        x,
        y * target.value,
        _rescale_norm(loss, scale),
        _rescale_norm(error, scale),
        relative,
        trace_error,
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
    gradients=(),
    retry_gap=0.0,
    neutral_basis=None,
):
    center = _synced(center)
    if not center.blocks:
        raise ValueError("Symmray DMT requires a nonempty canonical bond.")
    zero = center.symmetry.combine()
    if variant == "density" and (zero, zero) not in center.blocks:
        raise ValueError("density DMT requires a numerically resolved nonzero trace.")
    scores, cuts, ranks = [], {}, Counter()
    optimize_pairs = truncation in {"paired-optimized", "paired-stabilized"}
    paired = truncation == "paired" or optimize_pairs
    method = "optimized" if optimize_pairs else truncation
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
        pl, pr, required, free = _budget(target, lv, rv, density, method)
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
    tie_tol = 0.0
    if paired:
        # Compare in the same units even when sectors have different scales.
        scale = max(float(t.factors[1][0]) * t.value for t, *_ in cuts.values())
        tie_tol = 64 * max(center.shape) * _epsilon(center) * scale
        if retry_gap and scores:
            tie_tol = max(tie_tol, retry_gap * max(score for score, _ in scores))

    def allocate(split_neutral):
        return _allocate(
            scores,
            max_bond - required,
            cutoff,
            cutoff_mode,
            log_scale,
            symmetry=center.symmetry if paired else None,
            tie_tol=tie_tol,
            optimize_pairs=optimize_pairs,
            split_neutral=split_neutral,
        )

    # The shared trace is the entire fixed border for this construction.
    # A retry always keeps whole multiplets, even in the neutral block.
    resolve = neutral_basis is not None and p == q == required == 1 and not retry_gap
    allocation = allocate(resolve)
    resolved = None
    if resolve:
        count = allocation[zero, zero]
        spectrum = [v for v, key in scores if key == (zero, zero)]
        if 0 < count < len(spectrum) and spectrum[count - 1] - spectrum[count] <= tie_tol:
            resolved = _neutral_tie(
                neutral_basis, bond, cuts[zero, zero], count, tie_tol, log_scale
            )
            if resolved is None:
                allocation = allocate(False)
    ranks.update(allocation)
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
            truncation=method,
            max_refinement_sweeps=max_refinement_sweeps,
            _strict_basis=True,
            preservation_check=preservation_check,
            monitor_trace=density,
            log_scale=log_scale,
        )
        if density and resolved is not None:
            x, y, loss, error, relative, trace_error = resolved
            report = replace(
                report,
                discarded_weight=loss,
                constraint_error=error,
                relative_constraint_error=relative,
                trace_relative_error=trace_error,
            )
        left_blocks[sector], right_blocks[sector] = x, y
        reports.append(report)
        losses.append(report.discarded_weight)
    # Physical loss reports may underflow when an external state exponent
    # cancels the observable exponent. Decide in the unscaled center.
    if gradients and any(ranks[k] < min(t.matrix.shape) for k, (t, *_) in cuts.items()):
        rtol = max(center.shape) * _epsilon(center)
        _correct_scalars(cuts, left_blocks, right_blocks, gradients, bond=bond, rtol=rtol)
        losses.clear()
        for i, (key, x) in enumerate(left_blocks.items()):
            target, lv, rv, density = cuts[key]
            y = right_blocks[key]
            err, rel, backward = _constraints(x, y, target.matrix, lv, rv, return_normwise=True)
            if not backward <= 16 * rtol:
                raise _ProtectionPrecisionError("Scalar correction lost the protected border.")
            trace_error = None
            if density:
                a, b = lv[:, 0].conj(), rv[:, 0]
                tau = a @ target.matrix @ b
                trace_error = abs((a @ x) @ (y @ b) - tau) / abs(tau)
                if not trace_error <= 32 * math.sqrt(_epsilon(center)):
                    raise _ProtectionPrecisionError("Scalar correction lost the density trace.")
            reports[i] = replace(
                reports[i],
                constraint_error=_rescale_norm(err, log_scale),
                relative_constraint_error=rel,
                trace_relative_error=trace_error,
            )
        for key, (target, *_) in cuts.items():
            delta = target.matrix
            if key in left_blocks:
                delta = delta - left_blocks[key] @ right_blocks[key]
            losses.append(_rescale_norm(_norm(delta), log_scale))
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
            residual_rank=None if method == "optimized" or gradients else final - required,
            discarded_weight=math.hypot(*losses),
            support_discarded_weight=math.hypot(*(r.support_discarded_weight for r in reports)),
            constraint_error=max(r.constraint_error for r in reports),
            relative_constraint_error=max(r.relative_constraint_error for r in reports),
            trace_relative_error=next(
                (r.trace_relative_error for r in reports if r.trace_relative_error is not None),
                None,
            ),
            preservation_errors=tuple(e for r in reports for e in r.preservation_errors),
            truncation_method=truncation if paired or method == "optimized" else "paper",
            refinement_sweeps=max(r.refinement_sweeps for r in reports),
            protected_rank_cost=required,
            residual_rank_budget=max_bond - required,
            neutral_tie_resolved=resolved is not None,
        ),
    )


def _panel_plans(mpo, regions, selection):
    # One label is enough to enumerate supports. Each native panel already
    # includes every physical string on its retained sites.
    plans = _region_patterns(regions, mpo.L, physical_dim=1, identity_label=None)
    if selection == "smallest":
        return tuple((plan,) for plan in plans)
    dim = mpo.ind_size(mpo.upper_ind(0)) ** 2
    if any(mpo.ind_size(mpo.upper_ind(i)) ** 2 != dim for i in range(mpo.L)):
        raise ValueError("Native cover selection requires uniform physical dimensions.")
    regions = _maximal_regions(regions)
    result = []
    for i, smallest in enumerate(plans):
        crossing = tuple(r for r in regions if r[0] <= i < r[-1])
        cover = _support_cover(crossing, i, dim, 0, reverse=False, supports_only=True)
        choices = [cover]
        if selection == "rank_aware" and crossing:
            choices.append(smallest)
            choices.append(_support_cover(crossing, i, dim, 0, reverse=True, supports_only=True))
            for left in (True, False):
                sides = _maximal_regions(tuple(j for j in r if (j <= i) == left) for r in crossing)
                panel = ((),) + tuple(tuple((j, 0) for j in sites) for sites in sides)
                choices.append((panel, ((),)) if left else (((),), panel))
        result.append(tuple(dict.fromkeys(choices)))
    return tuple(result)


def _choose_split(mpo, i, center, choices, prefixes, suffixes, vectors, side, options):
    # Evaluate complete covers on the same canonical target. A failed
    # rank budget excludes that cover, never a requested region.
    best = rejected = unresolved = None
    for lplan, rplan, allowed in choices:
        left = _vectors(mpo, i, lplan, prefixes, suffixes, left=True, allowed=allowed)
        right = _vectors(mpo, i, rplan, prefixes, suffixes, left=False, allowed=allowed)
        if side != "scalar":
            _protect_observables(center, left, right, vectors, side)
        try:
            x, y, report = _split_center(
                center,
                left,
                right,
                bond=i,
                gradients=vectors if side == "scalar" else (),
                **options,
            )
        except _ProtectedBudgetError as exc:
            if rejected is None or exc.required_bond < rejected.required_bond:
                rejected = exc
            continue
        except _ProtectionPrecisionError as exc:
            unresolved = exc
            continue
        score = report.protected_rank_cost, report.discarded_weight
        if best is None or score < best[0]:
            best = score, (x, y, report)
    if best is None:
        raise unresolved or rejected
    return best[1]


def _adaptive_split(mpo, i, center, choices, prefixes, suffixes, observables, inner, options):
    """Reserve channels only for expectations changed by a trial split.

    A nearly zero projection on one endpoint can become an arbitrary
    direction after normalization. First test the actual contraction
    across *all* charges. Each retry adds a complete observable and
    rebuilds from the same uncompressed center.
    """
    center = _synced(center)
    active = {}
    gradients = {}
    threshold = 16 * _epsilon(center)
    while True:
        indices = tuple(sorted(active))
        x, y, report = _choose_split(
            mpo,
            i,
            center,
            choices,
            prefixes,
            suffixes,
            tuple(active[j] for j in indices),
            "auto",
            options,
        )
        if len(active) == len(observables) or report.input_rank == report.final_bond:
            break
        # Compare with the physical center used by _split_center. The
        # parity flip there compensates a graded contraction of X and Y.
        right = y.phase_flip(0) if y.fermionic and not x.indices[1].dual else y
        blocks = _synced(right).blocks
        residual = {
            k: m - x.blocks[k] @ blocks[k] if k in x.blocks else m for k, m in center.blocks.items()
        }
        for j, op in enumerate(observables):
            if j in active:
                continue
            if j not in gradients:
                gradients[j] = op.vectors(mpo, i, scalar_index=inner)
            g = gradients[j]
            delta = sum(np.vdot(g[k], m) for k, m in residual.items() if k in g)
            if not np.isfinite(delta):
                raise FloatingPointError("Nonfinite trial observable defect.")
            if abs(delta) > threshold:
                active[j] = op.vectors(mpo, i)
        if len(active) == len(indices):
            break
    return x, y, replace(report, active_observable_indices=indices)


def _sweep(
    mpo, regions, *, observables=(), observable_side="auto", region_selection="smallest", **options
):
    plans = _panel_plans(mpo, regions, region_selection)
    transfers = _region_transfers(mpo, regions)
    if (
        options["truncation"] == "paired-stabilized"
        and not observables
        and all(len(r) == 1 for r in regions)
        and np.dtype(mpo[0].data.dtype).kind == "c"
    ):
        options["neutral_basis"] = mpo
    mpo.right_canonize()
    suffixes, prefixes = _suffixes(mpo), [None]
    for op in observables:
        op.prepare(mpo)
    for i, choices in enumerate(plans):
        choices = tuple((a, b, transfers[i]) for a, b in choices)
        bond = mpo.bond(i, i + 1)
        a, b = mpo[i], mpo[i + 1]
        q, r = a.split(left_inds=None, right_inds=[bond], method="qr", get="tensors")
        q.reindex_({r.inds[0]: bond})
        a.modify(data=q.transpose(*a.inds).data)
        inner = r.inds[0]
        if observable_side == "adaptive":
            x, y, report = _adaptive_split(
                mpo, i, r.data, choices, prefixes, suffixes, observables, inner, options
            )
        else:
            scalar_index = inner if observable_side == "scalar" else None
            vectors = tuple(op.vectors(mpo, i, scalar_index=scalar_index) for op in observables)
            x, y, report = _choose_split(
                mpo, i, r.data, choices, prefixes, suffixes, vectors, observable_side, options
            )
        new_left = (q @ Tensor(x, inds=(bond, inner))).reindex_({inner: bond})
        new_right = (Tensor(y, inds=(inner, bond)) @ b).reindex_({inner: bond})
        a.modify(
            data=new_left.transpose(*a.inds).data, left_inds=tuple(k for k in a.inds if k != bond)
        )
        b.modify(data=new_right.transpose(*b.inds).data, left_inds=None)
        prefixes.append(_join(prefixes[-1], _trace_site(mpo, i)))
        for op in observables:
            op.prefix = _join(op.prefix, op.site(mpo, i))
        yield report


def _adjoint(mpo):
    """Physical adjoint with the original virtual orientations."""
    result = mpo.copy()
    for i in range(mpo.L):
        tensor = mpo[i]
        upper, lower = mpo.upper_ind(i), mpo.lower_ind(i)
        virtual = tuple(j for j, name in enumerate(tensor.inds) if name not in (upper, lower))
        # Conjugation reverses graded order. Reversing the orientation
        # back on a virtual contraction needs one parity sign per bond.
        data = tensor.data.conj()
        axes = list(range(data.ndim))
        a, b = map(tensor.inds.index, (upper, lower))
        axes[a], axes[b] = b, a
        data = data.transpose(tuple(axes))
        if data.fermionic:
            flips = tuple(j for j in virtual if data.indices[j].dual)
            if flips:
                data = data.phase_flip(*flips)
            data = data.phase_sync()
        sign = data.symmetry.sign
        indices = list(data.indices)
        for j in virtual:
            sizes = {sign(c, True): n for c, n in indices[j].chargemap.items()}
            indices[j] = indices[j].conj().copy_with(chargemap=sizes, subinfo=None)
        blocks = {
            tuple(sign(c, j in virtual) for j, c in enumerate(key)): block
            for key, block in data.blocks.items()
        }
        result[i].modify(data=data.copy_with(indices=tuple(indices), blocks=blocks), left_inds=None)
    return result


def _linear_combination(mpo, candidate, coefficients):
    """Direct sum with common virtual offsets for both ends of each bond.

    Quimb's general tensor direct sum pads whole axes. Here each virtual
    charge needs separate offsets, including sectors on only one side.
    """
    # A contraction can remove a charge from just one endpoint of a
    # virtual bond. Both endpoints need the same direct-sum offsets, even
    # when the other MPO still carries that charge through the whole bond.
    offsets, widths = {}, {}
    for i in range(mpo.L - 1):
        name = mpo.bond(i, i + 1)
        sizes = []
        for state in (mpo, candidate):
            a, b = state[i], state[i + 1]
            left = a.data.indices[a.inds.index(name)]
            right = b.data.indices[b.inds.index(name)]
            sizes.append(Counter(left.chargemap) | Counter(right.chargemap))
        offsets[name] = sizes[0]
        widths[name] = sizes[0] + sizes[1]
    result_mpo = mpo.copy()
    for i in range(mpo.L):
        original, result = _synced(mpo[i].data), _synced(candidate[i].data)
        physical = {mpo.upper_ind(i), mpo.lower_ind(i)}
        virtual = {axis for axis, name in enumerate(mpo[i].inds) if name not in physical}
        indices = list(original.indices)
        for axis in virtual:
            a, b = original.indices[axis], result.indices[axis]
            if a.dual != b.dual:
                raise ValueError("Symmray DMT distance requires matching virtual orientations.")
            name = mpo[i].inds[axis]
            indices[axis] = a.copy_with(chargemap=widths[name], subinfo=None)
        blocks = {}
        for which, data in enumerate((original, result)):
            for key, block in data.blocks.items():
                if key not in blocks:
                    shape = tuple(index.chargemap[q] for index, q in zip(indices, key))
                    blocks[key] = np.zeros(
                        shape, dtype=np.result_type(original.dtype, result.dtype)
                    )
                start = [0] * data.ndim
                if which:
                    for axis in virtual:
                        start[axis] = offsets[mpo[i].inds[axis]][key[axis]]
                selection = tuple(slice(pos, pos + width) for pos, width in zip(start, block.shape))
                blocks[key][selection] += coefficients[which] * block if i == 0 else block
        result_mpo[i].modify(
            data=original.copy_with(indices=tuple(indices), blocks=blocks), left_inds=None
        )
    return result_mpo


def _difference_norm(mpo, candidate):
    """Norm of a direct-sum difference without subtracting large overlaps."""
    difference = _linear_combination(mpo, candidate, (1, -1))
    difference.right_canonize()
    return math.hypot(*(_norm(block) for block in difference[0].data.blocks.values()))


def _region_errors(mpo, candidate, regions):
    if not regions:
        return 0.0, 0.0, 0.0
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


def _stabilize(mpo, candidate, regions, defect, norm, log_scale, options):
    """Project small accepted drift, then restore the cap and recheck the target."""
    eps = _epsilon(mpo[0].data)
    trace = _suffixes(mpo)[0]
    if defect <= 48 * eps * max(abs(trace), norm):
        return None
    trial = _linear_combination(candidate, _adjoint(candidate), (0.5, 0.5))
    # The average can have twice the bond dimension. No user cutoff is
    # applied a second time. Reject a lossy correction outside roundoff.
    settings = dict(options, cutoff=0.0, max_refinement_sweeps=0, preservation_check="raise")
    try:
        bonds = tuple(_sweep(trial, regions, log_scale=log_scale, **settings))
    except (_ProtectedBudgetError, _ProtectionPrecisionError, FloatingPointError):
        return None
    residual = _difference_norm(trial, _adjoint(trial))
    if not residual < defect:
        return None
    change = _difference_norm(candidate, trial)
    limit = math.sqrt(eps)
    trial_norm = math.hypot(*(_norm(block) for block in trial[-1].data.blocks.values()))
    if not (change <= limit * norm and residual <= limit * trial_norm):
        return None
    tol = 128 * mpo.L * eps
    if not abs(_suffixes(trial)[0] - trace) <= tol * abs(trace):
        return None
    if not _region_errors(mpo, trial, regions)[0] <= tol:
        return None
    for op in options["observables"]:
        a, b = op.read(mpo), op.read(trial)
        if not abs(a - b) <= tol * max(1.0, abs(a), abs(b)):
            return None
    return trial, residual, _rescale_norm(change, log_scale), bonds


def _checked_sweep(mpo, regions, errors, *, measure_errors, log_scale, **options):
    """Retry a failed adjoint check on a fresh copy of the same target."""
    policy = options["preservation_check"]
    stabilize = options["truncation"] == "paired-stabilized"
    guard = (stabilize or options["truncation"] == "paired-optimized") and policy != "off"
    limit = math.sqrt(_epsilon(mpo[0].data))
    for retry in (False, True):
        candidate = mpo.copy()
        reports = tuple(
            _sweep(
                candidate,
                regions,
                log_scale=log_scale,
                retry_gap=math.sqrt(limit) if retry else 0.0,
                **options,
            )
        )
        if isinstance(mpo, MatrixProductState) or not (measure_errors or guard):
            return candidate, reports, None, False, None, ()
        defect = _difference_norm(candidate, _adjoint(candidate))
        # The last site carries the norm after the left-isometric sweep.
        norm = math.hypot(*(_norm(block) for block in candidate[-1].data.blocks.values()))
        if not math.isfinite(defect) or not math.isfinite(norm):
            raise FloatingPointError("Nonfinite adjoint defect in Symmray DMT.")
        if guard and defect > limit * norm:
            # A small spectral gap can amplify an otherwise acceptable
            # perturbation. On a lossy cut, try whole clusters at the
            # square root of the check tolerance. The cap, constraints
            # and acceptance threshold stay unchanged.
            if not retry and any(r.final_bond < r.input_rank for r in reports):
                continue
            errors.append(
                _preservation_failure(
                    policy,
                    "adjoint",
                    f"Symmray DMT adjoint defect {defect:.3g} exceeds the Hermiticity tolerance.",
                )
            )
        correction, bonds = None, ()
        if guard and stabilize and not errors and any(r.final_bond < r.input_rank for r in reports):
            result = _stabilize(mpo, candidate, regions, defect, norm, log_scale, options)
            if result is not None:
                candidate, defect, correction, bonds = result
        return candidate, reports, _rescale_norm(defect, log_scale), retry, correction, bonds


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
    observable_side="auto",
):
    """Prepare and verify the whole sweep before touching a caller-owned MPO."""
    if mpo.cyclic or mpo.num_tensors != mpo.L:
        raise NotImplementedError("Symmray DMT requires one tensor per site on an open MPO.")
    for i in range(mpo.L):
        if not isinstance(mpo[i], Tensor):
            raise ValueError("Symmray DMT requires one tensor per site.")
        _validate_array(mpo[i].data, mpo[0].data)
        if isinstance(mpo, MatrixProductState):
            # Only the Majorana adapter supplies coefficient MPS cores.
            continue
        upper = _physical_index(mpo, i)
        lower = _physical_index(mpo, i, False)
        if upper.dual or not lower.dual or upper.chargemap != lower.chargemap:
            raise ValueError("Symmray DMT requires matching ket and dual bra charge maps.")
    _preservation_policy(preservation_check)
    observables = tuple(_Observable(mpo, op) for op in normalize_observables(protected_observables))
    regions = _normalize_regions(regions, mpo.L, allow_empty=bool(observables))
    truncation = _resolve_truncation(truncation, regions)
    _refinement_options(
        truncation,
        max_refinement_sweeps,
        region_selection,
        constraint_mode,
        constraint_weight,
        symmetric=True,
    )
    if truncation == "paired" and (
        variant != "density" or regions is None or any(len(r) > 2 for r in regions)
    ):
        raise ValueError("paired truncation requires density DMT with explicit sites or pairs.")
    if truncation in {"paired-optimized", "paired-stabilized"} and variant != "density":
        raise ValueError(f"{truncation} truncation requires density DMT.")
    if observable_side not in {"auto", "left", "right", "both", "scalar", "adaptive"}:
        raise ValueError(
            "Invalid native observable_side. Use auto, left, right, both, scalar or adaptive."
        )
    if truncation == "paired" and observables and observable_side != "scalar":
        if observable_side not in {"auto", "left"}:
            raise ValueError("Use paired-optimized for right or two-sided observable protection.")
        observable_side = "left"
    if truncation == "paired" and region_selection != "smallest":
        raise ValueError("Use paired-optimized for alternative native region selections.")
    if density_norm_guard or constraint_mode != "strict":
        raise NotImplementedError(
            "Symmray DMT requires strict region protection without density norm guards."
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
    before = _suffixes(mpo)[0] if variant == "density" else None
    if before is not None and (not np.isfinite(before) or before == 0):
        raise ValueError("density DMT requires a numerically resolved nonzero trace.")
    errors = []
    candidate, reports, adjoint_defect, retried, correction, correction_bonds = _checked_sweep(
        mpo,
        regions,
        errors,
        measure_errors=measure_errors,
        observables=observables,
        observable_side=observable_side,
        region_selection=region_selection,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        variant=variant,
        truncation=truncation,
        max_refinement_sweeps=max_refinement_sweeps,
        preservation_check=preservation_check,
        log_scale=log_scale,
    )
    observable_errors = []
    for op in observables:
        target, actual = op.read(mpo), op.read(candidate)
        defect = abs(actual - target)
        observable_errors.append(_rescale_norm(defect, log_scale + op.log_scale))
        tolerance = 128 * mpo.L * _epsilon(mpo[0].data) * max(1.0, abs(target), abs(actual))
        if preservation_check != "off" and defect > tolerance:
            errors.append(
                _preservation_failure(
                    preservation_check,
                    "observable",
                    f"Symmray DMT observable defect {defect:.3g} exceeds {tolerance:.3g}.",
                )
            )
    check_regions = check_regions and preservation_check != "off"
    if before is not None and preservation_check != "off":
        tolerance = 32 * math.sqrt(_epsilon(mpo[0].data))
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
            protected_observable_errors=tuple(observable_errors),
            adjoint_defect=adjoint_defect,
            adjoint_retry=retried,
            adjoint_correction_norm=correction,
            correction_bond_reports=correction_bonds,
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
