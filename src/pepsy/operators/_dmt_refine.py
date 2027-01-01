"""Rank-revealing completion and guarded fixed-border bond refinement."""

import math
import warnings

import autoray as ar

from ._pauli_dmt import (
    _DensityNormError, _ProtectedBudgetError, _ProtectionPrecisionError, _cat, _constraint_targets, _constraints,
    _dag, _epsilon, _float, _norm, _rank_above, _refactor, _svd,
)
from .pauli_mpo import _create_like, _zeros


class _PinvConvergenceError(FloatingPointError):
    """A native Torch solve failed during optional refinement."""


def _pinv(x, rtol, scale=0.):
    """Native truncated inverse; the threshold is numerical, not physical."""
    if 0 in x.shape:
        return _dag(x)
    if ar.infer_backend(x) == "torch":
        from torch.linalg import LinAlgError

        # Torch's structured pinv derivative is phase invariant. Expanding
        # it into singular vectors can make complex backward fail at the
        # exact null directions inherent in constrained least squares.
        try:
            return ar.do("linalg.pinv", x, rtol=rtol, atol=rtol * scale)
        except LinAlgError as exc:
            raise _PinvConvergenceError from exc
    u, s, vh, _ = _svd(x)
    rank = _rank_above(s, rtol * max(scale, _float(s[0])))
    return (_dag(vh[:rank]) / s[:rank]) @ _dag(u[:, :rank])


def _resolved_rank(spectrum, scale, rtol, *, direct=False):
    """Return a numerical rank only when its nonzero subspace is resolved."""
    if not bool(ar.do("all", ar.do("isfinite", spectrum))):
        return None
    rank = _rank_above(spectrum, rtol * scale)
    if not rank:
        return 0
    # Subtracting the pivot can leave a tiny strip with a perfectly
    # conditioned *relative* spectrum. Its singular vectors can still be
    # dominated by roundoff from the original cut in a different basis.
    reference = scale if direct else spectrum[0]
    if spectrum[rank - 1] <= math.sqrt(rtol) * reference:
        return None
    return rank


def _schur_parts(m, ql, qr, *, border, norm, rtol, direct=False):
    """Resolve the shared pivot and both protected strips before assigning free rank."""
    row, col, pivot_svd = border
    if pivot_svd is not None:
        pu, ps, pv, _ = pivot_svd
        pivot_rank = _resolved_rank(ps, norm, rtol, direct=direct)
        if pivot_rank is None or (direct and pivot_rank != len(ps)):
            return None
        u, v = pu[:, :pivot_rank], _dag(pv[:pivot_rank])
        base_l = (col @ v) / ps[:pivot_rank]
        base_r = _dag(u) @ row
        unresolved_row = row - u @ base_r
        unresolved_col = col - (col @ v) @ _dag(v)
        if pivot_rank > 1:
            # Dividing by a small pivot value amplifies mixing with the
            # other singular directions. Restore the two known projections
            # before forming the Schur product, without changing its rank.
            base_l = base_l + ql @ (u - _dag(ql) @ base_l)
            base_r = base_r + (ps[:pivot_rank, None] * pv[:pivot_rank] - base_r @ qr) @ _dag(qr)
    else:
        pivot_rank = 0
        base_l, base_r = m[:, :0], m[:0, :]
        unresolved_row, unresolved_col = row, col
    schur = base_l @ base_r
    schur_norm = _float(_norm(schur))
    if not math.isfinite(schur_norm) or schur_norm > norm / math.sqrt(rtol):
        return None

    # These two off-diagonal blocks consume rank even with a singular or
    # rectangular corner. Their spaces can absorb free-block entries.
    unresolved_col = unresolved_col - ql @ (_dag(ql) @ unresolved_col)
    unresolved_row = unresolved_row - (unresolved_row @ qr) @ _dag(qr)
    left, right = m[:, :0], m[:0, :]
    if _float(_norm(unresolved_col)) > rtol * norm:
        l, s, _, _ = _svd(unresolved_col)
        rank = _resolved_rank(s, norm, rtol, direct=direct)
        if rank is None:
            return None
        left = l[:, :rank]
    if _float(_norm(unresolved_row)) > rtol * norm:
        _, s, r, _ = _svd(unresolved_row)
        rank = _resolved_rank(s, norm, rtol, direct=direct)
        if rank is None:
            return None
        right = r[:rank]
    return base_l, base_r, left, right, schur, schur_norm


def _schur_free(remainder, ql, qr, left, right, *, need_free):
    """Remove the directions already represented by the fixed strips."""
    strip_row = _dag(left) @ remainder
    strip_col = remainder @ _dag(right) - left @ (strip_row @ _dag(right))
    free = None
    if need_free:
        free = remainder - left @ strip_row - strip_col @ right
        free = free - ql @ (_dag(ql) @ free)
        free = free - (free @ qr) @ _dag(qr)
    return strip_row, strip_col, free


def _schur_border(m, ql, qr):
    row, col = _dag(ql) @ m, m @ qr
    pivot_svd = _svd(row @ qr) if row.shape[0] and col.shape[1] else None
    return row, col, pivot_svd


def _schur_split(m, ql, qr, *, border, max_bond, cutoff, cutoff_mode, norm, rtol, reserve_rank,
                 direct=False):
    """Return a completion, protected cost and optional direct-solve error certificate."""
    parts = _schur_parts(m, ql, qr, border=border, norm=norm, rtol=rtol, direct=direct)
    if parts is None:
        return None, None, None
    base_l, base_r, left, right, schur, schur_norm = parts
    required_bond = base_l.shape[1] + left.shape[1] + right.shape[0]
    budget = max_bond - required_bond
    # Reserve capacity by rejecting an expensive border, never by reducing
    # the SVD cap for the free block. A shared pivot consumes rank only once.
    if budget < reserve_rank:
        return None, required_bond, None
    if direct and (not budget or required_bond != max(ql.shape[1], qr.shape[1])):
        return None, None, None

    strip_row, strip_col, free = _schur_free(m - schur, ql, qr, left, right, need_free=budget)
    tail = None
    if budget:
        if direct:
            # If the cutoff leaves the full residual budget in use, the
            # Schur tail bounds all feasible completions. Matching it after
            # QR also certifies that optional refinement can stop at once.
            u, s, vh, _ = _svd(free)
            # Near a tie the tail norm may be stable while the retained
            # subspace rotates. Check relative separation as well as the
            # absolute noise floor of the Schur subtraction.
            last = s[budget - 1]
            gap = last - ar.do("maximum", s[budget], cutoff * s[0])
            if not _float(gap - math.sqrt(rtol) * last) > rtol * max(norm, schur_norm):
                return None, None, None
            tail = _float(_norm(s[budget:]))
            u, s, vh = u[:, :budget], s[:budget], vh[:budget]
        else:
            u, s, vh, _ = _svd(free, max_bond=budget, cutoff=cutoff, cutoff_mode=cutoff_mode)
        u = u - ql @ (_dag(ql) @ u)
        u = u - left @ (_dag(left) @ u)
        vh = vh - (vh @ qr) @ _dag(qr)
        vh = vh - (vh @ _dag(right)) @ right
        candidate = _cat((base_l, left, strip_col, u * s), 1), _cat((base_r, strip_row, right, vh), 0)
    else:
        candidate = _cat((base_l, left, strip_col), 1), _cat((base_r, strip_row, right), 0)
    return candidate, required_bond, tail


def _border_seeds(m, ql, qr, *, border, max_bond, cutoff, cutoff_mode, norm, rtol, reserve_rank):
    """Return feasible fixed-border seeds and any proven rank rejection."""
    row, col, pivot_svd = border
    # Rank counting needs no inverse. The fixed row and column ranks
    # include their common pivot twice. Subtract it once to get the
    # minimum completion rank, using one absolute tolerance throughout.
    def rank_of(spectrum):
        if not bool(ar.do("all", ar.do("isfinite", spectrum))):
            raise FloatingPointError("Nonfinite singular values in the DMT protected border.")
        return _rank_above(spectrum, rtol * norm)

    row_rank = rank_of(_svd(row)[1]) if row.shape[0] else 0
    col_rank = rank_of(_svd(col)[1]) if col.shape[1] else 0
    pivot_rank = rank_of(pivot_svd[1]) if pivot_svd is not None else 0
    minimum = row_rank + col_rank - pivot_rank
    if minimum > max_bond - reserve_rank:
        return [], minimum

    seeds = []

    def add_seed(fixed):
        u, s, vh, _ = _svd(fixed)
        rank = rank_of(s)
        budget = max_bond - rank
        if budget < reserve_rank:
            return
        left, right = u[:, :rank] * s[:rank], vh[:rank]
        if budget:
            u, s, vh, _ = _svd(m - fixed, max_bond=budget, cutoff=cutoff, cutoff_mode=cutoff_mode)
            u = u - ql @ (_dag(ql) @ u)
            vh = vh - (vh @ qr) @ _dag(qr)
            left = _cat((left, u * s), 1)
            right = _cat((right, vh), 0)
        seeds.append(((left, right), rank))

    # In the protected bases this is [[P, B], [C, 0]]. Its SVD shares
    # the pivot without dividing by any singular value. Only roundoff
    # directions may be discarded here, regardless of the user's cutoff.
    rows = ql @ row
    outside = col - rows @ qr
    fixed = rows + outside @ _dag(qr)
    add_seed(fixed)
    if pivot_rank:
        # Even when zero fill fits, completing the resolved directions
        # can release several channels for the residual. Compare both
        # against the same target before spending any ALS sweeps.
        pu, ps, pv, _ = pivot_svd
        stable = min(pivot_rank, _rank_above(ps, math.sqrt(rtol) * ps[0]))
        if stable:
            strip = row - (row @ qr) @ _dag(qr)
            extension = ((outside @ _dag(pv[:stable])) / ps[:stable]) @ (_dag(pu[:, :stable]) @ strip)
            magnitude = _float(_norm(extension))
            if 0 < magnitude <= norm / math.sqrt(rtol) and (not seeds or magnitude > rtol * norm):
                add_seed(fixed + extension)
    # Exhausting the seeds alone cannot prove an over-budget minimum.
    return seeds, None


def refine_bond(m, lv, rv, ql, qr, paper, *, max_bond, bond, cutoff,
                cutoff_mode, absorb, max_sweeps, norm_limit=None, reserve_rank=0, direct=False):
    """Return the best validated candidate or raise if no seed is feasible.

    A resolved Schur completion solves the fixed-border problem at zero
    cutoff. Alternating updates remain available for unresolved ranks and
    can reuse rank left over by a positive cutoff.
    A direct trial returns None for a retry in Schmidt coordinates whenever
    it cannot certify the post-QR result against the unrestricted Schur tail.
    All matrix operations stay on the input backend/device.
    """
    rtol = max(m.shape) * _epsilon(m)
    norm = _float(_norm(m))
    tolerance = 8 * rtol
    best = None
    best_error = float('inf')
    strategy, completed = 'paper', 0
    norm_rejected = False
    # Every trial changes only its factors. Keep the fixed target projections
    # and their guard scales local to this solve, retaining all acceptance checks.
    constraint_targets = _constraint_targets(m, lv, rv, normwise=True)

    def accept(left, right, *, canonical=False, gauge=False):
        nonlocal best, best_error, norm_rejected
        if left.shape[1] > max_bond:
            return False
        # A nearly dependent factorization can pass the direct constraint
        # check and lose accuracy in QR. Only keep the factors we can return.
        if not canonical:
            left, right, _ = _refactor(left, right, absorb)
        _, _, defect = _constraints(left, right, m, lv, rv, return_normwise=True, _targets=constraint_targets)
        product = left @ right
        error = _float(_norm(product - m))
        limit = best_error + (8 * _epsilon(m) * norm if gauge else 0.)
        if math.isfinite(error) and defect <= tolerance and error <= limit:
            # In canonical coordinates a large traceless completion can
            # preserve the border while violating the global density bound.
            if norm_limit is not None and not _float(_norm(right if absorb == "right" else left)) <= norm_limit:
                norm_rejected = True
                return False
            best, best_error = (left, right), error
            return True
        return False

    if paper is not None:
        accept(*paper, canonical=True)

    options = dict(border=_schur_border(m, ql, qr), max_bond=max_bond, cutoff=cutoff,
                   cutoff_mode=cutoff_mode, norm=norm, rtol=rtol, reserve_rank=reserve_rank)
    method = 'schur'
    candidate, required_bond, tail = _schur_split(m, ql, qr, direct=direct, **options)
    if direct:
        if candidate is None or not accept(*candidate):
            return None
        if not abs(best_error - tail) <= tolerance * norm:
            return None
        left, right = best
        # An absolute border tolerance alone does not bound relative drift
        # when the density trace is small in the current storage metric.
        a, b = _dag(lv[:, :1]), rv[:, :1]
        target = a @ m @ b
        if not _float(_norm((a @ left) @ (right @ b) - target)) <= tolerance * _float(_norm(target)):
            return None
        # Left absorption returns Q† directly here. In the Schmidt path
        # the final basis change materializes it for NumPy export.
        if absorb == "left" and ar.infer_backend(right) == "torch":
            right = right.resolve_conj()
        return left, right, best_error, 'schur', 0, required_bond
    seeds = [] if candidate is None else [(candidate, required_bond)]
    if candidate is None and required_bond is None:
        # Unresolved Schur pivot. A valid paper seed is still only one
        # feasible allocation, and can use the entire residual budget.
        method = 'border-svd'
        seeds, required_bond = _border_seeds(m, ql, qr, **options)
    # Report the cost of the feasible seed actually used. The paper
    # construction charges both protected spaces in full. If it merely
    # passed through an already fitting support, no free rank was allocated.
    rank_cost = ql.shape[1] + qr.shape[1]
    if rank_cost > max_bond:
        rank_cost = None
    for seed, cost in seeds:
        if accept(*seed):
            strategy = method
            rank_cost = cost

    if best is None:
        if norm_rejected:
            raise _DensityNormError(bond)
        if paper is not None or seeds:
            # At least one seed fit the budget but failed validation. A
            # budget exception would silently drop a strict protection tier.
            raise _ProtectionPrecisionError(
                f"DMT bond {bond} could not preserve the in-budget border at this precision."
            )
        if required_bond is None:
            raise _ProtectionPrecisionError(
                f"DMT bond {bond} has unresolved protected rank at this precision."
            )
        raise _ProtectedBudgetError(
            bond, ql.shape[1], qr.shape[1], max_bond - reserve_rank,
            required_bond=required_bond,
        )
    if max_sweeps and (strategy != 'schur' or cutoff != 0.):
        left, right = best
        # Remove null factor channels, then seed available rank using free
        # residual rows. A zero/zero padding would trap alternating solves.
        u, s, vh, _ = _svd(left @ right)
        rank = _rank_above(s, rtol * s[0])
        rank = max(1, min(rank, max_bond))
        left, right = u[:, :rank] * s[:rank], vh[:rank]
        if rank < max_bond:
            residual = m - left @ right
            residual = residual - (residual @ qr) @ _dag(qr)
            _, _, rows, _ = _svd(residual, max_bond=min(max_bond - rank, min(m.shape)))
            rows = rows - (rows @ qr) @ _dag(qr)
            padding = _zeros((m.shape[0], rows.shape[0]), like=m)
            left = _cat((left, padding), 1)
            right = _cat((right, rows), 0)
        # Gauge changes and rank revelation must themselves pass the guard.
        accept(left, right, gauge=True)
        left, right = best
        for sweep in range(max_sweeps):
            previous_error = best_error
            pinv_failed = False
            try:
                # delta_L G=0 and Q_L^dagger delta_L=0, G=R Q_R.
                g = right @ qr
                identity = _create_like("eye", right.shape[0], m)
                null = identity - g @ _pinv(g, rtol)
                residual = m - left @ right
                residual = residual - ql @ (_dag(ql) @ residual)
                delta = residual @ _pinv(null @ right, rtol, _float(_norm(right))) @ null
                if accept(left + delta, right):
                    left, right = best
                # H delta_R=0 and delta_R Q_R=0, H=Q_L^dagger L.
                h = _dag(ql) @ left
                null = identity - _pinv(h, rtol) @ h
                residual = m - left @ right
                residual = residual - (residual @ qr) @ _dag(qr)
                delta = null @ _pinv(left @ null, rtol, _float(_norm(left))) @ residual
                if accept(left, right + delta):
                    left, right = best
                completed = sweep + 1
            except _PinvConvergenceError:
                # A failed optional solve has no candidate. Keep the seed
                # or a later split that already passed every guard.
                pinv_failed = True
                warnings.warn(
                    "Torch pseudoinverse failed during optional DMT refinement. Keeping the best accepted split.",
                    RuntimeWarning, stacklevel=2,
                )
            if previous_error - best_error > rtol * max(norm, previous_error):
                strategy = strategy.split('+')[0] + '+als'
            if pinv_failed or previous_error - best_error <= rtol * max(norm, previous_error):
                break
    left, right = best
    return left, right, best_error, strategy, completed, rank_cost
