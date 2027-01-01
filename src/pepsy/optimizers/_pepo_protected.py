"""Weighted and protected PEPO updates with independent norm and trace environments."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np

from .._internal.quimb import quimb_bp_class
from ..bp import RelayBPResult, one_norm_bp, simple_update_messages_from_gauges, two_norm_bp
from ..operators._pauli_dmt import (
    _ProtectedBudgetError,
    _ProtectionPrecisionError,
    _norm,
    _options,
    _split,
    _svd,
)
from ..operators.pauli_mpo import _truncate_rank
from ..operators.pauli_pepo import PauliPEPO, _PAULI, _fuse_pepo, _unfuse_pepo
from ..operators.pepo_trace import trace_pepo


def measure_physical(state, kind, optimize):
    """Measure the actual unweighted operator independently of frozen BP."""
    if kind == "dense" and state.Lx * state.Ly > 10:
        raise ValueError("Dense diagnostics support at most 10 qubits. Use 'trace' instead.")
    op = state.to_pepo() if isinstance(state, PauliPEPO) else state
    if kind == "trace":
        # Quimb 1.15's trace through contract_tags omits the network
        # exponent. Fold it into a private copy exactly once on both versions.
        if op.exponent:
            op = op.copy()
            op.distribute_exponent()
        return dict(trace=complex(trace_pepo(op, optimize=optimize)))
    rho = op.to_dense(optimize=optimize)
    return dict(
        trace=complex(np.trace(rho)),
        hs_norm=float(_norm(rho)),
        hermiticity_error=float(_norm(rho - rho.conj().T)),
    )


@dataclass(frozen=True)
class ProtectedOptions:
    basis: str
    environment: str
    pauli_weight: float
    bp_iterations: int
    bp_damping: float
    bp_tol: float
    protection: str | None
    truncation: str | None
    max_weighted_norm_ratio: float | None = None
    max_weighted_error_ratio: float | None = None
    bp_schedule: str = "global"
    loop_correction: str | None = None
    loop_sweeps: int = 2
    loop_max_elements: int = 2**24
    loop_radius: int = 0
    trace_environment: str | None = None
    boundary_chi: int | None = None

    @property
    def joint(self):
        return self.trace_environment in ("exact", "boundary-mps")

    def __post_init__(self):
        for name, choices in (
            ("basis", ("computational", "real-pauli")),
            ("environment", ("su", "bp")),
            ("protection", (None, "pair", "trace", "adaptive")),
            ("truncation", (None, "optimized", "protected-svd", "projected")),
            ("bp_schedule", ("global", "local")),
            ("loop_correction", (None, "plaquette", "full")),
            ("trace_environment", (None, "bp", "su", "exact", "boundary-mps")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        if self.joint and (self.protection != "pair" or self.truncation != "optimized"):
            raise ValueError(
                "Joint trace environments require protection='pair' and truncation='optimized'"
            )
        if self.trace_environment == "boundary-mps":
            x = self.boundary_chi
            if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
                raise ValueError(
                    "trace_environment='boundary-mps' requires a positive integer boundary_chi"
                )
        elif self.boundary_chi is not None:
            raise ValueError("boundary_chi requires trace_environment='boundary-mps' in SVD replay")
        if (
            isinstance(self.loop_radius, bool)
            or not isinstance(self.loop_radius, Integral)
            or self.loop_radius < 0
        ):
            raise ValueError("loop_radius must be a nonnegative integer")
        for name in ("bp_iterations", "loop_sweeps", "loop_max_elements"):
            x = getattr(self, name)
            if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("pauli_weight", "bp_damping", "bp_tol"):
            x = getattr(self, name)
            if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
                raise ValueError(f"{name} must be a finite real number")
        if not 0 < self.pauli_weight <= 1:
            raise ValueError("pauli_weight must lie in (0, 1]")
        if self.protection == "adaptive" and self.truncation != "optimized":
            raise ValueError("Adaptive protection requires truncation='optimized'")
        for name in ("max_weighted_norm_ratio", "max_weighted_error_ratio"):
            limit = getattr(self, name)
            if limit is not None and (
                isinstance(limit, bool)
                or not isinstance(limit, Real)
                or not np.isfinite(limit)
                or limit < 1
            ):
                raise ValueError(f"{name} must be finite and at least one")
        if not 0 <= self.bp_damping < 1 or not 0 < self.bp_tol < 1:
            raise ValueError("bp_damping must lie in [0, 1) and bp_tol in (0, 1)")


def _axis(data, matrix, axis):
    return np.moveaxis(np.tensordot(matrix, data, axes=(1, axis)), 0, axis)


def _transfer(gate, n, real):
    if not isinstance(gate, (np.ndarray, list, tuple)):
        raise TypeError("Protected PEPO replay expects NumPy gates")
    g = np.asarray(gate, dtype=np.complex128)
    if g.shape not in ((2**n, 2**n), (2,) * (2 * n)) or not np.isfinite(g).all():
        raise ValueError(f"Expected a finite {n}-qubit gate")
    g = g.reshape((2**n,) * 2)
    # Interleave upper/lower at each site before the change of basis.
    action = np.kron(g, g.conj())
    if n == 2:
        action = action.reshape((2,) * 8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)
    # Form the physical target before weighting. The weighted similarity
    # transform can amplify cancellation by alpha**-2 even on an identity.
    if real:
        basis = _PAULI if n == 1 else np.kron(_PAULI, _PAULI)
        action = basis.conj().T @ action @ basis
    if not np.isfinite(action).all():
        raise FloatingPointError("Nonfinite gate transfer")
    # Conjugation by any complex gate maps Hermitian matrices to Hermitian matrices.
    return action.real if real else action


class _ZeroTraceMessage(ValueError):
    """An initial contraction may vanish even at nonzero physical trace."""


def _trace_unit(v):
    # Fix the arbitrary phase before damping signed trace messages.
    pivot = v.flat[np.argmax(np.abs(v))]
    if not np.isfinite(pivot):
        raise FloatingPointError("Nonfinite identity direction in trace BP")
    if not abs(pivot):
        raise _ZeroTraceMessage("Unresolved identity direction in trace BP")
    v = v / pivot
    return v / np.linalg.norm(v)


def _local_bp(network, method, messages, changed, opts, **settings):
    """Seed Quimb's scheduler at changed sources, then verify the full residual."""
    # A D2BP expression captures its source array, shape and conjugate.
    # Rebuild the expressions after a gate, even for unchanged bond rank.
    bp = quimb_bp_class(method)(
        network, messages=messages, inplace=True, local_convergence=True, **settings
    )
    tids = [next(iter(network.tag_map[network.site_tag(site)])) for site in sorted(changed)]
    # Quimb 1.16 moved the source queue into a SweepScheduler. Older D1BP
    # exposes it directly. D2BP queues outgoing message keys instead.
    scheduler = getattr(bp, "sweeper", bp)
    if not hasattr(scheduler, "touched"):
        return None
    if method == "d2bp":
        if not callable(getattr(bp, "update_touched_from_tids", None)):
            return None
        bp.update_touched_from_tids(*tids)
    elif callable(getattr(scheduler, "touch", None)):
        scheduler.touch(tids)
    elif callable(getattr(scheduler.touched, "update", None)):
        scheduler.touched.update(tids)
    else:
        return None

    checks = 0
    total = len(messages) if method == "d2bp" else len(network.tensor_map)
    for iteration in range(1, opts.bp_iterations + 1):
        # Small changes on multiple inputs can add up at an untouched site.
        # Reserve the final sweep for an independent full residual check.
        bp.local_convergence = bool(scheduler.touched) and iteration < opts.bp_iterations
        info = bp.iterate(tol=opts.bp_tol)
        checks += info["ncheck"]
        residual = float(info["max_mdiff"])
        converged = info["ncheck"] == total and 0 <= residual < opts.bp_tol
        if converged:
            break
    return RelayBPResult(bp, converged, iteration, residual, 1), checks


class _Messages:
    """Keep dual norm and linear trace messages in the current virtual basis."""

    def __init__(self, options, weight, readout, identity):
        self.options = options
        self.weight = weight
        self.readout = readout
        self.identity = identity
        self.trace = {}
        self.norm = {}
        self.spectra = {}
        self.traced = None
        self.boundaries = {}
        self.weighted = None
        self.changed = set()
        self.converged = set()

    def _solve(self, network, kind, messages, kwargs, **settings):
        trace = kind == "trace"
        method = "d1bp" if trace else "d2bp"
        # Damping leaves part of a changed source's update pending even
        # when none of its incoming messages change. Use full sweeps there.
        local = None
        if (
            self.options.bp_schedule == "local"
            and kind in self.converged
            and not self.options.bp_damping
            and self.options.bp_iterations > 1
        ):
            local = _local_bp(network, method, messages, self.changed, self.options, **settings)
        if local is None:
            solve = one_norm_bp if trace else two_norm_bp
            result = solve(network, method=method, messages=messages, **settings, **kwargs)
            checks = result.iterations * (
                len(network.tensor_map) if trace else len(result.messages)
            )
        else:
            result, checks = local
        if result.converged:
            self.converged.add(kind)
        else:
            self.converged.discard(kind)
        return result.messages, {
            f"{kind}_iterations": result.iterations,
            f"{kind}_converged": result.converged,
            f"{kind}_residual": result.max_mdiff,
            f"{kind}_schedule": "global" if local is None else "local",
            f"{kind}_checks": checks,
        }

    def _refresh_trace(self, network, kwargs):
        # Replay owns all mutations, including changes to bond dimensions.
        if self.traced is None:
            self.traced = network.copy()
            if self.options.trace_environment == "boundary-mps":
                # The moving-boundary store addresses X/Y planes by name.
                # Canonicalize only the private trace layer, preserving tids
                # and the physical state's custom geometry and user tags.
                for i, j in network.gen_site_coos():
                    (tid,) = network.tag_map[network.site_tag(i, j)]
                    self.traced.tensor_map[tid].modify(tags=(f"X{i}", f"Y{j}", f"I{i},{j}"))
                self.traced.view_as_(
                    type(self.traced), x_tag_id="X{}", y_tag_id="Y{}", site_tag_id="I{},{}"
                )
            sites = network.gen_site_coos()
        else:
            sites = self.changed
        traced = self.traced
        for site in sites:
            tensor = network[site]
            ix = network.site_ind(site)
            traced[site].modify(
                data=np.tensordot(tensor.data, self.identity, axes=(tensor.inds.index(ix), 0)),
                inds=tuple(i for i in tensor.inds if i != ix),
                left_inds=None,
            )
        if self.options.joint:
            # A side boundary excludes the active strip. It survives changes
            # on that strip, but never changes in the planes it absorbed.
            for key in tuple(self.boundaries):
                axis, cut, side = key
                if any((site[axis] - cut) * side > 0 for site in self.changed):
                    del self.boundaries[key]
            return {}
        if self.options.trace_environment == "su":
            self.trace = simple_update_messages_from_gauges(traced, self.spectra)
            return {}
        for ix, tids in traced.ind_map.items():
            for tid in tids:
                if (ix, tid) not in self.trace:
                    d = traced.ind_size(ix)
                    self.trace[ix, tid] = np.ones(d, dtype=traced.dtype) / np.sqrt(d)

        restarted = False
        try:
            self.trace, info = self._solve(
                traced, "trace", self.trace, kwargs, normalize=_trace_unit
            )
        except _ZeroTraceMessage:
            # A signed virtual gauge can annihilate a uniform start. Retry once
            # with distinct deterministic directions, retaining all trace checks.
            restarted = True
            self.converged.discard("trace")
            rng = np.random.default_rng(0)
            seeds = {
                key: _trace_unit(rng.random(m.shape).astype(m.dtype))
                for key, m in self.trace.items()
            }
            self.trace, info = self._solve(traced, "trace", seeds, kwargs, normalize=_trace_unit)
        return dict(trace_restarted=restarted, **info)

    def refresh(self, network):
        opts = self.options
        kwargs = dict(
            max_iterations=opts.bp_iterations,
            tol=opts.bp_tol,
            damping=opts.bp_damping,
            diis=False,
            local_convergence=False,
        )
        info = self._refresh_trace(network, kwargs) if opts.protection else {}
        if opts.environment == "bp" or opts.loop_correction:
            if self.weighted is None:
                self.weighted = network.copy()
                sites = network.gen_site_coos()
            else:
                sites = self.changed
            for site in sites:
                tensor = network[site]
                data = tensor.data
                if self.weight is not None:
                    data = _axis(data, self.weight, tensor.inds.index(network.site_ind(site)))
                # The norm message contains two copies of this tensor and
                # is itself squared during normalization. Scalar rescaling
                # cancels from the message and avoids fourth-power overflow.
                scale = np.max(np.abs(data))
                if scale and (scale < 1e-70 or scale > 1e70):
                    data = data / scale
                self.weighted[site].modify(data=data, left_inds=None)
        if opts.environment == "bp":
            self.norm, details = self._solve(
                self.weighted, "norm", self.norm, kwargs, optimize="greedy", normalize="L2"
            )
            info.update(details)
        self.changed.clear()
        if not all(
            np.isfinite(m).all() for group in (self.trace, self.norm) for m in group.values()
        ):
            raise FloatingPointError("Nonfinite BP messages")
        return info

    def metric(self, ix, tid, size):
        if self.options.environment == "su":
            # The physical cores already contain half the bond spectrum.
            s = self.spectra.get(ix, np.ones(size))
            return np.diag(np.sqrt(s)), np.diag(1 / np.sqrt(s))
        h = self.norm[ix, tid]
        values, u = np.linalg.eigh((h + h.conj().T) / 2)
        if values[-1] <= 0 or values[0] < -1e-10 * values[-1]:
            raise ValueError("Invalid BP norm metric")
        # A gauge must remain invertible, including on unused virtual channels.
        s = np.sqrt(np.maximum(values, 1e-12 * values[-1]))
        return (u * s) @ u.conj().T, (u / s) @ u.conj().T

    def reset_bond(self, bond, s, tids, outgoing):
        if not s[0]:
            s = np.ones_like(s)
        self.spectra[bond] = np.maximum(s / s[0], 1e-12)
        # The bond now has a new singular basis even when the rank is unchanged.
        # Each message key identifies its destination, not its source.
        for i, tid in enumerate(reversed(tids)):
            if outgoing is not None:
                self.trace[bond, tid] = _trace_unit(outgoing[i])
            if self.options.environment == "bp":
                self.norm[bond, tid] = np.diag(s / _norm(s))


def _side(network, site, bond, messages):
    tensor = network[site]
    (tid,) = network.tag_map[network.site_tag(site)]
    physical = network.site_ind(site)
    exterior = tuple(i for i in tensor.inds if i not in (physical, bond))
    order = (*exterior, physical, bond)
    data = tensor.transpose(*order).data
    inverses = []
    for axis, ix in enumerate(exterior):
        weight, inverse = messages.metric(ix, tid, data.shape[axis])
        data = _axis(data, weight, axis)
        inverses.append(inverse)
    # Leave the physical and active legs in R. The gate then sees no outer bonds.
    d = data.shape[-1]
    q, r = np.linalg.qr(data.reshape(-1, 4 * d), mode="reduced")
    q = q.reshape(*data.shape[:-2], -1)
    for axis, inverse in enumerate(inverses):
        q = _axis(q, inverse, axis)
    # Evaluate trace maps on the *undressed* isometries. In complex coordinates
    # the single-layer contraction is linear, with no conjugation.
    panel = None
    if messages.options.protection and not messages.options.joint:
        vector = q
        for ix in exterior:
            vector = np.tensordot(messages.trace[ix, tid], vector, axes=(0, 0))
        panel = np.kron(vector[None, :], messages.readout)

    def install(factor):
        updated = np.tensordot(q, factor.reshape(r.shape[0], 4, -1), axes=(-1, 0))
        if not np.isfinite(updated).all():
            raise FloatingPointError("Nonfinite PEPO split")
        tensor.modify(
            data=updated.transpose(tuple(order.index(i) for i in tensor.inds)), left_inds=None
        )

    return r.reshape(-1, 4, d), panel, install, tid, (q, exterior, physical)


class _ProjectedBudgetError(ValueError):
    """The range of the right border does not fit the bond."""


class _FrozenPrecisionError(ValueError):
    """A finite candidate lost accuracy in a selected constraint."""


def _projected(matrix, right, cap, cutoff, cutoff_mode):
    # Keeping range(M R^T) fixes all selected pair coefficients. Only the
    # orthogonal complement competes for the remaining singular directions.
    u, s, _ = np.linalg.svd(matrix @ right.T, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * max(matrix.shape) * np.finfo(float).eps))
    if rank > cap:
        raise _ProjectedBudgetError(f"projected protection needs {rank} directions at chi={cap}")
    q = u[:, :rank]
    base = q @ (q.conj().T @ matrix)
    if rank == cap:
        return base, rank
    u, s, v, _ = _svd(matrix - base, max_bond=cap - rank, cutoff=cutoff, cutoff_mode=cutoff_mode)
    residual = (u * s) @ v
    return base + residual - q @ (q.conj().T @ residual), rank


def _compress(matrix, left, right, opts, cap, cutoff, cutoff_mode, step, *, exact_only):
    # Compare all candidates in the same frozen gauge, before installing
    # either site. Reuse the target SVD for the reference and final fallback.
    svd = np.linalg.svd(matrix, full_matrices=False)
    s = svd[1]
    eps = max(matrix.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(s > eps * s[0]))
    args = matrix, left, right, cap, cutoff, cutoff_mode, step, exact_only, svd, rank
    if opts.protection != "adaptive":
        return _candidate(opts, *args)
    if rank <= cap or exact_only:
        # No lossy fallback for an ill-conditioned physical weight.
        result = _candidate(opts, *args)
        result[-1].update(
            effective_protection="pair",
            rejections=(),
            weighted_svd_error=None,
            pair_residual=result[-1]["protected_residual"],
            pivot_rcond=None,
        )
        return result

    keep = _truncate_rank(s, cutoff=cutoff, cutoff_mode=cutoff_mode, max_bond=cap)
    reference = float(_norm(s[keep:]) / _norm(s))
    rejected = []
    for label, protection, method in (
        ("pair", "pair", "optimized"),
        ("projected-pair", "pair", "projected"),
        ("trace", "trace", "optimized"),
        ("none", None, None),
    ):
        # A tiny pivot can amplify the free block by orders of magnitude
        # when chi leaves no spare direction. Test the actual reconstruction
        # to avoid changing required coefficients during regularization.
        trial = replace(
            opts,
            protection=protection,
            truncation=method,
            max_weighted_norm_ratio=None,
            max_weighted_error_ratio=None,
        )
        try:
            a, b, singular, report = _candidate(trial, *args)
        except (_ProtectedBudgetError, _ProjectedBudgetError):
            rejected.append((label, "rank"))
            continue
        except (_ProtectionPrecisionError, _FrozenPrecisionError):
            rejected.append((label, "precision"))
            continue
        if report["weighted_norm_ratio"] > opts.max_weighted_norm_ratio * (1 + 8 * eps):
            rejected.append((label, "norm"))
            continue
        if report["weighted_pair_error"] > opts.max_weighted_error_ratio * reference + 8 * eps:
            rejected.append((label, "error"))
            continue
        full = left @ matrix @ right.T
        defect = left @ (a @ b.T - matrix) @ right.T
        # The trace has been checked. Remove the inverse Pauli weights
        # from the orthogonal rows before measuring pivot conditioning.
        pivot = full / np.linalg.norm(left, axis=1)[:, None] / np.linalg.norm(right, axis=1)
        values = np.linalg.svd(pivot, compute_uv=False)
        report.update(
            effective_protection=label,
            rejections=tuple(rejected),
            weighted_svd_error=reference,
            pivot_rcond=float(values[-1] / values[0]),
            pair_residual=float(_norm(defect) / _norm(full)),
        )
        if protection is None:
            report.update(
                protected_residual=None,
                border_residual=None,
                trace_error=float(abs(defect[0, 0] / full[0, 0])),
            )
        return a, b, singular, report
    raise FloatingPointError(f"No stable adaptive PEPO split at step {step}")


def _candidate(opts, matrix, left, right, cap, cutoff, cutoff_mode, step, exact_only, svd, rank):
    if opts.protection == "trace":
        left, right = left[:1], right[:1]
    u, s, vh = svd
    if not s[0] and opts.protection:
        raise ValueError("Zero PEPO target has no resolved trace")
    keep = min(cap, max(1, rank))
    solver = "unweighted-exact" if exact_only else "exact"
    cost = budget = None
    if opts.protection:
        target = left @ matrix @ right.T
        if abs(target[0, 0]) <= 32 * np.finfo(float).eps * s[0] * _norm(left[0]) * _norm(right[0]):
            raise ValueError("Unresolved trace in frozen PEPO environment")
    else:
        # Ordinary SVD has no protected rows and hence needs no trace solve.
        keep = _truncate_rank(s, cutoff=cutoff, cutoff_mode=cutoff_mode, max_bond=keep)
        cost, budget = 0, cap
        if rank > keep:
            solver = "svd"
    if exact_only and rank > keep:
        raise ValueError(
            "pauli_weight is too small for reliable truncation. "
            "Increase pauli_weight or use a lossless bond cap and cutoff."
        )
    if opts.protection and rank > cap:
        if opts.truncation == "projected":
            compressed, cost = _projected(matrix, right, cap, cutoff, cutoff_mode)
            budget = cap - cost
            solver = "projected"
        else:
            a, b, split = _split(
                matrix,
                left.conj().T,
                right.T,
                max_bond=cap,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                variant="density",
                absorb="right",
                bond=step,
                diagnostics=False,
                truncation="optimized" if opts.truncation == "optimized" else "paper",
            )
            solver = split.truncation_method
            cost, budget = split.protected_rank_cost, split.residual_rank_budget
            compressed = a @ b
        u, s, vh = np.linalg.svd(compressed, full_matrices=False)
        keep = min(cap, int(np.count_nonzero(s > max(matrix.shape) * np.finfo(float).eps * s[0])))
    s = s[:keep]
    a, b = u[:, :keep] * np.sqrt(s), np.sqrt(s)[:, None] * vh[:keep]
    delta = a @ b - matrix
    norm = _norm(matrix)
    report = dict(
        target_rank=rank,
        kept_rank=keep,
        solver=solver,
        protected_rank_cost=cost,
        residual_rank_budget=budget,
        weighted_pair_error=float(_norm(delta) / norm) if norm else 0.0,
        weighted_norm_ratio=float(_norm(s) / norm) if norm else None,
    )
    if opts.protection:
        # A tight fixed-border completion can have much larger norm than
        # its target despite tiny constraint residuals. Never relax the
        # user's constraints or silently renormalize that completion.
        limit = opts.max_weighted_norm_ratio
        ratio = report["weighted_norm_ratio"]
        if not np.isfinite(ratio) or (
            limit is not None and ratio > limit * (1 + max(matrix.shape) * np.finfo(float).eps * 8)
        ):
            raise FloatingPointError(
                f"Protected PEPO step {step} has weighted norm ratio {ratio:.8g} "
                f"(max_weighted_norm_ratio={limit}). Increase chi or try weighted-svd."
            )
        report.update(
            _frozen_errors(matrix, delta, left, right, target, opts.truncation == "projected")
        )
    return a, b.T, s, report


def _frozen_errors(matrix, delta, left, right, target, projected):
    defect = left @ delta @ right.T
    error = _norm(defect) / _norm(target)
    trace = abs(defect[0, 0] / target[0, 0])
    border = _norm(delta @ right.T) / _norm(matrix @ right.T)
    if not projected:
        border = max(border, _norm(left @ delta) / _norm(left @ matrix))
    if not np.isfinite([error, trace, border]).all() or max(error, trace, border) > 1e-9:
        raise _FrozenPrecisionError("Protected PEPO split lost frozen trace or density precision")
    return dict(
        protected_residual=float(error), border_residual=float(border), trace_error=float(trace)
    )


def _balance_extreme_gauges(network):
    # Reciprocal scales on the two ends can hide a physical channel below
    # the local SVD floor. Leave well-scaled initial SU gauges untouched.
    for ix in network.inner_inds():
        a, b = (network.tensor_map[tid] for tid in network.ind_map[ix])
        scales = []
        for t in (a, b):
            axis = t.inds.index(ix)
            data = np.moveaxis(t.data, axis, 0)
            scales.append(np.max(np.abs(data.reshape(data.shape[0], -1)), axis=1))
        x, y = scales
        live = (x > 0) & (y > 0)
        if not live.any():
            continue
        log_ratio = np.log2(y[live]) - np.log2(x[live])
        # A spread larger than 1/sqrt(eps) can cross the rank floor
        # when two exterior channels enter the same pair contraction.
        if np.ptp(log_ratio) < -0.5 * np.log2(np.finfo(float).eps):
            continue
        # Exact powers of two avoid changing mantissas when rebalancing.
        shifts = np.zeros(x.shape, dtype=int)
        shifts[live] = np.rint(log_ratio / 2).astype(int)
        for t, sign in ((a, 1), (b, -1)):
            axis = t.inds.index(ix)
            shape = [1] * t.ndim
            shape[axis] = len(x)
            exponents = (sign * shifts).reshape(shape)
            data = np.ldexp(t.data.real, exponents)
            if np.iscomplexobj(t.data):
                data = data + 1j * np.ldexp(t.data.imag, exponents)
            t.modify(data=data, left_inds=None)


def copy_su_gauges(network, gauges):
    """Validate optional spectra in the current, already dressed virtual basis."""
    if not isinstance(gauges, Mapping):
        raise TypeError("su_gauges must map virtual bond names to real vectors")
    spectra = {}
    for ix, values in gauges.items():
        if ix not in network.ind_map or len(network.ind_map[ix]) != 2:
            raise ValueError(f"Unknown virtual bond in su_gauges: {ix!r}")
        v = np.asarray(values)
        if v.dtype.kind not in "fiu" or v.shape != (network.ind_size(ix),):
            raise ValueError(f"Expected a real su_gauges vector matching bond {ix!r}")
        v = v.astype(np.float64)
        if not np.all(np.isfinite(v)) or np.any(v < 0) or not v.max():
            raise ValueError("su_gauges must be finite, nonnegative and nonzero")
        spectra[ix] = np.maximum(v / v.max(), 1e-12)
    return spectra


def replay(state, entries, opts, chi, cutoff, cutoff_mode, gauges=None):
    """Return a new state of the input type. No partial update escapes on failure."""
    chi, cutoff, cutoff_mode, _ = _options(chi, cutoff, cutoff_mode, "density", "float64")
    real = opts.basis == "real-pauli"
    native = isinstance(state, PauliPEPO)
    if native:
        output = state.copy()
        network = output.network
    else:
        network, orders = _fuse_pepo(state, pauli=real)

    if any(len(sites) == 2 for _, sites in entries):
        _balance_extreme_gauges(network)
    # The two-site inverse has condition number alpha**-2. When even
    # roundoff can exceed the frozen accuracy, allow only exact updates
    # in physical coordinates. Never substitute an unweighted lossy SVD.
    exact_only = opts.pauli_weight < np.sqrt(np.finfo(float).eps / 1e-9)
    alpha = 1.0 if exact_only else float(opts.pauli_weight)
    basis = np.eye(4) if real else _PAULI
    weight = None
    readout = basis.conj().T
    if alpha != 1:
        scale = np.array([1.0, alpha, alpha, alpha])
        # Use complex Pauli coordinates for the metric on matrix units.
        # Never project the imaginary part of a computational-basis core.
        weight = scale[:, None] * basis.conj().T
        inverse = basis / scale
        readout = np.diag(1 / scale)
    messages = _Messages(opts, weight, readout, basis.conj().T[0])
    if gauges is not None:
        messages.spectra = copy_su_gauges(network, gauges)
    records = []
    for step, (gate, sites) in enumerate(entries):
        action = _transfer(gate, len(sites), real)
        if len(sites) == 1:
            network[sites[0]].gate_(action, network.site_ind(sites[0]))
            messages.changed.update(sites)
            continue
        info = messages.refresh(network)
        bond = network.bond(*sites)
        rl, left, set_left, tid_l, ql = _side(network, sites[0], bond, messages)
        rr, right, set_right, tid_r, qr = _side(network, sites[1], bond, messages)
        target = np.einsum("iab,jcb,pqac->ipjq", rl, rr, action.reshape((4,) * 4), optimize=True)
        weighted = target if weight is None else _axis(_axis(target, weight, 1), weight, 3)
        matrix = weighted.reshape(4 * len(rl), 4 * len(rr))
        outer = {tid_l: ql, tid_r: qr}
        joint = None
        if opts.joint:
            from ._pepo_joint import joint_split

            a, b, s, report, joint = joint_split(
                messages, sites, outer, matrix, chi, cutoff, cutoff_mode, exact_only
            )
        else:
            a, b, s, report = _compress(
                matrix, left, right, opts, chi, cutoff, cutoff_mode, step, exact_only=exact_only
            )
        if opts.loop_correction:
            from ._pepo_plaquette import refine

            a, b, s = refine(messages, sites, outer, matrix, left, right, a, b, s, report, joint)
        outgoing = (left[0] @ a, right[0] @ b) if opts.trace_environment == "bp" else None
        if weight is not None:
            a = _axis(a.reshape(len(rl), 4, -1), inverse, 1).reshape(a.shape)
            b = _axis(b.reshape(len(rr), 4, -1), inverse, 1).reshape(b.shape)
        raw = target.reshape(matrix.shape)
        error = float(_norm(a @ b.T - raw) / (_norm(raw) or 1.0))
        if not np.isfinite(error) or (
            report["kept_rank"] == report["target_rank"] and error > 1e-9
        ):
            raise FloatingPointError(
                "Unstable unweighted PEPO reconstruction. Increase pauli_weight."
            )
        report.update(unweighted_pair_error=error, metric_weight=alpha)
        set_left(a)
        set_right(b)
        messages.changed.update(sites)
        messages.reset_bond(bond, s, (tid_l, tid_r), outgoing)
        records.append(
            dict(
                step=step,
                sites=sites,
                environment=opts.environment,
                basis=opts.basis,
                pauli_weight=opts.pauli_weight,
                protection=opts.protection,
                trace_environment=opts.trace_environment,
                truncation=opts.truncation,
                **info,
                **report,
            )
        )
    if not all(np.isfinite(t.data).all() for t in network):
        raise FloatingPointError("Nonfinite PEPO after replay")
    if not native:
        output = _unfuse_pepo(network, state.lower_ind_id, orders, pauli=real)
    return output, records, messages.spectra
