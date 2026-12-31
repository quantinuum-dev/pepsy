"""Local open-chain operator TEBD with protected Pauli-MPO truncation."""

from __future__ import annotations

from functools import wraps
from numbers import Integral, Real

import autoray as ar
import numpy as np

from ..operators._pauli_dmt import (
    _PauliDMTWorkspace,
    _dag,
    _epsilon,
    _gate_transfer,
    _gate_transfer_mpo,
)
from ..operators._pauli_dmt_sampling import PauliDMTSummary, initial_trace
from ..operators.pauli_mpo import (
    PauliMPO,
    _array_like,
    _complexify,
    _copy_array,
    _core_bond_dimensions,
    _host_array,
    _normalize_where,
)

__all__ = ["PauliDMT"]


def _tracks_canonical_info(method):
    @wraps(method)
    def updated(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            # A failing split may still have completed exact gauge moves.
            # The owned workspace remains the source of truth on both exits.
            self.info_c.clear()
            self.info_c["cur_orthog"] = (self._workspace.center,) * 2
    return updated


class PauliDMT:
    """DMT evolution of a Pauli MPO with 1D or physical-region protection.

    ``variant='density'`` with ``mode='conjugate'`` evolves a density matrix.
    ``variant='operator'`` with ``mode='heisenberg'`` evolves an observable,
    including traceless infinite-temperature perturbations. Input is copied;
    :attr:`state` returns an independent snapshot. Reports cover the latest
    gate or final timestep; no unbounded trajectory history is retained.
    ``info_c['cur_orthog']`` mirrors the owned workspace center in a stable
    dictionary, including partial failures. State snapshots own separate
    canonical metadata, using the same convention as ``MpoOptimizer``.

    Storage and gate positions always refer to an open 1D MPO. ``regions``
    can protect physical 2D neighborhoods after mapping them to MPO positions;
    it does not change the gate schedule or interpret lattice coordinates.
    ``apply_gate`` accepts dense one- and two-qubit gates in operand order.
    Optional ``gates`` accepts the matrix and named gate subset of the
    MPS stream. Use ``run(steps=k)`` to repeat it in the supplied order.
    ``compile_gate`` prepares a reusable map for ``apply_transfer_mpo``. An
    adjacent gate caps only its updated bond; compress an oversized input
    before constructing the driver if all bonds must obey ``max_bond``. An
    evolution call commits successful gates as it proceeds, so after a
    numerical exception the state can contain a completed partial timestep.
    ``trace_guard='auto'`` monitors per-gate relative trace defects for
    density inputs and operator inputs whose trace appears resolved.
    ``trace_guard=True`` forces it and ``False`` disables it; inspect
    :attr:`trace_guard_active` for the resolved choice. This guard does not
    certify all local marginals; monitor observables and convergence.
    ``preservation_check='raise'`` is the default verification policy.
    ``'warn'`` continues after finite violations and records them in
    ``report.preservation_errors``. ``'off'`` skips outer preservation
    verification, including the trace guard, while keeping the protected
    construction. Invalid numerical inputs and insufficient budgets still
    raise. Reports cover the latest operation; collect them in the gate loop.
    ``cutoff='auto'`` uses Pepsy's dtype-aware cutoff. In paper mode,
    ``cutoff_mode`` follows Quimb and applies to the unprotected residual;
    optimized refinement can reuse rank after its SVD seeds.
    ``regions`` replaces contiguous three-site protection with complete
    reduced-operator constraints on the given MPO-site sequences. Geometry-
    selected splits check those regions before committing each update when
    ``check_regions=True``. The default ``False`` retains bond/trace checks
    without full-region scans; explicit ``True`` also checks default triples.
    ``constraint_mode='relaxed'`` permits local-density
    changes when the protected construction cannot meet the bond cap.
    ``truncation=None`` selects optimized fixed-border refinement with
    explicit regions and protected SVD for default chain triples.
    ``max_refinement_sweeps`` bounds alternating updates (zero for SVD seeds
    only). ``region_selection='min_cover'`` shares physical strings across
    overlapping regions.

    ``protected_observables`` snapshots ordinary or Pauli MPO measurements.
    Their expectations are protected against compression of each current
    post-gate target. ``observable_side`` selects auto/left/right/both endpoint
    subspaces or ``'scalar'`` to correct the retained center directly.
    Unresolved scalar constraints raise. Exact observables require strict mode.
    With nonempty observables, ``regions=()``
    selects observable/trace-only protection. Use ``set_protected_observables``
    to replace the snapshot without discarding canonical state.

    Set ``measure_errors=True`` to report the peak and RMS RDM
    Frobenius errors and the global Hilbert–Schmidt distance to the current
    pre-truncation target. Measurements cover each bond and the complete
    transfer interval. They are independent of the preservation policy.

    With ``track_overlap=True``, each accepted split records its squared
    normalized Hilbert-Schmidt overlap and global Frobenius error using
    only the canonical center. The running product and sum include every
    split since construction. The product is a compression diagnostic.
    It does not measure final-state fidelity or require positive operators.
    Use ordinary, unweighted Pauli coefficients for physical metrics.

    Set ``rdm_check_every`` to sample selected ``diagnostic_regions`` after
    that many successful gates. Samples include physical purity, RDM errors
    and minimum eigenvalues. The overlap and ``measure_errors`` fields
    use the storage metric. ``pauli_weight`` describes preweighted input
    coefficients and transfer MPOs. Native unitary gates are transformed
    automatically. ``physical_state`` returns an unweighted snapshot.
    The read-only ``summary`` accumulates extrema and counts across
    successful gates. ``positivity_tol`` only labels sampled RDM eigenvalues
    below minus the tolerance and purity above one plus the tolerance.
    The default is max(1e-9, 64 times the working precision epsilon).
    Positivity loss does not trigger a projection, retry or rejection.
    Under strict constraints, ``region_tiers`` adds optional region groups
    to mandatory ``regions`` in decreasing order of priority.
    ``tier_string_limit`` skips optional groups whose planned left and
    right string count exceeds the limit at the active cut.
    ``tier_reserve_fraction`` reserves a fraction of ``max_bond`` for
    residual correlations when choosing among optional tiers. The default
    is zero. Mandatory protection takes priority over the requested reserve.
    """

    def __init__(self, operator, gates=None, *, max_bond, cutoff=0.0, cutoff_mode="rel", variant="density",
                 mode="conjugate", diagnostics=False, trace_guard="auto", regions=None,
                 truncation=None, max_refinement_sweeps=8, region_selection="smallest",
                 constraint_mode="strict", constraint_weight=100., check_regions=False,
                 preservation_check="raise", measure_errors=False, protected_observables=(), observable_side="auto",
                 track_overlap=False, rdm_check_every=None, diagnostic_regions=None,
                 pauli_weight=1., region_tiers=(), tier_string_limit=None, tier_reserve_fraction=0.,
                 positivity_tol=None):
        if not isinstance(operator, PauliMPO):
            raise TypeError("operator must be a PauliMPO.")
        if mode not in {"conjugate", "heisenberg"}:
            raise ValueError("mode must be 'conjugate' or 'heisenberg'.")
        if positivity_tol is not None and (isinstance(positivity_tol, bool)
                or not isinstance(positivity_tol, Real) or not np.isfinite(float(positivity_tol)) or positivity_tol < 0):
            raise ValueError("positivity_tol must be finite and nonnegative.")
        self.mode = mode
        self.time = 0.0
        self._workspace = _PauliDMTWorkspace(
            operator, max_bond=max_bond, cutoff=cutoff, cutoff_mode=cutoff_mode, variant=variant,
            diagnostics=diagnostics, trace_guard=trace_guard, regions=regions,
            truncation=truncation, max_refinement_sweeps=max_refinement_sweeps,
            region_selection=region_selection,
            constraint_mode=constraint_mode, constraint_weight=constraint_weight,
            check_regions=check_regions, preservation_check=preservation_check,
            measure_errors=measure_errors, protected_observables=protected_observables, observable_side=observable_side,
            track_overlap=track_overlap, rdm_check_every=rdm_check_every,
            diagnostic_regions=diagnostic_regions, pauli_weight=pauli_weight, region_tiers=region_tiers,
            tier_string_limit=tier_string_limit, tier_reserve_fraction=tier_reserve_fraction,
        )
        self.info_c = {"cur_orthog": (self._workspace.center,) * 2}
        workspace = self._workspace
        if positivity_tol is None:
            positivity_tol = max(1e-9, 64 * _epsilon(workspace.cores[0]))
        self._summary = PauliDMTSummary(
            float(positivity_tol), workspace.pauli_weight,
            initial_trace=initial_trace(workspace.cores, workspace.scale_exponent) if rdm_check_every else None,
            hs_error_sum=0. if track_overlap else None, hs_overlap_product=1. if track_overlap else None,
        )
        self._daoe_reports = []
        self.set_gates(gates)

    @property
    def summary(self):
        """Lifetime split and sample diagnostics, including previous timesteps."""
        return self._summary

    @property
    def state(self):
        """An independent PauliMPO snapshot, retaining backend and gradients."""
        state = PauliMPO.from_pauli_cores(self._workspace.snapshot_cores(),
                                          copy=not self._workspace.scale_exponent)
        state.compression_report = self.report
        # Spreading an external exponent across the snapshot changes
        # its isometries. The live workspace remains canonical.
        if not self._workspace.scale_exponent:
            state._record_canonical_center(self._workspace.center)
        return state

    @property
    def report(self):
        """Latest gate or final timestep, plus cumulative split metrics if enabled."""
        return self._workspace.report(summary=self.summary)

    @property
    def physical_state(self):
        """Independent unweighted snapshot. Unweighting changes the canonical gauge."""
        alpha = self._workspace.pauli_weight
        if alpha == 1.:
            return self.state
        cores = self._workspace.snapshot_cores()
        # A diagonal rescaling changes the isometries. Build fresh physical
        # cores so the stored center certificate stays with the live state.
        weights = _array_like(np.array([1., alpha, alpha, alpha]), cores[0])
        return PauliMPO.from_pauli_cores([a / weights for a in cores], copy=False)

    def _transfer(self, gate, *, reverse=False):
        transfer = _gate_transfer(gate, self._workspace.cores[0], self.mode, reverse=reverse)
        alpha = self._workspace.pauli_weight
        if alpha == 1.:
            return transfer
        # For stored coefficients S c, the map is S T S^{-1}. Rows of T
        # are output strings, columns are inputs. Explicit transfer MPOs
        # bypass this conversion because callers supply them in storage units.
        weights = np.kron([1., alpha, alpha, alpha], [1., alpha, alpha, alpha])
        return transfer * _array_like(weights[:, None] / weights[None, :], transfer)

    @property
    def trace_guard_active(self):
        """Whether gated updates monitor relative trace defects."""
        return self._workspace.monitor_trace

    def _begin(self):
        self._workspace.original_bonds = _core_bond_dimensions(self._workspace.cores)
        self._workspace.reports.clear()
        self._workspace.update_errors.clear()
        self._workspace.relative_density_error = None
        self._workspace.window_errors = None
        self._workspace.window_sample = None
        self._workspace.observable_errors = None

    @_tracks_canonical_info
    def set_protected_observables(self, observables, *, observable_side="auto"):
        """Snapshot a replacement exact-observable inventory without changing state.

        Inputs use current MPO storage order. Failure retains the previous
        inventory and state; numerical maps refresh on subsequent splits.
        """
        candidate = self._workspace.copy()
        candidate.set_protected_observables(observables, side=observable_side)
        self._workspace = candidate
        return self

    @property
    def gate_stream(self):
        """Independent matrix/support pairs in replay order."""
        return tuple((_copy_array(gate), where) for gate, where, _ in self._queue)

    def _prepare_queue(self, gates):
        if gates is None:
            return ()
        from .mps._streams import _prepare_gate_stream

        plan = _prepare_gate_stream(gates, backend_sample=self._workspace.cores[0])
        queue, snapshots, actions = [], {}, {}
        for index, (entry, kind) in enumerate(zip(plan.entries, plan.event_types)):
            if (kind != "gate" or not isinstance(entry, (tuple, list)) or len(entry) != 2
                    or not hasattr(entry[0], "shape")):
                raise ValueError(f"PauliDMT entry {index} must be a dense or named one- or two-qubit gate.")
            source, sites = entry
            where = _normalize_where(sites, len(self._workspace.cores))
            # The plan holds the sources alive. Reuse a matrix's map on
            # translated supports only when operand order also matches.
            key = id(source)
            if key not in snapshots:
                snapshots[key] = _copy_array(source)
            gate = snapshots[key]
            signature = (key, tuple(i - where[0] for i in where))
            if signature not in actions:
                actions[signature] = self._prepare_action(gate, where)
            queue.append((gate, where, actions[signature]))
        return tuple(queue)

    def set_gates(self, gates):
        """Snapshot and compile a replacement queue before releasing the previous one."""
        self._queue = self._prepare_queue(gates)
        self._queue_mode = self.mode
        return self

    def add_gates(self, gates):
        """Append a validated stream without applying gates to the state."""
        if self.mode != self._queue_mode:
            self.set_gates(self.gate_stream)
        self._queue += self._prepare_queue(gates)
        return self

    @_tracks_canonical_info
    def run(self, *, steps=1, daoe=None, daoe_every=None, daoe_diagnostics=False,
            daoe_max_norm_ratio=None, daoe_max_relative_change=None):
        """Replay the queue in order and return an independent state snapshot.

        Each step repeats the entire stream. Successful gates commit individually.
        The queue stays installed and ``time`` is unchanged. Replace trainable
        gates with a fresh graph before a new backward pass.

        A PauliDampingMPO in ``daoe`` filters once per nonempty step.
        With ``daoe_every=k``, filter after every k queued gates across
        the steps of this call. A scheduled gate and filter commit together.
        Filters count as separate updates for DMT sampling and summaries.
        ``daoe_diagnostics`` measures physical Pauli weight fractions.
        ``daoe_max_norm_ratio`` optionally limits the recompressed norm
        relative to the exact filtered norm and enables those diagnostics.
        Set ``daoe_max_relative_change`` in [0, 1] to bound the physical
        relative HS displacement per filter before recompression. The
        configured gamma then serves as a ceiling. Zero disables DAOE.
        """
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
            raise ValueError("steps must be a nonnegative integer.")
        if self.mode != self._queue_mode:
            self.set_gates(self.gate_stream)
        damping = None
        if (daoe is not None or daoe_every is not None or daoe_diagnostics is not False
                or daoe_max_norm_ratio is not None or daoe_max_relative_change is not None):
            from ._daoe import DampingSchedule

            damping = DampingSchedule(len(self._workspace.cores), daoe, daoe_every,
                                      daoe_diagnostics, daoe_max_norm_ratio, daoe_max_relative_change)
        self._daoe_reports = []
        index = 0
        for _ in range(steps):
            for _, where, action in self._queue:
                index += 1
                if damping is None or not damping.due(index, len(self._queue)):
                    self._apply_action(where, action)
                    continue
                previous, summary = self._workspace, self._summary
                self._workspace = previous.copy()
                try:
                    self._apply_action(where, action)
                    self._filter(damping, index)
                except Exception:
                    self._workspace, self._summary = previous, summary
                    raise
        return self.state

    def get_daoe_reports(self):
        """Return filter records for the latest replay or manual filter."""
        return tuple(dict(event) for event in self._daoe_reports)

    def get_pauli_weight_fractions(self):
        """Return physical squared-HS fractions at weights 0 through N."""
        from ._daoe import _spectrum

        return _spectrum(self._workspace.cores, pauli=True, alpha=self._workspace.pauli_weight)[1]

    @_tracks_canonical_info
    def apply_daoe(self, damping=None, *, max_weight=None, gamma=None,
                   daoe_diagnostics=False, daoe_max_norm_ratio=None, daoe_max_relative_change=None):
        """Apply one filter with the current protection, returning its DMT report.

        As in run, daoe_max_relative_change limits the physical change
        before compression and daoe_max_norm_ratio checks recompression.
        The queue and time stay unchanged. Identity filters return None
        without changing the canonical workspace or summary.
        """
        from ..operators.pauli_damping import PauliDampingMPO
        from ._daoe import DampingSchedule

        length = len(self._workspace.cores)
        if damping is None:
            damping = PauliDampingMPO(length, max_weight=max_weight, gamma=gamma)
        elif max_weight is not None or gamma is not None:
            raise ValueError("Supply a damping MPO or max_weight and gamma, not both")
        plan = DampingSchedule(length, damping, None, daoe_diagnostics, daoe_max_norm_ratio,
                               daoe_max_relative_change)
        if plan.is_identity:
            self._daoe_reports = []
            return None
        return self._filter(plan, 0)

    def _filter(self, plan, step):
        before = plan.native_measurement(self._workspace)
        candidate = self._workspace.copy()
        operators = plan.transfers(candidate.cores[0], before, pauli=True)
        candidate.apply_window(0, operators, absorb="auto")
        after = plan.native_measurement(candidate)
        summary = self._summary._updated(candidate.reports, candidate.window_sample, candidate.update_errors)
        report = candidate.report(summary=summary)
        event = plan.record(step, before, after, protected=True, report=report)
        self._workspace, self._summary = candidate, summary
        if step:
            self._daoe_reports.append(event)
        else:
            self._daoe_reports = [event]
        return report

    def compile_gate(self, gate, where, *, factorization="auto"):
        """Return ``(start, cores)`` for repeated ``apply_transfer_mpo(*prepared)``.

        Supply a 2x2 or 4x4 gate in the order of the given MPO positions.
        Two-qubit tensors with two output then two input axes also work.
        This pure operation uses the driver's mode, weight, backend and dtype.
        Treat the cores as read-only. Intermediate identities share storage.
        Auto uses the numerical operator Schmidt rank at machine precision.
        Fixed RZZ rotations use analytical endpoint maps without a gate SVD.
        Torch gradients assume locally constant rank. Trainable product
        gates warn because rank-changing derivatives can be lost. Fixed
        factorization keeps all 16 two-site channels. Redundant channels
        can make subsequent state QR derivatives singular.
        """
        ws = self._workspace
        where = _normalize_where(where, len(ws.cores))
        start, cores = _gate_transfer_mpo(
            gate, where, ws.cores[0], self.mode, ws.pauli_weight, factorization
        )
        # Only endpoints depend on the gate and weights. Check for overflow
        # before installing a queue and synchronize the backend just once.
        finite = ar.do("all", ar.do("isfinite", cores[0]))
        if len(cores) > 1:
            finite = finite & ar.do("all", ar.do("isfinite", cores[-1]))
        if not bool(finite):
            raise FloatingPointError("DMT gate produced a nonfinite transfer.")
        return start, cores

    @_tracks_canonical_info
    def apply_gate(self, gate, where):
        """Apply a dense gate in operand order without advancing :attr:`time`.

        Adjacent pairs retain the direct split and return a ``PauliDMTBondReport``.
        Single sites and distant pairs use ``apply_transfer_mpo`` and return
        a ``PauliDMTReport``. In all cases ``self.report`` is the full report.
        """
        where = _normalize_where(where, len(self._workspace.cores))
        return self._apply_action(where, self._prepare_action(gate, where))

    def _prepare_action(self, gate, where):
        if len(where) != 2 or abs(where[1] - where[0]) != 1:
            return self.compile_gate(gate, where)[1]
        transfer = self._transfer(gate, reverse=where[0] > where[1])
        # Catch nonfinite inputs and overflow in the weighted transfer
        # before clearing diagnostics or transporting the live center.
        if not bool(ar.do("all", ar.do("isfinite", transfer))):
            raise FloatingPointError("DMT gate produced a nonfinite transfer.")
        return transfer

    def _apply_action(self, where, transfer):
        if isinstance(transfer, tuple):
            return self.apply_transfer_mpo(min(where), transfer)
        self._begin()
        return self._split_gate(min(where), transfer)

    def _split_gate(self, bond, transfer, *, absorb="right"):
        split = self._workspace.split_pair(bond, transfer, absorb=absorb)
        self._summary = self._summary._updated((split,), split.rdm_sample)
        return split

    @_tracks_canonical_info
    def apply_transfer_mpo(self, start, transfer_cores, *, absorb='auto', update='interval'):
        """Apply an exact physical transfer MPO, then DMT its affected interval.

        Each native core has axes ``(left, right, output_pauli, input_pauli)``
        with physical order I/X/Y/Z, matching the state backend/dtype. No
        factorization or truncation of the supplied transfer is performed.
        For weighted storage, supply the map in the same weighted basis.
        ``absorb='auto'`` starts from the nearer interval endpoint. Only
        affected bonds are capped with ``update='interval'``; prepare an
        oversized input separately. ``update='full'`` caps every chain bond.
        Returns a complete ``PauliDMTReport``. Failure leaves the live state
        and reports untouched; success updates info_c without advancing time.
        """
        if isinstance(start, bool) or not isinstance(start, Integral):
            raise ValueError('start must be an integer MPO storage position.')
        candidate = self._workspace.copy()
        candidate.apply_window(start, transfer_cores, absorb=absorb, update=update)
        self._summary = self._summary._updated(candidate.reports, candidate.window_sample, candidate.update_errors)
        self._workspace = candidate
        return self.report

    @_tracks_canonical_info
    def evolve(self, bond_hamiltonians, *, dt, steps=1):
        """Second-order even/odd/even TEBD for ``H=sum_j h[j]``.

        Supply exactly ``L-1`` Hermitian 4-by-4 matrices in increasing bond
        order. Include onsite fields in these matrices without double counting.
        ``regions`` changes preservation constraints, not these chain bonds;
        this method does not schedule all edges of a 2D Hamiltonian.
        Gates/transfers are prepared once per call with backend-native EIGH,
        or a matrix exponential for Torch Hamiltonians requiring gradients.
        Shared Hamiltonian objects reuse preparation within this call only.
        Parity layers sweep from the nearest end to carry the canonical
        centre across timesteps; this fixes the finite-bond compression order.
        Timestep error and compression error remain separate. Returns an
        independent final state; the live workspace can continue evolving.
        """
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
            raise ValueError("steps must be a nonnegative integer.")
        dt = float(dt)
        if not np.isfinite(dt):
            raise ValueError("dt must be finite.")
        hs = tuple(bond_hamiltonians)
        n = len(self._workspace.cores)
        if len(hs) != n - 1:
            raise ValueError("supply exactly L-1 bond Hamiltonians.")
        sample = _complexify(self._workspace.cores[0])
        transfers, hamiltonian_data, prepared = [], {}, {}
        for bond, h in enumerate(hs):
            # Shared Hamiltonian objects are common in uniform chains. Cache
            # only within this call: cross-call reuse could retain stale array
            # values or a consumed Torch autograd graph.
            key = id(h)
            if key not in hamiltonian_data:
                if tuple(ar.shape(h)) != (4, 4):
                    raise ValueError("each bond Hamiltonian must have shape (4, 4).")
                native_h = _array_like(h, sample)
                host = _host_array(native_h)
                tolerance = 64 * np.finfo(host.real.dtype).eps
                magnitude = np.max(np.abs(host))
                scaled = host / magnitude if np.isfinite(magnitude) and magnitude else host
                if not np.all(np.isfinite(host)) or not np.allclose(
                    scaled, scaled.conj().T, rtol=tolerance, atol=tolerance,
                ):
                    raise ValueError("bond Hamiltonians must be finite and Hermitian.")
                # Eigenvector backward divides by eigenvalue gaps, producing
                # NaNs for common degenerate generators such as ZZ. The gate
                # itself has a smooth derivative there; use native expm for
                # trainable Torch inputs, without perturbing their spectrum.
                differentiable = (ar.infer_backend(native_h) == "torch"
                                  and native_h.requires_grad)
                eigensystem = None if differentiable else ar.do("linalg.eigh", native_h)
                hamiltonian_data[key] = native_h, eigensystem
            fraction = 0.5 if bond % 2 == 0 else 1.0
            if (key, fraction) not in prepared:
                native_h, eigensystem = hamiltonian_data[key]
                if eigensystem is None:
                    gate = ar.do("linalg.expm", (-1j * dt * fraction) * native_h)
                else:
                    w, v = eigensystem
                    gate = (v * ar.do("exp", (-1j * dt * fraction) * w)) @ _dag(v)
                prepared[key, fraction] = self._transfer(gate)
            transfers.append(prepared[key, fraction])
        self._begin()
        if dt == 0.0 or steps == 0:
            return self.state
        even, odd = range(0, n - 1, 2), range(1, n - 1, 2)
        for _ in range(steps):
            # Start at the nearest end, then turn at each layer. Carrying
            # the centre across timesteps avoids a full-chain return sweep.
            # Disjoint gates commute exactly; with DMT their compression
            # order is explicitly this centre-aware serpentine schedule.
            forward = not even or self._workspace.center <= (even[-1] + 1) / 2
            outer = even if forward else reversed(even)
            inner = reversed(odd) if forward else odd
            absorb = "right" if forward else "left"
            for bond in outer:
                self._split_gate(bond, transfers[bond], absorb=absorb)
            for bond in inner:
                self._split_gate(bond, transfers[bond], absorb="left" if forward else "right")
            for bond in even if forward else reversed(even):
                self._split_gate(bond, transfers[bond], absorb=absorb)
            self.time += dt
            # Bound diagnostic memory by one timestep, independent of steps.
            if _ + 1 != steps:
                self._workspace.reports.clear()
        # Different evolved targets occur within a timestep. Per-split
        # errors are meaningful; the latest one is not a trajectory error.
        self._workspace.relative_density_error = None
        return self.state

    @_tracks_canonical_info
    def sync_canonicalization(self, site=None):
        """Rebuild the owned gauge and return the common ``(site, site)`` span.

        Public state snapshots are independent; synchronizing one never moves
        this driver's center. This method acts on the live workspace only.
        """
        if site is None:
            site = self._workspace.center
        if not isinstance(site, Integral) or not 0 <= int(site) < len(self._workspace.cores):
            raise ValueError("site must be an integer within the chain.")
        workspace = self._workspace.copy()
        # Gauge synchronization is exact and must retain the last DMT's
        # diagnostic evidence, including warning-mode preservation failures.
        workspace.original_bonds = self._workspace.original_bonds
        workspace.reports = list(self._workspace.reports)
        workspace.window_sample = self._workspace.window_sample
        workspace.window_errors = self._workspace.window_errors
        workspace.observable_errors = self._workspace.observable_errors
        workspace.update_errors = list(self._workspace.update_errors)
        workspace.relative_density_error = self._workspace.relative_density_error
        workspace.environments.invalidate(0, len(workspace.cores))
        workspace._factor_interval(0, len(workspace.cores) - 1)
        workspace.center = len(workspace.cores) - 1
        workspace.move_center(int(site))
        self._workspace = workspace
        return (int(site),) * 2
