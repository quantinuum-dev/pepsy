"""Stateful gate-stream replay with reduced-density-matrix fitting."""

import quimb.tensor as qtn

from ..._internal.validation import is_strict_integer
from ...operators.circuit_lightcone import _qubit_support
from ..mps._streams import _prepare_gate_stream
from ._fit import _DmtFit, _chain_support, _mps_replay_thresholds, _validate_center_site, _validate_network


_MPS_FIDELITY_FLOOR = 0.9995


class DmtOptimizer(_DmtFit):
    """Replay unitary qubit gates on an MPS with local density matching.

    Pass ``p``, a gate stream and ``chi``, as for ``MpsOptimizer``. Each
    successful ``run()`` updates ``p`` and retains the queue for repeated
    evolution. Gate entries accept matrix/support pairs and MPS symbolic
    gates. An MPO step can be supplied directly to ``run(mpo=...)`` for
    either an MPS or a density MPO. Fit settings such as ``patches``,
    ``solver``, and ``n_steps`` are constructor keywords. MPS fits use a
    fixed bond profile and restore the same canonical center by default,
    independently of the solver.
    """

    _center_on_last_gate = False

    def __init__(self, p, gates=None, chi=None, mode="gate-compressed", contraction_opt=None, *,
                 to_backend=None, mps_cumulative_fidelity=1., solver="scipy", fixed_bond_layout=None,
                 center_site=None, **fit_options):
        if chi is None:
            if not is_strict_integer(gates):
                raise TypeError("Use DmtOptimizer(p, gates, chi) or DmtOptimizer(p, chi) for an empty queue.")
            chi, gates = gates, None
        if to_backend is not None and not callable(to_backend):
            raise TypeError("to_backend must be callable or None.")
        kind = qtn.MatrixProductOperator if isinstance(p, qtn.MatrixProductOperator) else qtn.MatrixProductState
        _validate_network(p, kind)
        if center_site is not None and kind is qtn.MatrixProductOperator:
            raise ValueError("center_site requires a pure MPS input.")
        self.center_site = _validate_center_site(center_site, p.L)
        rdm_fixed_layout = (kind is qtn.MatrixProductState) if fixed_bond_layout is None else fixed_bond_layout
        super().__init__(chi, contraction_opt=contraction_opt, solver=solver,
                         fixed_bond_layout=rdm_fixed_layout, **fit_options)
        # Enable the fixed layout by default for fitting while retaining the
        # smaller ranks of the accepted startup replay until the handoff.
        self._fixed_replay_layout = bool(fixed_bond_layout)
        self.p = p.copy()
        self.info = None
        self.mps_cumulative_fidelity, _, _ = _mps_replay_thresholds(
            mps_cumulative_fidelity, _MPS_FIDELITY_FLOOR, _MPS_FIDELITY_FLOOR,
        )
        self._symbolic_gate_to_backend = to_backend
        self.set_mode(mode)
        self.set_gates(gates)

    @property
    def chi(self):
        """The bond cap of the fitted state."""
        return self.max_bond

    @staticmethod
    def supported_modes():
        """Return the supported gate-target policies."""
        return ("gate-compressed", "gate-exact")

    @classmethod
    def _normalize_mode(cls, mode):
        mode = str(mode).strip().lower()
        if mode not in cls.supported_modes():
            raise ValueError("mode must be 'gate-compressed' or 'gate-exact'.")
        return mode

    def set_mode(self, mode):
        """Select the gate-target policy used by subsequent runs."""
        self.mode = self._normalize_mode(mode)
        return self

    def _prepare_stream(self, gates):
        if gates is None:
            return ()
        plan = _prepare_gate_stream(gates, to_backend=self._symbolic_gate_to_backend,
                                    backend_sample=self.p.tensors[0].data)
        for index, kind in enumerate(plan.event_types):
            if kind != "gate":
                raise ValueError(f"DmtOptimizer requires unitary gate entries. Entry {index} is {kind!r}.")
        if plan.entries and not isinstance(self.p, qtn.MatrixProductState):
            raise TypeError("Gate streams require a qubit MPS input.")
        entries = []
        for index, entry in enumerate(plan.entries):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not hasattr(entry[0], "shape"):
                raise ValueError(f"Gate entry {index} must be a (matrix, sites) pair or a supported symbolic gate.")
            gate, sites = entry
            support = _chain_support(sites, self._coordinate_to_site, "gate sites", allow_scalar=True)
            entries.append((gate, _qubit_support(support, self.p.L, "gate sites")))
        return tuple(entries)

    @property
    def gate_stream(self):
        """The queued matrix/support pairs in chain order."""
        return self._gate_stream

    def set_gates(self, gates):
        """Replace the queued gates and return this optimizer."""
        self._gate_stream = self._prepare_stream(gates)
        return self

    def add_gates(self, gates):
        """Append to the queued gates and return this optimizer."""
        self._gate_stream += self._prepare_stream(gates)
        return self

    def _use_mps_replay(self, gates, mpo, mode, gate_batching, global_target, rdm_targets, options):
        if (not isinstance(self.p, qtn.MatrixProductState) or self.density_tolerance is not None
                or self.expectation_constraints or global_target is not None or rdm_targets is not None
                or options.get("gate_window") is not None or options.get("reference_check_max_bond") is not None):
            return False
        if mpo is not None:
            return True
        return (gates is not None and gate_batching in ("auto", "adaptive")
                and (mode == "gate-exact" or options.get("reference_rdms") in (None, True)))

    def run(self, *, mode=None, gate_batching="auto", gate_batch_size=None, adjoint=False, mpo=None,
            global_target=None, rdm_targets=None, center_site=None, return_info=False, **fit_options):
        """Fit the queued gate stream or an explicit MPO step on the live state.

        ``mode`` overrides the gate-target policy for this and subsequent
        runs. Pass step options such as ``gate_batch_size`` and ``adjoint``
        here. An explicit MPO step leaves the gate queue available for
        later runs. With an empty queue, explicit global or patch targets
        can also supply a fit. The current state and diagnostics are
        available in ``p`` and ``info`` after a successful run.
        Pass ``center_site`` to override the configured center for this run.

        Batched gates and MPO evolution on a pure MPS start with bond-``chi``
        DMRG-SRC replay and switch to DMT at cumulative fidelity 0.9995.
        The optimizer carries ``mps_cumulative_fidelity`` across calls.
        Pass ``None`` to start with a DMT fit. Whole-block gate fits and
        explicit targets start with DMT automatically.
        """
        mode = self.mode if mode is None else self._normalize_mode(mode)
        gates = (self.gate_stream or None) if mpo is None else None
        if gates is None and mpo is None and global_target is None and rdm_targets is None:
            result, info = self.p, {"batches": (), "gate_indices": (),
                                    "mps_cumulative_fidelity": self.mps_cumulative_fidelity}
        else:
            if self._use_mps_replay(gates, mpo, mode, gate_batching, global_target, rdm_targets, fit_options):
                fit_options.setdefault("mps_cumulative_fidelity", self.mps_cumulative_fidelity)
            # A separate local floor is optional. The cumulative floor already
            # bounds the fidelity of each gate because the incoming product is at most one.
            if fit_options.get("mps_min_local_fidelity") is None:
                fit_options["mps_min_local_fidelity"] = fit_options.get(
                    "mps_min_cumulative_fidelity", _MPS_FIDELITY_FLOOR,
                )
            result, info = self.fit_step(
                self.p, mpo, gates=gates, gate_mode=mode if gates is not None else None,
                gate_batching=gate_batching, gate_batch_size=gate_batch_size, adjoint=adjoint,
                global_target=global_target, rdm_targets=rdm_targets,
                center_site=self.center_site if center_site is None else center_site, return_info=True, **fit_options,
            )
        self.p, self.info, self.mode = result, info, mode
        self.mps_cumulative_fidelity = info.get("mps_cumulative_fidelity")
        return (result, info) if return_info else result

    def to_dense(self, **kwargs):
        """Return the live state's dense array in chain order."""
        return self.p.to_dense(**kwargs)
