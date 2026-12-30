"""Stateful gate-stream replay with reduced-density-matrix fitting."""

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ..._internal.validation import is_strict_integer, normalize_integer
from ...operators.circuit_lightcone import _qubit_support
from .._chain_geometry import _chain_support
from ..mps._streams import _prepare_gate_stream
from ._fit import (
    _DmtFit,
    _gate_peak_limit,
    _mps_replay_thresholds,
    _nonnegative,
    _observable_terms,
    _set_fixed_bonds,
    _validate_center_site,
    _validate_network,
)


_MPS_FIDELITY_FLOOR = 0.9995


class DmtOptimizer(_DmtFit):
    """Replay unitary qubit gates on an MPS or density MPO with local density matching.

    Pass ``p``, a gate stream and ``chi``, as for ``MpsOptimizer``. Each
    successful ``run()`` updates ``p`` and retains the queue for repeated
    evolution. Gate entries accept matrix/support pairs and MPS symbolic
    gates. An MPO step can be supplied directly to ``run(mpo=...)`` for
    either an MPS or a density MPO. Fit settings such as ``patches``,
    ``solver``, and ``n_steps`` are constructor keywords. Use ``ell`` with a
    two-dimensional ``mapper`` to select every connected patch of that size.
    ``periodic=True`` wraps both mapped lattice axes. Fits restore the
    canonical center independently of the solver. MPS fits default to a
    fixed bond profile. Density MPOs can opt in. Use
    ``compress_mpo_variational`` for a one-off constrained density MPO fit.
    Full-chain fits with tensor-network RDM targets use closed scalar
    contractions by default. For commuting diagonal gates such as RZZ, the
    target purity drops patch-local gates from the final diagonal block.
    Closed MPS contractions represent diagonal gates with shared spin indices.

    ``patching`` groups connected physical regions into larger local sliding
    patches for either representation. Supply a mapping with ``region_size``,
    ``patch_shape`` (or ``patch_shapes``), and optional ``stride``, ``selection``
    and ``max_patches``. Geometry comes from ``mapper`` or ``lattice_shape``
    in the mapping. ``patching_info`` reports the checked cover and term counts.
    ``plan_gate_batches()`` estimates FLOPs and peak tensor memory for exact
    fixed-layout MPS or MPO replay with the configured ``contraction_opt``.
    """

    _center_on_last_gate = False
    _center_density_mpo = True
    _normalize_input = True
    _gate_plan_backoff = False
    _scalar_patch_targets = True

    def __init__(self, p, gates=None, chi=None, mode="gate-compressed", contraction_opt=None, *,
                 to_backend=None, mps_cumulative_fidelity=1., solver="scipy", fixed_bond_layout=None,
                 center_site=None, mapper=None, ell=None, periodic=False, patching=None, **fit_options):
        if chi is None:
            if not is_strict_integer(gates):
                raise TypeError("Use DmtOptimizer(p, gates, chi) or DmtOptimizer(p, chi) for an empty queue.")
            chi, gates = gates, None
        if to_backend is not None and not callable(to_backend):
            raise TypeError("to_backend must be callable or None.")
        kind = qtn.MatrixProductOperator if isinstance(p, qtn.MatrixProductOperator) else qtn.MatrixProductState
        _validate_network(p, kind)
        if not isinstance(periodic, bool):
            raise ValueError("periodic must be True or False.")
        self._patch_plan = None
        if patching is not None:
            if ell is not None or periodic:
                raise ValueError("Choose ell and periodic or use region_size and periodic inside patching.")
            from ._patching import _make_patch_plan

            if any(fit_options.get(name) is not None for name in ("patches", "lattice")) or "patch_size" in fit_options:
                raise ValueError("patching replaces patches, lattice, and patch_size; use patching region_size.")
            mapper, self._patch_plan = _make_patch_plan(patching, mapper)
            if p.L != mapper.shape[0] * mapper.shape[1]:
                raise ValueError("The patching lattice and state must have the same number of sites.")
            fit_options["patches"] = self._patch_plan.patches
        if periodic and (ell is None or mapper is None or fit_options.get("lattice") is not None):
            raise ValueError("periodic requires ell and a square-lattice mapper without a separate lattice.")
        self._gate_periodic = self._patch_plan.periodic if self._patch_plan is not None else periodic
        if ell is not None:
            ell = normalize_integer(ell, name="ell")
            if not 1 <= ell <= p.L:
                raise ValueError("ell must be between one and the number of state sites.")
            if fit_options.get("patches") is not None or "patch_size" in fit_options:
                raise ValueError("Choose ell or explicit patch settings.")
            fit_options["patch_size"] = ell
            if mapper is not None and fit_options.get("lattice") is None:
                from ...operators import ClusterLattice
                from ...tensors import OneDMap

                if not isinstance(mapper, OneDMap) or len(mapper.shape) != 2 or math.prod(mapper.shape) != p.L:
                    raise ValueError("ell with a mapper requires a 2D OneDMap with one position per state site.")
                lx, ly = mapper.shape
                fit_options["lattice"] = ClusterLattice.square(lx, ly, cyclic=(periodic and lx > 1, periodic and ly > 1))
        self.center_site = _validate_center_site(center_site, p.L)
        rdm_fixed_layout = (kind is qtn.MatrixProductState) if fixed_bond_layout is None else fixed_bond_layout
        super().__init__(chi, contraction_opt=contraction_opt, solver=solver,
                         fixed_bond_layout=rdm_fixed_layout, mapper=mapper, **fit_options)
        # Enable the fixed layout by default for fitting while retaining the
        # smaller ranks of the accepted startup replay until the handoff.
        self._fixed_replay_layout = bool(fixed_bond_layout)
        from ._normalization import normalize_dmt_input

        self.p = normalize_dmt_input(p)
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

    @property
    def patching_info(self):
        """Configured local cover and term counts, independent of the target state."""
        return None if self._patch_plan is None else self._patch_plan.report()

    @staticmethod
    def supported_modes():
        """Return the supported gate-target policies."""
        return ("gate-compressed", "gate-exact")

    @classmethod
    def compress_mpo_variational(cls, mpo, *, chi, rdm_tolerance, regions=None, observables=(),
                                 n_steps=100, initial_mpo=None, dmt_seed_options=None, contraction_opt="greedy",
                                 return_report=False):
        """Fit a density MPO with an independent Frobenius bound on each RDM.

        Minimize the squared Hilbert–Schmidt distance to ``mpo`` and optional
        squared expectation errors. Each observable is an ``(mpo, weight)`` or
        ``(mpo, weight, reference)`` tuple. A missing reference uses the input
        expectation. References and the positive ``rdm_tolerance`` use the
        physical input trace. Regions are MPO positions and default to
        all contiguous triples.

        Protected DMT supplies the initial candidate. If its construction
        exceeds the cap, use the ordinary fit seed and search for a feasible
        point. ``initial_mpo`` supplies an explicit candidate at the requested
        cap. Constrained refinement keeps the best feasible candidate it finds
        and raises ``RuntimeError`` if none meets the bounds. The resulting
        Hermitian MPO can have negative eigenvalues.
        """
        from ...operators._pauli_dmt import (
            _ProtectedBudgetError,
            _canonical_difference_norm,
            _epsilon,
            _rdm_error_norms,
            _region_trace_data,
            _rescale_norm,
            _trace_scalar_data,
        )
        from ...operators.mpo_dmt import _extract_cores
        from ...operators.pauli_dmt_geometry import _normalize_regions
        from ...operators.pauli_mpo import PauliMPO, _array_like

        _validate_network(mpo, qtn.MatrixProductOperator)
        target_cores, _, dimension = _extract_cores(mpo)
        if not math.isfinite(rdm_tolerance) or rdm_tolerance <= 0.:
            raise ValueError("rdm_tolerance must be a positive finite Frobenius distance.")
        regions = _normalize_regions(regions, mpo.L)
        if regions is None:
            width = min(3, mpo.L)
            regions = tuple(tuple(range(start, start + width)) for start in range(mpo.L - width + 1))
        trace_vector = np.eye(dimension).reshape(-1)
        phase, log_trace = _trace_scalar_data(target_cores, _array_like(trace_vector, target_cores[0]))
        tolerance = 64 * mpo.L * _epsilon(mpo.tensors[0].data)
        if phase.real <= 0. or abs(phase.imag) > tolerance * phase.real:
            raise ValueError("Variational DMT requires a finite, positive density MPO trace.")
        trace = _rescale_norm(phase.real, log_trace + float(mpo.exponent) * math.log(10.))
        if not math.isfinite(trace) or trace <= 0.:
            raise ValueError("Variational DMT requires a finite, positive density MPO trace.")
        # The fitter works at unit trace. Its RDM bounds are squared errors.
        relative_tolerance = rdm_tolerance / trace
        bound = relative_tolerance * relative_tolerance
        if not math.isfinite(bound) or bound <= 0.:
            raise ValueError("rdm_tolerance cannot be represented at the input trace scale.")
        normalized_observables = []
        for operator, weight, *reference in _observable_terms(observables):
            if isinstance(operator, PauliMPO):
                operator = operator.to_mpo()
            term = (operator, weight, reference[0] / trace) if reference else (operator, weight)
            normalized_observables.append(term)
        fit_options = dict(
            chi=chi, patches=regions, n_steps=n_steps, contraction_opt=contraction_opt,
            density_weight=0., density_tolerance=bound, density_tolerance_mode="per_patch",
            observables=normalized_observables,
        )
        if initial_mpo is None:
            seed_options = {"cutoff": 0., "region_selection": "min_cover"}
            if dmt_seed_options is not None:
                seed_options.update(dmt_seed_options)
            fit = cls(mpo, initial_guess="dmt", dmt_seed_options=seed_options, **fit_options)
        else:
            if dmt_seed_options:
                raise ValueError("Choose either initial_mpo or dmt_seed_options.")
            _validate_network(initial_mpo, qtn.MatrixProductOperator)
            if (initial_mpo.max_bond() or 1) > chi:
                raise ValueError("initial_mpo must already fit within chi.")
            fit = cls(initial_mpo, initial_guess="previous", **fit_options)
        try:
            result, info = fit.run(global_target=mpo, return_info=True)
        except _ProtectedBudgetError:
            if initial_mpo is not None:
                raise
            fit = cls(mpo, initial_guess="fit", **fit_options)
            result, info = fit.run(global_target=mpo, return_info=True)
        # Restore the physical trace without changing the canonical core gauge.
        result.exponent += math.log10(trace)
        result_cores, _, _ = _extract_cores(result)
        exponent = max(float(mpo.exponent), float(result.exponent))
        target_cores[0] = target_cores[0] * 10 ** (float(mpo.exponent) - exponent)
        result_cores[0] = result_cores[0] * 10 ** (float(result.exponent) - exponent)
        before = _region_trace_data(target_cores, regions, _array_like(trace_vector, target_cores[0]))
        after = _region_trace_data(result_cores, regions, _array_like(trace_vector, result_cores[0]))
        log_scale = exponent * math.log(10.)
        errors = _rdm_error_norms(before, after, (log_scale,) * len(regions))
        maximum = max(errors)
        if not all(error <= rdm_tolerance for error in errors):
            raise RuntimeError(f"Variational DMT output exceeds the RDM tolerance ({maximum:.6g} > {rdm_tolerance:.6g}).")
        if not return_report:
            return result

        distance = _rescale_norm(_canonical_difference_norm(target_cores, result_cores), log_scale)
        report = {
            "regions": regions,
            "local_rdm_errors": errors,
            "max_local_rdm_error": maximum,
            "rms_local_rdm_error": math.hypot(*errors) / math.sqrt(len(errors)),
            "global_hs_error": distance,
            "initial_global_hs_error": trace * math.sqrt(info["initial_hilbert_schmidt_error"]),
            "observable_errors": tuple(trace * error for error in info["observable_errors"]),
            "initial_observable_errors": tuple(trace * error for error in info["initial_observable_errors"]),
            "fit_info": info,
        }
        return result, report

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

    def _gate_plan_layout(self):
        from ._gate_budget import _fitting_patches

        coordinates = self._coordinate_to_site or {}
        patches = _fitting_patches(self, self.p)
        density_mpo = isinstance(self.p, qtn.MatrixProductOperator)
        region_size = self.patch_size if self.patches is None else None
        if self._patch_plan is not None:
            region_size = self._patch_plan.region_size
        scalar_target = self._supports_scalar_gate_targets(density_mpo)
        fit_dtype = self._fit_dtype()
        state_dtype = None
        if fit_dtype is None:
            state_dtype = np.result_type(np.complex64, *(ar.get_dtype_name(t.data) for t in self.p)).name
        _, operators, _ = self._expectation_inputs()
        return dict(
            state_kind="mpo" if density_mpo else "mps",
            site_count=self.p.L, lattice_shape=None if self.mapper is None else list(self.mapper.shape),
            chain_coordinates=[list(site) for site in sorted(coordinates, key=coordinates.__getitem__)],
            periodic=self._gate_periodic, region_size=region_size,
            rdm_patches=[list(patch) for patch in patches], rdm_patch_count=len(patches),
            rdm_loss=self.rdm_loss, scalar_rdms=bool(patches) and self._use_scalar_rdms(scalar_target),
            fit_dtype=fit_dtype, state_dtype=state_dtype, working_dtype=self._gate_fit_dtype(self.p, operators),
            uses_global_term=bool(self.global_weight or self.record_iteration_terms),
        )

    def plan_gate_batches(self, gates=None, *, gate_batch_size=None, gate_batch_max_log10_flops=None,
                          gate_batch_max_peak_bytes=None, gate_batch_max_log2_peak_bytes=None,
                          gate_order="input", cost_scope="fit", order_search="auto", batch_search="fast",
                          adjoint=False, include_contraction_terms=False):
        """Estimate exact DMT batches at the fixed MPS or MPO bond profile.

        Each batch reports original gate indices in application order and
        the cost fields ``flops``, ``log10_flops``, ``peak_memory_bytes``,
        and ``log2_peak_memory_bytes``. The plan reports maxima in
        ``max_flops``, ``max_log10_flops``, ``peak_memory_bytes``, and
        ``log2_peak_memory_bytes``.
        ``cost_scope="gates"`` budgets the layered gate target and overlap;
        ``"fit"`` also counts the configured RDM and observable contractions.
        Set ``include_contraction_terms=True`` to include the individual
        closed tensor-network paths and their log10 FLOPs and log2 peak bytes
        in each batch's ``contraction_cost["terms"]``. RDM terms use scalar
        traces with the exterior tensors left in the network.
        ``gate_order="auto"`` compares commuting gate orders by total FLOPs.
        ``batch_search="exact"`` minimizes the number of batches, then total
        work and peak bytes, over contiguous partitions of each tested order.
        ``batch_search="whole"`` requires one batch within the limits.
        The plan starts in DMT and leaves the state, queue, and fidelity carry
        intact. See ``run`` for the matching gate count and contraction limits.
        """
        from ._gate_budget import _gate_stream_fingerprint, select_gate_batch_order

        if not self.fixed_bond_layout:
            raise ValueError("Exact DMT batch planning requires a fixed MPS or MPO bond layout.")
        if ar.infer_backend(self.p.tensors[0].data) not in {"numpy", "jax", "torch", "cupy"}:
            raise TypeError("Exact DMT batch planning requires a dense MPS or MPO.")
        if (self.p.max_bond() or 1) > self.chi:
            raise ValueError("Exact DMT batch planning requires input bonds within chi.")
        if gate_order not in {"input", "chain", "sweep", "lattice", "auto"}:
            raise ValueError("gate_order must be 'input', 'chain', 'sweep', 'lattice', or 'auto'.")
        if cost_scope not in {"gates", "fit"}:
            raise ValueError("cost_scope must be 'gates' or 'fit'.")
        if order_search not in {"auto", "fast", "full"}:
            raise ValueError("order_search must be 'auto', 'fast', or 'full'.")
        if batch_search not in {"fast", "exact", "whole"}:
            raise ValueError("batch_search must be 'fast', 'exact', or 'whole'.")
        if gate_batch_size is not None:
            gate_batch_size = normalize_integer(gate_batch_size, name="gate_batch_size")
            if gate_batch_size < 1:
                raise ValueError("gate_batch_size must be positive.")
        if gate_batch_max_log10_flops is not None:
            gate_batch_max_log10_flops = _nonnegative(gate_batch_max_log10_flops, "gate_batch_max_log10_flops")
        limits = gate_batch_max_log10_flops, _gate_peak_limit(gate_batch_max_peak_bytes,
                                                            gate_batch_max_log2_peak_bytes)
        if gate_batch_size is None and limits == (None, None) and batch_search == "fast":
            gate_batch_size = 8
        entries = self.gate_stream if gates is None else self._prepare_stream(gates)
        if batch_search == "whole" and gate_batch_size is not None and len(entries) > gate_batch_size:
            raise ValueError("Whole-batch planning requires a cap that allows all gates.")
        started = perf_counter()
        batches, indices, reused = (), (), False
        selected_order, order_estimates = gate_order, ()
        if entries:
            fixed, _ = _set_fixed_bonds(self.p.copy(), self.chi)
            prepared = self._prepare_gate_batch_stream(fixed, entries, adjoint=adjoint)
            selected_order, order, schedule, reused, order_estimates = select_gate_batch_order(
                self, fixed, prepared, gate_batch_size, limits, gate_order=gate_order,
                cost_scope=cost_scope, backoff=self._gate_plan_backoff, order_search=order_search,
                batch_search=batch_search, include_contraction_terms=include_contraction_terms,
            )
            indices = tuple(len(entries) - 1 - i if adjoint else i for i in order)
            batch_reports = []
            for start, stop, cost in schedule:
                cost = cost.copy()
                if "terms" in cost:
                    cost["terms"] = deepcopy(cost["terms"])
                if adjoint and "rdm_cone_gate_indices" in cost:
                    cost["rdm_cone_gate_indices"] = tuple(
                        tuple(len(entries) - 1 - i for i in cone) for cone in cost["rdm_cone_gate_indices"]
                    )
                batch_reports.append(dict(gate_indices=indices[start:stop], contraction_cost=cost))
            batches = tuple(batch_reports)
        return dict(
            batches=batches, gate_batch_plan_reused=reused, gate_batch_plan_seconds=perf_counter() - started,
            batch_sizes=tuple(len(batch["gate_indices"]) for batch in batches), ordered_gate_indices=indices,
            chi=self.chi, patching=self.patching_info, cost_scope=cost_scope,
            gate_order=selected_order, order_estimates=order_estimates, adjoint=adjoint, batch_search=batch_search,
            layout=self._gate_plan_layout(), gate_stream_fingerprint=_gate_stream_fingerprint(entries),
            max_log10_flops_limit=limits[0], max_peak_bytes_limit=limits[1],
            max_log2_peak_bytes_limit=None if limits[1] is None else math.log2(limits[1]),
            center_site=self.p.L // 2 if self.center_site is None else self.center_site,
            total_flops=sum(batch["contraction_cost"]["flops"] for batch in batches),
            max_flops=max((batch["contraction_cost"]["flops"] for batch in batches), default=0),
            max_log10_flops=max((batch["contraction_cost"]["log10_flops"] for batch in batches), default=-math.inf),
            peak_memory_bytes=max((batch["contraction_cost"]["peak_memory_bytes"] for batch in batches), default=0),
            log2_peak_memory_bytes=max((batch["contraction_cost"]["log2_peak_memory_bytes"] for batch in batches),
                                       default=-math.inf),
        )

    def _use_replay(self, gates, mpo, mode, gate_batching, global_target, rdm_targets, options):
        if (self.density_tolerance is not None or self.expectation_constraints
                or global_target is not None or rdm_targets is not None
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
        For fixed-layout MPS or MPO replay in ``mode="gate-exact"``, pass
        ``gate_batch_max_log10_flops`` or ``gate_batch_max_log2_peak_bytes`` to
        choose each post-handoff batch from its estimated contractions.

        Batched gates and MPO evolution start with bond-``chi`` DMRG-SRC
        replay and switch to DMT at cumulative fidelity 0.9995. Density
        MPO replay measures normalized Hilbert–Schmidt fidelity.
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
            if self._use_replay(gates, mpo, mode, gate_batching, global_target, rdm_targets, fit_options):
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
        if self._patch_plan is not None:
            info["patching"] = self.patching_info
        self.p, self.info, self.mode = result, info, mode
        self.mps_cumulative_fidelity = info.get("mps_cumulative_fidelity")
        return (result, info) if return_info else result

    def to_dense(self, **kwargs):
        """Return the live state's dense array in chain order."""
        return self.p.to_dense(**kwargs)


class BudgetedDmtOptimizer(DmtOptimizer):
    """Plan fixed-layout DMT batches for a chain-ordered MPS or density MPO.

    Planning compares commuting gate orders and prefers fewer batches
    within the requested budgets. Pass the report to ``run_plan`` to fit
    the live state with the planned gate order and boundaries.
    """

    _gate_plan_backoff = True
    DEFAULT_MAX_LOG10_FLOPS = 8.5
    DEFAULT_MAX_LOG2_PEAK_BYTES = 25

    def __init__(self, p, gates=None, chi=None, *, center_site=None, mapper=None, ell=None, periodic=None,
                 patching=None, **options):
        options.setdefault("mode", "gate-exact")
        options.setdefault("fixed_bond_layout", True)
        if patching is not None:
            if not isinstance(patching, Mapping):
                raise TypeError("patching must be a mapping of local patch settings.")
            patching = dict(patching)
            for key, value in (("region_size", ell), ("periodic", periodic)):
                if value is not None and patching.setdefault(key, value) != value:
                    raise ValueError(f"patching {key} conflicts with the top-level geometry setting.")
            ell = periodic = None
        super().__init__(p, gates, chi, center_site=p.L // 2 if center_site is None else center_site,
                         mapper=mapper, ell=ell, periodic=False if periodic is None else periodic,
                         patching=patching, **options)

    @classmethod
    def plan_step(cls, state, chi, gates, *, max_log10_flops=DEFAULT_MAX_LOG10_FLOPS, gate_batch_size=None,
                  max_peak_bytes=None, max_log2_peak_bytes=None,
                  center_site=None, mapper=None, ell=None, periodic=None, patching=None,
                  gate_order="auto", cost_scope="gates", order_search="auto", batch_search="fast",
                  contraction_opt=None, plan_path=None, include_contraction_terms=False, **fit_options):
        """Plan one supplied gate step for an MPS or density MPO at ``chi``.

        Each batch has estimated log10 FLOPs at or below ``max_log10_flops``.
        ``gate_batches`` contains the resolved (matrix, chain sites) pairs
        in application order. The corresponding ``batches`` entries carry
        their gate indices and costs, and ``batch_sizes`` lists their sizes.
        Give the peak limit in bytes or log2 bytes. The input state is
        left intact.
        Supply a ``OneDMap`` through ``mapper`` for a mapped lattice. Use
        ``ell`` for connected supports and ``patching`` for sliding covers
        of those supports. ``periodic`` controls lattice boundaries.
        ``center_site`` sets the canonical center in chain coordinates.
        The default budgets the gate contractions and compares commuting
        gate orders. Use ``cost_scope="fit"`` to include the configured RDM
        and observable contractions in each budget check. Set
        ``batch_search="exact"`` to exhaustively optimize the contiguous
        partition of each tested gate order. Supply
        ``plan_path`` to write the estimates, ordered gate indices and
        reusable overlap paths as JSON. ``include_contraction_terms=True``
        adds the closed-network path and cost of each budgeted term.
        """
        if max_log10_flops is None:
            raise ValueError("plan_step requires max_log10_flops.")
        if max_peak_bytes is None and max_log2_peak_bytes is None:
            max_log2_peak_bytes = cls.DEFAULT_MAX_LOG2_PEAK_BYTES
        opt = cls(state, gates, chi=chi, center_site=center_site, mapper=mapper, ell=ell,
                  periodic=periodic, patching=patching, contraction_opt=contraction_opt, **fit_options)
        report = opt.plan_gate_batches(
            gate_batch_size=gate_batch_size, gate_batch_max_log10_flops=max_log10_flops,
            gate_batch_max_peak_bytes=max_peak_bytes, gate_batch_max_log2_peak_bytes=max_log2_peak_bytes,
            gate_order=gate_order, cost_scope=cost_scope, order_search=order_search, batch_search=batch_search,
            include_contraction_terms=include_contraction_terms,
        )
        if plan_path is not None:
            path = Path(plan_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stored = {key: None if isinstance(value, float) and not math.isfinite(value) else value
                      for key, value in report.items()}
            with TemporaryDirectory(dir=path.parent) as directory:
                pending = Path(directory) / path.name
                pending.write_text(json.dumps(stored, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                pending.replace(path)
        stream = opt.gate_stream
        report["gate_batches"] = tuple(tuple(stream[i] for i in batch["gate_indices"])
                                       for batch in report["batches"])
        return report

    def plan_gate_batches(self, gates=None, *, gate_batch_size=None, gate_order="auto",
                          include_contraction_terms=False, **options):
        """Prefer fewer batches within the FLOP and peak tensor budgets.

        The default limits are log10 FLOPs 8.5 and log2 peak bytes 25.
        Pass ``None`` for a logarithmic limit to disable it. An explicit
        byte limit replaces the default logarithmic byte limit.
        The per-batch and maximum cost fields match
        :meth:`DmtOptimizer.plan_gate_batches`.
        """
        options.setdefault("gate_batch_max_log10_flops", self.DEFAULT_MAX_LOG10_FLOPS)
        if options.get("gate_batch_max_peak_bytes") is None:
            options.setdefault("gate_batch_max_log2_peak_bytes", self.DEFAULT_MAX_LOG2_PEAK_BYTES)
        return super().plan_gate_batches(
            gates, gate_batch_size=gate_batch_size, gate_order=gate_order,
            include_contraction_terms=include_contraction_terms, **options,
        )

    def run_plan(self, plan, *, return_info=False):
        """Replay a batch plan against this optimizer's queued gate stream.

        Accepts a report from ``plan_gate_batches``, ``plan_step``, or its
        saved JSON. Use matching geometry, center, bond cap, and fitting
        options. Commits the output state after all exact batch fits succeed.
        """
        from ._gate_budget import _gate_stream_fingerprint

        center = self.p.L // 2 if self.center_site is None else self.center_site
        layout = self._gate_plan_layout()
        saved_layout = plan["layout"]
        scope = plan["cost_scope"]
        # Dense RDM inputs can keep their original dtype before the fit promotes it.
        checks_input_dtype = ("working_dtype" not in saved_layout
                              or scope == "fit" and layout["rdm_patch_count"] and not layout["scalar_rdms"])
        layout_changed = any(layout.get(key) != value for key, value in saved_layout.items()
                             if key != "state_dtype" or checks_input_dtype)
        # Older gate-only estimates used state precision even if readouts promoted it.
        legacy_dtype = saved_layout.get("state_dtype")
        if (scope == "gates" and "working_dtype" not in saved_layout
                and legacy_dtype is not None and legacy_dtype != layout["working_dtype"]):
            layout_changed = True
        if (not self.fixed_bond_layout or (self.p.max_bond() or 1) > self.chi or plan["chi"] != self.chi
                or plan["center_site"] != center or layout_changed):
            raise ValueError("The gate plan requires matching state layout, chi, center, precision, and RDM geometry.")
        if plan["gate_stream_fingerprint"] != _gate_stream_fingerprint(self.gate_stream):
            raise ValueError("The gate plan requires the same queued gate stream.")
        batches = plan["batches"]
        indices = tuple(i for batch in batches for i in batch["gate_indices"])
        if (indices != tuple(plan["ordered_gate_indices"]) or sorted(indices) != list(range(len(self.gate_stream)))
                or any(not batch["gate_indices"] for batch in batches)):
            raise ValueError("The gate plan must cover each queued gate exactly once in the reported order.")

        self.layout_cache_size = max(self.layout_cache_size, len(batches))
        result, reports = self.p, []
        adjoint = plan["adjoint"]
        for batch in batches:
            order = tuple(batch["gate_indices"])
            gates = tuple(self.gate_stream[i] for i in (order[::-1] if adjoint else order))
            cost = batch["contraction_cost"]
            result, fit = self.fit_step(
                result, gates=gates, gate_mode="gate-exact", gate_batching="whole", adjoint=adjoint,
                center_site=center, overlap_contraction=cost["overlap_contraction"], return_info=True,
            )
            for key in ("rdm_cone_gate_counts", "rdm_purity_cone_gate_counts"):
                planned_counts = cost.get(key)
                if planned_counts is not None and tuple(planned_counts) != fit.get(key, ()):
                    raise RuntimeError("The fitted RDM light cones differ from the gate plan.")
            reports.append(dict(gate_indices=order, contraction_cost=cost, fit=fit))
        info = dict(batches=tuple(reports), gate_indices=indices, center_site=center, gate_order=plan["gate_order"],
                    gate_batch_plan_reused=True, patching=self.patching_info,
                    mps_cumulative_fidelity=None if reports else self.mps_cumulative_fidelity)
        self.p, self.info, self.mode = result, info, "gate-exact"
        self.mps_cumulative_fidelity = info["mps_cumulative_fidelity"]
        return (result, info) if return_info else result
