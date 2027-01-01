"""Gate-stream evolution of density operators stored as PEPOs."""

import math
from collections.abc import Mapping
from numbers import Integral

import autoray as ar

from ..operators.gates import gate_simple
from ..backends import infer_backend_converter_from_sample
from ..backends.config import _patch_backend_string_namespace_key, _patch_unhashable_device_namespace_key
from .peps import PepsOptimizer
from .sweep.environments import uses_symmray_arrays


class PepoOptimizer:
    """Evolve a PEPO by a stream of density-operator gate sandwiches.

    Each entry ``(G, where)`` applies ``G @ rho @ G.conj().T``.  The
    supported modes are local ``svd``, ``simple-update`` and boundary-MPS
    ``full-update``, experimental regional ``dmt``, and ``weighted-svd``
    or ``protected-svd`` with simple-update or BP norm weights. In the
    protected mode, ``trace_environment`` selects product messages (BP
    or SU) or a joint pair map (boundary MPS or exact contraction).
    """

    def __init__(self, state, gates=None, chi=None, *, mode="svd",
                 boundary_chi=None, fit_mode="direct", cutoff="auto",
                 cutoff_mode="auto", contraction_opt="greedy",
                 boundary_kwargs=None, full_update_kwargs=None,
                 regions="L", dmt_tolerance=1e-8, dmt_max_nfev=200,
                 dmt_max_map_elements=1000000, dmt_cache=True,
                 dmt_cache_max_elements=1000000, dmt_refine=True,
                 dmt_refine_method="slsqp", dmt_refine_sweeps=4,
                 dmt_objective_regions=None, dmt_objective_max_pair_growth=2.,
                 dmt_svd_mix_seeds=0, basis=None, environment="su",
                 pauli_weight=1., bp_iterations=3, bp_damping=0., bp_tol=1e-8,
                 protection=None, truncation=None, max_weighted_norm_ratio=None,
                 max_weighted_error_ratio=None, bp_schedule="global",
                 loop_correction=None, loop_sweeps=2, loop_max_elements=2**24,
                 loop_radius=0, trace_environment=None, su_gauges=None):
        from ..operators.pauli_pepo import PauliPEPO

        native = isinstance(state, PauliPEPO)
        weighted = mode in ("protected-svd", "weighted-svd")
        if trace_environment is not None and mode != "protected-svd":
            raise ValueError("trace_environment requires mode='protected-svd'")
        if mode == "protected-svd" and trace_environment is None:
            trace_environment = "bp"
        if trace_environment == "boundary-mps" and fit_mode != "direct":
            raise ValueError("trace_environment='boundary-mps' requires fit_mode='direct'")
        self.su_gauges = None
        if su_gauges is not None:
            if not weighted or "su" not in (environment, trace_environment):
                raise ValueError("su_gauges requires a weighted or protected SU environment")
            from ._pepo_protected import copy_su_gauges

            self.su_gauges = copy_su_gauges(state.network if native else state, su_gauges)
        if loop_correction is not None and not weighted:
            raise ValueError("loop_correction requires weighted-svd or protected-svd")
        if loop_correction != "plaquette" and loop_radius != 0:
            raise ValueError("loop_radius requires loop_correction='plaquette'")
        if loop_correction is None and loop_sweeps != 2:
            raise ValueError("loop_sweeps requires loop_correction")
        if (loop_correction is None and loop_max_elements != 2**24
                and trace_environment not in ("exact", "boundary-mps")):
            raise ValueError("loop_max_elements requires loop_correction or a joint trace environment")
        if native and not weighted:
            raise ValueError("PauliPEPO requires mode='protected-svd' or 'weighted-svd'")
        if max_weighted_norm_ratio is not None and mode != "protected-svd":
            raise ValueError("max_weighted_norm_ratio requires mode='protected-svd'")
        if max_weighted_error_ratio is not None and (
            mode != "protected-svd" or protection != "adaptive"
        ):
            raise ValueError("max_weighted_error_ratio requires protection='adaptive'")
        if bp_schedule != "global" and not weighted:
            raise ValueError("bp_schedule requires mode='protected-svd' or 'weighted-svd'")
        if bp_schedule == "local" and trace_environment != "bp" and environment == "su":
            raise ValueError("bp_schedule='local' requires trace or norm BP")
        if not native and not all(hasattr(state, name) for name in ("upper_ind", "lower_ind", "Lx", "Ly")):
            raise TypeError("state must be a two-dimensional PEPO")
        if not native and uses_symmray_arrays(state):
            raise NotImplementedError("PepoOptimizer currently requires dense PEPO arrays")
        if isinstance(chi, bool) or not isinstance(chi, Integral) or chi < 1:
            raise ValueError("chi must be a positive integer")
        if not weighted and mode not in {"svd", "simple-update", "full-update", "dmt"}:
            raise ValueError("mode must be 'svd', 'simple-update', 'full-update', 'dmt', "
                             "'weighted-svd' or 'protected-svd'")
        if weighted:
            from ._pepo_protected import ProtectedOptions

            if basis is None:
                basis = "real-pauli" if native else "computational"
            if mode == "protected-svd":
                protection = "pair" if protection is None else protection
                truncation = "optimized" if truncation is None else truncation
                if protection == "adaptive":
                    if max_weighted_norm_ratio is None:
                        max_weighted_norm_ratio = 1.05
                    if max_weighted_error_ratio is None:
                        max_weighted_error_ratio = 1.25
            elif protection is not None or truncation is not None:
                raise ValueError("protection and truncation require mode='protected-svd'")
            self._protected = ProtectedOptions(
                basis, environment,
                pauli_weight, bp_iterations, bp_damping, bp_tol, protection, truncation,
                max_weighted_norm_ratio, max_weighted_error_ratio, bp_schedule,
                loop_correction, loop_sweeps, loop_max_elements, loop_radius,
                trace_environment, boundary_chi,
            )
            if native and self._protected.basis != "real-pauli":
                raise ValueError("PauliPEPO input requires basis='real-pauli'")
            if regions != "L" or boundary_kwargs or full_update_kwargs:
                raise ValueError(f"{mode} does not accept regional or boundary options")
        elif (basis is not None or environment != "su" or pauli_weight != 1.
              or bp_iterations != 3 or bp_damping != 0. or bp_tol != 1e-8
              or protection not in (None, "pair") or truncation not in (None, "optimized")):
            raise ValueError("These options require mode='protected-svd' or 'weighted-svd'")
        if fit_mode not in {"direct", "dmrg"}:
            raise ValueError("fit_mode must be 'direct' or 'dmrg'")
        _patch_backend_string_namespace_key()
        self.state = state.copy()
        self.gates = list(gates) if gates is not None else []
        self.chi, self.mode = int(chi), mode
        self.boundary_chi, self.fit_mode = boundary_chi, fit_mode
        self.cutoff, self.cutoff_mode = cutoff, cutoff_mode
        self.contraction_opt = contraction_opt
        self.boundary_kwargs = dict(boundary_kwargs or {})
        self.full_update_kwargs = dict(full_update_kwargs or {})
        self.regions = regions
        self.dmt_tolerance, self.dmt_max_nfev = float(dmt_tolerance), int(dmt_max_nfev)
        self.dmt_max_map_elements = int(dmt_max_map_elements)
        if not isinstance(dmt_cache, bool):
            raise TypeError("dmt_cache must be a bool")
        if not isinstance(dmt_refine, bool):
            raise TypeError("dmt_refine must be a bool")
        if dmt_refine_method not in {"slsqp", "als"}:
            raise ValueError("dmt_refine_method must be 'slsqp' or 'als'")
        if (isinstance(dmt_refine_sweeps, bool) or not isinstance(dmt_refine_sweeps, Integral)
                or dmt_refine_sweeps < 1):
            raise ValueError("dmt_refine_sweeps must be a positive integer")
        if (isinstance(dmt_cache_max_elements, bool) or not isinstance(dmt_cache_max_elements, Integral)
                or dmt_cache_max_elements < 1):
            raise ValueError("dmt_cache_max_elements must be a positive integer")
        self.dmt_cache = dmt_cache
        self.dmt_refine = dmt_refine
        self.dmt_refine_method = dmt_refine_method
        self.dmt_refine_sweeps = int(dmt_refine_sweeps)
        if dmt_objective_regions is not None and (mode != "dmt" or not dmt_refine):
            raise ValueError("dmt_objective_regions requires mode='dmt' and dmt_refine=True")
        if isinstance(dmt_objective_regions, Mapping):
            dmt_objective_regions = dmt_objective_regions.items()
        self.dmt_objective_regions = (None if dmt_objective_regions is None
                                      else list(dmt_objective_regions))
        if dmt_objective_max_pair_growth is not None:
            if (isinstance(dmt_objective_max_pair_growth, bool)
                    or not math.isfinite(float(dmt_objective_max_pair_growth))
                    or float(dmt_objective_max_pair_growth) < 1.):
                raise ValueError("dmt_objective_max_pair_growth must be at least 1 or None")
            dmt_objective_max_pair_growth = float(dmt_objective_max_pair_growth)
        self.dmt_objective_max_pair_growth = dmt_objective_max_pair_growth
        if (isinstance(dmt_svd_mix_seeds, bool) or not isinstance(dmt_svd_mix_seeds, Integral)
                or not 0 <= dmt_svd_mix_seeds <= 8):
            raise ValueError("dmt_svd_mix_seeds must be an integer from 0 to 8")
        if dmt_svd_mix_seeds and (self.dmt_objective_regions is None or not dmt_refine):
            raise ValueError("dmt_svd_mix_seeds requires a weighted regional objective and refinement")
        self.dmt_svd_mix_seeds = int(dmt_svd_mix_seeds)
        self.dmt_cache_max_elements = int(dmt_cache_max_elements)
        if mode == "dmt":
            import numpy as np
            if any(not isinstance(t.data, np.ndarray) for t in state):
                raise NotImplementedError("PEPO DMT prototype requires NumPy arrays")
            if any(t.data.dtype != np.dtype("complex128") for t in state):
                raise NotImplementedError("PEPO DMT prototype requires complex128 tensors")
            if state.is_cyclic_x() or state.is_cyclic_y():
                raise NotImplementedError("PEPO DMT prototype requires open boundaries")
            if boundary_chi == "auto":
                self.boundary_chi = max(4, 2 * self.chi)
                boundary_chi = self.boundary_chi
            if boundary_chi is not None and (isinstance(boundary_chi, bool)
                    or not isinstance(boundary_chi, Integral) or boundary_chi < 1):
                raise ValueError("DMT boundary_chi must be a positive integer or None")
            if boundary_chi is None and boundary_kwargs:
                raise ValueError("DMT boundary_kwargs requires boundary_chi")
            if set(self.boundary_kwargs) - {"cutoff", "n_iter"}:
                raise ValueError("DMT boundary_kwargs supports cutoff and n_iter")
            bc = float(self.boundary_kwargs.get("cutoff", 0.))
            if not math.isfinite(bc) or bc < 0:
                raise ValueError("DMT boundary cutoff must be nonnegative")
            ni = self.boundary_kwargs.get("n_iter", 10)
            if isinstance(ni, bool) or not isinstance(ni, Integral) or ni < 1:
                raise ValueError("DMT boundary n_iter must be a positive integer")
            if fit_mode == "direct" and "n_iter" in self.boundary_kwargs:
                raise ValueError("DMT boundary n_iter applies only to dmrg fitting")
            if not (1e-14 < self.dmt_tolerance < 1) or self.dmt_max_nfev < 1 or self.dmt_max_map_elements < 1:
                raise ValueError("invalid DMT tolerance or solver/map limit")
        self._records = []
        self._physical = {}

    def _entries(self):
        entries = []
        for entry in self.gates:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("each gate must be a (gate, sites) pair")
            payload, sites = entry
            if len(sites) == 2 and all(isinstance(x, Integral) for x in sites):
                sites = (tuple(sites),)
            else:
                sites = tuple(tuple(site) for site in sites)
            if len(sites) not in (1, 2) or any(len(s) != 2 for s in sites):
                raise ValueError("gates must act on one or two 2D coordinate sites")
            if any(not (0 <= x < self.state.Lx and 0 <= y < self.state.Ly) for x, y in sites):
                raise ValueError("gate site is outside the PEPO")
            if len(sites) == 2 and sum(abs(a-b) for a, b in zip(*sites)) != 1:
                raise ValueError("two-site gates must act on adjacent sites")
            entries.append((payload, sites))
        return entries

    def run(self, *, physical_diagnostics=None):
        """Replay the stream, optionally measuring 'trace' or small-system 'dense' diagnostics."""
        self._records = []
        self._physical = {}
        entries = self._entries()
        weighted = self.mode in ("protected-svd", "weighted-svd")
        if physical_diagnostics is not None and (
            not weighted or physical_diagnostics not in ("trace", "dense")
        ):
            raise ValueError("Use 'trace' or 'dense' diagnostics in weighted-svd or protected-svd")
        if weighted:
            from ._pepo_protected import measure_physical, replay

            state, records, gauges = self.state, [], self.su_gauges
            if physical_diagnostics is not None:
                before = measure_physical(state, physical_diagnostics, self.contraction_opt)
            if entries:
                state, records, gauges = replay(
                    state, entries, self._protected, self.chi, self.cutoff, self.cutoff_mode, gauges
                )
            if physical_diagnostics is not None:
                after = (measure_physical(state, physical_diagnostics, self.contraction_opt)
                         if entries else before)
                self._physical = dict(initial_trace=before["trace"], **after)
                self._physical["trace_change"] = abs(after["trace"] - before["trace"])
                if physical_diagnostics == "dense":
                    norm = before["hs_norm"]
                    self._physical.update(
                        initial_hs_norm=norm,
                        hs_norm_ratio=after["hs_norm"] / norm if norm else None,
                    )
            self.state, self._records = state, records
            if self.su_gauges is not None:
                self.su_gauges = gauges
            return self.state
        if not entries:
            return self.state
        sample = next(iter(self.state)).data
        if ar.infer_backend(sample) == "cupy":
            _patch_unhashable_device_namespace_key()
        convert = infer_backend_converter_from_sample(sample)
        entries = [(convert(g), sites) for g, sites in entries]
        if self.mode == "dmt":
            from ._pepo_dmt import RegionalMapCache, compress_pair, l_regions

            if isinstance(self.regions, str):
                if self.regions != "L":
                    raise ValueError("regions must be 'L' or a sequence of coordinate regions")
                regions = l_regions((self.state.Lx, self.state.Ly))
            else:
                regions = [tuple(tuple(s) for s in region) for region in self.regions]
            if not regions:
                raise ValueError("DMT requires at least one protected region")
            valid_sites = set(self.state.gen_site_coos())
            if any(not region or len(set(region)) != len(region) or not set(region) <= valid_sites
                   for region in regions):
                raise ValueError("DMT regions must contain distinct lattice sites")
            regions = list(dict.fromkeys(tuple(sorted(region)) for region in regions))
            weighted = None
            if self.dmt_objective_regions is not None:
                weights = {}
                for region, weight in self.dmt_objective_regions:
                    region = tuple(tuple(s) for s in region)
                    if not region or len(set(region)) != len(region) or not set(region) <= valid_sites:
                        raise ValueError("DMT objective regions must contain distinct lattice sites")
                    weight = float(weight)
                    if not math.isfinite(weight) or weight < 0:
                        raise ValueError("DMT objective weights must be finite and nonnegative")
                    key = tuple(sorted(region))
                    weights[key] = weights.get(key, 0.) + weight
                    if not math.isfinite(weights[key]):
                        raise ValueError("DMT combined objective weight must be finite")
                weighted = [(r, w) for r, w in weights.items() if w > 0]
            work, records = self.state.copy(), []
            cache = RegionalMapCache(self.dmt_cache_max_elements) if self.dmt_cache else None
            for g, sites in entries:
                if len(sites) == 1:
                    gauges = {}
                    gate_simple(work, g, where=sites, gauges=gauges, renorm=False, inplace=True)
                    work.gauge_simple_insert(gauges)
                else:
                    work, record = compress_pair(work, g, sites, self.chi, regions,
                        tol=self.dmt_tolerance, max_nfev=self.dmt_max_nfev,
                        optimize=self.contraction_opt, max_map_elements=self.dmt_max_map_elements,
                        boundary_chi=self.boundary_chi, boundary_method=self.fit_mode,
                        boundary_cutoff=float(self.boundary_kwargs.get("cutoff", 0.)),
                        boundary_max_iterations=int(self.boundary_kwargs.get("n_iter", 10)),
                        map_cache=cache, refine=self.dmt_refine,
                        refine_method=self.dmt_refine_method, refine_sweeps=self.dmt_refine_sweeps,
                        objective_regions=weighted,
                        objective_max_pair_growth=self.dmt_objective_max_pair_growth,
                        svd_mix_seeds=self.dmt_svd_mix_seeds)
                    records.append(record)
                if cache is not None:
                    cache.invalidate(sites)
                    if len(sites) == 2:
                        record["map_cache"] = cache.report()
            self.state, self._records = work, records
        elif self.mode == "full-update":
            actions = []
            for g, sites in entries:
                actions.extend(((g, sites, "upper"), (ar.do("conj", g), sites, "lower")))
            optimizer = PepsOptimizer(
                self.state, actions, chi=self.chi, mode="full-update",
                boundary_chi=self.boundary_chi, fit_mode=self.fit_mode,
                boundary_kwargs=self.boundary_kwargs, full_update_kwargs=self.full_update_kwargs,
                contraction_opt=self.contraction_opt, boundary_convergence=False,
            )
            self.state = optimizer.run(fuse_pepo_legs=True, cutoff=self.cutoff,
                                       cutoff_mode=self.cutoff_mode)
            self._records = optimizer.get_step_records()
        elif self.mode == "svd":
            work = self.state.copy()
            for g, sites in entries:
                gauges = {}
                gate_simple(work, g, where=sites, gauges=gauges, max_bond=self.chi,
                            cutoff=self.cutoff, cutoff_mode=self.cutoff_mode,
                            renorm=False, inplace=True)
                work.gauge_simple_insert(gauges)
            self.state = work
        else:
            work, gauges = self.state.copy(), {}
            for g, sites in entries:
                gate_simple(work, g, where=sites, gauges=gauges, max_bond=self.chi,
                            cutoff=self.cutoff, cutoff_mode=self.cutoff_mode,
                            renorm=False, inplace=True)
            work.gauge_simple_insert(gauges)
            self.state = work
        return self.state

    def get_step_records(self):
        """Return full-update, DMT, weighted or protected records for the latest run."""
        return list(self._records)

    def get_physical_diagnostics(self):
        """Return independent measurements from the latest run, or an empty dict."""
        return self._physical.copy()
