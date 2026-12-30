"""Compress an operator or ordered gates with simultaneous virtual-bond fits."""

from functools import cached_property
from math import prod

import cotengra as ctg

from ..._internal.validation import normalize_integer
from ...backends.config import _ensure_dense_backend_dispatch
from ...boundary.patches import PatchContract
from ...boundary._bond_patches import _contract_snapshot
from ...boundary._layered_bonds import LayeredBonds
from ...boundary._patch_geometry import _window_shapes
from ...bp._bond_als import fit_bond_maps
from ...bp._compression_utils import (
    enforce_bp_convergence_policy, prepare_working_network, resolve_d2bp_boundaries,
    validate_bp_convergence_policy,
)
from ...bp.gauges import gauge_all_simple
from ...operators.gates import _is_explicit_index_where, _normalize_where_arg_2d
from ..sweep.environments import uses_symmray_arrays
from ._strip_batch import layered_target
from ._timing import profile_run, timed_phase


class PatchUpdateMixin:
    """One synchronous compression per supplied operator or ordered gate queue."""

    @cached_property
    def _large_patch_optimizer(self):
        # On four-layer rectangles a single greedy path can open several
        # long seams at once. Search once per topology across time steps.
        return ctg.ReusableRandomGreedyOptimizer(max_repeats=16, parallel=False, seed=42)

    @timed_phase("target")
    def _layered_patch_target(self, pepo):
        if pepo is not None:
            network = pepo.apply(self.state, contract=False, compress=False)
        else:
            entries = []
            for gate, where, which in self.gates:
                if which is not None or _is_explicit_index_where(where):
                    return None
                sites = _normalize_where_arg_2d(where)
                if len(sites) == 2:
                    # A periodic seam is a direct virtual edge even though
                    # the coordinate distance is larger than one.
                    a, b = sites
                    if a == b or len(self.state[a].bonds(self.state[b])) != 1:
                        return None
                entries.append((gate, sites[0] if len(sites) == 1 else sites, None))
            network = layered_target(self.state, entries, gate_bond_factor=self._gate_bond_factor,
                                     require_strip=False)
        return LayeredBonds(self.state, network)

    @timed_phase("patch_boundary")
    def _patch_boundary(self, target, plan, bp_options, layers, warm, retry_iterations, policy):
        if layers is not None:
            messages, info = layers.solve(plan.optimize, bp_options, warm=warm,
                                          retry_iterations=retry_iterations)
            enforce_bp_convergence_policy(info, policy)
            return target, None, messages, info
        if plan.boundary == "bp":
            messages, info = resolve_d2bp_boundaries(
                target, None, {}, run_bp=True, bp_runner="plain", bp_opts=bp_options,
                bp_convergence=policy,
            )
            return target, None, messages, info
        core, gauges, info = gauge_all_simple(target, **plan.su_options)
        return core, gauges, None, {k: info[k] for k in ("converged", "iterations", "max_sdiff")}

    @timed_phase("patch_environments")
    def _patch_environments(self, plan, core, gauges, messages, bonds, layers, maps=None):
        if maps is not None:
            def reopen(t, ix):
                return layers.project_site(t, maps, plan.optimize, reopen=ix)

            return _contract_snapshot(plan, core, bonds, {}, messages, True, reopen=reopen)
        return plan.contract_bonds(core, bonds=bonds, gauges=gauges, messages=messages, layers=layers)

    @timed_phase("patch_als")
    def _patch_als(self, work, envs, messages, steps, batch_size, layers, maps=None):
        return fit_bond_maps(work, envs, messages, self.chi, steps, batch_size,
                             initial_maps=maps,
                             site_sizes=layers.site_sizes if layers is not None else None)

    @timed_phase("patch_projection")
    def _patch_project(self, work, maps, layers, optimize):
        if layers is not None:
            return layers.project(maps, optimize)
        # All maps refer to the same frozen snapshot. Adjacent bonds
        # act on distinct axes even when both reach the same site.
        for ix, (left, right) in maps.items():
            a, b = (t for t in work.tensor_map if t in work.ind_map[ix])
            work.tensor_map[a].gate_(left.T, ix)
            work.tensor_map[b].gate_(right, ix)
        return work

    @profile_run
    def run_patch(self, pepo=None, *, window_shape=None, max_region_size=None, boundary=None, steps=5,
                  batch_size=32, su_options=None, bp_options=None, optimize=None,
                  warm_start=False, retry_iterations=0, bp_convergence="ignore", correction=False,
                  reset_traces=True, timing=False, timing_sync_device=False):
        """Fit maps on every oversized bond from one frozen SU or BP snapshot.

        Pass a PEPO to apply it to the current PEPS, or omit it to apply
        the entire queue in input order. An empty queue compresses the current
        state. A PEPO defaults to grouped-site BP and stays separate from
        the PEPS until the final projection. Explicit SU materializes the
        product. Gate queues default to SU. No global norm or fidelity
        contraction is performed.

        Use ``window_shape=(2, 3)`` for one orientation or
        ``window_shape=((2, 3), (3, 2))`` for a single inclusion-exclusion
        expansion over both orientations. Use ``max_region_size`` instead
        of windows for connected covers. Layered BP supports transported
        warm starts, a bounded damped retry, and one optional synchronous
        refit with projected neighbors. The layer is applied only once.
        """
        del timing, timing_sync_device
        steps = normalize_integer(steps, name="steps")
        if steps < 1:
            raise ValueError("steps must be positive")
        retry_iterations = normalize_integer(retry_iterations, name="retry_iterations")
        if retry_iterations < 0:
            raise ValueError("retry_iterations must be nonnegative")
        if not isinstance(warm_start, bool) or not isinstance(correction, bool):
            raise TypeError("warm_start and correction must be booleans")
        policy = validate_bp_convergence_policy(bp_convergence)
        if max_region_size is not None and window_shape is not None:
            raise ValueError("Choose either window_shape or max_region_size")
        if boundary is None:
            boundary = "bp" if pepo is not None else "su"
        if boundary not in ("su", "bp"):
            raise ValueError("boundary must be 'su' or 'bp'")
        if boundary == "su":
            if bp_options is not None or policy != "ignore":
                raise ValueError("bp_options and bp_convergence require boundary='bp'")
            su_options = {"schedule": "batched", "batch_size": batch_size, **(su_options or {})}
            if su_options.get("max_iterations", 2) < 1:
                raise ValueError("SU requires at least one gauge sweep")
        if uses_symmray_arrays(self.state, pepo) or self.state.backend not in ("numpy", "torch", "jax"):
            raise TypeError("run_patch requires dense NumPy, Torch or JAX arrays")
        _ensure_dense_backend_dispatch(self.state.backend)
        layers = None
        if pepo is not None:
            if not hasattr(self.state, "site_ind"):
                raise TypeError("A PEPO step requires a PEPS input")
            self._validate_pepo(pepo)
            if boundary == "bp":
                layers = self._layered_patch_target(pepo)
        elif (boundary == "bp" and self.gates and hasattr(self.state, "site_ind")
              and self.which is None and not self.gate_kwargs and not self.target_gate_kwargs):
            layers = self._layered_patch_target(None)
        if layers is None and (correction or warm_start or retry_iterations):
            raise ValueError("correction, warm_start and retry_iterations require layered BP")
        if layers is not None:
            target = self.state
        elif pepo is None:
            target = self._build_batch_target(
                self.state, self.gates, cutoff=0., cutoff_mode="rsum2", gate_kwargs=None,
            )
        else:
            target = pepo.apply(self.state, contract=True, compress=False)
            # Quimb assigns fresh tensor IDs at every application. Restore
            # stable IDs before building a cover for repeated time steps.
            target.make_tids_consecutive()
        if target.num_tensors != self.state.num_tensors:
            raise ValueError("run_patch requires one contracted tensor per site")
        if max_region_size is None:
            if window_shape is None:
                window_shape = min(2, target.Lx), min(2, target.Ly)
            shapes = _window_shapes(window_shape, 2)
            window_shape = shapes[0] if len(shapes) == 1 else shapes
            large = any(prod(shape) > 6 for shape in shapes)
        else:
            max_region_size = normalize_integer(max_region_size, name="max_region_size")
            large = max_region_size >= 4
        if optimize is None:
            optimize = self._large_patch_optimizer if layers is not None and large else "greedy"
        config = dict(boundary=boundary, batch_size=batch_size, optimize=optimize, su_options=su_options)
        if max_region_size is None:
            periodic = (target.is_cyclic_x(), target.is_cyclic_y())
            plan = PatchContract.from_sliding_windows(target, window_shape, periodic=periodic, **config)
        else:
            plan = PatchContract.from_connected_regions(target, max_region_size, **config)
        previous = getattr(self, "_patch_plan", None)
        if (previous is not None and plan.patches == previous.patches
                and plan._connected_incidence == previous._connected_incidence
                and plan.boundary == previous.boundary and plan.optimize == previous.optimize
                and plan.batch_size == previous.batch_size and plan.su_options == previous.su_options):
            plan = previous
        self._patch_plan = plan
        target_bond = max(layers.sizes.values(), default=1) if layers is not None else self._max_bond(target)
        work, info, maps, costs, sizes = target, None, {}, {}, ()
        next_seed = correction_info = None
        if target_bond > self.chi:
            warm = getattr(self, "_patch_warm", None) if warm_start else None
            core, gauges, messages, info = self._patch_boundary(
                target, plan, bp_options, layers, warm, retry_iterations, policy,
            )
            size = layers.sizes.__getitem__ if layers is not None else core.ind_size
            bonds = [ix for ix in core.inner_inds() if size(ix) > self.chi]
            envs = self._patch_environments(plan, core, gauges, messages, bonds, layers)
            work = (prepare_working_network(core, gauges, input_mode="su_core")[0]
                    if gauges is not None else core)
            maps, costs, sizes = self._patch_als(work, envs, messages, steps, plan.batch_size, layers)
            del envs
        work = self._patch_project(work, maps, layers, optimize)
        if maps and correction:
            # Freeze the provisional PEPS. For each edge undo only its two
            # endpoint maps, then fit all replacements before writing any.
            opts = dict(bp_options or {})
            opts.pop("init_messages", None)
            seed = layers.transport(messages, maps) if info["converged"] else None
            _, _, caps, second = self._patch_boundary(
                work, plan, opts, LayeredBonds(work, work), seed, retry_iterations, policy,
            )
            envs = self._patch_environments(plan, work, None, caps, bonds, layers, maps)
            maps, errors, batches = self._patch_als(target, envs, None, steps, plan.batch_size, layers, maps)
            work = self._patch_project(target, maps, layers, optimize)
            correction_info = dict(boundary_info=second, bond_costs=errors, als_batch_sizes=batches)
        if maps and warm_start and info["converged"]:
            next_seed = layers.transport(messages, maps)
        if reset_traces:
            self._reset_traces()
        self.set_state(work)
        self._patch_warm = next_seed
        self._strip_guess_boundaries = None
        record = dict(
            step=len(self.step_records) + 1, mode="patch", boundary=boundary,
            max_region_size=max_region_size, correction=correction_info,
            target_representation="pepo" if pepo is not None else "gates" if self.gates else "state",
            window_shape=window_shape, num_windows=len(plan.patches), layered=layers is not None,
            batch_size=1 if pepo is not None else len(self.gates),
            target_max_bond=target_bond, compressed_bonds=len(maps), boundary_info=info,
            als_batch_sizes=sizes, bond_costs=costs, steps=steps,
        )
        self.step_records.append(record)
        self.last_result = {**record, "state": self.state, "bond_maps": maps}
        return self.state
