"""Charge-resolved fermionic cores coupled by the bonds of one open MPS."""

from copy import copy
from itertools import groupby
from numbers import Real
from typing import TypedDict
import warnings

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple
from pepsy.backends import backend_infer, infer_backend_converter_from_sample
from pepsy.tensors import Fermion, ps_to_mps

from ._arrays import CoreArrays
from ._fermion_covariance import fixed_sites, project_moments
from ._schedule import _read_steps
from .fermionic import FermionicCoreResult, FermionicCoreSimulator, _duration, _HubbardCircuit
from .fermionic_blocks import (
    _DEFAULT_ELEMENTS,
    _check_size,
    _layout,
    _layout_cost,
    _place_blocks,
    blocked_fermion_mps,
    blocked_fermion_operator,
)


class _HybridCandidate(TypedDict):
    """One rank trial at a fixed time, with scores indexed by distance minus one."""

    chi: int
    mps_from: int
    scores: tuple[float, ...]
    checks: dict[str, float]
    max_change: float
    stable: bool


class AdaptiveHybridReport(TypedDict):
    """Selection history and original estimates, independent of fallback use."""

    by_step: dict[int, _HybridCandidate]
    history: dict[int, dict[int, _HybridCandidate]]
    atol: float
    stable_by_step: dict[int, bool]
    stable: bool
    check_cutoff: float | None
    overlap: dict[int, FermionicCoreResult]
    smaller_overlap: dict[int, FermionicCoreResult]
    mps: dict[int, FermionicCoreResult]
    hybrid: dict[int, FermionicCoreResult]
    fallback_steps: tuple[int, ...]


def _interfaces(value):
    if value is None:
        return None
    pair = normalize_integer_tuple(value, name="interface_chi")
    if len(pair) == 1:
        pair = pair * 2
    if len(pair) != 2 or min(pair) < 1:
        raise ValueError("Use one positive interface_chi or a left/right pair.")
    return pair


def _numbers(fermion, blocks, limit):
    """Lift once per block width, in physical up/down order."""
    numbers = tuple(fermion.observable(name) for name in ("number_up", "number_down"))
    by_width = {}
    for block in blocks:
        width = len(block)
        if width not in by_width:
            by_width[width] = tuple(
                blocked_fermion_operator(op, site, blocks, max_elements=limit)[0]
                for site in block
                for op in numbers
            )
        yield by_width[width]


def _transfer(ket, bra, env):
    # Contract the incoming environment first to avoid forming a chi**4
    # transfer matrix. Quimb and Symmray retain the graded leg ordering.
    if env is not None:
        ket = qtn.tensor_contract(env, ket, optimize="greedy")
    return qtn.tensor_contract(ket, bra, optimize="greedy")


def _close(left, right):
    if left is None:
        return right
    return qtn.tensor_contract(left, right, optimize="greedy")


def _moments(state, operators):
    """All normalized occupation pairs with one left sweep and cached right tails."""
    _, ket, bra = state.make_norm(return_all=True)
    right = [None] * state.L
    for i in reversed(range(1, state.L)):
        right[i - 1] = _transfer(ket[i], bra[i], right[i])
    norm = complex(_transfer(ket[0], bra[0], right[0]))
    if not np.isfinite(norm) or norm.real <= 0:
        raise FloatingPointError("Fermionic MPS has zero or nonfinite norm.")

    size = sum(map(len, operators))
    # Accumulate on the block device. Only the compact observable matrix
    # crosses to the NumPy result API used by the sector and hybrid solvers.
    sample = state[0].data.get_any_array()
    joint = ar.do("zeros", (size, size), like=sample, dtype="complex128")
    left, previous = None, []
    for i, numbers in enumerate(operators):
        k, b, ind = ket[i], bra[i], state.site_ind(i)
        # Each previous environment has exactly one number inserted to
        # the left. Pair it with a right insertion before advancing it.
        offset = len(previous)
        inserts = []
        for j, number in enumerate(numbers):
            p = offset + j
            measured = k.gate(number, ind)
            tail = _transfer(measured, b, right[i])
            joint[p, p] = _close(left, tail)
            for q, env in enumerate(previous):
                joint[p, q] = _close(env, tail)
            for q, other in enumerate(numbers[:j], offset):
                both = measured.gate(other, ind)
                joint[p, q] = _close(left, _transfer(both, b, right[i]))
            if i + 1 < state.L:
                inserts.append(_transfer(measured, b, left))
        if i + 1 < state.L:
            previous = [_transfer(k, b, env) for env in previous] + inserts
            left = _transfer(k, b, left)

    joint = ar.to_numpy(joint) / norm.real
    tol = max(1e-10, 64 * np.finfo(ar.get_dtype_name(sample)).eps)
    if (
        not np.isfinite(joint).all()
        or max(abs(norm.imag / norm.real), abs(joint.imag).max()) > tol
    ):
        raise FloatingPointError("Invalid complex fermionic occupation moments.")
    joint = joint.real + np.tril(joint.real, -1).T
    return joint.diagonal().copy(), joint, float(norm.real)


def _estimate(rows):
    if len(rows) == 1:
        return rows[0]
    # Combine raw moments of the two states. Averaging connected
    # correlations would lose fluctuations between the two layouts.
    a, b = rows
    joint = (a.joint_occupations + b.joint_occupations) / 2
    info = {
        k: a.info[k] for k in ("step", "time", "chi", "cutoff", "charge", "formula", "symmetry")
    }
    info.update(estimator="layout-mixture", components=(a.info, b.info))
    if a.info.get("estimator") == "hybrid":
        info.update(
            estimator="hybrid-mixture", core_size=a.info["core_size"], mps_from=a.info["mps_from"]
        )
        for key in (
            "mps_until",
            "bath_sites",
            "density_width",
            "density_max_change",
            "core",
            "core_chi",
            "interface_chi",
        ):
            if key in a.info:
                info[key] = a.info[key]
    return FermionicCoreResult(a.sites, joint.diagonal().copy(), joint, info)


def _matching_sector(sim, overlap, name="overlap"):
    if not isinstance(overlap, FermionicCoreSimulator):
        raise TypeError(f"{name} must be a FermionicCoreSimulator.")
    sites = sim.lattice.sites
    if (
        sites != overlap.lattice.sites
        or sim._initial != overlap._initial
        or sim.formula != overlap.formula
        or sim._layers != overlap._layers
        or not np.array_equal(sim._interaction, overlap._interaction)
    ):
        raise ValueError(f"MPS and {name} require the same ordered circuit and initial state.")


def _validate_overlap(sim, overlap, name="overlap"):
    """Require the full set of open intervals for each comparison width."""
    _matching_sector(sim, overlap, name)
    sites = sim.lattice.sites
    width = overlap.core_size
    sim._require_open_chain("Hybrid readout")
    if width == len(sites):
        raise ValueError("Use the full-sector result directly when core_size covers the chain.")
    if not all(
        tuple(range(i, i + width)) in overlap._weights for i in range(len(sites) - width + 1)
    ):
        raise ValueError(f"{name} requires the complete interval cover.")


def _hybrid_mask(sim, overlap, mps_from, mps_until):
    """Validate the physical circuit and select long-distance mode pairs."""
    _validate_overlap(sim, overlap)
    distance = normalize_integer(mps_from, name="mps_from")
    if not 1 <= distance <= overlap.core_size:
        raise ValueError("mps_from must lie between 1 and core_size.")
    positions = np.arange(2 * len(sim.lattice.sites)) // 2
    separations = np.abs(positions[:, None] - positions)
    if mps_until is None:
        return separations >= distance
    end = normalize_integer(mps_until, name="mps_until")
    if not distance <= end <= overlap.core_size:
        raise ValueError("mps_until must lie between mps_from and core_size.")
    return np.clip((separations - distance + 1) / (end - distance + 1), 0, 1)


def _splice(core, mps, mask):
    n = core.occupations
    joint = core.joint_occupations.copy()
    if mask.dtype == bool:
        joint[mask] = (mps.covariance + np.outer(n, n))[mask]
    else:
        # Hold the overlap means fixed while switching connected moments.
        joint += mask * (mps.covariance - core.covariance)
    return FermionicCoreResult(core.sites, n, joint, {})


def _hybrid_row(core, mps, mask, width, mps_from, mps_until=None):
    """Switch connected moments, then enforce joint constraints on the whole chain."""
    raw = _splice(core, mps, mask)
    n, joint, projection = project_moments(
        raw.occupations, raw.joint_occupations, preserve_doublons=True
    )
    info = dict(
        mps.info,
        estimator="hybrid",
        core_size=width,
        mps_from=mps_from,
        overlap=core.info,
        projection=projection,
    )
    if mps_until is not None:
        info["mps_until"] = int(mps_until)
    for key in ("bath_sites", "density_width", "density_max_change"):
        if key in core.info:
            info[key] = core.info[key]
    return FermionicCoreResult(core.sites, n, joint, info)


def _switch(core, smaller, triples, distances, limit):
    """Minimize the sum of observed squared changes on the two sides of a cut."""
    width_delta = core.covariance - smaller.covariance
    changes = [
        abs(a.covariance - b.covariance)
        for lo, hi in zip(triples, triples[1:])
        for a, b in zip(lo, hi, strict=True)
    ]
    if len(triples[-1]) == 2:
        a, b = triples[-1]
        changes.append(abs(a.covariance - b.covariance))

    # Binning once avoids forming a full matrix per candidate. The shorter
    # cover must have support on every separation assigned to the core.
    def costs(delta):
        return np.bincount(distances.ravel(), weights=delta.ravel() ** 2)

    near = costs(width_delta)
    far = costs(np.maximum.reduce(changes))
    score = np.cumsum(near)[:limit] + np.cumsum(far[::-1])[::-1][1 : limit + 1]
    if not np.isfinite(score).all():
        raise FloatingPointError("Nonfinite hybrid distance score.")
    # Resolve ties toward the wider coherent interval.
    return int(limit - np.argmin(score[::-1])), tuple(map(float, score))


def _adaptive_row(core, smaller, triples, distances, width, limit, tighter=None):
    distance, scores = _switch(core, smaller, triples, distances, limit)
    mask = distances >= distance

    def combine(rows):
        return tuple(_hybrid_row(core, row, mask, width, distance) for row in rows)

    # Hold the switch fixed for every check. Otherwise changing which
    # entries use the MPS can hide rank sensitivity or invent a jump.
    low, mid, high = map(combine, triples)

    def change(a, b):
        return max(x.compare(y)["max_error"] for x, y in zip(a, b, strict=True))

    # A narrower cover can have infeasible on-site probabilities. Use its
    # unprojected splice only as a sensitivity diagnostic, never as output.
    width_change = max(
        _splice(core, m, mask).compare(_splice(smaller, m, mask))["max_error"] for m in triples[-1]
    )
    checks = dict(
        width_change=width_change, previous_change=change(mid, low), rank_change=change(high, mid)
    )
    if len(high) == 2:
        checks["layout_spread"] = high[0].compare(high[1])["max_error"]
    if tighter is not None:
        tight = combine(tighter)
        checks["cutoff_change"] = change(high, tight)
        if len(tight) == 2:
            checks["tight_layout_spread"] = tight[0].compare(tight[1])["max_error"]
    return _estimate(high), dict(
        mps_from=distance, scores=scores, checks=checks, max_change=max(checks.values())
    )


def _adaptive_sweep(trial, chis, cores, narrower, width, limit, atol, check_cutoff):
    positions = np.arange(len(next(iter(cores.values())).occupations)) // 2
    distances = np.abs(positions[:, None] - positions)
    history, selected, estimates, sources = {}, {}, {}, {}
    recent = []
    for chi in chis:
        # Pending only shrinks, so both previous trials always contain
        # every step that still needs the two rank increments.
        pending = tuple(s for s in cores if s not in selected)
        if not pending:
            break
        current = trial(chi, None, pending)
        recent = [*recent[-2:], current]
        if len(recent) < 3:
            continue
        tighter = trial(chi, float(check_cutoff), pending) if check_cutoff is not None else {}
        history[chi] = {}
        for step in pending:
            result, record = _adaptive_row(
                cores[step],
                narrower[step],
                [t[step] for t in recent],
                distances,
                width,
                limit,
                tighter.get(step),
            )
            record.update(chi=chi, stable=record["max_change"] <= atol)
            history[chi][step] = record
            if record["stable"] or chi == chis[-1]:
                selected[step] = record
                estimates[step] = result
                sources[step] = _estimate(current[step])
    stable = {s: selected[s]["stable"] for s in cores}
    return {s: estimates[s] for s in cores}, dict(
        by_step={s: selected[s] for s in cores},
        history=history,
        atol=atol,
        stable_by_step=stable,
        stable=all(stable.values()),
        check_cutoff=check_cutoff,
        overlap=cores,
        smaller_overlap=narrower,
        mps={s: sources[s] for s in cores},
    )


def _rank_changes(current, previous):
    record = {}
    for s, rows in current.items():
        changes = [a.compare(b) for a, b in zip(rows, previous[s], strict=True)] if previous else []
        record[s] = dict(
            peak_bonds=tuple(r.info["peak_step_bond"] for r in rows),
            max_change=max((d["max_error"] for d in changes), default=None),
            pair_rms_change=max((d["pair_rmse"] for d in changes), default=None),
            layout_spread=rows[0].compare(rows[1])["max_error"] if len(rows) == 2 else None,
        )
    return record


def _rank_report(history, atol):
    chis = tuple(history)
    if len(chis) < 3:
        return None
    stable_by_step = {
        s: all(history[chi][s]["max_change"] <= atol for chi in chis[-2:])
        and (last["layout_spread"] or 0) <= atol
        for s, last in history[chis[-1]].items()
    }
    return dict(
        stable=all(stable_by_step.values()),
        stable_by_step=stable_by_step,
        atol=atol,
        history=history,
    )


class FermionicMpsSimulator(_HubbardCircuit):
    """Evolve spinful Hubbard blocks with a compressed quantum bath on each cut.

    Give the same Fock state, hopping parameters and ordered formula as
    FermionicCoreSimulator. Partition the resolved chain positions into
    contiguous blocks in order. A k-site block keeps its full 4**k basis.
    Native Symmray swap and SVD splits approximate the bonds between
    blocks. Symmray may keep a tied multiplet beyond the target chi.
    Internal gates are exact.

    The default U1U1 conserves both spin populations. U1, Z2Z2 and Z2 use
    coarser charge sectors. Pass a Pepsy to_backend converter for NumPy
    or Torch CPU/CUDA blocks. The default is NumPy complex128. Readouts
    are NumPy float64 arrays in both precisions.
    Each call starts fresh and publishes optimizer.p only after success.
    """

    def __init__(
        self,
        initial_state,
        *,
        blocks,
        chi,
        t,
        U,
        lattice=None,
        mapper=None,
        peierls_angle=0.0,
        formula="symmetric",
        symmetry="U1U1",
        cutoff=0.0,
        max_elements=_DEFAULT_ELEMENTS,
        to_backend=None,
    ):
        super().__init__(
            initial_state,
            t=t,
            U=U,
            lattice=lattice,
            mapper=mapper,
            peierls_angle=peierls_angle,
            formula=formula,
        )
        if len(self._initial) < 2:
            raise ValueError("The fermionic MPS requires at least two physical sites.")
        self.chi = normalize_integer(chi, name="chi")
        self.max_elements = normalize_integer(max_elements, name="max_elements")
        if self.chi < 1 or self.max_elements < 1:
            raise ValueError("chi and max_elements must be positive.")
        if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not 0 <= cutoff < 1:
            raise ValueError("cutoff must be in [0, 1).")
        self.cutoff = float(cutoff)
        # Resolve an explicit block converter once for the state, generated
        # gates and observables. Preserve the established CPU default even
        # when another simulator has installed a package-wide converter.
        arrays = CoreArrays("plus", np.asarray if to_backend is None else to_backend)
        self.fermion = Fermion(
            spinful=True, symmetry=symmetry, dtype=arrays.info["dtype"], to_backend=arrays.complex
        )
        self._charge = self.fermion.total_charge(self._initial, spin_occupations=True)
        self.blocks = self._checked_blocks(blocks)
        self.optimizer = None

    def _checked_blocks(self, blocks):
        blocks, owner = _layout(blocks, len(self.lattice.sites))
        # Guard both the single-block embedding and every possible two-block
        # hop before allocating a grouped state or a gate.
        sizes = tuple(map(len, blocks))
        _check_size(4, max(sizes), self.max_elements)
        for layer in self._layers:
            for i, j, _, _ in layer:
                a, b = owner[i], owner[j]
                if a != b:
                    _check_size(4, sizes[a] + sizes[b], self.max_elements)
        return blocks

    def backend_info(self):
        """Report the last grouped state, or its local array backend before a run."""
        if self.optimizer is not None:
            return self.optimizer.backend_info()
        return backend_infer(self.fermion.observable("number_up"))

    def to_backend(self, array):
        """Place a native fermionic gate on the MPS device, preserving its grading."""
        if not getattr(array, "fermionic", False) or str(array.symmetry) != self.fermion.symmetry:
            raise TypeError("Supply a native fermionic Symmray array with matching symmetry.")
        if backend_infer(array) == self.backend_info():
            return array
        sample = self.fermion.observable("number_up")
        if self.optimizer is not None:
            sample = self.optimizer.p[0].data
        return infer_backend_converter_from_sample(sample)(array)

    def hubbard_gates(self, dt, *, steps=1, fermion=None, format="mps"):
        """Export the unblocked circuit with this solver's symmetry by default."""
        return super().hubbard_gates(
            dt,
            steps=steps,
            fermion=self.fermion if fermion is None else fermion,
            format=format,
        )

    def optimize_blocks(self, dt, *, steps=1, pilot_chi=None, match_cost=True):
        """Return a fresh simulator and placement diagnostics for an open chain.

        Run a single-site MPS pilot and minimize the sum of observed local
        infidelities on the surviving cuts. Permute the existing block
        widths, preserving physical site order and the lifted gate limit.
        By default the estimated dense split work may not increase. Set
        match_cost=False to relax only this budget. The pilot uses no
        reference data. This heuristic does not bound observable
        errors or runtime. The original simulator and its state are unchanged.
        """
        dt, steps = _duration(dt, steps)
        sites = self.lattice.sites
        self._require_open_chain("Placement")
        if not isinstance(match_cost, bool):
            raise TypeError("match_cost must be boolean.")
        pilot = copy(self)
        pilot.chi = (
            self.chi if pilot_chi is None else normalize_integer(pilot_chi, name="pilot_chi")
        )
        if pilot.chi < 1 or steps < 1:
            raise ValueError("Use positive pilot_chi and steps.")
        pilot.blocks = pilot._checked_blocks([(i,) for i in range(len(sites))])
        pilot.run(dt, steps=steps)
        losses = np.zeros(len(sites) - 1)
        for event in pilot.optimizer.get_norm_events():
            if event["kind"] == "unitary_compression" and len(event["where"]) == 2:
                value = event["local_infidelity"]
                if not event["valid"] or value is None or not np.isfinite(value):
                    raise FloatingPointError("Invalid pilot compression loss.")
                losses[min(event["where"])] += max(0.0, float(value))
        chosen, before, after = _place_blocks(
            self.blocks, losses, self.max_elements, chi=self.chi if match_cost else None
        )
        result = copy(self)
        result.blocks = result._checked_blocks(chosen)
        result.optimizer, result.info = None, {}
        return result, dict(
            input_blocks=self.blocks,
            blocks=chosen,
            pilot_chi=pilot.chi,
            losses=tuple(map(float, losses)),
            input_cost=float(before),
            cost=float(after),
            input_split_work=_layout_cost(self.blocks, self.chi),
            split_work=_layout_cost(chosen, self.chi),
            match_cost=match_cost,
        )

    def run_convergence(
        self,
        dt,
        *,
        lower_chis,
        steps=1,
        read_steps=None,
        atol=1e-3,
        alternate_blocks=None,
        check_cutoff=None,
    ) -> tuple[dict[int, FermionicCoreResult], dict]:
        """Compare independent trajectories through this simulator's target chi.

        Return (highest-chi estimates by step, report). Supply at least two
        strictly increasing lower_chis. With alternate_blocks, run both layouts
        and return an equal mixture of their raw moments. Stability requires
        each layout's last two changes and the final layout spread to be within
        atol at every selected step. If supplied, 0 <= check_cutoff < cutoff
        repeats the highest rank with that tighter truncation. Both the cutoff
        changes and the tighter layout spread must then also pass. The returned
        estimates use the original cutoff. Compare with a reference separately
        for accuracy. The simulator's saved state and diagnostics are unchanged.
        """
        return self._sweep(
            dt, steps, read_steps, lower_chis, alternate_blocks, atol, check_cutoff=check_cutoff
        )

    def run_hybrid(
        self,
        dt,
        *,
        overlap,
        mps_from,
        mps_until=None,
        bath_sites=0,
        density_width=None,
        core=None,
        core_chi=None,
        interface_chi=None,
        steps=1,
        read_steps=None,
        lower_chis=None,
        alternate_blocks=None,
        atol=1e-3,
    ) -> tuple[dict[int, FermionicCoreResult], dict]:
        """Combine overlap moments and long-range MPS covariances on an open chain.

        Use the same circuit and state in both solvers. By default replace
        the connected covariance at separations >= mps_from. Set mps_until
        to ramp the MPS fraction linearly from zero at mps_from - 1 to one
        at mps_until. Positive bath_sites requests run_spin_bath for the
        short-range estimate. A larger density_width uses separate means
        while preserving short-range doublons. These options are experimental.
        Pass core and core_chi together to use run_embedded as the MPS
        source. An explicit interface_chi holds the two boundary caps fixed
        as lower_chis varies the bath rank. Otherwise they follow the bath.
        Project the combined moments while preserving all on-site probabilities.
        With two layouts each is projected separately before averaging.

        Return (hybrid estimates, report). The report retains the MPS and
        overlap results. Supply lower_chis as in run_convergence to measure
        rank sensitivity separately for both the MPS and hybrid estimates.
        Neither simulator's saved state or diagnostics are changed.
        """
        mask = _hybrid_mask(self, overlap, mps_from, mps_until)
        depth = normalize_integer(bath_sites, name="bath_sites")
        if depth < 0:
            raise ValueError("bath_sites must be nonnegative.")
        embedded = None
        if core is not None or core_chi is not None or interface_chi is not None:
            if core is None or core_chi is None:
                raise ValueError("Supply core and core_chi together.")
            core = normalize_integer_tuple(core, name="core", allow_scalar=False)
            embedded = (core, core_chi, _interfaces(interface_chi))
        return self._sweep(
            dt,
            steps,
            read_steps,
            lower_chis,
            alternate_blocks,
            atol,
            hybrid=(overlap, mask, int(mps_from), mps_until, depth, density_width),
            embedded=embedded,
        )

    def run_adaptive_hybrid(
        self,
        dt,
        *,
        overlap,
        smaller_overlap,
        lower_chis,
        steps=1,
        read_steps=None,
        alternate_blocks=None,
        atol=1e-3,
        check_cutoff=None,
        full_fallback=None,
    ) -> tuple[dict[int, FermionicCoreResult], AdaptiveHybridReport]:
        """Select a distance and the first stable rank at each readout (experimental).

        Compare two nested complete interval covers and at least three MPS
        ranks. If no rank passes, report the largest requested rank as
        unstable. An optional full-chain sector solver replaces unstable
        estimates only. Return (results by step, report). The report keeps
        the original hybrid, selected candidates in by_step, and the steps
        replaced in fallback_steps. Stability measures parameter sensitivity.
        A full fallback has exponential cost and uses its own precision.
        All solvers retain their previously published states.
        """
        _validate_overlap(self, overlap)
        _validate_overlap(self, smaller_overlap, "smaller_overlap")
        if smaller_overlap.core_size >= overlap.core_size:
            raise ValueError("smaller_overlap must have strictly smaller core_size.")
        if full_fallback is not None:
            _matching_sector(self, full_fallback, "full_fallback")
            n = len(self.lattice.sites)
            if full_fallback._weights != {tuple(range(n)): 1}:
                raise ValueError("full_fallback must cover the whole chain in one sector.")
        dt, steps = _duration(dt, steps)
        rows, report = self._sweep(
            dt,
            steps,
            read_steps,
            lower_chis,
            alternate_blocks,
            atol,
            adaptive=(overlap, smaller_overlap),
            check_cutoff=check_cutoff,
        )
        # Keep the selection available even if a caller filters the returned
        # mapping in place. The individual readouts remain shared.
        report["hybrid"] = rows.copy()
        report["fallback_steps"] = ()
        if full_fallback is not None and not report["stable"]:
            failed = tuple(s for s, ok in report["stable_by_step"].items() if not ok)
            # The full solver remains subject to its own amplitude cap.
            # Never substitute a full solve silently or count it as stable.
            fallback = copy(full_fallback).run_trajectory(dt, steps=steps, read_steps=failed)
            for result in fallback.values():
                result.info["fallback_for"] = "adaptive-hybrid"
            rows = {**rows, **fallback}
            report["fallback_steps"] = failed
        return rows, report

    def _sweep(
        self,
        dt,
        steps,
        read_steps,
        lower_chis,
        alternate_blocks,
        atol,
        *,
        hybrid=None,
        adaptive=None,
        embedded=None,
        check_cutoff=None,
    ):
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        if check_cutoff is not None and (
            isinstance(check_cutoff, bool)
            or not isinstance(check_cutoff, Real)
            or not 0 <= float(check_cutoff) < self.cutoff
        ):
            raise ValueError("check_cutoff must be nonnegative and strictly below cutoff.")
        if hybrid is not None and lower_chis is None:
            chis = (self.chi,)
        else:
            chis = normalize_integer_tuple(lower_chis, name="lower_chis", allow_scalar=False) + (
                self.chi,
            )
            if len(chis) < 3 or chis[0] < 1 or any(a >= b for a, b in zip(chis, chis[1:])):
                raise ValueError("Supply at least two increasing positive lower_chis below chi.")
        if (
            isinstance(atol, bool)
            or not isinstance(atol, Real)
            or not np.isfinite(atol)
            or atol <= 0
        ):
            raise ValueError("atol must be finite and positive.")
        layouts = [self.blocks]
        if alternate_blocks is not None:
            layouts.append(self._checked_blocks(alternate_blocks))
            if layouts[0] == layouts[1]:
                raise ValueError("alternate_blocks must differ from the original layout.")

        embeddings = {}
        if embedded is not None:
            for blocks in layouts:
                embeddings[blocks] = self._embedded_plan(blocks, *embedded)

        def trial(chi, cutoff, requested=reads):
            series = []
            for blocks in layouts:
                sim = copy(self)
                sim.chi, sim.blocks = chi, blocks
                sim.cutoff = self.cutoff if cutoff is None else cutoff
                if embedded is None:
                    series.append(sim.run_trajectory(dt, steps=steps, read_steps=requested))
                else:
                    series.append(sim._trajectory(dt, steps, requested, **embeddings[blocks]))
            return {s: tuple(rows[s] for rows in series) for s in requested}

        previous, history = {}, {}
        if hybrid is not None or adaptive is not None:
            if hybrid is not None:
                overlap, mask, distance, end, depth, density_width = hybrid
            else:
                overlap, depth, density_width = adaptive[0], 0, None
            opts = dict(steps=steps, read_steps=reads)
            if density_width is not None:
                opts["density_width"] = density_width
            if depth:
                cores = copy(overlap).run_spin_bath(dt, bath_sites=depth, **opts)
            else:
                cores = copy(overlap).run_trajectory(dt, **opts)
            for step, r in cores.items():
                try:
                    fixed_sites(r.occupations, r.joint_occupations, preserve_doublons=True)
                except ValueError as exc:
                    raise ValueError(f"Invalid overlap at step {step}. {exc}") from exc
            if adaptive is not None:
                small = adaptive[1]
                narrower = copy(small).run_trajectory(dt, steps=steps, read_steps=reads)
                return _adaptive_sweep(
                    trial,
                    chis,
                    cores,
                    narrower,
                    overlap.core_size,
                    small.core_size,
                    atol,
                    check_cutoff,
                )
            prev_hybrid, hybrid_history = {}, {}
        for chi in chis:
            current = trial(chi, self.cutoff)
            history[chi] = _rank_changes(current, previous)
            previous = current
            if hybrid is not None:
                combined = {
                    s: tuple(
                        _hybrid_row(cores[s], r, mask, overlap.core_size, distance, end)
                        for r in rows
                    )
                    for s, rows in current.items()
                }
                hybrid_history[chi] = _rank_changes(combined, prev_hybrid)
                prev_hybrid = combined
        estimates = {s: _estimate(rows) for s, rows in previous.items()}
        report = _rank_report(history, atol)
        if check_cutoff is not None:
            # Once the cutoff selects fewer states than all requested ranks,
            # raising chi alone can give an exactly flat but biased trajectory.
            tighter = trial(self.chi, float(check_cutoff))
            changes = _rank_changes(tighter, previous)
            before = report["stable_by_step"]
            report["cutoff_check"] = dict(
                cutoff=float(check_cutoff), by_step=changes, stable_before_check_by_step=before
            )
            report["stable_by_step"] = {
                s: before[s] and row["max_change"] <= atol and (row["layout_spread"] or 0) <= atol
                for s, row in changes.items()
            }
            report["stable"] = all(report["stable_by_step"].values())
        if hybrid is None:
            return estimates, report
        return {s: _estimate(rows) for s, rows in prev_hybrid.items()}, dict(
            mps=estimates,
            overlap=cores,
            mps_convergence=report,
            hybrid_convergence=_rank_report(hybrid_history, atol),
        )

    def run_embedded(self, dt, *, core, core_chi, interface_chi=None, steps=1, read_steps=None):
        """Evolve a high-rank contiguous core with two live MPS environments.

        Supply a sequence of contiguous physical positions forming complete
        blocks. Internal splits use core_chi. Boundary splits use interface_chi
        (a shared rank or a left/right pair), defaulting to the bath rank chi.
        All splits use the configured cutoff. With sufficient rank
        and zero cutoff, internal gates are exact. The default trajectory
        and the simulator's previously published state remain unchanged.
        """
        plan = self._embedded_plan(self.blocks, core, core_chi, _interfaces(interface_chi))
        return copy(self)._trajectory(dt, steps, read_steps, **plan)

    def run_self_consistent(
        self,
        dt,
        *,
        core,
        core_chi,
        interface_chi=None,
        work_factor=2,
        max_sweeps=16,
        rtol=1e-6,
        steps=1,
        read_steps=None,
    ):
        """Fit a single shared core and bath state after each full circuit step.

        Use the run_embedded ranks for the carried state. The temporary
        step target multiplies those caps by work_factor. A Schmidt sweep
        seeds alternating one-site overlap fits, allowing each side to
        respond to updated tensors on the other side. A single whole block
        may form the core. No independent density estimate enters the fit.

        fit_history reports the retained overlap and stopping test per step.
        If max_sweeps is reached, carry the last iterate and flag that step.
        Convergence of the fit does not certify accuracy of the evolution.
        The simulator's previously published state remains unchanged.
        """
        work_factor = normalize_integer(work_factor, name="work_factor")
        max_sweeps = normalize_integer(max_sweeps, name="max_sweeps")
        if work_factor < 2 or max_sweeps < 2:
            raise ValueError("work_factor and max_sweeps must both be at least two.")
        if isinstance(rtol, bool) or not isinstance(rtol, Real) or not 0 <= rtol < 1:
            raise ValueError("rtol must be in [0, 1).")
        plan = self._embedded_plan(self.blocks, core, core_chi, _interfaces(interface_chi))
        return copy(self)._trajectory(
            dt, steps, read_steps, **plan, fit=(work_factor, max_sweeps, float(rtol))
        )

    def _embedded_plan(self, blocks, core, core_chi, interface_chi):
        self._require_open_chain("Embedded evolution")
        core = normalize_integer_tuple(core, name="core", allow_scalar=False)
        inside = set(core)
        indices = [k for k, b in enumerate(blocks) if inside.issuperset(b)]
        if (
            not indices
            or len(core) >= len(self.lattice.sites)
            or core != tuple(i for b in blocks[indices[0] : indices[-1] + 1] for i in b)
        ):
            raise ValueError("Use one or more whole consecutive blocks and a nonempty bath.")
        core_chi = normalize_integer(core_chi, name="core_chi")
        if core_chi < self.chi:
            raise ValueError("core_chi must be at least chi.")
        return dict(
            core=core, inside=frozenset(indices), core_chi=core_chi, interface_chi=interface_chi
        )

    def run_trajectory(self, dt, *, steps=1, read_steps=None) -> dict[int, FermionicCoreResult]:
        """Return FermionicCoreResult at each requested step, by default the last."""
        return self._trajectory(dt, steps, read_steps)

    def _trajectory(
        self,
        dt,
        steps,
        read_steps,
        *,
        core=None,
        inside=None,
        core_chi=None,
        interface_chi=None,
        fit=None,
    ):
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        state = ps_to_mps(
            len(self._initial),
            fermion=self.fermion,
            occupations=self._initial,
            dtype=self.fermion.dtype.name,
            to_backend=self.fermion.to_backend,
        )
        # The mirrored chain alternates two different hopping orders. Lift
        # just one period and keep the same MPS across all readout times.
        period = 2 if self.formula == "mirrored" else 1
        gates = self.hubbard_gates(dt, steps=period) if reads[-1] else ()
        opt = blocked_fermion_mps(
            state,
            gates,
            self.blocks,
            chi=self.chi,
            max_elements=self.max_elements,
        )
        stream = opt.gate_stream
        stride = len(stream) // period
        if core is not None:
            interface_chi = interface_chi or (self.chi, self.chi)
            caps = [self.chi] * (len(self.blocks) - 1)
            first, last = min(inside), max(inside)
            caps[first:last] = [core_chi] * (last - first)
            if first:
                caps[first - 1] = interface_chi[0]
            if last < len(caps):
                caps[last] = interface_chi[1]
            caps = tuple(caps)
            factor = fit[0] if fit else 1

            # Partition each step in the gate period into consecutive runs.
            # Only the split budget changes. The physical time order and
            # the live canonical MPS must cross every interface intact.
            def budget(entry):
                # The open chain has only nearest-neighbor block hops.
                # A single-block gate does not split a virtual bond.
                sites = entry[1]
                if len(sites) == 2:
                    return factor * caps[min(sites)]
                return factor * (core_chi if inside.issuperset(sites) else self.chi)

            segments = [
                [
                    (cap, tuple(g))
                    for cap, g in groupby(stream[k * stride : (k + 1) * stride], budget)
                ]
                for k in range(period)
            ]
        history = []
        survival = 1.0
        numbers = tuple(_numbers(self.fermion, self.blocks, self.max_elements))
        results = {}
        depth = 0
        peak = 1
        for step in reads:
            while depth < step:
                if core is not None:
                    for cap, gates in segments[depth % period]:
                        opt.chi = cap
                        opt.set_gates(gates)
                        opt.run(cutoff=self.cutoff, cutoff_mode="rsum2", stabilize_unitary=True)
                else:
                    if period > 1:
                        start = depth % period * stride
                        opt.set_gates(stream[start : start + stride])
                    opt.run(cutoff=self.cutoff, cutoff_mode="rsum2", stabilize_unitary=True)
                depth += 1
                if fit:
                    from ._fermion_feedback import fit_step

                    # Installing a fitted state resets the optimizer's local
                    # norm log. Preserve preparation and fit loss separately.
                    working = opt.norm_diagnostics(include_history=False)["cumulative_fidelity"]
                    projected, record = fit_step(opt.p, caps, self.cutoff, *fit[1:], depth)
                    history.append(dict(step=depth, working_survival=working, **record))
                    survival *= working * record["fidelity"]
                    opt.set_p(projected)
                rank = max(opt.p.bond_sizes(), default=1)
                if core is not None and any(b > c for b, c in zip(opt.p.bond_sizes(), caps)):
                    warnings.warn(
                        f"At step {depth}, Symmray retained a multiplet above a requested "
                        "bond cap. Inspect bond_sizes and bond_caps.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                if core is None and peak <= self.chi < rank:
                    warnings.warn(
                        f"At step {depth}, Symmray retained a multiplet with bond dimension "
                        f"{rank} above chi={self.chi}. Inspect peak_step_bond.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                peak = max(peak, rank)
            # Native two-component charges use (down, up). Physical
            # occupations and the result arrays always use (up, down).
            charge = opt.p[0].data.symmetry.combine(*(t.data.charge for t in opt.p))
            if charge != self._charge:
                raise RuntimeError(f"Fermionic MPS changed charge from {self._charge} to {charge}.")
            occupations, joint, norm = _moments(opt.p, numbers)
            info = dict(
                estimator="mps",
                step=step,
                time=step * dt,
                formula=self.formula,
                blocks=self.blocks,
                symmetry=self.fermion.symmetry,
                charge=charge,
                chi=self.chi,
                cutoff=self.cutoff,
                bond_sizes=tuple(opt.p.bond_sizes()),
                peak_step_bond=peak,
                norm_squared=norm,
                compression_survival=opt.norm_diagnostics(include_history=False)[
                    "cumulative_fidelity"
                ],
                **opt.backend_info(),
            )
            if core is not None:
                info.update(
                    estimator="embedded-mps",
                    core=core,
                    core_chi=core_chi,
                    interface_chi=interface_chi,
                    bond_caps=caps,
                )
            if fit:
                info.update(
                    estimator="self-consistent-mps",
                    fit_history=tuple(history),
                    fit_converged=all(row["converged"] for row in history),
                    work_factor=fit[0],
                    max_sweeps=fit[1],
                    rtol=fit[2],
                    compression_survival=survival,
                )
            results[step] = FermionicCoreResult(self.lattice.sites, occupations, joint, info)
        self.optimizer = opt
        self.info = results[reads[-1]].info.copy()
        return results
