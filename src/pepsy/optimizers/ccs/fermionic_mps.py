"""Charge-resolved fermionic cores coupled by the bonds of one open MPS."""

from copy import copy
from numbers import Real
import warnings

import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple
from pepsy.backends import backend_infer
from pepsy.tensors import Fermion, ps_to_mps

from ._fermion_covariance import fixed_sites, project_moments
from ._schedule import _read_steps
from .fermionic import FermionicCoreResult, FermionicCoreSimulator, _duration, _HubbardCircuit
from .fermionic_blocks import (
    _DEFAULT_ELEMENTS,
    _check_size,
    _layout,
    blocked_fermion_mps,
    blocked_fermion_operator,
)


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
    norm = _transfer(ket[0], bra[0], right[0])
    if not np.isfinite(norm) or norm.real <= 0:
        raise FloatingPointError("Fermionic MPS has zero or nonfinite norm.")

    size = sum(map(len, operators))
    joint = np.zeros((size, size), dtype=complex)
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

    joint /= norm.real
    if (
        not np.isfinite(joint).all()
        or max(abs(norm.imag / norm.real), abs(joint.imag).max()) > 1e-10
    ):
        raise FloatingPointError("Invalid complex fermionic occupation moments.")
    joint = joint.real + np.tril(joint.real, -1).T
    return joint.diagonal().copy(), joint, float(norm.real)


def _change(a, b):
    """Absolute change across physical observables and distinct-pair RMS."""
    delta = a.joint_occupations - b.joint_occupations
    pairs = delta[np.triu_indices(len(delta), k=1)]
    largest = max(
        np.max(np.abs(delta)),
        np.max(np.abs(a.covariance - b.covariance)),
        np.max(np.abs(a.spin_density - b.spin_density)),
        np.max(np.abs(a.spin_correlations - b.spin_correlations)),
    )
    return float(largest), float(np.sqrt(np.mean(pairs**2)))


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
    return FermionicCoreResult(a.sites, joint.diagonal().copy(), joint, info)


def _hybrid_mask(sim, overlap, mps_from):
    """Validate the physical circuit and select long-distance mode pairs."""
    if not isinstance(overlap, FermionicCoreSimulator):
        raise TypeError("overlap must be a FermionicCoreSimulator.")
    sites = sim.lattice.sites
    if (
        sites != overlap.lattice.sites
        or sim._initial != overlap._initial
        or sim.formula != overlap.formula
        or sim._layers != overlap._layers
        or not np.array_equal(sim._interaction, overlap._interaction)
    ):
        raise ValueError("MPS and overlap require the same ordered circuit and initial state.")
    width = overlap.core_size
    if {frozenset(e) for e in sim.lattice.edges} != {frozenset(e) for e in zip(sites, sites[1:])}:
        raise ValueError("Hybrid readout requires an open chain in site order.")
    if width == len(sites):
        raise ValueError("Use the full-sector result directly when core_size covers the chain.")
    if not all(
        tuple(range(i, i + width)) in overlap._weights for i in range(len(sites) - width + 1)
    ):
        raise ValueError("Hybrid readout requires the complete interval cover.")
    distance = normalize_integer(mps_from, name="mps_from")
    if not 1 <= distance <= width:
        raise ValueError("mps_from must lie between 1 and core_size.")
    positions = np.arange(2 * len(sites)) // 2
    return np.abs(positions[:, None] - positions) >= distance


def _hybrid_row(core, mps, mask, width, mps_from):
    """Switch connected moments, then enforce joint constraints on the whole chain."""
    n = core.occupations
    joint = core.joint_occupations.copy()
    joint[mask] = (mps.covariance + np.outer(n, n))[mask]
    n, joint, projection = project_moments(n, joint, preserve_doublons=True)
    info = dict(
        mps.info,
        estimator="hybrid",
        core_size=width,
        mps_from=mps_from,
        overlap=core.info,
        projection=projection,
    )
    return FermionicCoreResult(core.sites, n, joint, info)


def _rank_changes(current, previous):
    record = {}
    for s, rows in current.items():
        changes = [_change(a, b) for a, b in zip(rows, previous.get(s, ()))]
        record[s] = dict(
            peak_bonds=tuple(r.info["peak_step_bond"] for r in rows),
            max_change=max((d[0] for d in changes), default=None),
            pair_rms_change=max((d[1] for d in changes), default=None),
            layout_spread=_change(*rows)[0] if len(rows) == 2 else None,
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
    coarser charge sectors. The solver runs with complex128 NumPy blocks.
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
        self.fermion = Fermion(spinful=True, symmetry=symmetry, dtype="complex128")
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

    def hubbard_gates(self, dt, *, steps=1, fermion=None, format="mps"):
        """Export the unblocked circuit with this solver's symmetry by default."""
        return super().hubbard_gates(
            dt,
            steps=steps,
            fermion=self.fermion if fermion is None else fermion,
            format=format,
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
    ):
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
        if check_cutoff is not None and (
            isinstance(check_cutoff, bool)
            or not isinstance(check_cutoff, Real)
            or not 0 <= float(check_cutoff) < self.cutoff
        ):
            raise ValueError("check_cutoff must be nonnegative and strictly below cutoff.")
        return self._sweep(
            dt, steps, read_steps, lower_chis, alternate_blocks, atol, check_cutoff=check_cutoff
        )

    def run_hybrid(
        self,
        dt,
        *,
        overlap,
        mps_from,
        steps=1,
        read_steps=None,
        lower_chis=None,
        alternate_blocks=None,
        atol=1e-3,
    ):
        """Combine overlap moments and long-range MPS covariances on an open chain.

        Use the same circuit and state in both solvers. At site separations
        >= mps_from, replace the connected covariance by the MPS estimate.
        Project the combined moments while preserving all on-site probabilities.
        With two layouts each is projected separately before averaging.

        Return (hybrid estimates, report). The report retains the MPS and
        overlap results. Supply lower_chis as in run_convergence to measure
        rank sensitivity separately for both the MPS and hybrid estimates.
        Neither simulator's saved state or diagnostics are changed.
        """
        mask = _hybrid_mask(self, overlap, mps_from)
        return self._sweep(
            dt,
            steps,
            read_steps,
            lower_chis,
            alternate_blocks,
            atol,
            hybrid=(overlap, mask, int(mps_from)),
        )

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
        check_cutoff=None,
    ):
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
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

        def trial(chi, cutoff):
            series = []
            for blocks in layouts:
                sim = copy(self)
                sim.chi, sim.blocks, sim.cutoff = chi, blocks, cutoff
                series.append(sim.run_trajectory(dt, steps=steps, read_steps=reads))
            return {s: tuple(rows[s] for rows in series) for s in reads}

        previous, history = {}, {}
        if hybrid is not None:
            overlap, mask, distance = hybrid
            cores = copy(overlap).run_trajectory(dt, steps=steps, read_steps=reads)
            for step, r in cores.items():
                try:
                    fixed_sites(r.occupations, r.joint_occupations, preserve_doublons=True)
                except ValueError as exc:
                    raise ValueError(f"Invalid overlap at step {step}. {exc}") from exc
            prev_hybrid, hybrid_history = {}, {}
        for chi in chis:
            current = trial(chi, self.cutoff)
            history[chi] = _rank_changes(current, previous)
            previous = current
            if hybrid is not None:
                combined = {
                    s: tuple(
                        _hybrid_row(cores[s], r, mask, overlap.core_size, distance) for r in rows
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

    def run_trajectory(self, dt, *, steps=1, read_steps=None):
        """Return FermionicCoreResult at each requested step, by default the last."""
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        state = ps_to_mps(
            len(self._initial), fermion=self.fermion, occupations=self._initial, dtype="complex128"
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
        numbers = tuple(_numbers(self.fermion, self.blocks, self.max_elements))
        results = {}
        depth = 0
        peak = 1
        for step in reads:
            while depth < step:
                if period > 1:
                    start = depth % period * stride
                    opt.set_gates(stream[start : start + stride])
                opt.run(cutoff=self.cutoff, cutoff_mode="rsum2", stabilize_unitary=True)
                depth += 1
                rank = max(opt.p.bond_sizes(), default=1)
                if peak <= self.chi < rank:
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
            results[step] = FermionicCoreResult(self.lattice.sites, occupations, joint, info)
        self.optimizer = opt
        self.info = results[reads[-1]].info.copy()
        return results
