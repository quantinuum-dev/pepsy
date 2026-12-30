"""Charge-resolved fermionic cores coupled by the bonds of one open MPS."""

from numbers import Real
import warnings

import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import normalize_integer
from pepsy.backends import backend_infer
from pepsy.tensors import Fermion, ps_to_mps

from ._schedule import _read_steps
from .fermionic import FermionicCoreResult, _duration, _HubbardCircuit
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
        self.blocks, owner = _layout(blocks, len(self.lattice.sites))
        self.chi = normalize_integer(chi, name="chi")
        self.max_elements = normalize_integer(max_elements, name="max_elements")
        if self.chi < 1 or self.max_elements < 1:
            raise ValueError("chi and max_elements must be positive.")
        if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not 0 <= cutoff < 1:
            raise ValueError("cutoff must be in [0, 1).")
        self.cutoff = float(cutoff)
        self.fermion = Fermion(spinful=True, symmetry=symmetry, dtype="complex128")
        self._charge = self.fermion.total_charge(self._initial, spin_occupations=True)

        # Guard both the single-block embedding and every possible two-block
        # hop before allocating a grouped state or a gate.
        sizes = tuple(map(len, self.blocks))
        _check_size(4, max(sizes), self.max_elements)
        for layer in self._layers:
            for i, j, _, _ in layer:
                a, b = owner[i], owner[j]
                if a != b:
                    _check_size(4, sizes[a] + sizes[b], self.max_elements)
        self.optimizer = None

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
