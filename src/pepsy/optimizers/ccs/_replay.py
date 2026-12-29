"""Ordered gate replay on independent coherent cores and their environments."""

from math import prod

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from pepsy.backends import backend_infer
from pepsy.operators.circuit_lightcone import _prepare_qubit_gates, _qubit_support

from ..mps._exact_batch import iter_exact_batches
from ..mps._streams import (
    _contains_symbolic_gate,
    _has_symbolic_descriptor,
    _prepare_gate_stream,
    _symbolic_rotation_name,
    _wrap_single_descriptor,
)
from ..noise import compile_trajectory_stream
from ._arrays import snapshot
from ._evolution import moments, product_vector


def product_kets(state, size):
    """Read a dense bond-one MPS in chain order without expanding it."""
    if state.L != size or state.cyclic or state.isfermionic():
        raise ValueError("Use an open qubit product MPS with one tensor per lattice site.")
    if backend_infer(state)["backend"] not in ("numpy", "torch"):
        raise TypeError("OC-CCS requires dense NumPy or Torch MPS tensors.")
    vectors = []
    for i in range(size):
        tensor = state[i]
        if tensor.ind_size(state.site_ind(i)) != 2 or prod(tensor.shape) != 2:
            raise ValueError("OC-CCS requires a bond-one qubit product MPS.")
        vectors.append(tensor.data.reshape(2))
    # A bond-one gauge can move an arbitrary scalar between neighboring
    # sites. Check all norms with a single read from the state device.
    kets = ar.do("stack", vectors)
    norms = ar.do("linalg.norm", kets, axis=1, keepdims=True)
    if not ar.do("all", ar.do("isfinite", norms) & (norms > 0)):
        raise ValueError("Product MPS tensors must be finite and nonzero.")
    return kets / norms


def _zz_phase(entry, gate, index, arrays):
    """Coefficient of ZZ in exp(-i phase ZZ), before mean-field reduction."""
    # A named rotation supplies the generator even beyond a full turn.
    # A matrix alone determines only its principal phase.
    spec = entry[0] if _has_symbolic_descriptor(entry) else entry
    if isinstance(spec[0], str):
        name, embedded = _symbolic_rotation_name(spec[0])
        if name == "rzz" or (name == "rot" and "".join(str(spec[2]).upper().split()) == "ZZ"):
            angle = spec[1] if embedded is None else embedded
            return arrays.real(angle, "RZZ angle").reshape(()) / 2
    matrix = gate.reshape(4, 4)
    # Unitarity has already been checked at the supplied gate precision.
    odd = matrix[1, 1]
    expected = ar.do("diag", ar.do("stack", (odd.conj(), odd, odd, odd.conj())))
    if not ar.do("all", abs(matrix - expected) <= 32 * np.finfo(ar.get_dtype_name(matrix)).eps):
        raise ValueError(f"Mean-field interaction at entry {index} requires an RZZ gate.")
    return arrays.real(ar.do("angle", odd), "RZZ phase")


def prepare_queue(gates, size, coordinates, bath, regions, arrays):
    """Use the same symbolic grammar, support order and unitary checks as DMT."""
    if gates is None:
        return ()
    raw = compile_trajectory_stream(_wrap_single_descriptor(gates))
    # Validate each rotation at the precision at which it was generated.
    # Casting a float32 rotation up first would impose a float64 tolerance.
    plan = _prepare_gate_stream(raw)
    entries = []
    for i, (entry, kind) in enumerate(zip(plan.entries, plan.event_types, strict=True)):
        if kind != "gate" or not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"OC-CCS entry {i} must be a unitary gate.")
        gate, where = entry
        if not hasattr(gate, "shape"):
            raise ValueError(f"OC-CCS entry {i} must be a single dense matrix.")
        if not _contains_symbolic_gate(raw.entries[i]) or (
            arrays.info["backend"] == "numpy" and ar.infer_backend(gate) != "numpy"
        ):
            arrays.check_gate(gate, i)
        if coordinates is not None:
            from ..dmt._fit import _chain_support

            where = _chain_support(where, coordinates, "gate sites", allow_scalar=True)
        where = _qubit_support(where, size, "gate sites")
        if len(where) > 2:
            raise ValueError("OC-CCS accepts one- or two-qubit gates.")
        entries.append((gate, where))

    checked = _prepare_qubit_gates(size, entries)
    queue = []
    projected = {}
    constants = {}
    for i, (gate, where) in enumerate(checked):
        # The light-cone validator intentionally detaches its Torch copy.
        # Keep the validated shape but take trainable data from the source.
        source = entries[i][0]
        if getattr(source, "requires_grad", False):
            gate = snapshot(source.reshape(gate.shape))
        phase = None
        if len(where) == 2 and bath.mean_field:
            if where not in projected:
                projected[where] = bath.requires_projection(*where, regions)
            if projected[where]:
                phase = _zz_phase(raw.entries[i], gate, i, arrays)
        # Intern immutable host gates before placement. Identical local
        # circuits can then share one replay without comparing device data.
        if isinstance(gate, np.ndarray):
            key = (gate.dtype, gate.shape, gate.tobytes())
            if key not in constants:
                constants[key] = arrays.complex(gate)
            gate = constants[key]
        else:
            gate = arrays.complex(gate)
        queue.append((gate, where, phase))
    return tuple(queue)


def _compile(queue, region, backend, grouped=False):
    """Batch contiguous internal gates, stopping at each bath operation."""
    gates, sites = [], []
    # Structured CPU kernels assume an all-qubit tensor. Ordinary exact
    # batches also accept an arbitrary untouched leading index.
    size = 0 if grouped else 1 << len(region)
    for gate, where, phase in queue:
        if all(i in region for i in where):
            gates.append(gate)
            sites.append(where)
            continue
        if gates:
            yield from iter_exact_batches(gates, sites, int, backend=backend, state_size=size)
            gates, sites = [], []
        yield gate, where, phase
    if gates:
        yield from iter_exact_batches(gates, sites, int, backend=backend, state_size=size)


def replay(region, previous, initial, queue, steps, accum, weight, environment, group=None):
    """Stage one core without modifying the vectors retained by the caller."""
    n = len(region)
    state = product_vector(initial, region) if previous is None else previous

    def record(readout, sample):
        if group is None:
            readout.add(region, weight, *sample)
        else:
            readout.add_batch(group, weight, *sample)

    if steps == 0 or not queue:
        sample = moments(state, n)
        for readout in accum.values():
            record(readout, sample)
        return state
    if 0 in accum:
        record(accum[0], moments(state, n))
    if previous is not None and group is None:
        state = snapshot(previous)

    # Exact batches may permute tensor axes. Restore low-bit-first order
    # before reading a boundary moment or publishing a core snapshot.
    inds = tuple(reversed(region))
    shape = (2,) * n
    if group is not None:
        inds = (-1, *inds)
        shape = (len(group), *shape)
    flat = state.shape
    tensor = qtn.Tensor(state.reshape(shape), inds=inds)
    plan = tuple(_compile(queue, region, ar.infer_backend(state), group is not None))
    for step in range(1, steps + 1):
        for op in plan:
            if not isinstance(op, tuple):
                op.apply(tensor)
                continue
            gate, where, phase = op
            if len(where) == 1:
                environment.single(where[0], gate)
            elif phase is not None:
                state = tensor.transpose(*inds).data.reshape(-1)
                state = environment.interact(state, ((*where, phase),))
                tensor.modify(data=state.reshape(shape), inds=inds)
        if step in accum or step == steps:
            state = tensor.transpose(*inds).data.reshape(flat)
            if step in accum:
                record(accum[step], moments(state, n))
    return state
