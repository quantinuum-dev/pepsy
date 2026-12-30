"""Bounded, backend-native gate fusion for dense exact replay.

Only small operators are assembled. The state is read once per fused block;
diagonal blocks use broadcasting, and dense blocks keep the contraction's
natural output ordering instead of transposing the whole state back.
"""

from dataclasses import dataclass
from importlib.util import find_spec
from math import isqrt

import autoray as ar
import numpy as np

from ...backends import infer_backend_converter_from_sample


_DENSE_QUBITS = 4
_DIAGONAL_QUBITS = 12
_AFFINE_PHASE_MIN_SIZE = 1 << 24
_BACKENDS = frozenset({"numpy", "torch", "cupy"})


def supports_batch(state):
    """Capability gate without coercing native symmetry or other backends."""
    return (
        not state.isfermionic()
        and all(ar.infer_backend(t.data) in _BACKENDS for t in state.tensors)
        and all(state.ind_size(ix) == 2 for ix in state.outer_inds())
    )


def tracks_grad(array):
    """A zero primal element can carry a reverse or forward Torch derivative."""
    if getattr(array, "requires_grad", False):
        return True
    if array is None or ar.infer_backend(array) != "torch":
        return False
    from torch.autograd.forward_ad import unpack_dual

    return unpack_dual(array).tangent is not None


def torch_transform_active(array):
    """Even constant intermediates can lack accessible storage inside torch.func."""
    if ar.infer_backend(array) != "torch":
        return False
    import torch

    # Use the same eager-execution guard as Pepsy's Torch linear algebra.
    active = getattr(torch._C, "_are_functorch_transforms_active", None)
    return active is not None and active()


def _can_inspect_gate(gate):
    # A structural zero may carry a tangent. Even an untracked gate can be
    # wrapped inside a transform, where exporting it to NumPy would fail.
    return not (tracks_grad(gate) or torch_transform_active(gate))


def _diagonal(gate):
    """Recognize structural zeros, never discard a small off-diagonal entry."""
    if not _can_inspect_gate(gate):
        return None
    size = isqrt(int(np.prod(gate.shape)))
    matrix = ar.do("reshape", gate, (size, size))
    if ar.infer_backend(matrix) == "torch":
        # NumPy export cannot represent Torch's lazy conjugate/negative bits.
        # Resolve only this tiny gate, never the full state.
        matrix = matrix.resolve_conj().resolve_neg()
    host = np.asarray(ar.to_numpy(matrix))
    off_diagonal = ~np.eye(size, dtype=bool)
    if np.any(host[off_diagonal] != 0):
        return None
    return ar.do("diagonal", matrix)


def _broadcast_diagonal(diagonal, inds, output_inds):
    """Align only a small operator, never transpose the full state."""
    order = tuple(ix for ix in output_inds if ix in inds)
    permutation = tuple(inds.index(ix) for ix in order)
    diagonal = ar.do("reshape", diagonal, (2,) * len(inds))
    if permutation != tuple(range(len(inds))):
        diagonal = ar.do("transpose", diagonal, permutation)
    return ar.do("reshape", diagonal, tuple(2 if ix in inds else 1 for ix in output_inds))


def _apply_dense(data, inds, gate, where):
    axes = tuple(inds.index(ix) for ix in where)
    k = len(where)
    matrix = ar.do("reshape", gate, (2,) * (2 * k))
    result = ar.do("tensordot", matrix, data, (tuple(range(k, 2 * k)), axes))
    # Indices, rather than data, record this permutation. Logical readout
    # already supplies explicit physical indices at the optimizer boundary.
    return result, (*where, *(ix for ix in inds if ix not in where))


@dataclass(frozen=True)
class ExactBatch:
    operator: object
    inds: tuple
    diagonal: bool
    locations: tuple
    bounded_cpu: bool = False

    def apply(self, tensor):
        """Apply the batch, updating owned data only in bounded CPU mode."""
        if self.bounded_cpu:
            if len(self.inds) != 1 or self.diagonal:
                raise ValueError("bounded Torch CPU exact batch has no two-qubit kernel")
            from ._exact_structured import apply_single_qubit_inplace

            data = apply_single_qubit_inplace(
                tensor.data,
                1 << (len(tensor.inds) - 1 - tensor.inds.index(self.inds[0])),
                ar.to_numpy(ar.do("reshape", self.operator, (2, 2))),
            )
            if data is not None:
                return
            raise ValueError("bounded Torch CPU exact batch has no one-qubit kernel")
        if self.diagonal:
            factor = _broadcast_diagonal(self.operator, self.inds, tensor.inds)
            tensor.modify(data=tensor.data * factor, left_inds=None)
        else:
            data, inds = _apply_dense(tensor.data, tensor.inds, self.operator, self.inds)
            tensor.modify(data=data, inds=inds, left_inds=None)


@dataclass(frozen=True)
class ExactStructuredBatch:
    """A long diagonal stream or same-pair parity block with a safe fallback."""

    kind: str
    operator: object
    inds: tuple
    diagonal: bool
    locations: tuple
    fallback: tuple
    bounded_cpu: bool = False

    def apply(self, tensor):
        from ._exact_structured import (
            apply_grouped_phase,
            apply_grouped_phase_two,
            apply_parity,
        )

        n = len(tensor.inds)
        if n > 63:
            result = None
        elif self.kind == "phase":
            supports, same, different = self.operator
            pairs = tuple(dict.fromkeys(zip(same, different)))
            groups = {}
            counts = [0] * len(pairs)
            for where, values in zip(supports, zip(same, different)):
                kind = pairs.index(values)
                counts[kind] += 1
                if len(where) == 1:
                    low = n - 1 - tensor.inds.index(where[0])
                    # All basis indices are below 2**63, so this shift
                    # contributes zero and leaves the vertex bit unchanged.
                    offset = 63
                else:
                    bit_a, bit_b = (
                        n - 1 - tensor.inds.index(ix) for ix in where
                    )
                    low, high = sorted((bit_a, bit_b))
                    offset = high - low
                key = (kind, offset)
                groups[key] = groups.get(key, 0) | (1 << low)
            # The two-class kernel reads one contiguous group range per
            # class, even when the original stream interleaves those classes.
            ordered = sorted(groups)
            offsets = np.asarray(tuple(key[1] for key in ordered), dtype=np.int32)
            masks = np.asarray(tuple(groups[key] for key in ordered), dtype=np.uint64)
            tables = tuple(
                np.asarray(
                    [values[0] ** (count - k) * values[1] ** k
                     for k in range(count + 1)],
                    dtype=same.dtype,
                )
                for values, count in zip(pairs, counts)
            )
            if len(tables) == 1:
                result = apply_grouped_phase(tensor.data, offsets, masks, tables[0])
            else:
                split = sum(key[0] == 0 for key in ordered)
                result = apply_grouped_phase_two(
                    tensor.data, offsets, masks, tables[0], tables[1], split
                )
        else:
            mask0, mask1 = (
                1 << (n - 1 - tensor.inds.index(ix)) for ix in self.inds
            )
            result = apply_parity(tensor.data, mask0, mask1, self.operator)

        if result is None:
            if self.bounded_cpu:
                raise ValueError("bounded Torch CPU exact batch has no structured kernel")
            for batch in _iter_basic_batches(self.fallback):
                batch.apply(tensor)
        else:
            tensor.modify(data=result, left_inds=None)


def _fuse(entries, inds, diagonal):
    if diagonal:
        operator = _broadcast_diagonal(entries[0][2], entries[0][1], inds)
        for _gate, where, values, _location in entries[1:]:
            operator = operator * _broadcast_diagonal(values, where, inds)
    elif len(entries) == 1:
        operator = entries[0][0]
    else:
        # Identity and all gate composition work are at most 16 x 16.
        convert = infer_backend_converter_from_sample(entries[0][0])
        operator = convert(np.eye(2 ** len(inds))).reshape((2,) * (2 * len(inds)))
        input_inds = tuple(("input", ix) for ix in inds)
        operator_inds = (*inds, *input_inds)
        for gate, where, _values, _location in entries:
            operator, operator_inds = _apply_dense(operator, operator_inds, gate, where)
        permutation = tuple(operator_inds.index(ix) for ix in (*inds, *input_inds))
        operator = ar.do("transpose", operator, permutation)
    return ExactBatch(operator, inds, diagonal, tuple(entry[3] for entry in entries))


def _iter_basic_batches(gate_entries, matrices=None, *, single_gate=False):
    """Existing bounded dense/diagonal fusion for formatted gate entries."""
    if single_gate:
        for gate, where, location in gate_entries:
            yield ExactBatch(gate, where, False, (location,), bounded_cpu=True)
        return
    entries = []
    inds = ()
    diagonal = False
    diagonals = {}
    for index, (gate, where, location) in enumerate(gate_entries):
        if id(gate) not in diagonals:
            matrix = None if matrices is None else matrices[index]
            if matrix is None:
                diagonals[id(gate)] = _diagonal(gate)
            elif np.any(matrix[~np.eye(matrix.shape[0], dtype=bool)] != 0):
                diagonals[id(gate)] = None
            else:
                diagonals[id(gate)] = ar.do(
                    "diagonal", ar.do("reshape", gate, matrix.shape)
                )
        values = diagonals[id(gate)]
        is_diagonal = values is not None
        combined = tuple(dict.fromkeys((*inds, *where)))
        limit = _DIAGONAL_QUBITS if is_diagonal else _DENSE_QUBITS
        if entries and (diagonal != is_diagonal or len(combined) > limit):
            yield _fuse(entries, inds, diagonal)
            entries, inds = [], ()
            combined = where
        entries.append((gate, where, values, location))
        inds, diagonal = combined, is_diagonal
    if entries:
        yield _fuse(entries, inds, diagonal)


def _structured_matrix(gate):
    """Inspect a tiny fixed matrix while preserving trainable gradients."""
    if not _can_inspect_gate(gate):
        return None
    elements = int(np.prod(gate.shape))
    if elements not in (4, 16):
        return None
    side = isqrt(elements)
    matrix = ar.do("reshape", gate, (side, side))
    if ar.infer_backend(matrix) == "torch":
        matrix = matrix.resolve_conj().resolve_neg()
    host = np.asarray(ar.to_numpy(matrix))
    return host if np.all(np.isfinite(host)) else None


def _phase_values(matrix):
    """Return bit-zero/bit-one values for diagonal Z or ZZ structure."""
    if matrix is None or np.any(
        matrix[~np.eye(matrix.shape[0], dtype=bool)] != 0
    ):
        return None
    diagonal = np.diag(matrix)
    if len(diagonal) == 2:
        return diagonal[0], diagonal[1]
    if diagonal[0] != diagonal[3] or diagonal[1] != diagonal[2]:
        return None
    return diagonal[0], diagonal[1]


def _compact_phase(entries, values):
    """Combine repeated diagonal supports without touching state-sized data."""
    factors = {}
    for (_gate, where, _location), pair in zip(entries, values):
        key = frozenset(where)
        if key in factors:
            original, same, different = factors[key]
            factors[key] = (original, same * pair[0], different * pair[1])
        else:
            factors[key] = (where, pair[0], pair[1])
    supports, same, different = zip(*factors.values())
    return supports, np.asarray(same), np.asarray(different)


def _parity_matrix(matrix):
    if matrix is None:
        return False
    return not (
        np.any(matrix[np.ix_((0, 3), (1, 2))] != 0)
        or np.any(matrix[np.ix_((1, 2), (0, 3))] != 0)
    )


def _structured_batch(kind, entries, matrices, *, phase_operator=None,
                      bounded_torch_cpu=False):
    fallback = tuple(entries)
    locations = tuple(entry[2] for entry in entries)
    if kind == "phase":
        operator = phase_operator
        inds = tuple(dict.fromkeys(ix for support in operator[0] for ix in support))
        diagonal = True
    else:
        inds = entries[0][1]
        dtype = np.result_type(*(matrix.dtype for matrix in matrices))
        total = np.eye(4, dtype=dtype)
        swap = np.array([0, 2, 1, 3])
        for entry, matrix in zip(entries, matrices):
            if entry[1] != inds:
                matrix = matrix[np.ix_(swap, swap)]
            total = matrix @ total
        operator = np.asarray(
            (total[0, 0], total[0, 3], total[1, 1], total[1, 2],
             total[2, 1], total[2, 2], total[3, 0], total[3, 3]),
            dtype=dtype,
        )
        diagonal = False
    return ExactStructuredBatch(kind, operator, inds, diagonal, locations,
                                fallback, bounded_cpu=bounded_torch_cpu)


def _two_class_worthwhile(entries, backend, state_size):
    """Favor one grouped pass only when it saves enough full-state passes."""
    support = set()
    passes = 0
    for _gate, where, _location in entries:
        combined = support | set(where)
        if len(combined) > _DIAGONAL_QUBITS:
            passes += 1
            support = set(where)
        else:
            support = combined
    passes += bool(support)
    if backend == "cupy":
        # The extra tiny host-to-device tables dominate smaller GPU states.
        return state_size >= 1 << 22 and passes >= 3
    return state_size >= 1 << 18 and (passes >= 3 or state_size >= 1 << 21)


def _iter_affine_or_basic_batches(entries):
    from ._exact_affine import affine_phase_batch, monomial_columns

    matrices = [_structured_matrix(gate) for gate, _, _ in entries]
    columns = [monomial_columns(matrix) for matrix in matrices]
    start = 0
    i = 0
    while i < len(entries):
        end = i
        while end < len(entries) and columns[end] is not None:
            end += 1
        if end - i >= 128:
            block = entries[i:end]
            block_columns = columns[i:end]
            supports = {ix for _, where, _ in block for ix in where}
            permutations = sum(np.any(rows != np.arange(len(rows))) for rows, _ in block_columns)
            if len(supports) > _DIAGONAL_QUBITS and permutations > 4 * len(supports):
                batch = affine_phase_batch(block, block_columns)
                if batch is not None:
                    yield from _iter_basic_batches(entries[start:i], matrices[start:i])
                    yield batch
                    start = end
        i = max(i + 1, end)
    yield from _iter_basic_batches(entries[start:], matrices[start:])


def iter_exact_batches(gates, locations, format_ind, *, backend=None,
                       state_size=0, bounded_torch_cpu=False, affine_phase_torch_cpu=False):
    """Fuse ordered gates, selecting structural kernels when worthwhile.

    Gate values and classifications are rebuilt on replay so mutable payloads
    and autodiff graphs never go stale. A control event ends this segment.
    """
    entries = []
    for gate, location in zip(gates, locations):
        if len(location) not in (1, 2):
            raise ValueError("Each gate location must have one or two sites.")
        entries.append((gate, tuple(format_ind(site) for site in location), location))

    structured = (backend == "cupy" or
                  (backend in {"numpy", "torch"} and find_spec("numba")))
    structured = structured and (backend != "torch" or bounded_torch_cpu)
    if affine_phase_torch_cpu and state_size >= _AFFINE_PHASE_MIN_SIZE:
        yield from _iter_affine_or_basic_batches(entries)
        return
    if not structured or state_size < 1 << 16:
        yield from _iter_basic_batches(entries)
        return

    inspected = {}
    matrices = []
    for gate, _where, _ in entries:
        key = id(gate)
        if key not in inspected:
            inspected[key] = _structured_matrix(gate)
        matrices.append(inspected[key])
    phase_values = [_phase_values(matrix) for matrix in matrices]
    basic_start = 0
    i = 0
    while i < len(entries):
        j = i
        sites = set()
        while j < len(entries) and phase_values[j] is not None:
            sites.update(entries[j][1])
            j += 1
        if len(sites) > _DIAGONAL_QUBITS:
            compacted = _compact_phase(entries[i:j], phase_values[i:j])
            value_classes = set(zip(compacted[1], compacted[2]))
            has_vertex = any(len(entry[1]) == 1 for entry in entries[i:j])
            profitable = (
                len(value_classes) == 1
                and (backend != "cupy" or not has_vertex)
            ) or (
                len(value_classes) in (1, 2)
                and _two_class_worthwhile(entries[i:j], backend, state_size)
            )
            if (
                profitable
                and np.all(np.isfinite(compacted[1]))
                and np.all(np.isfinite(compacted[2]))
            ):
                yield from _iter_basic_batches(
                    entries[basic_start:i], matrices[basic_start:i],
                    single_gate=bounded_torch_cpu,
                )
                yield _structured_batch(
                    "phase", entries[i:j], matrices[i:j],
                    phase_operator=compacted,
                    bounded_torch_cpu=bounded_torch_cpu,
                )
                i = basic_start = j
                continue

        pair = set(entries[i][1])
        j = i
        while (
            len(pair) == 2 and j < len(entries)
            and set(entries[j][1]) == pair
            and _parity_matrix(matrices[j])
        ):
            j += 1
        if j - i >= 2 and (any(phase_values[i:j]) or j - i >= 3 or state_size >= 1 << 18):
            yield from _iter_basic_batches(
                entries[basic_start:i], matrices[basic_start:i],
                single_gate=bounded_torch_cpu,
            )
            yield _structured_batch(
                "parity", entries[i:j], matrices[i:j],
                bounded_torch_cpu=bounded_torch_cpu,
            )
            i = basic_start = j
            continue
        i += 1

    yield from _iter_basic_batches(
        entries[basic_start:], matrices[basic_start:],
        single_gate=bounded_torch_cpu,
    )
