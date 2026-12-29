"""Size buckets and forward workspace estimates for independent core solves."""

import os
from collections import Counter, defaultdict
from dataclasses import dataclass

from pepsy._internal.validation import is_strict_integer
from pepsy.backends._memory import available_device_memory


def validate_controls(batch_size, memory_budget, cuda_fusion):
    if not (is_strict_integer(batch_size) and batch_size > 0) and batch_size != "auto":
        raise ValueError("batch_size must be 'auto' or a positive integer.")
    if (
        memory_budget is not None
        and memory_budget != "auto"
        and (not is_strict_integer(memory_budget) or memory_budget <= 0)
    ):
        raise ValueError("memory_budget must be 'auto', None, or a positive integer of bytes.")
    if not isinstance(cuda_fusion, bool):
        raise TypeError("cuda_fusion must be a bool.")


def _budget(sim):
    if sim.memory_budget != "auto":
        return None if sim.memory_budget is None else int(sim.memory_budget)
    free = available_device_memory(sim._arrays.sample)
    if free is None and sim.backend_device == "cpu":
        try:
            pages, size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            if pages < 0 or size <= 0:
                return None
            free = pages * size
        except (ValueError, OSError, AttributeError):
            return None
    return None if free is None else int(free) // 2


def _cut_multiplicity(region, neighbors):
    outside = Counter(j for i in region for j, _ in neighbors[i] if j not in region)
    return max(outside.values(), default=0), sum(v > 1 for v in outside.values())


def _compiled_elements(q, gates):
    """Bound the fused operators retained for one replay, shared by all rows."""
    from ..mps._exact_batch import _DENSE_QUBITS, _DIAGONAL_QUBITS

    if not gates:
        return 0

    # A block spanning k sites needs at least ceil(k / 2) input gates.
    # The largest allowed block maximizes storage per input gate.
    def bound(limit, dense):
        k = min(q, 2 * gates, limit)
        size = 1 << (2 * k if dense else k)
        return (gates * size) // ((k + 1) // 2)

    return max(bound(_DENSE_QUBITS, True), bound(_DIAGONAL_QUBITS, False))


@dataclass(frozen=True)
class Plan:
    batches: tuple
    ordered: frozenset
    summary: dict


def plan_execution(sim, readouts, queue=None):
    """Plan before allocating states. The largest bucket sets peak scratch."""
    validate_controls(sim.batch_size, sim.memory_budget, sim.cuda_fusion)
    n = len(sim.lattice.sites)
    item = sim._arrays.itemsize
    real = item // 2
    budget = _budget(sim)
    circuit = queue is not None
    # Accumulated transforms, Z, diagnostics, retained results and the
    # eigensolver's dense output matrices. Autograd tapes are additional.
    fixed = real * ((5 + 2 * sim.diagnostics) * n * n + n) * readouts
    fixed += 8 * real * n * n
    if circuit:
        # Replay stages the next generation before replacing the live one.
        fixed += 2 * sim.statevector_bytes
        if sim._bath.dynamic:
            fixed += 4 * item * sum(n - len(r) for r in sim._weights)
        fixed += 16 * item * len(queue)
    buckets = defaultdict(list)
    compiled = 0
    shared = Counter()
    max_degree = max(map(len, sim._neighbors), default=0) if sim._bath.conditional else 0
    ordered = set()
    for r in sim._weights:
        q = len(r)
        key = None
        if circuit:
            # Identical installed gates, in identical local operand order,
            # allow a batch axis on the shared Quimb exact-batch tensor.
            if sim._bath.mean_field:
                key = r
                count = sum(all(i in r for i in sites) for _, sites, _ in queue)
            else:
                local = {i: k for k, i in enumerate(r)}
                key = tuple(
                    (id(g), tuple(local[i] for i in sites))
                    for g, sites, _ in queue
                    if all(i in local for i in sites)
                )
                count = len(key)
            compiled = max(compiled, _compiled_elements(q, count))
        elif sim._bath.conditional:
            degree, count = _cut_multiplicity(r, sim._neighbors)
            shared[q] = max(shared[q], count)
            if degree > 2:
                # Configuration-dependent transverse rotations are ordered.
                key = r
                ordered.add(r)
        buckets[q, key].append(r)

    fixed += item * compiled
    batches = []
    peak = fixed
    for (q, _), regions in buckets.items():
        ket = item * (1 << q)
        # Input/output, rotations, energies, Walsh scratch and local moments.
        per_core = 8 * ket + 10 * real * q * q
        if not circuit:
            if sim._bath.conditional:
                per_core += shared[q] * (8 + 2 * real) * (1 << q)
                per_core += 8 * real * q * max_degree
            if sim._bath.mean_field:
                per_core += 3 * ket + 16 * n * item + 2 * len(sim.lattice.edges) * (8 + 3 * real)
            if (
                isinstance(sim._initial, str)
                and sim._initial == "ground"
                and sim.backend == "torch"
                and q <= 9
            ):
                per_core += 3 * real * (1 << (2 * q))
        if sim.batch_size == "auto":
            # Limit automatic batches even without an allocator query.
            cap = (
                128 if sim.backend_device.startswith("cuda") else min(32, max(1, (2 << 20) // ket))
            )
        else:
            cap = int(sim.batch_size)
        if budget is not None:
            cap = min(cap, (budget - fixed) // per_core)
            if cap < 1:
                raise MemoryError(
                    f"memory_budget of {budget} bytes cannot fit one {q}-spin core "
                    f"and the retained arrays (estimated {fixed + per_core} bytes)."
                )
        for offset in range(0, len(regions), cap):
            batch = tuple(regions[offset : offset + cap])
            batches.append(batch)
            peak = max(peak, fixed + len(batch) * per_core)

    return Plan(
        tuple(batches),
        frozenset(ordered),
        dict(
            memory_budget_bytes=budget,
            estimated_peak_bytes=peak,
            fixed_bytes=fixed,
            batches=len(batches),
            max_batch_size=max(map(len, batches)),
            ordered_regions=len(ordered),
            batches_by_size=dict(Counter(len(batch[0]) for batch in batches)),
        ),
    )
