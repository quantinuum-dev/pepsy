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


def validate_placement(gpu_min_size, schedule):
    if gpu_min_size is None:
        return None
    if not schedule:
        raise ValueError("gpu_min_size requires an Ising schedule.")
    if isinstance(gpu_min_size, str) and gpu_min_size == "auto":
        return gpu_min_size
    if not is_strict_integer(gpu_min_size) or gpu_min_size < 1:
        raise ValueError("gpu_min_size must be None, 'auto' or a positive integer.")
    return int(gpu_min_size)


def _budget(sim, device):
    if sim.memory_budget != "auto":
        return None if sim.memory_budget is None else int(sim.memory_budget)
    free = available_device_memory(sim._arrays.sample) if device == sim.backend_device else None
    if free is None and device == "cpu":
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
    prefetch: bool = False


@dataclass
class _Memory:
    """One device's retained storage, preparation peak and solve limits."""

    fixed: int
    peak: int
    budget: int | None

    def capacity(self, workspace, per_core):
        if self.budget is None:
            return float("inf")
        if self.peak > self.budget:
            return 0
        return (self.budget - self.fixed - workspace) // per_core

    def account(self, count, workspace, per_core):
        self.peak = max(self.peak, self.fixed + workspace + count * per_core)


def _place_size(sim, q, memory, threshold, solve):
    """Keep every solve of a physical size together, including ordered solves."""
    device = sim.backend_device
    target = "cpu" if len(memory) > 1 and q < threshold else device
    options = [target]
    if len(memory) > 1 and sim.gpu_min_size == "auto":
        options.append(device if target == "cpu" else "cpu")
    for chosen in options:
        cost = {chosen: solve}
        if chosen != device:
            # Offloaded moments still need positions and a local eigensolver
            # on the CUDA device during reconstruction.
            real = sim._arrays.itemsize // 2
            cost[device] = (0, 10 * real * q * q + 8 * q)
        for d, row in cost.items():
            limit = memory[d]
            if limit.capacity(*row) < 1:
                break
        else:
            return chosen, cost, chosen != target
    needed = max(limit.peak, limit.fixed + sum(row))
    raise MemoryError(
        f"memory_budget of {limit.budget} bytes cannot fit one {q}-spin core "
        f"and the retained arrays on {d} (estimated {needed} bytes)."
    )


def _reserve_prefetch(memory, devices, costs, readouts, real):
    """Reserve one batch of CPU trajectories, falling back to streaming."""
    if len(set(devices.values())) == 1:
        return False
    pending = {}
    for q, device in devices.items():
        if device == "cpu":
            workspace, per_core = costs[q]["cpu"]
            pending[q] = (workspace, per_core + readouts * real * (q * q + q + 1))
            if memory["cpu"].capacity(*pending[q]) < 1:
                return False
    for q, row in pending.items():
        costs[q]["cpu"] = row
    return True


def plan_execution(sim, readouts, queue=None, *, schedule_steps=0):
    """Plan before allocating states. The largest bucket sets peak scratch."""
    validate_controls(sim.batch_size, sim.memory_budget, sim.cuda_fusion)
    n = len(sim.lattice.sites)
    item = sim._arrays.itemsize
    real = item // 2
    circuit = queue is not None
    placement = validate_placement(sim.gpu_min_size, not circuit)
    threshold = (sim._arrays.mixed_min_size or 14) if placement == "auto" else placement
    device = sim.backend_device
    split = threshold is not None and sim.backend == "torch" and device.startswith("cuda")
    budget = _budget(sim, device)
    # Interpolation precedes evolution. Only two fields per step survive
    # into the core loop. During preparation the host uses float64 times
    # and integer offsets, and the state backend uses two index vectors,
    # interpolation weights, gathered endpoints and weighted fields.
    schedule_bytes = schedule_steps * 2 * real
    schedule_host = schedule_steps * 6 * 8
    schedule_peak = schedule_steps * (2 * 8 + 10 * real)
    if device == "cpu":
        # Host midpoint scratch is released before the field gathers.
        schedule_peak = max(schedule_peak, schedule_host)
    if budget is not None and schedule_peak > budget:
        raise MemoryError(
            f"memory_budget of {budget} bytes cannot prepare {schedule_steps} schedule steps "
            f"(estimated {schedule_peak} bytes)."
        )
    # Accumulated transforms, Z, diagnostics, retained results and the
    # eigensolver's dense output matrices. Autograd tapes are additional.
    fixed = real * ((5 + 2 * sim.diagnostics) * n * n + n) * readouts
    fixed += 8 * real * n * n
    fixed += schedule_bytes
    clustered = sim._bath.clustered and (circuit or not sim._bath.symmetric_schedule(sim._initial))
    cluster_scratch = Counter()
    if circuit:
        # Replay stages the next generation before replacing the live one.
        fixed += 2 * sim.statevector_bytes
        if sim._bath.dynamic and not clustered:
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
        if clustered:
            widths = [1 << len(group) for group in sim._bath.exterior_clusters(r, n)]
            live = item * sum(widths)
            if circuit:
                fixed += 2 * live
            else:
                key = r
                ordered.add(r)
            scratch = 5 * item * max(widths, default=0)
            cluster_scratch[q] = max(cluster_scratch[q], scratch + (0 if circuit else live))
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
    memory = {device: _Memory(fixed, max(fixed, schedule_peak), budget)}
    if split:
        # A single copy of the schedule, starting fields and model inputs
        # serves every offloaded solve. Reconstruction remains on CUDA.
        host_fixed = schedule_bytes + real * (2 + len(sim.lattice.edges))
        if not isinstance(sim._initial, str):
            host_fixed += 2 * n * item
        if sim._bath.fixed_z is not None:
            host_fixed += n * real
        memory["cpu"] = _Memory(host_fixed, schedule_host, _budget(sim, "cpu"))

    dtypes = {}
    devices = {}
    costs = {}
    spills = []
    for q in dict.fromkeys(q for q, _ in buckets):
        workspace = cluster_scratch[q]
        size = 1 << (q - int(sim.spin_flip_symmetry))
        ket = sim._arrays.ket_bytes(q, sim.spin_flip_symmetry)
        dtypes[q] = "complex64" if sim._arrays.mixed(q) else sim.backend_dtype
        # Input/output, rotations, energies, Walsh scratch and local moments.
        # Four ket equivalents stay at preparation/readout precision even
        # when the propagation buffers are single precision.
        per_core = 4 * (ket + item * size) + 10 * real * q * q
        if not circuit:
            ground_size = 1 << (q - 1)
            if sim._bath.conditional:
                per_core += shared[q] * (8 + 2 * real) * size
                per_core += 8 * real * q * max_degree
            if sim._bath.mean_field and not sim.spin_flip_symmetry:
                per_core += 3 * ket + 16 * n * item + 2 * len(sim.lattice.edges) * (8 + 3 * real)
            if (
                isinstance(sim._initial, str)
                and sim._initial == "ground"
                and sim.backend == "torch"
                and ground_size <= 512
            ):
                # The fallback solves one even-sector row at a time, even
                # when propagation subsequently expands to the full ket.
                workspace += 3 * real * ground_size * ground_size

        devices[q], costs[q], spilled = _place_size(
            sim, q, memory, threshold, (workspace, per_core)
        )
        if spilled:
            spills.append(q)

    prefetch = _reserve_prefetch(memory, devices, costs, readouts, real)
    batches = []
    for (q, _), regions in buckets.items():
        if sim.batch_size == "auto":
            # Limit automatic batches even without an allocator query.
            ket = sim._arrays.ket_bytes(q, sim.spin_flip_symmetry)
            cap = 128 if devices[q].startswith("cuda") else min(32, max(1, (2 << 20) // ket))
        else:
            cap = int(sim.batch_size)
        for d, row in costs[q].items():
            cap = min(cap, memory[d].capacity(*row))
        for d, row in costs[q].items():
            memory[d].account(min(cap, len(regions)), *row)
        for offset in range(0, len(regions), cap):
            batch = tuple(regions[offset : offset + cap])
            batches.append(batch)

    active = {d: m for d, m in memory.items() if d == device or d in devices.values()}
    return Plan(
        tuple(batches),
        frozenset(ordered),
        dict(
            spin_flip_symmetry=sim.spin_flip_symmetry,
            precision=sim.precision,
            propagation_dtypes=dtypes,
            readout_dtype="float64" if real == 8 else "float32",
            gpu_min_size=threshold,
            devices_by_size=devices,
            spilled_sizes=tuple(sorted(spills)),
            memory_budget_bytes=budget,
            memory_budget_bytes_by_device={d: m.budget for d, m in active.items()},
            estimated_peak_bytes=max(m.peak for m in active.values()),
            estimated_peak_bytes_by_device={d: m.peak for d, m in active.items()},
            fixed_bytes=fixed,
            schedule_steps=schedule_steps,
            schedule_bytes=schedule_bytes,
            schedule_preparation_bytes=schedule_peak,
            schedule_host_bytes=schedule_host,
            batches=len(batches),
            max_batch_size=max(map(len, batches)),
            ordered_regions=len(ordered),
            batches_by_size=dict(Counter(len(batch[0]) for batch in batches)),
        ),
        prefetch=prefetch,
    )
