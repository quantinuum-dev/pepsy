"""Overlapping coherent cores for Ising schedules and ordered unitary circuits."""

from copy import deepcopy
from numbers import Real

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import is_strict_integer, normalize_integer_tuple
from pepsy.operators import ClusterLattice
from pepsy.tensors import OneDMap

from ._arrays import CoreArrays, host_vector, indices, snapshot, tracks_grad
from ._bath import Bath
from ._evolution import last_active, moments, product_vector
from ._planning import plan_execution, validate_controls, validate_placement
from ._reconstruction import CoreResult, Reconstruction
from ._regions import bath_partition, weighted_regions


def _initial_state(initial, size, to_backend, mixed_min_size):
    if isinstance(initial, qtn.MatrixProductState):
        from ._replay import product_kets

        initial = product_kets(initial, size)
    arrays = CoreArrays(initial, to_backend, mixed_min_size=mixed_min_size)
    if isinstance(initial, str):
        if initial not in ("plus", "ground"):
            raise ValueError("initial_state must be 'plus', 'ground' or a product state.")
        return initial, arrays
    state = snapshot(arrays.complex(initial if hasattr(initial, "shape") else np.asarray(initial)))
    tol = max(1e-12, 16 * arrays.eps, 16 * arrays.source_eps)
    if state.shape != (size, 2) or not ar.do(
        "all", abs(ar.do("sum", abs(state) ** 2, axis=1) - 1) <= 2 * tol
    ):
        raise ValueError("Provide one normalized two-component ket per site.")
    return state, arrays


def _couplings(lattice, hamiltonian, arrays):
    bonds = snapshot(arrays.real(hamiltonian, "Ising bond strengths"))
    if not ar.do("all", ar.do("isfinite", bonds)):
        raise ValueError("Ising bond strengths must be finite.")
    if bonds.ndim == 0:
        bonds = ar.do("ones", (len(lattice.edges),), like=bonds) * bonds
    if bonds.shape != (len(lattice.edges),):
        raise ValueError("Provide a finite scalar J or one J per lattice edge.")
    return bonds


def _neighbors(lattice, bonds):
    index = {site: i for i, site in enumerate(lattice.sites)}
    # Transfer the topology mask once. Keep differentiable zero bonds.
    mask = None if tracks_grad(bonds) else host_vector(bonds != 0)
    return tuple(
        tuple((index[j], bonds[k]) for j, k in neighbors if mask is None or mask[k])
        for neighbors in lattice.adjacency.values()
    )


def _schedule_rows(schedule):
    """Validate the supplied rows without expanding the requested time grid."""
    grid = schedule if hasattr(schedule, "shape") else np.asarray(schedule)
    if grid.ndim != 2 or grid.shape[1] != 3 or len(grid) < 2:
        raise ValueError("schedule needs at least two rows of (time, Gamma, B).")
    # Only the time grid controls the Python iteration count. The fields
    # remain on their source device until the requested range is known.
    t = host_vector(grid[:, 0])
    if np.iscomplexobj(t):
        raise ValueError("Schedule times and fields must be real.")
    time_eps = np.finfo(t.dtype).eps if t.dtype.kind == "f" else 0
    t = t.astype(float)
    if not ar.do("all", ar.do("isfinite", grid)) or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Use finite schedule rows with increasing times from zero.")
    return grid, t, max(1e-12, 4 * time_eps)


def _schedule_grid(schedule, dt):
    grid, t, rtol = _schedule_rows(schedule)
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")
    count = round(t[-1] / dt)
    if count < 1 or not np.isclose(count * dt, t[-1], atol=0, rtol=rtol):
        raise ValueError("Schedule duration must be an integer multiple of dt.")
    return grid, t, count


def _midpoint_fields(grid, t, dt, arrays, start, stop):
    """Interpolate only the requested half-open range of steps."""
    mid = (np.arange(start, stop) + 0.5) * dt
    return _interpolate_fields(grid, t, arrays, mid)


def _interpolate_fields(grid, t, arrays, mid):
    if not len(mid):
        return ar.do("zeros", (0, 2), like=arrays.sample.real)
    left = np.searchsorted(t, mid, side="right") - 1
    np.minimum(left, len(t) - 2, out=left)
    weight = arrays.real(((mid - t[left]) / (t[left + 1] - t[left]))[:, None], "weights")
    del mid
    pos = indices(grid, left)
    # Gather on the source device before placement to avoid copying
    # unused schedule rows to the state device for a short prefix.
    low = arrays.real(grid[pos, 1:], "Schedule fields")
    high = arrays.real(grid[pos + 1, 1:], "Schedule fields")
    del left, pos
    fields = (1 - weight) * low + weight * high
    if not ar.do("all", ar.do("isfinite", fields)):
        raise ValueError("Schedule fields must be finite in the selected precision.")
    return fields


def _read_steps(read_steps, count):
    if read_steps is None:
        return (count,)
    steps = normalize_integer_tuple(read_steps, name="read_steps", allow_scalar=False)
    if not steps or min(steps) < 0 or max(steps) > count:
        raise ValueError("read_steps must be nonempty and within the run.")
    return tuple(sorted(set(steps)))


def _mapped_groups(groups, lattice, coordinates, name):
    if groups is None or coordinates is None:
        return groups
    from ..dmt._fit import _chain_support

    mapped = []
    for group in groups:
        sites = _chain_support(group, coordinates, name)
        if any(i < 0 or i >= len(lattice.sites) for i in sites):
            raise ValueError(f"{name} contains a position outside the mapper.")
        mapped.append(tuple(lattice.sites[i] for i in sites))
    return mapped


def _mapped_lattice(lattice, mapper, initial):
    if mapper is not None and not isinstance(mapper, OneDMap):
        raise TypeError("mapper must be a OneDMap.")
    if lattice is None:
        if mapper is not None:
            if len(mapper.shape) != 2:
                raise ValueError("Supply the lattice explicitly for a 3D mapper.")
            lattice = ClusterLattice.square(*mapper.shape)
        else:
            if isinstance(initial, str):
                raise ValueError("Provide lattice or mapper for a named initial state.")
            n = initial.L if isinstance(initial, qtn.MatrixProductState) else len(initial)
            lattice = ClusterLattice(n, tuple((i, i + 1) for i in range(n - 1)))
    if not isinstance(lattice, ClusterLattice):
        raise TypeError("lattice must be a ClusterLattice.")
    if mapper is None:
        return lattice, None
    from ..dmt._fit import _lattice_in_chain_order

    _, coordinates = mapper.build()
    return _lattice_in_chain_order(lattice, coordinates), coordinates


class CoherentCoreSimulator:
    """Compute Z and ZZ moments from overlapping coherent regions.

    Supply a product state and gates for persistent core and bath replay.
    With an Ising Hamiltonian, each schedule is an independent anneal.

    Parameters
    ----------
    initial_state : {"ground", "plus"}, array of shape (n, 2) or product MPS
        Internal ground state of each core (schedules only), +X, or NumPy
        or Torch product kets in chain order.
    gates : sequence, optional
        Ordered Pepsy one- and two-qubit unitary gates. Kept for repeated runs.
    lattice : ClusterLattice, optional
        Physical sites and edges. Defaults to the open chain of a product
        input, or the open square grid of a supplied 2D mapper.
    core_size : int
        Largest permitted statevector in qubits.
    hamiltonian : float or sequence of float, optional
        Select schedule evolution with a uniform J or J per lattice edge.
        In GHz, H/h = -Gamma sum X + B sum J ZZ, counting each bond once.
    regions : iterable of iterables, optional
        Cover in site labels. Defaults to maximal intervals or rectangles.
        Nonempty intersections are automatic.
    mapper : OneDMap, optional
        Use DMT chain order for kets, gate positions and returned moments.
        Regions may then use chain positions or physical coordinates.
    bath : {"isolated", "conditional", "mean-field", "self-consistent"}
        Drop cut bonds, use conditional projection (schedules only), freeze
        exterior Z moments, or evolve reciprocal cluster mean fields.
        Mean-field replay requires RZZ across core and cluster boundaries.
    bath_magnetization : float or sequence of float, optional
        Frozen Z in [-1, 1] for "mean-field", uniform or in chain order.
        Defaults to the initial product moments or zero for named states.
    bath_clusters : iterable of iterables, optional
        Disjoint site groups for "self-consistent". Each core removes its
        own sites from the groups. Unspecified exterior sites evolve as
        individual spins. The default uses single spins throughout.
    reconstruction : {"linear", "inverse", "log"}
        Select the correlation_matrix property. Defaults to linear for circuits
        and inverse for schedules. All three are evaluated.
    to_backend : callable, optional
        Pepsy array converter for state and generated gates. A native Torch
        input supplies its backend when omitted. Dense gates must match it.
    batch_size : "auto" or positive int
        Maximum number of compatible cores evolved together.
    memory_budget : "auto", positive int or None
        Estimated forward memory limit in bytes. None disables the limit.
    cuda_fusion : bool
        Allow the optional fused Torch CUDA schedule kernel.
    cuda_fast_phase : bool
        Opt into approximate CUDA sine and cosine for complex64 diagonal
        phases in fused schedule layers. This can change norm drift.
    gpu_min_size : "auto", positive int or None
        Torch CUDA schedules can offload smaller cores to the CPU. The cap
        counts physical spins before symmetry reduction. None keeps all
        evolution on the chosen backend. Readouts keep the chosen device.
    precision : {"native", "mixed"}
        Native follows the backend dtype. Mixed schedules use complex64
        propagation with double-precision preparation, fields and readout.
    mixed_precision_min_size : int
        Minimum physical region size for single-precision propagation
        in mixed mode. Smaller regions use complex128 throughout.
    spin_flip_symmetry : "auto" or bool
        Store one representative of each complementary pair for even
        Ising schedules. True requires eligibility. False uses full kets.
    diagnostics : bool
        Measure disagreement between overlapping cores on shared ZZ entries.
    """

    def __init__(
        self,
        initial_state="ground",
        gates=None,
        *,
        lattice: ClusterLattice | None = None,
        core_size: int,
        hamiltonian=None,
        regions=None,
        mapper=None,
        bath="isolated",
        bath_magnetization=None,
        bath_clusters=None,
        reconstruction=None,
        diagnostics=False,
        to_backend=None,
        batch_size="auto",
        memory_budget="auto",
        cuda_fusion=True,
        cuda_fast_phase=False,
        gpu_min_size=None,
        precision="native",
        mixed_precision_min_size=1,
        spin_flip_symmetry="auto",
    ):
        validate_controls(batch_size, memory_budget, cuda_fusion)
        if precision not in ("native", "mixed"):
            raise ValueError("precision must be 'native' or 'mixed'.")
        if precision == "mixed" and hamiltonian is None:
            raise ValueError("Mixed precision requires an Ising schedule.")
        if not is_strict_integer(mixed_precision_min_size) or mixed_precision_min_size < 1:
            raise ValueError("mixed_precision_min_size must be a positive integer.")
        if precision == "native" and mixed_precision_min_size != 1:
            raise ValueError("mixed_precision_min_size requires precision='mixed'.")
        if not isinstance(spin_flip_symmetry, bool) and spin_flip_symmetry != "auto":
            raise ValueError("spin_flip_symmetry must be 'auto', True or False.")
        self.batch_size = batch_size
        self.memory_budget = memory_budget
        self.cuda_fusion = cuda_fusion
        if not isinstance(cuda_fast_phase, bool):
            raise TypeError("cuda_fast_phase must be a bool.")
        if cuda_fast_phase and hamiltonian is None:
            raise ValueError("cuda_fast_phase requires an Ising schedule.")
        self.cuda_fast_phase = cuda_fast_phase
        self.gpu_min_size = validate_placement(gpu_min_size, hamiltonian is not None)
        lattice, self._coordinates = _mapped_lattice(lattice, mapper, initial_state)
        regions = _mapped_groups(regions, lattice, self._coordinates, "Region")
        clusters = ()
        if bath_clusters is not None:
            if bath != "self-consistent":
                raise ValueError("bath_clusters only applies to bath='self-consistent'.")
            groups = _mapped_groups(bath_clusters, lattice, self._coordinates, "bath_clusters")
            clusters = bath_partition(lattice, groups)
        if not is_strict_integer(core_size) or not 1 <= core_size <= len(lattice.sites):
            raise ValueError("core_size must be between one and the number of sites.")
        if reconstruction is None:
            reconstruction = "linear" if hamiltonian is None else "inverse"
        if reconstruction not in ("linear", "inverse", "log"):
            raise ValueError("reconstruction must be 'linear', 'inverse' or 'log'.")
        self._lattice = lattice
        self._core_size = int(core_size)
        self._reconstruction = reconstruction
        self.diagnostics = diagnostics
        self._initial, self._arrays = _initial_state(
            initial_state,
            len(lattice.sites),
            to_backend,
            int(mixed_precision_min_size) if precision == "mixed" else None,
        )
        self.backend, self.backend_dtype, self.backend_device = self._arrays.signature
        self._bath = Bath.build(
            bath,
            self._initial,
            len(lattice.sites),
            bath_magnetization,
            self._arrays,
            clusters=clusters,
        )
        self._bonds = None
        if hamiltonian is None:
            if self._bath.conditional:
                raise ValueError("A conditional bath requires an Ising Hamiltonian and schedule.")
            if isinstance(self._initial, str) and self._initial == "ground":
                raise ValueError("Gate replay requires an explicit product state or 'plus'.")
            if isinstance(self._initial, str):
                self._initial = (
                    ar.do("ones", (len(lattice.sites), 2), like=self._arrays.sample) / 2**0.5
                )
        else:
            if gates is not None:
                raise ValueError("Choose a gate queue or a Hamiltonian schedule.")
            self._bonds = _couplings(lattice, hamiltonian, self._arrays)
            self._neighbors = _neighbors(lattice, self._bonds)
        # A general gate can break spin-flip symmetry or bridge disconnected
        # components. Only the known Ising model admits this simplification.
        self._weights = weighted_regions(
            lattice,
            self.core_size,
            regions,
            split_components=(
                hamiltonian is not None
                and regions is None
                and self._bath.symmetric_schedule(self._initial)
            ),
            conditional=self._bath.conditional,
        )
        self._spin_flip = False
        if spin_flip_symmetry is not False and self._bonds is not None:
            # A fixed product of exact +X factors is equivalent up to a
            # global phase. Never replace trainable kets by a named state.
            if (
                not isinstance(self._initial, str)
                and not tracks_grad(self._initial)
                and self._bath.symmetric_schedule("plus")
                and ar.do("all", self._initial[:, 0] == self._initial[:, 1])
            ):
                self._initial = "plus"
            self._spin_flip = self._bath.symmetric_schedule(self._initial)
        if spin_flip_symmetry is True and not self._spin_flip:
            raise ValueError(
                "spin_flip_symmetry=True requires a spin-flip symmetric Ising schedule."
            )
        self._queue = ()
        self._states = {}
        self._bath_states = {}
        self._gate_count = 0
        self.info = None
        if gates is not None:
            self.set_gates(gates)

    @property
    def lattice(self):
        """Physical graph, with sites in the resolved readout order."""
        return self._lattice

    @property
    def bath(self):
        """The boundary model used to build this region family."""
        return self._bath.name

    @property
    def bath_clusters(self):
        """Explicit bath groups in physical labels before each core is removed."""
        return tuple(tuple(self.lattice.sites[i] for i in group) for group in self._bath.clusters)

    @property
    def core_size(self):
        """Configured cap on the number of spins in one coherent region."""
        return self._core_size

    @property
    def reconstruction(self):
        """Default ZZ matrix selected on each readout."""
        return self._reconstruction

    @property
    def spin_flip_symmetry(self):
        """Whether this simulator uses the even spin-flip sector."""
        return self._spin_flip

    @property
    def precision(self):
        """Policy for schedule propagation and measurement."""
        return "mixed" if self._arrays.mixed_min_size is not None else "native"

    @property
    def region_weights(self):
        """Nonzero counts keyed by physical labels in chain order."""
        return {tuple(self.lattice.sites[i] for i in r): w for r, w in self._weights.items()}

    @property
    def uncovered_pairs(self):
        """Count unordered pairs absent from every retained core."""
        n = len(self.lattice.sites)
        covered = np.zeros((n, n), dtype=bool)
        for r in self._weights:
            covered[np.ix_(r, r)] = True
        return int(np.count_nonzero(np.triu(~covered, 1)))

    @property
    def statevector_bytes(self):
        """One largest schedule ket or all live circuit kets, excluding scratch."""
        sizes = (self._arrays.ket_bytes(len(r), self._spin_flip) for r in self._weights)
        return sum(sizes) if self._bonds is None else max(sizes)

    def execution_plan(self, *, readouts=1, schedule_steps=0):
        """Estimate forward storage and grouping for the next run.

        Count the final step in readouts for circuits. For schedules set
        schedule_steps to the last requested step to include interpolation
        and field storage. The estimate excludes input rows, autograd
        history, external allocations and backend allocator overhead.
        """
        if not is_strict_integer(readouts) or readouts < 1:
            raise ValueError("readouts must be a positive integer.")
        if not is_strict_integer(schedule_steps) or schedule_steps < 0:
            raise ValueError("schedule_steps must be a nonnegative integer.")
        queue = self._queue if self._bonds is None else None
        if queue is not None and schedule_steps:
            raise ValueError("schedule_steps requires an Ising schedule.")
        return plan_execution(
            self, int(readouts), queue, schedule_steps=int(schedule_steps)
        ).summary

    def backend_info(self):
        """Return the effective state backend, complex dtype and device."""
        return dict(self._arrays.info)

    def to_backend(self, array):
        """Prepare a dense gate on this simulator's state backend."""
        return self._arrays.complex(array)

    def _require_replay(self):
        if self._bonds is not None:
            raise ValueError("Gate replay requires a simulator constructed without hamiltonian.")

    @property
    def gate_stream(self):
        """Independent snapshots of the queued matrix/support pairs."""
        return tuple((snapshot(gate), where) for gate, where, _ in self._queue)

    def _prepare_queue(self, gates):
        self._require_replay()
        from ._replay import prepare_queue

        return prepare_queue(
            gates,
            len(self.lattice.sites),
            self._coordinates,
            self._bath,
            self._weights,
            self._arrays,
        )

    def set_gates(self, gates):
        """Validate and replace the queue, keeping the current core states."""
        self._queue = self._prepare_queue(gates)
        return self

    def add_gates(self, gates):
        """Validate and append gates without evolving any core."""
        self._queue += self._prepare_queue(gates)
        return self

    def reset(self):
        """Discard live vectors and diagnostics. Keep the initial kets and queue."""
        self._states.clear()
        self._bath_states.clear()
        self._gate_count = 0
        self.info = None
        return self

    def _vectors(self):
        self._require_replay()
        for region in self._weights:
            state = self._states.get(region)
            if state is None:
                state = product_vector(self._initial, region)
            yield region, state

    @property
    def state(self):
        """Copy every circuit ket, keyed by the same physical labels as region_weights.

        The first label is the most significant bit, as in a dense Pepsy MPS.
        No single global wavefunction is implied by the collection.
        """
        return {
            tuple(self.lattice.sites[i] for i in r): snapshot(
                ar.do(
                    "transpose", v.reshape((2,) * len(r)), tuple(reversed(range(len(r))))
                ).reshape(-1)
            )
            for r, v in self._vectors()
        }

    def measure(self) -> CoreResult:
        """Read the current cores without advancing or changing run info."""
        accum = self._accumulators((0,))
        for region, vector in self._vectors():
            accum[0].add(region, self._weights[region], *moments(vector, len(region)))
        return self._finish(accum)[0]

    def apply_gate(self, gate, where):
        """Apply a single dense gate in operand order without changing the queue."""
        queue = self._prepare_queue([(gate, where)])
        return self._run_gates(queue, 1, (1,))[1]

    def ising_gates(self, schedule, dt):
        """Yield the unprojected Ising circuit in Pepsy's RX/RZZ convention.

        This stream supplies the physical gates for DMT or exact-batch
        comparisons. Initial-state preparation is separate.
        """
        if self._bonds is None:
            raise ValueError("ising_gates requires a Hamiltonian.")
        grid, t, count = _schedule_grid(schedule, dt)
        index = {site: i for i, site in enumerate(self.lattice.sites)}
        # A consumer can stop after any gate without expanding a long anneal.
        for first in range(0, count, 1024):
            fields = _midpoint_fields(grid, t, dt, self._arrays, first, min(first + 1024, count))
            for gamma, scale in fields:
                half = -2 * np.pi * dt * gamma
                for i in range(len(index)):
                    yield ("rx", half, i)
                for (a, b), coupling in zip(self.lattice.edges, self._bonds, strict=True):
                    yield ("rzz", 4 * np.pi * dt * scale * coupling, index[a], index[b])
                for i in reversed(range(len(index))):
                    yield ("rx", half, i)

    def run(self, schedule=None, dt=None, *, steps=None, return_info=False):
        """Replay the queue on the live states or run a fresh (ns, GHz, GHz) schedule.

        Return a CoreResult, or (result, info) with return_info=True.
        """
        trajectory = self.run_trajectory(schedule, dt, steps=steps)
        result = next(iter(trajectory.values()))
        return (result, result.info) if return_info else result

    def run_trajectory(self, schedule=None, dt=None, *, steps=None, read_steps=None):
        """Read selected relative steps. Step zero precedes this call's evolution."""
        if self._bonds is None:
            if schedule is not None or dt is not None:
                raise ValueError("A schedule requires a Hamiltonian.")
            count = 1 if steps is None else steps
            if not is_strict_integer(count) or count < 0:
                raise ValueError("steps must be a nonnegative integer.")
            return self._run_gates(self._queue, int(count), _read_steps(read_steps, int(count)))
        if steps is not None or schedule is None or dt is None:
            raise ValueError("Provide schedule and dt together without a gate step count.")
        grid, t, count = _schedule_grid(schedule, dt)
        reads = _read_steps(read_steps, count)
        plan = plan_execution(self, len(reads), schedule_steps=reads[-1])
        start = self._arrays.real(grid[0, 1:], "Schedule fields")
        fields = _midpoint_fields(grid, t, dt, self._arrays, 0, reads[-1])
        from ._placement import run_schedule

        stats = dict(plan.summary, fused_layers=0)
        if self.cuda_fast_phase:
            stats["fast_phase_layers"] = 0
        last = last_active(fields)
        accum = self._accumulators(reads)
        run_schedule(self, plan, start, fields, dt, accum, last, stats)
        if not last and len(fields):
            # Skipping a purely diagonal evolution must preserve its zero
            # derivatives, without rounding a mixed-precision ket.
            for value in (self._bonds, self._bath.fixed_z):
                if tracks_grad(value):
                    zero = (value * 0).sum()
                    for step, readout in accum.items():
                        if step:
                            readout.connect_zero(zero)
        results = self._finish(accum, dt=dt, plan=stats)
        self.info = deepcopy(results[reads[-1]].info)
        return results

    def _accumulators(self, reads):
        return {
            s: Reconstruction(
                len(self.lattice.sites), diagnostics=self.diagnostics, like=self._arrays.sample.real
            )
            for s in reads
        }

    def _finish(self, accum, *, dt=None, gates=0, uncovered=(), plan=None):
        common = dict(
            bath=self.bath,
            **self.backend_info(),
            regions=len(self._weights),
            largest_core=max(map(len, self._weights)),
            uncovered_pairs=self.uncovered_pairs,
            statevector_bytes=self.statevector_bytes,
        )
        if self._bath.mean_field:
            common["zero_field_by_symmetry"] = dt is not None and self._bath.symmetric_schedule(
                self._initial
            )
        results = {}
        for step, readout in accum.items():
            if dt is None:
                detail = dict(gates=self._gate_count + step * gates, uncovered_gates=uncovered)
            else:
                detail = dict(time=step * dt)
            if plan is not None:
                detail["execution_plan"] = deepcopy(plan)
            results[step] = readout.finish(self.reconstruction, step=step, **common, **detail)
        return results

    def _run_gates(self, queue, steps, reads):
        from ._replay import replay

        # Stage the whole run. An invalid gate or a failed local solve must
        # never leave different regions at different times.
        all_reads = sorted(set(reads) | {steps})
        plan = plan_execution(self, len(all_reads), queue)
        accum = self._accumulators(all_reads)
        staged = {}
        bath_staged = {}
        covered = set()
        for regions in plan.batches:
            region = regions[0]
            environment = self._bath.environment(
                region, len(self.lattice.sites), self._initial, self._bath_states.get(region)
            )
            local = []
            for i, entry in enumerate(queue):
                _, where, _ = entry
                if all(j in region for j in where):
                    local.append(entry)
                    covered.add(i)
                elif environment is not None:
                    local.append(entry)
                if len(regions) > 1 and any(all(j in r for j in where) for r in regions[1:]):
                    covered.add(i)
            if len(regions) > 1:
                states = ar.do(
                    "stack",
                    [
                        self._states[r] if r in self._states else product_vector(self._initial, r)
                        for r in regions
                    ],
                )
                weights = tuple(self._weights[r] for r in regions)
                states = replay(
                    region, states, self._initial, local, steps, accum, weights, None, regions
                )
                staged.update(zip(regions, states, strict=True))
            else:
                staged[region] = replay(
                    region,
                    self._states.get(region),
                    self._initial,
                    local,
                    steps,
                    accum,
                    self._weights[region],
                    environment,
                )
                if environment is not None and environment.kets is not None:
                    bath_staged[region] = environment.kets
        missing = tuple(i for i in range(len(queue)) if i not in covered)
        results = self._finish(accum, gates=len(queue), uncovered=missing, plan=plan.summary)
        self._states = staged
        self._bath_states = bath_staged
        self._gate_count += len(queue) * steps
        self.info = deepcopy(results[steps].info)
        return {s: results[s] for s in reads}
