"""Overlapping coherent cores for Ising schedules and ordered unitary circuits."""

from copy import deepcopy
from numbers import Real

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from pepsy._internal.validation import is_strict_integer, normalize_integer_tuple
from pepsy.operators import ClusterLattice
from pepsy.tensors import OneDMap

from ._arrays import CoreArrays, indices, snapshot
from ._bath import Bath
from ._evolution import evolve, last_active, moments, product_vector
from ._planning import plan_execution, validate_controls
from ._reconstruction import CoreResult, Reconstruction
from ._regions import weighted_regions


def _initial_state(initial, size, to_backend):
    if isinstance(initial, qtn.MatrixProductState):
        from ._replay import product_kets

        initial = product_kets(initial, size)
    arrays = CoreArrays(initial, to_backend)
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
    mask = None if getattr(bonds, "requires_grad", False) else ar.to_numpy(bonds != 0)
    return tuple(
        tuple((index[j], bonds[k]) for j, k in neighbors if mask is None or mask[k])
        for neighbors in lattice.adjacency.values()
    )


def _schedule(schedule, dt, arrays):
    data = arrays.real(schedule, "Schedule times and fields")
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 2:
        raise ValueError("schedule needs at least two rows of (time, Gamma, B).")
    # Only the time grid controls the Python iteration count. Field values
    # stay on the state device, including during linear interpolation.
    grid = schedule if hasattr(schedule, "shape") else np.asarray(schedule)
    t = ar.to_numpy(grid[:, 0])
    time_eps = np.finfo(t.dtype).eps if t.dtype.kind == "f" else 0
    t = t.astype(float)
    if not ar.do("all", ar.do("isfinite", data)) or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Use finite schedule rows with increasing times from zero.")
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")
    count = round(t[-1] / dt)
    if count < 1 or not np.isclose(count * dt, t[-1], atol=0, rtol=max(1e-12, 4 * time_eps)):
        raise ValueError("Schedule duration must be an integer multiple of dt.")
    mid = (np.arange(count) + 0.5) * dt
    left = np.searchsorted(t, mid, side="right") - 1
    weight = arrays.real(((mid - t[left]) / np.diff(t)[left])[:, None], "weights")
    pos = indices(data, left)
    return data[0, 1:], (1 - weight) * data[pos, 1:] + weight * data[pos + 1, 1:]


def _read_steps(read_steps, count):
    if read_steps is None:
        return (count,)
    steps = normalize_integer_tuple(read_steps, name="read_steps", allow_scalar=False)
    if not steps or min(steps) < 0 or max(steps) > count:
        raise ValueError("read_steps must be nonempty and within the run.")
    return tuple(sorted(set(steps)))


def _mapped_lattice(lattice, mapper, regions, initial):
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
        return lattice, regions, None
    from ..dmt._fit import _chain_support, _lattice_in_chain_order

    _, coordinates = mapper.build()
    lattice = _lattice_in_chain_order(lattice, coordinates)
    if regions is not None:
        mapped = []
        for region in regions:
            sites = _chain_support(region, coordinates, "region")
            if any(i < 0 or i >= len(lattice.sites) for i in sites):
                raise ValueError("Region contains a position outside the mapper.")
            mapped.append(tuple(lattice.sites[i] for i in sites))
        regions = mapped
    return lattice, regions, coordinates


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
        exterior Z moments, or evolve reciprocal single-spin mean fields.
        Mean-field replay requires RZZ for interactions across a cut and
        between evolving exterior spins.
    bath_magnetization : float or sequence of float, optional
        Frozen Z in [-1, 1] for "mean-field", uniform or in chain order.
        Defaults to the initial product moments or zero for named states.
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
        reconstruction=None,
        diagnostics=False,
        to_backend=None,
        batch_size="auto",
        memory_budget="auto",
        cuda_fusion=True,
    ):
        validate_controls(batch_size, memory_budget, cuda_fusion)
        self.batch_size = batch_size
        self.memory_budget = memory_budget
        self.cuda_fusion = cuda_fusion
        lattice, regions, self._coordinates = _mapped_lattice(
            lattice, mapper, regions, initial_state
        )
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
        self._initial, self._arrays = _initial_state(initial_state, len(lattice.sites), to_backend)
        self.backend, self.backend_dtype, self.backend_device = self._arrays.signature
        self._bath = Bath.build(
            bath, self._initial, len(lattice.sites), bath_magnetization, self._arrays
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
    def core_size(self):
        """Configured cap on the number of spins in one coherent region."""
        return self._core_size

    @property
    def reconstruction(self):
        """Default ZZ matrix selected on each readout."""
        return self._reconstruction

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
        sizes = (1 << len(r) for r in self._weights)
        return self._arrays.itemsize * (sum(sizes) if self._bonds is None else max(sizes))

    def execution_plan(self, *, readouts=1):
        """Estimate forward storage and grouping for the next run.

        Count the final step in readouts for circuits. The estimate excludes
        autograd history, external allocations and backend allocator overhead.
        """
        if not is_strict_integer(readouts) or readouts < 1:
            raise ValueError("readouts must be a positive integer.")
        queue = self._queue if self._bonds is None else None
        return plan_execution(self, int(readouts), queue).summary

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
        _, fields = _schedule(schedule, dt, self._arrays)
        index = {site: i for i, site in enumerate(self.lattice.sites)}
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
        start, fields = _schedule(schedule, dt, self._arrays)
        reads = _read_steps(read_steps, len(fields))
        fields = fields[: reads[-1]]
        from ._batch_schedule import evolve_batch

        plan = plan_execution(self, len(reads))
        stats = dict(plan.summary, fused_layers=0)
        last = last_active(fields)
        accum = self._accumulators(reads)
        for regions in plan.batches:
            region = regions[0]
            if region in plan.ordered or (
                len(regions) == 1
                and not (self.cuda_fusion and self.backend_device.startswith("cuda"))
            ):
                samples = evolve(
                    region,
                    self._neighbors,
                    self._bath,
                    self._initial,
                    start,
                    fields,
                    dt,
                    accum,
                    self._arrays,
                    last,
                )
                for result, sample in zip(accum.values(), samples, strict=True):
                    result.add(region, self._weights[region], *sample)
            else:
                weights = tuple(self._weights[r] for r in regions)
                samples = evolve_batch(self, regions, start, fields, dt, accum, last, stats)
                for result, sample in zip(accum.values(), samples, strict=True):
                    result.add_batch(regions, weights, *sample)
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
