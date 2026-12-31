# Overlapping coherent cores

Use `CoherentCoreSimulator` to estimate Z and ZZ by evolving overlapping
statevectors. Choose the interface by the information available at the boundary.

| Input | Boundary model | Repeated calls |
| --- | --- | --- |
| Product state and unitary gates | Isolated, frozen or self-consistent mean field | Replay on live core and bath states |
| Ising couplings and field schedule | All three, plus conditional projection | Start each anneal from the supplied preparation |

## Choose a CCS workflow

Import the entries below from `pepsy.optimizers` or `pepsy.optimizers.ccs`.
Use the rightmost column to check which benchmark each implementation covers.

| Input and observable | Entry point | Validation and limits |
| --- | --- | --- |
| Spin circuits or anneals, Z and ZZ | `CoherentCoreSimulator` | [Annealing ensembles](../../development/notes/2026-12-30-ccs-ensembles.md#overlapping-cores). Check nonlinear failures before scoring. |
| Disjoint blocks for Ising anneals | [`BlockedMpsSimulator`](blocked_mps.md) | [Finite-rank MPS references](../../development/notes/2026-12-30-ccs-ensembles.md#blocked-mps). The original diamond ordering remains unverified. |
| Hubbard occupations and pairs | [`FermionicCoreSimulator`](fermionic_ccs.md) | [Vacancy and square dynamics](../../development/notes/2026-12-30-hubbard-dynamics.md) and [fixed-parent bath](../../development/notes/2026-12-30-hubbard-bath.md). [Packed rounding](../../development/notes/2026-12-30-packed-sectors.md) is implementation specific. |
| Charge-resolved Hubbard MPS | [`FermionicMpsSimulator`](fermionic_blocks.md) | [Experimental hybrid](fermionic_blocks.md#select-rank-and-distance-automatically). A stable rank can still have a large observable error. |
| Open XY chain, local response | [`xy_response`](ccs_response.md#xy-response) | [Gaussian circuit comparison](../../development/notes/2026-12-30-ccs-adaptive.md#response-and-scrambling) with site-dependent compression. |
| Stochastic scrambling echoes | [`OtocCoreSimulator`](ccs_response.md#shared-history-otocs) | [Synthetic ladders through 64 spins](../../development/notes/2026-12-31-ccs-embedding.md). Hardware ensembles remain unverified. |

See the [embedded core and placement guide](fermionic_blocks.md#evolve-an-embedded-core)
for independent interface ranks, [self-consistent fitting](fermionic_blocks.md#fit-the-core-and-its-quantum-environment-together)
and connected spin correlations. The [four-method comparison](../../development/notes/2026-12-31-ccs-embedding.md#matched-ising-ladders)
uses the same Ising ladder for CCS, DMT, MPS and PEPO.

The two Ising solvers return `CoreResult`. Both Hubbard solvers return
[`FermionicCoreResult`](fermionic_ccs.md#readouts-and-cost). For these
four solvers, `run_trajectory` returns a dictionary keyed by sorted,
distinct step numbers. Omitting `read_steps` requests the last step.
Pass `return_info=True` to `run` for a pair of the result and its `info`.
For a separate check using Dirac moments see [Patchwork Propagation](patchwork_hubbard.md).

## What the papers cover

The [original CCS framework](https://arxiv.org/pdf/2612.17309#page=3)
retains coherent dynamics within a core and approximates its environment.
Pepsy implements reciprocal fields for ZZ couplings between the core
and independently evolving bath clusters. Each cluster contains one spin
by default. Frozen fields provide a baseline. Stochastic trajectories
and auxiliary quantum baths remain outside this class.

The [annealing paper](https://arxiv.org/pdf/2612.39709v2#page=3)
combines **independent overlapping cores**. Pepsy implements its isolated
and conditional baths, intersection weights and linear, inverse and
logarithmic ZZ reconstructions (Eqs. 4–13 and Appendix B).
Use [BlockedMpsSimulator](blocked_mps.md) for MPS-CCS, where disjoint
blocks share one MPS. Each OC-CCS ket stays independent during replay.

## Replay the same gates as DMT and MPS

For a 1D product MPS, `CoherentCoreSimulator(psi, gates, core_size=4)`
uses an open chain. A 2D `mapper` alone selects an open grid. Supply the
physical lattice for periodic boundaries. A named initial state such as
`"plus"` needs a lattice or mapper to determine the number of sites.

```python
from pepsy.operators import ClusterLattice, square_lattice_dmt_regions
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import OneDMap, ps_to_mps

mapper = OneDMap(2, 3)
lattice = ClusterLattice.square(2, 3)
regions = square_lattice_dmt_regions(2, 3, mapper=mapper, region_size=3)
psi = ps_to_mps(6, theta=0.3)
gates = [("ry", 0.4, 0), ("rzz", -0.25, 0, 5), ("rx", 0.3, 5)]
sim = CoherentCoreSimulator(
    psi, gates, lattice=lattice, core_size=3, mapper=mapper,
    regions=regions, diagnostics=True,
)
initial = sim.measure()
result, info = sim.run(steps=2, return_info=True)
print(result.z_mag, result.z_sq, info["max_overlap_disagreement"])
sim.set_gates([("H", 1)]).add_gates([("CNOT", 1, 0)])
next_result = sim.run()
```

Both Ising simulators accept dense NumPy or Torch qubit product states
as an open bond-one MPS, a bond-one PEPS, normalized local kets or
`"plus"`. The tensor-network inputs are normalized site by site to remove
scalar bond gauges. A PEPS supplies its coordinates and boundary conditions
when the graph is omitted. Queue entries are ordered one- or two-qubit unitaries in the
[shared symbolic syntax](pauli_dmt.md#replay-a-gate-stream) or dense
`(matrix, where)` pairs, including four-axis two-qubit tensors. The simulator
copies the input and snapshots each validated queue. The
[comparison script](../../../examples/ccs_replay.py) runs a common
circuit with [MPS](mps.md) and [Pauli DMT](pauli_dmt.md).

**Order matters.** Without a mapper, chains follow `lattice.sites`. Pass the
same `OneDMap` as [DmtOptimizer](dmt.md) when the chain uses a different
order. Kets, named gate positions and readouts follow that chain. With a
mapper, explicit regions and dense gate supports can also contain physical
coordinates. For example, `((0, 1),)` is a single site, while `(0, 1)`
names two chain positions. `sim.lattice.sites` lists the resolved labels.

Each region applies internal gates exactly. Isolated cores omit crossing
gates. Mean-field baths approximate crossing ZZ rotations. A gate whose
support fits in **no** core has its zero-based position recorded in
`info["uncovered_gates"]`, even if it contributes through a field.
General circuits need the full intersection family even for a symmetric
initial state because the gates can break that symmetry.

- `sim.run(steps=k)` repeats the complete queue. `sim.run_trajectory(steps=k,
  read_steps=[0, 1])` samples relative to the current state and advances all
  $k$ periods. A failed run leaves every previous vector intact.
- `sim.apply_gate(matrix, where)` updates once and preserves the queue.
  `sim.gate_stream` returns independent matrix/support copies.
- `sim.measure()` reads the live states and leaves the last run's info intact.
  `sim.state` copies the core kets keyed by `region_weights` labels.
  The first label gives the most significant bit. Overlapping kets need
  not be consistent marginals of a common global wavefunction.
- `sim.reset()` restores the initial preparation and keeps the queue.
  `set_gates` and `add_gates` keep both the core and exterior states.

## Select a state backend

Use a Pepsy converter to select Torch on CPU or CUDA. This example uses
the same state and gate conventions as [MPS exact replay](mps.md).

```python
import torch
from pepsy import build_backend
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import ps_to_mps

device = "cuda" if torch.cuda.is_available() else "cpu"
backend = build_backend(device, dtype=torch.complex128, set_default=False)
psi = ps_to_mps(6, theta=0.3)
psi.apply_to_arrays(backend)
gates = [("rx", 0.5, 0), ("rzz", -0.4, 0, 4), ("rx", 0.5, 4)]
sim = CoherentCoreSimulator(
    psi, gates, core_size=3, bath="self-consistent", to_backend=backend,
)
result = sim.run(steps=2)
print(sim.backend_info(), result.z_sq)
```

An explicit `to_backend` selects the state placement. Otherwise a Torch
input determines the device and precision. Named preparations and NumPy
inputs use the package default converter when configured, falling back to
NumPy. `build_backend` installs that default unless `set_default=False`.
The simulator resolves placement at construction. With `precision="native"`
real single and double precision states use complex64 and complex128
respectively. [Mixed precision](#choose-propagation-precision) overrides
the dtype policy for Ising schedules. The optional
[CPU/GPU split](#plan-memory-and-batch-execution) changes where cores evolve.

Symbolic matrices are checked at their construction precision and placed
on the state backend. Supply dense gates on the same backend and device.
Torch also requires the state dtype. Use `sim.to_backend(matrix)` before
`apply_gate` or `set_gates`. Internal circuit segments use the shared
exact-batch engine and stop at exterior operations. Ising schedules retain
their specialized split evolution, including state-dependent conditional
rotations.

Core kets and bath states stay on their assigned device. The simulator
returns Z, ZZ and scalar observables on the selected backend. It reads
the bond mask and time grid on the host.
For inference, it checks local spectra and norm errors in batches.
Exact-batch may inspect small constant gates on the host. Call
`result.z_sq.item()` for a Python number or `autoray.to_numpy(result.z)`
for an explicit host readout.

Torch supports first derivatives through product kets, unitary gates,
real Ising couplings, field amplitudes, frozen moments and reciprocal
feedback. Supply trainable parameters as tensors. Both reverse mode
and `torch.autograd.forward_ad` use differentiable array operations for
tracked gates and schedule layers. Under `torch.func.jvp` or
`torch.func.grad`, exact-batch replay uses dense fusion for fixed Torch
gates too, since Torch can wrap them without exposing their storage.
Times, step counts, discrete gate choices and positivity decisions are
fixed. The logarithmic
reconstruction uses a first-order derivative valid at repeated positive
eigenvalues. Singular and nonpositive cases still report failures.
The custom dense ground and matrix-log rules support first order only.
Rebuild a trainable simulation for a new parameter update. Persistent
replay retains the graph connecting its steps.

## Simulate an Ising schedule

The [example notebook](../../../examples/ccs_annealing.ipynb) covers a periodic
quench and the 64-spin anneal in [Pérez, Bermejo and Cerezo](https://arxiv.org/pdf/2612.39709v2).

```python
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator

lattice = ClusterLattice.square(3, 4, cyclic=(False, True))
sim = CoherentCoreSimulator(
    lattice=lattice, hamiltonian=-1.0, core_size=8,
    initial_state="ground", bath="conditional", reconstruction="log",
    batch_size="auto", memory_budget=512 * 2**20,
)
print(sim.execution_plan(readouts=1, schedule_steps=40))
schedule = [(0.0, 5.596, 0.113), (0.1, 2.0, 0.5), (0.2, 0.0, 1.0)]
result = sim.run(schedule=schedule, dt=0.005)
C = result.correlation_matrix
print(len(sim.region_weights), sim.uncovered_pairs, C.mean())
```

This short schedule illustrates the interface. For the paper, use the corrected
ADV1 samples and multiply reduced time by the anneal duration in ns.

Each schedule row is `(time_ns, Gamma_GHz, B_GHz)`. Times increase from zero
to the final time. Choose either a uniform `dt` that divides the duration
or `time_grid` with strictly increasing interval boundaries from zero
through the final time. The solver interpolates fields at each midpoint.
Each bond appears once.
`hamiltonian` is either a uniform real $J$ or a vector in `lattice.edges`
order. The transverse term uses a minus sign,

$$
H/h=-{\color{blue}\Gamma(t)}\sum_i X_i+
{\color{purple}B(t)}\sum_{(i,j)} J_{ij} Z_iZ_j .
$$

Use `initial_state="ground"` for the internal ground state of each region
at positive initial $\Gamma$. Preparation excludes cut bonds for every
bath. The other choices are `"plus"` for $+X$ or normalized complex
product kets of shape `(number_of_sites, 2)` in resolved chain order.
All output matrices use this same order. For an angular-frequency Hamiltonian,
divide both fields by $2\pi$.

Near $+X$ ground preparation iterates in the X basis. If a fallback is
needed, it solves in the even sector because the lowest odd level can
lie within rounding error of the ground energy. For full propagation,
the solver then expands the even vector. NumPy uses a matrix-free SciPy
solve. Torch uses dense diagonalization through 512 even-sector amplitudes
and a matrix-free shifted iteration above that size. The latter raises
if its residual check has not passed in
4096 steps. The dense Torch fallback differentiates a unique ground state
through first order, including when excited levels coincide.

`list(sim.ising_gates(schedule, dt))` exports the physical symmetric
RX/RZZ circuit in that same chain order for comparisons. Prepare the initial
state separately. The export represents the full physical Hamiltonian
before any boundary approximation. Set the same bath and reconstruction
on both simulators to compare a product-state run.
The original schedule is required for a conditional bath.

### Share one anneal with MPS, MPO and PEPS

```python
from pepsy.optimizers import BlockedMpsSimulator, CoherentCoreSimulator
from pepsy.tensors import OneDMap, ps_to_peps

mapper = OneDMap(2, 2)
peps = ps_to_peps(2, 2, theta=0.4)
args = dict(mapper=mapper, hamiltonian=[-0.4, 0.2, -0.8, 0.9])
core = CoherentCoreSimulator(peps, core_size=4, reconstruction="linear", **args)
blocked = BlockedMpsSimulator(
    peps, blocks=[(3, 1), (2, 0)], chi=16, cutoff=0, **args
)
schedule = [(0, 1.1, 0.6), (0.05, 0.3, 1.1)]
grid = [0, 0.015, 0.05]
gates = list(core.ising_gates(schedule, time_grid=grid))
matrices = list(core.ising_gates(schedule, time_grid=grid, format="dense"))
local = list(core.ising_gates(schedule, time_grid=grid, format="peps"))
for sim in (core, blocked):
    result, info = sim.run(schedule, time_grid=grid, return_info=True)
    print(result.sites, result.z, info["time"], sim.backend_info())
```

Both simulators export the same full RX/RZZ stream. Use `gates` for
[MPS](mps.md) or [DMT](dmt.md) replay, `matrices` for an [MPO](mpo.md)
density operator in chain order, and `local` for a [PEPS](peps.md) with
2D supports. Pass the matching initial state to each optimizer. The
[interoperability test](../../../tests/test_ccs_interop.py) compares these
paths on asymmetric complex kets and continues the blocked run as a qubit MPS.

## Which statevectors are evolved?

For a chain or ring ordered along its bonds the default cover contains every
interval of length `core_size`, including seam crossings on a ring.
For `ClusterLattice.square` the cover contains maximal rectangles of area
at most `core_size`, including wraps on periodic axes. For any graph,
`regions=[(a,b,c), (b,c,d)]` specifies a cover using site labels. Every site
must appear. Within one region each site must be distinct, including
when a position and a coordinate map to the same site. The simulator
adds all nonempty intersections, even beyond
pairwise overlaps. For this example the overlap $(b,c)$ has weight $-1$.
Weights follow [Eq. 6](https://arxiv.org/pdf/2612.39709v2#page=3),

$$
{\color{blue}w_R}=1-\sum_{S\supsetneq R}w_S.
$$

`sim.region_weights` gives the nonzero counts. With automatic rectangles
and a spin-flip symmetric Ising evolution, components with independent
dynamics have block-diagonal ZZ matrices. Their weights combine. For
conditional baths a shared outside neighbor prevents this split. Explicit
covers and user-supplied kets retain disconnected intersections.

Each full region uses $2^{|R|}$ amplitudes at 8 bytes for complex64 or 16
bytes for complex128. The even sector halves this count.
`sim.statevector_bytes` estimates the largest ket for a streamed anneal or
the sum over all core kets retained for circuit replay. A self-consistent
bath adds $2^{|B|}$ complex amplitudes per exterior cluster $B$ per active
region, unless symmetry removes the field. The planner includes this cost
separately from `statevector_bytes`. A transactional replay can also require
a second set of kets. Temporary diagonals, boundary
patterns and rotations use extra memory. All requested readouts accumulate
dense matrices of lattice size. Large caps and covers with many intersections
can be expensive.

## Use spin-flip symmetry

For an Ising schedule, `spin_flip_symmetry="auto"` uses the even sector
when flipping all spins leaves the Hamiltonian and preparation invariant.
Eligible preparations are `"ground"`, `"plus"` and fixed product kets with
equal amplitudes on each spin. This includes conditional projection and
mean-field baths with a symmetry-enforced zero field.

The simulator uses full kets for circuit replay, other product inputs,
trainable input kets, and nonzero or trainable frozen fields. A trainable
field at zero can have a nonzero response. `True` requires an eligible
schedule and raises on incompatible inputs. `False` uses full statevectors
for propagation and readout. `sim.spin_flip_symmetry` reports the resolved choice.

For $q$ spins, store the normalized coefficients of the complementary
pairs with the highest bit fixed to zero,

$$
{\color{blue}\lvert x\rangle_+} =
\frac{\lvert 0,x\rangle + \lvert 1,\bar x\rangle}{\sqrt{2}},
\qquad
{\color{purple}X_{q-1}}\lvert x\rangle_+ = \lvert\bar x\rangle_+ .
$$

Here $\bar x$ flips all $q-1$ stored bits. Ground preparation, transverse
rotations and ZZ readout use these pairs directly. The single-spin Z
expectations vanish. The CUDA kernel reads the complementary amplitude
in its first pass, including for cores larger than one CUDA block.

## Choose propagation precision

The default `precision="native"` follows the selected backend dtype.
Use `precision="mixed"` for complex64 evolution with double-precision
ground preparation, schedule interpolation, readout and reconstruction.
`mixed_precision_min_size` counts physical spins before symmetry reduction.
It defaults to one. Smaller cores use complex128 throughout. Gate replay
supports native precision only.

```python
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator

sim = CoherentCoreSimulator(
    lattice=ClusterLattice.square(3, 4), hamiltonian=-1, core_size=8,
    precision="mixed", mixed_precision_min_size=6, spin_flip_symmetry="auto",
)
plan = sim.execution_plan(schedule_steps=10)
print(plan["propagation_dtypes"], plan["readout_dtype"])
result = sim.run([(0, 1.2, 0.3), (0.1, 0.5, 0.9)], dt=0.01)
print(result.info["max_norm_error"])
```

`backend_info()` describes the base arrays, which are complex128 in mixed
mode. Check `propagation_dtypes` for the actual dtype by core size. For a
20-spin region the full complex128 ket uses 16 MiB, the even ket uses
8 MiB and the even complex64 ket uses 4 MiB. A larger batch or the
double-precision workspace can still determine peak memory.

Check mixed results against native complex128 at the same readouts.
Inspect `result.failures` and the minimum inverse eigenvalue, especially
near singularity. The [annealing runner](../../../examples/ccs_annealing.py)
accepts `--precision paper` for the physical size cutoffs of
[Appendix D.1](https://arxiv.org/pdf/2612.39709v2#page=14) on one selected
device. With `--backend torch-cuda`, add `--gpu-min-size paper` to match
the CPU/GPU split as well. Use `--precision mixed --mixed-precision-min-size 15` for a custom
cutoff or `--precision native --no-spin-flip-symmetry` for a full reference.

## Plan memory and batch execution

Call `sim.execution_plan` before running to inspect estimated peak bytes,
fixed storage, budget and batch sizes. The simulator replans at each run
and records the result in `result.info["execution_plan"]`.

- For `read_steps=[0, 10, 40]` on a schedule, use
  `sim.execution_plan(readouts=3, schedule_steps=40)`. The last index
  determines how many midpoint fields are interpolated. The default
  `schedule_steps=0` estimates core work without interpolation.
  `schedule_preparation_bytes` estimates temporary and retained storage
  during interpolation, `schedule_bytes` counts the two retained fields
  per step and `schedule_host_bytes` estimates host scratch.
- For circuits, count distinct readouts including the final step even
  when only earlier measurements are returned. Omit `schedule_steps`.

| Constructor option | Default | Effect |
| --- | --- | --- |
| `batch_size` | `"auto"` | Cap the number of simultaneous cores. A positive integer specifies an upper bound. |
| `memory_budget` | `"auto"` | Use half the available memory when measurable. Supply bytes to set a limit or `None` to disable the memory check. |
| `cuda_fusion` | `True` | Allow the optional fused Torch CUDA Ising update. |
| `gpu_min_size` | `None` | On Torch CUDA schedules, set the smallest GPU size in physical spins or use `"auto"`. |
| `cuda_fast_phase` | `False` | Use approximate CUDA trigonometry only for fused complex64 diagonal phases. |

The planner counts dense readouts and scratch space, statevectors,
environment arrays and the two generations of a live circuit. It reduces
each batch until its estimated forward storage fits. A `MemoryError` before
evolution means either interpolation or a single core plus retained
storage exceeds the budget. Try an earlier final readout, fewer readouts
or a smaller core. Changing core size can change the
physical approximation.

The estimate covers a forward run. Leave headroom for inputs, autograd
history, allocator and library workspaces, compilation and other processes.
The automatic budget uses allocator information on CUDA and available
physical pages on supported CPU hosts. If neither is available only the
batch size cap applies. Set an explicit budget on hosts with job limits.

For a Torch CUDA schedule, `gpu_min_size="auto"` uses
`mixed_precision_min_size` in mixed mode or 14 physical spins in native
mode. This is a heuristic. The planner can move a whole size group to the
other device if even one region would exceed its assigned budget.
An integer threshold fixes the assignment. NumPy and Torch CPU remain
on the host. Circuit replay requires `gpu_min_size=None`.

With a split, an explicit byte budget applies separately to each device.
Inspect `devices_by_size`, `spilled_sizes`, `estimated_peak_bytes_by_device`
and `memory_budget_bytes_by_device`. The overall `estimated_peak_bytes`
is the larger device peak. During inference one CPU batch can run ahead
while CUDA evolves other sizes. Tracked gradients or insufficient room
for the prefetched readouts disable that overlap. The runtime plan reports
`concurrent` when a CUDA model assigns work to the CPU. CPU moments
return to CUDA for reconstruction in the original order. Check actual
timings on the target hardware before choosing a threshold.

Schedule batches group equal-size cores with independent baths. A conditional
spin attached to more than two core sites requires ordered rotations and
keeps its own solve. Active multi-spin baths also run one core at a time.
Isolated circuit cores can share a replay when the
installed gates and their local operand order match. Mean-field circuits
retain individual gate and bath ordering.

With CuPy and a working CUDA compiler, the simulator can apply several
transverse rotations in shared memory and include the diagonal phase in
the final pass. When each exterior spin couples to at most one core
spin, the kernel also scales the internal energies there. Mixed mode
rounds the angle once, after the two double-precision products.
Shared exterior spins retain their conditional energy corrections.
Torch owns the output on its current stream. Trainable
operands, unsupported layouts or a missing compiler use native array
operations. `fused_layers` counts fused batch updates across a schedule,
including transverse half steps. Large updates can span multiple launches.
Use `batch_size=1, cuda_fusion=False` for a serial reference. The
[annealing example](../../../examples/ccs_annealing.py) accepts
`--batch-size`, `--memory-budget` in bytes and `--no-cuda-fusion`.

For a rounding sensitivity check, `--cuda-fast-phase` selects CUDA's
`__sincosf` for the diagonal phase. The transverse rotations and double
precision use standard functions. Compare `fast_phase_layers` in the runtime
plan, `max_norm_error` and reconstructed pairs with a native double run.
The count is zero on a fallback path. The [7 ns comparison](../../development/notes/2026-12-29-coherent-cores.md#conditional-cylinder-at-7-ns)
illustrates how this option can change the result.

## Choose a mean-field environment

Use `bath="mean-field"` to hold exterior Z moments fixed. They default to the
initial product moments, or zero for `"plus"` and `"ground"`. Override them
with `bath_magnetization` as a scalar or one real number per site in chain
order, each in $[-1,1]$. This option is specific to frozen fields.

Use `bath="self-consistent"` for the
[reciprocal fields of the original CCS paper](https://arxiv.org/pdf/2612.17309#page=3).
Every core, including each overlap, has its own exterior. No reconstructed
observable enters the evolution. By default each exterior spin evolves
as a separate one-qubit ket.

To retain correlations within pairs, pass `bath_clusters=[(0, 1), (2, 3), (4, 5)]`.
Use disjoint groups in the same site convention as `regions`. For each
core, remove its own sites from each group and keep the nonempty remainders.
Unlisted exterior sites evolve individually. For example, the core
`(1, 2, 3)` sees a singleton at 0 and a coherent pair at 4 and 5.
`sim.bath_clusters` reports the explicit groups in physical labels.

```python
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.tensors import ps_to_mps

psi = ps_to_mps(6, theta=0.3)
schedule = [(0.0, 0.7, 0.5), (0.2, 0.3, 0.8)]
for bath in ("isolated", "mean-field", "self-consistent", "conditional"):
    model = CoherentCoreSimulator(
        psi, core_size=3, hamiltonian=-1, bath=bath, reconstruction="linear",
    )
    result = model.run(schedule, dt=0.01)
    print(bath, result.z_mag, result.z_sq)

pairs = CoherentCoreSimulator(
    psi, core_size=3, hamiltonian=-1, bath="self-consistent",
    bath_clusters=[(0, 1), (2, 3), (4, 5)], reconstruction="linear",
)
print(pairs.bath_clusters, pairs.run(schedule, dt=0.01).z_sq)
```

For a core site $i$ and exterior spin $b$, let $m_j=\langle Z_j\rangle$
after the first transverse half step. The reciprocal approximation is

$$
B J_{ib} Z_i Z_b \ \longrightarrow\
B J_{ib}\big({\color{blue}m_b Z_i}+{\color{purple}m_i Z_b}-m_i m_b I\big).
$$

Frozen fields keep only the first term. Reciprocal fields drive both
spins and also couple different bath clusters by the same rule. Bonds
within a cluster act exactly on its joint ket. The scalar
shift changes only the global phase. All $m_j$ are conserved within a ZZ
layer, so one simultaneous evaluation suffices for that layer. The next
transverse rotations can change them. This is time-dependent cluster mean
field with no iterative ground-state solve at the boundary.

**Spin-flip symmetry matters.** For `"ground"` or `"plus"` in an Ising
schedule, both mean-field choices with their defaults reduce to isolation.
The simulator records this shortcut in `info["zero_field_by_symmetry"]`.
A nonzero frozen field breaks the symmetry. General circuits can break it
even when prepared in `"plus"`, so replay evaluates the fields explicitly.
The [periodic 4×4 example](../../../examples/ccs_mean_field.py) uses tilted
spins to exercise feedback and checks both paths against one another.
Pass `--clusters` to include pairs and four-spin rows.
Both this example and the [annealing runner](../../../examples/ccs_annealing.py)
accept `--backend numpy`, `--backend torch-cpu` and `--backend torch-cuda`.

For gate replay, each two-site interaction crossing a cut must be an RZZ
rotation. This also applies to gates between different bath clusters.
Within a core or one exterior cluster a general two-qubit unitary is
allowed, provided it never crosses a cut in any retained solve.
The simulator rejects unsupported interactions before replacing the queue.
Single-qubit gates can be arbitrary. Use `("rzz", theta, i, j)` to keep
the full generator angle. A dense RZZ matrix $U$ supplies only the
principal value $\theta/2=\arg U_{01,01}$. The matrix snapshots in
`gate_stream` have the same limitation. Keep the symbolic stream to replay
angles beyond a full turn under mean-field projection.

## What does the conditional bath change?

`bath="isolated"` keeps only internal bonds. With `bath="conditional"` each
external spin $b$ follows the ground state of $-\Gamma X_b+f_b(z) Z_b$ for
each configuration $z$ of the core. This model neglects interactions between
external spins, their excitations and memory. Define

$$
f_b(z)=B\sum_{i\in R\cap N(b)} J_{ib}z_i,\quad
\omega_b=\sqrt{\Gamma^2+f_b^2},\quad
\theta_b=\operatorname{atan2}(f_b,|\Gamma|).
$$

For $z^{(i)}$ obtained by flipping site $i$, the projected matrix has
[the two corrections in Appendix B](https://arxiv.org/pdf/2612.39709v2#page=10),

$$
\begin{aligned}
(H_R/h)_{zz}&=B\sum_{(i,j)\subset R}J_{ij}z_i z_j
-{\color{purple}\sum_b\omega_b(z)},\\
(H_R/h)_{z^{(i)},z}&=-\Gamma\,{\color{blue}\prod_b
\cos[(\theta_b(z^{(i)})-\theta_b(z))/2]} .
\end{aligned}
$$

For a single neighbor the energy shift is constant and the overlap is
$|\Gamma|/\omega_b$. A shared bath spin can also mediate a diagonal interaction.
The annealing model assumes $\Gamma\ge0$. A fixed opposite sign is equivalent
to a basis flip on the bath. No adiabatic continuation through a degeneracy
is assumed. At $\Gamma=f_b=0$ the bath ground state is ambiguous.
Pepsy sets the angle to zero and uses a zero subgradient for $\omega_b$.

Fields are linearly interpolated at each midpoint. Each step applies half
the flips in site order, the full diagonal phase, then half the flips in
reverse order. Consecutive transverse half steps can fuse when their
coefficients are configuration independent. Trailing diagonal phases leave
ZZ readouts unchanged.

## Reading the result

`result.z` is the inclusion-exclusion sum of the single-site Z expectations.
`result.z_mag` is its spatial mean. `result.z_sq` is the mean over every
entry of the selected ZZ matrix, diagonal included. The default is linear
for circuits, where computational-basis inputs often have singular ZZ
matrices, and inverse for annealing schedules.

`result.info` records the step, coverage, statevector storage estimate, largest
deviation of a core squared norm from one, minimum local eigenvalue, and
reconstruction failures. The latest completed step also populates `sim.info`.
The `gates` count is cumulative since reset. Schedule `time` is in ns.
With `diagnostics=True`, `max_overlap_disagreement` gives the largest
spread of a raw pair estimate across all cores containing it. A small
spread cannot rule out an error shared by every core.

`run_trajectory(schedule, dt, read_steps=[0, 10, 40])` returns a dictionary
of `CoreResult` objects indexed by step. Step zero is the prepared state.
`run` gives just the last readout. The local matrices are raw moments
$C^R_{ij}=\langle Z_i Z_j\rangle_R$. For embedding $E_R$ by zeros, form

$$
T_f=\sum_R {\color{blue}w_R} E_R[{\color{purple}f(C^R)}],
\qquad \mathcal N(A)_{ij}=A_{ij}/\sqrt{A_{ii} A_{jj}}.
$$

| `result.matrices` key | Local transform | Full matrix |
| --- | --- | --- |
| `"linear"` | $C^R$ | $T_f$ |
| `"inverse"` | $(C^R)^{-1}$ | $\mathcal N(T_f^{-1})$ |
| `"log"` | matrix logarithm | $\mathcal N(\exp(T_f))$ |

All three use the same solves. Linear assigns zero to the
`sim.uncovered_pairs` pairs outside the retained regions. The nonlinear
methods can estimate them through other sites. Local matrices must be
positive definite for either nonlinear method. The inverse kernel must
also be positive definite. `result.inverse_min_eigenvalue` gives its smallest
eigenvalue when available. A tiny positive eigenvalue can be a rounding
artifact. The simulator checks borderline cases by Cholesky factorization
of the original matrix. No spectral clipping or diagonal shifts are applied.

If a finite log sum produces an invalid normalized spectral exponential
during inference, the simulator retries a direct matrix exponential on
the same device and sets `result.info["log_exp_fallback"]`. Both paths
cancel a common exponential scale during normalization. This retry
requires all local positivity checks to have passed.

`result.failures` records unavailable methods. `result.correlation_matrix`
raises `ValueError` if the selection failed. Linear remains available even
when indefinite. Positive definiteness alone does not ensure physical
binary-spin correlations. The [benchmark](../../../examples/ccs_annealing.py)
checks the three-spin inequalities from Appendix G. See the
[validation record](../../development/notes/2026-12-29-coherent-cores.md)
for measured errors and limitations. The
[ensemble runner](../../../examples/ccs_ensemble.py) saves each disorder
seed and computes Table III means only when every required seed has a
prediction and reference. It reports the first five diamond seeds separately.

Run the additional cylinder controls from Table II with
`python -m examples.ccs_ensemble "$DATA" "$OUTPUT" --bath-controls --backend torch-cuda`.
These four cases use separate prediction files. The other three rows
reuse the ordinary cylinder runs. Use `--score-only` on each group to
rescore saved predictions. When both `instances/` and `ADV1.csv` are
present, rescoring verifies the input digests. With correlations alone
the report marks `inputs_verified` false. Both ensemble runners record
`reference_sha256` over the reference array in C order. See the
[ensemble comparison](../../development/notes/2026-12-30-ccs-ensembles.md).
