# Overlapping coherent cores

Use `CoherentCoreSimulator` to estimate Z and ZZ by evolving overlapping
statevectors. Choose the interface by the information available at the boundary.

| Input | Boundary model | Repeated calls |
| --- | --- | --- |
| Product state and unitary gates | Isolated, frozen or self-consistent mean field | Replay on live core and bath states |
| Ising couplings and field schedule | All three, plus conditional projection | Start each anneal from the supplied preparation |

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

This interface accepts NumPy or Torch bond-one open qubit MPS inputs, product kets
or `"plus"`. A product MPS is normalized site by site to remove scalar
bond gauges. Queue entries are ordered one- or two-qubit unitaries in the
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
The simulator resolves placement at construction. Real single and double
precision states use complex64 and complex128 respectively.

Symbolic matrices are checked at their construction precision and placed
on the state backend. Supply dense gates on the same backend and device.
Torch also requires the state dtype. Use `sim.to_backend(matrix)` before
`apply_gate` or `set_gates`. Internal circuit segments use the shared
exact-batch engine and stop at exterior operations. Ising schedules retain
their specialized split evolution, including state-dependent conditional
rotations.

Core kets, bath states, Z, ZZ and scalar observables stay on the state
device. The simulator reads the bond mask and time grid on the host.
For inference, it checks local spectra and norm errors in batches.
Exact-batch may inspect small constant gates on the host. Call
`result.z_sq.item()` for a Python number or `autoray.to_numpy(result.z)`
for an explicit host readout.

Torch supports first derivatives through product kets, unitary gates,
real Ising couplings, field amplitudes, frozen moments and reciprocal
feedback. Supply trainable parameters as tensors. Times, step counts,
discrete gate choices and positivity decisions are fixed. The logarithmic
reconstruction uses a first-order derivative valid at repeated positive
eigenvalues. Singular and nonpositive cases still report failures.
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
print(sim.execution_plan(readouts=1))
schedule = [(0.0, 5.596, 0.113), (0.1, 2.0, 0.5), (0.2, 0.0, 1.0)]
result = sim.run(schedule=schedule, dt=0.005)
C = result.correlation_matrix
print(len(sim.region_weights), sim.uncovered_pairs, C.mean())
```

This short schedule illustrates the interface. For the paper, use the corrected
ADV1 samples and multiply reduced time by the anneal duration in ns.

Each schedule row is `(time_ns, Gamma_GHz, B_GHz)`. Times increase from zero
and the duration is an integer multiple of `dt`. Each bond appears once.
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

Near $+X$ ground preparation iterates in the X basis. If necessary NumPy
uses a matrix-free SciPy solve. Torch switches to dense diagonalization
through nine spins and a matrix-free shifted iteration above that size.
The latter raises if its residual check has not passed in 4096 steps.

`list(sim.ising_gates(schedule, dt))` exports the physical symmetric
RX/RZZ circuit in that same chain order for comparisons. Prepare the initial
state separately. The export represents the full physical Hamiltonian
before any boundary approximation. Set the same bath and reconstruction
on both simulators to compare a product-state run.
The original schedule is required for a conditional bath.

## Which statevectors are evolved?

For a chain or ring ordered along its bonds the default cover contains every
interval of length `core_size`, including seam crossings on a ring.
For `ClusterLattice.square` the cover contains maximal rectangles of area
at most `core_size`, including wraps on periodic axes. For any graph,
`regions=[(a,b,c), (b,c,d)]` specifies a cover using site labels. Every site
must appear. The simulator adds all nonempty intersections, even beyond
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

Each region uses $2^{|R|}$ amplitudes at 8 bytes for complex64 or 16
bytes for complex128.
`sim.statevector_bytes` estimates the largest ket for a streamed anneal or
the sum over all core kets retained for circuit replay. A self-consistent
bath adds two complex amplitudes per exterior spin per active region,
unless symmetry removes the field. A transactional replay can also require
a second set of kets. Temporary diagonals, boundary
patterns and rotations use extra memory. All requested readouts accumulate
dense matrices of lattice size. Large caps and covers with many intersections
can be expensive.

## Plan memory and batch execution

Call `sim.execution_plan(readouts=1)` before running to see the estimated
peak bytes, fixed storage, budget, largest batch and number of batches
per core size. Count distinct requested readouts. For circuits, include the
final step even if you only return earlier measurements. The simulator
replans at each run and records the result in `result.info["execution_plan"]`.

| Constructor option | Default | Effect |
| --- | --- | --- |
| `batch_size` | `"auto"` | Cap the number of simultaneous cores. A positive integer specifies an upper bound. |
| `memory_budget` | `"auto"` | Use half the available memory when measurable. Supply bytes to set a limit or `None` to disable the memory check. |
| `cuda_fusion` | `True` | Allow the optional fused Torch CUDA Ising update. |

The planner counts dense readouts and scratch space, statevectors,
environment arrays and the two generations of a live circuit. It reduces
each batch until its estimated forward storage fits. A `MemoryError` before
evolution means even one core plus the fixed storage exceeds the budget.
Try fewer readouts or a smaller core. Changing core size can change the
physical approximation.

The estimate covers a forward run. Leave headroom for inputs, autograd
history, allocator and library workspaces, compilation and other processes.
The automatic budget uses allocator information on CUDA and available
physical pages on supported CPU hosts. If neither is available only the
batch size cap applies. Set an explicit budget on hosts with job limits.

Schedule batches group equal-size cores with independent baths. A conditional
spin attached to more than two core sites requires ordered rotations and
keeps its own solve. Isolated circuit cores can share a replay when the
installed gates and their local operand order match. Mean-field circuits
retain individual gate and bath ordering.

With CuPy and a working CUDA compiler, the simulator can apply several
transverse rotations in shared memory and include the diagonal phase in
the final pass. Torch owns the output on its current stream. Trainable
operands, unsupported layouts or a missing compiler use native array
operations. `fused_layers` counts fused batch updates across a schedule,
including transverse half steps. Large updates can span multiple launches.
Use `batch_size=1, cuda_fusion=False` for a serial reference. The
[annealing example](../../../examples/ccs_annealing.py) accepts
`--batch-size`, `--memory-budget` in bytes and `--no-cuda-fusion`.

## Choose a mean-field environment

Use `bath="mean-field"` to hold exterior Z moments fixed. They default to the
initial product moments, or zero for `"plus"` and `"ground"`. Override them
with `bath_magnetization` as a scalar or one real number per site in chain
order, each in $[-1,1]$. This option is specific to frozen fields.

Use `bath="self-consistent"` to evolve each exterior spin as a separate
one-qubit ket. Every core, including each overlap, has its own exterior.
No reconstructed observable enters the evolution. This implements the
[reciprocal fields of the original CCS paper](https://arxiv.org/pdf/2612.17309#page=3)
with single-spin bath clusters. The frozen field is a simpler baseline.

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
```

For a core site $i$ and exterior spin $b$, let $m_j=\langle Z_j\rangle$
after the first transverse half step. The reciprocal approximation is

$$
B J_{ib} Z_i Z_b \ \longrightarrow\
B J_{ib}\big({\color{blue}m_b Z_i}+{\color{purple}m_i Z_b}-m_i m_b I\big).
$$

Frozen fields keep only the first term. Reciprocal fields drive both
spins and also couple pairs of exterior spins by the same rule. The scalar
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
Both this example and the [annealing runner](../../../examples/ccs_annealing.py)
accept `--backend numpy`, `--backend torch-cpu` and `--backend torch-cuda`.

For gate replay, each two-site interaction crossing a cut must be an RZZ
rotation. This also applies to a gate acting on two evolving exterior spins.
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
is assumed.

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
eigenvalue when available. No spectral clipping or diagonal shifts are applied.

`result.failures` records unavailable methods. `result.correlation_matrix`
raises `ValueError` if the selection failed. Linear remains available even
when indefinite. Positive definiteness alone does not ensure physical
binary-spin correlations. The [benchmark](../../../examples/ccs_annealing.py)
checks the three-spin inequalities from Appendix G. See the
[validation record](../../development/notes/2026-12-29-coherent-cores.md)
for measured errors and limitations.
