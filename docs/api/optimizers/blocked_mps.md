# Blocked MPS annealing

Use `pepsy.optimizers.BlockedMpsSimulator` to evolve **one open MPS**
over a disjoint partition of spins. Each block of $k$ spins retains all
$2^k$ local states. The MPS bond dimension $\chi$ limits entanglement
between blocks. [Overlapping cores](ccs.md) have a separate statevector
per region and combine their readouts.

```python
from pepsy.operators import ClusterLattice
from pepsy.optimizers import BlockedMpsSimulator

lattice = ClusterLattice(6, [(i, (i+1) % 6) for i in range(6)])
sim = BlockedMpsSimulator(
    "ground", lattice=lattice, blocks=[(0, 1), (2, 3), (4, 5)],
    hamiltonian=-1.0, chi=16, cutoff=1e-7,
)
schedule = [(0, 2.0, 0.1), (0.1, 0.2, 1.0)]
reads = sim.run_trajectory(schedule, dt=0.005, read_steps=[0, 10, 20])
print(reads[20].correlation_matrix, reads[20].info)
psi = sim.optimizer.p
```

Provide physical labels in MPS order. Include each site once. Within
each block, the first spin is the most significant bit. In the X basis
bit zero means $+X$. The closing bond in this example spans the open
chain. `hamiltonian` accepts a scalar or one value per `lattice.edges`
entry. Every run starts from the supplied preparation.

For spinful or spinless fermions, use [native fermionic blocks](fermionic_blocks.md)
with the charge-conserving gate stream and an open product MPS.

## Evolution and compression

Rows are time in ns, $\Gamma$ and $B$ in GHz. The solver interpolates
the fields at interval midpoints. Choose uniform `dt` or a strictly
increasing `time_grid` of interval **boundaries** from zero through
the final time. The real-time step for $H/h=-\Gamma\sum_i X_i+
B\sum_{ij}J_{ij} Z_i Z_j$ is

$$
U(\Delta t)\simeq
{\color{blue}R_X}\,
{\color{purple}e^{-2\pi i B\Delta t\sum_{ij}J_{ij}Z_iZ_j}}\,
{\color{blue}R_X},
\qquad R_X=e^{i\pi\Gamma\Delta t\sum_i X_i}.
$$

- `"plus"` starts in the $+X$ product state. `"ground"` prepares an
  approximation from that state at fixed initial fields with
  `imaginary_steps=60` and `imaginary_dt=0.005` ns by default.
  Alternatively supply normalized Z-basis product kets in lattice
  order, a bond-one open MPS or a bond-one PEPS. A `mapper=OneDMap(...)`
  sets the chain order for integer block positions and readout. For a
  coordinate grid, blocks can also use physical labels. The
  [shared anneal example](ccs.md#share-one-anneal-with-mps-mpo-and-peps)
  shows how to export the circuit for other optimizers.
- Internal ZZ interactions act inside each physical leg. A **star**
  groups cross-block interactions sharing one spin into one exact MPO
  of bond dimension two, including identity sites across gaps.
  `grouping="min-span"` uses SciPy MILP to minimize the sum of star
  spans for the supplied block order. This objective measures the number
  of bonds traversed. It provides no guarantee on truncation error.
  `grouping="edges"` retains one MPO per cross-block edge in input order.
  `sim.star_edges` lists their edge indices in forward order.
- Real-time steps alternate reverse and forward star order, starting
  in reverse. [MpsOptimizer](mps.md) uses direct compression after each
  star with `cutoff_mode="rsum2"`. The default cutoff allows a relative
  discarded squared weight of $10^{-7}$ per split. The hard cap `chi`
  can discard more. Use `cutoff=0` and sufficient rank for exact
  comparisons at fixed step size.
- The default `compression="star"` applies the bond-two MPO in its
  contiguous window. It sweeps QR to the right, then SVD to the left.
  Both parity sectors share a single `chi`. Singular values compete
  by magnitude, with even parity first on exact ties. The rank decision
  uses double-precision sums on the host. On CUDA this synchronizes
  each split. By default the retained factors stay on the selected device.
- `compression="quimb"` uses the general direct sub-MPO implementation
  for comparison. It raises if retaining a whole degenerate multiplet
  exceeds `chi`. Finite-rank trajectories can differ between the two
  compressors even when their maximum bond dimensions agree.
- `spin_flip_symmetry=True` uses optional Symmray Z2 sectors for
  `"plus"` and `"ground"`. In this mode the physical leg groups even
  X words first, then odd X words, each in ascending binary order.
  The default uses dense block tensors. Dense truncation may drift out
  of the even sector.
- Select NumPy or Torch CPU/CUDA with [`to_backend`](ccs.md#select-a-state-backend).
  Propagation follows the selected complex dtype. The local operator
  tables grow as $4^k$. `memory_budget` checks `sim.table_bytes` for
  the static XOR, parity and identity tables alone. The default
  `"auto"` uses half of measurable free memory. Supply bytes or `None`
  to disable the check. Allow additional space for MPOs, MPS tensors,
  decomposition workspaces and measurement environments.

## Choosing the order and the rank

The default `block_order="input"` uses your supplied order.
`block_order="weighted"` reorders whole blocks to reduce
$\sum_{ij}|J_{ij}|\,|b(i)-b(j)|$, where $b(i)$ is the position of
the block containing spin $i$. It tests single-block insertions from
the input order and, for a connected graph with an isolated second
Laplacian eigenvalue, a spectral order. This is a local search. It can
increase the number of star splits or the physical error. It never
changes labels inside blocks. Use `sim.blocks` to save the selected
order. The result includes `block_permutation` (new position to input
position), `input_weighted_span` and `weighted_span`. The ordering
decision is discrete. For parameter optimization, freeze the selected
order if you need the same circuit throughout.

For a variable rank budget, set `adaptive_chi` to a working cap below
the hard cap `chi`. A split that fits under the working cap uses the
ordinary cutoff. Otherwise the solver checks the squared fraction
discarded at the working cap **before** truncation. It keeps additional
values only as needed to get below `adaptive_tolerance` (default
$10^{-5}$), up to `chi`. Each split starts a fresh decision. Both
parities still share a single cap. The adaptive tolerance must be at
least `cutoff` and strictly between zero and one. Leave
`adaptive_chi=None` for the standard cutoff and hard cap.

## Batched Torch simulations

Use independent simulators for different couplings. They must share a
Torch device, dtype, time grid and number of imaginary-time steps.

```python
import torch
from pepsy.backends import build_backend

convert = build_backend("cpu", torch.complex128, set_default=False)
sims = [
    BlockedMpsSimulator(
        "ground", lattice=lattice, blocks=[(0, 1), (2, 3), (4, 5)],
        hamiltonian=j, chi=16, adaptive_chi=4, block_order="weighted",
        to_backend=convert,
    )
    for j in (-1.0, -0.7)
]
results = BlockedMpsSimulator.run_batch(sims, schedule, dt=0.005)
print(results[0].info["batch"])
```

For CUDA change the device to `"cuda"`. The call returns final results
in input order. Each simulator retains its own optimizer. The default
`svd_device="same"` groups compatible QR and SVD panels without padding, then reads the
short spectra together and chooses ranks independently. `info["batch"]`
reports group totals for instances, panels, factorization calls and
spectrum transfers. The number of batches depends on the sector sizes.
Account for the combined memory of all states and workspaces. The
static table budget applies to each simulator individually.

For small panels, try
`BlockedMpsSimulator.run_batch(sims, schedule, dt=0.005, svd_device="cpu")`.
The MPS, gates, QR and readout stay on the simulation device. At each
bond the solver copies all panels in a group to the host together,
applies the registered Torch CPU SVD to each panel, and returns the
retained factors together. It uses the same rank and loss rules. Torch
copies preserve gradients with a differentiable CPU SVD policy.
The batch diagnostics include `svd_device`, `cpu_svd_groups` when used
and `svd_bytes_to_cpu` and `svd_bytes_from_cpu` for device transfers.
Allow host memory for full thin SVDs and compare with CPU-only replay.
Transfer costs and the crossover in speed depend on panel sizes.

The direct star path honors the registered Torch SVD policy. For
small CUDA panels, compare the two non-approximate drivers on your
device. The examples accept `--device cuda --svd-driver gesvd` or
`--device cuda --svd-driver gesvdj`. Omitting the flag preserves the
existing backend policy. A driver change requires a fresh ensemble
output directory. In Python the equivalent scoped call is

```python
from pepsy.backends import TorchLinalgConfig

with TorchLinalgConfig(svd_driver="gesvd").activated():
    results = BlockedMpsSimulator.run_batch(sims, schedule, dt=0.005)
```

Use CUDA simulators in this snippet. Torch linear algebra registration
is process-wide while the context is active.

## Diagnostics

Each result's `info` records the compression method and current
`max_bond`. The star method also reports one entry per inter-block
bond, from left to right, accumulated from preparation through that read.

| Key | Meaning |
| --- | --- |
| `bond_splits` | Number of star truncations attempted |
| `peak_bond_dimensions` | Largest retained rank after a split |
| `mean_bond_dimensions` | Mean retained rank across splits on this bond |
| `expanded_splits` | Adaptive splits using more than the working cap |
| `tolerance_misses` | Adaptive splits that could not satisfy the tolerance at the hard cap |
| `max_discarded_weights` | Largest fraction of squared singular values discarded in one split |
| `sum_discarded_weights` | Sum of those local fractions, useful for locating heavily truncated bonds |

Untouched bonds have zero counters. A sum of local losses does not
estimate the final infidelity. With `diagnostics=True` the star method
also checks parity structure and the canonical center. It reports
`checked_stars`, `max_isometry_error`, `max_norm_balance_error` across
successive splits and `max_normalization_error` after normalization.

For either compressor, `overlap_diagnostics=True` contracts the target
overlap at every preparation star. `info["last_preparation_overlap"]`
contains the last diagnostic or `None` if there was no preparation.
These contractions are expensive and disabled by default. Normalization
and truncation still run. Ordinary `MpsOptimizer` calls outside the
simulator retain their usual diagnostic behavior.

## Continue as a qubit MPS

```python
row, info = sim.run(schedule, dt=0.005, return_info=True)
print(row.sites, sim.backend_info(), info["max_bond"])
opt = sim.to_mps_optimizer(gates=[("H", 0), ("CNOT", 0, 3)])
opt.run(cutoff=0, progbar=False)
print(opt.logical_order)
sim.reset()
```

`to_mps_optimizer()` copies the last ket, converts each block to the Z
basis and splits its physical leg exactly. The resulting qubit MPS has
dense tensors, including when the original blocks use Z2 parity. Physical
sites stay in flattened block order. Gates and logical measurements use
positions in `row.sites` through [the persistent layout](mps.md#start-from-an-ordered-mps).
The new internal bonds can exceed the original inter-block rank. Supply
`chi` to control subsequent compression. The export performs no swaps
or truncation and requires no global statevector. `reset()` releases
the simulator's previous optimizer and diagnostics.

## Readout and benchmarks

`run` returns the final `CoreResult`. `run_trajectory` returns a mapping
from requested interval counts to results. Step zero follows preparation.
Two MPS sweeps compute normalized `z` and `correlation_matrix` in
double precision in `lattice.sites` order. The sole matrix key is
`"mps"`. No inverse reconstruction or bath is involved.

After a successful run, `sim.optimizer.p` holds the state at the last
requested interval. With `skip_diagonal_tail=True` it stops after the
last nonzero transverse midpoint. Exact ZZ evolution leaves all these
moments invariant. Skipping the tail also avoids further compression.
Check `result.info["evolved_steps"]` before using the retained state for
other observables.

The [benchmark runner](../../../examples/ccs_blocked_mps.py) accepts the
[same data](../../development/notes/2026-12-29-coherent-cores.md#reproduction)
as OC-CCS. It uses the integration grids and preparation from
[Appendix D.2](https://arxiv.org/pdf/2612.39709v2#page=14). Use
`--symmetry` for parity-resolved compression, `--device cuda` for
Torch CUDA and `--dtype complex128` for a double-precision check.
The runner defaults to NumPy complex64. The dimer order follows the
published coordinates. The cylinder and diamond defaults are example
orders. Pass `--blocks` with a JSON list of lists of integer spin
numbers to reproduce a specific order.

Both runners accept `--block-order balanced` (also `--balanced-blocks`)
to search for a partition and order separately for each seed. The [search](../../../examples/ccs_layout.py)
minimizes the sum of squared crossing weights over chain cuts, using
only the absolute Ising couplings. It can rotate the contiguous 3, 3, 2
groups on each cylinder ring, swap spins between diamond blocks, or
move intact dimers. The dimer order can then differ from Appendix D.2.
For the cylinder, `--block-order ring-search` tries eight starting
offsets and keeps the lowest cut objective. These searches generate
their own blocks. Choose `input` (default) or `weighted` for an explicit
partition. Lower cut weights do not guarantee lower error. Both runners
accept `--cutoff` (default `1e-7`) and Torch `--svd-device cpu`, including
single-instance runs. Single predictions record input and resolved blocks.
The ensemble includes layout and truncation settings in its resume key.

```bash
python -m examples.ccs_blocked_mps "$DATA" --duration 2 --chi 32 --symmetry --pdf "$DATA/paper.pdf"
python -m examples.ccs_blocked_mps "$DATA" --name dimer --duration 20 --chi 32 --symmetry
python -m examples.ccs_blocked_mps "$DATA" --name diamond --duration 20 --chi 128 \
    --symmetry --balanced-blocks --pdf "$DATA/paper.pdf"
```

The [ensemble runner](../../../examples/ccs_mps_ensemble.py) uses the
MPS-CCS subset of Table III. It saves one prediction per seed. Results
can be resumed or rescored with the same inputs and settings. A full
run without `--case` selects all five cases. Add `--all-seeds` for
twenty seeds even when the paper uses five. For example,

```bash
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --case cylinder-2 \
    --diagnostics-only --pdf "$DATA/paper.pdf"
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --case cylinder-2 --score-only
```

The second command requires the archived King references. The loader
accepts `correlations.zip`, a `data_dwave.zip` containing the same paths
under `data_dwave/`, or extracted directories. Use `--device cuda
--batch-size 2` to batch pairs of instances. Add `--svd-device cpu`
for the hybrid path, including the last group if it contains one seed.
Omit `--svd-driver` in this mode. Choose separate output directories
when changing the layout, tolerance, SVD placement or backend.

For independent workers, assign disjoint seeds with `--case cylinder-7
--predict-seed 3` and batch size one. Each worker saves one prediction.
Run the complete case with `--score-only` after all workers finish.
The scorer verifies the input digests, settings and block orders.
See the [ensemble measurements](../../development/notes/2026-12-30-ccs-ensembles.md).

See the [7 ns and full-anneal measurements](../../development/notes/2026-12-29-ccs-anneals.md),
[layout and CUDA measurements](../../development/notes/2026-12-29-blocked-layout.md),
[five-case review](../../development/notes/2026-12-29-blocked-review.md),
[rank and batch measurements](../../development/notes/2026-12-29-blocked-ensembles.md),
[compression comparison](../../development/notes/2026-12-29-star-compression.md)
and [initial validation](../../development/notes/2026-12-29-blocked-mps.md)
for accuracy, timing scope and remaining reproduction gaps.
