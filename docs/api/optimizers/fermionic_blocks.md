# Blocked fermionic MPS

Use `FermionicMpsSimulator` for a spinful Hubbard quench, or
[`blocked_fermion_mps`](#replay-a-hubbard-circuit) for a custom gate stream.
Both group adjacent sites into disjoint blocks. Each block keeps its full
Fock space. The virtual bonds of one open MPS carry entanglement between
blocks and act as finite quantum baths.

## Evolve a Hubbard product state

```python
from pepsy.optimizers import FermionicMpsSimulator

sim = FermionicMpsSimulator(
    [(0, 1), (1, 0), (0, 1), (0, 0), (0, 1), (1, 0)],
    blocks=((0, 1), (2, 3), (4, 5)), chi=16, symmetry="U1U1",
    t=1, U=-2, formula="mirrored",
)
rows = sim.run_trajectory(0.2, steps=6, read_steps=[0, 3, 6])
print(rows[6].double_occupancy, rows[6].diagnostics())
print(rows[6].info["bond_sizes"], rows[6].info["charge"])
```

Use at least two physical sites. The input, ordered circuit, optional
`mapper` and result axes follow [fermionic coherent cores](fermionic_ccs.md).
Block positions count from zero in the resolved site order. `run(dt, steps=...)`
returns the final result. Each call starts from the supplied Fock state.
`sim.optimizer.p` holds the grouped state at the last requested readout
after a successful run. `sim.hubbard_gates(dt, steps=...)` exports the
original physical gates.

Each readout uses the same normalized state for every mode pair,

$$
\langle n_p n_q\rangle =
\frac{\langle {\color{blue}\psi_\chi}|{\color{purple}n_p n_q}
|{\color{blue}\psi_\chi}\rangle}
{\langle\psi_\chi|\psi_\chi\rangle}.
$$

The code contracts right environments once and advances one left
environment per earlier mode. This avoids a full Fock vector and a fresh
chain contraction per pair. The output still takes quadratic space.
The method is a blocked MPS approximation. The overlapping region and
fixed-parent estimators use separate sector calculations.

- **Symmetry** defaults to `U1U1`, which protects both spin populations.
  `U1` protects total particle number, `Z2Z2` both spin parities and `Z2`
  total parity. The code checks the native charge at every readout.
  Two-component `info["charge"]` uses Symmray order (down, up).
  Physical occupations use (up, down). The default is NumPy complex128.
  `backend_info()` reports the local array backend before a run and
  the actual grouped MPS backend after a successful run.
- **Compression** occurs in graded SVD splits at block boundaries,
  including swaps for distant hops. Internal gates act on one MPS site.
  `cutoff` defaults to zero and uses relative discarded squared weight
  (`rsum2`). Symmray can keep a tied multiplet beyond the target `chi`.
  Inspect `bond_sizes` at each read and `peak_step_bond` across completed
  steps. Intermediate gate and workspace sizes can be larger.
- **Diagnostics** include `norm_squared` and `compression_survival`.
  The latter multiplies local retained weights and can be `None` before
  compression. Measure observable errors against a reference separately.
  See the [16-site and larger comparisons](../../development/notes/2026-12-30-fermionic-mps.md).

```bash
python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 16 --cutoff 1e-14 --output pairs.npz
```

The archive includes the execution backend, charge, norm, bond dimensions
and compression survival for checking a comparison. A missing survival
estimate is stored as `NaN`.

### Choose the block backend

Pass a Pepsy `to_backend` converter as with `MpsOptimizer`. The simulator
uses it for the native Symmray state, Hubbard gates and number operators.
For example, this runs a four-site quench on Torch CPU. Change `"cpu"` to
`"cuda"` for a CUDA device.

```python
import torch
from pepsy.backends import build_backend
from pepsy.optimizers import FermionicMpsSimulator

convert = build_backend("cpu", dtype=torch.complex64, set_default=False)
sim = FermionicMpsSimulator(
    [(1, 0), (0, 1), (0, 0), (1, 0)], blocks=((0, 1), (2, 3)),
    chi=16, t=1, U=-2, to_backend=convert,
)
result = sim.run(0.2, steps=3)
print(sim.backend_info(), result.occupations)
```

NumPy and Torch support complex64 and complex128. Use
`pepsy.backends.backend_numpy(dtype="complex64")` for single-precision
NumPy. Omitting the converter keeps the NumPy complex128 default even
when another backend is active globally. Use `sim.to_backend(gate)` for
native fermionic arrays of the same symmetry. The conversion retains
their grading. The public occupation arrays are NumPy float64 on the
host. Their accuracy still depends on the propagation precision.

Both `examples.ccs_hubbard` and `examples.ccs_hubbard_adaptive` accept
`--mps-backend numpy|torch-cpu|torch-cuda` and `--mps-dtype complex64|complex128`.
In a hybrid run the sector solver has its own device and precision.

For a ground state from `SymDMRG2`, restore native grading with
`dmrg.fermionic_state(fermion=model)` before applying physical gates with
[`MpsOptimizer`](mps.md). The [dimer test](../../../tests/test_ccs_fermionic_mps.py)
checks this separate entangled-state workflow.

## Evolve an embedded core

Use this experimental option to spend more rank in a chosen part of an
open chain. One MPS carries the core and both environments throughout
the circuit. A hop across the interface changes both sides. Every
inter-block gate splits in its original order with the current canonical
center and the configured cutoff.

~~~python
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator

model = dict(initial_state=[(0, 1), (1, 0)] * 5, t=1, U=-2, formula="mirrored")
sim = FermionicMpsSimulator(**model, blocks=[(i,) for i in range(10)],
                            chi=16, cutoff=1e-14)
args = dict(core=range(2, 8), core_chi=256, steps=4)
rows = sim.run_embedded(0.2, **args)
print(rows[4].info["bond_caps"], rows[4].info["bond_sizes"])
overlap = FermionicCoreSimulator(**model, core_size=8)
hybrid, report = sim.run_hybrid(0.2, overlap=overlap, mps_from=5, mps_until=8, **args)
print(hybrid[4].spin_correlations[0, -1], report["mps"][4].info["core"])
~~~

The core uses physical **positions** in resolved order. Include one or
more whole consecutive blocks and leave at least one exterior site.
`core_chi >= chi` applies to internal bonds. A single block has no
internal split. Bath bonds use `chi`. Set `interface_chi` to a positive
integer or a pair of positive integers in left, right order. A missing
interface at an open end is ignored. The default follows the bath rank.
The rank targets permit tied multiplets.
Neither method replaces the simulator's saved state.

`run_embedded` returns moments of this one state. `run_hybrid` still
evolves the overlap solver independently and combines moments at readout.
With `lower_chis`, the bath caps vary. Explicit interface caps stay
fixed. With two layouts the core must align with both. Check the
internal rank separately.
See the [measured limitations](../../development/notes/2026-12-31-ccs-embedding.md).

### Fit the core and its quantum environment together

`run_self_consistent` uses one shared state for propagation, density
and connected correlations. The core and baths exchange amplitudes
through the physical hopping gates. After every step the fit updates
each tensor against environments rebuilt from the other tensors.
Use this experimental option when testing the effect of truncation.

~~~python
from pepsy.optimizers import FermionicMpsSimulator

sim = FermionicMpsSimulator(
    [(0, 1), (1, 0)] * 5, t=1, U=-2, chi=8, cutoff=1e-14,
    formula="mirrored", blocks=[(i,) for i in range(10)],
)
series = sim.run_self_consistent(
    0.2, core=range(3, 7), core_chi=32, interface_chi=(12, 16),
    work_factor=2, max_sweeps=16, rtol=1e-6, steps=5, read_steps=(1, 5),
)
row = series[5]
print(row.connected_spin_correlations[2, 7])
print(row.info["bond_caps"], row.info["fit_converged"])
print([s["step"] for s in row.info["fit_history"] if not s["converged"]])
~~~

1. Evolve the previous fitted state through one full circuit step.
   Multiply each bond cap by `work_factor` (integer, at least two).
   This temporary target still has a rank limit and uses the configured
   cutoff. Its memory cost can exceed that of the carried state.
2. If the target fits the output caps, keep it. Otherwise initialize
   the output with a Schmidt sweep, reversing direction on alternate
   steps. Apply the same cutoff and the requested cap at each bond.
3. Alternate one-site [FIT sweeps](mps.md) over the entire chain at
   the resulting ranks. Stop when successive terminal center norms
   satisfy the relative tolerance or after `max_sweeps` (default 16,
   at least two).
   Record the squared overlap before restoring the working norm.
   Propagate the last iterate even when the tolerance is missed.

Every history entry gives target bond sizes, local working survival,
seed and fitted fidelities, per-sweep fidelity trace, sweep count and
stopping reason. `fit_converged` covers all steps through this readout.
It measures stationarity of the overlap fit. Time evolution can still
accumulate substantial error. `compression_survival` multiplies working
and projection weights across steps. It is a diagnostic, with no
guarantee on observable errors. Compare [direct and fitted runs](../../development/notes/2026-12-31-ccs-coupling.md)
at the same output ranks and at the larger working ranks.

### Place blocks using a pilot

~~~python
from pepsy.optimizers import FermionicMpsSimulator

sim = FermionicMpsSimulator([(0, 1), (1, 0)] * 4, t=1, U=-2, chi=32,
    blocks=[(0,), (1, 2, 3), (4,), (5,), (6, 7)], formula="mirrored")
placed, plan = sim.optimize_blocks(0.2, steps=6, pilot_chi=8)
print(plan["blocks"], plan["input_split_work"], plan["split_work"])
result = placed.run(0.2, steps=6)
~~~

The single-site pilot sums local infidelities by bond. Dynamic programming
minimizes their sum on the cuts that remain between blocks. The search
permutes block widths while preserving site order and `max_elements`.
It returns a fresh simulator. The original layout wins numerical ties.
Only the input order is possible with equal widths.

By default the sum of $m n \min(m,n)$ over splits cannot increase.
Here $m,n$ are the two block dimensions multiplied by the respective
outer rank bounds from `chi` and the smaller Hilbert space at each cut.
`match_cost=False` removes that budget. The estimate excludes the pilot,
actual symmetry sectors, readout and runtime. Inspect `losses`, `input_cost`
and `cost`, then check the observable of interest at the target rank.

## Check bond convergence

```python
from pepsy.optimizers import FermionicMpsSimulator

sim = FermionicMpsSimulator(
    [(0, 1), (1, 0)] * 8,
    blocks=[(i, i + 1) for i in range(0, 16, 2)],
    chi=128, cutoff=1e-14, t=1, U=-2, formula="mirrored",
)
rows, report = sim.run_convergence(
    0.2, steps=30, read_steps=[5, 26, 30], lower_chis=[16, 64],
    alternate_blocks=[(0,), *((i, i + 1) for i in range(1, 15, 2)), (15,)],
    atol=1e-3,
)
print(report["stable_by_step"], report["history"][128][30])
```

Supply at least two increasing positive ranks below `sim.chi`. Each run
starts from the original product state and leaves `sim.optimizer` and
`sim.info` untouched. The report tracks actual peak bonds, the largest
absolute change across occupations, joint moments, covariances, spin
densities and spin correlations, and the RMS change over distinct mode
pairs. Changes compare successive requested ranks. The first has no
predecessor. A step passes when both final changes meet `atol`.
`report["stable"]` requires every selected step to pass.

Without `alternate_blocks`, the returned trajectory uses the largest
requested rank. With an alternate partition, the returned estimate
averages the two largest-rank **raw** moment matrices. The covariance
therefore includes the variation between layouts. Inspect
`row.info["components"]` for both states' diagnostics. The report uses
the larger change across the layouts and also requires their final
maximum difference to meet `atol`. This checks sensitivity. Compare
with an independent reference to establish accuracy. See the
[long-time tests](../../development/notes/2026-12-30-fermionic-convergence.md).

A cutoff can hide rank dependence by discarding the same states at
every rank. For a simulation with `cutoff=1e-4`, add `check_cutoff=1e-14`
to `run_convergence`. The check must be nonnegative and strictly below
the simulation cutoff. It repeats the highest rank for each layout.
The reported estimates still use the original cutoff. A step must also
pass the cutoff change and the tighter layout comparison to be stable.
`report["cutoff_check"]` stores `by_step` and `stable_before_check_by_step`.

Run `python -m examples.ccs_hubbard_convergence --length 8 > study.csv`
to compare ranks, layouts, cutoffs and interval widths against full
sector evolution. The [calibration study](../../development/notes/2026-12-30-hubbard-reliability.md)
shows when stability can miss a large observable error.
The [exact Schmidt spectrum check](../../development/notes/2026-12-30-hubbard-reliability.md#how-much-can-the-bond-represent)
gives an independent one-cut limit on state fidelity for small chains.

## Combine overlap and MPS correlations

For an open chain, `run_hybrid` uses occupations and short-range
correlations from a [sector calculation](fermionic_ccs.md). At site
separations of `mps_from` or more it uses **connected** MPS covariances.
It then [projects](fermionic_ccs.md#constrain-the-overlap-covariance)
the combined moments with all on-site probabilities fixed. Projection
can adjust off-site entries on either side of the chosen distance.
The result is an estimate of moments. Only its MPS input represents
a single quantum state.

```python
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator

args = dict(initial_state=[(0, 1), (1, 0)] * 8, t=1, U=-2, formula="mirrored")
core = FermionicCoreSimulator(**args, core_size=12)
mps = FermionicMpsSimulator(
    **args, blocks=[(i, i + 1) for i in range(0, 16, 2)], chi=64, cutoff=1e-14
)
rows, report = mps.run_hybrid(
    0.2, steps=30, read_steps=[0, 26, 30], overlap=core, mps_from=6,
    lower_chis=[16, 32],
)
print(rows[30].diagnostics())
print(report["mps_convergence"]["stable_by_step"])
print(report["hybrid_convergence"]["stable_by_step"])
```

Use identical initial states, site order, couplings, phases and gate
order in both solvers. The overlap must contain every open interval
of the specified width. For a full-chain core use its results directly.
Choose `1 <= mps_from <= core_size`. A distance of half the width
worked well in the [Hubbard checks](../../development/notes/2026-12-30-fermionic-hybrid.md).
Vary both width and distance to assess sensitivity on a new problem.
Invalid on-site probabilities stop the calculation before MPS evolution.

`report["mps"]` and `report["overlap"]` retain both input trajectories.
Omit `lower_chis` to run just the requested rank. In that case both
convergence reports are `None`. Otherwise the sweep reuses one overlap
calculation for all ranks. Optional `alternate_blocks` projects the two
layouts separately and averages their joint moments. The hybrid report
measures rank sensitivity at fixed width and distance. It cannot establish
convergence of the underlying MPS. Neither solver's saved state changes.

```bash
python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 64 --cutoff 1e-14 --hybrid 12 6 --output hybrid.npz
```

The two numbers after `--hybrid` give the core width and first MPS
separation. The CLI runs one layout. Sector options such as `--storage`
and `--device` apply to the overlap calculation. The archive keeps both
input estimates under `overlap_` and `mps_` prefixes. For a 60-site run
the [Table III scorer](fermionic_ccs.md#score-a-60-site-quench) with
`--include-raw` scores all three estimates.

### Gradual MPS crossover

Three independent options extend `run_hybrid`. Set `bath_sites` above
zero for [mobile spin bath](fermionic_ccs.md#mobile-spin-bath) moments.
Supply `mps_until` to increase the MPS share linearly from zero at
`mps_from - 1` to one at `mps_until`. Both distances are inclusive and
must satisfy `1 <= mps_from <= mps_until <= core_size`.
Set [`density_width`](fermionic_ccs.md#wider-one-body-densities) to
use a wider cover for the one-body densities before projection.
Omitting all three options keeps the ordinary overlap and hard switch.

~~~python
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator

args = dict(initial_state=[(0, 1), (1, 0)] * 4, t=1, U=-2, formula="mirrored")
core = FermionicCoreSimulator(**args, core_size=6)
mps = FermionicMpsSimulator(
    **args, blocks=[(i, i+1) for i in range(0, 8, 2)], chi=32, cutoff=1e-14
)
rows, report = mps.run_hybrid(
    0.2, steps=5, overlap=core, bath_sites=2, density_width=7,
    mps_from=4, mps_until=6
)
print(rows[5].compare(report["overlap"][5]))
~~~

The MPS fractions at separations 4, 5 and 6 are one third, two thirds
and one. The projection holds the width-7 occupations and the width-6
bath doublons fixed. The comparison above measures the change
from the raw bath. An independent reference is needed to measure error.
The CLI runs a longer chain for 30 steps. Use a wider core because
width 6 gives invalid occupations at step 20 on this circuit.

~~~bash
python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 32 \
  --hybrid 12 7 --mps-until 12 --bath-sites 2 --device cuda --output hybrid.npz
~~~

The [benchmark](../../development/notes/2026-12-30-ccs-spin-bath.md)
includes a control with the same crossover and no bath.
Add `--density-width 13` to obtain the occupations from a wider cover.
The [density checks](../../development/notes/2026-12-30-ccs-density.md)
show how accuracy depends on the observable and the reference.

## Select rank and distance automatically

Use `run_adaptive_hybrid` on an open chain with two interval widths
and a list of candidate MPS ranks. This experimental estimator uses
no external target. Keep `run_hybrid` for a fixed switching distance.

~~~python
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator

args = dict(initial_state=[(0, 1), (1, 0)] * 4, t=1, U=-2, formula="mirrored")
sim = FermionicMpsSimulator(
    **args, blocks=[(i, i+1) for i in range(0, 8, 2)], chi=32, cutoff=1e-14
)
rows, report = sim.run_adaptive_hybrid(
    0.2, steps=6, read_steps=range(7), lower_chis=[4, 8, 16],
    smaller_overlap=FermionicCoreSimulator(**args, core_size=5),
    overlap=FermionicCoreSimulator(**args, core_size=7),
    atol=1e-3,
)
choice = report["by_step"][6]
print(choice["chi"], choice["mps_from"], choice["stable"])
print(rows[6].compare(report["overlap"][6]))
~~~

For each readout, let $A$ be the absolute covariance change between
the two widths. Let $B$ be the elementwise maximum absolute covariance
change across the last two rank increments for every layout and, if
supplied, the final layout difference. For mode pair $p,q$ with site
separation $d$, minimize the following score over $r$ from 1 to the
smaller width, breaking ties toward larger $r$.

$$
S(r)=\sum_{d<r}{\color{blue}A_{pq}^2}
     +\sum_{d\ge r}{\color{purple}B_{pq}^2}.
$$

The wider cover supplies means and doublons. For each layout the
selected distance stays fixed while checking the three projected
hybrids. The first rank passing **all** checks at `atol` wins. The
checks use the maximum absolute changes in occupations, pairs, connected
covariance, spin density and spin pairs. They include both rank increments,
the final layout spread when available, and the width change of the
unprojected splice with the same MPS. A smaller cover with invalid local
probabilities can only contribute to this sensitivity estimate. Invalid
local constraints in the wider cover stop the run. Optional
`check_cutoff` repeats each candidate rank at a tighter cutoff.

The second return value is a dictionary described by `AdaptiveHybridReport`.
It retains both covers, the selected MPS, the original `hybrid`,
and a rank-indexed `history` of tested candidates. Inspect
`history[chi][step]` for a tested rank and `by_step[step]` for the selected
candidate. The first two ranks supply comparisons only. The `scores` tuple
starts at distance 1. An unresolved step uses the highest rank and has
`stable_by_step[step] == False`. Success indicates parameter stability.
Only an independent reference check measures the error.

For small chains, pass a matching full-chain `FermionicCoreSimulator`
as `full_fallback` to replace unstable outputs. Inspect `fallback_steps`
to identify them. This replays the full circuit from the beginning
through the last missed step. Its cost grows exponentially and packed
storage adds rounding error. The original stability flags never change.
Each replacement carries `info["fallback_for"] == "adaptive-hybrid"`.
Use `report["hybrid"][step]` for the estimate before substitution.
The two mappings share readout objects for unchanged steps.

The [adaptive driver](../../../examples/ccs_hubbard_adaptive.py)
scores both sources separately and saves pre-fallback moments with the
`raw_` prefix. The `source` array records the estimator at each returned
time. `fallback_steps` identifies full-sector substitutions. The driver
reads the reference after selection and requires a distinct output path.

~~~bash
python -m examples.ccs_hubbard_adaptive --alternate --reference full --fallback int12
~~~

See the [validation record](../../development/notes/2026-12-30-ccs-adaptive.md)
for examples where a fixed distance performed better.

## Replay a Hubbard circuit

This example uses the spinful
[Fermion](../tensors/symmetric.md#unified-native-fermion-helper) interface,
the `U1U1` symmetry, and the same gates as the full coherent region.
`blocked_fermion_mps` returns a regular [MpsOptimizer](mps.md) ready for `run()`.

```python
import numpy as np
from pepsy.optimizers import (
    FermionicCoreSimulator, blocked_fermion_mps, blocked_fermion_operator,
)
from pepsy.tensors import Fermion, measure_obs, ps_to_mps

initial = [(1, 0), (0, 1), (0, 0), (1, 0)]
model = Fermion(spinful=True, symmetry="U1U1", dtype="complex128")
state = ps_to_mps(4, fermion=model, occupations=initial)
circuit = FermionicCoreSimulator(initial, core_size=4, t=1.0, U=8.0)
gates = circuit.hubbard_gates(0.15, steps=2, fermion=model)
blocks = ((0, 1), (2, 3))
optimizer = blocked_fermion_mps(state, gates, blocks, chi=16)
out = optimizer.run(cutoff=0, progbar=False)

op, where = blocked_fermion_operator(model.observable("doublon"), 1, blocks)
value = measure_obs(out, op, where, contraction_opt="greedy")
exact = circuit.run(0.15, steps=2).double_occupancy[1]
np.testing.assert_allclose(value, exact, atol=1e-12, rtol=0)
```

## Grouping and readout

- Supply an open product MPS with a common physical charge map and native
  Symmray fermionic gates. List every original site once in increasing
  order. Singleton and unequal blocks are allowed.
- The stream accepts charge-neutral one- and two-site operators, including
  reversed and nonadjacent hops. Symmray handles fermionic signs during
  fusion and replay. Use the same symmetry for state, gates and observables.
  Spinless sites support `U1` and `Z2`. Spinful sites also support
  `U1U1` and `Z2Z2`.
- `blocked_fermion_operator` takes **original** site labels. It supplies
  identities on spectator sites inside the touched blocks and returns a
  pair of the lifted operator and **block** labels. Use that pair for
  `measure_obs` or subsequent calls to `optimizer.set_gates`.
- In `mode="svd"`, the default, `chi` and the run's `cutoff` control the
  inter-block approximation. To validate small systems, use `mode="exact"`.
  The packed exact modes require opening the measured legs with
  [to_tensor_network](mps.md#packed-symmray-exact-replay).

## Size limit

A spinful block of $k$ sites has basis dimension $4^k$. Construction checks
the full matrix size of each block embedding and lifted operator separately.
For local dimension $d$ and the set $B$ of touched blocks, the bound is

$$
{\color{blue}d^{2\sum_{b\in B}|b|}}
\le {\color{purple}\texttt{max\_elements}}.
$$

The default $2^{20}$ permits a hop between two spinful pairs ($4^8=65,536$
entries) and rejects a hop between two spinful triples. Actual storage uses
charge blocks. The limit excludes total stream storage and replay workspace.
The [Ising block simulator](blocked_mps.md) has a separate spin basis and
compression policy.
