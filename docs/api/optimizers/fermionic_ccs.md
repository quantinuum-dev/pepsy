# Fermionic coherent cores

Use `pepsy.optimizers.FermionicCoreSimulator` to compute occupations and
density correlations after a spinful Fermi–Hubbard circuit. Each run starts
from a Fock product state. The solver implements the overlapping regions
and fixed-parent expansion of [Bermejo and Cerezo](https://arxiv.org/pdf/2612.29058#page=3).
For one compressed state with a finite quantum bath between blocks, use
[FermionicMpsSimulator](fermionic_blocks.md).
For Ising circuits see [CoherentCoreSimulator](ccs.md).

## Start with an open chain

```python
import numpy as np
from pepsy.optimizers import FermionicCoreSimulator

initial = [(i % 2, 1 - i % 2) for i in range(8)]
chain = FermionicCoreSimulator(
    initial, core_size=6, t=1.0, U=-2.0, formula="mirrored",
)
reads = chain.run_trajectory(0.2, steps=4, read_steps=[0, 2, 4])
result = reads[4]
eta = (-1.0) ** (np.arange(len(initial)) + 1)
print(eta @ result.spin_density / len(initial), result.double_occupancy.mean())
np.testing.assert_allclose(result.occupations.reshape(-1, 2).sum(axis=0), [4, 4])
```

Each input pair gives the physical occupations `(n_up, n_down)` of one
site. A sequence follows `sim.lattice.sites` in the resolved chain order.
A mapping uses the physical site labels. Optional `mapper=OneDMap(...)`
reorders sites and leaves the original edge order intact. Supply the
same mapping when preparing an [MPS](mps.md) comparison.

`run(dt, steps=...)` reads the final step. `run_trajectory` returns a
dictionary keyed by sorted, distinct step indices. It reads only the final
step by default. Step zero gives the input. The default step count is one.
`run` and `run_parent` accept `return_info=True` to return `(result, result.info)`.

### Run the benchmark circuits

The [Hubbard example](../../../examples/ccs_hubbard.py) writes CSV rows
of staggered spin, double occupancy, spin second moment and diagnostics.
Add `--output moments.npz` to keep the individual and joint occupations.

```bash
python -m examples.ccs_hubbard --case chain60 --core-size 10
python -m examples.ccs_hubbard --case square6 --core-size 8
python -m examples.ccs_hubbard --case square4 --family F0 --time 1.2
python -m examples.ccs_hubbard_loops --side 4 --time 1.2
```

The other cases are `chain16` and `chain60-hole`. On either square grid,
`--family F0` through `--family F4` selects the [Table I covers](https://arxiv.org/pdf/2612.29058#page=7)
and sets the core size. `--time` requests a single target time.
For F4 use `--max-sector-size 67108864` if enough memory is available.
The [loop example](../../../examples/ccs_hubbard_loops.py) computes extra
rectangular perimeter contributions to staggered spin. On 6×6 it also
includes eight- and nine-site walk corrections. Use `--plan-only` to count
regions or `--increments-only` to omit the F4 baseline.
The 6×6 default (`--perimeter-rule walks`) keeps new supports reachable
in fourteen closed hops. The 4×4 default (`--perimeter-rule cover`)
includes all subsets of the perimeter. Both choices are available on
either grid. See the [Appendix D comparison](../../development/notes/2026-12-30-hubbard-perimeters.md).

A small core can produce negative probabilities, especially at long times. Inspect
`min_pair_probability` and compare several widths before interpreting
a late-time signal. See the [checks and limits](../../development/notes/2026-12-29-hubbard-ccs.md).

### Score a 60-site quench

Use the original `Archive.zip` from
[Quantum Advantage Tracker issue 231](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231).
The [scorer](../../../examples/ccs_hubbard_table.py) verifies the attachment
digest and reads the numerical buffers without executing pickle instructions.
It accepts one or more `chain60` archives in the default physical order.
It checks the initial product, time grid, pair symmetry and consistency
of the saved occupations with the diagonal. Signed estimates remain intact.

```bash
python -m examples.ccs_hubbard --case chain60 --core-size 14 --max-sector-size 16777216 --output width14.npz
python -m examples.ccs_hubbard_table Archive.zip width14.npz
```

The seven RMSEs use the 26 nonzero times through $Jt=5.2$ as in
[Table III](https://arxiv.org/pdf/2612.29058#page=20). Each candidate
uses its own one-mode occupations to form connected covariances.
See the [mitigated IBM comparison](../../development/notes/2026-12-30-fermionic-mps.md)
and the [width-18 and covariance checks](../../development/notes/2026-12-30-fermionic-convergence.md).

## Choose a circuit

With $\hbar=1$, the Hamiltonian convention for an oriented edge $(i,j)$ is

$$
H = {\color{blue}-\sum_{(i,j),\sigma} t_{ij}
(e^{i\phi_{ij}}c^\dagger_{i\sigma}c_{j\sigma}
+ e^{-i\phi_{ij}}c^\dagger_{j\sigma}c_{i\sigma})}
+ {\color{purple}\sum_i U_i n_{i\uparrow} n_{i\downarrow}}.
$$

Pass real hopping strengths `t` and phases `peierls_angle` in radians. Each may be
a scalar, a vector in `lattice.edges` order, a mapping keyed by bonds or
a callable taking both endpoints. A reversed mapping lookup negates the
angle. `U` accepts the same forms with one site argument. The constructor
resolves parameters once. Hopping strengths apply equally to both spins.

| `formula` | Chronological order per step |
| --- | --- |
| `"symmetric"` (default) | Half hops in edge order, full on-site terms, reversed half hops |
| `"first-order"` | Full hops in edge order, then full on-site terms |
| `"mirrored"` | Open chain only. Hop up on even bonds and down on odd bonds, apply on-site terms, then hop the other spin on each bond. Swap the two hopping layers on the next step. |
| `"square"` | Symmetric step on an open square grid with the logical bond sequence from the swap network |

The mirrored formula follows [Hartnett et al., Eqs. S.3–S.13](https://arxiv.org/pdf/2605.04025#page=14).
A pair of steps is second order. The square formula tracks column
permutations in [Alam et al., Appendix D.2](https://arxiv.org/pdf/2510.26845#page=47).
It evolves the corresponding logical modes directly. A reduced region
retains the original order, phase and spin of every internal hop. This
matters even for a translated interval on the mirrored chain.

## Use a square lattice with a vacancy and π flux

```python
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator

lattice = ClusterLattice.square(4, 4)
fock = {p: (1, 0) if sum(p) % 2 == 0 else (0, 1) for p in lattice.sites}
fock[1, 1] = (0, 0)

def hopping(a, b):
    return (-1) ** a[0] if a[0] == b[0] else 1

square = FermionicCoreSimulator(
    fock, lattice=lattice, core_size=6, t=hopping, U=8, formula="square",
)
for time in (0.3, 0.6):
    result = square.run(time / 3, steps=3)
    print(time, result.holon_density, result.double_occupancy.mean())
```

Each target time in [Appendix A](https://arxiv.org/pdf/2612.29058#page=18)
uses three steps from the same preparation. Use a fresh `run` for each time.

The [dynamics driver](../../../examples/ccs_hubbard_dynamics.py) uses the
paper's time grids for `chain60-hole`, `square4-F2` and `square6-F3`.
It can compare saved trajectories with the original PDF. See the
[trajectory and resource tables](../../development/notes/2026-12-30-hubbard-dynamics.md)
for the other square families and the two full-reference controls.

For Appendix C, `python -m examples.ccs_hubbard_bath OUTPUT --device cuda`
runs four tiled parents, the full 16-site reference and the F2 control.
This is a large calculation. The [bath study](../../development/notes/2026-12-30-hubbard-bath.md)
gives memory, time grids and commands for extracting the plotted errors.

## Compare the two expansions

`core_size` counts physical sites. Each retains both spins. The default
cover uses maximal intervals on a chain or ring and maximal rectangles
on a square grid. For another geometry, supply `regions` as an iterable
of groups covering the lattice, or use a single full-system core.
For example, `regions=[(0, 1, 2), (1, 2, 3)]` on four sites adds both
predictions and subtracts the intersection `(1, 2)` once.

For the overlap method, `region_weights` gives the signed counts after
combining intersections and splitting disconnected components.
The solver first combines each occupation and each connected covariance.
For distinct modes $p,q$, [Eqs. 16–21](https://arxiv.org/pdf/2612.29058#page=5)
then give

$$
\langle n_p n_q\rangle =
{\color{blue}\sum_R a_R\,\mathrm{Cov}_R(n_p,n_q)}
+ {\color{purple}\langle n_p\rangle \langle n_q\rangle}.
$$

Absent supports contribute zero. The diagonal is exactly the occupation.
The overlap result preserves both mean spin totals. At finite width, a
signed estimate can leave the physical interval and its covariance can
fail to be positive semidefinite. Pepsy returns the raw values. Check
convergence across covers and a small full-system circuit before inferring
accuracy from number conservation.

Use `result.diagnostics()` to inspect the two particle numbers and their
variances, the least probability among all four outcomes of every mode
pair, and the lowest covariance eigenvalue. Values below zero beyond
roundoff in either minimum signal a consistency failure. Passing both
checks cannot establish accuracy. The eigenvalue check uses a dense
eigendecomposition and runs only on request. For a parent, the particle
numbers cover only its sites, so number fluctuations can be physical.

### Diagnose a negative eigenvalue

On a raw overlap result, `result.overlap_diagnostics()` separates the
signed regional covariance from the change needed to enforce the
Bernoulli diagonal. The fields `signed_contribution` and
`diagonal_contribution` sum to `min_covariance_eigenvalue` along
`min_covariance_direction`. The split assumes normalized regional states.
`max_abs_cross_spin_residual` checks for inconsistent spin sums.

`covariance_rmse_lower_bound` gives the minimum possible RMS error over
**all** covariance entries, including the diagonal, from the PSD and
fixed-number constraints alone. A value above tolerance rules out that
accuracy. A small value cannot certify it.

`joint_pair_rmse_lower_bound` applies to joint occupation probabilities
over distinct mode pairs for a target with the same fixed spin counts.
It allows the true means to differ from the reported occupations.
It returns `None` if either spin total differs from an allowed integer
by more than $10^{-8}$. The two bounds and attribution together use at
most four dense spectral decompositions. See the [derivation and controls](../../development/notes/2026-12-30-covariance-origin.md)
and the [offline scorer](../../../examples/ccs_hubbard_covariance.py).

### Constrain the overlap covariance

```python
corrected = reads[4].project_covariance()
print(corrected.info["projection"], corrected.diagnostics())
```

This optional reconstruction returns a separate `FermionicCoreResult`.
It minimizes the Frobenius change to the covariance while holding the
occupations fixed. It imposes a nonnegative spectrum, zero covariance
with each total spin population, the Bernoulli diagonal and nonnegative
probabilities for every pair outcome. These are necessary conditions.
An underlying many-body state need not exist for the corrected moments.

`tol=1e-11` bounds the Frobenius residual between the two projections,
the change per iteration and both absolute spin-number variances.
The method raises on nonconvergence after
`max_iterations=10000`, or if any occupation falls outside [0, 1] by
more than $10^{-12}$. Increase the core size in the latter case.
The result records the raw minimum eigenvalue, correction norm, residual
and iteration count. Projection uses dense host eigensolves and applies
to full overlap and mobile spin bath readouts. The default projection can change the
mean double occupancy.

Use `result.project_covariance(preserve_doublons=True)` to hold every
site's double occupancy fixed as well. Together with the two means,
this fixes all four on-site probabilities. The CLI flag
`--preserve-doublons` includes projection. Invalid local probabilities
beyond roundoff raise a `ValueError`. Even locally valid values may
be incompatible with fixed total numbers. The solver raises a
`RuntimeError` if it cannot satisfy the constraints within the iteration
limit. It never silently drops a constraint.

To supply long-range correlations from a second calculation, see
[hybrid chain readout](fermionic_blocks.md#combine-overlap-and-mps-correlations).

### Wider one-body densities

Set `density_width` on `run_trajectory` or `run_spin_bath` to estimate
occupations on wider intervals of the same open chain. This experimental
option can reduce local spin errors without increasing the largest ket
when the bath already uses a comparable sector.

~~~python
from pepsy.optimizers import FermionicCoreSimulator

sim = FermionicCoreSimulator(
    [(0, 1), (1, 0)] * 4, core_size=6, t=1, U=-2, formula="mirrored"
)
rows = sim.run_spin_bath(
    0.2, steps=5, read_steps=[0, 5], bath_sites=2, density_width=7
)
print(rows[5].info["density_max_change"], rows[5].info["statevector_bytes"])
projected = rows[5].project_covariance(preserve_doublons=True)
~~~

Use a complete interval cover and choose
`core_size < density_width <= len(initial_state)`. A width equal to
the chain length requires the full sector. All regions must fit
`max_sector_size`. Both covers use the same gate order, storage,
precision and device. Shared intervals reuse the original solve.
Native intervals needed only for densities skip the pair contractions.
Omit `density_width` to retain the original means.

For modes $p,q$ at different sites, combine the original covariance
with the wider means. Restore the diagonal and the original on-site
double occupancies separately.

$$
J'_{pq}={\color{blue} C_{pq}}+{\color{green} n'_p n'_q}.
$$

Raw results use `density-overlap` or `density-spin-bath`. The per-step
`density_max_change` is the largest absolute change in one occupation.
It measures sensitivity to the width. Check `diagnostics()` before
interpreting the raw moments. The new means can be incompatible with a
fixed doublon. Projection and hybrid runs reject infeasible constraints.

Use `--density-width` in the [quench example](../../../examples/ccs_hubbard.py).
The archive includes the width and the full change series.
See the [exact and finite-rank checks](../../development/notes/2026-12-30-ccs-density.md).

### Mobile spin bath

Use `run_spin_bath` to let particles of one spin species hop beyond
each open-chain interval. This experimental extension changes connected
moments, including double occupancy. By default it keeps both one-body
densities from the ordinary overlap calculation. Use
[wider densities](#wider-one-body-densities) to change that estimate.

~~~python
from pepsy.optimizers import FermionicCoreSimulator

model = FermionicCoreSimulator(
    [(0, 1), (1, 0)] * 4, core_size=6, t=1, U=-2, formula="mirrored"
)
rows = model.run_spin_bath(0.2, steps=5, read_steps=[0, 5], bath_sites=2)
fixed = rows[5].project_covariance(preserve_doublons=True)
print(rows[5].info["statevector_bytes"], fixed.diagnostics())
~~~

For a width $W$ and depth $h$, use the signed interval cover of width
$W+h$. In each outer interval, move one spin species on the whole
interval. Use the width-$W$ signed cover inside it for the other spin.
Outside its inner interval that spin has no hopping gates and supplies
its global filling in the on-site interaction. Count only pairs of mobile
modes. Average both spin assignments and all depths from zero through
`bath_sites`, including the original overlap at zero. Restore the
occupation diagonal before returning the raw readout. Check number
variances and pair probabilities before interpreting this approximation.

Supply a complete open interval cover, native storage, $W\ge 2$ and
`1 <= bath_sites <= len(initial_state) - core_size`. The default is one.
Each mobile sector must fit `max_sector_size`. The returned
`info["statevector_bytes"]` includes the largest extended ket, excluding
scratch space. The simulator property still describes the original cover.
`distinct_circuits` counts all solves including `distinct_bath_circuits`.
Use `--bath-sites` in the [quench example](../../../examples/ccs_hubbard.py)
or combine the bath with an [MPS tail](fermionic_blocks.md#gradual-mps-crossover).
See the [measured tradeoffs](../../development/notes/2026-12-30-ccs-spin-bath.md).

### Fixed parents

For a **fixed parent**, call `run_parent` with a nonempty group of at most
`core_size` sites. The result includes only these sites, in lattice order.
`bath_order=h` adds at most $h$ sites to that parent. It measures the
actual observables, including joint occupations, and takes the signed
sum directly, as in [Eqs. 8–11](https://arxiv.org/pdf/2612.29058#page=4).
For a parent with two exterior neighbors, order one adds each neighbor
separately and subtracts the bare parent. The expansion skips bath
components disconnected from the parent and limits the search to
`max_regions=10000` candidate regions by default. Full bath order reduces
to one exact calculation on all sites reachable from the parent.

```python
from pepsy.optimizers import FermionicCoreSimulator

sim = FermionicCoreSimulator([(1, 0), (0, 1), (1, 0), (0, 0)], core_size=2, t=1, U=2)
for h in (0, 1, 2):
    local = sim.run_parent(0.2, (1, 2), bath_order=h, steps=3)
    print(h, local.sites, local.double_occupancy, local.info["regions"])
```

## Schmidt bath control

Use `run_mps_bath` to isolate the effect of truncating two bath links on
a small open chain. This experimental control stores the **full sector**
in native complex128 on NumPy or CuPy. Use [embedded MPS evolution](fermionic_blocks.md#evolve-an-embedded-core)
when the full sector is too large.

~~~python
from pepsy.optimizers import FermionicCoreSimulator

sim = FermionicCoreSimulator([(0, 1), (1, 0)] * 5, core_size=4,
                             t=1, U=-2, formula="mirrored")
rows = sim.run_mps_bath(0.2, steps=6, chi=32, read_steps=[0, 3, 6])
print(rows[6].info["history"][-1])
~~~

The central interval has `core_size` sites and starts at the zero-based
position `start` (centered by default). It ignores the overlap cover.
At least one bath site is required. Each bath fits in half the chain.
After every complete step, project each exterior onto its leading
Schmidt vectors across all spin-number sectors, then normalize. The
second projection sees the updated state. The sweep starts on the
left on odd steps and on the right on even steps, including skipped
readouts. The next step evolves that projected ket.

Each spin-number sector uses the smaller of the two basis dimensions
for its Gram matrix. `history` records the retained Schmidt dimension
and relative discarded weight per nonempty side. Ties within relative
tolerance $10^{-10}$ are retained. A nonpositive threshold can reflect
roundoff near zero. In that case the projection leaves the ket intact
and reports the sum of the smaller dimensions as an upper bound on rank.
The usual `max_sector_size` guard applies to the full ket.
`sector_bytes` excludes phase tables, Gram matrices and scratch memory.
These independent runs leave `sim.info` unchanged.

## Readouts and cost

`FermionicCoreResult.sites` labels the readout axes. For the $i$th listed
site, modes $2i$ and $2i+1$ denote up and down. `occupations` is a flat
vector and `joint_occupations` and `covariance` are square mode matrices.
`spin_density` is the up density minus the down density. `spin_correlations`
contains its unconnected pair moments. `connected_spin_correlations`
subtracts the outer product of the spin densities and gives spin variances
on the diagonal. For a [self-consistent environment](fermionic_blocks.md#fit-the-core-and-its-quantum-environment-together)
all three come from the same state. `double_occupancy` and `holon_density`
are the local expectations for doubly occupied and empty sites.

Use `result.info["estimator"]` to identify the source. Regional calculations
report `"overlap"` and the requested `core_size`. A fixed parent reports
`"fixed-parent"` and `bath_order`. A single blocked MPS reports `"mps"`,
`"embedded-mps"` or `"self-consistent-mps"` according to the evolution method.
Mixtures and projected estimates carry their own labels.

### Compare two readouts

Use the [open-chain example](#start-with-an-open-chain) above to compare
the last readout with a full eight-site sector for the same circuit.

~~~python
full = FermionicCoreSimulator(initial, core_size=8, t=1.0, U=-2.0, formula="mirrored")
reference = full.run(0.2, steps=4)
errors = result.compare(reference)
print(errors["max_error"], errors["pair_rmse"])
~~~

`max_error` is the largest absolute entrywise difference over occupations,
joint occupations, connected covariance, spin density and spin correlations.
`pair_rmse` uses the strict upper triangle of the joint occupation matrix.
It counts the up/down pair on each site once. The same metrics drive
[rank checks](fermionic_blocks.md#check-bond-convergence).
Both readouts must have identical site labels in the same order and two
spin modes per site. A nonfinite difference raises `FloatingPointError`.
Check the circuit, time and reference precision separately.

### Memory and execution

A region of $s$ sites uses a determinant matrix with
$\binom{s}{N_\uparrow}$ rows and $\binom{s}{N_\downarrow}$ columns.
Hopping rotates pairs of determinants. Its sign depends on the occupied
same-spin modes strictly between the endpoints in this spin-grouped basis.
The on-site terms apply diagonal phases. The solver processes one region
at a time. `max_sector_size` defaults to $2^{22}$ complex
amplitudes per region and is checked before allocating the state.
`sector_shapes` and `statevector_bytes` describe the overlap plan.
In an overlapping run, regions share one solve when their ordered local
occupations, interactions, hopping layers and phases match exactly up to
a simultaneous spin exchange. Pepsy undoes the exchange on both axes of
the joint occupations.
`result.info["distinct_circuits"]` counts those solves. Large CPU sectors
use a paired in-place rotation kernel when Numba is available.
For either estimator, `result.info["statevector_bytes"]` counts the
largest ket for that run. Include additional memory for the occupation
tables, rotation indices, work arrays and a dense pair matrix per readout.

### Device and precision

The sector solver defaults to `device="cpu"`, `storage="native"` and
`dtype="auto"`, which selects complex128 for native storage.
`device="cuda"` uses the current CuPy device at construction. Use
`"cuda:N"` for an explicit visible device. An unavailable device raises
an error. `backend_info()` and each result's `info` report the selected
backend, device and ket dtype.

Both Hubbard simulators expose `backend`, `array_backend`, `backend_device`
and `backend_dtype`. For sectors, `backend` and `array_backend` both name
NumPy or CuPy. For a [grouped MPS](fermionic_blocks.md#choose-the-block-backend),
`backend` is `"symmray"` and `array_backend` identifies NumPy or Torch.
Pass `to_backend` to the MPS simulator. Use the sector solver's `device`,
`dtype` and `storage` options to configure the independent sector kets.

With `dtype="complex64"`, propagation uses single precision. Readout
squares and normalizes the ket in double precision before combining
signed region contributions. Both execution paths return NumPy float64
moments. Use `--device` and `--dtype` in `examples.ccs_hubbard` for these
options. See the [precision checks](../../development/notes/2026-12-30-fermion-precision.md).

Choose `storage="scaled-fp16"` or `"int12"` on CPU or CUDA to compress
the ket between gates. Each group of `block_size` amplitudes (32 or 256,
default 256) in one determinant row shares a float32 scale. Both formats
require complex64 arithmetic, selected automatically. `statevector_bytes`
includes scales. Packed CUDA supports up to 32 sites per region and
requires CuPy with CUDA headers for runtime kernel compilation.
See the [storage conventions and memory estimates](../../development/notes/2026-12-30-packed-sectors.md).

The default `repack="gate"` rounds each spin hopping gate and the
on-site layer. With packed storage, `repack="spin"` groups commuting
opposite-spin hoppings on each side of the interaction. It rounds at
most three times per step and preserves the order within each spin.
The work strips need more memory. A strip must hold one complete
column group across all rows or one complete row. The solver rejects
strips above $2^{24}$ complex entries. This limit applies per array.
Phases and other temporary buffers also use memory. Compare both
rounding choices at the same width before interpreting compression
error. The CLI accepts `--repack spin`.

```bash
python -m examples.ccs_hubbard --case chain60 --core-size 18 --max-sector-size 2500000000 --device cuda --storage scaled-fp16 --scale-block 256 --project-covariance --output width18.npz
```

Allow more than 9.49 GB for the scaled FP16 run above. INT12 with the
same block size needs 7.13 GB plus workspace. The CLI uses `--scale-block`
for ket compression and reserves `--block-size` for MPS grouping.
`--project-covariance` writes corrected moments to the usual keys and
keeps `raw_occupations`, `raw_joint_occupations` and `correction_frobenius`.
Score both sets of moments without repeating the evolution with
`python -m examples.ccs_hubbard_table Archive.zip width18.npz --include-raw`.

## Export native fermionic gates

`hubbard_gates` exports the full circuit as a `SymGateStream`.
Supply the same spinful [Fermion](../tensors/symmetric.md) used to
prepare the native state. The default symmetry is `U1U1`. Other supported
choices are `U1`, `Z2Z2` and `Z2`. User-facing Fock occupations always
have up first, including when native charge labels store down first.
Symmray handles fermionic signs in this stream. Request all mirrored
steps together to keep the alternating order.

```python
from pepsy.optimizers import FermionicCoreSimulator, MpsOptimizer
from pepsy.tensors import Fermion, ps_to_mps

initial = [(1, 0), (0, 1), (1, 0), (0, 0)]
model = Fermion(spinful=True, symmetry="U1U1")
sim = FermionicCoreSimulator(initial, core_size=4, t=1, U=-2, formula="mirrored")
state = ps_to_mps(4, fermion=model, occupations=initial, dtype="complex128")
stream = sim.hubbard_gates(0.2, steps=2, fermion=model)
out = MpsOptimizer(state, stream, chi=16, mode="swap").run(progbar=False, cutoff=1e-13)
reference = sim.run(0.2, steps=2)
```

The default `format="mps"` uses chain positions. For [PEPS](peps.md)
on a two-dimensional lattice, `format="peps"` uses coordinate supports.
The MPS stream can also drive [fermionic blocks](fermionic_blocks.md)
and [native MPO DMT](mpo.md#native-hubbard-replay). For the latter,
prepare the density operator with `ps_to_mpo` and the same occupations.
See also the [Patchwork Propagation comparison](patchwork_hubbard.md).
