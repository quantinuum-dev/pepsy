# DMT protection for selected measurements

Protect selected region RDMs, individual correlators, or complete MPO
observables during a protected compression. All conditions refer to the
current **post-gate target**; they do not hold a nonconserved measurement
fixed across physical evolution.

## Symmray observables

On a [native Symmray MPO](mpo_dmt.md#symmray-charge-sectors), supply
open neutral MPOs with matching length, symmetry, grading, NumPy blocks
and physical charge conventions. Pair operators may omit unused physical
sectors. Fixed snapshots from `prepare_dmt_observables` are supported.
Each sweep builds graded trace environments in the current state gauge.
The dense weight caches and interval updates below apply to dense states.

With `observable_side="auto"`, the solver sums the added ranks over all
charges before choosing one side per observable. Explicit `"left"`,
`"right"` and `"both"` retain the corresponding channel spans.
With `"scalar"`, the solver instead corrects the retained right factors
in the null space of the protected rows and columns. A single system
couples the charged sectors, including the contributions lost when
discarding a sector. A singular system is allowed if the targets are
consistent. An infeasible correction raises before writeback.

With `observable_side="adaptive"` a trial split first protects only
the regions. For each requested expectation the solver contracts the
discarded center with the graded observable environments, summing
over all charges. A change above $16\epsilon$ in the internally scaled
contraction adds the observable's full channel span on the side chosen
by `"auto"`. It retries from the same center and tests all remaining
observables again. The final sweep checks every requested expectation
against its post-gate target under the normal verification policy.
`active_observable_indices` on each bond lists the zero-based indices
that needed channels. Pass the two spin currents separately if their
sum can vanish. The adaptive option requires a native split other than
`"paired"`.

Use `protected_observable_errors` for absolute sweep errors and
`adjoint_defect` to monitor Hermiticity. See the
[native Hubbard example](../optimizers/mpo.md#native-hubbard-replay).

## Selected connected ℓ-spin regions

An explicit rectangular support in `dmt_regions` protects its entire
reduced operator. A list of connected three-site supports inside that
rectangle only protects those triples and their subsets. For large
supports the default split builds the physical string plan only at an
active cut when the potential number of strings for a balanced cut exceeds
the bond cap. This saves setup work without changing the requested
constraints. Full marginal verification can still be expensive.

`region_size=ell` counts spins. `required_supports` chooses a deterministic
greedy cover from all connected ℓ-spin candidates, retaining their size and
physical connectivity:

```python
from pepsy.operators import square_lattice_dmt_regions
from pepsy.tensors import OneDMap

mapper = OneDMap(3, 3, mode="snake-row-major")
_, site = mapper.build()
supports = [
    (site[0, 0], site[1, 0]),  # vertical pair
    (site[0, 0], site[1, 1]),  # diagonal pair, inside a bent three-spin region
]
regions = square_lattice_dmt_regions(
    3, 3, mapper=mapper, region_size=3, required_supports=supports,
)
```

Every requested support must fit inside one selected parent. Missing covers
raise; separate overlapping parents do not imply protection of their union.
This is a greedy physical-support cover, not a globally minimum cover or a
minimum numerical-rank construction. Enumeration retains `max_clusters`.
JSON selection/cache keys include the selected supports, while different
selections reuse the same connected candidate inventory. Empty requirements
return an empty inventory without enumeration or consuming `max_clusters`.

`select_dmt_regions(nsites, candidates, required=supports)` applies the same
selection to an existing inventory. These helpers use **storage positions**.
`opt.dmt_lattice_regions(mapper, required_supports=supports, region_size=ell)`
instead accepts **logical gate labels** and maps them through the optimizer's
installed layout. An explicit `regions=[(i, j)]` can also protect a disconnected
pair directly, without protecting a connecting path.

Protecting a region's RDM preserves all its operators, including X/Y
correlations. To protect only specified ZZ correlators, use one observable
MPO per correlator instead.

## Exact MPO-observable protection

```python
from pepsy.operators import PauliMPO, compress_mpo_dmt

correlators = [PauliMPO.from_terms(9, [(1., support, "ZZ")]) for support in supports]
rho_small, report = compress_mpo_dmt(
    rho, max_bond=chi,
    regions=regions,                         # selected full RDMs
    protected_observables=[O, *correlators],   # O may be a global MPO
    observable_side="auto",
    truncation="protected-svd", return_report=True,
)
print(report.protected_observable_errors)
```

Each entry is an open ordinary Quimb MPO or a `PauliMPO` in the state's
storage order, with matching length and local dimensions. A single MPO is
also accepted. Numerical inputs are snapshotted and aligned with the state's
backend, precision and device; NumPy constants are supported. No global dense
matrix or Pauli expansion of an MPO is constructed.

The condition is

$$
{\color{blue}\operatorname{Tr}\!\left[O_j
({\color{purple}\rho_{\rm out}}-\rho_{\rm target})\right]=0}.
$$

Trace remains protected, so preserving this unnormalized expectation also
preserves its trace-normalized value. `regions=None` retains default chain
triples. Use `regions=()` with nonempty `protected_observables` for observable-
and trace-only protection. Both `protected-svd` and `optimized` support it.
Exact observables require `constraint_mode="strict"`; an insufficient
protected budget raises rather than silently relaxing the measurements.

For an observable bond decomposition `O=sum_mu O_L[mu] tensor O_R[mu]`, the default
compressor protects the contracted endpoint directions for each bond channel.
`observable_side="left"`, `"right"`, or `"both"` fixes the side; `"auto"`
greedily chooses the smaller added numerical rank for each observable.
These sufficient subspace conditions are stronger than one scalar expectation
equation and may need a larger χ. A bond-D observable contributes at most D
complex directions on the chosen side before dependencies; real state cores
use real/imaginary spans if its covectors are complex, potentially up to 2D
real directions. Individual channels are normalized to handle virtual gauge
rescalings without discarding small protected directions.
Before whole-core normalization, neighboring channel scales are balanced in
order of their largest mismatch. This retains finite reciprocal gauges whose
unbalanced core norms would underflow small channels. If balancing or
normalization still erases nonzero entries at the working precision, the call
raises `FloatingPointError` before committing the candidate.
The same guard applies when aligning an observable to a lower-precision state.
Complex normalization divides real and imaginary components separately, so
nonzero subnormal cores do not overflow an intermediate complex reciprocal.

The protected-rank reports include these extra channel directions. Absolute
`protected_observable_errors` use physical unnormalized expectation units,
including observable and ordinary-state exponents. Sweep/interval reports
compare their complete input/output targets; persistent multi-gate Pauli
reports aggregate the maximum individual split defect. Exact fitting steps
can report zero without constructing numerical maps.

State and observable exponents are combined before restoring expectation-error
units, so large opposite exponents can cancel without intermediate overflow.
An absolute diagnostic outside the floating-point range is reported as `inf`
(or zero on underflow), rather than aborting a finite protected compression.
Preservation checks still use the scaled constraints and their existing policy.

Region inventories, covers and string plans are geometry caches. Observable
environments are separately invalidated by changed tensor ranges. Numerical
directions and rank decisions refresh after writes and gauge moves.
Observable contractions use native matrix products. Automatic side
selection reuses ranks only within the current cut.
Interval measurements reuse valid prefixes and suffixes. A one-site
interval with no compression has zero observable defect. Standalone
comparisons contract the full chain independently.

## Scalar observable protection

Use `observable_side="scalar"` with a short list of measurements when their
MPO bond dimensions would consume too much of the available rank. The
default remains `"auto"`. For example, with an energy density and a list
of physical correlator MPOs in the state's storage order, use

```python
from pepsy.optimizers import PauliDMT

driver = PauliDMT(
    rho, max_bond=64, regions=(), constraint_mode="strict",
    protected_observables=[energy_density, *correlators],
    observable_side="scalar", truncation="optimized", cutoff=0.,
)
```

For an orbit average, include **every** image with the correct multiplicity.
Protecting an average does not preserve each member when a gate or the
compressed state breaks the symmetry. A sum of Pauli strings represents
one measurement. Supply separate MPOs to protect the terms independently.
With weighted state storage supply physical observables and pass the same
`pauli_weight` used to prepare the state.

First apply the requested regional split. Write the result as $UC$ for
right absorption, with $U$ isometric. Let $M$ be the current canonical
target and $f_j$ the contracted measurement at the cut. The correction
keeps $U$ fixed and solves

$$
\min_D \|D\|_F
\quad\text{with}\quad
{\color{blue}F_L U D=0},\quad
{\color{blue}D F_R^T=0},\quad
{\color{purple}f_j(U D)=f_j(M-U C)}.
$$

The implementation projects the measurement rows onto both null spaces
and applies a numerical pseudoinverse. Left absorption uses the adjoint
problem. A complex measurement on real state cores gives two real equations.
The solve uses a matrix with one row per equation and one column per
center entry. It preserves the rank cap and regional constraints but can
increase the approximation error. It gives no positivity guarantee.

If the retained space cannot resolve a measurement, the solve raises
`FloatingPointError` before writing the pair. A larger cap or channel
protection can change that space. The rank budget describes the regional
split alone. A corrected split reports a `+scalar` method suffix, the actual
one-cut error in `discarded_weight` and `residual_rank=None`. Use
`dmt_observable_side="scalar"` with ordinary `MpoOptimizer.run`.

## Prepared fixed measurements

For repeated calls with fixed measurements, snapshot their inputs once:

```python
from pepsy.operators import prepare_dmt_observables

protected = prepare_dmt_observables([O, *correlators])
rho = opt.run(
    dmt_regions=regions,
    dmt_protected_observables=protected,
)
```

The returned opaque snapshots also work with manual `protected_observables`
options, `PauliDMT` and DMT seed options. Prepared and ordinary entries can be
mixed as `[*protected, other_mpo]`. Inputs are copied when preparing; later
source edits do not affect these snapshots. Prepare again from the original MPOs to change
them. Ordinary MPO inputs retain their existing per-call refresh behavior,
including detection of raw NumPy edits through rereading the input arrays.

Matching calls reuse normalized weights compiled lazily on first use.
Each snapshot retains at most four backend/dtype/device/coordinate variants;
the usual dimension and backend-compatibility checks still apply. Prepared
objects never cache evolving states or numerical protection directions.
The owning workspace can retain valid observable-environment prefixes and
suffixes, with changed tensor/gauge ranges invalidated as usual. Unrelated
states always receive fresh environments. Constraints, cutoff choices,
compression schedules and error-measurement defaults are unchanged.

Prepared observables must be fixed constants. Trainable Torch observables
and JAX tracers are rejected rather than detached; pass those observables
directly. State differentiation retains its existing backend/SVD policies.
Custom Hermitian physical bases compile fresh weights on each use.

## Replay and variational fitting

`PauliMPO.compress_dmt`, `PauliMPO.apply_gate_dmt`, and the `PauliDMT`
constructor accept `protected_observables` and `observable_side`.
`PauliDMT.set_protected_observables(...)` replaces its snapshot transactionally.

Ordinary `MpoOptimizer.compress_dmt`, `apply_mpo_sandwich`, and
`apply_transfer_mpo` accept the same options. Gate replay uses prefixes:

```python
rho = opt.run(
    dmt_regions=regions,
    dmt_protected_observables=[O],
    dmt_observable_side="auto",
    dmt_truncation="optimized",
)
```

Each ordinary optimizer call refreshes observable inputs, including raw NumPy
changes. Adjacent gates reuse canonical workspaces. The default
`dmt_update="interval"` applies fixed distant two-qubit conjugations
and supported diagonal gate pairs
as joint ket/bra transfers in physical storage order, including gates with
protected MPOs. Other distant gates with protected MPOs use a full sweep.
The existing `apply_transfer_mpo` method also accepts explicit interval transfers.

`DmtOptimizer` can use these options inside `dmt_seed_options` for its
protected initializer. Its later variational updates still follow the chosen
loss and bounds: `observables=[(O, weight, reference)]` remains a finite weighted
penalty, not this exact SVD constraint. A fully projected constrained DMRG
algorithm is separate from the protected initializer and bond refiner.

Collective `(sum_i Z_i/N)^2` contains every pair, so vertical/diagonal pairs
alone do not determine it. Build its bond-three representation directly as
`PauliMPO.collective_z_squared(N)`, or set `normalized=False` for `(sum Z)^2`.
The optional `like=` selects backend, dtype and device without enumerating
pair terms. The
[complete example](../../../examples/dmt_measurement_protection.py) combines
selected connected regions with its exact MPO protection and independently
checks the output using every pair RDM.
