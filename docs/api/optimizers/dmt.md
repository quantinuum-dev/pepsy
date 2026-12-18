# DmtOptimizer

`DmtOptimizer` replays a unitary gate stream on an open qubit MPS or density
MPO while fitting patch density matrices and the global state at a bond cap.
Its constructor and queue follow [MpsOptimizer](mps.md). The class also fits
a single density MPO through [`compress_mpo_variational`](#variational-density-mpo-compression).

```python
from pepsy.optimizers import DmtOptimizer

gates = [("H", 0), ("rzz", 0.23, 0, 1)]
opt = DmtOptimizer(psi, gates, chi=32, mode="gate-exact", patches=((0, 1),))
psi, info = opt.run(gate_batch_size=4, return_info=True)
```

The optimizer copies the input state. `opt.p` and `opt.info` hold the state
and diagnostics after a successful run. A second `run()` reapplies the
same queue to that state. `set_gates(gates)` replaces the queue and
`add_gates(gates)` appends to it. Both return the optimizer. Use
`DmtOptimizer(psi, chi=32)` to start with an empty queue and `opt.to_dense()`
to read out the live state in chain order.

For a 2D fit over every connected ℓ-site region, pass
`square_lattice_dmt_regions(lx, ly, mapper=mapper, region_size=ell)` as `patches`. This is the same physical inventory accepted
by protected MPO compression. Weighted fitting minimizes its RDM errors;
use `density_tolerance_mode="per_patch"` with a positive `density_tolerance`
for individual hard bounds. For exact protected-SVD constraints after each
gate, use [MpoOptimizer DMT replay](mpo.md#dmt-gate-stream-replay).

## DMT patching

Group every connected ℓ-site support into larger overlapping **local** patches
with `patching`. This works on both a pure MPS and a density MPO:

```python
from pepsy.optimizers import DmtOptimizer
from pepsy.tensors import OneDMap

opt = DmtOptimizer(
    state, gates, chi=32, mode="gate-exact", mapper=OneDMap(8, 8),
    patching={"region_size": 4, "patch_shape": (4, 4), "stride": (1, 1)},
    initial_guess="previous", mps_cumulative_fidelity=None,
)
print(opt.patching_info)  # 801 required supports, 25 fitting patches
state, info = opt.run(gate_batch_size=1, return_info=True)
```

Here `state` is an open-chain MPS or density MPO in the mapper's site order;
`gates` is its unitary gate stream. Without `mapper`, supply
`"lattice_shape": (8, 8)` in `patching` to use the default snake map.
An evolution MPO also works through `opt.run(mpo=W)`.
For direct compression without evolution, use
`compressed, info = opt.fit_step(state, return_info=True)`; this fits the
supplied MPS or density MPO without updating `opt.p`.

For normalized target density $\rho$ and candidate density $\widehat\rho$,
the weighted density-MPO objective is

$$
\mathcal L={\color{blue}\lambda_g\|\rho-\widehat\rho\|_F^2}
+{\color{purple}\frac{\lambda_P}{|\mathcal P|}\sum_{P\in\mathcal P}
\|\rho_P-\widehat\rho_P\|_F^2},
\qquad \widehat\rho=\frac{X}{\operatorname{Tr}X}.
$$

Use `global_weight` and `density_weight` for $\lambda_g$ and $\lambda_P$.
For a pure MPS, $\widehat\rho=|x\rangle\langle x|/\langle x|x\rangle$
and the global term is the existing normalized infidelity. Candidate
normalization remains inside the loss. The default `rdm_loss="auto"` uses
closed scalar contractions for full-chain tensor-network targets, including
exact MPS and density-MPO gate batches. This applies to explicit `patches`,
`ell`, and sliding `patching` covers. The auto mode supports dense matrices
for supplied `rdm_targets`, gate windows, and warm-up sweeps. Explicit
`rdm_loss="scalar"` requires full-chain tensor-network targets and zero
warm-up sweeps. Hard-bound residual checks and optional reference-accuracy
diagnostics can still read RDMs when needed.

In a whole-block gate fit with `reference_rdms=False`, the evolved circuit
supplies the local patches and automatic observable references. A separate
`global_target` supplies global agreement. Explicit observable references
retain their supplied values.

Set `record_iteration_terms=True` for an unconstrained JAX fit with
`solver="scipy-trust-krylov"`. Each fit's `iteration_terms` records the
seed and the iterate retained at every outer solver callback. It contains
the raw `E_global`, `E_RDM`, and a tuple `E_mpo` with one squared expectation
error per observable. The weighted components sum to `loss`. Available
terms are measured even at zero weight and included in fit-scope planning.

| `patching` key | Meaning |
| --- | --- |
| `region_size` | Required connected support size ℓ; default 3 |
| `patch_shape` | One rectangle `(h, w)`; default `(min(ell, lx), min(ell, ly))` |
| `patch_shapes` | Multiple candidate shapes, e.g. `((3, 4), (4, 3))`; alternative to `patch_shape` |
| `stride` | Two positive sliding steps; default `(1, 1)` |
| `selection` | `"all"` retains every candidate; `"greedy"` selects a deterministic support cover |
| `max_patches` | Positive limit on selected terms; raises if exceeded, without dropping supports |
| `periodic` | Wrap physical lattice edges and patch coordinates; default `False` |
| `max_clusters` | Connected-support enumeration budget; default 100000 |

Open boundaries include a final edge-aligned window if the stride does not
land on it. Coverage is checked against every connected ℓ-site support,
including bent shapes and periodic seams. An uncovered support raises.
Greedy selection minimizes neither the global cover size nor contraction
cost; a budget failure does not prove that no smaller cover exists.
Whole-lattice patches are rejected because they duplicate global loss.
Use explicit `patches` if that objective is intended.

`patching` supplies the geometry in place of `ell`, top-level `periodic`,
`patches`, `patch_size`, and `lattice`.
`opt.patches` contains the selected storage-index supports. `patching_info`
and `info["patching"]` report configured geometry, candidate/selected counts,
and the required-region count. Batched fits also carry their own reports.
Geometry is built once per optimizer and reused with fresh target states.
Startup fidelity-gated replay is unchanged; the example disables it to fit
patches immediately after each gate.

Matching each selected patch exactly matches its contained local RDMs.
Finite penalties also score larger correlations and change the objective
relative to fitting every small support separately. Larger patches do not
add replica layers; cost still depends on ranks, chain spans, contractions
and reuse. Benchmark time and original-support errors rather than term count
alone. With `initial_guess="dmt"`, exact initialization protects the original
ℓ-site supports (plus explicit refinement supports), not the enlarged fitting
patches. Later hard bounds, if requested, apply to the fitting patches.

## Gate streams and batching

Pass `(matrix, sites)` pairs, symbolic entries such as `("H", 0)`, or a
mixture of both. Named gates use the same resolver and `to_backend`
converter as `MpsOptimizer`. The stream may be an iterable or a single
entry. Matrix gates retain the declared site order and can act on more than
two sites. Use `mapper=` for lattice coordinates in numeric gate supports.
`opt.gate_stream` reports the resolved entries in chain coordinates.

The supported stream events are unitary gates. For measurement, reset,
control, or noisy shots, use the corresponding
[MPS replay workflows](mps.md). `adjoint=True` applies the adjointed
stream in reverse order.

### DMRG handoff

Batched runs start with capped DMRG replay at `chi`. MPS replay uses
`MpsOptimizer`. Density MPO replay uses three one-site sweeps in Hermitian
coordinates and measures squared normalized Hilbert–Schmidt overlap. The
optimizer tracks the product of retained fidelities across gate and
evolution-MPO calls. A trial at or below `0.9995` is rejected. The selected
DMT mode retries from the last accepted state and fits the rest of the
stream. Subsequent runs keep using DMT.

Use `mps_min_cumulative_fidelity` to change the handoff threshold. Set
`mps_min_local_fidelity` to impose a separate per-gate floor. Use
`mps_cumulative_fidelity=None` to start in DMT. Whole-block gate fits and
fits with explicit targets or hard bounds start in DMT. A gate stream
whose input already exceeds `chi` also starts in DMT. The existing
`mps_*` fidelity options and `info["mps_replay"]` apply to both state
representations.
[Fidelity-gated replay](../fitting/local.md#fidelity-gated-mps-replay).

| DMT mode after handoff | Batch policy | Fit targets |
| --- | --- | --- |
| `gate-compressed` (default) | Adaptive batches sized by capped replay fidelity | A state reference built at a separate replay cap |
| `gate-exact` | Consecutive batches of at most `gate_batch_size`, default 8 | Exact layered global contraction and patch lightcones |

Each batch starts from the preceding fitted state. `gate_batching="whole"`
fits once. Per-batch losses and gate indices are in `info["batches"]` for
batched runs. Use `set_mode(mode)` or `run(mode=mode)` to switch policies.
[Exact and adaptive batch options](../fitting/local.md#exact-gate-targets).

### Contraction-budget batching

For a fixed-layout MPS or density MPO in `mode="gate-exact"` with input
bonds within `chi`, pass either or both contraction limits to `run()`.

`plan_gate_batches()` estimates batches for the queued gates before a fit.
Pass an optional gate stream to inspect a different sequence. The planner
uses the bond profile at `chi` and starts in DMT, leaving the optimizer's
state and queue intact. An adjoint plan reports the original gate indices
in reverse application order.

```python
plan = opt.plan_gate_batches(
    gate_batch_size=10, gate_batch_max_log10_flops=8.5, gate_batch_max_log2_peak_bytes=27,
)
for batch in plan["batches"]:
    cost = batch["contraction_cost"]
    print(batch["gate_indices"], cost["log10_flops"], cost["log2_peak_memory_bytes"])
```

Each `contraction_cost` always includes `flops`, `log10_flops`,
`peak_memory_bytes`, and `log2_peak_memory_bytes`. The plan-wide maxima are
`max_flops`, `max_log10_flops`, `peak_memory_bytes`, and `log2_peak_memory_bytes`.
Memory logarithms use bytes, so 27 means 128 MiB. An empty plan has zero raw
counts and negative infinity for both logarithms. With a gate cap alone,
the plan estimates the fixed batches directly.
With a FLOP or memory limit, the planner searches prefixes that fit the limits.
Use `gate_batch_max_log2_peak_bytes` to give the planning memory limit as
a base-2 logarithm of bytes.
Set `contraction_opt="auto-hq"` at construction to use the high-quality profile for both
planning and fitting, or supply a reusable Cotengra optimizer with a disk
cache. Each call uses the contraction optimizer configured on `opt`.

```python
psi, info = opt.run(
    gate_batch_max_log10_flops=8.5,
    gate_batch_max_log2_peak_bytes=23,
    mps_min_cumulative_fidelity=0.998,
    return_info=True,
)
```

After the fidelity handoff, the planner grows each chronological prefix
while its estimated log₁₀ FLOPs and log₂ peak live tensor bytes stay within
their limits. It counts exact patch targets, layered global
targets, and one forward global evaluation. For scalar patch losses it
estimates target and candidate patch purities and their cross contractions
using full replica networks before reuse of traced exteriors. Hard-bound
residuals, solver iterations, and allocator memory have separate costs.
Use `gate_batch_cost_scope="gates"` to budget the layered overlap and
candidate norm while retaining the configured loss during replay.
An explicit `gate_batch_size` caps the prefix length. If a single gate exceeds
the budget, the run raises before applying that gate.

Planning uses the optimizer's contraction search. The default runs 256
parallel Cotengra trials and reuses its stored paths. Matching gate schedules
and fixed layouts reuse the batch plan. Each fitted batch reports
`info["batches"][i]["contraction_cost"]`. The run reports
`info["gate_batch_plan_reused"]` and `info["gate_batch_plan_seconds"]` when
it uses a budget.

### Chain-ordered budget planning

`BudgetedDmtOptimizer` defaults to exact gates, a fixed bond layout, and the
midpoint canonical center for an MPS or a density MPO. Supply `chi` and an
optional `center_site` in chain coordinates. The state's sites already
follow the supplied `OneDMap`. Matrix gate entries may use physical
coordinates or resolved chain indices. Symbolic gates use chain indices.
Its planning methods default to log₁₀ FLOPs 8.5 and log₂ peak tensor bytes 25
(32 MiB) per batch. Explicit limits replace those defaults.

```python
from pepsy.optimizers import BudgetedDmtOptimizer
from pepsy.tensors import OneDMap

geometry = dict(
    mapper=OneDMap(5, 6, mode="snake"), center_site=15,
    ell=3, periodic=True, patching={"patch_shape": (3, 3)},
)
optimizer = BudgetedDmtOptimizer(state, step_gates, chi=16, **geometry)
plan = optimizer.plan_gate_batches(
    gate_batch_max_log10_flops=flop_limit,
    gate_batch_max_log2_peak_bytes=peak_limit,
    cost_scope="fit",
)
state, info = optimizer.run_plan(plan, return_info=True)
```

An `ell` value selects connected physical regions. With `patching`, those
regions are covered by sliding patches. Without `patching`, they are the
RDM terms. `periodic=True` wraps both physical axes. Each fit returns the
state in mixed canonical form at the requested center.

`BudgetedDmtOptimizer.plan_step(state, chi, gates, ...)` provides the same
planner without a retained optimizer. It accepts `max_log10_flops`,
`max_log2_peak_bytes`, and the same geometry keywords. The result includes
resolved `gate_batches`. Use `plan_path` to also save the metadata to JSON.

For `plan_step`, the default `cost_scope="gates"` counts the exact layered
overlap and the capped candidate norm. The candidate norm uses a fixed
left-to-right chain contraction. This scope uses the unitary invariance of
the target norm. Layered contractions use the configured optimizer. By default,
DMT uses Cotengra's CMA-ES search with 256 trials and an on-disk path cache.
Set `contraction_opt="optuna"` to use Optuna with its own cache. Install
`optuna` to select that backend. Both profiles keep the lowest `combo-64`
score found in 256 trials per uncached layout, with no wall-clock limit.
With `cost_scope="fit"` and scalar RDMs, this includes closed RDM trace
networks and the layered MPS overlap. `contraction_opt="auto-hq"` uses
Cotengra's in-memory high-quality optimizer. Use
`cost_scope="fit"` to include the configured RDM target preparation,
scalar RDM loss contractions, and observable contractions. The report
separates `overlap_flops`, `candidate_norm_flops`, `rdm_target_flops`, and
`rdm_forward_flops`. The last field is `None` for dense candidate RDM
readout, which lies outside the current forward estimate.
`plan_gate_batches` and `run` default to the fit estimate.

Use `include_contraction_terms=True` on `DmtOptimizer.plan_gate_batches()`
or `BudgetedDmtOptimizer.plan_step()` to inspect the trees behind the gate
batch budgets. Set `cost_scope="fit"` to include the scalar RDM terms in
`plan_step`. The planner still chooses batches using the FLOP and peak-memory
limits.

```python
plan = optimizer.plan_gate_batches(cost_scope="fit", include_contraction_terms=True)
for batch in plan["batches"]:
    for term in batch["contraction_cost"]["terms"]:
        print(term["term"], term.get("patch"), term["log10_flops"], term["log2_peak_memory_bytes"])
```

Each patch has a candidate purity, target purity, and cross trace on closed
tensor networks. The target purity drops final patch-local unitaries. It also
moves patch-local gates in the preceding commuting diagonal block, such as an
RZZ layer, to the end so they cancel in the purity. The cross trace retains the
full backward RDM cone. The plan records these counts separately in
`rdm_purity_cone_gate_counts` and `rdm_cone_gate_counts`.
Diagonal MPS gate factors use shared spin indices in closed scalar networks.
The planner and fit identify equal spin indices from the fixed gate factors
and cache the merges by topology. Changes to MPS entries and gate angles
reuse the merges when the diagonal structure stays the same. Exact unitary
gate targets share the input MPS norm and reuse each diagonal gate's factor
arrays across the cones that contain it. Global overlap,
normalization, and observable terms are reported when the selected scope
budgets them. Each record contains the
Cotengra `path` with its operand order in `inputs`, index dimensions in
`size_dict`, and any sliced indices with their optional projected coordinate
in `sliced_indices`. The output is scalar.
Peak memory counts live tensor bytes along that path. A zero-FLOP term has
`log10_flops=None`. The budget sums FLOPs across terms and takes their maximum
peak. The candidate MPS norm uses the fixed chain path. Other path searches
use the configured optimizer. Planning reads these estimates without evaluating
the costs or forming dense RDMs. With `plan_path`, the same records are saved
with the batch plan.

For a CMA-ES preflight without a disk cache, pass this optimizer as
`contraction_opt`. Cotengra's `directory=None` is the equivalent of
`directory=False` in Pepsy's `build_optimizer`.

```python
from cotengra import ReusableHyperOptimizer

contraction_opt = ReusableHyperOptimizer(
    progbar=False, minimize="combo-64", max_time=None,
    max_repeats=256, parallel="auto", optlib="cmaes",
    directory=None, hash_method="b", overwrite=False, on_trial_error="ignore",
    slicing_opts=None, reconf_opts=None, slicing_reconf_opts=None,
)
```

The combo score weights tensor writes alongside work. Pepsy checks the
selected tree using Cotengra's real or complex FLOP convention and its
peak live tensor elements multiplied by the array item size.
[Cotengra optimizer configuration](https://cotengra.readthedocs.io/en/main/advanced.html)

When a Cotengra hyper-optimizer's overlap path exceeds either batch limit,
Pepsy runs independent searches focused on FLOPs and peak live tensor
size. Both prioritize paths that meet the remaining batch FLOP allowance
and peak tensor limit. Pepsy compares the two winners using the same
feasibility checks and the combo-64 score. The searches split
`budget_path_trials` (256 by default) and run without a time cutoff.
`budget_path_optlib` can select `"cmaes"` or `"optuna"` for custom
Cotengra optimizers. With the built-in options, the retry normally uses
the same search library. Set `budget_path_trials=0` to use the configured
optimizer alone.

Each retry uses the full estimated work for the batch, including the
configured RDM work in fit scope. The shared candidate and RDM estimates
can exhaust the budget before an overlap search. A blocked single gate
prompts a check of wider prefixes within the batch cap because their
contraction costs can be lower.

The batch's `overlap_path_search` records retry counts, elapsed time,
cache hits, and whether a trial qualified. A failure reports the same
information for the blocking batch. The retry uses unsliced paths, and
the selected path is saved in the plan for exact replay. Repeated probes
reuse their results in memory without changing the configured optimizer's
path cache.

The default `gate_order="auto"` compares orders of contiguous two-site
diagonal blocks such as RZZ layers. `"input"` preserves the original order,
`"chain"` sorts by increasing span, and `"sweep"` sorts by leftmost site.
With a 2D mapper, `"lattice"` groups physical orientations by their chain
spans, sets periodic seams apart, and prefers nearby gates that share
active patches. Noncommuting gates preserve the boundaries of each block.
The budgeted planner prefers fewer fits among the schedules it finds,
using lower total FLOPs and peak bytes to break ties. It reports each trial
in `order_estimates`. With `order_search="auto"`, a gate-only stream of 64 or
more gates first ranks the orders using a greedy path search. The planner
then validates the leading schedule with the configured contraction
optimizer. It keeps feasible screened widths and splits batches that
exceed either limit. Use `order_search="fast"` to screen smaller streams
or estimates that include RDM work. Use `"full"` to evaluate each order
with the configured optimizer. The gate order and backward cone topology can
be reused across bond caps. Contraction costs use the fixed ranks at each
`chi`.

For each order, the budgeted planner checks shared work before searching.
It starts with up to eight gates, uses the last accepted batch width as
the next guess, and probes between affordable and over-budget widths.
Each accepted batch fits both limits. This is a heuristic search over
commuting orders and batch widths. If the search cannot fit a single-gate
prefix, it reports both requested limits and the blocking estimate.

Set `batch_search="exact"` for a short stream or to check the fast planner.
It uses dynamic programming to find the minimum batch count, then the
minimum total estimated FLOPs and peak bytes, over contiguous partitions
of each tested gate order. Each estimate uses the configured optimizer.
With `gate_order="auto"`, this evaluates all distinct candidate orders.
The number of interval estimates grows with the stream length times the
batch cap. Use the fast search for large cold-cache preflights.

`run_plan` accepts an in-memory report or its deserialized JSON. Queue
the original gate stream and use the same fit settings on the replay
optimizer. Each batch uses the saved gate order, checks the exact RDM
light cones, and reuses the saved overlap path on matching tensor layouts.
The report contains the original gate indices, per-batch estimates and
paths, as well as the physical-to-chain layout. Lower-level calls can
pass a batch's `overlap_contraction` to an exact whole-block `fit_step`.
Fits record `reused_planned_overlap_path`. Sliced trees stay in the
contraction optimizer's path cache.

The plan records the effective fit precision, including promotion by
observable MPOs with `dtype=None`. Density-MPO replay uses the fixed
chain contraction for the squared norm of the Hermitian-coordinate
candidate.

For repeated JAX-backed SciPy fits, `run_plan` retains enough layout-cache
entries for the batch schedule. Each batch gets the current MPS and
freshly computed RDM targets. The budgets estimate contraction-tree
work and peak tensor bytes. Solver iterations, compilation, and actual
allocator memory can be measured during replay.

Each batch with local RDMs reports `rdm_cone_gate_counts` and
`distinct_rdm_cones`, including in gate-only planning.
`rdm_cone_gate_indices` lists the original gate indices for each patch,
in the order of `layout["rdm_patches"]`. Exact gate fits use
those backward cones for both dense and
scalar RDM targets. Patches with the same active gates share the layered
target, and scalar fits also share its traced environments. This keeps
large patches in scalar contractions when `rdm_loss="scalar"` is selected.
For an 8×8 torus with four-site support coverage and sliding 4×4 patches,
pass `patching={"region_size": 4, "patch_shape": (4, 4), "periodic": True}`.

## Canonical RDM updates

`DmtOptimizer` normalizes its owned input copy at construction and normalizes
working inputs before target construction. The caller's tensors are retained:

$$
{\color{blue}\rho_{\rm in}\leftarrow\rho_{\rm in}/\operatorname{Tr}\rho_{\rm in}},
\qquad
{\color{purple}|\psi_{\rm in}\rangle\leftarrow
|\psi_{\rm in}\rangle/\sqrt{\langle\psi_{\rm in}|\psi_{\rm in}\rangle}}.
$$

Unitary gates preserve the target's trace or norm up to numerical roundoff.
The optimizer retains normalized target readouts for general nonunitary
evolution MPOs and compressed references. The varying candidate is normalized
inside every loss evaluation. Input normalization rescales chain cores without
QR/SVD, bond truncation or dense state/RDM construction; it preserves the
backend and device. It runs before conversion to the requested fitting dtype.
When a tiny trace factor would overflow a single MPO core, normalization
distributes the scale across the chain. Zero-norm MPS inputs and unresolved,
nonpositive or complex density-MPO traces raise before fitting.
State references supplied through `global_target` use the same preparation.

For an evolution MPO, the optimizer checks the combined core magnitudes
before dtype conversion. It removes positive scales when their products
could overflow or underflow, including intermediate products with
compensating gauges. This preserves the normalized action for general
nonunitary MPOs. Observable MPOs retain their physical scales in the loss.

After the handoff, full-chain fits start and end in mixed canonical form.
Normalization lives on the center tensor. An MPS uses unit norm and a density
MPO uses unit trace. The center defaults to `L // 2`. Set
`center_site=i` on the optimizer to use the same zero-based site each time,
or pass it to `run()` to override one call. A gate window uses its own
midpoint when no center is supplied and requires the selected center to lie
inside the window.

MPS RDM fits default to a fixed layout. Use `fixed_bond_layout=True` to
opt in for density MPOs, whose physical operator dimensions determine the
rank bounds. Startup replay keeps its native ranks by default. The layout
and center selection are independent of the solver.
SciPy is the fit default. JAX and Torch L-BFGS can update all cores jointly
before restoring the gauge. Select `solver="dmrg"` to move the center during
optional one-site sweeps. [One-site sweep objective](../fitting/local.md#joint-dmrg-style-sweeps).

Reuse the optimizer across steps to retain its cached loss layouts. JAX
reuses compiled programs when the layouts and solver settings match. Torch
L-BFGS reuses the traced Cotengra contraction program and executes it
eagerly. Both use fresh tensor values each step. Fixed ranks and packing
stabilize the parameter shapes that these programs use. Changes in target
connectivity, such as an exact batch with different gate supports, can
require a different program. [Loss program reuse](../fitting/local.md#scalar-patch-contractions).

## MPO steps and explicit targets

Pass an evolution operator as `opt.run(mpo=W)`. This works on a pure MPS
or a density MPO and leaves the queued gates available for later runs.
On a pure MPS, each MPO step uses the same cumulative handoff as the gate
stream. The trial uses three one-site `MpsOptimizer(mode="dmrg")` sweeps
with `fit_init_strategy="guess-src"` at `chi`. Fidelity is measured against
the layered `W @ psi` target. The first trial that reaches the floor is
retried from the incoming MPS with RDM fitting. A `reference_max_bond` cap
applies to the global reference used by that fit.

For a density MPO state, the lazy Quimb target is $W\rho W^\dagger$.
Pass `adjoint=True` to fit $W^\dagger\rho W$ using the same forward MPO.
See the [upper and lower MPO actions](mpo.md#exact-mpo-sandwich-followed-by-dmt).
The fit returns a
trace-one Hermitian MPO and reports squared Hilbert–Schmidt error as
`info["hilbert_schmidt_error"]`. An accepted replay trial reports
`info["hilbert_schmidt_fidelity"]`. For gate batches and explicit MPO steps,
the scalar loss contracts patch inner products in the local Hermitian
basis. Exact batches use layered patch light cones as the local targets.

Use `opt.run(gate_window="touching")` to fit only the chain interval spanned
by the gates and score patches that touch it. Use `gate_window="all"` to
score every configured patch. This weighted RDM fit uses explicit patch
targets and keeps the exterior fixed in the window gauge.

For a separately prepared state, call `opt.fit_step(state, ...)` to fit
without updating `opt.p`. For a pure MPS, call
`opt.tdvp_step(state, hamiltonian, dt)` for an explicit TDVP step.
See the [numerical fitting guide](../fitting/local.md#dmt-fitting-for-pure-mps-and-density-mpos)
for patch supports, observable penalties, hard bounds, solver settings,
and dtype controls.

<a id="rdm-first-mma-refinement"></a>

## RDM-first refinement

Use `local_slack=0` to fit the patch RDMs first and preserve the resulting
mean squared RDM error as the upper bound during refinement. Positive slack
allows a fractional increase in that bound. NLopt supports `refine_solver="mma"`,
`"ccsaq"`, and derivative-free `"cobyla"`. The `"mma-ccsaq"` option
uses MMA first and passes its best feasible result to CCSAQ under one budget.
Set
`refine_objective="fidelity"` to minimize global infidelity.
For density MPOs this uses squared normalized Hilbert–Schmidt overlap.
For pure MPS global infidelity, `refine_solver="gauss-newton"` selects
the matrix-free trust-region solver.

```python
from pepsy.optimizers import DmtOptimizer

opt = DmtOptimizer(
    rho, chi=chi, patches=regions, local_slack=0.0,
    refine_solver="mma", refine_objective="fidelity", refine_steps=50,
    mps_cumulative_fidelity=None,
)
rho, info = opt.run(mpo=U_dt, return_info=True)
```

Omit `mps_cumulative_fidelity=None` to start with capped replay and use this
fit after the fidelity handoff. Only a feasible improvement replaces the
first-stage fit. For density MPOs, compare
`info["local_reference_hilbert_schmidt_fidelity"]` with
`info["hilbert_schmidt_fidelity"]` and check
`info["density_error"]` against `info["local_density_limit"]`.
[Constrained refinement details](../fitting/local.md#rdm-first-fit-with-constrained-refinement).

## Protected DMT initialization

Set `initial_guess="dmt"` to start a full-chain density MPO fit from the
protected SVD of its target. The initializer uses the same sweep as
[`compress_mpo_dmt`](../operators/mpo_dmt.md) in real Hermitian coordinates.
By default it protects contiguous three-site windows. With a 2D `mapper`,
`ell=3` selects all connected three-site patches on the physical lattice.
`periodic=True` wraps both axes. Set a different `ell` for another exact
patch size, or supply explicit `patches` for a custom inventory. Explicit regions
default to optimized truncation. [White et al., Section III](https://arxiv.org/pdf/1707.01506)

```python
from pepsy.optimizers import DmtOptimizer
from pepsy.tensors import OneDMap

mapper = OneDMap(3, 2, mode="snake-row-major")
opt = DmtOptimizer(
    rho, chi=32, mapper=mapper, ell=3, periodic=True, initial_guess="dmt",
    dmt_seed_options={"region_selection": "min_cover"},
    mps_cumulative_fidelity=None,
)
rho_fit, info = opt.run(mpo=W, return_info=True)
```

With an evolution MPO and a separate `global_target`, the sweep protects
the marginals of the evolved state. The global fit still uses its supplied
reference. `info["dmt_seed"]` reports the protected sweep and
`info["initial_density_error"]` measures the seed against the fit's patch
targets. Later updates follow the configured loss and constraints.

`dmt_seed_options` accepts the protected sweep's cutoff, truncation, region
selection, constraint, and verification settings. Strict protection raises
when the protected budget exceeds `chi`. The initializer assembles the
target at its uncapped ranks before that sweep. Set
`dmt_seed_options={"constraint_mode": "relaxed"}` to allow local marginal
error when the cap is too small.

It also accepts `protected_observables=[O, ...]` and `observable_side` for
exact observable protection **in the initializer**. Later fitting iterations
retain their configured loss/bound semantics. Exact SVD constraints and finite
`observables` penalties are described in the
[measurement-protection guide](../operators/dmt_protection.md).

Existing stateless calls to `pepsy.fitting.DensityFit(chi).run(state, ...)`
use the same numerical fit.

## Variational density-MPO compression

Call `DmtOptimizer.compress_mpo_variational` directly on a density MPO.
For the input $\rho$, candidate $\rho'$, and protected regions $R$, it solves

$$
\min_{\operatorname{bond}(\rho')\le\chi}
\|\rho'-\rho\|_F^2 + {\color{blue}\sum_j w_j\left|\operatorname{Tr}(\rho' O_j)-c_j\right|^2},
\qquad {\color{purple}\|\rho'_R-\rho_R\|_F\le\varepsilon}\quad\text{for every }R.
$$

The solver uses a Lagrange multiplier for each RDM bound. The input trace is
retained and `rdm_tolerance` is a positive Frobenius distance in the input's
physical units. Omit an observable reference to use
$c_j=\operatorname{Tr}(\rho O_j)$.

```python
from pepsy.operators import square_lattice_dmt_regions
from pepsy.optimizers import DmtOptimizer

regions = square_lattice_dmt_regions(4, 4, region_size=4, periodic=True)
rho_small, errors = DmtOptimizer.compress_mpo_variational(
    rho, chi=chi, regions=regions, rdm_tolerance=1e-6,
    observables=[(energy_mpo, 2.0, fixed_energy)], return_report=True,
)
```

The report contains every region's error, the global distance, and the
absolute observable errors. The solver retains its best feasible iterate
and raises if it cannot find a candidate at the requested cap and tolerance.
Pass `initial_mpo` to reuse a capped candidate. Otherwise the initializer
tries protected DMT and uses the ordinary fit seed if that construction
exceeds the cap.

For gate or evolution-MPO fits, set `density_tolerance_mode="per_patch"`
on the optimizer. The constructor's `density_tolerance` is a **squared**
Frobenius bound on trace-normalized RDMs.
