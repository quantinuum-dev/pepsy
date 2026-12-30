# `pepsy.optimizers.peps`

## One full PEPO step per fit

`PepsOptimizer.run_pepo(U)` applies a complete operator step and fits one
untruncated target, keeping the operator and input PEPS as separate site
factors. It uses the current state, updates that state on completion, and
leaves the queued gate stream untouched. Repeat the call to evolve.

For the open-boundary TFIM convention
$$
H=-J\sum_{\langle ij\rangle}Z_iZ_j-h\sum_i X_i,
\qquad
{\color{blue}U_{\Delta t}}=
e^{ih\Delta t\sum_iX_i/2}
e^{iJ\Delta t\sum_{\langle ij\rangle}Z_iZ_j}
e^{ih\Delta t\sum_iX_i/2},
$$
the complete second-order step has **PEPO bond dimension two**: every
commuting ZZ edge appears once, and the onsite rotations do not increase
operator bonds. Build it with the existing `build_pepo_from_gates` using
`max_bond=2, cutoff=0`. This exact rank statement is specific to this
Hamiltonian and ordering; it does not apply to arbitrary repeated gate products.

The runnable [TFIM PEPO example](../../../examples/tfim_pepo.py) builds this
operator and selects patch compression, ALS, column L-BFGS or global L-BFGS-B.

```bash
python examples/tfim_pepo.py --method als --steps 3
python examples/tfim_pepo.py --method column-lbfgs --steps 3
python examples/tfim_pepo.py --method global --steps 3
python examples/tfim_pepo.py --method patch --initial wall --lx 4 --ly 4 --d 2 --dt .2 --steps 4
python examples/tfim_pepo.py --method patch --initial wall --lx 4 --ly 4 --steps 3 --window 2 3 --window 3 2
```

For an already constructed PEPO:

```python
fit = PepsOptimizer(
    state, [], chi=D, mode="sweep", optimizer="als",
    boundary_chi=(chi_norm, chi_overlap),
    normalize_chi=chi_norm, evaluation_chi=(chi_norm, chi_overlap),
    boundary_convergence={"policy": "on_failure",
                          "max_chi": (max_norm, max_overlap)},
    fit_mode="dmrg", contraction_opt="greedy",
)
state = fit.run_pepo(U)
```

For a known unitary operator, use `fit.run_pepo(U, unitary=True)`. This trusts
unitarity and measures only the input PEPS squared norm, then reuses it for
`U @ state`. It avoids the full target self-overlap. If the input's exact
squared norm is known to be one, add
`infidelity_kwargs={"norm_target": 1.0}` to skip that norm contraction too.
Finite-chi normalization alone does not prove exact unit norm, so the unitary
hint defaults to measuring the input. Explicit known target norms retain
precedence. Without the hint, arbitrary PEPOs still measure their target norm.

Sweep mode refines the lattice against the same fixed target through
the existing sweep optimizer and DMRG/FIT boundaries. The target carries the
operator's `PEPO` tag and the usual site/row/column tags. Boundary FIT jointly
consumes the target factors; no gate or strip batching occurs. A disposable
copy of `U @ state` is contracted and compressed to `D` for the warm start.
Target construction has no PEPS truncation. `cutoff`/`cutoff_mode` control
only the guess and retain the dtype-aware defaults.
Full-PEPO boundary seeding and metrics default to **zero cutoff**, retaining
all channels allowed by the boundary chi. Near a product state, dropping
small channels during one-site FIT initialization can create norm/overlap
errors that increasing chi alone cannot repair. Explicit boundary, sweep,
normalization, or infidelity cutoffs retain precedence.

Select `optimizer="scipy", update_style="column"` for column-by-column
L-BFGS-B instead of ALS. It optimizes a complete column's tensor parameters
jointly, with the exterior fixed by the existing sweep environments. Configure
`sweep_optimize_kwargs={"optimizer_options": {"n_steps": 100}}` for its
per-column budget. It defaults to column traversal; explicit `axes` or row
style can override it. Columns share the one full PEPO target. This uses the
existing column solver, independently of per-site ALS/L-BFGS choices.

For global mode, select `mode="global", optimizer="L-BFGS-B"` and configure
iterations/autodiff through `global_optimize_kwargs`. The default loss uses
Pepsy's sequential direct boundary worker inside Quimb `TNOptimizer`:
**candidate norm** layers `("BRA", "KET")`,
**overlap** layers `("BRA", "PEPO", "KET")`, with zero
boundary cutoff. `global_kwargs["loss_kwargs"]` can override these choices.
The operator and input ket remain distinct during layer absorption. See
[global layer controls](global_opt.md#norms-and-target-loss).

The overlap virtual bonds combine the candidate, operator, and old ket, so
allow a larger `chi_overlap` than `chi_norm`. A cap ratio is a starting cost
choice, not a convergence certificate. The small example uses `(32,128)`.
Each attempt measures the target norm once, normalizes the warm start,
optionally fits it, and independently checks acceptance using the same caps.
It retains the warm start if the solver fails or does not improve it.
`infidelity_tol` can skip a fit whose warm start already meets the threshold.
The recorded fidelity compares the output with **U applied to the previous
approximate state**, not with an independent ideal circuit trajectory.

Sweep ALS uses the bounded failure-growth policy below; column L-BFGS and global mode keep
fixed caps. `boundary_convergence=False` makes sweep caps fixed too. Exact
metric `chi=None` remains supported. `get_step_records()` returns one record
per full step with `target_representation="pepo"`, caps, loss, and solver
summary. Initial normalization follows the constructor setting. Dense arrays
are supported; native Symmray full-PEPO fitting is explicitly unvalidated.

## Simultaneous patch compression

Use `PepsOptimizer.run_patch` to apply **one layer** and compress every
virtual bond larger than `chi` from a single frozen BP or SU snapshot.
Choose one of these calls for each step.

```python
from pepsy.optimizers import PepsOptimizer

fit = PepsOptimizer(state, chi=D, contraction_opt="greedy")
out = fit.run_patch(U, boundary="bp", window_shape=(2, 2), steps=5)

# Alternatively, supply the gates of one layer in their original order.
fit = PepsOptimizer(state, layer, chi=D, contraction_opt="greedy")
out = fit.run_patch(boundary="bp", bp_options={"max_iterations": 40, "tol": 1e-7})
record = fit.get_step_records()[-1]
```

Passing a PEPO applies it to the current PEPS and preserves the queue.
Omitting the operator applies the entire queue in order, including gates
sharing a site. An empty queue compresses the current state. A gate queue
on a PEPO can act on upper and lower legs with the existing native lower
convention $O G^{\mathsf T}$. Keep middle-out slice boundaries by calling
`set_gates(layer)` and `run_patch()` once per slice. Each call replaces
`fit.state` on success. Use `reset_traces=False` to append records.

**A PEPO defaults to grouped-site BP.** The PEPS and PEPO remain separate
through BP, patch contractions and ALS. Each site contains two factors
joined on the physical input. Each edge carries a PEPS index $\alpha$
and a PEPO index $\mu$. One [L2BP solve](../bp.md#grouped-site-bp)
computes both directions of the joint density
$M_{\bar\alpha\bar\mu,\alpha\mu}$ on each edge. The patches retain
the individual indices of both layers in the ket and bra. Only the
exposed pairs are grouped into a cut index $a=(\alpha,\mu)$ of size
$d_e=D_e K_e$ for the local fit.

If all bonds fit, the local stacks contract directly into the output
without BP or ALS. Otherwise
[open bond contractions](../boundary/sweeps.md#open-peps-environments)
supply one metric $N_e$ per oversized bond of dimension $d_e$. With
$L_e$ of shape $d_e\times\chi$ and $R_e$ of shape $\chi\times d_e$,
each ALS problem minimizes

$$
{\color{blue}\epsilon_e}
= \sum_{abAB} (I-L_eR_e)_{ab}\,
{\color{purple}N_e^{abAB}}\,
\overline{(I-L_eR_e)_{AB}} .
$$

Every fit uses the same unprojected state. After all fits finish, the
driver reshapes each map back onto the separate layer indices. It
contracts each site with all incident maps to produce the capped PEPS
without first building an enlarged PEPS. This is a Jacobi update.
The costs describe individual cuts and give no bound on the combined
state's infidelity.

To include both rectangle orientations, pass one sequence of shapes.

```python
out = fit.run_patch(U, window_shape=((2, 3), (3, 2)))
# For larger patches use window_shape=((4, 3), (3, 4)).
```

All placements enter [one inclusion–exclusion sum](../boundary/sweeps.md#sliding-windows)
per cut. Intersections across orientations contribute before the PSD
projection. Each default step uses one BP solve and one set of fitted maps.
On an open $4\times4$ lattice the first choice gives 12 windows and the second
gives four. The optimizer wraps windows along the PEPS's periodic axes.
On a $4\times4$ torus the first choice gives 32 windows.
Use `max_region_size=2` in place of `window_shape` to cover connected sets
of one and two sites. Pinning both endpoints can enlarge a region.
Inspect `record["num_windows"]` for the number of distinct
placements. Each requested shape must fit the lattice.

- Defaults are sliding $2\times2$ windows clipped to the lattice extent,
  five ALS sweeps and `batch_size=32`. For layered windows larger than
  six sites or connected covers of order at least four, the default
  path search on a layered target uses 16 seeded Cotengra random
  greedy trials and caches paths across steps. Smaller windows and
  contracted targets use greedy. Set `optimize` to override this. Use
  `bp_options` for the BP solve. Check `record["boundary_info"]`
  for convergence and `record["layered"]` for the target representation.
- Gate queues and plain states default to two batched SU sweeps.
  Set `boundary="bp"` for grouped BP on adjacent physical PEPS gates
  with standard options. Two sites joined by one virtual bond count as
  adjacent across a periodic seam. Repeated gates on a bond multiply
  its dimension.
  Other gate layouts use a contracted target and D2BP. Explicit
  `boundary="su"` materializes the target even for a PEPO. Use `su_options`
  to adjust gauging.
- SU starts from the leading gauge channels. BP uses oblique projectors
  from the two messages. The solver keeps the lowest local residual
  including the initial guess. `record["bond_costs"]` gives initial and
  retained squared errors. `record["als_batch_sizes"]` reports grouping by
  dimension, retained rank and dtype. `fit.last_result["bond_maps"]` holds the balanced
  factors in the frozen target basis, which includes the inserted SU weights.
- Dense NumPy, Torch and eager JAX arrays are supported. A real ket and
  complex operator share a common dtype on the layered path. Each metric uses
  $d_e^4$ entries. `batch_size` limits compatible operations per dispatch,
  while all metrics remain live during the fit. The method skips global
  normalization and fidelity checks, including initial normalization.
  Call `fit.normalize()` explicitly when needed.

### Repeated PEPO steps

For a larger bond cap, start with a small connected cover. The
[quench example](../../../examples/peps_patch_quench.py) measures
update time and compares the result with dense circuit evolution.

```python
fit = PepsOptimizer(state, chi=6, contraction_opt="greedy")
for U in operators:
    out = fit.run_patch(
        U, max_region_size=2, warm_start=True, retry_iterations=200,
        bp_options={"tol": 1e-10, "max_iterations": 200, "update": "parallel"},
        bp_convergence="raise", correction=False, timing=True,
    )
    print(fit.last_result["boundary_info"], fit.get_timing()["seconds"])
```

**Warm starts.** With `warm_start=True`, a converged grouped solve supplies
initial densities for the next step. For a source map $P=L$ or $R^{\mathsf T}$,
the transported density is

$$
{\color{blue} M_{\rm next}} \propto
({\color{purple} P^\dagger M P})\otimes I_{K_{\rm next}} .
$$

The next solve still updates all messages. A new state via `set_state`
clears the cache. Incompatible shapes, backend, dtype or device start cold.
Explicit `bp_options["init_messages"]` takes priority.

**Convergence.** A positive `retry_iterations` allows one damped parallel
continuation without DIIS if grouped BP misses its tolerance. The smaller
finite residual wins. Diagnostics give total iterations, `retried`,
`warm_started` and the selected residual. Choose `bp_convergence="warn"`
or `"raise"` to flag an unfinished solve before any map is installed.
The default is `"ignore"`. Set tolerances appropriate to the input precision.

**Optional second sweep.** With `correction=True`, run BP on the provisional
compressed PEPS. Open each bond in its original joint basis while keeping
all other projected bonds frozen. Both sides of the local least-squares
objective contain the projected neighbors. Start ALS at the first maps
and install the replacements together on the original layers. The PEPO
acts once. Read the second sweep's diagnostics in `record["correction"]`.
This conditional fit can reduce local losses while worsening global fidelity.
Compare against a dense trajectory before enabling it for a new problem.
Warm starts, retries and correction default to off and require layered BP.

## Fixed strip targets and global gate batches

`PepsOptimizer(state, gates, chi=D, mode="sweep").run()` now selects strip
ALS with column-oriented commuting-gate order, simple-update guesses,
reusable direct boundary guesses, and starting caps `(2*D**2, 4*D**2)`.
The two entries control norm and overlap contractions respectively.
Healthy batches keep these caps; invalid boundary diagnostics trigger bounded
upward growth. Set `boundary_convergence=False` for strictly fixed caps.
Explicit options override these defaults. Consecutive column/row gates are
kept as exact split-gate factors. Each factor
has one site, row, and column tag; the original PEPS tensors keep their bond
dimensions. Boundary FIT and the local overlap contractions consume the
layered target directly. SU evolves a separate guess and absorbs its gauges
once. The target never receives the guess's truncation.

```python
fit = PepsOptimizer(
    state, gates, chi=D, optimizer="als", gate_order="column",
    boundary_chi=(chi_norm, chi_overlap), boundary_convergence=False,
    fit_mode="dmrg", boundary_kwargs={"fit_init_strategy": "reuse-direct"},
    optimizer_options={"linear_solver": "auto", "max_matrix_size": 1024,
                       "n_round_trips": 2},
    sweep_optimize_kwargs={"n_round_trips": 2},
)
out = fit.run(k_2q_batch="strip", warmstart_method="simple-update")
```

ALS starts at the gated strip and continues to the last parallel strip,
then performs two complete backward/forward round trips across that axis.
Each strip visit permits two inner ALS forward/backward round trips, one
tensor at a time, with inner convergence stopping. For three columns with
gates on column 1, the default visit sequence is
`1, 2, 1, 0, 1, 2, 1, 0, 1, 2` (zero-based).
`optimizer_options["n_round_trips"]` controls inner ALS;
`sweep_optimize_kwargs["n_round_trips"]` controls outer axis round trips.
`gate_order="row"` or `update_style="row"` supplies the analogous row traversal. Reordering requires
established commutation; one-site gates are strip-batch barriers.
`reuse-direct/src/sdc` seeds each cut once, then refits its previous MPS.
The driver copies compatible guesses between strip batches, never old
numerical contraction caches.

Per-visit approximate infidelity, direction, strip index, and local cache
statistics are retained in `get_step_records()[i]["optimizer_result"]["sweep_history"]`.
Moving boundaries absorb changed strips before the next solve. ALS caches
the unchanged future and updates the past within a strip; direction changes
rebuild the numerical environments. Contraction expressions reuse topology
with fresh arrays. The final independent metric decides whether to retain
the fitted candidate.

Strip sweeps honor explicit normalization, boundary-norm collection,
initial/final diagnostic, cycle-count, and progress controls through the
shared sweep runner. Only the first cycle starts at the gated strip; later
cycles start at strip zero. An explicit `axes` option must match the gated
strip axis. If all local updates are invalid, the driver retains the warm
start and records `success=False`, `termination_reason="no_valid_local_updates"`,
and no optimizer infidelity. Requested per-visit boundary norms appear in
`sweep_history` alongside the loss records.

Cycle and outer round-trip counts must be nonnegative integers; boundary
iteration counts must be positive integers. `boundary_engine` and
`boundary_options` belong in constructor arguments or `sweep_kwargs`, not
`sweep_optimize_kwargs`.

The `quimb-mps` engine supports split-gate targets by contracting factors
within each site/layer exactly on a temporary boundary network. It preserves
the target and layer order, but can use larger intermediate site tensors than
the native FIT engine. A single-row or single-column sweep has no boundary
cuts along that singleton axis.

For the former whole-state gradient sweep, explicitly select
`optimizer="nlopt", gate_order="input", fit_init_strategy="guess-src"`
and run with `k_2q_batch="auto", warmstart_method="compress"`.
Set `sweep_optimize_kwargs={"n_round_trips": 4}` to restore its former
outer budget. Adaptive boundary checks remain available with non-strip
batches. JAX and native Symmray do not support the default ALS path;
use global optimization or the explicit supported gradient sweep.

For global fitting use `mode="global"`. Strip batches accept
`strip_batch_size=2` for two adjacent parallel columns/rows. Alternatively
`k_2q_batch="all"` absorbs the remaining queue, including intervening one-site
gates, without a bond-growth budget. Large batches can be expensive. Global
fitting optimizes every candidate tensor; strip batching controls the target.
Global mode defaults to `target_representation="peps"`. Explicit
`target_representation="layered"` retains split-gate factors for strip,
all-queue, or integer batches, including one-site factors. Both representations
are exact before boundary compression. Automatic bond-growth batches retain
the PEPS representation; layered targets currently support dense arrays only.

```python
fit = PepsOptimizer(
    state, gates, chi=D, mode="global", boundary_chi=(chi_norm, chi_overlap),
    boundary_convergence=False,
    global_kwargs={"loss_kwargs": {
        "mode": "mps", "mode_": "direct", "layer_tags": ("BRA", "KET"),
    }},
    global_optimize_kwargs={"autodiff_backend": "jax", "n": 20},
)
out = fit.run(k_2q_batch="strip", strip_batch_size=2,
              warmstart_method="simple-update", target_representation="layered")
```

`mode_="mps"` retains the existing Quimb method; `"direct"` uses direct boundary
compression with the selected layer order. Both are separate from Pepsy's
iterative FIT boundary solver. Torch/JAX derivative registration precedes
optimizer construction. JAX defaults to JIT, zero loss cutoff for fixed ranks,
and no exponent stripping in the differentiated loss. Explicit overrides win.

Lazy targets reduce stored target data, not necessarily contraction work
or peak workspace. The direct boundary can still form larger temporary
tensors. With `layer_tags=("BRA", "KET")`, gates remain part of the KET group;
this is not a separate compression after every gate. Quimb also compresses
the initial boundary's layers jointly. Equal finite caps can therefore give
different approximate losses for the two exact target representations.
Constant diagonal qubit gates use their algebraic split-rank bound on
NumPy/Torch/CuPy and concrete JAX arrays. Traced or trainable gates retain
the unrestricted split. Rank-deficient QR factors can still make derivatives
unreliable; `canonize=False` is an explicit alternative, not a general cure.
Check gradients and convergence with the boundary cap for the intended circuit.

For normalized PEPS inputs and unitary gates, the known target squared norm
is one.
The driver normalizes the initial state and each compressed candidate, and
reuses the known target norm. Set `normalize_initial=False` only for an already
normalized input. Nonunitary gates require `non_unitary=True` or an explicit,
correct target-norm policy. Strip batches require final normalization and
use fixed caps within each fit attempt. Failure-triggered growth measures
the target norm by default, since finite-cap normalization need not give an
exact unit norm. Long-run fidelity improvements need separate benchmarks.

## Boundary caps

Two-site full update defaults to reduced-tensor ALS with at most 20 iterations
per pair, `gauge=False`, one
`boundary_chi=2*D**2` shared by normalization and evaluation, and cached boundary
MPS with `fit_mode="direct"`. Select `fit_mode="dmrg"` explicitly for the
previous variational boundary default. DMRG uses
`fit_init_strategy="reuse-direct"` and `boundary_kwargs={"n_iter": 4}` by
default. Cold cuts use direct compression; a previously
fitted boundary is used only as a starting guess when a changed cut is refitted
against its current target. Set `fit_init_strategy="guess-src"` to test seeded
SRC for every guess, or `"reuse-src"` to use SRC only for cold cuts. Unsupported
native SRC capabilities retain the existing warned direct fallback.
One-site boundary reuse zero-pads and canonicalizes an undersized dense,
non-differentiable seed, preserving its represented state while opening the
requested bond space. An early low-rank cut therefore cannot prevent later
growth. Differentiable/unsupported starts and reduced caps retain fresh seeding.

To select a planner for the variational boundary fit, pass
`boundary_kwargs={"fit_contraction_opt": "auto-hq"}`. The default inherits
`contraction_opt`, which also controls construction of the outer norm metric.
The FIT planner participates in the boundary cache's policy key.

For DMRG, explicit initialization and `boundary_kwargs['n_iter']` override these defaults,
including when switching into full-update mode at `run()`. To reproduce older
FU runs select `fit_init_strategy="guess-direct", boundary_kwargs={"n_iter": 2}`
when those were their recorded settings. Four iterations are a budget, not
evidence of boundary convergence. Boundary/norm convergence probes and automatic
evaluation cap retries are disabled. Set `boundary_convergence=True` or a
mapping to opt into convergence checks.

For global mode and fixed-cap row/column sweeps (`boundary_convergence=False`),
`PepsOptimizer` has separate chi controls for different jobs:

- `chi` caps the optimized PEPS/PEPO virtual bonds.
- `boundary_chi` controls sweep/global optimizer environments; when omitted,
  it defaults to `(2*D**2, 4*D**2)`, where `D=chi`.
- `normalize_chi` controls PEPS normalization contractions.
- `evaluation_chi` controls pre/post infidelity diagnostics used for accepting
  or rejecting a candidate.

With no cap overrides, all three configured starting settings resolve to `(2*D**2, 4*D**2)`.
Each accepts a scalar or a `(norm cap, overlap cap)` pair. Normalization uses
only the first entry; infidelity uses the first for both state norms and the
second for their overlap. For example, `chi=4` gives `(32, 64)` throughout.
Automatic normalization/evaluation caps remain independent of an explicit
environment override. Explicit constructor and per-run metric caps still
take precedence. A scalar applies equally to all contractions for that setting.
Metric cap precedence is: per-call mapping `chi`, named per-call cap,
named constructor cap, stored metric mapping `chi`, shared `boundary_kwargs`
`chi`, then the automatic pair. The same resolved metric caps are used in run
records and as defaults for delegated normalization. Explicit backend-specific
normalization mappings remain available through `sweep_kwargs`/`global_kwargs`.
An explicit mapping `chi=None` is preserved for exact metrics or reuse of
existing DMRG boundary handles. Named caps require positive integers or pairs.

With `boundary_convergence=False`, use `evaluation_chi` larger than `boundary_chi` when you want a stricter final
quality check without making every optimization environment more expensive.

## Keep large caps and grow only on failure

For strip ALS, `boundary_convergence="auto"` selects `"on_failure"`.
Choose a large starting pair and a ceiling:

```python
fit = PepsOptimizer(
    state, gates, chi=D,
    boundary_chi=(chi_norm, chi_overlap),
    boundary_convergence={"policy": "on_failure",
                          "max_chi": (max_norm, max_overlap)},
)
out = fit.run()
report = fit.get_boundary_growth()
```

This policy adds **no convergence probes**. It inspects already computed
normalization, target-norm, acceptance, and initial local ALS diagnostics.
Nonfinite, nonpositive, or substantially nonreal norms double only the norm
cap; an explicitly nonfinite overlap doubles only the overlap cap. Invalid
fidelity with otherwise usable components doubles both: the ratio alone
cannot attribute a positive norm underestimate to one component. Acceptance
uses the existing `evaluation_negative_tol` allowance (default `1e-3`) and
dtype roundoff floor; ALS keeps its existing local validity thresholds.
Set `evaluation_negative_tol=0` to grow on smaller physical-range violations.
A poor but admissible fidelity or a rejected solver proposal does not by
itself request growth: PEPS compression error and solver conditioning can
also cause those outcomes.

On failure, restore the state entering that gate batch, discard cached
boundary guesses, double the affected cap, and repeat the
batch at fixed caps. Normalization, fitting, and acceptance use the retained
pair, starting at the componentwise maximum of the configured fitting,
normalization, and evaluation caps. Remeasure the target
norm once for that attempt and reuse it for the local objective and postcheck.
Compared with assuming a unit target norm, this costs one target self-overlap
per batch attempt; healthy batches do not repeat it for the postcheck.
Both candidates are compared at the same caps. Larger caps persist across
subsequent batches and `run()` calls; they never shrink. Explicit metric
`chi=None`, including exact readout/normalization, remains unchanged.

`"on_failure"` without a ceiling permits at most eight times each resolved
starting cap. A required doubling above either ceiling raises
`pepsy.optimizers.BoundaryChiLimitError`; its `report` describes the failure,
location, current caps, required caps, and ceiling. The failed batch is
restored and earlier accepted batches remain. No partial doubling is clamped.
`get_boundary_growth()` exposes detached events and retained caps; batch
records include their growth events. Explicit `fit_max_bond` in shared,
sweep, normalization, or infidelity options is rejected before state changes
because it would prevent the actual FIT rank from following chi. Supplied
boundary handles likewise require `boundary_convergence=False`; recovery
needs fresh environments whose caps follow the retained pair.

Growth requires sweep ALS. `boundary_convergence=False` retains fixed-cap
behavior and the known-unit-target-norm shortcut; explicit `True` or a mapping
without `policy` selects the more expensive convergence checks below.
Failure-triggered recovery does not certify an in-range fidelity estimate;
use convergence probes or an independent reference when that evidence is needed.

## Adaptive boundary convergence before sweeps

`boundary_convergence="auto"` uses failure-triggered growth for default strip
ALS, disables probes for two-site full update, and enables the following
checks for non-strip row/column sweeps.
Before refining a compressed target, it probes the unchanged warm start and
target at increasing `(chi_norm, chi_overlap)` caps. It measures both norms
and the complex overlap in **both x and y**. Norms must agree relatively;
the overlap comparison uses its complex amplitude divided by the square
root of the measured norm product. Comparing norms separately prevents a
constant fidelity ratio from concealing changing numerator/denominator errors.
Both successive-cap and cross-direction comparisons must pass. Nonpositive
norms and fidelity above one beyond dtype roundoff cannot establish convergence.
Norm reality is checked at the requested approximation accuracy:
`abs(Im(norm))/abs(norm) <= max(rtol, dtype_roundoff)` for each state norm.
Using only machine roundoff here would force cap growth even when residuals
are far below the requested contraction tolerance. Raw complex values remain
saved; this does not discard their imaginary parts or loosen fidelity guards.

```python
optimizer = PepsOptimizer(
    state, gates, chi=4, mode="sweep", fit_mode="eff",
    boundary_convergence={
        "start_chi": "auto", "max_chi": "auto", "rtol": 1e-5, "atol": 1e-8,
    },
)
```

The default `schedule="d2"` probes `D**2, 2*D**2, 3*D**2, ...`, where D is
the fitted PEPS cap, up to `max_chi="auto" = 8*D**2`. Thus D=4 probes
16,32,48,...,128 and D=2 probes 4,8,12,...,32. `start_chi` and `max_chi`
accept explicit scalar or norm/overlap pairs. These adaptive controls replace
the fixed `boundary_chi`, `normalize_chi`, and `evaluation_chi` settings for
this path, including initial normalization. A larger target still has its
own measured norm; D-squared is a cost heuristic, not an accuracy bound.

Defaults are `rtol=1e-5`, `atol=1e-8` and `patience=2`: both norms and the
complex overlap must pass on two consecutive cap increases and across x/y.
The selected pair stays fixed throughout this sweep fit. Final normalization
uses exactly the selected norm cap, preserving backend, dtype and device.
For the earlier multiplicative search, set `schedule="geometric"` and
`growth=2`; that schedule uses the resolved fixed caps as its starting minimum.

With `warm_start=True`, Pepsy DMRG probes reuse three boundary MPS guesses per
axis (state norm, target norm, overlap) on the unchanged states. One-site
boundaries expand through the existing boundary API; block FIT grows through
its local splits. Reused guesses use direct initialization and are always
refitted. Before accepting convergence, fresh contractions in both directions
must agree with the reused ones. This rejects a stale variational plateau.
Direct compressors and Quimb-MPS do not consume these variational guesses.
Validated boundary cuts may be handed to the fit and retained across gate
updates as described below; `reuse_environments=False` disables that reuse.

The checked warm-start norm and target norm are reused; the initial fidelity
check also reuses these measurements instead of contracting again. The
independent post-fit check, when enabled, remains separate. Explicit custom
normalization methods/options still run their requested normalization instead
of reusing the warm-start norm.

The cap floor survives `run(reset_traces=True)` and `set_gates()`. Each new
state is rechecked starting two D-squared increments below the retained cap,
bounded by `start_chi`. Larger caps are retained for subsequent fits.
Adaptive start/retained caps above `max_chi`
raise instead of silently exceeding the ceiling.

At the ceiling, an unsuccessful check emits a warning and continues the
sweep at that cap with `boundary_convergence.converged=False`. Unusable
nonfinite or nonpositive norms still raise. A warning does not certify
accuracy, and pre-fit convergence does not guarantee every later local
environment is accurate. Existing local-update safeguards remain active.
For reused DMRG guesses, the ceiling also gets a fresh contraction check;
its measured values are used for continuation without changing the failed
convergence status.

`get_boundary_convergence()` exposes the retained `chi_floor` and per-run
records. Each gate-batch record contains `boundary_convergence`, including
tested caps, actual boundary bond dimensions, warm/fresh initialization,
scalar norms/overlaps with their exponents, named comparisons, thresholds,
stable comparison counts, status and stopping reason.
`selection_status="converged"` means the checks passed;
`selection_status="limit_unconverged"` means the ceiling was used without
passing. `at_ceiling` is separate: the ceiling can itself pass. Per-axis
`validity` records contain relative imaginary residuals, their threshold,
fidelity validity and explicit rejection reasons.
The `boundary_convergence` timing phase includes these extra contractions.

This check runs even with `measure_infidelity=False`; that option disables
the separate acceptance check, not the new convergence probe. Set
`boundary_convergence=False` to retain the old fixed-cap behavior and its
unit-target-norm shortcut. Global mode and `optimize=False` do not probe.
Custom `boundary_options` or supplied sweep boundary handles currently require
disabling adaptive checks; otherwise a clear error prevents a misleading
comparison using a different boundary policy.
An explicit `fit_max_bond` is also incompatible with adaptive checks: it would
keep the actual FIT rank cap fixed while probe chi increases. This combination
raises before initial normalization or gate application. Leave `fit_max_bond=None`
and set adaptive `start_chi`/`max_chi`, or use `boundary_convergence=False` to
retain a fixed FIT cap. This applies to shared and sweep-specific FIT options.

`boundary_engine` controls the boundary implementation used when PEPS cleanup
delegates to `SweepOptimizer`. The default, `"auto"`, keeps dense inputs on the
Pepsy `BdyMPS`/`CompBdy` path and routes Symmray-looking inputs to Quimb MPS
boundaries. Use `boundary_engine="quimb-mps"` to force that path, and pass
Quimb environment controls with `boundary_options`. In particular,
`cutoff="auto"` uses the shared dtype-aware policy and `cutoff_mode` is
forwarded to Quimb's boundary SVD via `compress_opts`.

Explicit `k_2q_batch="auto"` (also the global-mode default) absorbs gates
in circuit order until the next gate would make any target bond exceed its budget:
`2*chi` for diagonal two-qubit gates such as RZZ, increasing to `4*chi` when
another kind of two-site gate enters the batch.
Shared sites do not stop a batch. For a nearest-neighbor RZZ layer with one
gate per edge, every bond grows by at most two, so the entire layer fits in
one target within `2*chi`. Long-range routes or repeated gates can grow the
same bond again; actual target bond dimensions determine the stopping point.
The gate that ends a batch remains queued for the next batch.

For dense NumPy/Torch/CuPy and concrete JAX diagonal qubit gates on nearest-neighbor coordinate
sites, the exact split uses the algebraic rank ceiling `2*current_bond`.
This removes redundant SVD dimensions without an approximation cutoff; a
diagonal qubit operator is a sum of at most two product operators. Other
gates use unrestricted exact splits. Native symmetry arrays and traced
or trainable gates conservatively use the `4*chi` budget; their zero entries
are not used to infer a smaller rank. Routed and physical-index gate splits
also retain the unrestricted exact path. These are upper thresholds, not
requests to pad every bond to twice or four times `chi`.

One-site gates inside an automatic batch are absorbed in their original order,
including after its last two-site gate; they do not count toward the two-site
limit. Leading one-site gates are applied directly. Batching preserves the
order selected by `gate_order`; `gate_order="input"` retains circuit order.
Use `k_2q_batch=1` for the previous behavior, or `2`, `3`, etc. to absorb up to
that many two-site gates plus intervening one-site gates. Integer batches may
contain overlapping gates and do not impose the automatic target bond budget.

A general two-qubit gate can require up to `4*chi`, and routed gates can grow
several bonds. If even the first gate exceeds its budget, it is processed alone
with its exact target intact. The batching budget never truncates a target.
Step records expose `k_2q_batch`, `batch_stop_reason`, `batch_target_bond_limit`,
`two_site_batch`, and `target_max_bond`, including this singleton exception.
Integer batch sizes and the singleton fallback can therefore exceed that budget
before compression. The retained state is still capped at `chi`.
A candidate target is built to check its dimensions, so the budget is a batching
threshold rather than a bound on peak temporary allocation.

Each accepted batch is compressed to `chi` and optionally refined by the
sweep/global optimizer. Two-site targets use
`cutoff=0`, no approximation bond cap, and no path compression, even when `run(cutoff=...)`
requests truncation for the warm start. Inherited `bond_dim` and final gate `chi` are disabled
for exact targets. An explicit truncating value, including final `chi`, in
`target_gate_kwargs` raises `ValueError`; this includes the `bond_dim` alias.
Warm-start `compress_all` receives both
the requested `cutoff` and `cutoff_mode`; one-site gates continue to use the
run's gate options directly. Infidelity estimates must be finite; a
substantially negative value is retried as described below, then raises if it
remains invalid. Physical-index strings such as `("k0,0", "k0,1")` are
supported without forwarding coordinate-routing options to the split routine.

## Profiling

### Reusing checked boundary environments

For dense Torch states without gradients and dense CuPy states, adaptive checking defaults to
`boundary_convergence={"reuse_environments": True}`. The final checked norm
and overlap boundary MPS are handed to the row/column fitter with the same
target index labels. The next sweep extends these cuts instead of starting
every boundary again. Use `reuse_environments=False` for a fresh-fit comparison.

Every left and right cut is validated against the tensors in its next slice,
its preceding boundary, and its compression policy. A changed row or column
invalidates all cuts that depend on it; cuts outside that region can be reused.
Changes to Torch data (including versioned in-place writes), indices, chi,
solver budget, cutoff, or boundary data invalidate the corresponding entries.
Network scale exponents remain outside this cache and are applied afresh.
Index/topology changes conservatively create new boundary guesses.

This does not skip chi probes, the final scalar contractions, or independent
fresh DMRG confirmation. Only the latest checked handles per axis are retained
across gate batches; no full trajectory is cached. A full row/column sweep can
change every tensor, so across-gate reuse is most effective for local updates.
NumPy, JAX, Symmray, trainable Torch arrays, and Torch inference tensors
currently use the original path because this cache needs reliable mutation
tracking. Do not mutate Torch arrays through unversioned `.data` writes.
Sweep result `environment_reuse` reports cache hits and rebuilds.

### Two-site full update

Select the update explicitly with `mode="sweep", update_style="two-site"`.
The default `update_style="row-column"` retains row/column variational fitting;
`"row"` selects x slices and `"column"` selects y slices. Those choices retain
the existing local solver and sweep budgets. `mode="full-update"` is also
accepted as a two-site alias. For one-site ALS within row/column sweeps,
keep `update_style="row-column"` and select `optimizer="als"` below.
The two-site path follows the reduced-tensor scheme
in [Lubasch, Cirac and Bañuls, Sec. III B](https://arxiv.org/pdf/1405.3259).
It supports nearest-neighbor coordinate pairs on dense Torch or CuPy
complex64/complex128 PEPS and [PEPO](#native-pepo-full-update), with Pepsy
boundary MPS (direct or DMRG fitting).
It does not support differentiation through the update or native symmetry
arrays. `k_2q_batch="auto"` means one two-site gate in this mode; integers
greater than one are rejected. PEPO opposite-leg actions on one bond can
share that update with `fuse_pepo_legs=True`. For row/column fitting, `k_2q_batch=1` explicitly
selects gate-by-gate fitting; `"auto"` retains automatic batching.

Two-site full update defaults to boundary `fit_mode="direct"`. Select
`"dmrg"` (also `"eff"`) for one-site fitting or `"dmrg2"` for a two-site
warm-up followed by one-site refinement. `"two-site"` keeps two-site sweeps.
In `PepsOptimizer`, direct compressors (including `direct`, `zipup`, `src`,
`sdc`, and `dm`) default to separate BRA then KET absorption, compressing
after each layer. Variational `dmrg`/`dmrg2` retain a joint, uncontracted
BRA/KET target. Explicit `fit_layer_mode="joint"` restores joint direct
compression; `layer_tags` controls an explicitly requested layer order.
The modes `direct`, `zipup`, `eff`, `dmrg`, and `dmrg2` are checked with CuPy
complex64/128 and both reduced ALS solvers (`quimb` and `qr`). Reduced ALS
keeps numerical tensor arrays on the GPU, with scalar synchronization for
checks. Full-tensor L-BFGS uses Torch CUDA autodiff for CuPy inputs and still
exchanges parameter/gradient vectors with its SciPy optimizer on the host.

For fixed physical dimension, the usual one-site boundary and pair-environment
contractions cost O(chi^3 D^4 + chi^2 D^6): O(D^10), not O(D^8), when
chi is proportional to D^2. Reduced dense ALS itself costs O(D^6) per solve.
Two-site boundary SVDs can cost O(D^12). Sequential `direct` canonicalization
with grouped boundary sites can cost O(D^11); explicit joint `direct`
canonicalization can cost O(D^14). These bulk arithmetic estimates assume
the ranks attain their caps; caching reduces repeated work but does not
remove the cost of rebuilding an environment. See the
[mode and scaling audit](../../development/notes/2026-10-09-fu-boundary-costs.md)
for assumptions, memory costs and dimension-only contraction checks.

```python
optimizer = PepsOptimizer(
    state, gates, chi=4, mode="sweep", update_style="two-site",
    gate_order="column",
    boundary_chi=32,                        # default 2*D**2 for D=4
    fit_mode="dmrg",                        # explicit variational boundary
    full_update_kwargs={
        "max_iterations": 20, "rtol": "auto",
        "rcond": 1e-12, "gauge": False, "psd_project": True,
        "solver": "auto", "tensor_mode": "reduced",
    },
)
state = optimizer.run(
    k_2q_batch=1, normalize_final=True,
    measure_infidelity=False, measure_final_infidelity=False,
    accept_if_improved=False,
)
```

**Two-site PEPS full update starts from simple update (SU)** when a gate
requires truncation. Use `optimizer.run(warmstart_method="compress")` for
the previous local SVD guess. Both paths fit the untruncated gated target
with the same boundary MPS method. Native PEPO full update still defaults
to `"compress"`.

A local SVD checks the target rank. With `skip_exact=True` (default), if
its numerical rank is at most the PEPS cap D, the gate is accepted directly.
Local fidelity is one and no FU environment, chi probes, overlap diagnostics,
or ALS/L-BFGS solve are needed. This includes early evolution from D=1 and
rank exactly equal to the cap with no discarded support. Numerical rank uses
machine precision, independently of the fit tolerance; a genuinely truncated
warm start still runs FU. Requested target/output normalization still applies.
Step records identify `reason="exact_svd"`, `optimizer_attempted=False`, the
retained target rank, and discarded SVD weight. Set `skip_exact=False` to
exercise the solver even for an exact warm start. With the shortcut enabled,
PEPS delays the first SU gauge pass until a pair needs truncation.

For reduced ALS, write the input sites as $A=Q_A R$ and $B=L Q_B$.
The outer $Q_A,Q_B$ stay fixed during the fit. Pepsy projects the SU
guess into these bases. Each ALS sweep optimizes $R'$ with $L'$ fixed
and $L'$ with $R'$ fixed. Their product approximates $G(RL)$ with a
shared bond of at most `chi`. The cached boundary MPS contracts the
untouched strip.

**Reduced full update** projects the Hermitian part of the norm
environment onto the positive semidefinite cone once per fitted pair.
Up to a positive normalization, the metric for all ALS sweeps is

$$
{\color{blue}H}=\tfrac12(N_{\rm env}+N_{\rm env}^{\dagger})
=U\,\mathrm{diag}(\lambda_i)\,U^\dagger,\qquad
{\color{purple}N_+}=U\,\mathrm{diag}(\max(\lambda_i,0))\,U^\dagger .
$$

`psd_project=True` is the default. `None` selects the same behavior.
Set `full_update_kwargs={"psd_project": False}` to use $H$ directly.
Negative directions can then produce invalid norms and interrupt evolution.
Quimb regularizes the smaller ALS systems separately. Environment gauge
conditioning stays off by default and requires projection when enabled.
Full-tensor fits and exact SVD shortcuts skip the dense projection.

For dense Torch CUDA inputs, full update collects SVD-rank and norm-metric
diagnostics in small grouped device-to-host transfers. Smart, row and column
ordering classify fixed CUDA gates in bounded batches, while preserving the
same exact gate-dependency tests. Tensor contractions and reduced ALS retain
their array backend; rank choices, convergence, diagnostics, and CUDA linear
algebra can still synchronize with the host. The optional pair L-BFGS solver
uses SciPy and exchanges its parameter and gradient vectors with the host.

For non-differentiable dense Torch/CuPy full updates, opt into Quimb's adaptive
QR for these two environment gauges:

```python
full_update_kwargs = {"gauge": True, "gauge_qr": "qr:auto"}
```

The default `gauge_qr="qr"` retains the existing QR path. `"qr:auto"` requires
`gauge=True` and a Quimb build exposing `quimb.tensor.decomp.qr_auto`.
It tries two-pass Cholesky QR for sufficiently large, tall unfoldings and uses
ordinary QR for smaller shapes or if the Cholesky/orthogonality checks fail.
Only the triangular factors are requested. The existing singular-value check
still decides whether to apply the gauges. Pair reports record the requested
`gauge_qr` (`None` when gauges are disabled), not which internal Quimb branch
ran. Exact-SVD shortcuts do not compute gauges.

This option does not change state reduction, ALS, boundary compression, or
global Torch/JAX derivative registrations. Full-tensor mode still requires
`gauge=False`. Performance depends on matrix shape, backend, and dtype; a QR
microbenchmark does not establish an end-to-end full-update speedup.

Reduction, optional PSD projection, and ALS reuse `pepsy.bp.reduced_update`. This path
does not run BP or use a BP environment. `solver="auto"` delegates to Quimb's
public ALS fitter, with the existing weighted-QR fallback. `solver="quimb"`
requires that route, while `solver="qr"` requires weighted least squares.
All new contractions receive Pepsy's Cotengra optimizer. The solver compares
the fitted pair with its starting pair in the same Hermitian environment and
keeps the lower cost. With `gauge=False`, final balancing uses QR/LQ followed
by a bond-sized SVD, without reconstructing and decomposing the larger pair.
The explicit environment-gauge path retains its full final SVD. These are
exact factor rearrangements at the existing rank cap, not approximate SVDs.

To add one independent random start to the selected guess, use

```python
full_update_kwargs={"random_restarts": 1, "restart_seed": 7}
```

Each trial uses the same frozen target and environment, rank, solver
and iteration budget. The lower actual weighted residual wins; zero restarts
is the default. Existing SU/supplied warm starts remain the first trial when
selected. The nonnegative integer seed is reset per local fit without changing
global random streams. Exact-SVD shortcuts still skip unnecessary ALS.
This option requires reduced ALS, and rejects L-BFGS/full-tensor modes.
`optimizer_result["als_restarts"]` reports the selected zero-based trial,
per-trial errors/convergence and `total_iterations`; ordinary iteration and
fidelity fields describe the selected fit. The starting pair remains available
if the solver increases the cost.

Native Torch/CuPy local ALS uses dense backend solves even above Quimb's
automatic size threshold, avoiding its incompatible SciPy LinearOperator
route. Pair reports include `norm_matrix_dimension`, the size of the reduced
environment eigendecomposition; it excludes physical identity expansion.

For ordered source chunks, call `set_gates(chunk)` and `run()` on the same
optimizer. Each call schedules only that chunk while source-validated boundary
and strip caches survive between calls. `reset_traces=False` additionally
retains diagnostic records and local fidelity products. Changed tensor arrays,
versions and numerical boundary settings still invalidate dependent entries.
At finite boundary caps, retained compression guesses and floating-point
gauge changes can alter the approximate trajectory; validate full evolutions
separately from small exact-environment reconstruction checks.

External PEPS tensors remain unchanged by the pair fit.
When explicitly enabled, environment gauges use two independent unfoldings of the same square root.
Internally `N = root.H @ root`, so the paper's QR/LQ construction for
`N = X @ X.H` is expressed as two QR factorizations. No inverse is applied
when either gauge fails the relative singular-value check.

**Balancing the shared bond** works even with `gauge=False`. For example,
QR writes $R'=UT$ and moves $T$ into the other factor, so
$R'L'=U(TL')$. LQ then writes $TL'=SV$ and moves $S$ back, giving
$(US)V$. The product, outer bases and environment stay fixed up to
roundoff. Quimb ALS does this between complete sweeps and weighted-QR
ALS does it after each local solve. Arrays and linear algebra remain on
the input backend. Only scalar diagnostics are read on the host.
Requested output normalization still runs at the selected norm chi, on the
same device and dtype. By default the FU engine completes the gate stream
without independent pre/post global fidelity checks or outer acceptance tests.
It records each pair's `local_fidelity` and their product as
`accumulated_local_fidelity`, plus `accumulated_local_infidelity`. The product
is an accumulated local estimate, not the exact fidelity to the full evolved
state. Internal pair solvers retain their best local candidate.
Explicit `measure_infidelity=True`, `measure_final_infidelity=True`, and
`accept_if_improved=True` enable independent checks and acceptance. Their
automatic defaults remain enabled for row/column and global optimization.
Explicitly enabled adaptive calibration remains
active without them.

To optimize both full site tensors jointly, use:

```python
full_update_kwargs = {
    "tensor_mode": "full", "solver": "lbfgs", "gauge": False,
    "max_iterations": 20, "rtol": "auto",
}
```

`tensor_mode="reduced"` remains the default. In full mode, `solver="auto"`
selects L-BFGS; explicit ALS solvers and `gauge=True` raise. Full mode releases
the fixed external QR/LQ factors, so all entries of both active site tensors
can change. All other site tensors stay fixed. `solver="lbfgs"` is also
available with reduced tensors, including optional reduced environment gauges.
Both modes minimize the normalized squared residual and retain the warm start
if the proposed fit is worse. Reduced mode uses its dense positive norm metric.
Full mode keeps the boundary environment as a fixed TN and the gate as an
explicit target tensor. It builds scalar norm and overlap contraction
expressions with Cotengra, folds constant-only contractions once per pair
solve, and reuses them for every loss/gradient evaluation. Only the two site
tensors vary. Version-checked boundary and strip caches provide reuse across
gates; each new gate gets fresh objective constants.

Full mode uses the shared `GradientOptimizer` L-BFGS solver with Torch
automatic differentiation. CuPy inputs use Torch contractions on the same
CUDA device and return CuPy arrays. Reduced L-BFGS uses analytic complex
gradients. Both use SciPy L-BFGS-B; real parameter and gradient vectors are
exchanged with the host optimizer each evaluation, while contractions retain
the original device and dtype.
`max_iterations` bounds L-BFGS iterations; line-search evaluations are extra.
`rtol` controls the normalized residual, SciPy function-change and gradient
criteria. Zero/None disables these tolerance thresholds; finite-precision
line-search termination can still stop early. Reports distinguish convergence
from iteration exhaustion or line-search failure and identify `tensor_mode`.

Full mode does not construct or PSD-project the full pair norm matrix.
It checks scalar norms, residuals, and fidelities for validity in the fixed
approximate environment. Its contraction cost depends on D, boundary chi,
geometry, and the selected path; avoiding the dense `D**12` norm storage does
not remove those costs or autodiff's intermediate storage. Only reduced mode
forms a dense pair norm matrix. Reduced and full estimates may differ when
the reduced metric uses PSD projection.

The separation of reduction and gauge conditioning follows
[Lubasch et al., Sec. III B](https://arxiv.org/pdf/1405.3259).
[Haghshenas and Sheng, Sec. III C](https://arxiv.org/pdf/1711.07584) uses
reduced tensors, a positive approximant and alternating optimized regions;
its full-tensor comparison uses conjugate gradients. The L-BFGS option here
is an additional solver choice, not a reproduction of that paper's
second-neighbor/plaquette update. Pepsy retains eigenvalue clipping for the
positive approximant; that paper instead describes the spectral absolute
value of the Hermitian environment.

`full_update_kwargs` owns these pair controls, independently of sweep options.
By default, `boundary_chi` is a single cap shared by the norm environment,
normalization, and evaluation. Explicit `normalize_chi`/`evaluation_chi`
overrides remain available. Legacy paired caps use the first entry for the
pair norm environment.
Its boundary cache persists across gates and `run()` calls. Disable both
independent infidelity measurements and acceptance checks for a norm-only
workflow. ALS still evaluates its local target in the chosen environment.
`norm_environment_chi` records the cap actually used.
Paired `normalize_chi` settings use their first component. Target normalization
honors `normalize_target` and its `non_unitary` default independently of final
output normalization. Its global magnitude is represented by a network
exponent shared by the reduced target and its reconstructions, without
rescaling exterior site tensors during the pair fit.
Single-site gates also honor `normalize_target`, including its `non_unitary`
default, even with `normalize_final=False`. When a smart refinement block
is active, its exact target receives the same normalization scale.

Full-update acceptance checks retain raw pre/post infidelities. Values clipped
for display cannot reject an ALS candidate, and a successful fixed-cap
precheck retry supplies the same effective chi to the postcheck. Step records
include `raw_pre_infidelity`, `raw_post_infidelity`, the effective evaluation
cap, and the corresponding evaluation records.

Within the active row or column, exact prefix/suffix contractions are cached
in addition to the transverse boundary MPS cuts. Each partial contraction is
validated against the source PEPS tensors, boundary tensors, their mutation
stamps and index layouts, and the preceding partial contraction. Torch uses
version counters. CuPy has no version counter, so it compares exact snapshots
on the device, transferring only a boolean. This adds comparison work and one
device snapshot per live tracked array; weak references release snapshots
when the corresponding arrays die. In-place writes through views invalidate
dependent entries. CuPy runs use the PEPS device context. Moving to
another strip discards its entries, keeping storage bounded to one strip.
All partial and final strip contractions use the supplied Cotengra optimizer;
the default reusable optimizer also caches contraction plans. Boundary and
strip caches do not retain scalar norms; a full-tensor objective computes its
fixed target norm once per local solve.
`optimizer_result['strip_environment_reuse']` reports hits and
rebuilds. Adaptive `reuse_environments=False` disables this strip cache too.
Fresh adaptive confirmation can replace boundary arrays and therefore invalidate
partial contractions even if their numerical values happen to agree.

Gate ordering and smart single-site fusion run before environment selection.
Both cache levels therefore follow the executed gate coordinates and tensor
dependencies, rather than the original gate numbers. The default
`gate_order='input'` preserves input traversal; `row`, `column`, and `smart`
can group compatible gates to increase reuse within a strip. Transverse
boundary cuts remain cached across strip changes, while the prefix/suffix
cache holds only the active strip. Legal commuting reorderings preserve the
exact circuit, but can change finite-bond truncation results.

Each pair's `optimizer_result['boundary_mps_steps']` lists the directional
absorption steps: `direction`, spatial `coordinate`, cut key, and `action`
(`"build"` or `"reuse"`). Direct boundary mode keeps BRA/KET layers separate
by default and compresses each onto the preceding MPS in spatial order.
Valid cuts retain their MPS objects. The trace is empty for exact-SVD updates
that need no boundary environment.

For reduced tensors, `rcond=None` selects 1e-12 for complex128 and 1e-6 for complex64. Diagnostics
include the anti-Hermitian residual, `psd_project`, gauge status, accepted
ALS loss history and cache counts. Without a spectral calculation,
`norm_min_eigenvalue`, `norm_negative_weight` and `norm_clipped_eigenvalues`
are `None`. Full-tensor reports instead include `norm_matrix_formed=False`, the
autodiff backend, and expression/constant counts under `contraction_cache`.
`solver` reports the actual route, and `solver_costs` retains its cost
diagnostics. The default `rtol="auto"` reuses Pepsy's FIT tolerance policy:
1e-9 for complex128 and 1e-5 for complex64. After each complete ALS sweep, stop
when either the nonnegative residual divided by the target norm, or the absolute
change in that normalized cost, is at most `rtol`. This is a local objective
criterion, not a bound on the global state error. `rtol=None` or zero disables
tolerance stopping; `max_iterations` always bounds the solve.

`iterations`, resolved `rtol`, `converged`, and `termination_reason` report
the observed stopping condition. Reasons include `residual_tolerance`,
`cost_tolerance`, `max_iterations`, and `solver_candidate_rejected`.
`solver_termination_reason` and `solver_converged` retain the underlying solver
status if its result is rejected in favor of a better initial guess. A retained
guess that itself meets the residual tolerance reports convergence.
`success=True` means a finite usable update was returned, even if the iteration
budget was exhausted. Boundary convergence is recorded separately.
An indefinite environment can yield a negative quadratic cost. Pepsy keeps
its sign and does not count it as a zero residual. A nonpositive target
norm prevents normalization and raises an error. For a nonpositive candidate
norm or an overlap above one beyond roundoff, the local fidelity and its
accumulated product become unavailable. Check `fidelity_status` in the fit
report. Even valid local estimates cannot establish global fidelity.
Timing separates target preparation, chi calibration, reduced environment
construction, ALS, and output normalization.

Set `full_update_kwargs={"refine_sweeps": 1}` to add an optional one-site ALS
pass over a completed row or column after its two-site full updates. The
default is zero. Contiguous gates on the same strip share one exact,
untruncated block target, captured before their pair updates. A change of
strip, a repeated bond, or the end of the run closes the block. One-site
gates also close it unless smart scheduling retains in-strip rotations as
described below. Each bond appears at most once, bounding target bonds to at most
`4*chi` for qubit gates. No additional gate reordering is performed here.
Exterior site arrays and retained bond dimensions stay fixed. This is a
variational strip fit against the gated state, not a Hamiltonian ground-state
DMRG calculation. It can improve compression beyond the gated pair, but does
not guarantee smaller accumulated error against an ideal whole circuit.

The default `refine_solver="quimb"` uses Quimb's public native ALS with Hermitian
local norm matrices and positive eigensystem solves. `refine_solver="pinv"`
instead Hermitianizes the norm, discards negative eigenvalues and eigenvalues
at or below `rcond * largest_eigenvalue`, and solves on the retained positive
support. Unlike Quimb's eigenvalue floor, it does not amplify RHS components
in discarded directions. There is no environment gauge conditioning in this
refinement solver. Separate norm and overlap boundary MPS and directional
prefix/suffix environments are reused across site updates; contractions use
the supplied Cotengra optimizer. Torch/CuPy tensors remain on their device.
The exterior boundaries stay fixed within a refinement; adaptive calibration,
when enabled, is repeated against the block target beforehand. Dense local
solves can be expensive at large bond dimension. Refinement preserves the
separate norm and overlap caps: fixed-cap runs use `boundary_chi`, and adaptive
runs use the complete calibrated `(norm cap, overlap cap)` pair. Both state
norms use its first component and the overlap uses its second. Matching checked
norm/overlap handles are handed to the fit; changed index labels invalidate
dependent cuts. The report's `chi` and `overlap_chi` record the respective caps.
`refine_rtol="auto"` uses the
same dtype tolerance policy as pair ALS; zero or `None` runs the requested
pass budget. Successive passes alternate direction. Only a finite candidate
with lower cost and non-worsening fidelity in the fixed boundary estimate is
retained. Invalid or worsening later candidates preserve the best earlier
state. `strip_refinement` on the closing gate's step record contains the
target size, strip sites, pass count, costs, before/after infidelities,
acceptance, convergence, and cache statistics. Requested final normalization
and final metric measurements run after accepted refinement.

For refinement beyond one strip, use a fixed gate-window target:

```python
full_update_kwargs = {
    "refine_scope": "layer",
    "refine_sweeps": 1,
    "refine_solver": "pinv",
    "refine_max_matrix_size": 1024,
}
```

`refine_scope="layer"` captures an exact target before a bounded ordered window
of gates, runs its pair full updates, then fits full site tensors over every row
and column against that same target. Here one `refine_sweeps` unit is a complete
row-plus-column cycle; successive cycles reverse the strip order. The target
bond budget is `2*chi` for diagonal qubit gates and `4*chi` when other gates are
included, using the existing automatic batching policy. Intermediate single-site
gates are included in order; trailing single-site gates execute after the window.
Targets are not compressed to this budget: the window closes before an added
gate would exceed it. This is fixed-rank variational compression, with no claim
of a global optimum.

Each complete cycle receives a fresh whole-lattice norm/overlap check at
`evaluation_chi` (the calibrated caps for adaptive runs). Only the unchanged
target norm is cached. A finite lower-cost cycle with non-worsening fidelity
is retained; a worsening or invalid cycle rolls back to the best earlier state.
These checks run even when optional per-gate metric measurements are disabled.
The closing gate's `layer_refinement` record contains the window span, caps,
per-strip diagnostics, cycle costs, and whole-window infidelities. Per-gate
fidelities still describe the preceding pair updates. Finite boundary caps make
these scores estimates; increase/check caps before comparing close results.

Both scopes have a preflight limit `refine_max_matrix_size=1024` on the product
of a site's virtual dimensions, before allocating a dense local norm. An
oversized strip/window is skipped with `termination_reason="matrix_size_limit"`
and FU continues; oversized layer refinement also skips building its exact
window target. Set a larger limit or `None` explicitly to permit larger solves.
For an interior site the matrix dimension is `D**4`, memory scales as `D**8`,
and dense eigendecomposition as `D**12`; the default excludes interior `D>=6`.
This guard does not bound boundary-contraction memory or total runtime.
`refine_balance=True` optionally rescales accepted active tensors by their
maximum magnitude while compensating the PEPS exponent; its default is false.
It preserves the represented state and does not apply virtual-leg gauges.
Directional environments require linear many strip extensions per sweep,
while transverse boundaries retain source-validated reuse. Full-layer refinement
is opt-in (`refine_sweeps=0`, `refine_scope="strip"` remain the defaults).

Every two-qubit full update retains `local_fidelity` and `local_infidelity`
in `get_step_records()`, even with both metric measurement flags disabled.
These use the already-built environment for the chosen pair result.
If outer acceptance rejects ALS, they describe the retained SU or SVD guess.
They precede any optional strip refinement and remain separate from its
block-target score. They require only reduced-tensor contractions, with no
additional whole-lattice metric evaluation. `local_fidelity_convention`
records this interpretation. An unavailable estimate is `None`.

`full_update_kwargs={"accumulate_local_infidelity": True}` (the default)
additionally records `accumulated_local_infidelity = 1 - product(F_gate)` and
`accumulated_local_gate_count`. Accumulation uses logarithms and `expm1` for
small errors; a zero fidelity produces accumulated infidelity one. A missing
estimate makes the cumulative result unavailable until traces are reset.
Set the option to `False` to retain only individual estimates. Accumulation
persists across runs with `reset_traces=False` and otherwise resets per run.
This product is a diagnostic, **not an exact global fidelity or error bound**.
Single-site gates do not add records. The older measured progress getters
retain their existing behavior; an accepted strip refinement without a final
measurement has `final_infidelity=None` and adds no measured progress point.

`gate_order="column"` or `"row"` traverses strips in a snake order, improving
the opportunity to retain cuts on either side of local updates. Each commuting
block finishes the preferred bond orientation before visiting transverse
strips. A block may contain arbitrary fixed two-qubit gates on disjoint sites;
overlapping gates may be reordered only when both are exactly diagonal.
Thus a disjoint circuit-depth layer can be sorted without assuming that
overlapping non-diagonal gates commute. Single-site, trainable, or unsupported
gates remain barriers, and a conflicting gate starts a new block.
This preserves the exact circuit; different truncation order can still change
the approximate result. Sweep mode defaults to `"column"` (`"row"` for
`update_style="row"`); global mode defaults to `"input"` and full update
defaults to `"smart"`.
The traversal is a cache-friendly heuristic, not a globally optimal scheduling
search. When depth boundaries must remain strict, submit one depth per run.
`optimizer.last_gate_order` records one-based original gate positions in
execution order, and the supplied gate queue is restored even after failure.
`run(update_style=..., gate_order=...)` can override both options temporarily.

Full update defaults to `gate_order="smart"`; select it explicitly for other modes:

```python
optimizer = PepsOptimizer(
    state, gates, chi=4, mode="full-update", gate_order="smart",
    full_update_kwargs={"refine_sweeps": 1, "accumulate_local_infidelity": True},
)
```

This policy builds ordering dependencies for overlapping gates whose
commutation is not established. Disjoint fixed gates can move independently.
Exact entry patterns recognize gates in `span(I, P)` for one- and two-qubit
Pauli products, including RX/RY/RZ and RXX/RYY/RZZ, plus general diagonal
gates. Pauli commutation uses the parity of different nonidentity axes on
shared sites: XX and YY commute on the same bond but generally do not on
bonds sharing only one site. There is no near-commuting numerical tolerance.
Unknown dense gates retain their overlapping dependencies; trainable gates,
unsupported arrays, PEPS selectors, and non-neighbor gates remain global barriers.
Smart scheduling requires dense NumPy, Torch, or CuPy state arrays.

Native PEPO upper/lower selectors participate in `row`, `column` and `smart`
scheduling. Dependencies include the physical leg: upper and lower actions
commute even on the same sites, while same-leg dependencies retain the usual
commutation checks. Single-site fusion combines only actions on the same
site **and** leg, in their original multiplication order. Selected physical
dimensions must be two for this qubit scheduler; other dimensions remain
barriers. Constructor `which` and per-entry overrides follow the same rules.

Among legal next pair updates, the scheduler prefers the active strip and
unused bonds within its current refinement block. It pulls in required
single-site operations before their next dependent pair gate, while deferring
unrelated rotations. It compares greedy row-first and column-first schedules
by refinement-block count and then strip changes. This is a heuristic; it
does not globally minimize contraction cost. Dependency storage can grow
quadratically with the number of gates sharing sites. Submit one depth per
run when depth boundaries must remain strict. Pair readiness is updated as
dependencies clear, avoiding repeated traversal of blocked predecessor sets.

Adjacent fixed single-site gates on the same site and native backend/dtype/
device are fused in execution order. Two-qubit gates are never fused, so each
retains its own local fidelity record. Transpose/dagger gate options disable
single-site fusion to preserve product order. In full-update mode, supplied
single- and two-qubit matrices are converted to the PEPS backend/dtype/device
before application, including construction of exact strip-refinement targets.
No PEPS tensor is converted to NumPy.
Commutation checks use native small gate arrays; only scalar decisions reach
the host. Shared gate identities and comparison constants are reused within
compilation, and reclassified on each run to observe gate mutations.

With smart scheduling, a refinement block may span absorbed single-site
gates inside its active strip. These gates also act on the retained exact
block target. A repeated bond, change of strip, unsupported gate, or end of
the queue still closes the block. Single-site gates outside the strip also
close it. Two-qubit fidelity counts and the exact-target bond bound are
unchanged. Reordering still changes where truncations occur and can change
the approximate output, despite preserving the exact circuit.

`last_gate_order['original_step_groups']` maps each executed entry to all of
its original one-based gate IDs, including fused rotations. The existing
`original_steps` list contains the first original ID of each executed entry.
`input_gate_count`, `compiled_gate_count`, and `single_qubit_gates_fused`
summarize compilation. Step/refinement records retain their full applicable
original gate IDs. Execution `step`, `start_step`, and `end_step` use the
compiled queue positions. The user's original queue and gate arrays remain
unchanged, including after a failed run. Input, row, and column policies keep
their existing scheduling behavior.

When the driver performs a final acceptance check, the sweep's duplicate final
diagnostic is skipped unless custom debug diagnostics are requested. For
direct boundary compression with matching caps and the default metric policy,
the sweep also reuses the outer initial infidelity. Customized metrics,
different caps, and iterative boundary fitting keep separate initial checks.
The outer postcheck after candidate normalization remains authoritative.
For objective-only sweeps, pass `measure_infidelity=False`,
`measure_final_infidelity=False`, and `accept_if_improved=False` to `run`, plus
`sweep_optimize_kwargs={"compute_initial_loss": False, "compute_final_loss": False}`.
This disables independent whole-state overlap checks, retaining local fitting
safeguards and the default output normalization. There is no independent
comparison to the warm start or measured whole-state fidelity in this mode.

Sweep summaries mark `initial_loss_reused` and `final_loss_measured`; a skipped
internal diagnostic is not reported as a fresh fidelity measurement.

Use `run(timing=True)` to profile target construction (`target`), warm-start
compression (`compression`), normalization, fidelity checks (`fidelity`), and
variational cleanup (`sweep` or `global`). `get_timing()` returns the latest
run's `seconds`, `calls`, `total_seconds`, `status`, and `synchronized` flag,
including work completed before an exception. Each gate-batch record includes
its own `timing` phase deltas. Run totals also include normalization outside
gate batches; unclassified orchestration and one-site gates are included in
`total_seconds`, so phase sums need not equal the total.
`run(step_callback=callback)` sends a detached scalar record to the callback
after each completed two-site batch, so long runs can stream diagnostics before
the whole gate queue finishes. Callback errors propagate to the caller.

With timing enabled, each sweep `optimizer_result` includes a `timing` summary
with `boundary_seconds`, `optimize_seconds`, and scalar per-slice records.
These reuse SweepOptimizer's existing timers: boundary updates and local
objective/solver work are subsets of the outer sweep time and exclude setup,
whole-state diagnostics, and some environment preparation. Do not add these
inner totals to the outer phase totals.

`timing_sync_device=True` synchronizes supported accelerators at outer phase
boundaries, only when `timing=True`. This can affect runtime and is intended
for profiling. Inner slice timers remain unsynchronized host wall times and
are explicitly marked as such. Timing off adds no accelerator barriers and
does not enable extra contractions or alter optimization settings.

For PEPS states, gate replay uses the state's declared physical index
format unless `gate_kwargs` explicitly supplies another format.

### Native PEPO full update

Pass a native PEPO as `state`. Its two physical legs, operator class, backend,
dtype and device are retained. The default leg is `"upper"`; each gate's
third field overrides the constructor's `which`.
The existing coordinate-adjacency requirement remains: periodic wrap-around
bonds are not accepted by this gate-stream full-update path.

```python
fit = PepsOptimizer(
    operator,
    [(G, ((0, 0), (0, 1)), "upper"),
     (G.conj(), ((0, 0), (0, 1)), "lower")],
    chi=D, mode="full-update",
    full_update_kwargs={"solver": "auto"},
)
operator = fit.run()
```

Native PEPO uses the local SVD guess by default. Select
`fit.run(warmstart_method="simple-update")` to use the PEPS default.
Both guesses work for PEPS and PEPO,
with upper/lower selection, reduced ALS or L-BFGS, and full-tensor L-BFGS.
SU runs on a private copy, preserving scale (`renorm=False`), and changes
only the disposable guess. Its pre-gate gauged source represents the same
operator and supplies the frozen QR/LQ bases; the target remains untruncated.
One private gauging pass seeds persistent SU weights. Later pairs remove and
restore half-weights only on their active sites, and refresh the active bond
after ALS/L-BFGS with an untruncated local gauge step. Exterior arrays are
preserved, allowing valid boundary and strip caches to survive. Weights are
initialization hints, not a claim of a converged global SU environment.
They persist across gates and repeated `run()` calls, independently of trace
resets. `set_state`, external tensor mutation, or an accepted strip/layer
refinement reinitializes the SU representation. Pair reports expose
`su_gauge_reuse` with initialization, reuse and local-refresh counts.
It is separate from `fit_init_strategy`, which initializes boundary MPS fits.

For unitary `G`, this applies ${\color{blue}O\mapsto GOG^\dagger}$ on the
selected sites. A raw one-sided gate contracts its input axes with the
selected physical legs in Quimb order. An upper `U` gives $UO$.
A lower `Y.conj()` gives $OY^\dagger$. For right multiplication by
`Y` itself, exchange its output and input axis groups before passing it
as a lower gate. For a matrix this is `Y.T`.
One-site gates and mixed streams follow the same rules with custom
physical-index formats. Input order is preserved across selector barriers.

The shared QR/LQ reduction keeps only the acted operator leg in the reduced
factors for one-sided gates. The untouched physical leg stays on Q and is
traced into the norm environment. Joint upper/lower fits retain both physical
legs in the reduced factors, privately fused to dimension
$d_{\rm in}d_{\rm out}$ and restored on reconstruction. Exact targets,
index formats and operator scale are preserved in either grouping. Reports
include `reduced_physical_dimensions`. No $G\otimes I$ array is formed.
The smaller one-sided outer subspaces can change finite-bond fit errors.
Positive-environment projection,
ALS, optional gauges, exact-SVD shortcuts, boundary/strip caches and strip/layer
refinement reuse the PEPS kernels. Reduced/full-tensor pair L-BFGS works too.

The metric is normalized **Frobenius operator overlap**:

$$
{\color{purple}F(O,T)=
\frac{|\operatorname{Tr}(O^\dagger T)|^2}
{\operatorname{Tr}(O^\dagger O)\operatorname{Tr}(T^\dagger T)}}.
$$

PEPO initial and output normalization default to **off**; PEPS defaults remain
unchanged. Independent norm and fidelity contractions are **off by default**
for two-site full update. ALS still uses its local norm environment, residual
and local fidelity estimate. Enable independent pre/post checks with
`measure_infidelity=True, measure_final_infidelity=True`, or boundary
calibration with `boundary_convergence`. Requested diagnostics measure the
target norm, with no assumed value of one or $2^L$.
For an unscaled $L$-qubit Pauli string, $\operatorname{Tr}(O^\dagger O)=2^L$;
scaling it by $a$ gives $|a|^2 2^L$. General operators have their own norms.
Explicit `normalize_initial=True` or `normalize_final=True` sets the Frobenius
norm to one at the requested stage. `normalize_target` follows `non_unitary`;
leave it false when nonunitary operator evolution must retain its amplitude.
Both direct and DMRG boundary compression contract both physical legs in
the norm and overlap networks.

PSD projection applies to the local norm environment $N$, not the operator.
Pair fidelity remains a local environment estimate. This evolves a PEPO itself;
`run_pepo(U)` above uses a separate full-step fitting path.

#### Joint upper/lower action on one bond

Use `fit.run(fuse_pepo_legs=True)` to fit adjacent opposite-leg gates on
the same bond together. The default is `False`. For upper gate $U$ and
lower gate $L$, the exact target is ${\color{blue}T=U O L^T}$, followed by
one reduced pair fit. Each gate contracts into its own physical leg; no
product superoperator or intermediate target truncation is introduced.

```python
fit = PepsOptimizer(
    operator,
    [(U, ((0, 0), (0, 1)), "upper"),
     (U.conj(), ((0, 0), (0, 1)), "lower")],
    chi=D, mode="full-update", fit_mode="direct",
)
operator = fit.run(fuse_pepo_legs=True)
```

The two gates share QR/LQ reduction, the boundary environment and the fit.
Reversed site order is aligned automatically. Input traversal pairs only
adjacent entries; `gate_order="smart"` can bring compatible same-bond
opposite-leg actions together while retaining same-leg dependencies. Same-leg
gates and intervening barriers are not fused by this option.

Both SVD and persistent SU initialization, reduced ALS, reduced/full pair
L-BFGS and strip/layer refinement support joint updates. The SU guess keeps
the first action untruncated and truncates only after the second action.
Layer refinement never ends its exact target between the paired actions,
even if its target-bond budget is crossed there. Direct and DMRG boundaries
are supported and remain cached between joint fits. Each combined record has
`joint_pepo_legs=True`, `operator_gate_count=2`, and both original positions
in `original_steps`; local fidelity describes the combined compression.

Joint fitting can preserve amplitudes lost by two separate truncations.
For example, a unitary sandwich of the identity remains the identity at
bond dimension one; separate upper/lower truncations can shrink its scale
even when their final normalized operator fidelity equals one.

## Local solver defaults

### One-site ALS inside each row or column

`mode="sweep"` defaults to `optimizer="als"` and the gated-strip-first axis
schedule described above. Within each visited strip it optimizes one complete
site tensor at a time, with all other tensors fixed, first forward and then
backward. Every inner round trip visits each site twice. Bond dimensions stay
fixed; this is distinct from gate-by-gate two-site full update and from jointly
optimizing all tensors of a strip with L-BFGS.

```python
from pepsy.optimizers import PepsOptimizer

optimizer = PepsOptimizer(
    state, gates, chi=4, mode="sweep", optimizer="als",
    optimizer_options={"n_round_trips": 2, "rtol": 1e-9},
    sweep_optimize_kwargs={"n_round_trips": 2},
)
result = optimizer.run()
```

`optimizer_options["n_round_trips"]` controls passes **inside each strip**;
`sweep_optimize_kwargs["n_round_trips"]` controls outer backward/forward trips
over the strips after the initial forward pass. Strip batches choose the axis
from their gates; non-strip sweeps also accept `axes=("y",)` for columns
at fixed y, traversing x within each column. The default local budget is two
inner round trips. `rtol=0` or `None` runs the full budget; otherwise relative
infidelity improvement is checked after each complete inner round trip.

The PEPS driver defaults to `linear_solver="auto"`: spectral solves up to
`max_matrix_size=1024`, then matrix-free CG. Standalone `SweepOptimizer`
retains `"dense-cg"`. Explicit `linear_solver="dense-cg"` constructs the active site's norm matrix
from cached environments, sets `N_H = (N + N.H) / 2`, and solves
`N_H A = b` iteratively with Jacobi-preconditioned CG, without SVD,
diagonalization, or direct factorization. Each next tensor sees updated
neighbors. `cg_shift=0.` leaves the Hermitian matrix unshifted; an optional
positive value adds relative diagonal regularization. Failed or inaccurate
solves retain the previous tensor. The D⁴-by-D⁴ matrix takes O(k D⁸) to solve
in k iterations, but its assembly costs O(D¹²) at boundary rank chi=D².
`max_matrix_size=1024` guards assembled matrices; `None` disables the guard.

Explicit `linear_solver="cg"` enables matrix-free Hermitian CG with at most
`cg_maxiter=200` iterations and a true-residual check. At boundary rank chi=D²,
k iterations cost O(k D¹⁰), excluding outer boundary construction. Here D is
the constructor's `chi`, while the boundary rank is `boundary_chi`; for D=4,
set `chi=4, boundary_chi=16`. This count assumes fixed physical dimension and
target bonds O(D), and does not promise fewer seconds at small D. CG does not
use the dense matrix-size guard and has no automatic dense fallback;
`cg_fallback=True` explicitly enables one within the guard.

Explicit `linear_solver="dense"` selects direct factorization without an
eigendecomposition, with optional `dense_shift` regularization.
Explicit `linear_solver="pinv"` selects the positive-support eigensolve.
Its `rcond=None` selects 1e-12 for double and 1e-6 for single precision.
See the [sweep controls](sweep.md#als-within-a-slice) for all solver options.

To use L-BFGS for each tensor inside the same cached row/column sweeps:

```python
optimizer_options={
    "linear_solver": "dense-lbfgs",  # explicit Hermitian N; "lbfgs" is matrix-free
    "lbfgs_maxiter": 100,
    "n_round_trips": 2,
}
```

These alternatives use analytic one-site quadratic gradients, rather than
jointly optimizing a complete strip. Neither changes the driver's `"auto"` default.
SciPy owns host parameter/gradient vectors; contractions and returned tensors
retain their backend/device. A finite L-BFGS budget may produce an improving
unconverged candidate, which is accepted only by the original overlap check.
See the [local L-BFGS controls](sweep.md#l-bfgs-for-each-site).

Dense NumPy, Torch, and CuPy arrays stay on their backend/device. Symmray and
other backends raise rather than densifying or changing solvers. Candidate
updates are accepted only when the original boundary-estimated normalized
overlap improves or is unchanged; invalid estimates are rejected. This does
not guarantee improvement against the unknown exact state at finite boundary
caps. Changing solver does not change those caps or target construction.
Step records identify `optimizer_result["optimizer"] == "als"` and retain
aggregate slice, inner-round-trip and attempted/accepted site-solve counts
under `optimizer_result["als"]`.

### Gradient solvers

Explicit `optimizer="nlopt"` selects `LD_LBFGS` for dense and Torch-backed
Symmray states. Torch supplies autograd derivatives for Torch parameters; NumPy
parameters use finite differences. The optional NLopt dependency is provided
by the `solvers` installation extra.

```python
from pepsy.optimizers import PepsOptimizer

optimizer = PepsOptimizer(
    state, gates, chi=32,
    optimizer="nlopt",
    optimizer_options={
        "algorithm": "LD_LBFGS",
        "maxeval": 50,
        "ftol_rel": 1e-9,
        "ftol_abs": 1e-9,
        "xtol_rel": 1e-9,
        "restore_best": True,
    },
)
result = optimizer.run(k_2q_batch="auto")  # or 1, 2, 3, ...
```

`maxeval` limits optimizer objective evaluations per local slice solve.
`ftol_rel` and `xtol_rel` set relative stopping tolerances for objective and
parameters; `ftol_abs` sets an absolute objective-change tolerance.
`restore_best` retains the best valid iterate. Finite-difference
gradients require extra underlying contractions per objective callback.
These limits do not bound the full gate stream. Sweep cleanup uses one global
cycle over `y,x`, two round trips per axis, and ten boundary FIT iterations
per move. Override the schedule with `sweep_optimize_kwargs`; override solver
controls with `optimizer_options` or per-run
`sweep_optimize_kwargs={"optimizer_options": {...}}`.

## Fidelity evaluation

With adaptive sweep checks, the target norm is measured during calibration
and reused throughout that fit, overriding the unitary shortcut below.

For PEPS in global mode or with `boundary_convergence=False`, default unitary
evolution passes `norm_target=1` to every
pre/post fidelity evaluation and to variational cleanup, avoiding the
enlarged target's norm contraction. This assumes that the incoming retained
PEPS is normalized and the gates are unitary. The compressed candidate's
norm is still measured at `evaluation_chi`.

PEPO targets always have their norm measured unless the caller explicitly
supplies `norm_target`, even when output normalization is enabled. A unitary
gate preserves an operator's Frobenius norm, which need not be one.

Set `infidelity_kwargs={"norm_target": None}` to explicitly measure the
target norm, or supply a known scalar/scaled norm. Constructor settings and
per-run overrides are supported. `non_unitary=True` or
`normalize_final=False` defaults to measuring target norms. If initial
normalization is disabled, the caller must supply a normalized initial state
for the unit-norm assumption. Direct `estimate_infidelity(state, target)`
calls still measure both norms by default, since arbitrary input states need
not be normalized. Known or measured target norms from the precheck are
forwarded to variational cleanup.

The delegated sweep's initial/final diagnostics reuse that same target norm,
so optimization also avoids duplicate target norm contractions inside
the sweep. Explicit diagnostic overrides and exact debug metrics remain
available. With `measure_infidelity=False`, optimization still needs a valid
objective: an unknown target norm is measured once using `evaluation_chi`
and reused by sweep/global cleanup. A known norm, including the unitary
default of one, avoids that measurement. Disabling both measurement and
optimization needs no target norm contraction.

An inconsistent finite-cap contraction can still produce a negative
infidelity. Outside adaptive sweep fits and `on_failure` recovery,
`evaluation_max_retries=2` allows up to two retries
(the default for row/column and global modes; two-site full update defaults to zero),
each using the same cap for both norms and overlap, twice the preceding
maximum cap. Every retry warns. Use `evaluation_max_retries=0` to enforce
strict caps. Exact contractions, nonfinite estimates and explicitly supplied
norms do not trigger automatic cap growth. Persistent invalid estimates raise.
Adaptive sweep postchecks use the calibrated cap without these extra retries,
so evaluation cannot silently exceed the configured convergence ceiling.
The default unit-target-norm path likewise does not retry or silently enable
target contraction. A negative estimate can indicate insufficient
`normalize_chi`; increase normalization/evaluation accuracy or opt into
target-norm measurement. Output normalization at finite chi is an
approximation to exact unit norm.
Approximate estimates outside [0,1] by at most `evaluation_negative_tol=1e-3`
are accepted immediately with a warning and clipped to [0,1] for
decisions and fidelity bookkeeping. The historical option name now covers
both ends of the interval. This absolute allowance is 0.1 percentage point and does not
certify a perfect overlap. It avoids retries and stopping for small boundary
contraction discrepancies, including when the target norm is supplied as one.
In sweep mode, a precheck clipped beyond ordinary dtype roundoff does not
satisfy `infidelity_tol` or become a zero baseline for improvement comparisons.
Its raw value is passed into delegated sweep diagnostics when reused; local
sweeps continue and choose best states from physically admissible raw losses.
This does not establish accuracy of the finite-chi metric or an improvement
over an unreliable precheck. A sweep with all local updates rejected reports
`optimizer_failed`, preserves the compressed warm start, and retains the
individual invalid-loss records; it does not abort gate-stream evolution.
The dtype roundoff scale (`1e-12` for double, `1e-6` for single precision)
remains a lower bound and is cleaned silently. Set `evaluation_negative_tol=0`
on `PepsOptimizer` for the previous roundoff-only policy. Exact contractions
always use that stricter policy. Larger invalid values retain the retry/error
behavior above; nonfinite values still raise.

`get_evaluation_records()` reports all attempted caps and raw errors, including
`clipped_negative`, `clipped_infidelity`, `raw_infidelity`, and `negative_tolerance` when the
allowance is used. Step records also embed their `evaluation_records`, so
streamed/saved batch diagnostics preserve these raw values. They retain the
requested `evaluation_chi` plus `effective_evaluation_chi`.
The same policy applies to the returned global and sweep optimizer losses,
so a small negative inner diagnostic cannot abort the gate stream before the
outer acceptance check. Optimizer summaries retain `raw_infidelity`, bounded
`infidelity`, and `clipped_infidelity` when clipping occurs. Raw solver losses
remain unchanged. This does not suppress solver errors or change solver
convergence tolerances; valid best-iterate recovery and acceptance still apply.
The tolerance is also forwarded to `SweepOptimizer` unless explicitly
overridden in `sweep_kwargs`. Sweep summaries retain `clipped_loss_records`
with raw and bounded local losses. Fidelity bookkeeping uses Autoray clipping
to `[0, 1]`; the differentiable sweep objective remains unclipped.
Records include excursions below zero and above one, at either the initial
or final local evaluation.

Row/column objectives use a shared reusable Cotengra optimizer from
`pepsy.tensors.build_optimizer()` (the canonical name of `build_contraction`),
rather than inheriting the boundary `contraction_opt` string preset. The same
search cache serves successive gate batches and `run()` calls. Override it
with `sweep_kwargs={"local_contraction_opt": optimizer}` when needed; boundary
contractions can be configured separately. The default `contraction_opt=None`
also builds this helper for normalization, overlap checks, boundary FIT, and
global refinement. The default driver shares that object with its local sweep
objectives; there is no `auto-hq` or `greedy` preset fallback in this policy.
Explicit caller overrides still take precedence.

**The clipping allowance is a continuation policy, not an accuracy bound.**
A negative approximate loss beyond dtype roundoff is excluded from sweep
early stopping and best-iterate selection even when its reported value is
clipped to zero. A small positive approximate loss can still be inaccurate.
For accurate
comparisons, inspect raw diagnostics and check convergence as both
normalization and norm/overlap evaluation caps increase, using exact small
systems as references where practical. Setting the clipping allowance to zero
restores stricter validity checks but does not certify finite-cap accuracy.

Candidate acceptance compares pre/post states at a common effective cap; if
the postcheck needs a larger cap, the saved warm start is remeasured there
without further retries. No automatic retry guarantees contraction accuracy,
and positive finite-cap errors still need convergence checks when precision
matters. Norm recomputation and retries increase diagnostic contraction cost.

`run()` defaults to `cutoff="auto"`, `cutoff_mode="auto"`, and
`infidelity_tol="auto"`. Each run resolves these from the current PEPS array
dtype, without transferring tensor data to the host:

| PEPS precision | Warm-start cutoff | Infidelity threshold |
| --- | --- | --- |
| float64 / complex128 | 1e-12 | 1e-9 |
| float32 / complex64 | 1e-6 | 1e-5 |
| 16-bit floating point | 1e-3 | 1e-3 |

Automatic cutoff mode is `"rsum2"`. The cutoff uses the shared MPS/gate
truncation policy, while the infidelity threshold uses the MPS FIT tolerance
scale. The latter decides whether to skip refinement of the compressed
warm start; it does not guarantee the final infidelity reaches that value.
Explicit nonnegative finite numbers retain precedence, including zero.
`cutoff_mode=None` remains equivalent to `"auto"`. Policies are resolved anew
after `set_state`, and gate/batch step records include the resolved `cutoff`,
`cutoff_mode`, and `infidelity_tol`. Exact post-gate targets remain untruncated.
The prior fixed settings remain available through
`run(cutoff=1e-12, cutoff_mode="rsum2", infidelity_tol=1e-10)`.

By default, the initial PEPS is normalized once on the first `run()` and
evolution is assumed unitary (`non_unitary=False`). Exact gate targets are
not rescaled. Warm starts and optimized candidates are normalized using
`normalize_chi`; so are targets retained directly because they fit within
`chi`, and the final output after standalone one-site gates. Rejected
optimization restores the already normalized warm start. Thus the retained
state has unit norm according to the selected finite-cap contraction, which
does not guarantee an exactly unit dense norm at insufficient boundary chi.
Increase `normalize_chi` to check convergence. `normalize_final=False` skips
candidate/direct-output normalization; row/column and global warm starts
are always normalized. Two-site full update preserves the target scale in
its warm start. PEPO initial and output normalization are off by default;
see [native PEPO full update](#native-pepo-full-update).
`normalize_target=None` follows `non_unitary`; set `non_unitary=True` for
nonunitary evolution or explicitly override `normalize_target=True/False`.
Adaptive sweeps measure the unchanged target norm before fitting. Outside
that path, default unitary fidelity evaluation uses target norm one without
contracting or rescaling that target; explicit target-norm measurement
remains available to account for finite-boundary normalization error.
The sweep receives an already normalized warm start and skips duplicate
constructor normalization. Explicit `sweep_kwargs={"renormalize_state": True}`
enables it, using `normalize_chi` independently of `boundary_chi` unless
`sweep_kwargs["renormalize_kwargs"]["chi"]` overrides that initial cap.
Standalone `SweepOptimizer` normalization and metric defaults are unchanged.

If sweep cleanup reports an invalid initial boundary estimate, the driver
retains the already-normalized warm start and records `reason="optimizer_failed"`
and `optimized=False`, even with `accept_if_improved=False` or fidelity
measurement disabled. `optimizer_result` includes the raw initial estimate
and `termination_reason="invalid_initial_loss"`. The failed cleanup adds no
postcheck or normalization contraction. This is a safeguard, not an automatic
boundary-accuracy correction during the local fit: the already selected caps,
FIT iterations, and target-norm value remain unchanged until the next fit's
calibration.

In `mode="global"`, the default optimizer is NLopt `LD_VAR2` with an evaluation
budget of 1200, using Torch autodiff through Quimb MPS contractions. Override
it via `global_optimize_kwargs` or the shared optimizer controls.
Global norm/overlap evaluation uses Quimb MPS `contract_boundary` by default.
With Torch autodiff, its global contraction cutoff is `1e-10`, independently
of the gate/warm-start cutoff. Pepsy registers its stabilized Torch SVD/QR
policy before optimization. Explicit global `norm_kwargs`, `normalize_kwargs`,
`loss_kwargs`, or `loss_opt` cutoffs override these defaults. Outer acceptance
and driver normalization retain their own configured contraction policies.

Selecting JAX supplies the JIT-compatible global loss defaults:

```python
optimizer = PepsOptimizer(
    state, gates, chi=chi, mode="global",
    global_optimize_kwargs={"autodiff_backend": "jax"},
)
```

This selects `jit_fn=True`, global loss `cutoff=0.0`, and
`strip_exponent=False`. Zero cutoff keeps SVD ranks independent of traced
singular values while still applying the requested boundary bond caps.
Exponent stripping is disabled because its current scalar conversion loses
JAX gradients and cannot be traced. This also applies when selecting JAX
through `optimizer_options` or per-run global options. Explicit
`global_kwargs["loss_kwargs"]` / `loss_opt` values and `jit_fn` take
precedence; positive cutoff with JIT or exponent stripping with JAX remain
unsupported combinations. These defaults apply to the optimization loss;
outer normalization and fidelity measurements retain their own settings.
Without stripping, very large contractions can overflow or underflow.
For complex128 calculations, enable JAX x64 before creating JAX arrays.

Before global optimization constructs or traces its loss, the driver calls
`register_jax_linalg(stabilized=True)` for JAX. This installs Pepsy's
truncation-safe SVD backward rule in Autoray; QR retains native JAX autodiff.
The SVD rule restores truncated cotangent shapes and delegates derivatives
to JAX, so it does not provide Torch's relative regularization at degenerate
singular values. Registration also runs for JAX with JIT disabled and for a
JAX-selected fallback. These Autoray registrations affect the current process.
Torch continues to use its existing `TorchLinalgConfig` SVD/QR policy.

Returned candidates retain the input backend, dtype, and device. The PEPS
driver owns final normalization: delegated global normalization is disabled,
so `normalize_final=True` normalizes the candidate once and `False` skips it.
Use the driver's `normalize_kwargs` and `normalize_chi` for this operation;
delegated `global_kwargs["normalize_kwargs"]` does not control driver output
normalization.

Global NLopt cleanup restores its best finite evaluated vector. An early
NLopt stop is reported in `optimizer_result`, including `stopped_early`,
`best_restored`, and `returned_loss`. The raw evaluation history's endpoint
remains in `loss_final`; `optimizer_infidelity` uses the returned state's
score instead. If recovery has no valid iterate, the driver retains the warm
start with `reason="optimizer_failed"`, including when acceptance checks are
disabled. Outer postchecks continue to decide whether a recovered candidate
improves on the warm start.

The FIT controls can be supplied directly to `PepsOptimizer`, matching the
`SweepOptimizer` names, for example `fit_mode`, `fit_layer_mode`,
`fit_layer_order`,
`fit_init_strategy`, `fit_sweep_sequence`, `fit_rtol`, and `fit_timing`.
Direct values override matching entries in `boundary_kwargs`; the mapping
form remains supported for compatibility and for other boundary metric
options.

## Boundary DMRG modes and SRC guesses

Dense PEPS boundaries can select the one-site/effective DMRG path with
`fit_mode="dmrg"` or `"dmrg1"`, mixed two-site/one-site DMRG with
`fit_mode="dmrg2"`, fixed two-site FIT with `fit_mode="two-site"`, or Quimb
compression with `fit_mode="direct"`, `"src"`/`"src-mps"`, `"zipup"`,
`"sdc"`/`"sdcr"`, or `"dm"`, including their supported `*-first` and
`*-oversample` variants, through `boundary_kwargs`:

```python
optimizer = pepsy.PepsOptimizer(
    state,
    gates,
    chi=32,
    boundary_chi=(64, 96),
    boundary_engine="dmrg",
    boundary_kwargs={
        "fit_mode": "dmrg2",
        "fit_layer_mode": "joint",
        "fit_init_strategy": "guess-src",
        "fit_init_seed": 7,
        "fit_sweep_sequence": "LR",
        "fit_rtol": 1e-8,
        "fit_min_iter": 2,
        "fit_patience": 2,
        "cutoff": 1e-12,
    },
)
```

`fit_init_strategy` selects only the disposable FIT initial guess:
Sweep mode defaults to `"reuse-direct"`, seeding each cut once by direct
compression and then refitting from its previous MPS. Other modes default to
`"guess-direct"`, constructing a direct-compression guess before FIT.
The boundary FIT iteration budget is `boundary_kwargs={"n_iter": 10}`
per boundary update, separate from the inner and outer ALS round trips.
Compatible boundary MPS guesses are reused by sweep FIT, but changed tensor
dependencies are refitted; standalone metric calls construct fresh boundaries.
The spelling `"src"` belongs to
`fit_mode`; use `"guess-src"` for initialization followed by FIT refinement.
Explicit `fit_init_strategy="direct"`, `"guess-src"`, or `"guess-sdc"`
overrides this default, as does an entry in `boundary_kwargs` when the direct
argument is omitted. Standalone boundary helpers and `SweepOptimizer` retain
their own defaults. The exact boundary target, live state,
and reusable boundary handles remain authoritative. Symmray boundaries safely
fall back to direct initialization with a warning for dense Quimb guesses.

`fit_layer_mode` and `layer_tags` use the same semantics as the lower-level
boundary APIs. `PepsOptimizer` chooses `"sequential"` with BRA then KET
for direct Quimb compressors when `fit_layer_mode` is omitted. It chooses
`"joint"` for variational FIT (`dmrg`, `dmrg2`, `eff`), preserving the separate
layer tensors in one fitting target. Explicit layer policies take precedence;
standalone boundary helpers retain their own defaults.
Automatic compression-layer settings do not override an explicitly selected
exact metric contraction or the separate native Quimb MPS boundary engine.
`fit_layer_order="input"` preserves those tags, while
`fit_layer_order="auto"` estimates dense intermediate sizes and is allowed
only with explicitly tagged, mathematically interchangeable layers.
Sequential compression requires `boundary_engine="dmrg"` (the dense-array
`"auto"` choice) when using `PepsOptimizer`, because the
native Quimb MPS sweep provider handles layers jointly.
The shared `boundary_kwargs` mapping forwards this policy to normalization,
infidelity checks, and the delegated `SweepOptimizer`. `fit_timing` and
`fit_timing_sync_device` are forwarded the same way. Timing records can be
retrieved with `optimizer.get_fit_diagnostics()`.

For sweep cleanup, `normalize_boundaries=False` is now the default: the
boundary-store normalization pass is a separate opt-in safety operation and
does not replace physical-state `renormalize`. The dense local sweep path also
defaults to `simplify=False`; use `simplify=True` for the full-simplification
debug/correctness route.

`boundary_kwargs` is the shared FIT policy. Metric-only options such as
`method`, `mode_`, `sequence`, and `equalize_norms` may be placed in
`normalize_kwargs` or `infidelity_kwargs`; they are not passed to the delegated
sweep constructor. `balance_bonds` is normalization-only and belongs in
`normalize_kwargs`. `boundary_options` remains reserved for the reusable Quimb
MPS environment store used by sweep cleanup.

For sweep cleanup, tuple `boundary_chi` values cap the norm and overlap
boundaries independently. Normalization and diagnostic contractions receive
the corresponding scalar `chi`. DMRG two-site boundaries start at bond 1 and
grow through local SVDs instead of global padding. `fit_mode="eff"` remains
the compatibility default while two-site accuracy and wall time are
workload-dependent. Use `cutoff="auto"` and
`fit_cutoff_mode="auto"` for dtype-aware cutoff selection; the latter
resolves to the standard `"rsum2"` policy.

For the full-chain `eff` solver, `boundary_kwargs` can instead select native
block growth followed by one-site refinement:

```python
boundary_kwargs={
    "fit_mode": "eff",
    "fit_block_size": 2,
    "fit_adaptive_sweeps": 2,
    "fit_sweep_sequence": "RL",
}
```

This schedule is passed consistently to normalization, infidelity, and sweep
boundary initialization. `fit_rtol` is optional and adds one terminal norm
check per completed sweep only when enabled.

## One Torch SVD/QR policy

Torch autodiff through PEPS cleanup uses both SVD and QR. Configure both with
one `TorchLinalgConfig` object instead of registering the individual legacy
helpers separately:

```python
import pepsy

torch_linalg = pepsy.TorchLinalgConfig(
    mode="complex",          # selects complex-safe SVD/QR rules
    stabilized=True,          # finite SVD/QR VJPs for autodiff
    svd_driver="gesvd",      # CUDA: Pepsy's exact fast default
    cpu_svd="torch",         # CPU: native Torch LAPACK
    qr_rank_policy="warn",   # warn if a real QR block is rank deficient
    quimb_split_drivers=True, # required for raw Symmray blocks
)

optimizer = pepsy.PepsOptimizer(
    state,
    gates,
    chi=64,
    mode="global",
    torch_linalg_config=torch_linalg,
)
```

`stabilized=True` changes the reverse-mode rule, not the exact forward
factorization: it regularizes singular-gap and QR-pivot terms only where the
ordinary derivative is undefined or ill-conditioned. Use `stabilized=False`
for the fastest native forward/backward path when those gradients are not
needed. Pepsy defaults to the exact CUDA `svd_driver="gesvd"` route.
Benchmark `svd_driver="gesvdj"` on your hardware if desired, or use CPU
`cpu_svd="scipy_gesdd"` for an explicit LAPACK experiment; `gesvda` is approximate and requires an
explicit `allow_approximate=True` acknowledgement.

For dense states, `quimb_split_drivers` can remain `False`. For Symmray PEPS,
set it to `True` because Quimb receives raw Torch charge blocks that do not
pass through ordinary Autoray dispatch. `PepsOptimizer` enables this flag
automatically when it detects Symmray blocks, while preserving the other
settings in a supplied policy. `register_torch_svd=False` is retained only as
a compatibility escape hatch for disabling automatic registration.

The lower-level `reg_*_torch` functions and `register_torch_linalg(...)`
remain compatibility APIs; new optimizer code should pass or construct
`TorchLinalgConfig` so SVD and QR cannot silently diverge.

`SimpleUpdateGen` preserves quimb's arbitrary-geometry simple-update sweep and
energy bookkeeping, but routes every gate through `pepsy.gate_simple(...)`.
This lets sequential simple update handle long-range PEPS terms via Pepsy's
SWAP routing. Use `route_opts` for routing controls such as `sequence`,
`path_canonize`, and `path_compress`.

## Important cautions

- A second `run()` call applies the queued gates again to the current state.
  The default `reset_traces=True` resets diagnostics only; use `set_state(...)`
  when you want to replay from a fresh input state.
- If `normalize_chi` or `evaluation_chi` is left unset, standalone
  normalization and infidelity diagnostics inherit `boundary_chi` for
  two-site full update, otherwise `(2*D**2, 4*D**2)` independently
  of the optimizer environment cap. Increase these explicitly for stricter
  metric contractions, at extra computational cost.
- `accept_if_improved=True` is most consistent with
  `measure_final_infidelity=True`. If final measurement is disabled, the
  fallback optimizer loss can come from the coarser `boundary_chi` environment
  while the pre-check used `evaluation_chi`.
- Sweep mode defaults to dense one-site ALS. Native Symmray requires the
  explicit supported gradient route, such as `optimizer="nlopt"`, with
  non-strip batches and PEPS targets. Global mode supports Torch/JAX autodiff.
- Unitary targets are not rescaled by default. `normalize_target=None` follows
  `non_unitary=False`; use `non_unitary=True` to normalize nonunitary targets,
  or override `normalize_target` explicitly. This does not implement the
  interval scheduling or norm-proxy machinery available in `MpsOptimizer`.
- `run(mode=...)` changes the backend for that call only; use `set_mode(...)`
  to change the configured default.
- Step records and fidelity traces are per measured two-site gate batch. One-site
  gates applied outside a two-site batch are not recorded as separate steps.
  For PEPS lattice gates, prefer coordinate-tuple sites such as
  `((x0, y0), (x1, y1))` over flat integer pairs.
- `SimpleUpdateGen(update="parallel")` currently supports only direct-neighbor
  terms. Long-range routed terms need route-aware layer scheduling and should
  use `update="sequential"` for now.

## Fixed-boundary sweep performance

Sweep ALS accepts `cache_contractions=True` (the default) to reuse contraction
expressions with fresh arrays. Optional `skip_repeated_endpoints=True` avoids
an immediate repeat after an accepted, converged site solve. Inner stopping
also accepts `atol`, `min_round_trips`, and `patience`, independently of the
outer sweep schedule and CG residual tolerance. These controls are supplied
through `optimizer_options`; none changes boundary chi. See the
[sweep controls and single-strip API](sweep.md#fixed-chi-performance-controls).

## Deterministic real-time TDVP

`PepsTDVP` is an experimental driver for small dense open-boundary PEPS.
It accepts a Quimb `LocalHam2D` or a mapping of Hermitian one-site and
nearest-neighbor two-site terms. A one-site key can be `(x, y)` or
`((x, y),)`. A two-site key preserves the ordering of the operator legs.

`backend="auto"` uses Torch for NumPy PEPS when PyTorch is installed and JAX
otherwise. Native Torch and JAX PEPS stay on their input backend and device.
Select `backend="jax"` on NumPy input for the autodiff reference.

```python
from pepsy.optimizers.peps import PepsTDVP

driver = PepsTDVP(state, hamiltonian, boundary_chi=16, ridge=1e-4)
velocity, info = driver.velocity()
initial, midpoint = driver.step(0.02)
state = driver.get_state()
```

`velocity()` returns the current velocity tensors keyed by site. `step(dt)`
advances the state with explicit midpoint and returns diagnostics for both
velocity solves. Each reports the compressed-state energy, the actual
diagonal shift, and the shifted and unshifted relative residuals. A failed
solve raises before updating the state.

Torch also reports `cg_iterations` and `metric_matvecs` per solve. The
matvec count includes shift estimation and true residual checks. JAX leaves
these counts unset. Pass
`profile=True` on Torch for `boundary_seconds`, `force_seconds`, and
`metric_seconds`. The timings cover frozen boundary and overlap preparation,
force construction, and the metric calls counted in `metric_matvecs`. Profile
mode synchronizes CUDA for those measurements.

Profile mode also reports `gauge_metric_norms` and `gauge_force_overlaps`
for a central horizontal and vertical virtual bond, respectively. Each
probe is a unit-norm coordinate direction $U$ whose full PEPS tangent
vanishes. The values are $\sqrt{U^\dagger S U}$ and
$\lvert U^\dagger g\rvert/\|g\|$. Probe contractions are excluded from the
metric count and timing. A missing or trivial bond gives `None`.

Torch automatically selects a rank-96 Nyström sketch on CPU or CUDA when
the half-boundary cap is at least five, the PEPS has at least
2,048 tensor parameters, and $0 < \mathrm{ridge} \le 10^{-4}$. Pass
`preconditioner_rank=0` for ordinary CG or a positive integer for an explicit
rank. The sketch dampens large modes of the coupled metric inside CG.
The shift and true-residual stopping criterion stay the same. A failed
preconditioned solve retries with ordinary CG. `preconditioner_rank` in the
Torch diagnostics reports the rank of the successful solve. The sketch
uses up to one metric action per rank and stores vectors of the size of the
parameter array. `metric_matvecs` and `metric_seconds` include the sketch
actions. `preconditioner_seconds` includes those actions and sketch setup.

Each solve uses shared ket compression maps with rank
$\lfloor\sqrt{\chi_{\mathrm b}}\rfloor$ per half, rebuilt for each
midpoint stage. Let $|\phi\rangle$ be the compressed ket, $J_A$ its tensor
Jacobian with those maps fixed, $n=\langle\phi|\phi\rangle$,
$E=\langle\phi|H|\phi\rangle/n$, and $P_\perp=I-|\phi\rangle\langle\phi|/n$.

$$
{\color{blue} S U^{\mathrm{vec}}}
  =\frac{J_A^\dagger P_\perp J_A U^{\mathrm{vec}}}{n},
\qquad
{\color{red} g}=\frac{J_A^\dagger(H-E)|\phi\rangle}{n}.
$$

Torch applies $J_A$ by propagating the sum of trial tensor insertions and
applies $J_A^\dagger$ by opening the bra tensors. It caches the ordinary
environments, builds $g$ once per stage, and applies $S$ to each CG trial.
These explicit contractions run under `torch.no_grad()`. The joint shifted
system yields one velocity block per PEPS site.

`get_state()` preserves PEPS bonds, index order, tags, and the input array
backend. Real input is promoted to matching complex precision.
The method fuses all physical legs in each column, so memory grows
exponentially with lattice height.

Set `balance_sweeps=8` to run eight diagonal bond-balancing passes before
each velocity solve. Reciprocal rescaling on the two sides of each virtual
bond preserves the represented PEPS. The ridge and residuals use the
balanced coordinates, while the returned velocity and the integrator use the
input tensor coordinates. The default is zero passes. With `balance_mode="gram"`,
each pass uses an invertible matrix gauge to balance the full bond Grams.
It handles mixing of virtual channels and transports both the warm start and
the fitted velocity through the matrix gauge. At finite boundary rank and
ridge, compare the projected physical velocities of equivalent PEPS gauges
to measure residual gauge sensitivity.

The [XXZ example](../../../examples/peps_tdvp_xxz.py) compares a
$4\times4$ trajectory against exact spin evolution. It exposes
`--backend`, `--boundary-chi`, `--ridge`, and `--balance-sweeps` independently.
The [TFIM quench](../../../examples/peps_tdvp_tfim.py) fixes the initial
state and compares the trajectory and solver diagnostics with an exact
$4\times4$ reference at boundary cap 32.
