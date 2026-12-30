# Belief propagation and loop expansions

The BP namespace contains message-passing, loop-expansion, and partitioned
norm-estimation helpers. It is an advanced extension and is loaded lazily by
the top-level package.

Plain and relay BP report strict residual convergence. If Quimb stops because
its pending-message queue empties while the last residual is still too large,
Pepsy confirms convergence with the remaining iteration budget. The reported
iteration count includes those confirmation sweeps. Explicit rolling-stop
settings remain respected; a rolling stop alone does not imply a fixed point.

Jump to [boundary measurements](#peps-boundary-measurements),
[fermionic PEPO norms](#native-fermionic-pepo-norm-workflow),
[loop-cluster compression](#reduced-loop-cluster-compression), or
[reduced density matrices](#local-reduced-density-matrices).

For a reusable connected-region or sliding-window cover, call
`PatchContract.contract_bp(state)` from the [patch API](boundary/sweeps.md#bp-loop-cluster-contractions).
It runs the same loop-cluster expansion over the plan's patches and returns
the `LoopClusterResult`. Pass a closed graph and `norm="1norm"` for D1BP.

## Grouped-site BP

Use `two_norm_bp(..., method="l2bp")` on a dense network with several
factors per site. For a PEPO acting on a PEPS, one BP node represents
the two factors at a lattice site. The outgoing message on each edge
keeps both layer indices in the bra and ket. L2BP keys messages by
`(source_site_tag, destination_site_tag)`. The default `method="d2bp"`
uses individual tensors and `(index, destination_tensor_id)` keys.

```python
from pepsy.bp import two_norm_bp
from pepsy.boundary import PatchContract

layers = U.apply(state, contract=False, compress=False)
bp = two_norm_bp(layers, method="l2bp", optimize="greedy", tol=1e-8)
plan = PatchContract.from_sliding_windows(state, (2, 2), boundary="bp")
envs = plan.contract_bonds(state, layers=layers, messages=bp.messages)
```

The usual convergence diagnostics, damping, DIIS and `init_messages=bp.snapshot()`
are available. Reuse a snapshot only with the same site tags, layer order
and shapes. For L2BP, a callable `init_messages` receives the dictionary
of newly allocated Quimb message tensors. Return a complete array dictionary
in that leg order. This permits transporting initial densities across
changes of basis. To fit and insert the maps in one call, use
[simultaneous patch compression](optimizers/peps.md#simultaneous-patch-compression).

## Simple-update schedules

`pepsy.bp.gauge_all_simple(tn, ...)` returns a core, separate bond weights
and diagnostics. The standalone default is 20 sweeps with `tol=0`. Set
`max_iterations` for a fixed budget or supply a positive `tol` to stop on
the maximum change of the bond weights. BP checks are optional.

| `schedule` | Execution |
| --- | --- |
| `"sequential"` (default) | Quimb updates one bond at a time in its sweep order. |
| `"parallel"` | NumPy threads update tensor-disjoint bonds. Set `max_workers` to bound the pool. |
| `"batched"` | NumPy, Torch or JAX split compatible dense pairs together. Set `batch_size` to bound the number of pairs per group (default 64). |

The two parallel schedules color the edges once. Every color sees the
updates from previous colors. Both require pairwise bonds. Their finite-sweep
weights can differ from sequential SU. Batching groups pairs by endpoint
shapes, bond axes and dtypes. It uses QR and LQ reductions followed by an
untruncated SVD of the smaller product.

```python
from pepsy.bp import gauge_all_simple

core, weights, info = gauge_all_simple(
    tn, schedule="batched", batch_size=64,
    max_iterations=20, tol=1e-6, equalize_norms=True,
)
print(info["iterations"], info["max_sdiff"], core.exponent)
```

- **Scale tracking** keeps each updated weight at unit Euclidean norm. With
  `equalize_norms=True`, updated nonzero cores also have unit Frobenius
  norm. The removed scale accumulates in `core.exponent` in base ten.
  By default each sweep distributes its scale over the tensors.
- **Bond fusion** combines multiple indices between a pair
  before coloring. Quimb combines their weights by Kronecker product.
  Missing factors are identities. A supplied `gauges` dictionary is updated
  in place, including its keys. Use the returned core with those weights.
  Pass `fuse_multibonds=False` to keep the separate indices. With
  `touched_tids`, fusion only affects pairs touching those tensors.
  The threaded schedule keeps separate indices. Zero sweeps leave
  topology unchanged.
- **Stopping** uses the largest L2 change across weight vectors.
  A new vector or changed dimension gives an infinite residual for that
  sweep. The first comparable residual at or below a positive `tol` stops
  the loop. `tol=0` runs the full budget. The raw split residuals are in
  `info["su_max_sdiffs"]`. Set `bp_tol` to require a BP check as well.

Direct batched JAX sweeps compile automatically. The first call includes
compilation. A fixed-shape scan follows any initial changes to bond ranks
and weight keys. The tolerance check runs on device. Eager calls return
trimmed lists of residuals. Inside `jax.jit`, read the first
`info["iterations"]` entries of the fixed-length histories. Remaining
entries repeat the last residual. Build a local network and local gauge
dictionary inside a traced function to keep its inputs immutable.
Relay, damping, DIIS, BP checks and progress bars use the eager loop.
Custom decomposition options require the sequential schedule.

Use [SU patch boundaries](boundary/sweeps.md#simple-update-boundaries)
to reuse one set of weights across multiple closed scalar covers.

## Sliding partitioned expansion

`sliding_partitioned_expand` contracts a closed, dense NumPy network by
placing complementary projectors $P$ and $Q=I-P$ between ordered layers.
Each tensor ID belongs to one nonempty layer. Bonds may lie within one
layer or connect consecutive layers.

```python
from pepsy.bp import sliding_partitioned_expand

result = sliding_partitioned_expand(
    scalar_tn, layers, max_width=4, max_peak_entries=8_388_608,
)
for level in result.levels:
    print(level.width, level.estimate, level.contractions, level.peak_entries)
```

At width $w$, the expansion retains all terms whose runs of $Q$ seams
span at most $w$ layers. Runs are summed using local slab matrices. The
number of slabs at fixed $w$ grows linearly in the number of layers, and
the cost of a slab still depends on its dimensions and contraction path.
The full-width endpoint evaluates the exact scalar. With a live-entry
limit the result reports completed widths and `blocked_width` if the next
width exceeds the budget. An undersized budget at width one raises
`CompressionBudgetError`. Estimates may be signed or complex. Use
`strip_exponent=True` for a mantissa and base-ten exponent.

The default projector uses uniform product caps and needs no BP messages.
For custom modes, pass `projectors={cut: PNESeamProjector(left, right)}`.
Cut `1` follows the first layer. Each side maps every bond on that cut to
an array of shape `(rank, bond_dimension)`. Each row of these factors
defines one product mode across the seam. The implementation inverts the
mode overlap to form the projector. The contraction is bilinear, so
supply any complex conjugation in the caps. A rank-one vector is accepted
for each bond. The [scaling example](../../examples/patch_window_scaling.py)
constructs both rank-one oblique caps from a finite BP snapshot and
BP-free rank-two caps for the ordered spin cases.

Pass `sweep_orders` to offer local paths obtained by restricting known
global tensor-ID orders to each slab. The result reports estimated tree
FLOPs and live entries and the elapsed time for the completed series.
These estimates cover the slab contraction trees. They exclude the cap
absorption and small-matrix recurrence. For arbitrary PNE bond
partitions, use `partitioned_expand` or `recursive_partitioned_expand`.

## PEPS boundary measurements

`compute_boundary_expectation` separates compression `method` from measurement
`route`. `mode` remains a compatibility alias for `method`; conflicting
explicit values raise. `route="boundary"` is the default. Newer Quimb builds
also support `route="envs"`, with a route-appropriate compressor such as
`method="direct"`; older builds reject that explicit route. Pepsy adapts
Quimb's legacy `mode` and modern `method` keywords by capability.

`normalized=True` divides each term by its local norm; `False` returns raw
expectations. `return_all=True` returns a dictionary of those scalars. Use
`normalized="return", return_all=True` for `(numerator, norm)` pairs. With
`return_all=False`, `"return"` produces the sum of normalized expectations.
These results now have the same format on legacy and current Quimb.

A single row or column uses exact operator-inserted contractions without
building a full state vector or dense reduced density matrix. It needs no 2D
boundary truncation, so `max_bond` and boundary cutoffs do not affect this
case. Precomputed 2D plaquette environments cannot be used for this route.


## Native fermionic PEPO norm workflow

Native fermionic PEPOs can be evolved with `gate_simple`, including its
simple-update gauge dictionary, and their Frobenius norm can be measured with
`PEPO.norm()`. The D2BP loop-cluster route accepts the evolved PEPO directly:

```python
from pepsy.tensors import Fermion, OneDMap
from pepsy.operators.gates import gate_simple
from pepsy.bp import loop_cluster_expand

pepo = fermion.to_pepo(
    terms,
    Lx=2,
    Ly=2,
    mapper=OneDMap(2, 2, mode="snake-row-major"),
    fermionic=True,
)
gauges = {}
pepo.gauge_all_simple_(gauges=gauges, progbar=False)
pepo = gate_simple(
    pepo,
    fermion.hopping_gate(0.001, t=1.0).H,
    where=((0, 0), (0, 1)),
    gauges=gauges,
    inplace=False,
)
norm = pepo.norm()
correction = loop_cluster_expand(pepo, gloops=2, norm="2norm")
```

This path preserves native `U1`, `U1U1`, and `Z2` tensors. Simple-update
gauges are used by `gate_simple`; D2BP recomputes its own norm messages. The
`norm="1norm"` gauge route requires a closed scalar tensor network, so it is
not the direct route for an open PEPO with ket/bra physical indices.

For loop-cluster runs, `gloop_opts` forwards generalized-loop generation
controls supported by the installed Quimb version. This is useful for
selecting a maximum loop size or overlap policy while keeping the existing
`gloops=None` and integer-cutoff defaults unchanged:

```python
correction = loop_cluster_expand(
    scalar_tn,
    gloops=None,
    norm="1norm",
    gloop_opts={"max_size": 6, "join_overlap": 1},
)
```

For `norm="1norm"`, `autoreduce=True` prunes dangling tree branches only
after a converged BP solve. With `run_bp=False` or an unconverged solve,
the expansion and subsequent `result.expand(gloops)` calls retain whole regions.
This also applies to `norm1_gloop_expand` with frozen gauges. With
`combine="sum"`, each fully pruned region still contributes its signed
inclusion–exclusion count before the overall BP scale is restored.

## Reduced loop-cluster compression

Reduced bond preparation initializes backend dispatch before the QR splits.
Torch inputs retain their device and gradient tracking even when a NumPy
contraction has already initialized Autoray.

### Centered six-site gate updates

Use Quimb's loop-union selector for the **3×2 patch** around a horizontal
bond (and its rotation around a vertical bond). Cutoff four selects both
plaquettes sharing that bond. At a lattice edge, only the available plaquette
is retained. Graph radius one instead selects eight sites; enabling fill-in
there gives twelve. These selection controls are separate from an expansion
cutoff or retained bond dimension.

For a **twelve-site 4×3 patch**, use `cluster_mode="graphdistance"`,
`base_radius=1`, `fillin=True`. In the bulk this selects three rows and
four columns around a horizontal bond, rotated for a vertical bond. Patches
are clipped at open edges. Only the two active tensors are fitted; the
remaining tensors supply the environment. This selection is available in
both `gate_loop_cluster` and `PreparedLoopClusterUpdate`.

```python
from pepsy.bp import ContractionPlanCache
from pepsy.operators import gate_loop_cluster
from pepsy.tensors import build_optimizer

optimizer = build_optimizer(parallel=False, progbar=False)
plans = ContractionPlanCache()
core, updates = gate_loop_cluster(
    core, gates, gauges=gauges, input_mode="su_core",
    max_bond=6,
    cluster_mode="loopunion", base_radius=4, fillin=True,
    max_loop_size=0,  # direct base-cluster contraction
    psd_project=False,
    optimize=optimizer, plan_cache=plans,
    als_opts={"solver": "quimb", "max_iterations": 10,
              "tol": 1e-8, "monitor_convergence": True},
    inplace=False, return_results=True,
)
```

Here `core` and `gauges` are an existing SU representation. The gate-stream
wrapper updates the gauge dictionary to match its returned core; use a copied
dictionary when retaining the old representation. For a dense PEPO, give
`which="upper"` / `"lower"`, or entries `(gate, where, side)`. One-site gates
use the native nontruncating route. PEPO operator legs remain separate in the
returned core; their fusion is private to the reduced pair. Lower-leg gates
implement $O G^T$, so pass $G^T$ once when the intended action is $O G$.
One-sided native fermionic PEPO gate updates are explicitly unsupported here.

One-sided dense PEPO gate updates now choose the QR/LQ grouping from `which`:
only the acted physical leg stays in the reduced factors, and the untouched
leg stays on Q and traces into the environment. No separate index-moving
operation is needed. Prepared replay and the ordinary gate wrapper use the
same grouping. `prepare_reduced_bond_pair(..., which="upper"|"lower")` exposes
it directly. The preparation default `which=None` retains both legs for
gate-independent compression; explicit `which="both"` also retains both.
Joint upper/lower full-update fits keep both legs, fused privately, and use
one target and one fit. Sequential gate streams retain their separate
truncations unless the user opts into adjacent pairing below.
The lower-level `apply_reduced_loop_cluster_gate` also accepts
`which="both"` with `(upper_gate, lower_gate)` for one joint fit. To apply
$GOG^\dagger$, use `(G, G.conj())` under the existing lower-leg transpose
convention. Stream wrappers retain separate fits by default. To request a
joint entry, use:

```python
# Native lower convention: this pair represents G O G.H.
core = gate_loop_cluster(core, [((G, G.conj()), sites, "both")],
                         gauges=gauges, max_bond=D)
plan = PreparedLoopClusterUpdate(core, [(sites, "both")], max_bond=D)
# plan.apply(..., [(G, G.conj())], gauges=gauges) uses one environment/fit.
```

Alternatively pass `fuse_pepo_legs=True` to either wrapper/plan to pair only
**adjacent opposite-leg gates on the same bond**. The second gate's site
ordering is aligned to the first. No gate moves, and a one-site gate,
another bond, a same-leg action or an `apply(start, stop)`/call boundary
prevents pairing. Automatic pairing currently requires prepared
`batch_size=1`. Explicit joint entries also work without automatic pairing.

The callback uses the last original zero-based entry index for each fit;
`result.su_info['original_steps']` retains one-based input positions. Prepared
`info` distinguishes `physical_gate_actions`, `pair_updates` and
`joint_pair_updates`. Joint fits change where truncation occurs, so their
finite-bond result need not equal two separate fits.

Every pair update contracts current tensors and SU boundary weights into
the reduced environment, runs ALS, and extracts only the active diagonal
gauge locally. Gauge extraction restores the two full endpoint factors and
includes full exterior SU weights before QR/LQ and the bond-sized SVD.
Those weights are removed on their support afterward. An SVD of the bare
reduced ALS factors preserves the state but gives incorrect SU boundary
spectra; on an untruncated tree the corrected gauges reproduce the independent
Schmidt spectrum. No whole-network gauging or pair-sized matrix is needed.
Contraction-plan keys retain operand order because Cotengra trees label their
leaves by position. `psd_project=False` keeps Hermitianization without computing
or clipping the environment spectrum; `raw_min_eigenvalue` is then `None`.
Torch/CuPy local solves remain in their backend even above Quimb's
automatic dense-solve threshold. No physical-identity-expanded metric is
materialized by the default Quimb route.

The left QR and right LQ expose reduced virtual dimensions $r_L,r_R$.
One patch contraction gives the four-index environment, then Hermitianization:

$$
{\color{blue}N_{\rm env}}\in\mathbb C^{r_L\times r_R\times r_L\times r_R},
\qquad N\leftarrow (N+N^\dagger)/2.
$$

As a matrix its shape is $(r_Lr_R)\times(r_Lr_R)$. Physical indices remain
in the target $T_{a p q b}$ and contribute implicit identity factors to the
metric; they are not stored in $N_{\rm env}$. For uniform bulk bonds $D$,
acted physical dimension $d_a$ and spectator dimension $d_s$ on Q,
$r\leq\min(d_sD^3,d_aD)$. A one-sided qubit PEPO gate has $d_a=d_s=2$;
joint upper/lower reduction has $d_a=4,d_s=1$. At bulk $D=6$ these give
$r=12$ versus 24, and sixteen times fewer target/environment entries.
The environment is recomputed once per pair update and reused within ALS.
The selected outer subspaces can change finite-bond fit errors; smaller
arrays do not establish better physical accuracy or full-run throughput.
`apply_reduced_loop_cluster_gate` and `gate_loop_cluster` accept
`materialize_physical=False` to skip the separate gauge-inserted physical
snapshot when only the updated SU core/gauges and scalar diagnostics are
needed. Then each result has `physical_tn=None`. The default remains `True`.
Reconstruct a physical network explicitly from a copied core and its gauges
when needed; skipping the snapshot does not change the numerical update.
Long-running streams should set `strip_exponent=True` (or call public
`pepsy.operators.renorm_gauge` manually after each pair). It moves the positive gauge
RMS scale into `tn.exponent`, preserving the represented amplitude while
preventing scalar gauge magnitudes from overflowing local contractions.
Dense Torch gate streams retain their tensor/gauge devices. A November 5
profiling audit found and removed an older `to_dense()` feature-detection
branch that silently converted dense Torch inputs to NumPy; verify actual
tensor devices when assessing historical GPU-labeled runs.

`plan_cache` retains topology/shape-dependent contraction trees; it never
retains environment values. Explicit BP boundary messages describe one state
snapshot and must be refreshed as that state changes. The base-patch options
also reach `compress_reduced_loop_cluster`,
`su_cluster_reduced_update_problem`, and `loop_cluster_reduced_update_problem`.

This is a direct finite-cluster approximation with SU/BP exterior closure.
It is distinct from the explicit cut-edge $P+Q$ series below. Package readiness
does not establish stability or convergence of a long χ6 trajectory.

For a complete Eli-circuit replay, use the downstream
[current six-site command](https://github.com/rezaquant/pepsy_examples/blob/main/experiments/mps_magnetization/benchmark/eli_global_cost/RUNBOOK.md#current-six-site-cluster-update).
That runner calls this public API and moves each active gauge's RMS scale
into the network exponent after every pair. Its scalar trace estimate
defaults to **boundary MPS with cap 3χ**. This is an example-workflow policy;
`gate_loop_cluster` itself constructs local updates and computes no global
trace cost. Use Pepsy `9e57d5e` or later for the corrected exterior-weighted
gauges and operand-order cache keys.

For the first-pass local full-update style compression, use
`compress_reduced_loop_cluster`. It selects the active bond, fills a finite
cluster by `max_distance`, closes its cut bonds with either SU vectors or
directed D2BP matrices, and solves the reduced `L/R` problem. This works
for ordinary Quimb PEPS and PEPOs backed by NumPy, Torch, JAX, or CuPy arrays
where the selected Quimb contraction and linalg operations support that
backend. Tensor-shaped intermediates remain native; no compression step
converts the network to NumPy. For a PEPO, Quimb's lower and upper physical
legs are fused only on the private reduced-update copy and restored before the
result is returned. Pass messages from a separately solved `two_norm_bp` run
without first changing the tensor network into an SU gauge:

```python
from pepsy.bp import compress_reduced_loop_cluster, two_norm_bp

bp = two_norm_bp(peps, max_iterations=1000, tol=1e-10)
result = compress_reduced_loop_cluster(
    peps,
    where=((0, 0), (1, 0)),
    boundary_messages=bp.messages,
    max_bond=chi,
    max_distance=1,
    inplace=False,
)
```

If neither boundary data source is supplied, the helper runs a fresh D2BP
solve automatically. Use `run_bp=False` only for a system-covering cluster or
when an unresolved-boundary error is intentional. With `input_mode="auto"`, a
supplied SU gauge mapping means that `tn` is an SU core; set
`input_mode="physical"` when `tn` already contains the gauge factors and the
vectors should be used only as diagonal closures.

Set `regauge=True` to extract the active bond's diagonal gauge by local
QR/LQ and SVD after truncation; the default returns the compressed physical
network without extracting a gauge. Exterior SU gauges and spectator core
tensors remain unchanged. Set
`max_loop_size>0` to add the open-leg loop-cluster correction on top of the
finite base cluster. For the paper's total-region convention, use
`max_cluster_size=...`; it includes the active/base support and is mutually
exclusive with a nonzero `max_loop_size`. `tree_reduction=True` (the default)
prunes tree-like intersection appendages to the protected active/base support,
matching the fixed-point tree reduction in Algorithm 1. Set it to `False` only
when auditing the un-reduced inclusion-exclusion regions. Supplied D2BP
boundary messages are Hermitian/PSD projected by default
(`message_psd_project=True`); set `message_psd_project=False` only for
diagnostic raw-message experiments.

When a fresh D2BP solve is requested, `bp_convergence` controls an unfinished
solve: `"ignore"` keeps the historical behavior, `"warn"` emits a
`RuntimeWarning`, and `"raise"` stops before the reduced pair is built. The
selected policy and BP diagnostics are available as `pair.bp_info`.

For a cutoff sweep, reuse the topology-only loop geometry. A prepared
`ReducedBondPair` owns a cache automatically, or an explicit
`ReducedLoopClusterCache` can be precomputed at the largest desired cutoff:

```python
from pepsy.bp import ContractionPlanCache, ReducedLoopClusterCache

cache = ReducedLoopClusterCache()
plans = ContractionPlanCache()
cache.precompute(pair, max_loop_size=10)
for gloops in (0, 4, 6, 8, 10):
    problem = loop_cluster_reduced_update_problem(
        pair,
        identity,
        max_loop_size=gloops,
        loop_cache=cache,
        plan_cache=plans,
    )
```

This reuses Quimb's `gen_gloops` results for all lower cutoffs and caches the
`gen_region_counts` inclusion-exclusion regions. For repeated contractions of
the same topology, pass a `ContractionPlanCache` as `plan_cache` to
`loop_cluster_reduced_update_problem`, `compress_reduced_loop_cluster`,
`apply_reduced_loop_cluster_gate`, or `gate_loop_cluster`; it reuses the
topology-only Cotengra trees while still contracting current tensor values and
boundary messages. Inspect `cache.snapshot()` for `plans`, `hits`, and
`misses`. Large cutoffs can still have combinatorially many regions.

The current reduced open metric uses the additive operator-valued ansatz
`N_red ~= sum_C c_C N_C`. The paper's product combination is reserved for
scalar cluster observables; it is not silently applied to a matrix-valued
reduced update. This additive choice is an implementation approximation, not
a theorem obtained by differentiating the paper's scalar product formula.
The returned loop problem records the choice as
`problem.combination == "additive"`; derive and validate a parameter-dependent
objective separately if a Hessian-level justification is required.

The solver options accept `solver="auto"` (the default), `solver="quimb"`,
`solver="torch"`, `solver="autodiff"`, `solver="qr"`, or `solver="normal"`, plus a relative
`regularization` value. The autodiff route uses Quimb's public autodiff
fitter after factorizing the reduced open environment, so it retains the same
weighted objective without converting tensors to NumPy.
The automatic and explicit Quimb modes use Quimb's public
`tensor_network_fit_als` with prebuilt open-leg `tnAA`/`tnAB` overlap networks;
QR mode is the regularized dense fallback, and automatic mode falls back to
normal equations for an indefinite diagnostic metric. For repeated bond
dimensions, build one reduced problem and reuse it with `solve_reduced_als`
rather than rebuilding the environment. Reduced problem builders retain the
open Quimb environment directly, so native ALS does not first form the full
`N_red` matrix. The `.metric` and `.linear_term` attributes are lazy dense
compatibility views; accessing them, or selecting a dense solver, materializes
the physical-identity-expanded metric. Native Symmray compression stays
block-sparse through the graded SVD adapter; use `solver="auto"` or
`solver="quimb"` there. Dense QR/autodiff refinement is intentionally not
available for native arrays because it would flatten charge sectors.

### Open patch ALS

Use the [open PEPS example](boundary/sweeps.md#open-peps-environments) to
prepare a pair and a matching SU or D2BP cover. A single cluster and a
sliding cover use the same adapter.

```python
from pepsy.bp import ReducedEnvironmentUpdateProblem, solve_reduced_als

problem = ReducedEnvironmentUpdateProblem.from_patches(pair, gate, plan)
solution = solve_reduced_als(problem, max_bond=4, max_iterations=6)
cost = problem.cost(solution.theta())
```

The adapter uses the original reduced tensor to normalize every regional
environment, then applies the gate to form the fit target. Pass `which` for
a one-sided dense PEPO gate. The physical identities remain implicit.
The solution contains local factors. Installing them and updating the
external weights are separate operations. Refresh the pair and its boundary
data after changing the state. The existing loop-cluster builder retains
its own additive convention.

### Dense Torch ALS and local fidelity

For dense Torch PEPS/PEPOs, opt into `als_opts={"solver": "torch"}`.
This contracts the open environment directly, batches physical indices as
multiple RHS columns, and avoids rebuilding tensor networks for each sweep.
Local Cholesky solves run only with a conservative certificate that the
reference relative eigenvalue floor is inactive and a small solve residual.
Other matrices use the reference Hermitian eigensolve and relative clipping.
QR/LQ balancing, rank, tolerance and complete-sweep stopping are retained.
`solution.solver_report` counts Cholesky and spectral solves. This path requires
the retained open environment; explicit dense metric/linear overrides,
regularization and other solver-specific options are rejected.
The default `solver="auto"` still selects Quimb.

Set `als_opts={"random_restarts": 1, "restart_seed": 7}` in
`gate_loop_cluster`, `apply_reduced_loop_cluster_gate`, or
`compress_reduced_loop_cluster` for **two ALS trials**: the usual SVD start
and one independent random factor pair. Supplied `initial_factors` replace
the first start. Each trial uses the same target, environment, rank, solver
and iteration budget; retain the lowest finite actual weighted residual.
The default `random_restarts=0` keeps the single-start path. The nonnegative
integer `restart_seed` is reset for each local fit without changing global
random streams. Additional restarts increase fitting work; the environment
is constructed once. Dense Quimb, Torch, QR and normal ALS support this
option; native Symmray and autodiff reject it rather than changing solvers.

`solution.solver_report["restarts"]` records the selected zero-based trial,
per-trial costs and convergence, and `total_iterations` across trials when
iteration counts are available. Unmonitored solvers can report `None`.
The solution's regular iteration/fidelity fields describe the selected fit.
`LoopClusterUpdateTracker` retains this metadata as `als_restarts` per row.
These trials check initialization sensitivity within the selected local
environment; they do not certify its accuracy or global optimality.

`torch_backend="aot_eager"` inside `als_opts` optionally captures contraction
kernels and their backward, using the same version-sensitive Torch AOT
interface as prepared simple update. Shapes/devices/gradient/autocast signatures have
separate bounded cached charts. Rank selection, conditioning checks, QR/LQ,
stopping and environment construction stay outside capture. Inductor is
unsupported. Use `torch_backend=None` for eager execution; compilation has
startup costs and does not guarantee a speedup for sequential cluster ALS.

`measure_fidelity=True` adds these `ReducedALSSolution` fields:
`local_fidelity`, `local_infidelity`, and `fidelity_status`. With the selected
local environment $N$ and fitted/target reduced tensors $x,t$,

$$
{\color{blue} F_{\rm local}} =
\frac{|\langle x|N|t\rangle|^2}
{\langle x|N|x\rangle\langle t|N|t\rangle},
\qquad I_{\rm local}=1-F_{\rm local}.
$$

This preserves complex overlap and removes overall phase and amplitude.
Nonfinite/nonpositive norms or a fidelity outside its physical range return
`None` with an explanatory status; only roundoff above one is clipped.
Torch ALS reuses the weighted target and final weighted residual, adding
scalar inner products and host scalar transfers. Other solvers evaluate the
needed local contractions when requested. No global readout is performed.
Fidelity is disabled by default.

For scalar tracking across gate-stream chunks:

```python
from pepsy.bp import LoopClusterUpdateTracker
from pepsy.operators import gate_loop_cluster

tracker = LoopClusterUpdateTracker()  # keep_records=False for totals only
core = gate_loop_cluster(
    core, gates, gauges=gauges, max_bond=6,
    cluster_mode="loopunion", base_radius=4, fillin=True, max_loop_size=0,
    psd_project=False, strip_exponent=True, tracker=tracker,
    als_opts={"solver": "torch", "max_iterations": 10, "tol": 1e-8,
              "monitor_convergence": True, "torch_backend": None},
)
rows = tracker.records
totals = tracker.summary()
```

A tracker enables fidelity measurement unless explicitly disabled in
`als_opts`. It records one row per two-site fit, retains no tensor networks
or device arrays, and can be reused across chunks; `reset()` starts a new
trajectory. One-site gates have no truncation record. The accumulated product
$\prod_j F_{{\rm local},j}$ is a heuristic diagnostic, **not global fidelity
or an error bound**. Any unavailable local fidelity makes that product `None`.

For dense Quimb, Torch, QR, and normal ALS, `monitor_convergence=True` opts into
complete-sweep stopping and fills `ReducedALSSolution.iterations`, `converged`,
and `termination_reason`. The stopping criterion is squared residual divided
by target norm at most `tol`, or absolute complete-sweep cost change divided
by target norm at most `tol`. Zero tolerance requests the full iteration
budget. The monitored Quimb route reuses the same open overlap networks and
regauges with QR/LQ between public Quimb ALS sweeps. It records a cost per
sweep; QR/normal also retain their half-sweep measurements. The default
unmonitored behavior is unchanged, with these status fields set to `None`.
Monitoring is unavailable for autodiff and native Symmray's graded-SVD route.

`ReducedALSSolution.target_norm` retains the Python scalar already computed
by dense Torch (including batches), Quimb, or monitored QR/normal ALS.
It is `None` when that solver did not record it. Logging can reuse it without
contracting the target again. This scalar describes the solved problem;
`problem.target_norm` still recomputes from current tensors after mutations.

Dense ALS also accepts `initial_factors=(left, right)` instead of restarting
from a target SVD. Shapes are `(left_dim, physical_left, rank)` and
`(rank, physical_right, right_dim)`, with matching backend, dtype and device.
The fit retains that rank, bounded by `max_bond`, and copies the supplied
arrays. Quimb, Torch, QR and normal ALS support this; autodiff and native symmetry
require the default initializer. Two-site PEPS/PEPO full update uses this
to pass its chosen SVD, environment-gauged or SU warm start into ALS.

For explicit dense diagnostics, use `problem.dense_metric()` and
`problem.dense_linear_term()`. Direct problem builders also accept
`materialize_metric=True`, but this is unnecessary for the native Quimb path.
All reduced problem builders Hermitianize and PSD-project the smaller open
environment by default. `problem.raw_min_eigenvalue` and
`problem.clipped_eigenvalues` expose the projection diagnostics. With
`psd_project=False`, only Hermitianization runs: no diagnostic eigensolve,
`raw_min_eigenvalue=None`, and zero clipped eigenvalues.
The builder return types share the `ReducedUpdateProblem` type alias for
annotations. `ReducedEnvironmentUpdateProblem(pair, environment, target)`
also accepts an externally contracted reduced environment, such as the checked
boundary-MPS environment used by `PepsOptimizer` two-site updates. It does not
claim an exact environment or run BP. Supply a labeled Quimb tensor or a
native backend array ordered `(ket_left, ket_right, bra_left, bra_right)`.
Raw Torch arrays retain their environment gradients; array `.data` is not
used to unwrap them. The shared `solve_reduced_als` result
reports `solver="quimb"`, `"torch"`, `"qr"`, or `"normal"` on those dense routes;
other routes retain `None` when no route diagnostic is available.
With `tree_reduction=False`, the full-system `max_cluster_size` cutoff is an exact small-system
oracle (up to the requested Hermitian/PSD projection), so a practical
convergence study compares a ladder of total cutoffs against
`exact_reduced_update_problem(..., psd_project=False)` and reports the open
environment norm error before solving ALS.

The reduced-update message keys are `(bond_index, destination_tid)`, matching
Quimb's D2BP layout. Messages are copied at preparation time and each directed
pair is normalized with Quimb's message convention before use. They are not
refreshed after a gate; rerun D2BP before another update if the fixed-point
environment needs to track the changed state.

For compatibility with gate streams, `apply_reduced_loop_cluster_gate` and
`gate_loop_cluster` accept the same closure semantics for adjacent two-site
updates: `input_mode`, fresh-BP controls, PSD message handling, and contraction
cost budgets are forwarded through the wrapper.

After restoring endpoint factors $L,R$ with full exterior SU weights,
the gate helpers compute

$$
L=Q_L A,\qquad R=B Q_R,\qquad
AB=U\,{\color{blue}S}\,V^\dagger,
\qquad {\color{purple}\Lambda_{\rm new}}=S.
$$

The new active gauge retains its full amplitude. The two core tensors are reconstructed from
`Q_L U` and `V† Q_R`, removing the full exterior SU weights used in
that split. Exterior gauges stay fixed; no
`gauge_all_simple` sweep runs at initialization or after a gate. Missing
initial gauges are identity vectors. Physical/BP inputs receive identity
gauges on the other bonds; boundary-only gauge values are not absorbed into
that output representation. Zero exterior weights use a support pseudoinverse.
The local spectrum is an SU representation choice, not an exact Schmidt
spectrum for a loopy network. Legacy `regauge_opts` entries `max_iterations`
and `tol` are deprecated and ignored with a warning; other entries are rejected.

Pass the same `ReducedLoopClusterCache` through repeated updates of one
active bond with `loop_cache=cache` to reuse generalized-loop geometry. The
cache is topology-only; each update still rebuilds contractions and uses the
current tensor values and boundary messages.

Pass `cost_check=True` to expose Cotengra's `flops_log10` and
`peak_memory_log2` estimates. Supplying either `max_flops_log10` or
`max_peak_memory_log2` enables preflight automatically; an over-budget
contraction raises `CompressionBudgetError` before tensor values are
contracted. `on_budget="warn"` additionally emits a warning, while
`on_budget="ignore"` reports and continues.

### Prepared ordered PEPO cluster replay

`PreparedLoopClusterUpdate` prepares a fixed ordered schedule for dense
complex64/complex128 Torch qubit PEPOs. It binds one-/two-site gate selectors,
one-site axis permutations, selected cluster geometry and shape-specific
Cotengra contraction programs. Programs receive **fresh** QR factors,
spectator tensors and SU boundary weights on every pair update. No numerical
environment, messages or fixed-point values are reused.

```python
from pepsy.bp import LoopClusterUpdateTracker, PreparedLoopClusterUpdate

# schedule entries: (tuple_of_sites, "upper", "lower", or two-site "both")
plan = PreparedLoopClusterUpdate(
    core, schedule, max_bond=6, max_iterations=10, tol=1e-8,
    psd_project=False, torch_backend=None, max_peak_memory_log2=28,
)
tracker = LoopClusterUpdateTracker(keep_records=False)
core = plan.apply(core, gate_bank, gauges=gauges, start=0, stop=first_slice_end,
                  tracker=tracker)
core = plan.apply(core, gate_bank, gauges=gauges, start=first_slice_end,
                  tracker=tracker)
counts = plan.info
```

Pass `random_restarts=1, restart_seed=7` to the constructor for SVD plus
random ALS trials. This also works with integer or automatic cluster batches:
each trial retains the batch kernels, and each member selects its own winner.
The target/environment is shared across trials; recorded local fidelity and
gauge extraction use only the selected factors.

The package default retains the six-site loop-union patch. Pass
`cluster_mode="graphdistance", base_radius=1, fillin=True` to prepare the
rotated twelve-site 4×3 rectangle. `plan.info` records the resolved selector;
batch read footprints and contraction programs use that same selector.

`gate_bank` covers the complete schedule; `[start:stop]` selects each source
slice without reordering; fits remain separate unless `fuse_pepo_legs=True`.
Pairing cannot cross a slice boundary. Arrays and mutable SU gauge vectors
must match the plan's Torch device and precision. Lower-leg gates retain the
native $O G^T$ convention: transpose each intended right-applied matrix once
before forming the bank. Source barriers, all pair truncations, ALS stopping,
endpoint QR/LQ and final local SVD extraction remain the ordinary reduced
algorithm. Every pair moves its gauge RMS into the network exponent.

`step_callback(index, result)` receives the original zero-based gate index;
one-site gates have `result=None`. `return_results=True` returns
`(core, tuple_of_pair_results)`; otherwise full results are not accumulated.
Pass `materialize_physical=False` to omit each pair's separate `physical_tn`
snapshot while retaining its problem, solution and scalar diagnostics.
The default `True` preserves physical snapshots for existing callers.
`inplace=False` copies the input core while updating the supplied gauge map,
as in the ordinary gate-stream API. Trackers can span multiple slices.

Bond growth generates a new contraction program. The default cache retains
at most 512 programs and their trees; set `max_programs` to change that limit.
`plan.info` reports program hits/misses/evictions, geometry plans and operation
counts. The plan retains no evolving state or gauge arrays. Topology, index
order, operator dimensions, dtype and device changes require a new plan.
Boundary weights remain checked for finite, real, nonnegative values; one
combined device verdict replaces separate synchronizations for each cut bond.

Optional `torch_backend="aot_eager"` captures the shared ALS kernels. The
prepared environment uses Cotengra's generated Torch contraction program;
one separate AOT graph per lattice bond would churn the shared capture cache.
Prepared replay keeps update commits in input order and does not batch
independent networks. Native symmetry, directed messages and added loop
corrections retain the ordinary `gate_loop_cluster` route.

For an experimental batch of independent updates in the same network, set
`PreparedLoopClusterUpdate(..., batch_size="auto")` to discover ready groups,
or choose an integer cap such as `batch_size=4`. The default `batch_size=1`
retains sequential execution. An explicit integer groups consecutive gates
only. Its batches require disjoint complete patches and matching environment
programs/shapes.
Gate endpoints alone are insufficient: another update must not change a
spectator in the local metric. One-site gates, overlaps, incompatible shapes
and each `apply(start=..., stop=...)` boundary end a consecutive batch.

`"auto"` uses the actual lattice topology and gate read/write footprints to
look ahead for compatible independent clusters. A later fit may cross an
earlier action only when neither action writes a tensor read by the other.
The selected clusters have disjoint complete patches. Independent one-site
actions and incompatible shapes may be skipped; their dependencies still
constrain all later candidates. Other ready groups can run while a previous
lookahead result waits for its original commit position. Every `apply`
boundary remains a barrier, and mutations/callbacks retain original order.

Automatic width is bounded by the pair count, lattice size divided by the
smallest scheduled patch, and a preparation cap of 16. Lookahead examines at
most `max(64, 8 * number_of_site_tensors)` actions within the current call.
Current operand shapes/ranks, the explicit contraction cost limits, and an
estimated working-memory allowance reduce the width further. The estimate
includes full-network preparation snapshots as well as local contractions
and ALS buffers. On CUDA the allowance is at most 2 GiB and one quarter of
currently free device memory; on CPU it is at most 512 MiB and one eighth of
available host memory. Available memory is refreshed while groups remain
pending. Auto falls back to individual updates when no batch fits. This is
a bounded heuristic, not a globally optimal schedule or a memory guarantee.

Eager Torch batches the environment contractions, initial SVD, ALS equations,
guarded local solves and inter-sweep QR/LQ. Each pair keeps its own rank,
spectral fallback and stopping decision. Pair preparation and final local SU
gauge extraction remain sequential. Output mutations, exponent changes,
tracker records and callbacks are committed in original order; unrelated
gauges from earlier members survive the merge. Callbacks are observational:
they must not modify tensors, gauges or later gates already prepared in a batch.
Integer batching above one and `"auto"` currently require eager Torch.
`info` reports `cluster_batches`, `batched_pair_updates`, `largest_batch`,
`lookahead_pair_updates`, `batch_histogram` and the configured `batch_size`.
Auto also reports `auto_batch_limit`, `auto_workspace_bytes` and the latest
`auto_estimated_member_bytes`, so actual opportunities and chosen widths are
inspectable. The [auto scheduling record](../development/notes/2026-11-05-auto-cluster-batches.md)
contains correctness checks, real-stream opportunity counts and bounded timings.

The contraction preflight includes the simultaneous batch workspace and total
batch FLOPs. It estimates contraction intermediates, not total process memory;
ALS buffers and retained results also consume memory. Larger batches can be
slower or consume substantially more memory. The
[bounded measurement](../development/notes/2026-11-05-independent-cluster-batches.md)
uses synthetic disjoint patches and is separate from whole-trajectory speed.

Torch reduced-state copies preserve the singular-value graph through SU
gauges. This matters for derivatives of the returned physical operator over
multiple gates: a detached gauge copy can preserve values while dropping part
of the derivative. Gate and gauge gradients are checked against finite
differences with native/stabilized linear algebra on supported charts.

## Selected-bond PEPS/PEPO compression

When there is no gate and one particular virtual bond should be reduced, use
`compress_bond_cluster`. It fills a cluster around that bond, contracts the
cluster to a four-leg `B_reduce` environment, and optimizes only the two maps
on the selected bond:

```python
from pepsy.bp import compress_bond_cluster, two_norm_bp

bp = two_norm_bp(peps, max_iterations=1000, tol=1e-10)
result = compress_bond_cluster(
    peps,
    where=((0, 0), (1, 0)),
    boundary_messages=bp.messages,
    max_distance=1,
    max_bond=chi,
    steps=20,
)
compressed = result.compressed
```

The same helper can run fresh D2BP when `boundary_messages` and `gauges` are
omitted:

```python
result = compress_bond_cluster(
    peps,
    where=((0, 0), (1, 0)),
    max_bond=chi,
    bp_opts={"max_iterations": 1000, "tol": 1e-10},
    cost_check=True,
)
```

`result.bond_maps[result.bond_ind]` contains the fitted `(L, R)` pair with
shapes `(D, chi)` and `(chi, D)`. These are ordinary rectangular variational
tensors; no isometry, orthogonality, or adjoint constraint is imposed. The
endpoint and spectator site tensors are fixed, and no QR/LQ split or gate is
used. All other virtual bonds are unchanged.

After ALS, Pepsy refactors `L @ R` with Quimb's public
`qtn.decomp.array_split(..., absorb="both", renorm=0)` convention, matching
the factor-balancing used by `D2BP.compress`. This removes the arbitrary ALS
internal gauge while preserving the fitted product; it does not force either
map to be isometric and it does not apply the BP message matrices a second
time. Those messages already define `B_reduce`. It then applies a reciprocal
scalar gauge to the two fitted maps using their ordinary Frobenius norms:

```text
a = Tr(L† L),           b = Tr(R R†)
c = (b / a) ** 1/4
L <- c L,               R <- R / c
```

Thus the two Frobenius map norms are equal while `L @ R` is unchanged. This
is a gauge balance, not independent unit-trace normalization
of `L` and `R`; independent normalization would change the inserted PEPS
state by a scalar. The diagnostic `result.normalization` reports the gauge
scales, the before/after Frobenius squared norms, the Quimb message-pair
convention used by the environment, and the relative product reconstruction
error. The ordinary path
uses only this local normalization; it does not contract the full network. The
legacy `preserve_norm=True` option explicitly requests expensive full-network
norm matching. `preserve_norm=False` and `compute_fidelity=False` are the
defaults. `messages_applied_to_maps=False` is intentional: the messages already
weight `B_reduce`; they are not applied to `L, R` a second time.

The default `init="bp_messages"` uses the two selected-bond D2BP message
matrices when `boundary_messages` are supplied. With `gauges`, the selected
SU vector is interpreted as the diagonal message `diag(lambda)` on both
directions. Thus the same initializer supports either representation, with
explicit BP messages taking precedence when both are supplied. Quimb factors
those small message matrices and constructs the oblique projectors with
`absorb="both"`, giving balanced `(L, R)` maps without contracting or
diagonalizing `B_reduce`. If neither selected representation is available or
usable, it falls back to `L = I[:, :chi], R = L.H`. Use `init="projector"`
for that initialization explicitly, `init="random"` for a stochastic
initialization, or the legacy `init="b_reduce"` only when the extra
bond-marginal contractions and eigendecompositions are desired.

These are the dense-2-norm/D2BP conventions. D1BP vector messages use a
different `sqrt(lambda)` convention and should not be passed as D2BP matrix
messages. If converting D2BP messages to SU form with
`simple_update_core_and_gauges_from_d2bp`, pass the returned core and gauge
mapping together so the gauge transformation and boundary messages describe
the same network.

With newer Quimb/Symmray stacks, D2BP messages represent positive fermionic
operators. Their raw dense matrices need not be positive semidefinite.
Pepsy probes that convention and applies the dual-leg parity metric when
converting to SU gauges. It also validates native pair normalization on a
private snapshot and repairs only affected solver instances. Cluster bras
are conjugated jointly so internal virtual legs receive the correct phases.
Explicit loop projectors use matching matrix messages and physical-leg bra
conjugation, preserving their existing projector convention.
See the [Symmray compatibility record](../development/notes/symmray_2026_09.md)
for tested revisions and compatibility limits.

By default, `B_reduce` is only Hermitianized; it is not eigendecomposed. Set
`psd_project=True` when an explicit PSD projection is wanted, or set
`diagnose_environment_spectrum=True` to request the raw minimum eigenvalue
diagnostic without PSD clipping. In the default mode,
`result.raw_min_eigenvalue` is `None`.

The selected-bond path uses the same native Quimb/Autoray backend policy as the
reduced path: NumPy, Torch, JAX, and CuPy tensor data remain in place when the
backend supports the requested contraction and ALS operations. Native
block-sparse Symmray tensors still require their separate graded compression
adapter.

For a radius-zero cluster, every cut bond is closed by fresh D2BP messages,
explicit directed D2BP messages, or SU vectors. SU vectors are interpreted as
`diag(lambda)` boundary closures. By default, `hermitian_project=True` makes
the contracted `B_reduce` Hermitian while `psd_project=False` retains its
eigenvalues. Set `psd_project=True` to clip negative eigenvalues for a
positive ALS metric. `result.environment_projection` records the effective
policy and the number of clipped eigenvalues is reported separately. Set both
options false only for raw-environment diagnostics. `b_reduce=...` remains a
backwards-compatible alias for `psd_project`. `result.B_reduce` exposes the
retained four-leg environment in `(left_ket, right_ket, left_bra, right_bra)`
order. This makes the local normal equations positive while avoiding the
physical-leg fusion that produces `d^4` PEPS or `d^8` PEPO dense spaces. PEPO
lower and upper legs remain separate. The cluster contraction can still be expensive as
`max_distance` grows, so pass an appropriate Cotengra optimizer and use
`max_flops_log10` / `max_peak_memory_log2` to preflight it. The estimate is
returned in `result.contraction_cost`.

`result.N_reduce` is a compatibility alias for `result.B_reduce`; both names
refer to the same four-leg local norm environment. The alias is useful when
describing a bond sweep in terms of one `N_reduce` per selected bond.

## Cut-edge loop-series compression

`compress_bond_loop_series` implements the cut-edge construction from
Evenbly et al., arXiv:2409.03108. It cuts the selected virtual bond, leaves
its four norm legs open, and resolves every other internal edge as
`I = P + Q` in the D2BP basis. `max_edge_excitations` counts excited Q edges:

```python
from pepsy.bp import compress_bond_loop_series

result = compress_bond_loop_series(
    peps,
    where=((0, 0), (1, 0)),
    max_bond=chi,
    max_edge_excitations=6,
    bp_opts={"max_iterations": 1000, "tol": 1e-10},
)
```

For a cutoff ladder, or repeated compression attempts on an unchanged PEPS
topology, reuse an `OpenLoopSeriesCache`. It caches only the admissible
Q-edge geometry for each cut bond and cutoff; every call still contracts the
current tensors and BP messages:

```python
from pepsy.bp import OpenLoopSeriesCache, compress_bond_loop_series

cache = OpenLoopSeriesCache()
for cutoff in (2, 4, 6):
    result = compress_bond_loop_series(
        peps,
        where=((0, 0), (1, 0)),
        max_bond=chi,
        max_edge_excitations=cutoff,
        loop_cache=cache,
    )
```

The same cache can be passed directly as `cache=...` to
`cut_edge_loop_series_expand`. Changing the PEPS index layout or bond
dimensions intentionally invalidates it and requires a fresh cache.

For repeated terms at one fixed BP snapshot, pass a
`CutEdgeLoopProjectorCache` as `projector_cache`. It reuses the numerical D2BP
`P` and `Q` projectors while the topology and directed messages remain fixed;
discard it after changing the network or rerunning BP. This complements the
topology-only `OpenLoopSeriesCache`: the former avoids rebuilding projector
values and the latter avoids rediscovering admissible Q-edge configurations.

The cut-edge route accepts the same local contraction-budget policy as the
cluster compressor. Set `cost_check=True`, or provide
`max_flops_log10` / `max_peak_memory_log2`, to estimate every retained term
with Cotengra before contracting it. The default `on_budget="raise"` stops on
an over-budget term; `"warn"` reports the violation and raises as well, while
`"ignore"` records the estimate and continues. The expansion result exposes
per-term `contraction_costs`, aggregate `contraction_cost`, and the requested
`cost_limits`; `BondLoopSeriesCompressionResult` forwards the aggregate cost
and limits.

Use `cut_edge_loop_series_expand` when only the environment is needed. The
returned `terms` and `term_count_by_degree` make the convergence ladder
explicit. `max_edge_excitations=0` is the BP vacuum; when the cutoff reaches all
non-cut internal edges, `complete=True` and the finite-network sum is an
exact `P + Q` identity expansion at a converged BP fixed point, up to
numerical contraction error. Partial sums need not be monotone or PSD, so
the default `hermitian_project=True, psd_project=False` Hermitianizes the
environment before ALS. Set `psd_project=True` for an explicitly positive
metric. This finite route
retains disconnected Q configurations explicitly; it does not apply the
paper's infinite-lattice free-energy suppression factor.

The fitted loop-series maps use the same post-ALS Quimb factorization and
reciprocal Frobenius gauge as `compress_bond_cluster`. Inspect
`result.normalization` to verify `map_gauge ==
"frobenius_reciprocal_scalar"`, equal map norms, and the reciprocal scales.
Full-network norms are not computed by default.

Inspect `result.als_info` for the ALS fit diagnostics. Quimb's
`tensor_network_fit_als` returns a fitted `TensorNetwork` (reported as
`quimb_return_type`), while the actual fitted maps are read from the updated
precomputed environment variables (`solution_source`). It does not return a fidelity. The stored weighted error
and `normalized_distance` compare the product `L @ R` with the untruncated
identity in the local `B_reduce` metric. They do not measure the difference of
`L` and `R` separately, since their internal gauge is arbitrary. A fidelity is
not reported in `als_info`. The optional full-network pure-state/
Hilbert-Schmidt overlap is stored as `result.network_fidelity` and
`result.network_infidelity` only when `compute_fidelity=True`; it is not part
of local map normalization. Set `compute_fidelity=False` to skip those global
contractions.
`relative_error` is the final weighted residual divided by the weighted
identity norm, not a fidelity.

The compression ALS uses Quimb's direct dense local solve for small map
environments. Larger local environments use the iterative solve with a
default `solver_maxiter=16`; override this through
`compression_opts={"als_opts": {"solver_maxiter": ...}}` when trading
accuracy for runtime.

## Loop-series bond sweeps

For reducing several bonds one after another, use
`BondLoopSeriesCompressor`. In BP mode it reruns D2BP after every reduction
and carries the previous directed messages forward instead of randomly
initializing the new BP problem:

```python
from pepsy.bp import BondLoopSeriesCompressor

sweep = BondLoopSeriesCompressor(
    peps,
    bonds=[((0, 0), (1, 0)), ((0, 0), (0, 1))],
    max_bond=chi,
    boundary_mode="bp",
    bp_opts={"max_iterations": 1000, "tol": 1e-10},
    max_edge_excitations=4,
)
result = sweep.run()
```

Messages on unchanged bonds are copied directly. The message pair on a
newly reduced bond is projected through the fitted maps using Quimb's
reduced-factor convention, then the full message snapshot is used as
`init_messages` for the next D2BP solve. If that projection is unavailable,
only the new bond receives deterministic identity messages.

An `OpenLoopSeriesCache` supplied through `compression_opts` is reused while
the sweep topology is unchanged. After a reduction replaces a bond index,
the sweep automatically starts a fresh topology cache for the next step;
loop geometry must not be reused across those topology changes.

Set `boundary_mode="su"` with `input_mode="su_core"` and `gauges=...` to keep
an SU/simple-update core and gauge dictionary between steps. SU mode is a
separate direct `gauge_all_simple` path: it initializes and refreshes the
external gauge dictionary directly, without keeping a D2BP message snapshot as
the sweep boundary or converting D2BP messages back to SU gauges. Pass
`su_opts={...}` to control the simple-update iterations. In SU mode,
`result.messages` is `None` and the updated representation is in
`result.core` and `result.gauges`.

Each `result.steps[i]` contains the one-bond compression result, boundary
diagnostics before and after the reduction, the old/new bond indices, the
boundary seed source, and `als_infidelity`. In BP mode the diagnostics report
BP convergence; in SU mode they report direct simple-update diagnostics. That
infidelity is computed in the
local `B_reduce` metric. It is not a global PEPS infidelity unless the
environment is complete and exact; global overlap diagnostics remain an
explicit expensive option.

By default the sweep is sequential (`update_mode="sequential"`): the next
bond is fitted using the BP fixed point after the previous reduction. Use
`update_mode="simultaneous"` for a Jacobi-style batch when the selected bonds
should all use one boundary snapshot:

```python
sweep = BondLoopSeriesCompressor(
    peps,
    bonds=[((0, 0), (1, 0)), ((0, 0), (0, 1))],
    max_bond=chi,
    update_mode="simultaneous",
    boundary_mode="bp",
)
result = sweep.run()
```

In BP mode, the simultaneous schedule runs BP once before the batch, fits
every bond against that same physical network and message snapshot, inserts
all map pairs into one copied network, and runs BP once afterward. In SU mode,
it instead starts from one direct simple-update gauge snapshot, fits every
bond against that snapshot, inserts all map pairs into one copied network, and
refreshes the core and external gauges directly with `gauge_all_simple`.
The returned `steps` retain one local ALS diagnostic per bond, while
`result.compressed` is the common batch network. This mode is not a jointly
optimized global fit: if reductions substantially change one another's
environments, run another batch or use the default sequential mode.

To reduce every two-ended virtual bond in a PEPS/PEPO, use `bonds="all"`.
Set `parallel=True` with `update_mode="simultaneous"` to fit the independent
bond environments from one common boundary snapshot. `max_workers=False` is
the default: the batch remains simultaneous, but local fits are evaluated
without creating a thread pool. Pass a positive integer to enable worker
threads or `None` to use the executor default. The default cutoff is
`max_edge_excitations=0`, the BP/SU vacuum. Pass `None` explicitly when the
parallel path should sum the complete finite cut-edge loop series for every bond,
Hermitianizes each `B_reduce` while leaving PSD projection disabled by default,
runs ALS from three starts
(`bp_messages`, `b_reduce`, and `projector`), selects the highest local
`B_reduce` fidelity, normalizes the selected `L/R` pair, and inserts all maps
into one copied network. In BP mode, a supplied message snapshot is used
directly for the batch; otherwise BP is solved once before it. In SU mode, a
supplied core/gauge snapshot is used directly; otherwise `gauge_all_simple`
constructs one. The final boundary is refreshed after the maps are inserted.

```python
sweep = BondLoopSeriesCompressor(
    peps,
    bonds="all",
    max_bond=chi,
    update_mode="simultaneous",
    parallel=True,
    max_workers=False,  # simultaneous batch without worker threads
    init_candidates=("bp_messages", "b_reduce", "projector"),
)
result = sweep.run()
N_reduce_by_bond = result.N_reduce_by_bond
```

The compact top-level spelling for this standard workflow is
`pepsy.compress_all_gauge`:

```python
import pepsy as py

result = py.compress_all_gauge(
    peps,
    max_bond=chi,
    bp_messages=bp,
    mode="sequential",     # default; "parallel" is opt-in
    max_edge_excitations=0, # BP/SU vacuum default
)
```

It is a gate-free bond-compression helper despite the name: “gauge” refers to
the BP/SU boundary and local map gauge handling. Use
`BondLoopSeriesCompressor` directly when selecting a custom bond list or
controlling sequential versus simultaneous scheduling in more detail.
Pass `gauges=gauges, input_mode="su_core"` for an SU-core input; with
`boundary_mode="auto"` that selects the SU path. `bp_messages` accepts a
directed message mapping or the result returned by `two_norm_bp`/`relay_bp`.
`boundary_messages` remains an alias for compatibility.

`parallel=True` is deliberately restricted to simultaneous batches: each
worker reads the same frozen physical network and BP/SU boundary snapshot, so
workers must not target the same virtual bond. `max_workers` only controls the
local fit workers and is false by default. `result.B_reduce_by_bond` is a
compatibility alias for `result.N_reduce_by_bond`. For a sequential sweep,
the loop and projector caches are refreshed when a reduction changes the
topology.

Loop-series compression accepts both physical PEPS/PEPO tensors with BP
messages and SU cores with `gauges`. SU factors are inserted exactly once;
when the input is already physical, the gauges seed the local D2BP contraction
basis without being inserted again.

This is separate from `compress_reduced_loop_cluster`. The latter combines
operator-valued regional environments additively for the reduced ALS metric.
The scalar loop-cluster product formula cannot be promoted to
`N_red ~= sum_C c_C N_C` without deriving the parameter-dependent scalar
objective and its Hessian. For example, if
`F(theta) = sum_C c_C log Z_C(theta)`, then

```text
H_C = c_C * (Z_C**-1 * d2Z_C
             - Z_C**-2 * outer(dZ_C, dZ_C))
```

so the Hessian contains derivative and cross-gradient terms. The explicit
cut-edge series avoids that assumption by approximating the matrix
environment itself term by term.

The two cutoff names are intentionally different. In
`compress_bond_loop_series`, `max_edge_excitations` is the maximum number of *other*
virtual bonds carrying `Q` in one admissible configuration. The selected
`A--B` bond is excluded from this count and is returned as the four open
environment legs. A term may be an `A--B` excitation path, a closed loop, or
an admissible path together with disconnected closed loops. `term_count`
counts these configurations plus the degree-zero BP vacuum; it is not the
number of geometric loops. For a 4x4 PEPS with one bond cut there are 23
non-cut virtual bonds, so `max_edge_excitations=16` is not the complete
expansion; `max_edge_excitations=None` (or a value at least 23) requests the
finite complete sum. The older `edge_cutoff` spelling remains accepted as a
compatibility alias.

By contrast, `max_cluster_size` in
`loop_cluster_reduced_update_problem` counts PEPS site tensors in the
augmented inclusion-exclusion region. On a 4x4 lattice, the `16` row in a
total-region benchmark means that the full 16-site region is included. The
single surviving `term` there is the full-system contraction after counting
number cancellations, not one physical loop and not an edge cutoff of 16.

When comparing a partial loop-cluster metric with an exact finite-network
metric, compare a common normalization (for example, Frobenius-normalized
matrices or trace-normalized scalar diagnostics). Partial cluster closures
use normalized BP/SU boundary objects, so their raw global scale is not
necessarily the same as the raw finite-network contraction even when the
matrix shape is converging.

## Long-range PEPS expectations

Use `compute_boundary_expectation` for batched one- and two-site operators,
including separated supports. It delegates to Quimb's PEPS boundary
environment and preserves native fermionic Symmray operators.

```python
from pepsy.bp import compute_boundary_expectation

value = compute_boundary_expectation(
    peps.tn,
    terms,                    # {(site_a, site_b): native two-site operator}
    max_bond=chi,
    normalized=True,
)
```

For a controlled finite-region estimate, use
`compute_path_cluster_expectation`. For two-site support, Quimb connects the
sites by a graph path, expands it by `max_distance`, and optionally fills
lattice corners. Supply only compatible simple-update/SU bond vectors through
`gauges`; D2BP matrix messages are not SU gauges.

```python
from pepsy.bp import compute_path_cluster_expectation

value = compute_path_cluster_expectation(
    peps.tn,
    terms,
    max_distance=1,
    fillin=True,
    gauges=su_gauges,
    max_bond=chi,
    optimize="auto-hq",
)
```

`compute_bp_path_expectation` runs Pepsy's native fermionic D2BP, converts its
messages through the tested BP-to-SU bridge, and then evaluates the connected
path cluster. Native Symmray path clusters also accept `max_bond=chi`: Pepsy
keeps the local RDM physical legs unfused, pads zero-weight charge sectors on
the private cluster copy, and lets Quimb perform its usual QR/SVD compressed
contraction. Pass `optimize="auto-hq"`, another Quimb optimizer string, or a
standard Cotengra path optimizer through either path-cluster helper.

## Expectation inputs and outputs

The expectation helpers above accept a term mapping. Use a tuple of sites
as each key, in the same order as the operator's physical axes. For dense
operators, one-site shape is `(d, d)`; two-site shape is `(d0*d1, d0*d1)`
or `(d0, d1, d0, d1)`, with all output axes before all input axes. Native
fermionic operators must preserve their graded basis and site order.

The helpers work on private contraction networks and leave the input PEPS
and operators unchanged. Path-cluster `gauges` supplies external SU bond
vectors, which are also left unchanged. Returned scalars stay in the active
array backend; they are not guaranteed to be Python floats.

| Option | Result |
| --- | --- |
| `normalized=True`, `return_all=False` | Sum of locally normalized expectations |
| `normalized=False`, `return_all=False` | Sum of unnormalized numerators |
| `return_all=True` with either Boolean normalization | Mapping from the original term keys to scalar values |
| Boundary helper with `normalized="return", return_all=True` | Mapping to `(numerator, local_norm)` pairs |

For a small dense example with known expectations:

```python
import numpy as np
import quimb.tensor as qtn
from pepsy.bp import compute_boundary_expectation

zero = np.array([1.0, 0.0])
peps = qtn.PEPS.product_state([[zero, zero], [zero, zero]])
z = np.diag([1.0, -1.0])
terms = {((0, 0),): z, ((0, 0), (1, 1)): np.kron(z, z)}
values = compute_boundary_expectation(peps, terms, max_bond=4, return_all=True)
assert all(np.isclose(value, 1.0) for value in values.values())
```

## Local reduced density matrices

For a single route-independent entry point, use `rho_expand`. Its
`expansion` value makes the cutoff semantics explicit: `"local"` means
tensor-region loop series, `"edge"` means explicit Q-edge degree,
`"open"` means paths plus closed loops, and `"cluster"` means generalized
loop-cluster regions:

```python
from pepsy.bp import rho_expand

rho = rho_expand(
    peps.tn,
    where=((0, 0), (0, 3)),
    cutoff=6,
    expansion="open",
    normalized=True,
)
```

The dispatcher delegates to the existing tested implementations and never
converts one route's cutoff into another route's convention. Use the direct
functions below when you need their route-specific caches, diagnostics, or
corridor controls.

For a D2BP loop-series estimate of a local reduced density matrix, keep the
requested physical sites open with `partial_trace_loop_series_expand`:

```python
from pepsy.bp import partial_trace_loop_series_expand

rho = partial_trace_loop_series_expand(
    peps.tn,
    where=((0, 0), (1, 1)),
    gloops=2,
    normalized=True,
)
```

The matrix is ordered as the selected sites on the ket side followed by the
same sites on the bra side. The D2BP virtual messages and `P`/`Q` projectors
remain native for fermionic Symmray PEPS; use `rho.to_dense()` only when a
dense physical matrix is needed for inspection or an external observable.

For a mapping of Hamiltonian terms, use the scalar companion and take `.real`
when the Hamiltonian is Hermitian:

```python
from pepsy.bp import compute_local_expectation_loop_series

energy = compute_local_expectation_loop_series(
    peps.tn,
    mag_terms,
    gloops=2,
    normalized="prod",  # compatibility spelling for a normalized local rho
).real
```

Native fermionic operators are preferred for Symmray PEPS: their charge
sectors and graded swaps are handled by inserting the gate into the ket before
forming the BP double layer. Do not reconstruct a fermionic expectation as a
dense `trace(rho @ operator)`: the returned rho is useful for diagnostics, but
that contraction misses the physical graded ordering.

### Explicit edge-subset loop series

The APIs above follow Quimb's *local-region* convention: their integer
`gloops` is a region cutoff. For a brute-force-compatible expansion over the
canonical virtual Q-edge sets used by `loop_series_expand`, use the explicit
edge path instead:

```python
from pepsy.bp import compute_local_expectation_edge_loop_series

energy = compute_local_expectation_edge_loop_series(
    peps.tn,
    mag_terms,
    gloops=4,  # maximum number of explicitly excited Q edges
    normalized="prod",
).real
```

`partial_trace_edge_loop_series_expand` supplies the matching diagnostic RDM.
The scalar function is the fermion-safe choice for its supported cases.
With `multi_excitation_correct=True`, D2 norm weights supplied to Quimb's
real suppression solver are checked for finiteness and reality. An imaginary
residue up to `64 * eps * max(1, abs(real_weight))` is treated as contraction
roundoff, using the weight's precision. Larger residues raise `ValueError`;
check message Hermiticity, or explicitly choose the unsuppressed expansion
with `multi_excitation_correct=False`. Observable numerators, returned
complex values, and cached input weights are preserved.

Explicit terms can be passed as `LoopSeriesTerm` objects (or virtual-edge sets); at present they cannot put
Q on a bond wholly internal to the selected observable support. A nonzero-Q
fermionic scalar correction is currently restricted to one-site gates; the
multi-site graded-Q contraction is rejected explicitly while its block routing
is completed.

For separated sites, use `partial_trace_open_loop_series_expand` when the
explicit configuration family should include Q paths between the retained
sites. Use `edge_cutoff` to set the maximum number of excited virtual edges.
A configuration is retained when degree-one Q vertices occur only at the
selected rho sites, so the sum contains open paths, closed loops, and
path-plus-loop combinations:

```python
from pepsy.bp import (
    OpenLoopSeriesCache,
    partial_trace_open_loop_series_expand,
    two_norm_bp,
)

bp = two_norm_bp(peps.tn, max_iterations=1000, tol=1e-10)
rho = partial_trace_open_loop_series_expand(
    peps.tn,
    where=((0, 0), (0, 7)),
    edge_cutoff=8,
    messages=bp.messages,
    run_bp=False,
)
```

The edge geometry is generated lazily, with shortest support-connecting paths
yielded first. Set `max_terms`, `max_enumeration_time`, or
`max_enumeration_memory` to fail before an uncontrolled geometry expansion;
limits raise `OpenLoopEnumerationLimitError` rather than returning a partial
sum. `gloops` remains a compatibility alias, but new code should use the
route-specific names.

Use `max_loop_terms` for a separate budget on closed-loop and path-plus-loop
corrections. This lets nearby supports retain a richer loop tail while keeping
long-range measurements focused on their shortest connecting paths.

For very distant supports, set `corridor_width` to use the bounded corridor
route. It retains a small weighted-shortest-path beam, inflates those paths
by the requested graph width, and adds connected loop decorations only near
sampled corridor segments:

```python
rho = partial_trace_open_loop_series_expand(
    peps.tn,
    where=((0, 0), (999, 999)),
    corridor_width=4,
    max_path_candidates=8,
    loop_decoration_size=6,
    corridor_segment_length=32,
    max_loop_clusters_per_segment=8,
    corridor_max_bond=128,
    max_corridor_edges=100_000,
)
```

This is an explicitly controlled approximation: disconnected products of
far-separated loop clusters are omitted. Increase the corridor width,
candidate count, decoration size, or boundary bond dimension and compare the
incremental correction using the `open_rho_corridor` and
`open_scalar_corridor` diagnostics. `path_edge_weights` can supply positive
edge costs for ranking routes; unspecified edges have unit cost.

For a measurement workflow that must inspect the geometry before doing any
numerical contractions, use `diagnose_open_loop_series`. It accepts native
operators made by `Fermion`, records the selected route, paths, loop terms,
Cotengra FLOP estimates, and peak-memory estimates, and can be reused during
measurement:

```python
from pepsy.bp import (
    OpenLoopObservableTerm,
    OpenLoopSeriesDiagnosticCache,
    compute_local_expectation_open_loop_series,
    diagnose_open_loop_series,
)

term = OpenLoopObservableTerm(
    ((0, 0), (999, 999)),
    fermion.hopping_operator(),
)
diagnostic = diagnose_open_loop_series(
    peps.tn,
    term,
    mode="auto",
    edge_cutoff=2_000,
    max_terms=10_000,
    diagnostic_cache=OpenLoopSeriesDiagnosticCache(),
)
value = compute_local_expectation_open_loop_series(
    peps.tn,
    term,
    mode="auto",
    diagnostic=diagnostic,
)
```

The diagnostic phase builds contraction trees but does not contract tensor
values. `mode="auto"` selects the graded cluster-compatible route first for
cyclic native fermionic supports, and selects a corridor when the support
distance exceeds `auto_corridor_distance`. Reusing the same
`OpenLoopSeriesDiagnosticCache` lets later measurements reuse the geometry and
cost report; distinct operator values with the same support and shape do not
share numerical results. If no `diagnostic` is supplied, scalar measurement
with `mode="auto"` performs this diagnostic pass internally before starting
the numerical contractions.

For production measurements, use `on_budget="raise"` and request the
auditable result record:

```python
from pepsy.bp import OpenLoopMeasurementResult

result = compute_local_expectation_open_loop_series(
    peps.tn,
    {support: gate},
    mode="auto",
    on_budget="raise",
    measure_resources=True,
    return_result=True,
)
assert isinstance(result, OpenLoopMeasurementResult)
assert result.complete and result.bp_converged
```

The default `on_budget="report"` preserves historical partial-sum behavior
but records `complete=False` and omitted terms in `info`. `on_budget="skip"`
is available for exploratory workflows. Cotengra estimates remain preflight
guards; `measure_resources=True` additionally records observed Python and
host-RSS high-water marks. The same flags are available on
`partial_trace_open_loop_series_expand`; its result record stores the rho in
`result.value` and its trace in `result.normalization`.

For controlled convergence, use an adaptive corridor or cluster ladder:

```python
from pepsy.bp import adaptive_open_loop_series

ladder = adaptive_open_loop_series(
    peps.tn,
    {support: gate},
    corridor_widths=(0, 1, 2, 4),
    on_budget="raise",
)
value = ladder.value
```

The ladder tests numerical stabilization, not a rigorous truncation bound.
For cyclic native fermions, pass `cluster_sizes=(...)` instead. The
`diagnose_open_rho_series` helper adds physical output shape and output-memory
estimates. Rectangular PBC corridor discovery treats the virtual graph as a
multigraph, so period-two seam bonds remain distinct paths and loop edges.

This path performs an explicit configuration sum and normalizes only after
the sum; it does not apply the scalar disconnected-loop resummation used by
`partial_trace_edge_loop_series_expand`.
Native Symmray correction terms with no stored charge blocks contribute zero
trace without dense conversion; the returned density matrix remains native.

For a cutoff sweep, reuse both the converged messages and the two caches. The
same `info` dictionary keeps already-contracted rho terms, regional
contraction paths, and physical output labels, while the `OpenLoopSeriesCache`
keeps the eligible edge configurations:

```python
cache = OpenLoopSeriesCache()
info = {}
for cutoff in (2, 4, 6, 8):
    rho = partial_trace_open_loop_series_expand(
        peps.tn,
        where=((0, 0), (0, 7)),
        edge_cutoff=cutoff,
        messages=bp.messages,
        run_bp=False,
        cache=cache,
        info=info,
    )
```

For convergence diagnostics, inspect `info["open_rho_family_counts"]` and
`info["open_rho_family_weights"]`. The families are `open_path`,
`closed_loop`, and `path_plus_loop`; `open_rho_base_weight` is the unexcited
BP contribution. For native fermionic PEPS, treat this rho as a diagnostic
(trace and charge-block check), and evaluate fermionic operators through the
graded scalar APIs such as `compute_local_expectation_open_loop_series`.
On cyclic native fermionic graphs, those scalar and rho APIs use the
equivalent graded loop-cluster contraction internally because Symmray cannot
currently contract arbitrary mixed open ``P/Q`` configurations; the returned
rho remains native and the gate is still inserted in the ket/bra network.
For that route, pass `cluster_size`, not `edge_cutoff`:

```python
rho = partial_trace_open_loop_series_expand(
    peps.tn,
    where=((0, 0), (0, 7)),
    cluster_size=8,
    messages=bp.messages,
    run_bp=False,
)
```

The cyclic native route is selected before explicit edge discovery, so its
cluster regions do not pay the open-edge enumeration cost. Inspect
`info["open_rho_cluster_region_costs"]` or
`info["open_scalar_cluster_region_costs"]` for its contraction decisions.
The same one-BP/many-support workflow is runnable in the downstream example
`../pepsy_examples/advanced/symmetric_tensors/peps/bp_open_rho_series.py`; the
long-range native doublon comparison is in
`../pepsy_examples/advanced/symmetric_tensors/peps/bp_long_doublon_4x4.py`.

To measure a long-range operator without materializing the diagnostic rho, use
the scalar companion. It keeps the same open-path, closed-loop, and
path-plus-loop family bookkeeping, inserts the observable into the physical
native contraction, and normalizes the accumulated numerator by the
accumulated denominator:

```python
from pepsy.tensors import build_optimizer
from pepsy.bp import compute_local_expectation_open_loop_series

contraction_opt = build_optimizer(
    max_time=2.0,
    max_repeats=8,
    parallel=False,
)
value = compute_local_expectation_open_loop_series(
    peps.tn,
    {((0, 0), (0, 7)): fermion.hopping_operator()},
    gloops=8,
    normalized=True,
    optimize=contraction_opt,
)
```

The `optimize` object is forwarded to every Quimb contraction, so a reusable
`build_optimizer` result can cache Cotengra path searches across the
explicit loop terms.

For a finite contraction budget, pass `max_flops_log10` and
`max_peak_memory_log2`. Each explicit term is contracted only when both
Cotengra tree diagnostics pass; on cyclic native fermionic graphs the same
limits are applied to the equivalent graded cluster contractions.
`info["open_scalar_term_costs"]` and `info["open_scalar_skipped_terms"]`
record the decision. The corresponding open-rho API exposes the same controls
and diagnostics. For a route-independent schema, use
`open_scalar_edge_term_costs` / `open_scalar_edge_skipped_terms` and
`open_scalar_cluster_region_costs` /
`open_scalar_cluster_region_skipped_terms`; the rho API provides the analogous
`open_rho_*` fields. The older `open_*_term_costs` names remain as
route-specific compatibility aliases.

For native Symmray fermions, the scalar route keeps the physical gate in the
native ket/bra contraction and uses the graded open-bond Q projector when the
gate has local off-diagonal fermion action (for example hopping or pairing).
Diagonal density operators use the unphased open-bond projector. This
preserves the gate's graded ordering; a dense `trace(rho @ gate)` is not an
equivalent fermionic observable contraction.

For reusable application code, `partial_trace_open_loop_series_sweep` wraps
the same pattern and accepts one-site, two-site, or larger retained supports:

```python
from pepsy.bp import partial_trace_open_loop_series_sweep

result = partial_trace_open_loop_series_sweep(
    peps.tn,
    supports=(((0, 0), (0, 7)), ((0, 0), (0, 1), (0, 7))),
    cutoffs=(2, 4, 6),
)
rho = result.get_rho(((0, 0), (0, 7)), 4)
families = result.diagnostics[((0, 0), (0, 7))][4]["family_counts"]
```

`partial_trace_loop_cluster_expand` and
`compute_local_expectation_loop_cluster` provide the parallel D2BP
generalized-loop-cluster route. Its default `combine="sum"` uses the usual
inclusion--exclusion region counts; reserve `combine="prod"` for compatibility
experiments with Quimb's elementwise product convention.
