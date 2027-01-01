# PEPO density-operator gate replay

`PepoOptimizer` evolves a native two-dimensional PEPO through a stream of
one-site or adjacent two-site gates. Each `(G, where)` means the complete
density-operator action $\rho \mapsto G\rho G^\dagger$; the input PEPO is
copied. Calling `run()` again replays the same stream on the current output.
The first implementation accepts dense arrays; Symmray PEPOs are rejected.

Pass `G` in Quimb's output/input axis order, with each group following
`where`. The action matches a bare gate in `MpoOptimizer`. To assemble
the same target with the one-sided `PepsOptimizer` interface, supply `G`
on the upper leg and `G.conj()` on the lower leg.
[PEPS optimizer leg conventions](peps.md#native-pepo-full-update).

```python
from pepsy.optimizers import PepoOptimizer

opt = PepoOptimizer(rho, [(G, ((0, 0), (0, 1)))], chi=8, mode="svd")
rho_next = opt.run()
```

- `mode="svd"` uses a local split with no persistent environment gauges.
- `mode="simple-update"` carries simple-update bond gauges within the run,
  then absorbs them into the returned physical PEPO. It preserves scale rather
  than normalizing each gate. Gauges are rebuilt for the next `run()`.
- `mode="full-update"` uses the existing two-site `PepsOptimizer` full update,
  with paired upper/lower actions forming one target before compression.
  `boundary_chi` caps the boundary MPS and `fit_mode` selects `"direct"` or
  `"dmrg"`; `boundary_kwargs` and `full_update_kwargs` configure that solver.
  This path currently requires non-differentiable dense complex Torch or CuPy
  tensors, as does the underlying two-site full update. Its objective is
  operator overlap, not exact preservation of reduced density matrices.
- `mode="dmt"` is a **prototype** using exact or boundary-MPS single-layer
  contractions to construct regional maps. It currently requires dense NumPy
  `complex128` tensors, open boundaries and SciPy.
- [`mode="weighted-svd"`](#weighted-svd) applies an ordinary SVD in the
  chosen Pauli metric. It accepts native real `PauliPEPO` inputs.
- [`mode="protected-svd"`](#protected-svd) uses SU or belief propagation
  weights and protects a pair or trace in a product environment or
  the [joint pair in a single layer](#single-layer-pair-protection).
  This experimental mode also accepts a native real `PauliPEPO`.

`chi` caps bonds being updated, not unrelated pre-existing bonds. `cutoff`
and `cutoff_mode` default to the existing dtype-aware `"auto"` policy.
`get_step_records()` exposes full-update, DMT, weighted or protected split records for the latest run.
The local SVD and simple-update modes currently return an empty list. Boundary
caches are reused by the underlying full-update solver within a run, not across
separate runs.

## Weighted SVD

Use this baseline to measure the effect of weighting alone. It supports
the same storage, gates and norm environments as protected SVD. It skips
trace BP and accepts traceless operators. The rank cap and cutoff act on
the whole weighted spectrum. Omit `protection` and `truncation`.

```python
from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer

pauli = PauliPEPO.from_pepo(rho)
opt = PepoOptimizer(
    pauli, gates, chi=8, mode="weighted-svd",
    environment="bp", pauli_weight=0.4, bp_iterations=20,
)
evolved = opt.run(physical_diagnostics="trace")
physical = opt.get_physical_diagnostics()
records = opt.get_step_records()
```

To isolate protection, keep the same input, gate order, weight and norm
environment and switch to `mode="protected-svd"`. The
[controlled comparison](../../development/notes/2026-12-30-pepo-weighted.md)
shows how the ranking can change with evolution time.

## Protected SVD

Use this mode to compress an adjacent gate with a small protected SVD.
The input and output have the same representation. The optimizer copies
the input and commits the result only after the whole stream succeeds.

```python
from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer

pauli = PauliPEPO.from_pepo(rho)
opt = PepoOptimizer(
    pauli, gates, chi=8, mode="protected-svd",
    environment="bp", pauli_weight=0.6,
    bp_iterations=3, bp_damping=0.2, bp_tol=1e-8,
    protection="pair", truncation="optimized",
    max_weighted_norm_ratio=2.0,
)
evolved = opt.run()
physical = evolved.to_pepo()
reports = opt.get_step_records()
```

### Storage and weighting

Open qubit lattices with one dense NumPy tensor per site are supported.
Each adjacent pair may share only one virtual bond, including on
two-site axes. `PauliPEPO(network)` copies a Quimb PEPS of real `float64` coefficients
with physical dimension four and local basis $(I,X,Y,Z)/\sqrt{2}$.
`network` is accessible as `pauli.network`. `to_pepo()` reconstructs
ordinary `complex128` tensors. `from_pepo()` checks local reality in the
supplied virtual gauge separately for each tuple of virtual indices.
A globally Hermitian operator can have complex
local coefficients. Use `basis="computational"` in that case.

For a Quimb PEPO (`float64` or `complex128`), the default is
`basis="computational"`. Pass `basis="real-pauli"` to work in real
coefficients internally and return a Quimb PEPO. Native `PauliPEPO`
inputs always use the real basis. Real coefficients preserve Hermiticity.
Neither representation guarantees positivity after truncation.

`pauli_weight` is $\alpha\in(0,1]$, default one. For a Pauli string $P$
of weight $w(P)$ the temporary coordinates are

$$
\widetilde c_P={\color{blue}\alpha^{w(P)}}c_P,\qquad
S=\operatorname{diag}(1,\alpha,\alpha,\alpha).
$$

Both modes apply gates in unweighted coordinates. The pair solve uses
one $S$ per site and norm BP uses the same weights throughout the lattice.
For computational input the weighted metric uses complex Pauli coefficients
and retains their imaginary parts. The physical tensors, outputs and
protected coefficients are **unweighted**. Smaller values favor low Pauli
weight irrespective of the distance between nonidentity operators.

The two-site inverse can amplify roundoff by $\alpha^{-2}$. When
$\epsilon_{64}/\alpha^2 > 10^{-9}$ (approximately $\alpha < 0.000471$),
only lossless replay is allowed. The solver uses unweighted coordinates,
reports `solver="unweighted-exact"` and `metric_weight=1`, and raises if
the cap or cutoff would truncate this solve. A failed run leaves the
previous state intact. Extreme reciprocal virtual scales are balanced
with compensating powers of two before pair replay. Ill-conditioned gauges
can still affect numerical rank and SU accuracy.

### Environments and constraints

- `environment="su"` (default) starts with unit exterior gauges. Updated
  bonds carry half the singular spectrum on each endpoint. The extra
  square roots on exterior legs complete the simple-update metric.
- `environment="bp"` whitens each exterior leg with the square root of its
  incoming double-layer norm message. Eigenvalues below $10^{-12}$ times
  the largest are floored for invertibility. This gives an approximate
  local canonical gauge on a lattice with loops.
- Protected SVD defaults to `trace_environment="bp"`. It runs single-layer
  trace BP before each two-site gate with either norm environment.
  A vanishing message triggers one retry
  with deterministic nonuniform initial vectors (`trace_restarted`).
  Each attempt has its own iteration budget. Unresolved traces still raise.
  Both modes reuse unchanged environment tensors and warm-start messages
  within a run. The default `bp_schedule="global"` uses full sweeps.
  `bp_iterations` (default 3) bounds each solve. `bp_damping` (default 0)
  retains a fraction of the old message. Finite unconverged messages can
  be used. Check `trace_converged`, `trace_residual` and the corresponding
  `norm_` fields for BP against `bp_tol` (default $10^{-8}$).

Set `bp_schedule="local"` to seed updates at changed sites after a
converged solve. Quimb propagates changes to dependent messages. A full
sweep must pass the residual check before the optimizer reports convergence.
The last iteration is reserved for this check within `bp_iterations`.
The first solve, a retry, a solve following nonconvergence, positive
damping, a single iteration or an unavailable local scheduler all use
global sweeps. Trace and norm BP make this choice independently.
The records give the actual `trace_schedule` and `norm_schedule`.
`trace_checks` counts source tensors and `norm_checks` counts directed
messages evaluated over the successful attempt, including verification.
Use `bp_schedule="local"` only when at least one environment runs BP.

#### SU gauges as messages

When $\sqrt{\lambda}$ is already present on each endpoint, the
[Pepsy BP gauge convention](../bp.md) gives the two closures

$$
{\color{blue}m_{\rm trace}}=\sqrt{\lambda},\qquad
{\color{purple}M_{\rm norm}}=\operatorname{diag}(\lambda).
$$

`environment="su"` uses the second closure at every cut of a norm
patch. `trace_environment="su"` uses the first as a product estimate
of the trace exterior. Neither choice iterates BP. A positive SU
spectrum alone cannot encode the sign or phase of a physical trace
message. For joint protection, combine the SU norm with a single-layer
boundary MPS or exact trace map below.

By default each replay starts with unit gauges and updates them at every
split. To start from a dressed state with known spectra, supply
`su_gauges={bond_name: vector, ...}` when either environment uses SU.
Supply `{}` to start from units and retain spectra across calls to
`run()`. Pepsy copies the mapping, divides each nonnegative nonzero
vector by its maximum and floors entries at $10^{-12}$. Missing bonds
use units. The input tensors must already contain the half weights.
The optimizer publishes the new `opt.su_gauges` only after success.

#### Product trace constraints

For trace BP and SU messages, QR reduces the dressed pair to a
post-gate matrix $M$. Contract the
undressed outer factors with the frozen trace messages to obtain
$F_L,F_R$. With `protection="pair"` (default), each map has four rows.
`protection="trace"` keeps only the identity row. For a compressed matrix
$A$ of rank at most `chi`, the two-sided constraints are

$$
{\color{blue}F_L}(A-M)=0,\qquad (A-M){\color{blue}F_R^T}=0 .
$$

| `truncation` | Compression rule |
| --- | --- |
| `"optimized"` (default) | Use the [MPO DMT constrained solver](../operators/mpo_dmt.md#optional-improved-bond-truncation) with both borders fixed. |
| `"protected-svd"` | Use the original two-sided protected residual SVD. Full pair protection can reserve eight directions. |
| `"projected"` | Preserve the range of $MF_R^T$ and apply SVD to its orthogonal complement. This one-sided constraint preserves the frozen pair with at most four reserved directions. Gate order selects the right endpoint. |

Protected targets fitting the cap are kept to numerical rank. Otherwise `cutoff`
and `cutoff_mode` apply to the free residual in local weighted units
(automatic defaults $10^{-12}$ and `"rel"`). An insufficient protected
rank budget or unresolved trace raises. Each two-site record includes
`target_rank`, `kept_rank`, `weighted_pair_error`, `border_residual`,
`protected_residual` and `trace_error`. The last three check the selected
constraints in the frozen environment to relative tolerance $10^{-9}$.

### Single-layer pair protection

To keep the unnormalized density of the active pair, choose
`protection="pair"`, `truncation="optimized"` and one of two joint maps.
Both work with SU and BP norm environments. This example runs without
any BP iterations and includes the shortest loops in the norm.

```python
opt = PepoOptimizer(
    PauliPEPO.from_pepo(rho), gates, chi=8,
    mode="protected-svd", protection="pair", pauli_weight=0.4,
    environment="su", trace_environment="boundary-mps", boundary_chi=16,
    loop_correction="plaquette", max_weighted_norm_ratio=2.0,
)
out = opt.run(physical_diagnostics="trace")
```

| `trace_environment` | How the exterior is evaluated | Scope of the equality |
| --- | --- | --- |
| `"boundary-mps"` | Sweep from both edges toward the row or column containing the gate. Use `fit_mode="direct"` and a positive integer `boundary_chi` to limit MPS compression when merging planes. | The frozen, possibly compressed map. Check convergence with increasing boundary dimension. |
| `"exact"` | Contract the entire single layer directly. Omit `boundary_chi`. | The physical active pair up to numerical accuracy. Contraction cost can grow rapidly with width. |

For a vertical pair in column $y$, form left and right boundary MPSs
from columns $<y$ and $>y$. A horizontal pair uses the two row
boundaries. Each spectator supplies only its identity slice since
$\operatorname{Tr}(P/\sqrt{2})=\sqrt{2}\,\delta_{P,I}$.
The common scalar cancels in the equality. Contract both boundaries
with the remaining strip, leaving the two undressed QR legs open.
The result is one matrix $T_{ij}$. A path can pass through a boundary
and back to the other end of the gate, so $T$ can have rank above one.
The optimizer reuses each side until a gate touches a plane it contains.

Let $M$ be the weighted post-gate matrix and $X$ its rank-capped
replacement. In weighted Pauli coordinates the joint constraint is

$$
{\color{blue}C_T(X)}_{pq}=\sum_{ij} T_{ij} X_{ip,jq}
= {\color{purple}C_T(M)}_{pq},\qquad p,q\in\{I,X,Y,Z\}.
$$

This fixes all 16 coefficients after undoing the weights, including
the trace. It leaves the individual product borders free. The solver
tries the two weighted SVD spans in turn, solving four small linear
systems for the other factor. For $k$ kept directions, each exterior
singular mode supplies at most $k$ outer products. Thus

$$
\operatorname{rank} C_T(M) \le
{\color{blue} k}\,{\color{purple}\operatorname{rank}T}.
$$

When the cap binds, the cutoff selects a trial rank from the weighted
spectrum subject to this lower bound. For $k<4$ or failed span repairs,
the solver also distributes physical singular terms across the exterior
modes. It checks the rebalanced factors and retains the feasible trial
with least local error. Unresolved traces, infeasible ranks and failed
accuracy or growth checks raise before the optimizer publishes a state.

`protected_residual` and `trace_error` must both be at most $10^{-9}$
in the chosen joint map. `border_residual` is `None`. Each record
includes `trace_map_rank`, `trace_rank_one_error` and `trace_peak_log2`.
MPS records also include `boundary_axis` and the number of reused
sides in `boundary_hits`. A small residual in a compressed map can
coexist with physical trace drift.

The reference is the current PEPO after this gate and before truncation.
Later gates and truncations can change this pair. Even exact protection
does not guarantee positivity or accuracy at late times.
See the [dense checks and 4×4 comparison](../../development/notes/2026-12-30-pepo-global.md).

### Adaptive protection

Use `protection="adaptive"` with `truncation="optimized"` when full pair
protection may cost too much accuracy at a small bond cap. The strict
`"pair"` and `"trace"` modes keep their original failure behavior.

```python
opt = PepoOptimizer(
    PauliPEPO.from_pepo(rho), gates, chi=4, mode="protected-svd",
    protection="adaptive", environment="bp", pauli_weight=0.4,
    bp_iterations=20, bp_schedule="local",
    max_weighted_error_ratio=1.25, max_weighted_norm_ratio=1.05,
)
evolved = opt.run(physical_diagnostics="trace")
relaxed = [r for r in opt.get_step_records() if r["rejections"]]
```

For a lossy step let $B$ be the ordinary weighted SVD of $M$ at the
same cap and cutoff. Each candidate $A$ must fit the cap and pass
its remaining frozen constraints and both bounds, up to roundoff.

$$
\lVert {\color{purple}A}-M\rVert_F \le
{\color{blue}\eta}\lVert B-M\rVert_F,\qquad
\lVert {\color{purple}A}\rVert_F \le {\color{blue}g}\lVert M\rVert_F.
$$

The adaptive defaults are $\eta=1.25$ (`max_weighted_error_ratio`)
and $g=1.05$ (`max_weighted_norm_ratio`). Both must be finite and at
least one. The first acceptable candidate wins.

| `effective_protection` | Frozen constraints retained |
| --- | --- |
| `"pair"` | Both full borders, including every lossless split |
| `"projected-pair"` | Right border only, which still fixes the entire pair |
| `"trace"` | Identity rows on both sides |
| `"none"` | Weighted SVD without a protected constraint |

`rejections` lists the attempted levels and reasons (`rank`, `precision`,
`norm` or `error`). The requested `protection` and `truncation` remain
in each record alongside the accepted `solver`. Check `pair_residual`
and `trace_error` even if those quantities were relaxed. At level
`"none"`, `protected_residual` and `border_residual` are `None`.
`weighted_svd_error` is the relative reference error. `pivot_rcond`
is the smallest over the largest singular value of the pair block
after row normalization of both readout maps. These two fields are
`None` on lossless steps. An unresolved trace or an unsafe inverse
weight still raises. See the [accuracy and timing results](../../development/notes/2026-12-30-pepo-adaptive.md).

### Plaquette correction

Set `loop_correction="plaquette"` with either norm environment in either
SVD mode. The default `None` leaves the original split unchanged.
For a lossy split, the solver contracts the one or two complete squares
sharing the updated bond as a single patch. `loop_radius` adds that many
shells of squares sharing an edge, starting at zero. Each site enters
only once. SU gauges or incoming BP messages close the outer edges.
Use `loop_correction="full"` with the default radius for a small-system
reference. It includes all sites in the weighted norm with no boundary
messages. Choose the trace map independently.

```python
opt = PepoOptimizer(
    PauliPEPO.from_pepo(rho), gates, chi=8,
    mode="protected-svd", protection="adaptive",
    environment="bp", bp_iterations=20, bp_schedule="local",
    pauli_weight=0.4, loop_correction="plaquette",
)
evolved = opt.run(physical_diagnostics="trace")
records = opt.get_step_records()
```

#### How SU and DMT enter the split

The PEPO stores the operator. The environment determines how to
measure truncation error. Protection determines which contractions
must survive compression. These choices are independent.

| Choice | Role |
| --- | --- |
| Simple update (SU) | Dress each external leg with a diagonal bond gauge. |
| Norm BP | Dress each external leg with a matrix message. The messages still factor across legs. |
| Weighted SVD | Minimize the dressed Frobenius error at a given rank by SVD, subject to the cutoff. |
| Protected SVD | Freeze DMT product borders or impose the 16 joint pair equations. |
| Plaquette correction | Refine the split with joint exterior contractions while retaining its selected constraints. |

#### Why a loop changes the trace

Consider a gate on the top bond. Tracing out the bottom two sites
leaves a second connection between the ends of the bond.

```text
      A ─── gate ─── B
      │              │
    i │              │ j
      │              │
      C ───── k ──── D
```

Write $C^I,D^I$ for the locally traced tensors, including the trace
normalization. The full trace environment and its product approximation
are

$$
{\color{blue}T_{ij}}=\sum_k C^I_{ik}D^I_{kj},\qquad
{\color{purple}T^{\rm BP}_{ij}}=\ell_i r_j .
$$

The first matrix can have rank greater than one. The same formula
applies in reduced coordinates after absorbing the two outer QR factors
into the environment. Let $\Delta=X-M$ in the weighted Pauli basis,
with $X$ the compressed pair and $w=(1,\alpha,\alpha,\alpha)$.
The change of the unnormalized pair coefficients is

$$
\delta c_{pq}=\frac{1}{w_p w_q}
\sum_{ij}{\color{blue}T_{ij}}\,{\color{purple}\Delta_{ip,jq}}.
$$

For example, take $T=\operatorname{diag}(1,0.2)$ and
$\ell=r=(1,0)^T$. A unit error at $i=j=1$ in the identity channel
passes both product border checks. It changes the true identity
coefficient by 0.2. A strict DMT guarantee on a chain relies on a cut
separating the two halves. Removing one edge of this square leaves
the path through $C,D$ intact.

To see the connection with DMT, write
$T=\sum_a\sigma_a u_a v_a^\dagger$ and fix $p,q$. Exact pair
preservation imposes one scalar equation for these physical labels,

$$
\sum_a {\color{blue}\sigma_a}\,
u_a^T{\color{purple}\Delta^{pq}}\overline{v_a}=0,\qquad
\Delta^{pq}_{ij}=\Delta_{ip,jq}.
$$

Fixing every term separately would impose stronger conditions.
For product protection the refinement tries to cancel the sum, keeping
the constraints already selected by the seed. Trace protection targets
only $p=q=I$. Joint protection enforces the whole sum from the start.

#### What the refinement guarantees

The weighted double layer gives a joint Gram matrix $G$ on $(i,j)$.
With $d_{pq}=(\Delta_{ip,jq})_{ij}$, the patch error squared is

$$
\mathcal E_G(\Delta)=
\sum_{pq}{\color{purple}d_{pq}^{\dagger}}\,
{\color{blue}G}\,{\color{purple}d_{pq}} .
$$

This quadratic generally couples the two ends. One ordinary SVD
need not minimize it. Each sweep alternates which factor can change.
The algorithm projects changes into the null spaces of the selected
product constraints. For protected levels it also tries to repair
the selected joint readout using the resolved singular directions of
its linear map. The step is shortened or rejected if needed.

- Every accepted step lowers $\mathcal E_G$ and preserves the rank cap,
  selected product constraints and configured growth and error limits.
  The adaptive error limit still compares with weighted SVD in the
  original product metric.
- Product pair and projected-pair protection also require the patch pair and
  trace defects to stay constant or decrease up to roundoff. Trace
  protection applies this check to the trace alone. The unconstrained
  level and weighted SVD use only the joint norm objective.
- A tight rank cap may leave no freedom. A strict split that fails
  before refinement still raises. The patch readouts are exact when
  the patch contains the whole system. For larger lattices they
  depend on the chosen closure. A lower final physical error is never
  guaranteed.
- With a joint trace environment the same single-layer equality is
  checked after every refinement, even for a smaller norm patch.
  The `loop_pair_residual` and `loop_trace_error` fields use this map.

`loop_sweeps` defaults to 2. `loop_max_elements` defaults to $2^{24}$
and bounds the estimated peak element count of each patch contraction,
exact single layer and final strip contraction. This includes joint trace
maps on lossless steps. It excludes MPS construction, solver workspaces
and independent physical diagnostics. With reduced exterior dimensions $l,r$,
the Gram matrix alone has $(lr)^2$ entries.

Each record contains `loop_sites`, `loop_plaquettes`, `loop_updates` and `loop_status`
(`lossless`, `no-plaquette`, `seed` or `refined`). Evaluated patches
report `loop_cuts` and `loop_boundary` for the norm closure,
`loop_initial_error` and `loop_error` as relative weighted norm
errors, and `loop_peak_log2` in log base two of elements. Protected
runs also report the initial and final `loop_pair_residual` and
`loop_trace_error` (initial keys start with `loop_initial_`).
`loop_trace_rank_one_error` is the relative Frobenius error of the
best rank-one approximation to $T$ in the current reduced coordinates.
See the [dense checks and Ising comparison](../../development/notes/2026-12-30-pepo-plaquette.md).

### Diagnostics for both SVD modes

Each two-site record includes the actual `solver`, requested `pauli_weight`,
effective `metric_weight`, target and kept ranks, and the protected rank
cost (`protected_rank_cost`) and free capacity (`residual_rank_budget`)
when measured. `weighted_norm_ratio` is the ratio of compressed and target
Frobenius norms in the local metric. `unweighted_pair_error` removes the
two physical weights from the relative error. Both local errors retain
the exterior gauges. Only protected runs report frozen residuals.

Independent measurements are opt-in on each `run()`. Read them with
`get_physical_diagnostics()`. A run without measurements returns an empty
diagnostic dictionary. No measurement renormalizes the state.

| `physical_diagnostics` | Measurements |
| --- | --- |
| `"trace"` | Full single-layer contractions before and after replay. Reports complex `initial_trace`, `trace` and absolute `trace_change`. The contraction cost depends on the lattice and bonds. |
| `"dense"` | Up to 10 qubits. Adds `initial_hs_norm`, final `hs_norm`, `hs_norm_ratio` (`None` for zero initial norm) and final `hermiticity_error` $\lVert\rho-\rho^\dagger\rVert_F$. |

Trace and norm changes can be intentional for nonunitary gates.

**Optional growth guard.** With strict pair or trace protection, set
`max_weighted_norm_ratio` to a finite value of at least one to abort
if a split exceeds this ratio up to roundoff. The default is `None`.
The example uses 2 as an illustrative limit. The guard compares the
compressed and target matrices for the same post-gate pair. An excessive
ratio raises `FloatingPointError` and leaves the state unchanged. It
does not bound accumulated physical error or guarantee positivity.

**Scope of protection.** A small residual certifies the chosen factorized
contraction. Loops and subsequent gates can change the actual reduced
density and trace. Check independent readouts and convergence with bond
dimension. See the [4×4 measurements](../../development/notes/2026-12-30-pepo-protected.md)
and [runnable comparison](../../../examples/pepo_protected_ising_4x4.py).
Use regional `mode="dmt"` for explicit multi-site maps.

## Experimental regional DMT

```python
opt = PepoOptimizer(rho, gates, chi=4, mode="dmt", regions="L",
                    dmt_tolerance=1e-8, boundary_chi="auto",
                    fit_mode="direct")
rho_next = opt.run()
reports = opt.get_step_records()
```

`regions="L"` selects all three-site L shapes in every orientation. Supply a
sequence of coordinate sequences instead to protect explicit regions. At each
two-site gate, the solver forms the exact gated pair $M$, seeks a rank-$\chi$
pair $A$, and requires $\mathcal T_W(A-M)=0$ to the requested tolerance for
every region $W$. It uses single-layer regional maps, an SVD seed,
nonlinear least-squares feasibility restoration and a guarded local objective
refinement. The problem is nonconvex: it does not certify the global optimum,
and failure to find a feasible pair does not prove that none exists. On
failure, the run raises and retains the input state.

`dmt_refine=False` skips the optional local-objective refinement after a
feasible pair is found; hard regional residual checks remain enabled. This can
avoid a costly dense constrained solve, but may increase the local pair error.
If the feasibility solver stops with a residual above tolerance and has
evaluation budget left, it retries with stricter stopping thresholds. Records
include the retry flag and the number of feasibility evaluations used.

`dmt_refine_method="als"` selects experimental equality-constrained
alternating least squares instead of the default `"slsqp"` refinement. Each
half-sweep uses an SVD to choose an orthonormal factor space and solves a
constrained least-squares problem for the other factor. Only finite updates
that retain all regional constraints and lower the local pair error are
accepted; `dmt_refine_sweeps` caps the number of sweeps (default 4). Records
include the feasible seed error, final pair error and accepted ALS updates.
Neither refinement proves a global optimum, and lowering pair error does not
necessarily reduce error in the full PEPO or a later trajectory. See the
[4×5 comparison](../../development/notes/2026-11-17-pepo-als-investigation.md).

### Weighted regional objective

Keep the `regions` constraints hard and optionally replace the pair error by
an absolute weighted sum of other regional errors:

```python
opt = PepoOptimizer(
    rho, gates, chi=4, mode="dmt", regions="L", boundary_chi=8,
    dmt_refine_method="als",
    dmt_objective_regions=[
        (((0, 0), (0, 1)), 1.0),
        (((1, 1), (1, 2), (2, 1), (2, 2)), 2.0),
    ],
)
```

Each item is `(region, weight)` with a finite nonnegative weight. A mapping
from coordinate tuples to weights is also accepted. Duplicate weights sum;
zero weights are ignored. The objective is the **sum**, with no normalization
by region size or target norm. Protected and weighted regions share maps when
identical. All maps are frozen single-layer contractions in the chosen
environment, and the map budget includes both sets of regions.

The result is a feasible-seed local search; it does not guarantee the global
minimum. ALS uses a constrained nullspace least-squares update and SLSQP uses
the weighted objective with hard constraints. Unmeasured directions can be
poorly controlled, so accepted weighted updates default to a pair-error guard
`dmt_objective_max_pair_growth=2.0`: the final gauge-dependent pair error
must not exceed twice the seed error. Set a different factor (at least one),
or `None` to disable this safeguard. The guard changes the explored feasible
set and does not make the pair error a physical global error.

For small lattices, using all sites as a soft region makes this objective the
full PEPO Frobenius error (up to the common network exponent). Its map has
`4**N` output entries for qubits and becomes impractical as the lattice grows.
`dmt_svd_mix_seeds=1` optionally mixes one discarded singular direction into
the feasible factors before refinement. Cross terms can be invisible to a
loopy PEPO environment; the seed is accepted only if it improves the chosen
objective and passes all hard constraints and the pair-error safeguard. Up to
eight directions can be requested. Disabling the pair safeguard can permit
large gauge-dependent factors, even when the measured objective is small.

```python
# Small-system experiment: protect every L and optimize the full density.
all_sites = tuple(rho.gen_site_coos())
opt = PepoOptimizer(
    rho, gates, chi=1, mode="dmt", regions="L",
    dmt_refine_method="als", dmt_objective_regions=[(all_sites, 1.0)],
    dmt_svd_mix_seeds=1,
)
```

In the parity-density experiments, the default pair-error guard rejected a
physically accurate mixed seed because its pair-coordinate error grew. The
tests explicitly set `dmt_objective_max_pair_growth=None` and independently
check the full density; disabling the guard is not generally safe.

Records report `seed_objective`, `objective_value`, and `objective_exponent`.
The first two use the PEPO mantissa; multiply by `10**(2*objective_exponent)`
to obtain the corresponding absolute squared cost when representable. See
the [weighted 4×5 investigation](../../development/notes/2026-11-17-pepo-weighted-dmt.md)
for an independent comparison and its limitations.

Reports contain the maximum scaled regional residual, local pair error, and
whether objective refinement improved the feasible seed. Each residual is
scaled by the larger of the target reduced-operator norm and a small map-based
floor. The pair error is gauge-dependent and is not a global PEPO error.
`boundary_chi=None` uses exact contractions. A positive `boundary_chi` uses
Quimb single-layer boundary MPS: `fit_mode="direct"` uses SVD compression;
`fit_mode="dmrg"` uses Quimb's variational 1D FIT. `boundary_kwargs` accepts
`cutoff` (default zero) and `n_iter` for DMRG (default 10). The maps are built
once and held fixed during each pair solve. `boundary_chi="auto"` chooses
`max(4, 2 * chi)` as an initial cap, not an accuracy guarantee.

`dmt_cache=True` reuses regional maps across updates of the same active pair
within a run, while invalidating maps if an updated site lies outside their
active pair. `dmt_cache=False` rebuilds every map. The bounded LRU cache holds
at most `dmt_cache_max_elements` complex entries (default one million); maps
larger than the limit are not retained. Step records expose cumulative hits,
misses, evictions, invalidations and retained size under `map_cache`. A new
`run()` starts with an empty cache, so external changes to `state` between runs
cannot reuse stale maps. Identical regions are deduplicated. This caches whole
maps for repeated pairs; it does not yet share numerical boundary strips
between distinct pairs or regions.
The direct path calls Quimb's `contract_boundary` with its `direct` 1D
compressor, the same compression method selected by Pepsy's boundary fitter.
The feasibility and objective-refinement solvers use analytic real Jacobians
of the complex pair factors; nonfinite targets and maps are rejected.

With finite boundary compression, strict residuals refer to those **approximate
maps**. They are not a certificate of the exact PEPO marginals: independently
check with a larger boundary dimension or exact small-system contractions.
The bounding rectangle containing the active pair and selected region is
left uncompressed, so widely separated regions can limit the speedup.
`dmt_max_nfev` limits solver work, and `dmt_max_map_elements` limits the total
number of explicitly materialized map entries and active open-leg tensors.
This remains a prototype for modest sizes, not a matrix-free large-lattice
algorithm. DMT uses an exact gate target and does not currently apply `cutoff`
to its protected split.

No mode guarantees positivity after a lossy split. Real Pauli cores preserve
Hermiticity by construction. Ordinary complex splits can lose Hermiticity.
