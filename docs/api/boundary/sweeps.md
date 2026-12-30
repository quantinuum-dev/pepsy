# Boundary sweeps and patch contractions

## Patch contractions

`pepsy.boundary.PatchContract` builds a reusable plan from tensor IDs,
connected regions, or sliding lattice windows. Choose the execution call
based on the result you need.

| Call | Input and result |
| --- | --- |
| `contract(tn, output_inds=...)` | Execute the configured sweep or region contraction. Return a scalar or a tensor with the requested open indices. |
| `contract_batch(networks, output_inds=...)` | Run the same exact or CMI sweep on aligned networks. Return a tensor with a leading batch index. |
| `contract_bp(tn, norm="2norm", ...)` | Run a loop-cluster expansion over the patches. Return a `LoopClusterResult` with the estimate, messages, and convergence diagnostics. |
| `contract_open(tn, output_inds=...)` | Estimate a normalized double layer with open physical or virtual legs. Pass a prepared pair instead of `tn` for a gate environment. |
| `contract_bonds(tn, bonds=...)` | Return a dictionary of four-leg environments, one independent virtual cut per requested bond. |

For a sparse scalar sweep, call `contract` with `boundary="frontier"`.
Choose [nonnegative selection](#sparse-frontier-sweeps-experimental)
or [BP-guided pruning](#bp-guided-frontier-experimental).

An exact sweep absorbs each tensor at its first occurrence. Exact sweeps
and scalar BP contractions reuse their geometry and contraction trees
across networks with the same topology and dimensions.

```python
from pepsy.boundary import PatchContract

runner = PatchContract(patches, boundary="exact", batch_size=16)
value = runner.contract(tn, output_inds=logical_inds)
batch = runner.contract_batch(networks, output_inds=logical_inds)
```

Pass `output_inds=()` for a scalar. `contract_batch` shares one sweep schedule
across identical topologies and returns a tensor with a leading batch index.
Dense Torch and JAX arrays use `vmap` on the cached Cotengra tree for each step.
JAX also keeps a `jit` wrapper per tree and mapping pattern, so calls with
matching batch shapes and dtypes reuse compiled kernels as values change.
Exact sweeps keep identical operands unbatched. `batch_size` limits the number of
lanes per dispatch and defaults to 32. Each sweep step consumes the preceding
boundary. `workers` runs independent marginals or scalar BP jobs concurrently.

### Open PEPS environments

Use `contract_open` on a dense single-layer state for an open double layer.
Use `contract(..., output_inds=...)` with exact or CMI boundaries for a
single-layer sweep. The scalar SU and BP products still require closed networks.

For a 10×10 PEPS with separate SU weights, select the inner 4×4 cluster
from the core. The selected tensors keep their original IDs. Pass the
**full** core to the contraction so the exterior bonds remain identifiable.

```python
from itertools import product
from pepsy.boundary import PatchContract
from pepsy.bp import prepare_reduced_bond_pair

where = ((4, 4), (4, 5))
sites = list(product(range(3, 7), repeat=2))
tags = [core.site_tag(*xy) for xy in sites]
cluster = core.select(tags, which="any")
coords = {next(iter(core.tag_map[tag])): xy for tag, xy in zip(tags, sites)}
plan = PatchContract.from_sliding_windows(
    cluster, (4, 3), coordinates=coords, boundary="su",
)
physical = tuple(core.site_ind(*xy) for xy in where)
rho = plan.contract_open(core, output_inds=physical, gauges=weights)
cut = plan.contract_open(core, output_inds=(core.bond(*where),), gauges=weights)
pair = prepare_reduced_bond_pair(core, weights, where=where, run_bp=False)
env, report = plan.contract_open(pair, return_report=True)
```

For one direct cluster, use `PatchContract([set(coords)], boundary="su")`.
Extra `support` tensor IDs or PEPS coordinates pin a larger base in every
term. Both endpoints of a cut link or a reduced pair are always pinned.
Physical outputs are automatically pinned too.

| Request | Returned Quimb tensor and normalization |
| --- | --- |
| Physical ket indices in the desired order | Ket legs followed by matching bra legs. Tracing each pair gives unit trace. |
| An internal bond name | Two ket ends in tensor-map order followed by their two bra partners. Contracting both pairs of ends with identities gives one. |
| A prepared pair | Ket-left, ket-right, bra-left, bra-right in the fixed QR/LQ basis. Inserting the pre-gate reduced pair gives one. |

Combine physical and virtual requests in one `output_inds` sequence.
Each virtual name expands to two consecutive ket legs. Read the generated
names from `result.inds`. Supply separate SU weights when opening a virtual
link to fix its basis. For physical outputs, omitting weights runs the
plan's SU sweeps on a copy. A prepared pair supplies its own boundary data.

For BP, create the same cover with `boundary="bp"`. Pass a physical network
with directed D2BP matrices keyed by `(bond, destination_tid)`. The network
route Hermitianizes and PSD-projects the cut messages on a private copy,
matching the default pair preparation even for finite DIIS runs. Omit messages
to solve once per call, or reuse a frozen snapshot as below.

```python
from pepsy.bp import two_norm_bp

state = pair.tn
bp = two_norm_bp(state, max_iterations=40, tol=1e-7)
bp_plan = PatchContract(plan.patches, boundary="bp")
rho_bp = bp_plan.contract_open(state, output_inds=physical, messages=bp.messages)
bp_pair = prepare_reduced_bond_pair(
    state, where=where, boundary_messages=bp.messages, run_bp=False,
)
env_bp = bp_plan.contract_open(bp_pair)
```

Each window includes the common support before intersection counting.
For each retained region $R$, let $E_R$ be its open tensor and $z_R$ the
positive scalar obtained by closing its outputs as in the table. With
signed counts $c_R$, the approximation before PSD correction is

$$
{\color{blue}\widehat E}=\sum_R c_R\,
{\color{purple}\frac{E_R}{z_R}}.
$$

For two overlapping 4×3 windows this adds the two normalized windows and
subtracts their normalized 4×2 overlap. A single full-network region gives
the exact normalized result. A smaller cluster still approximates the
discarded exterior. The TN exponent cancels from each ratio.

The sum is Hermitianized. By default, negative eigenvalues are clipped
once after summation and the reference normalization is restored.
`psd_project=False` skips the eigensolve. Inspect `report.region_counts`
alongside `report.region_costs`, `report.raw_min_eigenvalue` and
`report.clipped_eigenvalues`. Costs cover contraction trees only.
The plan reuses topology and paths while reading fresh arrays. For custom
path search use a reusable optimizer across different region shapes.
Dense eager execution is supported. The validation and diagnostic scalars
can synchronize accelerators. See [reduced ALS](../bp.md#open-patch-als).

For [simultaneous compression](../optimizers/peps.md#simultaneous-patch-compression),
request multiple **independent** cuts in one call. Each result follows
the same endpoint order and normalization as opening that bond alone.

```python
all_envs = bp_plan.contract_bonds(state, bonds=[state.bond(*where)], messages=bp.messages)
env = all_envs[state.bond(*where)]
```

Omit `bonds` for all internal indices of the input. The cover must contain
both endpoints of each selected bond. Use `gauges=weights` with an SU core.
A BP plan solves once when messages are omitted. Calling `contract_open`
with several indices instead returns a single joint tensor.

For a factored PEPO application, build the cover on the **base PEPS**.
Pass `layers=U.apply(state, contract=False, compress=False)` to
`contract_bonds(state, ...)`. Select cuts by the base virtual index names.
The [grouped-site BP messages](../bp.md#grouped-site-bp) close both
layers together. Each returned axis pairs the PEPS and PEPO edge indices
in that order, with the PEPO index varying fastest. A bond of dimensions
$D$ and $K$ gives an environment of shape $(DK, DK, DK, DK)$.

The plan shares intersection counts and groups equivalent contraction
trees across translated cuts. During a layered evaluation, each dangling
tree outside the pinned endpoints contracts once into a directed density
for a given set of incoming branches. Other cuts with that subtree reuse
its value. Tree regions reduce to two densities with a shared open cut.
This elimination is exact even at finite BP residual. Every new evaluation
refreshes tensors, caps and intermediate values.
Disconnected scalar spectators cancel before contraction under the usual
positive regional norm assumption. Torch and JAX use mapped expressions,
NumPy uses a leading batch index, and sliced trees run one lane at a time.

### Native fermionic networks

`boundary="exact"` preserves Symmray's graded arrays on open frontiers.
Use `contract(state, output_inds=...)` for open physical indices, or contract
`state.make_norm()` for a scalar squared norm. A disconnected component can
close to a scalar while subsequent patches continue with graded arrays.
A scalar `contract_batch` runs one graded sweep per input and stacks the
resulting scalars. Use individual sweeps for open Symmray outputs.
### BP loop-cluster contractions

Call `contract_bp(state)` with the original wavefunction to estimate its
squared norm using [D2BP loop corrections](../bp.md). This applies to PEPS,
MPS, and wavefunctions on irregular pairwise graphs. A PEPO input gives an
estimate of its squared Frobenius norm. Use explicit tensor IDs or
`from_connected_regions` for graphs without lattice coordinates.

```python
from pepsy.boundary import PatchContract

plan = PatchContract.from_connected_regions(
    state, max_region_size=3, bp_options={"bp_runner": "relay", "tol": 1e-9},
)
result = plan.contract_bp(state)
squared_norm = result.estimate
next_result = plan.contract_bp(next_state, messages=result.messages)
```

Both plain and relay D2BP handle changing sparse U(1) charge support and
uniform flat Z₂ messages.
Pass `messages=result.messages` to warm-start on a compatible network.
Use `run_bp=False` to expand with those messages directly, or
`result.expand(other_plan.patches)` to apply a different cover to the
same converged BP state. Per-call options override the plan's `bp_options`.

For a closed scalar graph, use `contract_bp(tn, norm="1norm")` to get the
D1BP estimate and diagnostics. The scalar shortcut `contract(tn)` with
`boundary="bp"` returns the D1BP estimate and supports `return_report=True`.
Through this shortcut, supplying messages uses them directly unless the
plan sets `bp_options={"run_bp": True}`.

### Approximate boundaries

For a dense, closed, single-layer network, choose the messages used to close
each patch and its intersections. The scalar region product combines the
closed contractions by inclusion–exclusion.

| Boundary | Incoming vector on each cut bond |
| --- | --- |
| `"uniform"` | All ones, so the virtual index is summed with equal weights. |
| `"bp-one-step"` | One parallel D1BP update starting from all ones. Each incoming message uses the tensor at the other end of the cut bond. If the updated pair cannot be normalized, that bond keeps its uniform messages. |
| `"su"` | Simple-update bond weights computed once per input or supplied with an SU core. No BP iteration is required. |
| `"bp"` | D1BP runs by default. Pass `messages` to reuse a previously computed boundary. |

```python
for boundary in ("uniform", "bp-one-step", "su", "bp"):
    plan = PatchContract.from_sliding_windows(flat_tn, (2, 2), boundary=boundary)
    value, report = plan.contract(flat_tn, return_report=True)
```

The first two choices build fresh messages from the input geometry or tensor
values on each call and reuse the cached region schedule and contraction
paths. They use their fixed boundary directly, including on signed networks.
Reports count region contractions. Use the explicit `contract_bp` call when
you need a BP solve or its convergence diagnostics.

### Simple-update boundaries

Use `boundary="su"` on a dense, closed network with pairwise bonds.
The default runs two sequential SU sweeps on a copy. For parallel matrix
operations on equal-shaped pairs, select the
[batched schedule](../bp.md#simple-update-schedules).

```python
from pepsy.boundary import PatchContract

plan = PatchContract.from_sliding_windows(
    tn, (2, 2), boundary="su",
    su_options={"schedule": "batched", "max_iterations": 2, "batch_size": 64},
)
value, report = plan.contract(tn, return_report=True)
```

Each call refreshes the weights before evaluating the patches and their
intersections. The report counts region contractions and excludes the
gauging work. The SU batch size controls bond pairs within a sweep.
The plan's own `batch_size` controls compatible region contractions.

An exactly zero or very small pair norm can prevent sequential SU from
normalizing its weights. With automatic scheduling and standard controls,
Pepsy warns and retries from the original input using scaled batched
splits on NumPy, Torch and JAX. An explicit `schedule` disables this retry.

For a window-size study, gauge once and use the same core and separate
weights for every cover. Passing `gauges` skips the SU sweeps.

```python
from pepsy.bp import gauge_all_simple

core, weights, info = gauge_all_simple(tn, schedule="batched", max_iterations=2)
for shape in ((2, 2), (2, 3), (3, 3)):
    plan = PatchContract.from_sliding_windows(core, shape, boundary="su")
    value = plan.contract(core, gauges=weights)
```

For large scales, pass `equalize_norms=True` to batched SU and request a
base-ten mantissa and exponent from the patch plan.

```python
plan = PatchContract.from_sliding_windows(
    tn, (3, 3), boundary="su",
    su_options={"schedule": "batched", "equalize_norms": True},
    bp_options={"strip_exponent": True},
)
mantissa, exponent = plan.contract(tn)
```

The product formula adds the network exponent once. Each region
contributes its own exponent with its signed count, including intersections.
For nonzero region values $Z_r=m_r10^{e_r}$ the total exponent is

$$
{color{blue}E} = E_{\rm core}
  + \sum_r {\color{purple}c_r}\left(e_r+\log_{10}|m_r|\right).
$$

The phase stays in the mantissa. Keep the pair separate if
$10^E$ would exceed the dtype range. The ordinary scalar result uses
the same intermediate rescaling. On JAX use the explicit batched schedule
to trace direct SU and the scalar estimate together.

Keep the weights separate from the core. The contraction inserts
$\sqrt{\lambda}$ on both ends of each internal bond and closes each cut
with a vector proportional to $\sqrt{\lambda}$. Supplying a core with
the weights already absorbed would count them twice. The estimate uses
full regions even if the SU weights have converged. A finite window can
depend on the sweep order and the number of sweeps. Check convergence
with window size on the same weights.

### Conditional boundaries

`boundary="cmi"` contracts overlapping marginal groups on a nonnegative real
dense frontier. `boundary_groups={step: [(left, right), ...]}` supplies candidate
covers of that cut. All surviving output indices belong to both groups. The
cover with the smallest maximum cross-group conditional mutual information
is selected. Each score conditions on the shared indices and uses pair
marginals across the two exclusive groups. `max_overlap_size` sets the overlap for
automatically generated covers. An explicit empty candidate list keeps the
joint boundary. When a cover mapping is supplied, unlisted cuts also keep
the joint boundary. Pass `boundary_support` to retain exact constraints on the
frontier while preserving the selected shared marginal. The result is an
approximation whose accuracy depends on the chosen covers.

Set `max_peak_entries` on `PatchContract` to check the contraction tree's
estimated live entries before each dispatch. The limit applies to CMI
probes, marginals, and the scalar contraction, and also works for exact
sweeps. Mapped batches count all lanes dispatched together, while sliced
mapped trees count one lane at a time. An over-budget tree raises
`pepsy.bp.CompressionBudgetError`. Set `batch_size` to control how many
lanes share a dispatch. Use `max_frontier_entries` as a separate limit on
materialized marginals and probes per input. The tree limit covers
contractions and excludes concurrent allocations and eigensolver work.

### Complex CMI boundaries

`boundary="cmi"` also accepts dense complex amplitudes. For every assignment
of the shared indices $s$, the frontier defines a matrix $A_s$ between the
two exclusive groups. The complex closure keeps its dominant Schmidt
component. It contracts a reduced Gram matrix on the smaller exclusive
group and projects the original amplitudes onto the leading eigenvector,
preserving phase in the reconstructed factors. The rank-one projection is
exact when each $A_s$ has rank at most one.

With multiple covers, the score is twice the conditional Schmidt entropy,
averaged over shared assignments with weights proportional to
$\lVert A_s\rVert_F^2$. Each tensor is rescaled at fixed $s$ before
forming the Gram matrix to protect small slices from underflow. Cover
scores restore the original weights, and projection uses the original
amplitudes. Real tensors in a complex network are converted to its
common complex precision. Support factors are nonnegative real masks.
After applying a mask the complex route preserves the retained squared
norm per shared assignment.

The same `contract` and `contract_batch` calls apply. The frontier limit also
checks each complex Gram output, whose exclusive dimension is squared.
Contraction reports account for the Gram and projection contractions.
Eigendecomposition work is separate. Fixed-cover gradients use the backend's
native eigendecomposition and depend on spectral separation. A tied leading
eigenvalue can give a nonsmooth projection. A batch mixing real-only and
complex networks evaluates each with its own closure.

### Scalar BP region contractions

For a closed scalar network with ungraded arrays, `boundary="bp"` dispatches
to the 1-norm loop-cluster expansion. Its inclusion–exclusion geometry
includes intersections of any order. Use
`pepsy.bp.linked_cluster_expand` for the separate connected-polymer
expansion of the log contraction.

Set `bp_options={"autoreduce": True}` to prune tree branches after BP
converges. Frozen messages, `boundary="uniform"`, `boundary="bp-one-step"`
and unconverged solves retain complete regions. A fully pruned region
contributes one in the normalized product and its signed count in a sum.

On Torch and JAX, the BP closure groups independent regions by ordered tensor
connectivity, shape, dtype, and device. Groups share a cached tree even when
their bond names differ. The weighted reduction follows the original region
order. Set `batch_size=1` to use individual BP jobs. Sliced trees preserve
their contraction workspace by executing one lane at a time.

### JAX batches of CMI sweeps

Use aligned JAX networks with a fixed cover at each cut, including the default
centered cover. The batch index keeps the marginals of each network
independent. Each contraction maps over the lanes, and JAX reuses compiled
contraction kernels. Arrays keep their device placement. The input check
reduces validity on the device and reads back a scalar. When a cut has
multiple candidate covers, eager batching contracts the CMI probes together,
chooses a cover for each lane, and runs lanes with the same cover together.
Lanes can regroup at subsequent cuts. The output retains the input order.
JAX tracing uses one fixed cover per cut.

```python
plan = PatchContract.from_sliding_windows(template, (template.Lx, 1), boundary="cmi")
batch = plan.contract_batch(networks).data
```

To compile a whole fixed-cover sweep, trace a function of the tensor arrays.
Use `validate_cmi=False` when the caller ensures finite complex amplitudes or
finite nonnegative real inputs, and valid support factors.

```python
import jax

def contract_arrays(*arrays):
    tn = template.copy()
    for tensor, array in zip(tn.tensors, arrays, strict=True):
        tensor.modify(data=array)
    return plan.contract(tn, validate_cmi=False)

contract_many = jax.jit(jax.vmap(contract_arrays))
values = contract_many(*arrays_by_tensor)
```

Each entry of `arrays_by_tensor` has a leading batch axis and the shape of
one tensor on its remaining axes.

### Sparse frontier sweeps (experimental)

For a **closed, nonnegative real NumPy network**, use `FrontierOptimizer`
to search for a sweep and keep at most `max_states` assignments per cut.

```python
import quimb.tensor as qtn
from pepsy.boundary import FrontierOptimizer

tn = qtn.TN2D_classical_ising_partition_function(6, 6, beta=0.44)
options = {"max_states": 128, "selection": "reweighted", "seed": 42, "lookahead": 0.8}
opt = FrontierOptimizer(**options, max_repeats=32)
z = tn.contract(all, optimize=opt)
```

For hyperindices pass `output_inds=()` explicitly. Reuse `opt` for matching
topologies. Its cache holds up to 16 orders and trees, independent of tensor
values. For large scales request `strip_exponent=True` to return a mantissa
and a base-10 exponent. Quimb applies the parent network's exponent.

**Keep the tree to replay pruning.** A bare path records only dense pairwise
contractions. Cotengra's tree FLOP and size estimates describe that dense path.
The installed Cotengra version contracts one or two operands exactly before
dispatching custom optimizers. Use `PatchContract` to enforce pruning and
input checks on those networks.

For diagnostics or custom patches, reuse the tree's operand order or supply
ordered sets of tensor IDs. Overlapping patches absorb each tensor only once.

```python
from pepsy.boundary import PatchContract
from pepsy.tensors import build_optimizer

tree = tn.contraction_tree(optimize=opt, output_inds=())
ids = tuple(tn.tensor_map)
patches = [(ids[i],) for i in tree.frontier_order]
runner = PatchContract(patches, boundary="frontier", frontier_options=options,
                       optimize=build_optimizer(parallel=False))
z_replay, report = runner.contract(tn, return_report=True)
print(z_replay, max(s.width for s in report.frontier_steps))

# Search for a linear order once, then reuse it across matching networks.
ordered = PatchContract.from_frontier_order(
    tn, frontier_options={"max_states": 128}, max_repeats=32
)
z_ordered = ordered.contract(tn)
```

**Ordering.** An explicit schedule fixes the nonnegative sweep. Its `optimize` argument
controls local contractions inside patches. `from_frontier_order` builds
singleton patches from Cotengra trees. It scores forward and reverse leaf
orders and connected walks by cut dimension, total branch count and peak
branch count. An explicit `optimize` there supplies the tree.
Otherwise `max_repeats` controls the
search. Reuse `runner.patches` to replay an order with a different budget
or seed. `from_sliding_windows` also accepts `boundary="frontier"`.

**Sparse boundary.** Each label $a$ stores one value $s_{ia}$ per live
index $r_i$. The state index is shared by the entire cut.

$$
{\color{purple}\widetilde T}(r_1,\ldots,r_m)
=\sum_{a=1}^k {\color{green}w_a}
\prod_{i=1}^m {\color{blue}\delta_{r_i,s_{ia}}},\qquad k\le K.
$$

The delta factors are integer gathers. A multi-tensor patch contracts its
distinct incoming assignments together on one shared index. Let $g(a)$
denote the surviving old values and $y$ the new legs. The sweep merges
matching outputs before selection.

$$
{\color{purple}C_{g,y}}
=\sum_a {\color{blue}\delta_{g,g(a)}}\,{\color{green}w_a}\,A_{a,y}.
$$

The kernel performs this sum in log space. A singleton without traces
needs only indexing and a transpose. Adaptive selection uses ranking or
sampling, followed by a gather of the selected rows. No SVD is needed.
`report.batch_sizes` counts distinct inputs per patch and
`report.frontier_steps` records branches, merged candidates and retained rows.

**Selection.** Supply a positive integer `max_states`. Each patch fixes only
the incoming indices it touches, sums internal indices and merges identical
outgoing labels. By default selection ranks accumulated weights. Set
`lookahead` to an exponent $\alpha$ between zero (default) and one to
score local continuations when pruning.

$$
{\color{purple}Q_x}={\color{green}w_x}\,{\color{blue}\widehat R_x}^{\,\alpha}.
$$

With a label fixed, lookahead evaluates neighboring unprocessed tensors
with at most one free index. Factors sharing a free index multiply before
summing that index. Their local sums and any fully fixed factors multiply
to give $\widehat R_x$. A zero proves the label cannot finish. The score
guides selection only. The sweep carries the original or reweighted mass.

- `"topk"` (default) retains the highest scores with lexicographic tie
  breaking. Dropping nonnegative contributions gives a lower bound in exact
  arithmetic. If all labels fit at every cut, the contraction is exact.
- `"reweighted"` keeps large weights with certainty and samples the remaining
  labels without replacement. When pruning, choose the threshold so that
  the inclusion probabilities sum to the budget.

$$
{\color{blue}\pi_x}=\min(1,Q_x/\tau),\qquad
\sum_x{\color{blue}\pi_x}=K,\qquad
{\color{purple}\widetilde w_x}=
\mathbf 1[x\ {\rm selected}]\,w_x/{\color{blue}\pi_x}.
$$

The expected unnormalized scalar equals the exact contraction in exact
arithmetic. Average independent scalar estimates, including zeros. A fixed
integer `seed` restarts the same random stream on every call. Omit it or use
distinct seeds for independent runs. Seeding applies to selection only.
Keep the same order when comparing seeds. The sweep factors out reversible
powers of two before scoring to reduce sensitivity to tensor rescaling.

**Cost.** For $k$ incoming labels and $b$ new dimension-$D$ legs,
the patch can generate $kD^b$ branches before merging. The cap applies after
merging. Local contraction workspace and candidate storage can exceed it.
Use `frontier_options["max_states"]` here. The dense-sweep limits
`max_frontier_entries` and `max_peak_entries` are unsupported for Frontier.
The runner stores boundary weights in log space, evaluates local NumPy
patches in float64 and applies `tn.exponent` once. It returns the scalar
in the input floating result dtype, or float64 for integer inputs. Use
smaller patches if local contractions exceed float64 range. Open outputs,
signed or complex tensors, accelerator backends and multi-network batch calls are
unsupported on this route.
See the [Ising checks and timing comparisons](../../development/notes/2026-12-22-patch-frontier.md#vectorized-engine-and-quimb-adapter).

### BP-guided Frontier (experimental)

Set `basis` in `PatchContract`'s `frontier_options` to retain at most $K$
complete assignments in BP coordinates. For a PEPS ket, the following
computes an approximation to $\langle\psi|\psi\rangle$.

```python
import quimb.tensor as qtn
from pepsy.boundary import PatchContract

ket = qtn.PEPS.rand(3, 3, bond_dim=2, seed=10)
options = dict(basis="gram", norm="2norm", max_states=64, env_k=128, window=3)
runner = PatchContract.from_sliding_windows(
    ket, (1, 1), boundary="frontier", frontier_options=options
)
z2, report = runner.contract(ket, return_report=True)
print(z2, report.frontier_bp_max_mdiff)
print([s.step for s in report.frontier_steps])
```

**Choose the network.** Use `norm="1norm"` (default) to contract a closed
pairwise scalar network, including a pre-fused double layer. Use
`norm="2norm"` on the ket. Each site sums over all its dangling physical
indices and fuses each ket-bra bond in ket-major order. The squared norm
uses twice the ket's base-10 exponent. Tensor IDs, tags and input data
are preserved.

$$
{\color{blue}\widetilde T}_{(a,a'),(b,b'),\ldots}
=\sum_p {\color{green}B^p_{a,b,\ldots}}
         \overline{B^p_{a',b',\ldots}},\qquad
{\color{purple}d_e}=D_e^2 .
$$

**Choose the basis.** The first column at each end of an edge is the
incoming BP vector up to normalization. Opposite frames are bilinear
duals, $F_a F_b^\top=I$. The all-zero label is the BP vacuum.

| `basis` | Remaining columns |
| --- | --- |
| `"bp"` | Use the original dual completion. Positive real messages use a balanced Householder frame. |
| `"gram"` | Rotate excited columns by the eigenvectors of a local two-site Gram matrix. Requires nonzero local vacuum amplitudes. |
| `"block_bp"` | Solve BP after contracting disjoint patches and fusing parallel bonds. |
| `"block_gram"` | Use the same blocked graph and rotate the excited columns of each fused bond. |
| `"parity"` | Combine exchanged digits into normalized sums and differences. Requires a real norm with square fused dimensions and exchange-symmetric messages. |

**How Gram chooses the columns.** Consider an edge $e=(a,b)$ of
dimension $d_e$. Start with the ordinary BP frames on every edge.
Divide each transformed site tensor by its all-zero entry. Move the
axis for $e$ to the front, exclude row zero and flatten all other axes
into columns. This gives $A,B$ with $d_e-1$ rows each. The column
counts may differ. Concatenate $\overline A$ and $B$ horizontally.

$$
X=[\,\overline A\;\;B\,],\qquad
{\color{blue}G_e}=XX^\dagger=\overline A A^\top+B B^\dagger
= {\color{purple}U}\Lambda U^\dagger,\qquad
\lambda_1\ge\cdots\ge\lambda_{d_e-1}.
$$

For real tensors this is $AA^\top+BB^\top$. The first $r$ eigenvectors
maximize the combined squared amplitude in $r$ orthogonal directions,

$$
\max_{V^\dagger V=I_r}\|V^\dagger X\|_F^2
= {\color{green}\sum_{i=1}^{r}\lambda_i}.
$$

Compute all rotations from the original sites. Multiply the excited
columns of $F_a$ by $U$ and those of $F_b$ by $\overline U$.
Leave both vacuum columns fixed. For a $D=3$ PEPS norm this diagonalizes
an $8\times8$ matrix per edge and **keeps all eight directions**.
Only the later sweep prunes complete assignments. This local objective
does not optimize the final scalar error. Degenerate eigenspaces admit
multiple bases that can yield different finite-$K$ results.

**Choose the pruning and order.** A patch contracts its internal legs and
sums signed or complex contributions with identical outgoing labels. Keep
the nonzero vacuum and rank the remaining assignments by

$$
{\color{blue}S_s}=|L_s|\,|{\color{green}\widehat R_s}|^\alpha .
$$

The forward table carries the original $L_s$ up to a common positive
scale. The reverse table estimates a joint continuation on the **same**
cut. It keeps `env_k` assignments by magnitude, including the vacuum.
Missing labels have zero magnitude in an exact suffix. A pruned suffix
uses its smallest retained magnitude as a fallback.

| `frontier_options` key | Default | Meaning |
| --- | --- | --- |
| `max_states` | required | Positive $K$ including the vacuum. |
| `ranking` | `"environment"` | Use the joint score above. `"magnitude"` selects by $\lvert L_s\rvert$ alone. |
| `alpha` | `0.8` | Exponent in $[0,1]$. Zero gives magnitude selection. |
| `env_k` | `max_states` | Independent positive reverse budget. |
| `window` | `1` | Number of pending, nonempty patches eligible for an order trial. One replays the input order. |
| `cost_weight` | `1e-7` | Nonnegative penalty on relative branch count. |
| `tie_order` | working graph's index order | Optional permutation of all working virtual index names for lexicographic ties. |

Supply explicit patches or a sliding cover to choose the base order.
For site bases, `PatchContract.from_frontier_order` searches the virtual graph using fused
dimensions for a ket. Each tensor belongs to the first patch covering it
in the base order. Reordering moves those disjoint blocks as units.
The first patch stays fixed. Later trials may move a neighboring patch
forward if every affected cut remains within the original maximum number
of legs. A width bound alone does not bound the product of unequal dimensions.

Trials minimize the discarded fraction of $\sum_s |L_s\widehat R_s|$
plus `cost_weight` times the trial's branches divided by the largest trial
branch count at that step. The suffix includes delayed patches. With
magnitude ranking the guide still scores order trials when `window > 1`.
Fixed magnitude sweeps skip the reverse pass and report discarded prefix
magnitude. This also supplies the fallback when total estimated mass vanishes.

**BP and diagnostics.** By default each call solves D1BP on the working
graph with `tol=1e-10`, `tol_abs=tol`, `max_iterations=1000` and `diis=False`.
Override these with `bp_options`. A failed solve raises. Supply
`contract(tn, messages=...)` to freeze incoming `(index, tensor_id)` vectors
on this graph. A fused bond of dimension $D^2$ needs a vector of that
length. Frozen messages receive no convergence check. Use
`bp_options={"run_bp": True}` to warm-start a solve.

`report.frontier_bp_iterations` and `frontier_bp_max_mdiff` are available
for a solve. Each `FrontierStats.trials` lists `FrontierTrial` proposals
in ascending objective order, winner first. `step` is the original patch
position. `loss` is the discarded fraction used in the objective.
`retained_weight_fraction` uses absolute prefix weights. Region costs
cover chosen forward blocks. Their `tensor_ids` list the tensors actually
absorbed at that step. Sum proposal `branches` for forward trial work.
`report.frontier_reverse_branches` counts reverse expansions including
trial continuations. Neither includes the BP solve or basis setup.

**Scope.** Use finite floating-point NumPy tensors on pairwise graphs
without self-traces. Calculations use at least double precision and return
the input result dtype. BP message pairs need nonzero overlap. Scalar
outputs only. This deterministic mode excludes `selection`, `seed` and
`lookahead`. `FrontierOptimizer` retains its nonnegative interface.
The reverse tables cost $O(NmK_{\rm env})$ entries for $N$ blocks and
maximum cut width $m$. Temporary branches can exceed either budget.

With singleton patches and a nonzero BP vacuum, $K=1$ recovers the BP
estimate. A multi-tensor block can already close loops internally.
Keeping every forward assignment gives exact contraction up to roundoff.
Finite-$K$ loss gives no scalar error bound. A truncated norm may have
a negative real part or a residual imaginary component. Inspect the
returned value before taking a square root.
See the [PEPS comparison and validation](../../development/notes/2026-12-23-patch-bp-frontier.md)
and [comparison with partitioned network expansions](../../development/notes/2026-12-23-frontier-evenbly.md).

#### Disjoint block BP and Gram

Use `block_gram` when several bonds connect the same two blocks. Two binary
bonds give a four-dimensional fused bond. Fixing the BP column leaves
three directions to rotate. Compare with `block_bp` on the same partition
to measure the effect of that rotation.

```python
import numpy as np
import quimb.tensor as qtn
from pepsy.boundary import PatchContract
from pepsy.bp import one_norm_bp

tn = qtn.TN2D_from_fill_fn(np.random.default_rng(0).random, 6, 6, 2)
options = dict(basis="block_gram", block_shape=(2, 2), max_states=16,
               ranking="environment", max_block_entries=256)
plan = PatchContract.from_sliding_windows(
    tn, (2, 2), boundary="frontier", frontier_options=options
)
value, report = plan.contract(tn, return_report=True)

# Optional paired comparison with one fixed point on the fused graph.
work = plan.frontier_network(tn)
bp = one_norm_bp(work, method="d1bp", tol=1e-10, tol_abs=1e-10, diis=False)
assert bp.converged
control = PatchContract(plan.patches, boundary="frontier",
                        frontier_options=dict(basis="block_bp", max_states=16))
gram_value = plan.contract(tn, messages=bp.messages)
bp_value = control.contract(tn, messages=bp.messages)
```

**Partition.** For both block bases, `from_sliding_windows` tiles from the
minimum coordinate in each axis, keeps smaller edge blocks and skips holes.
The stride equals the window shape. Omit `block_shape` to infer it from
the window shape. Explicit values must agree. On a graph, a scalar width
groups consecutive tensors in the sweep order. Alternatively pass a
disjoint cover of all tensor IDs directly to `PatchContract`.

**Working graph.** Each call forms the local squared norm first if
`norm="2norm"`, contracts each block exactly with `optimize`, then fuses
parallel bonds. Paths are cached across calls. `frontier_network(tn)`
returns an independent copy of the graph before BP. Its tensor IDs are
zero-based patch positions. Use its `ind_map` for `tie_order` and its bond
dimensions for frozen or warm-start messages. With a nonzero vacuum,
$K=1$ gives BP on this graph. Adaptive trials move whole blocks and
measure width in fused bonds. Reported `tensor_ids` refer to the input.

**Memory.** A block with crossing bonds of working dimensions $d_e$
requires a dense output of $\prod_e d_e$ entries. An interior 2×2 block
of a square PEPS ket at $D=3$ needs $9^8=43{,}046{,}721$ entries.
Set the optional positive `max_block_entries` to check every block output
before building any blocks. Exceeding it raises `CompressionBudgetError`.
The limit excludes contraction workspace, other blocks, basis matrices
and candidate tables. Region FLOPs and peak entries include the local
contraction tree for each absorbed block. Branch counts cover the sweep.
See the [accuracy checks](../../development/notes/2026-12-24-block-frontier.md).

### Sliding windows

```python
runner = PatchContract.from_sliding_windows(
    tn, window_shape=(3, 3, 3), stride=1, cover_region_size=3, workers=4,
)
value = runner.contract(tn)
```

`window_shape=(3, 3, 2)` spans three lattice sites along each of the first
two axes and two along the third. With one tensor per site a full window
contains 18 tensors. `stride=(1, 1, 1)` moves the origin one lattice site
at a time. The factory infers coordinates from Quimb site tags, or accepts
`coordinates={tid: (x, y, z), ...}`. On open axes the last window is
anchored at the far edge. Use `periodic=True` to wrap all axes or pass
one boolean per axis. Wrapped origins follow the stride across the full
coordinate extent. Identical supports count once. Disjoint block tilings
require open axes. The default BP mode uses the translated windows
and their nonzero-weight intersections. Exact and CMI sweeps process the
windows in coordinate order and absorb each tensor once.

For multiple orientations, pass `window_shape=((2, 3), (3, 2))` or
`window_shape=((4, 3), (3, 4))`. The plan translates each shape with
the same stride, keeps each support once and checks coverage on the
union. Disjoint block tilings still require one shape.

In a BP or SU [open environment](#open-peps-environments), all shapes
share the same pinned support. For a $4\times4$ lattice the two $4\times3$
and two $3\times4$ windows give four positive terms, six pair subtractions,
four triple additions and one four-way subtraction. Each term uses the
normalized tensor of the intersection with both cut endpoints included.
Identical supports combine, zero coefficients drop out and the final
sum receives one PSD correction. Averaging two separately fitted
orientations would miss those shared intersections.

On an open rectangular lattice with unit stride there is a useful
identity. Let $N_{a,b}$ be the **raw** open tensor after inclusion–exclusion
over all translated $a\times b$ windows. A support fits both orientations
of a $2\times3$ rectangle exactly when it fits a $2\times2$ square. Thus

$$
{\color{blue}N_{\mathrm{mixed}}}
=N_{2,3}+N_{3,2}-{\color{purple}N_{2,2}} .
$$

The corresponding subtraction for $4\times3$ and $3\times4$ is
$N_{3,3}$. These checks use the same frozen caps throughout and precede
PSD clipping. The implementation obtains the weights from the complete
intersection family, including for other strides.

`cover_region_size=L` checks that every connected support through size
`L` fits in a window. Region enumeration is only used for this optional
check. For example, a 3×3×2 sliding window can contain every connected pair
on an open nearest-neighbor cube with stride one. A straight three-site
region along the third axis requires a window at least three sites wide
along that axis. On an open 4×4×4 cubic lattice, eight 3×3×3 windows cover all 736
connected supports through three sites and give 27 nonzero-weight region
contractions in the BP window product. The windows also contain larger
supports, so their approximation can differ from a three-site expansion.
`max_overlap_size` is the separate CMI budget on shared cut indices.

### Sliding windows on irregular graphs

On a tensor network without lattice coordinates, a scalar `window_shape`
counts tensors along a graph-based order. The order grows a connected prefix
by preferring the next tensor that keeps the weighted cut small. Give
`tensor_order` a permutation of tensor IDs to use a known order.

```python
plan = PatchContract.from_sliding_windows(
    tn, 4, boundary="cmi", batch_size=16, max_frontier_entries=65_536,
    max_peak_entries=8_388_608,
)
values, report = plan.contract_batch(networks, return_report=True)
```

With stride one, the first window absorbs four tensors and each later window
absorbs one. For exact and CMI sweeps, `max_frontier_entries` caps each
materialized boundary marginal and CMI probe per input before any sweep
contraction. Its scope is frontier outputs and probes. The contraction trees
can require larger intermediates. The four-tensor window controls absorption
size, while frontier size depends on the bonds that cross the cut.
Use `boundary="bp"` to evaluate the same windows as an overlapping scalar
cover on a closed pairwise graph. Pass `cover_region_size` to verify coverage
of all connected supports through a specified size.

### Connected regions

`PatchContract.from_connected_regions(tn, max_region_size=L)` enumerates
every connected support with one through `L` tensors. Two tensors are
adjacent when they share an index. It works directly on irregular graphs
without site tags or coordinates. Reuse the plan when tensor values change.
Rebuild it if the tensor IDs or shared-index incidence change. Renaming a
bond preserves the region cover.

```python
plan = PatchContract.from_connected_regions(
    tn, max_region_size=4, max_regions=50_000,
    bp_options={"max_region_terms": 75_000},
)
value, report = plan.contract(tn, return_report=True)
```

`max_regions` caps discovered supports. For a closed pairwise network,
`max_region_terms` also caps the scalar BP region family, including singletons
and intersections, before the BP solve. Both limits raise when exceeded.
High-degree graphs can reach these limits at small `L`. For repeated scalar
calls, the plan caches inclusion–exclusion weights even when bond dimensions
change. It shares preset contraction trees across matching ordered region
shapes and connectivity.
NumPy region evaluations also reuse identical site boundary reductions
within a call, using that call's values and messages.

Both plan factories default to `boundary="bp"` for the scalar shortcut and
accept `boundary="exact"` or `boundary="cmi"` for sweeps. Connected-region
discovery emits singletons first. For CMI, graph windows or an explicit patch
order give control over the cuts. Increasing `L` on the connected-region
factory adds supports for the BP cover and leaves the sweep order unchanged.

### Reusing patch geometry across plans

Both factories share a bounded in-memory geometry cache by default. Connected
supports are cached by size, so a larger `L` can extend an earlier enumeration.
Sliding windows reuse the graph order, translated supports, and successful
coverage checks. `max_regions` applies to cached requests as well as fresh
discovery.

Give the factories a `PatchGeometryCache` when you want to inspect the cache,
adjust its capacity, or release it independently.

```python
from pepsy.boundary import PatchContract, PatchGeometryCache

geometry = PatchGeometryCache(max_entries=16, max_cached_memberships=300_000)
regions = PatchContract.from_connected_regions(tn, 4, geometry_cache=geometry)
windows = PatchContract.from_sliding_windows(tn, 4, geometry_cache=geometry)
print(geometry.cache_info())
```

Cache entries refer to tensor positions. Equivalent graphs in the same tensor
order reuse connected supports across bond renaming and tensor-ID changes.
Automatic graph orders additionally depend on shared bond dimensions. Lattice
windows are keyed by coordinates, window shape, and stride. Each factory maps
the geometry back to the input's tensor IDs. Retain a finished plan to reuse
its contraction paths and BP region weights when values change. Numerical
contractions are evaluated with the current tensors.

### Contraction cost reports

```python
from pepsy.tensors import build_optimizer

optimizer = build_optimizer(max_repeats=16, parallel=False)
runner = PatchContract.from_sliding_windows(tn, (3, 3, 3), optimize=optimizer, batch_size=16)
value, report = runner.contract(tn, return_report=True)
print(report.input_patches, report.regions_contracted, report.contractions)
print(report.batches, report.batch_sizes)
print(report.flops_log10, report.peak_memory_log2)
```

`input_patches` counts the windows in the schedule. `regions_contracted`
counts the sweep steps or nonzero-weight BP terms actually evaluated.
`contractions` counts individual BP region jobs or scheduled sweep tree jobs,
including CMI probes and support marginals. `batches` counts execution
dispatches. `batch_sizes` gives the lane counts for batched calls, including
single-lane dispatches. The report sums Cotengra's FLOP estimates across all
lanes before taking the base-10 logarithm. A zero-FLOP run reports `0.0` in this
field, matching Cotengra's convention. `peak_memory_log2` estimates the base-2
logarithm of the largest dispatch's peak live tensor entries. Concurrent worker
allocations, BP setup, and boundary bookkeeping have separate costs.
`region_costs` gives the individual region estimates. `cache_info()` includes
`mapped_kernels`, the number of cached native contraction functions.

For `boundary="frontier"`, `report.frontier_steps` lists one `FrontierStats`
per nonempty absorption. Each records the zero-based `step`, cut `width`,
`branches` before merging, nonzero `candidates`, `retained` labels and
`sampled` labels chosen randomly. `retained_weight_fraction` measures the
fraction of candidate mass on selected labels before reweighting. This local
fraction does not bound final relative error. `contractions` counts distinct
local input assignments evaluated, including direct singleton slices.
Tree costs cover local contractions only. Count sparse labels, sorting and
lookahead separately. See [BP-guided diagnostics](#bp-guided-frontier-experimental)
for order trials, reverse work and D1BP residuals.

## Boundary MPS sweeps

Direct Quimb boundary modes accept `fit_compression_opts` to separate
intermediate oversampling from final truncation. The same policy passes
through boundary metrics and PEPS optimizers; see
[compression stages](compression.md).

`CompBdy(contraction_opt=None)` builds Pepsy's reusable Cotengra optimizer
with `build_optimizer` (the current name of `build_contraction`). Local
boundary FIT uses that same optimizer by default: `fit_contraction_opt=None`
inherits `contraction_opt`. Explicit overrides remain supported for either
policy, without an implicit `auto-hq` or `greedy` FIT fallback.

`CompBdy(..., fit_mode="dmrg2")` fits the complete boundary interval with
`FIT.run_gate(block_size=2)`, using two-site warm-up sweeps followed by
one-site refinement. The legacy `fit_mode="two-site"` remains fixed
two-site FIT. The direct modes `"direct"`, `"src"`, `"src-mps"`, `"zipup"`,
`"sdc"`, `"sdcr"`, and `"dm"` use Quimb boundary compression without FIT.
Quimb's supported `*-first` and `*-oversample` variants are accepted too;
`"src-mps"` is the readable alias for `"srcmps"`.

Direct modes derive their output length from the lattice axis perpendicular to
the sweep and replace each visited boundary outright. They do not initialize
or copy a variational MPS guess, and increasing the requested cap does not
globally pad reused boundaries before compression.

With `max_separation=1`, the boundary engine leaves one center slice for the
final contraction. A sweep axis of length one therefore performs no boundary
fits and contracts that sole slice directly.

The randomized `"sdcr"` split accepts only absolute or relative cutoff
interpretations. If the shared default resolves to cumulative `"rsum2"`,
`CompBdy` uses `"rel"` for that mode so the request remains valid.

Configure FIT modes with:

- `fit_max_bond`: required for rank growth beyond the current boundary bond;
  omission safely caps direct `CompBdy` use at the current bond.
- `fit_init_strategy="guess-direct"`, `"guess-src"`, or `"guess-sdc"`:
  initialize FIT from a disposable compression of the exact boundary target;
  `"direct"` is the default and `"auto"` is its compatibility alias.
- `fit_init_seed`: seed for the disposable SRC guess.
- `fit_sweep_sequence="RL"`: alternating sweep directions.
- `fit_cutoff` and `fit_cutoff_mode`: native SVD truncation policy;
  `"auto"` selects a dtype-aware cutoff and the standard `"rsum2"` mode.
- `fit_min_iter`, `fit_rtol`, and `fit_patience`: adaptive stopping policy.
- `fit_timing=True`: include elapsed and per-sweep/site timing records in each
  public `BoundaryFitDiagnostic`; add `fit_timing_sync_device=True` only when
  kernel-complete accelerator profiling is required.

`reuse-direct` and `reuse-src` reuse a fitted boundary only as a starting
guess, then fit the current target. Non-differentiable NumPy/Torch/CuPy
one-site/global FIT opens undersized warm bonds with zero padding and QR
canonicalization, preserving the represented starting state. Otherwise
one-site sweeps could remain trapped at a small earlier bond dimension.
A lowered cap, differentiable inputs or other backends use a fresh disposable
seed when needed. Two-site/block FIT grows locally and retains low-rank warm
starts. Native Symmray initialization keeps its existing capability/fallback
behavior. Diagnostics label padded starts `reuse-expanded`.

For the direct modes on a multilayer, non-flat target,
`fit_layer_mode="joint"` (default) compresses all tagged layers in a boundary
target together. Set `fit_layer_mode="sequential"` to compress layers one at a
time in the order specified by `layer_tags`; this supports explicitly tagged
targets such as `("BRA", "PEPO", "KET")`. FIT modes do not support sequential
layer compression. The separate `contract_flat` API is for one already-
flattened effective layer and requires the joint policy.

The implementation builds the fixed environment once per sweep and updates
the moving environment after each pair. Thus it does not turn a linear cached
boundary sweep into a full environment rebuild at every bond.

`CompBdy.fit_diagnostics` is reset by each public run/move call. Convergence
metadata is always cheap and available; detailed timers are opt-in.
