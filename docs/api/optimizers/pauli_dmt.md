# DMT for 1D chains and 2D lattice regions

Use `PauliMPO` for native coefficient storage and repeated gate evolution,
or [`compress_mpo_dmt`](../operators/mpo_dmt.md) for ordinary ket/bra MPO
compression with the same protected SVD kernel. **1D** protects every
contiguous three-site reduced operator by default. **2D** protects explicit
physical neighborhoods mapped into the same open MPO chain. This is a
geometry-aware MPO method; storage, gate positions and chain evolution retain
their 1D meaning.
Supported storage uses dense `float32`, `float64`, `complex64` or `complex128`
cores on an open chain.

On macOS 26 arm64 with NumPy Accelerate, large real QR can corrupt unrelated
memory despite returning valid factors. Managed DMT and native Pauli QR
paths conservatively use exact pivoted SciPy QR for real matrices with a
dimension at least 544, absorbing the permutation into the companion factor.
A warning identifies the workaround on first use. Small arrays, complex
arrays and other backends retain their existing routes. This can change the
finite-precision gauge/trajectory; it does not truncate additional data or
patch installed libraries. See the
[reproducer and validation](../../development/notes/2026-11-20-dmt-robustness.md).

For ordinary MPO gate-stream replay, use
[`MpoOptimizer(mode="dmt")`](mpo.md#dmt-gate-stream-replay), which applies each
gate exactly before protected compression.

Explicit regions default to `truncation="optimized"`. Eligible density
cuts automatically use direct Schur completion. Other cuts retain
guarded fixed-border SVD and constrained bond refinement. The implicit chain
inventory defaults to `"protected-svd"`. `region_selection="min_cover"` shares
protection strings across overlapping regions. See the
[controls and optimality limits](../operators/mpo_dmt.md#optional-improved-bond-truncation).
`region_selection="rank_aware"`, `constraint_mode="relaxed"`, and
`check_regions=False` have the same meaning for this persistent driver and
ordinary MPO compression; see the same guide for reporting limitations.

## Canonical metadata ownership

Each object owns its dictionary and numerical state, using the same convention:

| Object | `info_c` describes | Synchronization |
| --- | --- | --- |
| `MpoOptimizer` | Its live ordinary MPO | `opt.sync_canonicalization(site)` |
| `PauliMPO` | Native coefficient cores; unknown on raw construction | `op.sync_canonicalization(site)` |
| `PauliDMT` | Its live persistent workspace | `run.sync_canonicalization(site)` |

`info_c["cur_orthog"]` uses Quimb's `(lo, hi)` span convention, normally
`(center, center)` after a one-center operation, or `None` when unknown.
Managed updates maintain/invalidate it automatically. Raw buffer writes need
explicit synchronization; reading metadata performs no buffer hash or
numerical isometry scan. A raw Quimb MPO uses the caller-supplied `info`
argument; this API does not attach an automatically managed `info_c` field.

```python
rho = rho.canonicalize_native(center=2)
run = PauliDMT(rho, max_bond=32)
snapshot = run.state
assert rho.info_c["cur_orthog"] == run.info_c["cur_orthog"] == (2, 2)
assert snapshot.info_c is not run.info_c
assert rho.info_c is not run.info_c
```

The workspace remains the driver's gauge authority. Its public dictionary
updates after gate/evolution calls, including exceptions after partial work.
Snapshots record the actual center in independent dictionaries when
the gauge survives export. Long density chains can require an external
binary scale during QR preparation. The workspace keeps a canonical
center and accounts for this scale in absolute cutoffs, errors and trace.
Snapshots distribute the scale across sites to preserve precision. This
changes the isometries, so their `cur_orthog` is then `None`. Exact
synchronization retains the last DMT diagnostics. Native state canonicalization
reuses only metadata bound to its actual cores/version tokens; editing the
dictionary alone cannot assert a gauge.

Keeping an input's known center can change the nearest-end compression order
at finite bond dimension. Preservation still refers to each current target;
it does not imply identical global trajectories for different sweep orders.

`PauliMPO.canonicalize()` retains its symbolic-word meaning for sparse inputs;
`canonicalize_native()` explicitly requests native-core QR. `MpoOptimizer`
can already use `rho.to_mpo()` through the matrix-unit conversion boundary.
Automatic native-Pauli dispatch inside that optimizer is a separate adapter
feature; the protected DMT kernel is already shared. See the
[implementation and checks](../../development/notes/2026-11-19-dmt-canonical-info.md).

## Choose an operation

| Task | API | Result and mutation |
| --- | --- | --- |
| Compress an existing operator | `rho.compress_dmt(max_bond=..., regions=...)` | New `PauliMPO`; `inplace=True` commits after success |
| Compress ordinary MPO tensors | `compress_mpo_dmt(mpo, max_bond=..., regions=...)` | New Quimb MPO; optional transactional `inplace=True` |
| Apply one adjacent gate | `rho.apply_gate_dmt(U, (j, j+1), max_bond=..., regions=...)` | New `PauliMPO`; optional `inplace=True` |
| Reuse environments across adjacent gates | `run = PauliDMT(rho, max_bond=..., regions=...)`; `run.apply_gate(U, (j, j+1))` | Updates `run`; returns one `PauliDMTBondReport` |
| Apply a single-site or distant dense gate | `run.apply_gate(RX, j)` or `run.apply_gate(U, (i, j))` | Updates the interval and returns a `PauliDMTReport` |
| Repeat an ordered queue | `run.set_gates(gates).run(steps=k)` | Reuses compiled actions, updates the driver and returns a state snapshot |
| Prepare a gate for reuse | `start, cores = run.compile_gate(U, where)` | Leaves the state, center and reports unchanged |
| Apply an exact compiled interval map | `run.apply_transfer_mpo(start, cores, update="interval")` | Transactional update; returns a `PauliDMTReport`; time unchanged |
| Evolve a nearest-neighbor chain | `run.evolve(bond_hamiltonians, dt=..., steps=...)` | Updates `run` and `run.time`; returns an independent `PauliMPO` |
| Choose physical square-lattice regions | `square_lattice_dmt_regions(lx, ly, mapper=..., region_size=ell)` | MPO-position tuples; no state mutation or gate schedule |

`run.state` copies the live operator. Read it when a snapshot is needed;
repeated snapshots inside a gate loop add allocation and copy costs.
Standalone methods accept `return_report=True` to return `(operator, report)`.
The persistent driver uses `diagnostics=True` and `run.report`; reports retain
the latest gate or final timestep. These flags collect extra diagnostics;
preservation checks remain active without them under the default policy.
Replay defaults to `check_regions=False`: bond and resolved trace checks
remain active, while full-region scans are opt-in. Set `check_regions=True`
to verify all regions after each gate, including default contiguous triples.
Standalone `compress_dmt` instead defaults to a full input/output sweep check.

## Replay a gate stream

Pass the same ordered one- and two-qubit gates to `PauliDMT`,
[`MpsOptimizer`](mps.md) or [`MpoOptimizer`](mpo.md#dmt-gate-stream-replay).
The following loop compiles its circuit once and applies it ten times.

```python
import numpy as np
from pepsy.operators import PauliMPO
from pepsy.optimizers import PauliDMT

zero = np.array([0.5, 0., 0., 0.5])[None, None, :]
rho = PauliMPO.from_pauli_cores([zero] * 6)
gates = [("ry", 0.3, 0), (("rzz", 0.1), (5, 0)), ("CNOT", 0, 1)]
sim = PauliDMT(rho, gates, max_bond=64)
state = sim.run(steps=10)
assert sim.summary.gates == 30
```

Use `(matrix, where)` entries or symbolic names. `set_gates` replaces the
queue, `add_gates` appends to it and `gate_stream` returns independent
matrix/support pairs. Installation snapshots the supplied gates. Reinstall
them after changing parameters or rebuilding a gradient graph. Unsupported
entries, including measurements, stochastic events and independent ket/bra
payloads, are rejected before replacing the queue. Use integer site
positions. All three optimizers reject boolean positions in dense and
symbolic gate streams.

For example, `run.set_gates((("ry", theta), (2,)))` installs a single
rotation. Use `run.add_gates([("rot", phi, "XY", (3, 0))])` to append a
rotation about $X_3Y_0$. A Torch scalar angle keeps its gradient on a
Torch state. The [rank assumptions](#dense-gates-on-distant-sites) for
differentiating a compiled gate still apply.

If a finite gate overflows during conversion to weighted transfer cores,
`compile_gate` raises `FloatingPointError`. In this case `set_gates` and
`add_gates` leave the previous queue available for replay.

Each pass preserves the input order, including in Heisenberg mode. To apply
the adjoint of a complete Schrödinger circuit, supply the reversed event
sequence and use `mode="heisenberg"`. Each gate commits separately. `run`
leaves `time` unchanged and returns the stored state. Read `physical_state`
to remove Pauli weights. For per-gate diagnostics use `apply_gate` directly.

## DAOE with physical 2D regions

Use a [Pauli weight filter](../operators/pauli_mpo.md#daoe-weight-filter)
on the persistent workspace. The following queue is one period of an open
2×3 spin circuit. It includes every physical lattice edge once.

```python
import numpy as np
from pepsy.operators import PauliDampingMPO, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import PauliDMT
from pepsy.tensors import OneDMap

mapper = OneDMap(2, 3, mode="snake-row-major")
_, sites = mapper.build()
corners = square_lattice_dmt_regions(2, 3, mapper=mapper, region_shape="L")
zero = np.array([0.5, 0., 0., 0.5])[None, None, :]
rho = PauliMPO.from_pauli_cores([zero] * 6)
gates = [("ry", 0.3, i) for i in range(6)]
gates += [("rzz", 0.4, a, sites[b]) for (x, y), a in sites.items()
          for b in ((x + 1, y), (x, y + 1)) if b in sites]
driver = PauliDMT(rho, gates, max_bond=24, regions=corners, check_regions=True)
filter_mpo = PauliDampingMPO(6, max_weight=3, gamma=0.01)
driver.run(steps=4, daoe=filter_mpo, daoe_diagnostics=True)
for event in driver.get_daoe_reports():
    print(event["after_gate"], event["norm_filtered"], event["recompression_norm_ratio"])
rho_t = driver.physical_state
```

- Without `daoe_every`, DAOE runs after each complete nonempty step.
  `daoe_every=k` instead counts queued gates across all steps in this
  call, including single-site gates. Set `k=2 * len(gates)` to filter
  every two periods. Each call restarts the counter. Incomplete groups
  receive no filter. The queue and `time` stay unchanged.
- `driver.apply_daoe(filter_mpo)` filters immediately and returns the
  DMT report. An identity filter skips the sweep and returns `None`.
  As with `apply_transfer_mpo`, an applied filter is one update in
  `summary.gates` and in the RDM sampling cadence. The DAOE record's
  `after_gate` counts only queued gates, starting at one (zero for manual).
- A scheduled filter and its preceding gate commit together. If either
  fails, earlier successful updates remain. The filter reuses the current
  regions, protection tiers, observables and DMT settings. The final
  `report` describes the last update. `get_daoe_reports()` covers filters
  in the latest run or manual filter. Read the reports before the next run.
- `mode="heisenberg", variant="operator"` also supports DAOE on traceless
  observables. Supply gates in the intended Heisenberg order. Damping is
  diagonal in both ordinary and reweighted Pauli coordinates. For
  `pauli_weight=alpha`, prepare the [weighted input](#dense-gates-on-distant-sites)
  as usual. Filter diagnostics use physical unweighted coefficients.

To [adapt damping](mpo.md#adaptive-daoe) on a fresh run, use the same
initial state and gates. Here 5% bounds the relative Hilbert–Schmidt
change of each exact filter. The separate guard rejects recompression
growth above 10% relative to the damped target.

```python
adaptive = PauliDMT(rho, gates, max_bond=24, regions=corners)
adaptive.run(steps=4, daoe=PauliDampingMPO(6, 3, 0.2),
             daoe_max_relative_change=0.05, daoe_max_norm_ratio=1.1)
for event in adaptive.get_daoe_reports():
    print(event["gamma"], event["filter_relative_change"], event["recompression_norm_ratio"])
```

### Zero-damping extrapolation

Fit each observable at the same time and fixed bond cap across **fixed**
positive strengths. Restart from the same input each time. Keep the
filter interval, threshold, storage weight, gate order and protection
unchanged. Hold out zero damping for validation. An adaptive run has
its own strength history and cannot be represented by its mean strength.

```python
from pepsy.optimizers import extrapolate_daoe

def edge_density(gamma):
    run = PauliDMT(rho, gates, max_bond=24, regions=corners)
    run.run(steps=4, daoe=PauliDampingMPO(6, 3, gamma))
    return run.physical_state.partial_trace((0, 1), keep=True).to_dense()

gammas = (0.005, 0.01, 0.02)
edges = np.stack([edge_density(g) for g in gammas])
fit = extrapolate_daoe(gammas, edges)
near = extrapolate_daoe(gammas[:-1], edges[:-1])
print(np.linalg.norm(fit.estimate - edge_density(0.0)))
print(np.linalg.norm(fit.estimate - near.estimate), fit.amplification)
```

`extrapolate_daoe(gammas, values, *, degree=1)` takes a host array
with strengths along axis zero. A real or complex sample can be a scalar,
a matrix or a whole trajectory. Fit the entries **before** computing RMS
errors. Linear and quadratic fits require at least two and three distinct
positive strengths respectively. The scaled design matrix must have
condition number below $1/\sqrt{\epsilon_{\rm float64}}$.

The returned `DAOEExtrapolation` holds the intercept `estimate`, `degree`,
`gammas`, `condition_number` and intercept `weights` in input order.
`amplification` sums the absolute weights and bounds amplification of
uniform absolute sample errors. `fit_rms` is the RMS residual per scalar
entry, or `None` when there are exactly enough samples to interpolate.
Neither diagnostic measures truncation bias. Check the fit window and
repeat at larger bond caps. The zero-strength control skips a sweep,
which can matter at finite rank.

See the [shared diagnostics](mpo.md#daoe-diagnostics),
[4×4 benchmark](../../development/notes/2026-12-30-pauli-dmt-daoe.md)
and [4×4 to 5×5 study](../../development/notes/2026-12-30-daoe-convergence.md).

## Dense gates on distant sites

Pass the original dense gate and its **ordered MPO positions** to the
persistent driver. This example acts on sites 1 and 5 in a six-site chain.

```python
import numpy as np
from pepsy.operators import PauliMPO, rzz
from pepsy.optimizers import PauliDMT

alpha = 0.25
plus = np.array([1., alpha, 0., 0.])[None, None, :] / 2
rho = PauliMPO.from_pauli_cores([plus] * 6)
run = PauliDMT(rho, max_bond=128, pauli_weight=alpha)
zz = rzz(0.1)
report = run.apply_gate(zz, where=(1, 5))
assert len(report.bond_reports) == 4
```

Use a state already stored with the chosen weight. The driver applies
$U\rho U^\dagger$ in `conjugate` mode and $U^\dagger O U$ in `heisenberg`
mode. A $2\times2$ gate acts on one site without splitting a bond.
A $4\times4$ gate or a tensor with axes `(out0, out1, in0, in1)`
acts on two distinct sites in either order. For example,
`(5, 1)` places the first operand on site 5, including for directed gates.
Adjacent pairs retain the direct split and its single bond report.
`run.report` always gives the complete report. Each call counts as one
gate and leaves `run.time` unchanged.

For repeated steps, compile each fixed rotation once and replay its map.
The interval path also accepts adjacent pairs. Its automatic sweep direction
can differ from the direct adjacent split at finite bond dimension.

```python
rotations = [(zz, (1, 5)), (zz, (3, 0))]
steps = 2
prepared = [run.compile_gate(gate, where) for gate, where in rotations]
for _ in range(steps):
    for event in prepared:
        report = run.apply_transfer_mpo(*event)
```

Treat the returned arrays as read-only. Interior identities share storage.
Recompile when the gate, site order, mode, weight, dtype or device changes.
Rebuild differentiable gates for each backward pass.

For a two-site gate of operator Schmidt rank $r$, the conjugation transfer
has minimal bond dimension $r^2$ across each intervening cut. The ket and
bra each contribute $r$ independent factors. For Pepsy's `rzz(theta)`,

$$
U = \cos(\theta/2) I\otimes I - i\sin(\theta/2) Z\otimes Z,
\qquad {\color{blue}D_{\rm transfer}} = {\color{purple}2^2=4}.
$$

At multiples of $\pi$, only one term survives and the transfer has width
one. For a general two-qubit gate the width can reach 16. Applying a
width-four transfer to a state bond of 128 can temporarily produce a
bond of 512 before DMT enforces `max_bond`.

With the default settings, fixed gates of the form $\mathrm{diag}(a,b,b,a)$
use analytic endpoint maps. This includes RZZ. Construction skips the gate
SVD and folds the Pauli weight into the real factors. For a repeated RZZ
layer with a fixed angle, the same cores work on other intervals of equal
length. The [interval sweep](#exact-interval-transfer-mpos) can factor
the four channels in two independent groups.

For other gates, `factorization="auto"` determines $r$ from the reshaped gate
at $4\epsilon\sigma_{\max}$, independent of the state compression cutoff.
Use `run.compile_gate(U, where, factorization="fixed")` to keep all 16
channels without a numerical rank decision.

**Torch gradients** through automatic compilation assume locally constant
operator Schmidt rank. A trainable product gate triggers a warning because
an infinitesimal entangling term can change that rank. For example, at zero
angle the compact ZZ transfer has width one and can miss a nonzero derivative.
Fixed compilation preserves that derivative in the transfer itself. Redundant
channels can still make the subsequent state QR singular. Check end-to-end
gradients independently near rank changes.
See the [derivation and tests](../../development/notes/2026-12-29-pauli-dense-gates.md).

## Exact interval transfer MPOs

`PauliDMT.apply_transfer_mpo(start, cores, *, absorb="auto", update="interval")`
accepts open-boundary transfer cores with axes
`(left, right, output_pauli, input_pauli)`, in raw `I, X, Y, Z` coefficient
order. Cores must match the state's backend and dtype. Supply the physical
linear map itself; this entry point has no transposed-gate convention and
performs no approximation of the supplied map.

The exact action is applied before protected splitting. `update="interval"`
caps bonds within the supplied interval and reuses the outside canonical
state; `update="full"` visits every chain bond. An interval update does not
cap oversized spectator bonds. `absorb="right"` or `"left"` fixes the sweep
direction; `"auto"` starts from the endpoint nearest the current center.
Regions refer to this exact post-action target, not the original trajectory.

For a compiled nonlocal gate, QR/LQ can carry the identity channels through
interior sites directly. Each application checks the shared bridge for
exact identity. Trainable bridges and diagnostics that inspect the full
pre-QR target use explicit transfer cores. Both paths retain the same
transfer width and state bond budget.

For fixed width-four ZZ transfers, the interval sweep automatically tries
block QR/LQ on double-precision NumPy and Torch CPU arrays when at least
one crossed state bond has dimension 32 or larger. The far endpoint
separates into two channels on $I,Z$ and two on $X,Y$. The shared
identity preserves those groups. Before using them, Pepsy checks both
the far endpoint and the complete two-site map for exact equality.
A mismatch, including a rounding difference, keeps the original transfer.

On the return sweep a square center can use the identity as its outer
isometry. Rectangular centers retain thin QR/LQ. The protected split
still sees all channels together. The canonical basis can change, so
truncation at a degenerate singular value can select a different subspace.
See the [derivation and CPU measurements](../../development/notes/2026-12-29-dmt-zz-blocks.md).

Successful calls update the live state and its stable `info_c`, without
advancing `run.time`. A failed call leaves state, metadata and reports intact.
Strict full checks compare post-action and final panels once; relaxed checks
retain their per-bond measurements. `report.update_errors` records failed
checks without a bond report, and `report.preservation_errors` includes both
update and bond failures. Collect this tuple at each call for a trajectory log.

The caller chooses the 2D lattice gate schedule.
The public [Torch lattice example](../../../examples/dmt_torch_lattice.py)
defaults to real float64 Pauli cores. It compiles the one-site field
once and each distinct ZZ span once, then reuses those maps. It compares
ordinary complex128 and Pauli coordinates with
physical plaquette protection. See the
[measured scope](../../development/notes/2026-11-20-dmt-torch-interval.md).

Use `preservation_check="warn"` to continue after finite verification errors:

```python
run = PauliDMT(rho, max_bond=16, preservation_check="warn")
run.apply_gate(U, (0, 1))
errors = run.report.preservation_errors
trace_error = run.report.max_relative_trace_error
```

Record each report inside the gate loop to retain a trajectory log.
`preservation_check="off"` skips outer bond, trace and full marginal
verification; it keeps the protected truncation construction. The library
default remains `"raise"`. See the
[policy contract](../operators/mpo_dmt.md#preservation-verification-policy)
for cost, diagnostics and computational failures that can still raise.
`run.report.check_regions` records the resolved full-check setting.

Exact zero-cutoff splits that fit the cap skip numerical region-map assembly
when split diagnostics are disabled. Density trace/finite checks remain
active, as do full-region checks when requested. Actual lossy splits retain
the complete requested protection construction.

`apply_gate_dmt` and `PauliDMT.apply_gate` cap only the updated bond; they do
not compress other bonds of an initially oversized operator. If a global cap
is required, start with `rho.compress_dmt(max_bond=...)` before applying
gates. `MpoOptimizer(mode="dmt")` instead caps all bonds on its first gate.

## 1D evolution

```python
import numpy as np
from pepsy.operators import PauliMPO
from pepsy.optimizers import PauliDMT

L = 6
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
I = np.eye(2)
rho = PauliMPO.from_terms(L, [
    (2.0**-L, "I" * L),
    (0.1 * 2.0**-L, (0,), "Z"),
])
h = np.kron(Z, Z) + 0.2 * (np.kron(X, I) + np.kron(I, X))
run = PauliDMT(rho, max_bond=16, cutoff="auto", diagnostics=True)
rho_t = run.evolve([h] * (L - 1), dt=0.03, steps=3)
rho_t = run.evolve([h] * (L - 1), dt=0.03, steps=2)
print(run.time, rho_t.trace(), run.report.final_bond_dimensions)
```

The Hamiltonian is **exactly** the sum of the supplied `L-1` two-site matrices.
Here the interior onsite field is twice the endpoint field. Distribute fields
among bond terms according to the intended Hamiltonian. Evolution uses a
second-order even/odd/even schedule; its finite-bond order follows the
canonical centre. Explicit `apply_gate` calls do not advance `run.time`.

Use `variant="density", mode="conjugate"` for `U rho U†`. For a traceless
observable, use `variant="operator", mode="heisenberg"` for `U† O U`.
`variant` selects the protected truncation rule; `mode` selects gate direction.
Hamiltonian preparation retains the source backend and precision. Trainable
Torch Hamiltonians use native matrix exponentials to handle degeneracies.

## Protect four or five contiguous sites

An explicit region inventory also extends chain protection beyond three sites:

```python
width = 5
regions = [tuple(range(j, j + width)) for j in range(rho.nsites - width + 1)]
run = PauliDMT(
    rho, max_bond=128, regions=regions,
    truncation="optimized", max_refinement_sweeps=0,
    preservation_check="warn",
)
```

This example tests feasible SVD seeds without alternating refinement.
The default `check_regions=False` omits full-region verification while keeping
the protected construction and bond/trace checks. Set it to `True` to verify
all requested regions inside the driver.

At a generic interior qubit cut, the default smaller-half cover uses
protected rank sums up to 8, 20 and 32 for contiguous windows of size 3, 4
and 5. Actual ranks depend on the state and boundaries. Paper truncation
leaves residual budget `chi - p - q`: a five-site choice at chi=32 can spend
the whole cap on protection. More protection therefore need not improve
future local accuracy at a fixed cap. `truncation="optimized"` tests other
feasible completions; it does not guarantee monotonic trajectory accuracy.

The [larger-window benchmark](../../../examples/dmt_window_scaling.py)
checks all protected windows against independent product-mixture oracles,
compares short pure-state dynamics to exact statevectors, and profiles
larger chains/bonds. See the [measured tradeoffs](../../development/notes/2026-11-19-dmt-window-scaling.md).

## 2D regions and physically local gates

`PauliDMT(..., protected_observables=[O])` protects MPO observables during
compression as well as selected regions. Use `set_protected_observables`
to replace the snapshot; each accepted split uses current state environments.
[Exact measurement-protection contract](../operators/dmt_protection.md).
For a high-bond Hamiltonian and a few correlators, try
[`observable_side="scalar"`](../operators/dmt_protection.md#scalar-observable-protection)
to impose the expectations directly at the retained bond dimension.

Use the same mapping to construct the operator and its protected regions:

```python
import numpy as np
from scipy.linalg import expm
from pepsy.operators import PauliMPO, square_lattice_dmt_regions
from pepsy.tensors import OneDMap

mapper = OneDMap(3, 2, mode="snake")
_, site = mapper.build()
regions = square_lattice_dmt_regions(3, 2, mapper=mapper, region_size=4)
rho = PauliMPO.from_terms(6, [
    (2.0**-6, "IIIIII"),
    (0.1 * 2.0**-6, (site[(0, 0)],), "X"),
])
rho = rho.compress_dmt(max_bond=32, regions=regions)

Z = np.diag([1., -1.])
U = expm(-0.03j * np.kron(Z, Z))
where = (site[(0, 0)], site[(1, 0)])  # MPO positions (0, 3)
rho, report = rho.apply_gate_dmt(
    U, where, max_bond=32, cutoff="auto", regions=regions, return_report=True,
)
print(rho.trace(), report.final_bond_dimensions)
```

This standalone call compresses only the interval between the endpoints.
For repeated updates, [`PauliDMT.apply_gate`](#dense-gates-on-distant-sites)
also reuses the canonical center and trace environments. Both routes
preserve the selected reduced operators of the **gated target**.
`PauliDMT.evolve` still takes `L-1` adjacent chain terms with `regions=...`;
it does not construct the missing square-lattice edges or a 2D Trotter schedule.

`region_size=ell` protects all connected regions of exactly ℓ spins, default
three, including straight and bent triples. Geometry caching is automatic.
`periodic=True` generates regions across both physical seams.
`regions` **replaces** default 1D protection. Mapping modes, explicit
regions, and permuted storage via `site_order` are detailed in the
[region contract](../operators/pauli_mpo.md#physical-lattice-regions).

## Accuracy and performance controls

### Track compression at the canonical center

Set `track_overlap=True` to compare the exact post-gate target with the
accepted operator at each split. The comparison uses only the active bond
matrix and the product of its returned factors. It adds no SVD, full-chain
contraction or RDM scan. Existing trace checks still run independently.

```python
run = PauliDMT(rho, max_bond=64, regions=regions, track_overlap=True)
split = run.apply_gate(U, (2, 3))
print(split.squared_hs_overlap, split.global_hs_error)
print(run.report.hs_overlap_product, run.report.hs_error_sum)
```

For unweighted Pauli coefficients on $N$ qubits, let $A$ denote the target
center and $B$ the compressed center in the same isometric frame.
The surrounding isometries cancel in the inner products.

$$
f_j=\frac{|\operatorname{Tr}({\color{blue}A}^\dagger{\color{purple}B})|^2}
{\|A\|_F^2\|B\|_F^2},
\qquad
e_j=2^{N/2}\|{\color{blue}A}-{\color{purple}B}\|_F .
$$

Each bond report gives `squared_hs_overlap` ($f_j$) and `global_hs_error`
($e_j$). A DMT correction can change the norm in either direction, so the
overlap needs the cross term. Both reports expose `hs_overlap_product`
($\prod_j f_j$, accumulated in log space) and `hs_error_sum` ($\sum_j e_j$)
since driver construction. New drivers start at one and zero. A zero target
or result makes the overlap undefined (`None`) and the product stays undefined.
Tracking defaults to off. The reported scalars are detached from autodiff.

The product measures compression along the chosen sequence. It cannot give
the exact final-state overlap or mixed-state Uhlmann fidelity. Under unitary
conjugations the sum bounds the final Hilbert–Schmidt error relative to the
same uncompressed gate sequence from the same input, up to roundoff.
External Pauli reweighting changes the metric and generally invalidates this
physical bound. Undo the weighting for physical checkpoint comparisons.

An adjacent gate has one split. For an interval with several splits, read
`report.bond_reports` for individual measurements. The interval's aggregate
`global_hs_error` requires `measure_errors=True`. A one-site interval
without compression leaves the running totals unchanged. Rejected interval
updates discard their tentative totals. `evolve` retains just the last
timestep's split reports while both totals persist across steps and calls.

### Monitor a trajectory

`run.summary` returns an immutable `pepsy.operators.PauliDMTSummary`.
Every persistent `run.report` and `run.state.compression_report` also
contains the summary at that point in time. Print it for a short readout
or use `dataclasses.asdict(run.summary)` for all fields. The summary
retains scalars and region indices across calls, including earlier steps
of `evolve`. It stores no past tensors or lists of gate reports.

For an unweighted chain of at least six sites, sample a protected triple
and a wider region. Increase the sampling rate when short excursions
matter. A negative RDM or excess purity is recorded without changing
the tensors, rejecting a tier or interrupting the calculation.

```python
from pepsy.optimizers import PauliDMT

run = PauliDMT(
    rho, max_bond=80, track_overlap=True,
    rdm_check_every=10, diagnostic_regions=[(2, 3, 4), (1, 2, 3, 4)],
)
for gate, where in gate_stream:
    run.apply_gate(gate, where)
print(run.summary)
s = run.summary
if s.samples:
    print(s.positivity_loss_samples, s.samples, s.first_positivity_loss_gate)
    print(s.min_eigenvalue, s.min_eigenvalue_region, s.min_eigenvalue_gate)
    print(s.max_rdm_error, s.max_rdm_error_region, s.max_rdm_error_gate)
```

| Question | Summary fields |
| --- | --- |
| How much was measured? | `gates`, `splits`, `samples`. Each accepted transfer counts once even with zero or multiple splits. |
| Were checked constraints preserved? | `preservation_failures` counts recorded failures. `max_relative_trace_error` measures split defects. |
| What changed at compression? | `max_split_hs_error`, `min_squared_hs_overlap`, `hs_error_sum`, `hs_overlap_product` use the storage metric. |
| How often did physical samples flag a loss? | `negative_samples` and `excess_purity_samples` count sampled gates. `positivity_loss_samples` counts their union once per gate. |
| Where did it start? | `first_negative_gate`, `first_negative_region` (lowest eigenvalue at that gate), `first_excess_purity_gate`. |
| How large were the deviations? | `initial_trace`, `last_trace`, `min_purity`, `max_purity`, `min_eigenvalue`, `max_rdm_error`. |
| What limited the compression? | `max_protected_rank_cost`, `min_residual_rank_budget`, `tier_rejections` (attempts), `reserve_shortfalls` (splits). |

Unmeasured extrema are `None`. Overlap tracking and RDM sampling remain
opt-in. Sampling adds one initial trace contraction. With tolerance $t$,
a checkpoint flags a loss for an RDM eigenvalue below $-t$ or purity
above $1+t$. The default `positivity_tol=None` sets
$t=\max(10^{-9},64\epsilon)$ using the working dtype. Supply a finite
nonnegative value to change the labels. Raw measurements remain available.
Sparse sampling can miss events. An accurate immediate RDM can still
differ from the exact trajectory. Compare bond caps or a dense reference
to estimate accumulated error. See the
[dense comparison](../../development/notes/2026-12-24-dmt-stability-performance.md).

### Sample physical density matrices

Set `rdm_check_every=k` on a density driver to sample every $k$ successful
gates. Each `apply_transfer_mpo` counts once, including a one-site interval.
Each adjacent gate in `evolve` counts once. The count continues across calls.
The driver retains samples for the latest operation or final timestep. Collect
`report.rdm_samples` in the gate loop for a longer history.

`diagnostic_regions` uses storage positions independently of protection.
It defaults to the mandatory regions, or consecutive triples if there are
none. Use a few small regions, including some outside the protected set.
For each `pepsy.operators.PauliDMTSample`, zip `regions`, `rdm_errors` and
`min_eigenvalues` in their returned order. The errors compare trace-normalized
marginals immediately **before** and **after** compression of that gate.
They cannot detect errors inherited from earlier gates.

$$
e_R=\|{\color{blue}\widehat{\rho}_{R,\mathrm{target}}}
       -{\color{purple}\widehat{\rho}_{R,\mathrm{out}}}\|_F,\qquad
\widehat{\rho}=\rho/\operatorname{Tr}\rho .
$$

Each sample also exposes `gate`, `trace`, `purity`, `max_rdm_error` and
`min_eigenvalue`. Purity is $\|\widehat{\rho}\|_F^2$ for the Hermitian
density operator. A resolved negative eigenvalue or purity above one
indicates a physicality problem. Passing both checks cannot certify
positivity. Only the requested small RDMs are diagonalized on the host.

For ordinary coefficients leave `pauli_weight=1.0`. For a state **already**
stored as $\widetilde c_P=\alpha^{w(P)}c_P$, with $w(P)$ the number of
nonidentity factors, set `pauli_weight=alpha`. `state` returns that storage
representation. `physical_state` undoes the weighting and drops the stored
gauge certificate when $\alpha\ne1$. Pass ordinary unitaries, Hamiltonians
and protected observables. For explicit transfer cores supply the transformed
map $S T S^{-1}$ on each physical leg, $S=\mathrm{diag}(1,\alpha,\alpha,\alpha)$.
Never apply the weighting twice.

`track_overlap` and `measure_errors` compare operators in the **stored**
metric. Physical samples undo the weights. At unit weight the center
gives the norm directly. Otherwise each sampled purity requires one
rescaled double-layer contraction over the chain. The driver transfers
the scalar scale factors together and sums their logarithms in double
precision, including for single-precision cores. Monitoring defaults to off.
Complex normalization divides the components separately to handle a finite
subnormal center. If the backend flushes subnormals to zero, use a higher
working precision before constructing the driver.

### Protect regions in priority order

Use `regions` for the mandatory group and `region_tiers` for additional
groups in decreasing priority. Here `rho` has 30 sites in the default
mapping of a complete open rectangle. For a graph with removed corners,
pass explicit inventories in its actual storage order.

```python
from pepsy.operators import square_lattice_dmt_regions
from pepsy.optimizers import PauliDMT

triples = square_lattice_dmt_regions(5, 6, region_size=3)
fours = square_lattice_dmt_regions(5, 6, region_size=4)
run = PauliDMT(
    rho, max_bond=80, regions=triples, region_tiers=(fours,),
    region_selection="min_cover", constraint_mode="strict",
    tier_reserve_fraction=0.20, track_overlap=True,
    diagnostic_regions=(triples[0], fours[0]), rdm_check_every=10,
)
for start, cores in gate_stream:
    report = run.apply_transfer_mpo(start, cores)
    levels = [b.protection_tier for b in report.bond_reports]
    for sample in report.rdm_samples:
        print(sample.gate, sample.max_rdm_error, sample.min_eigenvalue, sample.purity)
```

Each cut tries the largest cumulative group first. A protected-rank budget
failure drops the lowest priority group and retries the same target. If a
construction fits but no candidate passes the numerical preservation guard,
the driver raises `FloatingPointError` without dropping a tier.
The mandatory group and protected observables remain
strict. Set `check_regions=True` for explicit split checks and a final
mandatory-region check on interval transfers.

`protection_tier` is the number of optional groups retained at that split.
Zero means mandatory only. `None` means hierarchy was disabled. The lowest
level across a transfer gives the common guarantee. A higher level on one
cut alone does not protect those additional regions across the transfer.

#### Reserve rank for residual correlations

Set `tier_reserve_fraction` to a fraction $f$ between zero and one. With
$\chi=80$ and $f=0.20$, an optional tier may use up to 64 directions
for the protected border. The other 16 remain available to the residual
SVD. The actual compression still uses `max_bond=80`.

$$
{\color{blue}r_{\rm reserve}=\lceil f\chi\rceil},\qquad
{\color{purple}r_{\rm protected}}\le \chi-r_{\rm reserve}.
$$

The optimized splitter counts the shared pivot once and adds the independent
off-diagonal ranks for a resolved Schur completion. The protected SVD
construction charges the sum of the two protected ranks. When the pivot
cannot be inverted safely, the
[direct border SVD](../operators/mpo_dmt.md#optional-improved-bond-truncation)
charges the numerical rank of the accepted completion. The reserve applies to the
accepted construction, including any protected observables.
The reserve defaults to zero. A positive value requires `region_tiers`.

Read `protected_rank_cost`, `residual_rank_budget` and `requested_reserve`
on each bond. The available budget is measured before cutoff. The residual
can have fewer nonzero directions. Mandatory constraints take priority,
so inspect `reserve_shortfall` if only the base level fits. Exact passes
can leave the cost, budget and shortfall as `None`. Each entry in
`tier_rejections` gives `(level, reason, cost)` in attempted order.
`"budget"` and `"reserve"` carry rank costs. `"strings"` carries a string count.

The optional `tier_string_limit` skips groups when the planned left and right
string counts together exceed the limit, including both trace columns.
It requires preplanned `smallest` or `min_cover` groups. These counts can
exceed the numerical ranks. The limit leaves mandatory constraints unchanged
and does not guarantee a particular residual rank. The default `None` uses
the numerical budget alone. More protected regions can reduce accuracy at
fixed bond dimension. Check convergence and physicality before relying on them.

For `min_cover`, planning and compression group strings by the crossing
regions that contain their support. Only the selected groups expand into
individual strings during compression. Each workspace retains
one structural projection plan per cut, side and level. `rank_aware` also
retains the candidate indices separately for each level. Every attempt
projects the current tensors and evaluates the ranks again. Retries share
the target factorization within a split, including the projection used to
score rectangular cuts. Per-split diagnostic QR and
marginal scans run only after a level fits the rank budget.

### Choose a 2D storage order

Use `plan_dmt_layout` before building the initial MPO. For example, the
following uses the same logical triples and fours as above and one copy
of each nearest-neighbor gate on the open rectangle. Here `product_cores`
contains independent one-site Pauli cores in logical order.

```python
from pepsy.operators import PauliMPO, plan_dmt_layout

plan = plan_dmt_layout(
    5, 6, max_bond=80, regions=triples, region_tiers=(fours,),
    tier_reserve_fraction=0.20,
)
for score in plan.scores:
    print(score.name, score.total_splits, score.peak_strings, score.over_budget_splits)

rho = PauliMPO.from_pauli_cores([product_cores[i] for i in plan.site_order])
run = PauliDMT(rho, **plan.driver_options)
```

- The default logical labels follow `square_lattice_dmt_regions`. For
  holes or another numbering, pass `site_coords[logical] = (x, y)` and
  matching logical inventories. Supply `gate_supports` in circuit order
  with repetitions and wraparound edges for the actual schedule.
- `plan.site_order[position]` gives the logical site. `plan.site_map[logical]`
  gives its storage position. `plan.gate_supports` preserves operand order.
  Rebuild interval cores at the mapped endpoints. If a directed two-site
  gate reverses, permute its input and output legs together before applying
  it in increasing storage order. Use `plan.map_regions` for diagnostics.
  An entangled MPO requires a proper physical permutation or a fresh build.
  Simply reordering its cores breaks the virtual bonds.
- The planner compares the input, standard `OneDMap` traversals and any
  `candidate_orders={"custom": site_order}`. Each gate contributes one
  split per spanned bond. Scores first minimize visits over the nominal
  string budget, starting with mandatory regions and then each cumulative
  tier. Ties use total splits, peak string counts, longest span and finally
  input order. `cut_visits` and `strings_by_tier` expose per-cut details.
- Both trace strings count. The base threshold is $\chi$. Optional levels
  use $\chi-r_{\rm reserve}$, capped by `tier_string_limit` if set.
  Planning defaults to `min_cover` and uses it as a proxy for `rank_aware`.
  The driver options carry the requested selection. Actual protected ranks
  depend on the state, observables and solver. Compare a short matched
  trajectory before drawing conclusions about runtime or accuracy.

### Measure a whole transfer and its protected regions

For unweighted inputs set `measure_errors=True` to record physical distances to each immediate
pre-truncation target. Inspect `max_local_rdm_error` and `rms_local_rdm_error`
for the Frobenius errors over the protected regions, and `global_hs_error`
for the full operator distance $\|\rho'-\rho_{\rm target}\|_F$.

```python
run = PauliDMT(rho, max_bond=64, regions=regions, measure_errors=True)
report = run.apply_transfer_mpo(start, transfer_cores)
print(report.max_local_rdm_error, report.global_hs_error)
for split in report.bond_reports:
    print(split.bond, split.max_local_rdm_error, split.global_hs_error)
```

The interval report compares its exact post-gate input with the final MPO.
Each bond entry compares its own two-site split. For a multi-gate `evolve`
call, use its final timestep's bond entries. Measurement is independent of
`check_regions` and `preservation_check` and adds optional contractions.

The protected data obeys, to numerical precision,

$$
\operatorname{Tr}_{\bar R} {\color{purple}\rho_{\mathrm{compressed}}}
=\operatorname{Tr}_{\bar R} {\color{blue}\rho_{\mathrm{target}}},
\qquad R\in\mathcal R.
$$

Here `target` is the pre-compression operator, after any gate. This preserves
energy through compression when every Hamiltonian term lies in a protected
region; it does not eliminate Trotter or accumulated evolution error.

| Control or cost | Practical meaning |
| --- | --- |
| `max_bond` | Conservative protected budget plus unprotected residual rank; a small cap can be rejected |
| `cutoff`, `cutoff_mode` | Paper mode applies these only to the free residual; optimized refinement can reuse rank after its SVD seeds; relaxed fallback uses zero-cutoff seeds |
| `cutoff="auto"` | `1e-12` in double precision, `1e-6` in single precision; a rank heuristic |
| 1D protection | At most four protected directions per side; local support/SVD costs grow with bond size |
| Explicit regions | More protected directions, full `4**k` output panels for `k` sites, and contractions along their MPO spans |
| Persistent driver | One initial canonicalization; subsequent gates reuse and invalidate environments locally |
| Nonadjacent lattice gates | The persistent driver splits each crossed bond once after applying the interval transfer |

Keep double precision for difficult long-chain problems. Guards can reject
unresolved traces or excessive marginal errors. Default 1D standalone sweeps
check every three-site marginal; gated updates use local constraints and the
resolved trace guard. Gated updates check every selected region when
`check_regions=True`; strict standalone sweeps compare original/final regions
once. With `check_regions=False`, bond/trace guards remain but full-region
defects are not measured. The
`preservation_check` policy controls whether finite verification failures
raise, warn and continue, or go unmeasured. Positivity and accurate long-time dynamics require
separate convergence checks. Successful persistent gates survive a later
failure, which can leave a partial timestep.

Run the [reproducible CPU benchmark](../../../examples/pauli_dmt_benchmark.py)
from the repository root, with the project's environment active and optional
`threadpoolctl` installed:

```bash
python examples/pauli_dmt_benchmark.py --case all --repeats 5 --profile
python examples/pauli_dmt_benchmark.py --case 2d-compress --dtype complex128
```

Timings exclude independent readout checks and first-call setup. Evolution
cases include workspace creation and two chain timesteps, with lattice
protection on the 2D case. JSON rows report samples, trace error, actual
discarded residual norms in Pauli-coefficient units, and an independent region
oracle for compression.
Use profiles to separate centre movement, SVD/protected splitting, and region
verification. See [measured bottlenecks](../../development/notes/2026-11-16-dmt-performance.md)
and the [full numerical contract](../operators/pauli_mpo.md#protected-density-matrix-truncation-dmt).

For the experimental real-Pauli interval update on mapped 6×6 lattices,
see [the benchmark](../../../examples/dmt_2d_window.py) and
[measured limits](../../development/notes/2026-11-19-dmt-2d-window.md).
That benchmark uses private workspaces. For new code use
[`PauliDMT.apply_gate`](#dense-gates-on-distant-sites).
Real coefficients enforce Hermiticity, while positivity,
chi convergence and large-chi numerical failures require separate checks.

For an accuracy comparison with `MpsOptimizer`, run
[`dmt_ising_dynamics.py`](../../../examples/dmt_ising_dynamics.py). It evolves
an L=16 transverse/tilted Ising chain with identical symmetric-sweep gates,
compares against exact Hamiltonian and exact gate-stream state vectors, and
audits three-site densities against each compression's own gated input.
`--audit-all` checks every DMT gate. `pauli-dmt-real` uses real coefficients
for Hermitian densities; `pauli-dmt` retains complex coefficient storage.
Neither local preservation nor real storage guarantees positivity or exact
long-time local dynamics. Equal MPS/MPO bond caps do not imply equal memory
or computational cost. See the
[measured comparison](../../development/notes/2026-11-19-dmt-ising-dynamics.md).
Use `--backend torch` for CPU Torch complex128 gates and complex storage;
the explicitly selected real-Pauli method retains float64 coefficients.
The [precision/positivity follow-up](../../development/notes/2026-11-19-dmt-complex128-positivity.md)
includes first-negativity traces, the paper's energy Fourier observable,
and separately documented failures and normalization limits.
For a direct comparison with the published energy curves, use
[`dmt_white_figures.py`](../../../examples/dmt_white_figures.py) and its
[Fig. 7/8 protocol](../../development/notes/2026-11-19-dmt-white-figures.md).
`--initial near-y-figure` in the Ising example selects the state inferred
from the published figure data; the default retains the printed-equation state.
