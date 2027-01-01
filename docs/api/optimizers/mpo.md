# `pepsy.optimizers.mpo.optimizer`

Use `mode="dmt"` for protected SVD replay on ordinary ket/bra MPO tensors,
including mapped 2D regions. For native Pauli-coefficient storage and persistent
adjacent-gate environments, use [`PauliDMT`](pauli_dmt.md).

## Minimal replay and option groups

```python
import quimb as qu
import quimb.tensor as qtn
from pepsy.optimizers import MpoOptimizer

opt = MpoOptimizer(
    qtn.MPO_identity(2),
    gates=[(qu.CNOT(), (0, 1))],
    chi=4,
)
result = opt.run(cutoff=0.0)
```

`run()` updates the current MPO and returns it. Another call replays the same
queue on that updated MPO. The operator retains its absolute scale.

## DAOE on a mapped lattice

Dissipation-assisted operator evolution (DAOE) damps high-weight Pauli
strings once per chosen interval. Use an open, dense qubit MPO and the
same physical coordinate map for the initial state, gates and regions.
Here one queue is one time step on an open square lattice.

```python
import numpy as np
import quimb.tensor as qtn
from pepsy.operators import PauliDampingMPO
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap

mapper = OneDMap(2, 3, mode="snake-row-major")
_, sites = mapper.build()
rho = qtn.MPO_product_operator([np.ones((2, 2), dtype=complex) / 2] * 6)
zz = np.diag(np.exp(-0.2j * np.array([1, -1, -1, 1])))
gates = [(zz, (a, sites[b])) for (x, y), a in sites.items()
         for b in ((x + 1, y), (x, y + 1)) if b in sites]
opt = MpoOptimizer(rho, gates, chi=16, mode="dmt")
corners = opt.dmt_lattice_regions(mapper, region_shape="L")
damping = PauliDampingMPO(6, max_weight=3, gamma=0.03)
rho_next = opt.run(daoe=damping, dmt_regions=corners, dmt_check_regions=True)
print(opt.get_daoe_reports())
```

- `mode="daoe"` uses direct gate replay and an ordinary SVD sweep after
  damping. The SVD may change trace and local densities.
- `mode="dmt"` with `daoe=damping` enforces the selected DMT constraints
  after every gate and again during filter compression. Omit `daoe` for
  the undamped control. For traceless operators use `dmt_variant="operator"`.
- By default a nonempty `run` applies one filter at the end.
  `daoe_every=k` filters after entries $k,2k,\ldots$ of each run, counting
  single-site gates too. A partial last group receives no extra filter.
  `gamma` is the damping per application. An identity filter skips the sweep.
- `opt.apply_daoe(damping)` filters once without replaying the queue.
  It also accepts `max_weight=...` and `gamma=...` directly. Pass
  `regions=corners` to request protected compression in any mode.
  In DMT mode the default regions are contiguous chain triples. Supply
  the lattice regions again for every call.

The [weight filter](../operators/pauli_mpo.md#daoe-weight-filter) preserves
every reduced operator on at most `max_weight` sites before compression.
At threshold three, strict feasible DMT can therefore preserve all selected
L-shaped densities through the entire filter step. With a lower threshold,
DMT preserves the **filtered** targets. Increasing the threshold increases
the counter bond, up to `max_weight + 1`. A filter sweeps the whole chain.

`get_daoe_reports()` returns one record per applied filter in the latest
run or manual filter. Each includes the one-based `after_gate` (zero for
manual filtering), parameters, compression method, Hilbert–Schmidt norms
before filtering and after recompression, and an optional `dmt_report`.
Use `dmt_diagnostics=True` for detailed filter and gate reports.
`get_dmt_reports()` keeps the gate reports separate during replay.
The norm change combines intentional dissipation and compression error.
Norm-survival fidelity becomes unavailable after filtering.

Later gates can convert damped strings back to local observables. Compare
with zero damping and vary the interval, threshold and bond dimension.
Trace preservation alone gives no guarantee of accuracy, stability or
positivity. See the [2D Ising comparison](../../development/notes/2026-12-30-mpo-daoe.md).

### DAOE diagnostics

Both `MpoOptimizer` and [native PauliDMT](pauli_dmt.md#daoe-with-physical-2d-regions)
accept `daoe_diagnostics=True` on `run` and `apply_daoe`.
Retrieve the results with `get_daoe_reports()`. The fields below separate
the intentional change to the operator from growth during recompression.

| Field | Physical meaning |
| --- | --- |
| `weight_fractions_before`, `weight_fractions_after` | Squared Hilbert–Schmidt fractions at weights 0 through $N$ before the filter and after recompression |
| `norm_filtered` | Exact damped target norm inferred from the input fractions |
| `filter_hs_error` | Hilbert–Schmidt distance between the input and the exact damped target |
| `gamma`, `gamma_cap` | Strength used for this filter and the requested upper limit |
| `filter_relative_change`, `max_relative_change` | Exact filter displacement divided by the input norm and the optional limit |
| `recompression_norm_ratio` | Output norm divided by the exact damped target norm |

For input fractions $p_w$ and multipliers $f_w=\exp[-\gamma\max(0,w-\ell_*)]$,

$$
{\color{blue}\|\mathcal D(\rho)\|_F^2}
=\|\rho\|_F^2\sum_w p_w f_w^2,\qquad
{\color{purple}\|\mathcal D(\rho)-\rho\|_F^2}
=\|\rho\|_F^2\sum_w p_w(1-f_w)^2.
$$

`get_pauli_weight_fractions()` measures the current operator without
filtering it. This works on an undamped control too. The calculation
propagates one doubled-bond environment per weight and takes
$O(N^2\chi^3)$ work and $O(N\chi^2)$ working memory. It avoids enumerating
Pauli strings. Fractions for a zero operator are all zero. An unchanged
zero target has ratio one. Diagnostics are host scalars and tuples.

Set `daoe_max_norm_ratio` to a finite bound of at least one to enable
these measurements and raise `FloatingPointError` before committing an
excessively amplified filter result. The comparison allows a roundoff
margin of $64N$ times machine epsilon. For example, 1.1 allows 10% growth
relative to the damped target. This check covers filter recompression
only. Use `atomic=True` for whole-run rollback in `MpoOptimizer`.
Monitor the physical norm and a reference observable over time as well.
The guard defaults to disabled.

### Adaptive DAOE

Pass `daoe_max_relative_change=b` to `run` or `apply_daoe` on either
driver. The default `None` uses the fixed strength. Zero skips the
filter and its compression sweep. For $0<b\le1$ the driver measures the
physical weight spectrum immediately before each filter, enables the
diagnostics above and selects

$$
{\color{blue}\gamma_t}=\max\left\{\gamma\in[0,\gamma_{\rm cap}]:
\sqrt{\sum_w p_w(t)\left(1-e^{-\gamma(w-\ell_*)_+}\right)^2}
\le {\color{purple}b}\right\}.
$$

The supplied `PauliDampingMPO.gamma` stays fixed as the cap. If the cap
exceeds the budget, a scalar bisection on the host reduces the strength.
The returned change is zero for zero input. The bound covers the exact
filter alone. Truncation, gate errors and repeated steps can still
accumulate. Set `daoe_max_norm_ratio` independently to catch growth
during recompression. The adaptive decision is outside the gradient graph.

See the [2D replay and zero-damping fit](pauli_dmt.md#zero-damping-extrapolation)
and the [convergence study](../../development/notes/2026-12-30-daoe-convergence.md).

## DMT gate-stream replay

For an open Symmray MPO, see [native Hubbard replay](#native-hubbard-replay).
The cached transfer and routing options below apply to dense MPOs.

The [Pauli DMT driver](pauli_dmt.md#replay-a-gate-stream) accepts the same
named rotations and bare dense gates in operand order. Ordinary MPO replay
also supports separate ket and bra payloads. Repeated fixed two-qubit
conjugations reuse their interval transfers across calls. The cache checks
the signed separation, promoted backend, dtype, device and 16 gate entries.
`clear_gate_cache()` releases the maps. Trainable Torch gates bypass this cache.

Use `dmt_protected_observables=[O, ...]` for exact MPO-observable protection
alongside `dmt_regions`. Manual compression, sandwich and interval methods
use `protected_observables` without the prefix. By default, fixed distant
two-qubit conjugations use joint interval replay with or without
protected observables. See the
[selected-region and measurement contract](../operators/dmt_protection.md).
For repeated fixed measurements, pass snapshots from
`pepsy.operators.prepare_dmt_observables` to reuse observable preparation;
ordinary MPO lists continue to refresh on each call.

`MpoOptimizer(..., mode="dmt").run()` processes the queue gate by gate. For
a bare `U`, it forms the full `U @ rho @ U.conj().T` target for that gate,
completes the DMT update, and uses the resulting MPO as input to the next
gate. To evolve with an explicitly assembled block MPO, call
[`apply_mpo_sandwich`](#exact-mpo-sandwich-followed-by-dmt).

| `dmt_truncation` | Bond compression | Automatic selection when omitted |
| --- | --- | --- |
| `"protected-svd"` | Keeps the protected components and truncates the free residual by SVD. `"paper"` is an alias. | `dmt_regions=None` with contiguous chain triples |
| `"optimized"` | Tries a direct Schur completion on eligible density cuts. Otherwise compares feasible seeds by local Frobenius error and allows up to `dmt_max_refinement_sweeps` constrained alternating sweeps. | Explicit `dmt_regions` |

Set `dmt_truncation="optimized"` to use it with the default chain triples, or
`dmt_truncation="protected-svd"` to use the original split with explicit regions.
Both methods use `dmt_constraint_mode="strict"` by default. Each completed
update must fit within `chi` and preserve the protected reduced operators to
numerical tolerance. Gate replay defaults to `dmt_max_refinement_sweeps=0`.
Pass a positive limit to enable alternating refinement when the solver
cannot certify the one-cut optimum directly. See the
[bond compression details](../operators/mpo_dmt.md#optional-improved-bond-truncation).

The region selection default is `"smallest"`. Use
`dmt_region_selection="min_cover"` to share protection across regions.
`compress_dmt`, `apply_mpo_sandwich`, and `apply_transfer_mpo` use
`truncation` and `max_refinement_sweeps` without the `dmt_` prefix.
Both gate-update methods also default to zero refinement sweeps.
Standalone `compress_dmt` defaults to up to eight refinement sweeps.

Replay defaults to `dmt_check_regions=False`, retaining cheap bond and density
trace checks. Set it to `True` for full-region preservation verification.
RDM/global error distances are separately enabled by `dmt_measure_errors=True`.
Use `dmt_constraint_mode="relaxed"` only when allowing local-density errors
to fit a small cap; disabling expensive verification does not require relaxation.
To continue and record finite preservation failures without relaxing the
protected constraints, use `run(dmt_preservation_check="warn")` and read
`get_dmt_reports()` after each call. `dmt_preservation_check="off"` skips
outer bond/trace and full marginal verification. Manual `compress_dmt` takes
`preservation_check` without the prefix. The library default is `"raise"`;
see the [verification policy](../operators/mpo_dmt.md#preservation-verification-policy).

```python
import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm
from pepsy.operators import ClusterLattice
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap

mapper = OneDMap(3, 3, mode="snake-row-major")
_, sites = mapper.build()
periodic = True
lattice = ClusterLattice.square(*mapper.shape, cyclic=periodic)
rho = qtn.MPO_product_operator([np.array([[.65, .1], [.1, .35]])] * 9)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
U = expm(-.05j * (np.kron(Z, Z) + .3 * np.kron(X, np.eye(2))))
gates = [(U, (sites[a], sites[b])) for a, b in lattice.edges]
opt = MpoOptimizer(rho, gates, chi=40, mode="dmt", contraction_opt="greedy")
regions = opt.dmt_lattice_regions(mapper, region_size=3, periodic=periodic)
settings = dict(dmt_regions=regions, dmt_truncation="optimized", dmt_measure_errors=True)
rho_t = opt.run(**settings)
rho_t = opt.run(**settings)  # Reuse the committed canonical workspace.

# Compress the current state without replaying its queue:
rho_t, report = opt.compress_dmt(regions=regions, return_report=True, max_refinement_sweeps=0)
```

`OneDMap` maps physical coordinates to logical gate labels.
`dmt_lattice_regions` accounts for the optimizer's installed layout and
returns storage positions. `region_size=ell` selects all connected regions
of exactly ℓ spins, default three. Inventories are cached automatically by
canonical JSON geometry and current layout. `periodic=True` wraps both axes.
For triples, `region_shape="L"` selects only a central site and two
perpendicular nearest neighbors. The default includes straight triples too.
Use the same boundary choice to build the gate queue. The example uses a
single pass through the lattice edges. The queue defines the gate order.

`run(dmt_update="interval")` is the default for DMT. Supply a fixed
two-qubit gate as a bare `U` on any ordered pair. On NumPy, Torch, CuPy
and eager JAX, a distant gate becomes one transfer MPO for both ket and bra.
The [same gate factorization](pauli_dmt.md#dense-gates-on-distant-sites)
emits the endpoint maps directly in matrix units for ordinary MPO storage.
Its bond dimension is the squared numerical operator Schmidt rank of the
gate, four for a generic RZZ rotation and up to 16 for a general gate.
Fixed diagonal ket/bra pairs and one-sided diagonal gates also use interval
replay. DMT then compresses the span between the endpoints while enforcing
the requested regional and observable constraints. Even the first eligible
gate uses this path. Replay canonicalizes the input exactly when necessary
and caps any oversized spectator bonds after applying the gate.

Matching replay settings retain the workspace across calls and queue changes.
With a cached workspace, one-site gates act exactly at the moved center
and adjacent gates split only the acted-on bond. Without a compatible
workspace, gates outside the interval path use an exact target and full sweep.

Use `run(dmt_update="canonical")` to recover the previous schedule.
With a cached workspace and regional protection alone, distant gates use
exact forward SWAPs and protect the permuted regions during return SWAPs.
Temporary ranks can exceed `chi` until the original order is restored.
This route also handles gates ineligible for interval replay, including
trainable Torch gates and independent nondiagonal ket/bra payloads.
Distant gates with protected observables require
the full target when no interval transfer applies.

Failed preservation or protected-budget checks can trigger a full-target
retry from the original state. Gate factorization resolves numerical rank
at machine precision. DMT alone applies `chi` and the requested residual cutoff. Reversed supports,
explicit ket/bra pairs and one-sided payloads follow the
[MPO matrix convention](#gate-conventions).

Compression order can change unprotected correlations. Each route can
produce a different trajectory at finite bond dimension.

`info_c` remains the same dictionary across commits, resets and rollback;
`info_c["cur_orthog"]` reflects the live committed gauge. Scratch targets
have separate canonical metadata. Cache validation checks state/tensor/array
identity, index order, isometry hints, shape, dtype/device, exponent, DMT
settings and available array version counters. This needs no tensor-content
hash or numerical isometry scan. Manual canonicalization and `set_mpo()`
invalidate the DMT cache. After writing directly into a NumPy buffer, call
`opt.sync_canonicalization()` before replay; such writes cannot be detected
from array identity alone. Manual `compress_dmt()` seeds a reusable workspace
when its settings match the next replay call. Pass `max_refinement_sweeps=0`
to match the default replay refinement limit.

`PauliMPO` and `PauliDMT` expose their own dictionaries using the same
[canonical metadata convention](pauli_dmt.md#canonical-metadata-ownership).
These dictionaries and their numerical states remain independently owned.

Use `run(dmt_update="full")` to force the full-target/sweep route after every
gate for reference comparisons. The update routes share the truncation,
dtype and preservation policies. See the
[cache benchmark and validation](../../development/notes/2026-11-19-dmt-canonical-cache.md).

The preservation condition for every requested region is

$$
\operatorname{Tr}_{\bar R}{\color{purple}\rho_{j+1}}
=\operatorname{Tr}_{\bar R}{\color{blue}\mathcal G_j(\rho_j)}.
$$

Here $\rho_j$ is the **current compressed** MPO. Future gates can move
previously discarded information into local observables, so this is not an
exactness guarantee for the entire untruncated circuit trajectory.

- `dmt_regions=None` protects contiguous three-site reduced operators;
  explicit regions are **storage positions**, including noncontiguous lattice
  neighborhoods. After installing a persistent layout, build the regions
  with `opt.dmt_lattice_regions(mapper, ...)`. Gate queues retain logical labels.
  DMT options apply per call; pass `dmt_regions` again on subsequent runs.
- `dmt_variant="density"` requires resolved nonzero trace;
  `"operator"` also supports traceless/non-Hermitian operators. Positivity and
  global Hermiticity are not guaranteed by ordinary complex-basis truncation.
  Density routing removes bounded trace roundoff relative to the gate's
  computed two-site target, including nonunitary trace changes; it does not
  force trace one. With `dmt_check_regions=True`, physical marginal checks run
  again after this correction.
- `run` and `compress_dmt` default to `cutoff="auto"`,
  `cutoff_mode="auto"`: `1e-12` for double precision, `1e-6` for single
  precision, with `"rel"` applied only to the free residual spectrum.
  The protected directions are retained regardless of cutoff.
  Set `cutoff=0.` explicitly for zero-cutoff compression. Absolute policies retain
  the [physical-unit contract](../operators/mpo_dmt.md#contract).
- `dmt_diagnostics=True` collects reports returned by `get_dmt_reports()` for
  the latest DMT operation. The default avoids extra split diagnostics;
  full marginal checks are opt-in with `dmt_check_regions=True`. Cheap bond
  and density trace checks stay active. `report.check_regions` records the
  selected full-check mode. Manual `compress_dmt(return_report=True)`
  returns and retains one report. A full-sweep report contains all visited
  bonds; a local-update report contains one bond. Workspace updates report
  pre-gate source bond dimensions. Routed reports include temporary-order
  splits and any final cap-restoration splits; intermediate reported ranks
  may exceed the requested final `chi`. `info_c` records the actual final center.
- `dmt_measure_errors=True` also collects one report per gate. The fields
  `max_local_rdm_error`, `rms_local_rdm_error`, and `global_hs_error` measure
  Frobenius distances to the exact post-gate operator in physical units.
  Full sweeps and routed gates measure the complete update, including any
  return SWAP truncations. The global measurement uses a canonical difference
  MPO. Overlapping RDMs share partial contractions within each scan.
  Measurement is opt-in and independent of preservation verification.
  Use `measure_errors=True` on `compress_dmt`, `apply_transfer_mpo`, or
  `apply_mpo_sandwich`. All default to `False`; requesting a report alone
  does not enable these distances.
- DMT is not an orthogonal projection. Norm-survival fidelity estimates become
  `None` after DMT until `set_mpo()` starts a new reference interval. Absolute
  norms, legacy norm proxies and historical ordinary norm events remain
  available; use DMT reports for preservation diagnostics.
- Targets and compression are disposable until each step succeeds.
  `atomic=True` restores the pre-run optimizer state on failure;
  `atomic=False` retains completed gates. No ordinary-compression fallback is
  allowed because it could drop protected data.
- Dense replay uses open MPOs on NumPy/Torch/JAX. Real states are
  promoted when complex gates require it. Cyclic MPOs,
  channel-sum events and gates of arity above two are explicitly rejected.
  `layout=` during DMT replay, nonzero `target_cutoff`, ordinary compressor
  overrides and fallback selection are also rejected.
- Torch differentiation through full replay needs the explicit stabilized
  policy `TorchLinalgConfig(stabilized=True, quimb_split_drivers=True)`.
  Adaptive ranks and degenerate truncation boundaries remain limitations.

For square lattices, a snake ordering makes many physical edges adjacent in
MPO storage and eligible for local updates. The routed and interval paths
confine compression to the gate span. Their compressed trajectories can
differ from full sweeps at the same bond cap. `timing=True` separates
`dmt.local`, `dmt.routed`, `dmt.interval`,
`dmt.target` and `dmt.compress` costs. A routed or interval attempt followed by
full-target stages for the same gate indicates a fallback. Long spans, target bond growth, SVDs and region-panel
checks can still dominate 2D cost. This is MPO storage, not native PEPO
evolution or a fully JIT-compiled algorithm. Use the reproducible
[CPU benchmark](../../../examples/mpo_dmt_benchmark.py) for measured costs.

To protect **all connected ℓ-site physical regions**, build one inventory
after installing any layout:

```python
regions = opt.dmt_lattice_regions(mapper, region_size=ell)
rho = opt.run(
    dmt_regions=regions,
    dmt_truncation="optimized",
    dmt_max_refinement_sweeps=0,
    dmt_region_selection="min_cover",
)
```

Use `dmt_truncation="protected-svd"` for the paper's connected-residual rule.
`"optimized"` keeps the same region constraints while trying rank-sharing
Schur completion; a positive refinement budget adds guarded alternating
updates. These choices change the approximation, so compare physical errors
as well as timing. Full preservation checks are enabled with
`dmt_check_regions=True`. [Connected-region contract](../operators/pauli_mpo.md#physical-lattice-regions).
The [paper check and matched timings](../../development/notes/2026-12-14-dmt-connected-regions.md)
separate kernel improvements, truncation error and real-Pauli storage costs.

For physical 2D dynamics, use the [exact-reference benchmark](../../../examples/dmt_2d_dynamics.py).
It includes every square-lattice edge and separates continuous-time,
uncompressed Trotter and compressed trajectories. The
[finite-size results](../../development/notes/2026-11-19-dmt-2d-dynamics.md)
compare DMT with unconstrained variational MPO compression; per-gate marginal
preservation and energy accuracy alone do not certify long-time local accuracy.

For the infinite-temperature spin correlations in Anand et al., use
`dmt_variant="operator"` and `square_lattice_dmt_regions(..., region_size=3)`
with the same map as the MPO. The
[CPU Heisenberg study](../../../examples/dmt_heisenberg_lattice.py) varies
bond cap, timestep, and grid size. It compares spin and current profiles
against both exact continuous time and the same uncompressed gate sequence,
and measures fourfold symmetry on odd square grids.
[Anand et al., Figure 1 and Appendix A](https://arxiv.org/pdf/2610.40776)

For 4×4 and rectangles through 16 spins, the
[scalable companion](../../../examples/dmt_2d_scaling.py) uses sparse
statevector references and local readout without a global density matrix.
Its [runtime/accuracy record](../../development/notes/2026-11-19-dmt-2d-scaling.md)
distinguishes routed replay from full protected sweeps with exact rank-two
Ising targets. These update orders can produce different truncated trajectories.

| Purpose | Controls | What to keep in mind |
| --- | --- | --- |
| Compression | `mode`, `submpo_method`, `compression_opts`, `compression_seed` | `mode` persists; compression overrides apply to this call |
| Pauli damping | `daoe`, `daoe_every` | Use `mode="daoe"` for SVD or `mode="dmt"` for protected compression |
| Accuracy | Constructor `chi`; run `cutoff`, `cutoff_mode` | Bond cap and truncation rule are separate |
| FIT schedule | `n_iter`, `fit_block_size`, `fit_adaptive_sweeps`, `fit_rtol` | Named DMRG modes determine their block schedule |
| FIT target and guess | `target_cutoff`, `fit_target_strategy`, `fit_init_strategy` | The disposable guess does not replace the exact target |
| Layout | `layout`, `layout_allow_lossy_reorder` | Installing a layout changes persistent ordering |
| Failure recovery | `atomic`, `transactional_steps`, `fit_fallback` | Run rollback, local FIT rollback, and full replay fallback are distinct |
| Diagnostics | `finite_check`, `timing`, `fit_overlap_diagnostics` | Disabled by default; enabling adds work |

`atomic=True` restores optimizer state if numerical replay fails. With
`inplace=True`, external references can already have observed changes to the
original MPO. `transactional_steps=True` protects individual FIT updates when
whole-run atomicity is disabled. `fit_fallback="direct"` or `"svd"` restores
the pre-replay snapshot and replays the full queue through that backend.
Layout installation occurs before the replay snapshot; run rollback does not
undo an installed layout. Inspect `last_run_status`, `last_run_error`, and
`last_run_fallback` after an attempted replay.

Use `finite_check` in new code. The retained `fit_finite_check` alias is
resolved at the public call boundary; explicitly conflicting values raise.

### Native Hubbard replay

Use the same `Fermion` instance for the Fock density and its gates. Entries
in `occupations` are pairs of up and down occupations. This example measures
the physical double occupancy at site 1 after a Hubbard Strang step.

```python
import pepsy
from pepsy.tensors import trace_mpo

f = pepsy.Fermion(spinful=True, symmetry="U1U1")
rho = pepsy.ps_to_mpo(3, fermion=f, occupations=((1, 0), (0, 1), (0, 0)))
gates = f.strang_gate_stream([(0, 1), (1, 2)], dt=0.03, t=1.0, U=2.0)
opt = pepsy.MpoOptimizer(rho, gates=gates, chi=16, mode="dmt")
rho = opt.run(progbar=False, dmt_diagnostics=True, dmt_check_regions=True)
doublon = trace_mpo(rho, f.observable("double"), (1,), normalize=True)
reports = opt.get_dmt_reports()
```

The default three-site window covers this whole example. On longer chains,
`dmt_regions=[(0, 1), (1, 2)]` protects the specified two-site reduced
operators at each compression. Use `dmt_variant="operator"` for traceless
inputs. To compress the current MPO without replaying gates, use
`opt.compress_dmt(regions=..., return_report=True)`.

Native replay accepts neutral one- and two-site Symmray gates, including
distant and reversed supports. Match their grading, symmetry and physical
charge maps to the MPO. All update settings use the full gated target and
a [charge-resolved sweep](../operators/mpo_dmt.md#symmray-charge-sectors)
with one shared `chi`. Use `dmt_measure_errors=True` for per-gate local
and global distances and the output adjoint defect. Interval transfers
and MPO sandwiches remain dense-only.

For the spin solver's usual three-site protection, omit `dmt_regions`.
Use `dmt_truncation="protected-svd"` or `dmt_truncation="optimized"`
to compare the two rank allocations on identical windows. The first is
the default for implicit triples. Explicit regions default to the second.
Enable `dmt_check_regions=True` to check each gate's compressed output
against its uncompressed target. The final error against exact evolution
can be much larger than these per-gate marginal errors.

For a Hermitian density, `dmt_truncation="paired-optimized"` combines
the optimized split with inverse-charge allocation and checks the
output adjoint defect. The following example protects a spin-resolved
hopping expectation and a pair transfer in addition to all one-site
marginals. It uses the same three-site `f` and `gates` as above.

```python
rho = pepsy.ps_to_mpo(3, fermion=f, occupations=((1, 0), (0, 1), (0, 0)))
observables = [
    f.build_mpo({(0, 2): op}, L=3)
    for op in (f.hopping_operator(spin="up", peierls_angle=0.3), f.eta_pair_operator())
]
opt = pepsy.MpoOptimizer(rho, gates=gates, chi=16, mode="dmt")
rho = opt.run(
    dmt_truncation="paired-optimized",
    dmt_regions=[(i,) for i in range(3)],
    dmt_protected_observables=observables,
    dmt_observable_side="auto",
    dmt_diagnostics=True,
    progbar=False,
)
worst = max(max(r.protected_observable_errors) for r in opt.get_dmt_reports())
```

For native replay, `dmt_protected_observables` also accepts a function
of the zero-based step and the ordered tuple of storage positions.
The driver collects the requests in execution order before applying
gates and builds the environments on each post-gate state. For example,
the following selector protects the two spin currents separately and
the Hermitian transfer of a doublon on each active edge.

```python
from functools import cache
from math import pi
from pepsy.operators import prepare_dmt_observables

@cache
def edge(where):
    ops = [f.hopping_operator(spin=s, peierls_angle=pi / 2) for s in ("up", "down")]
    ops.append(f.eta_pair_operator())
    return prepare_dmt_observables([f.build_mpo({where: op}, L=3) for op in ops])

def select(step, where):
    return edge(where) if len(where) == 2 else ()

rho = pepsy.ps_to_mpo(3, fermion=f, occupations=((1, 0), (0, 1), (0, 0)))
opt = pepsy.MpoOptimizer(rho, gates=gates, chi=16, mode="dmt")
rho = opt.run(
    dmt_regions=[(i,) for i in range(3)],
    dmt_protected_observables=select,
    dmt_observable_side="adaptive",
    dmt_truncation="paired-stabilized",
    dmt_diagnostics=True,
    progbar=False,
)
```

An empty selection is valid when region protection remains active.
With `dmt_regions=()`, supply at least one observable at every step.
See [adaptive protection](../operators/dmt_protection.md#symmray-observables)
and [bounded Hermiticity correction](../operators/mpo_dmt.md#paired-density-truncation).

Use [scalar protection](../operators/dmt_protection.md#symmray-observables)
to constrain just the expectations when the retained sectors allow it.
The alternative `dmt_truncation="paired"` works together with
`dmt_regions=[(i,) for i in range(rho.L)]` or explicit pairs. This
keeps complete groups of tied residual singular values within the cap.
The [paired split and real Majorana example](../operators/mpo_dmt.md#paired-density-truncation)
describe the charge and parity options. For gates that mix spins but
conserve total number, choose `symmetry="U1"`.

## Exact MPO sandwich followed by DMT

For a circuit given as `(G, where)` pairs in application order, build the
forward MPO with ket-only gates on an identity. This example assumes
compatible complex dtypes for the gate arrays and the density MPO.

```python
import autoray as ar
import quimb.tensor as qtn
from pepsy.backends import infer_backend_converter_from_sample
from pepsy.optimizers import MpoOptimizer

sample = rho[0].data
identity = qtn.MPO_identity_like(rho, dtype=ar.get_dtype_name(sample))
identity.apply_to_arrays(infer_backend_converter_from_sample(sample))
ket_gates = [((G, None), where) for G, where in gates]
builder = MpoOptimizer(identity, ket_gates, chi=chi_U, mode="direct")
U = builder.run(cutoff=0.0)
```

The construction cap `chi_U` controls the bond available to build `U`.
The sandwich then uses the supplied `U` as its exact operator.

```python
rho, report = opt.apply_mpo_sandwich(U, regions=regions, return_report=True)
```

Pass a full open-boundary Quimb MPO `U` in the same storage order, with
matching physical dimensions, array backend, and device. Both DMT
optimizers use Quimb's lazy MPO sandwich to form $U\rho U^\dagger$.
To inspect the exact layered target before compression, call Quimb directly.

```python
target = rho.gate_sandwich_with_op_lazy(U)

# Equivalent explicit upper and lower actions
U_dagger = U.conj().partial_transpose(range(U.L))
target = rho.gate_upper_with_op_lazy(U)
target.gate_lower_with_op_lazy_(U_dagger)
```

The upper method multiplies from the left and the lower method multiplies
from the right. When you supply the assembled adjoint as above, the lower
method uses its default `transpose=False`. The equivalent call with the
conjugated forward MPO is `target.gate_lower_with_op_lazy_(U.conj(), transpose=True)`
on the upper-only target. Conjugation and the index transpose keep the
tensor arrays on their original backend and device.

For `MpoOptimizer.apply_mpo_sandwich`, Quimb contracts the three layers at
each site. Thin QR/LQ sets the center at site zero before the protected
sweep visits every bond. The transient bond sizes can reach the input
density bond times the square of the corresponding bond of `U`.

The compression options match `compress_dmt`. Set `measure_errors=True` to
measure peak and RMS RDM errors and the global Hilbert–Schmidt distance
between the untruncated sandwich and the completed sweep. The default is
`False`; unmeasured fields are `None`. This choice is independent of
`check_regions`, which still defaults to `True` for preservation verification.
With measurements enabled and `return_report=False`, retrieve the report
through `opt.get_dmt_reports()`. The state and
`info_c["cur_orthog"]` commit together after the sweep succeeds.

The density norm guard is automatic for trace-one density targets.
Pass `density_norm_guard=True` to require unit trace or `False` to
disable it. The guard checks the trace before and after the sweep.
At each cut the canonical center factor gives the Frobenius norm
directly. With zero cutoff, fitting bonds use exact QR/LQ. If relaxed mode needs an
unweighted retry, it slices the existing Schmidt spectrum to obtain
a trace-preserving SVD seed. The bond report marks norm-driven relaxed
retries with `density_norm_fallback`.
In strict mode any accepted replacement must preserve the protected RDMs.
A failure leaves the previous MPO committed. The norm bound is a necessary
condition for a physical density operator. Positivity is a stronger test.

## Exact interval transfer maps

`opt.apply_transfer_mpo(start, transfer_cores, *, absorb="auto",
update="interval", regions=None, return_report=False, ...)` applies a supplied
physical map exactly, then uses the shared protected-SVD compressor. Each
open-boundary core has axes `(left, right, output, input)`, where each physical
axis uses fused matrix-unit order `(ket, bra)`. Unlike gate-stream payloads,
these cores have **no gate transpose convention**. NumPy constants are aligned
with the MPO's native backend and common dtype.

`update="interval"` compresses the changed interval; `update="full"` visits
all chain bonds. An uncached oversized source is prepared exactly and capped
only after the map, including oversized spectator bonds. Matching subsequent
calls reuse owned canonical cores and environments. `absorb="auto"` starts
at the nearer endpoint; `"left"` and `"right"` fix the sweep direction.

For eligible fixed ZZ intervals the [block QR/LQ sweep](pauli_dmt.md#exact-interval-transfer-mpos)
separates the four matrix-unit outputs into four one-channel groups.
It keeps the ordinary ket/bra coordinates and recombines all channels
before protected compression. Square centers reuse the identity basis.

With `apply_transfer_mpo`, `check_regions` defaults to `False` and
`max_refinement_sweeps` defaults to `0`.
Full strict checks compare post-action and final panels once. Bond and scalar
trace checks remain active; a one-site interval action has no post-target
factorization, so it retains finite/nonzero-density checks without duplicate
trace contractions. Use `preservation_check="warn"` to continue on finite
preservation failures and collect `get_dmt_reports()` after each call.
Reports include update-level failures even when no bond split occurred.

Returns the live MPO, or `(MPO, MPODMTReport)` with `return_report=True`.
State, `info_c` and reports commit together after success. Gate queues are
unchanged; the operation invalidates norm-survival fidelity estimates.
Use this method for explicit transfer cores. Gate-stream `run()` builds
transfers automatically for eligible distant gates.
The [Pauli counterpart](pauli_dmt.md#exact-interval-transfer-mpos)
uses coefficient coordinates and the same splitting kernel. The
[Torch example](../../../examples/dmt_torch_lattice.py) constructs both maps
for the same physical 2D Hamiltonian.

## Supported representations and compression

Dense direct replay accepts `run(mpo_factorization="projector")` to use
paired-factor derivatives in gate construction, canonicalization and every
compression split. This avoids differentiating arbitrary singular vectors
within a retained degenerate subspace. It reuses canonical-center metadata
and preserves the requested `chi`, cutoff, dtype, device and operator scale.
The compatibility default is `"qr"`.

The mode applies the existing cutoff rule followed by numerical-null removal
at `max(m,n) * eps * s_max`. It supports dense NumPy/Torch and first-order
Torch derivatives. A locally fixed rank and resolved kept/discarded gap are
required. Noninvariant or numerically unresolved factor cotangents raise
`pepsy.backends.ProjectorDerivativeError` (a `RuntimeError` subclass).
Passing a forward check alone does not establish derivative accuracy.
Native symmetry arrays, cyclic MPO storage, other compressors, channel
streams, layout changes and fallback replay are rejected explicitly.
Global QR/SVD registrations are unchanged. See the
[implementation and numerical evidence](../../development/notes/2026-10-10-mpo-paired-gradients.md).

Dense Quimb gate replay accepts `run(compression_opts=...)` for both MPO
physical layers. See [compression stages](../boundary/compression.md) for
intermediate/final settings and the restrictions on native and channel replay.

`MpoOptimizer` accepts ordinary Quimb MPOs and Symmray block-sparse MPOs. For
a native graded fermion workflow, use the canonical
`Fermion.build_mpo(...)` entry point and replay the matching native gate
stream:

```python
fermion = pepsy.Fermion(spinful=True, symmetry="U1U1")
edges = [(0, 1), (1, 2)]
hamiltonian = fermion.hamiltonian(edges, t=1.0, U=2.0, mu=0.1)
mpo = fermion.build_mpo(hamiltonian=hamiltonian, L=3)

opt = pepsy.MpoOptimizer(
    mpo,
    hamiltonian.trotter_gates(0.01),
    chi=16,
    mode="svd",
)
mpo = opt.run(progbar=False)
```

`MpoOptimizer` defaults to `mode="direct"`, matching `MpsOptimizer`.
The historical `"mpo"` and `"quimb"` names remain silent aliases. Here
**direct** names the compression algorithm; **MPO** names the evolved operator.
Select `"dmrg"` or a named DMRG mode explicitly for variational fitting.

For dense MPOs, `mode="direct"` accepts one- or multi-site dense gates, including
non-contiguous supports such as `(0, 1, 3)`. The gate matrix has dimension
`2**len(where)` by `2**len(where)` for qubit sites. Bare/default two-site gates
use Quimb's native `gate_sandwich_with_auto_swap` route when available,
including automatic swaps for non-local supports. Explicit ket/bra pairs and
multi-site gates retain the dedicated layer-compression path. `mode="svd"`
and `mode="dmrg"` retain their one-/two-site replay contracts. Native Symmray
`mode="direct"` uses the symmetry-aware SVD route and therefore follows that
one-/two-site restriction.

The dense MPO compression backend exposes the same Quimb compressor family as
`MpsOptimizer`. `mode="src"` is equivalent to `mode="quimb-src"`, and the
legacy-qualified `mode="mpo-src"` spelling is equivalent as well. The same
aliases are available for `direct`, `dm`, `zipup`, `zipup-first`,
`zipup-oversample`, `src`, `src-first`, `src-oversample`, `srcmps`,
`srcmps-first`, `srcmps-oversample`, `sdc`, `sdc-oversample`, `sdcr`,
`sdcr-oversample`, `fit-zipup`, `fit-projector`, and `fit-oversample`. Use the
qualified `quimb-fit` or
`mpo-fit` spelling for Quimb's FIT compressor because bare `mode="fit"`
remains the historical DMRG alias. The `sdcr` pair uses randomized SVDs for
its successive environments; base `sdcr` uses a relative cutoff there because
cumulative cutoff modes are not valid for that randomized stage. These modes
compress the ket and bra
physical layers independently through `gate_nonlocal_opt` except for the
native bare/default two-site `mode="direct"` route described above; they do not
turn MPO evolution into an MPS-only `mix`, `su`, `perm`, or `swap` algorithm.
On a native Symmray MPO, all of these aliases intentionally select the
existing block-aware SVD path so no dense auxiliary MPO is constructed.

For dense local-term construction, `ham_tn.to_mpo(...)` performs a small
structural deparallelization/delinearization sweep before the requested Quimb
compression. In the shared automaton route this follows exact
prefix/future-channel sharing; in `compress="term"` mode it runs before every
per-term SVD, preventing each direct-sum addition from carrying redundant
channels into the next compression. The pass is exact to floating-point
roundoff, runs only for NumPy-backed operator tensors, and is skipped for
Torch/autodiff and native Symmray data so their backend metadata and gradients
remain intact. The same builder policy also applies when the result is
converted with `to_pepo(...)`.

The public `ham_tn.to_*` builders default to `compress="term"`: terms are
accumulated and compressed one at a time. Pass `compress=True` or
`compress="auto"` to request the workload-aware route, or
`compress="automaton"` to force finite-state assembly.

Pass `progbar=True` to `ham_tn.to_mpo(...)` (or `to_pepo(...)`) for an
MPS-style construction bar. In a term-by-term build, it advances once per
term and displays `chi=current/cap`; `peak` reports a temporarily larger
direct-sum bond before that term's compression. The default is `False`, so
existing output remains quiet.

For an explicit neutral term collection, arbitrary one- or multi-site support
is accepted:

```python
term = fermion.operator_term(
    [(1.0, ((0, "create_up"), (2, "annihilate_up")))],
    sites=(0, 2),
    add_hc=True,
)
mpo = fermion.build_mpo({(0, 2): term}, L=3)
```

The Jordan-Wigner compatibility path remains available by passing
`fermionic=False` to the same builder, together with the matching
`SymHamiltonian.jw_trotter_gates(...)` stream:

```python
fermion = pepsy.Fermion(spinful=True, symmetry="U1U1")
edges = [(0, 1), (1, 2)]
hamiltonian = fermion.hamiltonian(edges, t=1.0, U=2.0, mu=0.1)
mpo = fermion.build_mpo(
    edges, L=3, t=1.0, U=2.0, mu=0.1, fermionic=False
)

opt = pepsy.MpoOptimizer(
    mpo,
    hamiltonian.jw_trotter_gates(0.01),
    chi=16,
    mode="svd",
)
mpo = opt.run(progbar=False)
```

Symmray gates keep their charge and dual metadata and are not coerced to dense
arrays. Native graded gates from `Fermion.strang_gate_stream(...)` are accepted
as well; even gates are adapted explicitly to the MPO's Jordan-Wigner
convention. `mode="svd"` and native `mode="direct"` use symmetry-aware direct
compression, while native `mode="dmrg"` and its `dmrg1`/`dmrg2`/`dmrg3`
schedule aliases use block-aware FIT. All three avoid
generic dense auxiliary MPO compression and bond padding, which do not support
multi-sector Symmray bonds reliably.

Native MPO tensors retain their Symmray graded metadata throughout replay and
compression. `mode="svd"` and `mode="direct"` use the block-aware direct SVD path
for native Symmray MPOs, while `mode="dmrg"` and the named DMRG schedules use
native block-aware FIT; the
optimizer does not require a dense conversion of the input MPO.

<a id="gate-conventions"></a>

Pass dense gates in Quimb's output/input order. For a gate tensor, list
the output axes in the order of `where`, followed by the input axes in the
same order. The upper leg is the ket (row) and the lower leg is the bra
(column) in every replay mode, including DMT.
The optimizer takes its physical-index and site-tag formats from the supplied
MPO. For one-sided replay on a rectangular MPO, size the gate using the
physical dimensions of the selected leg. DMT requires square local operators
with uniform dimensions.

```text
U                 -> U @ O @ U.conj().T
(U, None)         -> U @ O
(None, Y)         -> O @ Y.conj().T
(U, Y)            -> U @ O @ Y.conj().T
```

Pass `Y` as the second entry. The optimizer applies its adjoint on the
right. To apply `U† @ O @ U`, queue the adjoint of `U` as a bare entry.
Native Symmray replay preserves graded metadata. `MpoChannelEvent`
uses the weighted Kraus sum `sum_a w_a K_a @ O @ K_a†`.
[Migration from transposed dense payloads](../../development/api-migration.md#unreleased-mpo-gate-convention).

Backend conversion is explicit and state-derived, matching the MPS helper:

```python
gate = opt.to_backend(gate)
```

The converter follows the live MPO's backend, dtype, and device and returns an
already-compatible payload by identity. Dense payloads cannot be generically
cast into a native Symmray MPO because charge and fermionic metadata would be
lost; construct those gates natively instead.

For MPO DMRG, `fit_block_size=2` is the default native two-site FIT update.
`fit_block_size=3` enables the corresponding three-site effective tensor and
two direction-aware SVD splits; an interval containing only two sites
automatically uses the two-site update. The optimizer forwards `cutoff`,
`cutoff_mode`, `chi`, and `fit_sweep_sequence` to every output FIT split.
The first one or two sweeps can use the three-site block through
`fit_three_site_sweeps`; remaining sweeps use one-site refinement. Batched
targets accept `fit_max_span="auto"` to split disjoint gates before a wide
active window is formed. `cutoff="auto"` selects a dtype-aware cutoff.
`target_cutoff` controls construction of the disposable target MPO, including
the dense gate factorization for both single and batched materialized targets.
Use `fit_block_size=1` to retain the legacy fixed-rank one-site path.

The named modes are schedule aliases over this same MPO/FIT implementation:

| mode | warm-up block | warm-up policy | following sweeps |
| --- | --- | --- | --- |
| `dmrg1` | two-site | exactly two sweeps, unless the active window or full MPO is already at its attainable rank ceiling | one-site FIT; phase latches after full-chain saturation |
| `dmrg2` | two-site | `fit_adaptive_sweeps` (default two) | one-site FIT |
| `dmrg3` | three-site | `fit_adaptive_sweeps` (default two) | one two-site transition sweep, then one-site FIT |

The aliases normalize the backend to `opt.mode == "dmrg"` while retaining the
requested schedule in `opt._dmrg_mode_alias`, matching `MpsOptimizer`'s API
shape. Passing `fit_block_size` does not override a named mode; the mode's
block size is authoritative. `fit_single_pair_fast_path=False` is the default,
matching `MpsOptimizer`; `dmrg2` still enables the automatic shortcut for an
adjacent two-site window, while setting the option to `True` enables it for
every DMRG schedule. The generic MPO `mode="dmrg"` path supports two- or
three-site FIT with `fit_adaptive_sweeps` as an adaptive block warm-up, handing
the remaining `n_iter` budget to one-site refinement. For a long-range window,
it uses a fixed canonical handoff after the block phase. This is separate from
`MpsOptimizer`, whose `mode="dmrg"` is strictly one-site refinement.
For `MpoOptimizer`, an under-capacity `dmrg1` window spanning at least three sites
requires `n_iter >= 3` so its two growth sweeps have room for one-site
refinement. An active bond above `chi` triggers two-site updates even if the
one-site phase has already latched.

DMRG windows default to a disposable `"guess-src"` FIT warm start. For dense
MPOs, `fit_init_strategy="direct"` uses the
current MPO, `"guess-src"` (also written `"guess_src"`) uses Quimb's seeded
source compressor, `"guess-<method>"` accepts any of the MPO compressor names,
and `"random"` / `"random_expand"` provide deterministic dense random starts.
The exact FIT target is always built separately from the unmodified current
MPO. `fit_init_seed` controls the guess seed and `fit_init_rand_strength`
controls the explicit random strategies. `fit_mpo_guess=False` remains a
compatibility switch that disables the source guess for named
`dmrg1`/`dmrg2`/`dmrg3` schedules; use the explicit random or direct strategy
when that legacy switch is disabled.

SRC warm starts on Torch require a Quimb build with backend-native random
compression, such as Quimb 1.16. An older build reports the missing capability.
The replay order is controlled by `fit_mpo_guess_order`, which defaults to
`"lower_upper"` (bra then ket); `"upper_lower"` (ket then bra) is also
available. In this API the lower MPO layer is bra and the upper layer is ket.
For native Symmray and fermionic MPOs, `"guess-src"` compresses a separate
copy of the exact target inside the active interval using Symmray's seeded
randomized sector SVD. The same policy applies to gate batches and compatible
two-site channel targets. Positive cumulative-error cutoffs use full native
sector spectra and record `fallback_reason="cumulative_cutoff"`. Relative
and absolute cutoffs use randomized splits. Both paths preserve the sector
representation and the underlying array backend.

The selected and requested initialization policies, compressor name, and
randomization details are available in `get_fit_diagnostics()` and
`get_fit_history()` under `fit_init_strategy`, `guess_method`,
`random_initialization`, and the compatibility field `mpo_fit_guess_used`.

As with MPS DMRG, `n_iter` counts FIT sweeps. `mode="direct"` applies each gate
with one direct MPO compression step and does not perform variational sweeps;
the two modes therefore have different one-iteration behavior for a
non-local gate even when they use the same `chi` and SVD cutoff.

## Norm and run diagnostics

Every compressed multi-site segment records an automatic norm-survival event. The
event compares the observed canonical-center norm after compression with the
expected norm of the uncompressed gate target. For a provably unitary default
`U O U†` gate, the expected value is read from the live canonical center, so no
extra target contraction is needed. Explicit ket/bra pairs and non-unitary
gates use a disposable exact target, keeping physical norm changes separate
from truncation loss. The unitarity check allows for roundoff in the
stored gate precision. Layered targets with multiple tensors on a site
use a full norm contraction because a single canonical center need
not exist.

Native Symmray SVD replay routes distant two-site gates through every
intervening bond before the compression sweep. The ket and bra updates
preserve the open chain even when the endpoints arrive in reverse order.
This can increase the intermediate rank above `chi`.

```python
diagnostics = opt.norm_diagnostics()
events = opt.get_norm_events()

print(diagnostics["fidelity"])
print(diagnostics["infidelity"])
```

`diagnostics["cumulative_fidelity"]` is the stable cumulative product of the
per-event `local_fidelity` values, evaluated in log space. The matching
`cumulative_infidelity` uses `expm1` for small losses. These are compression
fidelities measured from retained norms, not target-state overlaps. The live
represented MPO norm is reported separately as `norm`/`state_norm`, while
`cumulative_norm` is only the square-root retained-compression proxy. The
progress bar's `~F` field uses the cumulative compression fidelity.
`get_fidelities()` remains the legacy normalized-MPO-norm history and is not
the compression ledger. Norms are reported at their physical scale: for an
identity MPO on `L` qubits, `norm_sq`/`state_norm_sq` are `2**L` and
`norm`/`state_norm` are `sqrt(2**L)`. Event fields
`expected_norm_sq`, `observed_norm_sq`, and `target_norm_sq` expose the same
unscaled squared norms; their ratios, rather than unit-normalized values, form
the local and cumulative fidelity metrics. Every compressed multi-site
`mode="direct"` event contributes an event with the same local-fidelity fields.
The event also retains the scaled norm measurements as
`*_norm_mantissa`/`*_norm_exponent`; local ratios are formed from those pairs in
log space before any display-scale reconstruction.

If lower-level code accesses `opt.p` and moves its canonical centre directly,
call `opt.sync_canonicalization()` before resuming replay so `opt.info_c` is
rebased to the live MPO. With no compression events yet, the cumulative
fidelity fields are `None`; they are not a claim that a compression has been
measured.

Replay defaults match MPS: `n_iter=8`, dtype-aware `cutoff="auto"`,
`cutoff_mode="auto"`, `fit_min_iter=2`, `fit_rtol="auto"`, and
`fit_patience=2`. Set `fit_rtol=None` for a fixed sweep budget. Auto cutoff
mode selects `rsum1` for the dense Quimb `dm` compressor, `rsum2` for
ordinary SVD-based routes, and `rel` for DMT. MPO rank ceilings count both physical legs: a qubit
operator site has effective dimension four, so a four-site MPO has ceilings
`(4, 16, 4)` before applying `chi` and exterior-window rank limits.

`finite_check=False` keeps optional tensor scans and norm-overshoot checks
off. Enable `finite_check=True` (or supply a validation callback) to check
all replay modes, including empty runs; this emits one diagnostic-cost warning
per run. `fit_finite_check` remains a compatibility alias. Supplying
conflicting values raises an error. Channel trace diagnostics remain separate.

DMRG FIT controls are exposed directly through `run`: `fit_min_iter`,
`fit_rtol`, `fit_patience`, `finite_check`, `timing`,
`timing_sync_device`, and `fit_collect_split_diagnostics`. Timing is opt-in;
`timing=False` does not read the profiling clock or construct a device
synchronizer. With `timing=True`, `get_run_timing()` follows the MPS schema
with `stages`, per-sweep `fit_steps`, aggregate `fit_totals`, backend metadata,
and the latest `fit_diagnostics` record. The compact legacy `fit_calls` and
`fallback` fields remain available. The latest local FIT record is available
from `get_fit_diagnostics()`, and the complete replay history from
`get_fit_history()`.

`atomic=True` restores the optimizer state when replay fails. Set
`fit_fallback="svd"` or `fit_fallback="direct"` (`"mpo"` is an alias) to restore the pre-run state and
replay the complete stream through a direct backend if DMRG FIT raises. The
fallback is automatically routed through the native block-aware SVD path for
Symmray MPOs. With `inplace=True`, the optimizer state is restored, but an
external reference to the original MPO may already have observed in-place
updates.

`transactional_steps=True` adds a smaller rollback boundary around every DMRG
gate or batch. Thus `atomic=False` can retain completed earlier updates while
restoring only the failed local FIT trial. A configured `fit_fallback` is also
attempted at that local boundary; `get_fit_history()` records the failed FIT
and `channel_diagnostics()` reports each fallback. This is the useful setting
for long streams where one ill-conditioned window should not discard the
whole replay.

For dense MPOs, `fit_target_strategy="auto"` uses a lazy layered target: gate
layers are split onto their physical endpoints and FIT contracts the resulting
network without repeatedly forming a chi-capped intermediate MPO. Set
`fit_target_strategy="mpo"` to materialize the disposable target back to one
MPO tensor per site, or use `"layered"` explicitly. Native Symmray MPOs use
the block-aware `"mpo"` representation; requesting `"layered"` for native
data raises rather than dropping symmetry metadata. `target_cutoff` affects
only disposable target construction, while the output `cutoff` remains the
compression policy.

Gate streams are compiled once at construction and queue updates. The
immutable plan is inspectable with `opt.compile_gate_stream()` and includes
event type, arity, support span, and prepared-payload cache size. Prepared
dense gate pairs are cached by stream source identity and can be released with
`opt.clear_gate_cache()`; state-dependent native gate adaptation remains
uncached so charge and layout metadata are always taken from the live MPO.

Long-range streams can install a physical order before replay:

```python
opt = pepsy.MpoOptimizer(mpo, gates, chi=32, mode="dmrg")
plan = opt.gate_stream_layout(L=mpo.L, order="quality")
opt.apply_layout(plan, cutoff=1e-12)
out = opt.run(progbar=False)
```

`apply_layout` performs the required logical SWAP conjugations, records their
norm survival, and remaps later gate supports through `site_map`. Reordering
an already entangled MPO is rejected unless
`allow_lossy_reorder=True`, because the layout installation itself may need
compression. The layout is persistent for that optimizer; construct a fresh
optimizer to compare another order.

## Deterministic operator channels

`MpoChannelEvent` provides the operator-channel API for MPO replay. It applies

\[
  O \mapsto \sum_a w_a K_a O K_a^\dagger
\]

as one deterministic event. Build it from the shared noise channel objects or
directly from Kraus matrices:

```python
channel = pepsy.TrajectoryChannel.amplitude_damping(0.25)
event = pepsy.MpoOptimizer.channel_event(channel, where=0)

opt = pepsy.MpoOptimizer(mpo, gates=[event], chi=32, mode="dmrg2")
out = opt.run(progbar=False)
```

Pass a density MPO as `mpo` to evolve a mixed state. Channel events can be
interleaved with unitary gates in the same queue. `direct` compresses the
complete Kraus sum. For dense MPOs, the DMRG modes fit a two-site channel
as an exact layer on the ket and bra legs of the source MPO. The default
`fit_init_strategy="guess-src"` compresses a disposable copy of that layer
and source within the active window, using the existing exterior bonds.
FIT then uses the untouched target and splits the updated blocks at the
requested bond cap. One-site events use direct compression.

The queue also accepts the [MPS named gate syntax](mps.md)
and named local noise such as `depolarize1`, `depolarize2`, Pauli errors,
and `amplitude_damping`. Named gates apply the corresponding physical
unitary by conjugation. Named noise applies its entire channel. For Torch
circuits with complex rotations, initialize the MPO in a complex dtype.

```python
gates = [("rx", 0.13, 0), ("rzz", 0.27, 0, 1), ("depolarize2", 0.01, 0, 1)]
rho_t = pepsy.MpoOptimizer(rho0_mpo, gates, chi=32, mode="dmrg2").run()
```

See the [4×4 noisy TFIM example](../../../examples/noisy_mpo_tfim.py) for
a circuit-level comparison with exact Pauli-basis observables.

`semantics="sum"` is the only executable MPO meaning. Passing
`semantics="sample"` raises a clear error: sampled branches are an MPS
trajectory operation and require branch probabilities, branch normalization,
and per-trajectory state. The MPO path never silently selects one Kraus
branch. `MpoChannelEvent.from_channel` uses unit weights for a state-dependent
Kraus channel and declared mixture probabilities for a classical mixture.

Channel trace preservation is deliberately separate from Hilbert-Schmidt norm
survival. `opt.get_norm_events()` and `opt.norm_diagnostics()` report
compression retention, while `opt.get_trace_events()` and
`opt.channel_diagnostics()` report the completeness residual
\(\|\sum_a w_a K_a^\dagger K_a-I\|\), input/target/retained traces, and any
trace change caused by output compression. A non-trace-preserving operator
therefore remains physically visible instead of being misreported as
compression infidelity.

`ham_tn.build_mpo(..., fermionic=True)` is also routed to the native
`Fermion.build_mpo(...)` entry point. `Fermion.to_mpo(...)` remains a
compatibility alias. Use `to_backend=...` on the model-facing builder when
the stored blocks must be moved to Torch or another supported backend.

Native MPO assembly/replay is also measurable with a native fermionic MPS.
`MpsEnergyOptimizer` applies the native MPO sitewise as a factorized graded
MPO-MPS network, preserving Symmray ordering while retaining MPO bond scaling.
Repeated evaluations reuse the optimizer's contraction paths. Optional
controlled truncation is available through
``native_mpo_compression={"max_bond": ..., "cutoff": ..., "method": "svd"}``;
the default remains exact and uncompressed.

To compress an existing MPO without replaying gates, use
`MpoOptimizer(mpo, gates=[], chi=...).compress()`. Symmray may retain a small
sector-multiplicity overshoot above the requested numeric bond cap.

## Tensor-network error mitigation

`MpoErrorMit` uses the same named gate and noise stream as
`MpsOptimizer` trajectory replay. It collects randomized product-basis
shots and builds the mitigation map from the same noise model.

```python
import quimb.tensor as qtn
from pepsy.optimizers import MpoErrorMit, PauliShots

stream = [
    ("ry", 0.67, 0), ("rx", 0.25, 1), ("depolarize1", 0.11, 0),
    ("ry", 0.54, 1), ("rzz", 0.73, 0, 1), ("depolarize2", 0.14, 0, 1),
]
mit = MpoErrorMit(stream, chi=16, mode="dmrg2")
shots = mit.collect_shots(
    qtn.MPS_computational_state("00"), 8192,
    strategy="auto", mps_mode="direct", seed=7,
)
mpo = mit.build_mpo()
estimate = mit.estimate(["ZI", "ZZ", "YZ"], shots)
print(estimate["ZZ"].mitigated, estimate["ZZ"].mitigated_stderr)
```

The build starts with the identity map in the orthonormal Pauli basis,
with four input and output components per site. Each update compresses
the joint target.

$$
\mathcal M_\ell = \operatorname{compress}_\chi
\bigl(\mathcal U_\ell \mathcal M_{\ell-1}\mathcal U_\ell^{-1}\mathcal N_\ell^{-1}\bigr)
$$

The flat stream closes a layer after consecutive noise events and before
the next gate. Pass `layers=[(gates, noise), ...]` to set compression
boundaries directly. Pass `n_qubits` to include idle qubits beyond those
in the stream. Explicit `float32` and `complex64` gate matrices use a
single-precision unitarity tolerance. Channels must have invertible local
PTMs. Named Pauli, depolarizing, amplitude-damping and custom one- or
two-qubit `TrajectoryEvent` channels are supported subject to this rule.
[Middle-out algorithm and Pauli readout](https://arxiv.org/html/2307.11740)

`mode` selects MPO compression independently of `mps_mode`, which selects
trajectory replay. The mitigation side supports `direct`/`svd`,
`dmrg`/`dmrg2`/`dmrg3` with SRC guesses, and installed Quimb MPO
compressors such as `dm`, `src`, and `zipup`. Use `chi=None` for small
untruncated references. Shot collection takes `strategy="auto"`,
`"coalesced"`, or `"independent"`, a separate `mps_chi`, and optional
`mps_run_kwargs`. Trajectories and readouts follow the dense NumPy or
Torch arrays of the initial MPS. The exact trajectory modes sample their
dense vectors directly. Auto and independent replay bound the number of
retained trajectories with `batch_size`.

Local PTMs are assembled in NumPy. Pass `to_backend=backend_torch("cuda",
torch.float64)` from `pepsy.backends` to build and score the mitigation
MPO on CUDA. Use a Torch CUDA MPS to collect shots on the same device.
`PauliShots` and the final estimates are returned on the host. DMRG modes use
SRC warm starts and require a Quimb build with backend-native SRC for CUDA.

For external readouts, construct
`PauliShots(bases=["XZ", "YZ"], bits=["01", "00"], counts=[9, 7])`.
Use logical qubit order and supply `basis_probs` for nonuniform X/Y/Z
selection. The standard errors assume independent draws from this
product-basis design. `estimate` caches the map on its first use, and
`build_mpo` returns a copy of the same map. Reuse the instance for other
shot batches and Pauli strings. A new bond cap, circuit, or noise model
uses a new instance. Shot standard errors quantify sampling uncertainty.
Compare bond caps on the same shots to assess compression bias.

## Parameterized higher-order MPO construction

`MPOBasis` is the reusable API for a Hamiltonian whose couplings change during
an optimization:

```python
basis = MPOBasis.from_pauli_terms(
    L,
    [((i, i + 1), "ZZ", MPOParameter("J")) for i in range(L - 1)]
    + [((i,), "X", MPOParameter("hx")) for i in range(L)],
)
U = basis.exp(
    -1j * dt,
    {"J": J, "hx": hx},
    order=2,
    mode="exact",
)
# Fast analytical approximation: Algorithms 1, 2, and 4.
U_fast = basis.exp(
    -1j * dt,
    {"J": J, "hx": hx},
    order=2,
    mode="folded",
)
```

`mode="base"` applies Algorithms 1--2. `mode="exact"` applies Algorithms 1--3,
where Algorithm 3 adds selected order-`N + 1` terms without increasing the
analytical history bond dimension. `mode="folded"` applies Algorithms 1, 2,
and 4 without the selected next-order replay. `mode="hybrid"` additionally
enables Algorithm 4 after the exact extension. `mode="auto"` selects `exact`
through order 2 and `folded` above order 2. The historical spellings
`algorithm4`, `optimal`, and `approximate` remain accepted as aliases. These modes, together
with `order`, `max_bond`, `on_exceed`, `cache_history`, and `history_storage`,
are shared by `basis.exp()` and `basis.compile_exp()`. The names
`basis.time_evolution()` and `basis.evolution_mpo()` remain compatibility
aliases. `MPOProductTerm` also accepts arbitrary
one-dimensional supports, for example `(0, 1, 3)` with operators `"XYZ"`.

The first build compiles the first-degree MPO topology and symbolic history
plans. Later calls reuse level indices, reachability information, local
gather/index metadata, and merge/insertion plans; local tensors are rebuilt
from the supplied numerical parameters. This separation keeps Torch and JAX
autodiff graphs correct. The plan state is visible through
`basis.cache_info["history"]`, including `compression_plan_orders`,
`tensor_plan_orders`, `extension_plan_orders`, and `extension_plan_batches`.
`cache_history=False` avoids retaining a new raw
history topology for one-off large builds; the streaming compatibility mode
also keeps that topology ephemeral during generation before assembling the
current MPO needed by Algorithms 1--3. Use `basis.clear_history_cache()` to
release cached history orders while retaining the compiled coefficient basis.

For compiled numerical kernels, `MPOBasis.exp_arrays()` returns backend-native
tensor tuples without crossing the Quimb wrapper boundary. Use
`MPOBasis.exp_batch()` for coefficient arrays with shape
`(batch, number_of_terms)`; current JAX and Torch backends use native `vmap`
when available and retain an autodiff-safe fallback loop otherwise. These
interfaces share structural caches but never cache parameter-dependent tensor
values.
