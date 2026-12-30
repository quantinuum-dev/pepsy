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
- [`mode="protected-svd"`](#protected-svd) uses SU or belief propagation
  weights and protects a pair or trace in a frozen product environment.
  This experimental mode also accepts a native real `PauliPEPO`.

`chi` caps bonds being updated, not unrelated pre-existing bonds. `cutoff`
and `cutoff_mode` default to the existing dtype-aware `"auto"` policy.
`get_step_records()` exposes full-update, DMT or protected split records for the latest run.
The local SVD and simple-update modes currently return an empty list. Boundary
caches are reused by the underlying full-update solver within a run, not across
separate runs.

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
)
evolved = opt.run()
physical = evolved.to_pepo()
reports = opt.get_step_records()
```

### Storage and weighting

Open qubit lattices with one dense NumPy tensor per site are supported.
`PauliPEPO(network)` copies a Quimb PEPS of real `float64` coefficients
with physical dimension four and local basis $(I,X,Y,Z)/\sqrt{2}$.
`network` is accessible as `pauli.network`. `to_pepo()` reconstructs
ordinary `complex128` tensors. `from_pepo()` checks local reality in the
supplied virtual gauge. A globally Hermitian operator can have complex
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

Gates act by similarity transformation of their conjugation maps with
one $S$ per site. The computational route uses the same weight in matrix
units. Smaller values favor short strings and amplify errors when removing
the weights. Inputs, outputs and protected coefficients are **unweighted**.

### Environments and constraints

- `environment="su"` (default) starts with unit exterior gauges. Updated
  bonds carry half the singular spectrum on each endpoint. The extra
  square roots on exterior legs complete the simple-update metric.
- `environment="bp"` whitens each exterior leg with the square root of its
  incoming double-layer norm message. Eigenvalues below $10^{-12}$ times
  the largest are floored for invertibility. This gives an approximate
  local canonical gauge on a lattice with loops.
- Both routes run single-layer trace BP before each two-site gate. Norm
  and trace messages are warm-started within a run and rebuilt on replay.
  `bp_iterations` (default 3) bounds each solve. `bp_damping` (default 0)
  retains a fraction of the old message. Finite unconverged messages can
  be used. Check `trace_converged`, `trace_residual` and the corresponding
  `norm_` fields for BP against `bp_tol` (default $10^{-8}$).

QR reduces the dressed pair to a post-gate matrix $M$. Contract the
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

Targets fitting the cap are kept to numerical rank. Otherwise `cutoff`
and `cutoff_mode` apply to the free residual in local weighted units
(automatic defaults $10^{-12}$ and `"rel"`). An insufficient protected
rank budget or unresolved trace raises. Each two-site record includes
`target_rank`, `kept_rank`, `weighted_pair_error`, `border_residual`,
`protected_residual` and `trace_error`. The last three check the selected
constraints in the frozen environment to relative tolerance $10^{-9}$.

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
