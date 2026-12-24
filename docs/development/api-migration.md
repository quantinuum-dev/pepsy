# API migration guide

Use the owning namespaces and canonical imports below. This does not imply
that every optimizer mode, default, or supported Python version is unchanged.

## Unreleased NetKet spin boundary default

The spin amplitude factories and Ising and Heisenberg builders interpret
`chi` alone as a request for boundary MPS. Previously the default exact
contraction ignored that cap. Pass `contraction="exact"` to keep exact
references. On eligible dense JIT layouts, boundary compression now uses
[`dm-jacobi`](../api/vmc.md#configuration-dependent-density-matrix-compression).
Set `contraction_opts={"method": "mps"}` to reproduce the earlier Quimb
boundary method. Check amplitudes and derivatives before comparing trajectories.

## Unreleased DMT interval default

`MpoOptimizer.run` in DMT mode now defaults to `dmt_update="interval"`.
Supported distant diagonal gates use a joint ket/bra transfer even when
they open a queue. For the previous SWAP schedule, pass
`dmt_update="canonical"`. Recheck unprotected correlations before comparing
finite-bond trajectories across schedules.
[Gate replay and fallback behavior](../api/optimizers/mpo.md#dmt-gate-stream-replay).

## Unreleased DMT error measurements

`MpoOptimizer.apply_mpo_sandwich` now defaults to `measure_errors=False`,
matching ordinary DMT compression, interval updates and replay. Pass
`measure_errors=True` to retain the earlier automatic RDM/global distance
measurements. With measurements disabled, `max_local_rdm_error`,
`rms_local_rdm_error` and `global_hs_error` are `None`; requesting a report
alone does not enable them. `check_regions` controls preservation verification
separately and retains its existing defaults.
[Measurement controls](../api/optimizers/mpo.md#dmt-gate-stream-replay).

## Unreleased connected-region DMT geometry

`square_lattice_dmt_regions` and `MpoOptimizer.dmt_lattice_regions` now select
all connected regions of `region_size=ell` spins, default three. Remove the
former `kind` keyword. `kind="triples"` becomes `region_size=3`; choosing
`region_size=4` protects every connected four-spin shape, including straight,
branched and cyclic shapes. The old plaquette-only and L-shape-only selectors
are removed. Explicit custom `regions` tuples remain supported.

Previously omitted sizes selected plaquettes. The new default changes the
constraints and can change required bond budgets and trajectories. Geometry
caching is automatic and keyed by canonical JSON including ℓ, shape,
boundaries, mapping, layout and enumeration budget. Pass a JSON configuration
as `square_lattice_dmt_regions(**json.loads(config))`.
[Region contract and JSON example](../api/operators/pauli_mpo.md#physical-lattice-regions).

## Unreleased MPO gate convention

`MpoOptimizer` now takes dense gates in Quimb's output/input order.
Replace a previous `U.T` payload with `U` to retain the evolution
`U @ O @ U.conj().T`. For a pair apply the same migration to both
entries, preserving any `None`. For gate tensors exchange the input and
output axis groups while keeping the order of sites within each group.
Symbolic gates and Kraus events retain their existing physical action.
Downstream adapters can detect the new convention by checking
`MpoOptimizer.dense_gate_convention == "output-input"`. Earlier releases
have no convention attribute.

`apply_mpo_sandwich(U)` now applies `U @ rho @ U†`. To retain the earlier
`U† @ rho @ U` action, pass the Quimb MPO
`U.conj().partial_transpose(range(U.L))`.

## Unreleased DmtOptimizer API

Use `DmtOptimizer` from `pepsy.optimizers` for repeated gate-stream fits.
`DensityFit` remains available for stateless usage.

```python
from pepsy.optimizers import DmtOptimizer

opt = DmtOptimizer(psi, gates, chi=chi, mode="gate-exact")
psi, info = opt.run(gate_batch_size=4, return_info=True)
```

Use `opt.run(mpo=W)` for an MPO evolution step or `opt.fit_step(psi, ...)`
for an explicit input. [DmtOptimizer guide](../api/optimizers/dmt.md).

Stateful batched runs start with DMRG replay until the tracked fidelity
product would reach 0.9995. Set `mps_cumulative_fidelity=None` on construction
to start with DMT. The stateless entry point retains its opt-in replay policy.
Pure-MPS RDM fits default to a fixed bond layout and a chain midpoint
center at fit boundaries. Set `center_site` on construction to keep a
different center across stateful runs. The RDM solver defaults to SciPy.
JAX L-BFGS, Torch L-BFGS, and one-site DMRG remain selectable.

`DensityFit.run(psi, gates=gates)` now uses adaptive batching and a shared
MPS reference per batch. Use `gate_batching="whole"` to fit once to a shared
reference or `reference_rdms=False` to keep a single fit with exact circuit
patch targets. Pure-MPS gradient and one-site DMRG fits with a shared
reference default to closed scalar patch contractions. Use `rdm_loss="dense"`
for matrix readouts. [DensityFit gate guide](../api/fitting/local.md#adaptive-gate-batches)

L-BFGS defaults to `n_steps=500`, `ftol=1e-12`, `gtol=1e-9`, and `complex128`
working precision. Set `dtype=None` to infer precision from the inputs.
Keep the same `DensityFit` instance to reuse compatible Torch contraction
programs and JAX compiled solvers across evolution steps.
[DensityFit solver guide](../api/fitting/local.md#scalar-patch-contractions)

## Upgrading from 0.5.0 to 0.6.0

Version 0.6.0 collects the post-0.5.0 changes under the
[pre-1.0 stability policy](../stability.md). Pin numerical controls explicitly
when comparing with earlier runs; changed defaults can change trajectories.

- Review the [MPS replay guide](../api/optimizers/mps.md) and
  [tree replay guide](../api/optimizers/tree_replay.md) for DMRG schedules
  and one-site refinement requirements.
- Review the [PEPS optimizer guide](../api/optimizers/peps.md) for sweep,
  full-update, boundary initialization, and cap-growth defaults.
- Review the [0.6.0 release highlights](../../CHANGELOG.md#060---2026-10-23)
  for sampling defaults, dtype-aware gate cutoffs, compression gradients,
  TDVP additions, and solver fixes. Optional backend and singular-gradient
  limitations remain part of the individual API contracts.

Install the updated checkout using the [installation guide](../installation.md)
so distribution metadata and `pepsy.__version__` match the source version.

## Upgrading from 0.4.1 to 0.5.0

Version 0.5.0 includes incompatible changes under the
[pre-1.0 stability policy](../stability.md). Review these changes before
upgrading an existing environment or reproducing numerical results.

### Environment

Use Python 3.12 or newer. Python 3.10 and 3.11 are no longer supported,
including for optional extras. The direct core requirements are NumPy
`>=1.26`, Quimb `>=1.15`, Cotengra `>=0.8.0`, Autoray `>=0.9`, and
tqdm `>=4.65`. Optional floors also increased, including Torch `>=2.4` and
Symmray `>=0.4.0`.

For NetKet VMC, use the `vmc-netket` extra (or `vmc` for both backends): it
requires NetKet `>=3.22`, JAX `>=0.7,<0.11.1`, Flax `>=0.10.6`, and Optax
`>=0.2.2`. The JAX upper bound addresses a demonstrated upstream import
failure. Regenerate environment locks against the selected extras instead of
reusing a Python 3.10/3.11 lock. See [installation](../installation.md) and
the [dependency audit](notes/dependency_minimums_2026_09.md) for all optional
floors and the limits of minimum-version testing.

### Replay modes and diagnostics

| Existing usage or assumption | Migration |
| --- | --- |
| `MpsOptimizer(state, gates, chi=64)` implicitly selects DMRG | It now selects `direct`; pass `mode="dmrg"` or a named DMRG schedule for variational replay. |
| MPS `mode="su"` | Removed; use `pepsy.operators.gate_simple` or the dedicated PEPS simple-update API. |
| MPS `routing="perm"`, `perm-dmrg2`, `dmrg2-perm`, or similar combinations | Removed; use standalone `mode="perm"` for lazy swap-and-split SVD, or an explicit solver with a static layout. These are different algorithms. |
| `mode="mix"` with custom FIT block sizes or initialization | Mix fixes one-site FIT and `guess-direct`; use ordinary DMRG to configure another policy. |
| Runtime finite scans or MPI timing/rank summaries are implicit | Request `finite_check=True` or `collect_diagnostics=True` explicitly where needed. |
| A fixed seed reproduces earlier finite-rank tree results | Tree SRC environments, path routing, and FIT traversal changed; compare observables and truncation error, and record the selected algorithm and traversal. |

For example, explicitly retain the variational replay choice:

```python
from pepsy.optimizers import MpsOptimizer

opt = MpsOptimizer(state, gates, chi=64, mode="dmrg")
opt.run(n_iter=8, fit_rtol="auto")
```

This selects DMRG; it does not promise the exact numerical trajectory of an
older default schedule. Current MPS FIT uses an eight-sweep default budget,
larger-block warm-up, and one-site refinement; `dmrg3` includes a two-site
transition. Tree optimizers use `fit_traversal="auto"` for path-versus-branch
selection. Set convergence, initialization, sweep, and traversal controls
explicitly when comparing algorithms. See [MPS](../api/optimizers/mps.md),
[MPO](../api/optimizers/mpo.md), [tree](../api/optimizers/tree.md), and
[TreePEPS](../api/optimizers/tree_peps.md) for their distinct schedules.

MPS permutation replay keeps the physical reordering. Read `opt.logical_order`
or `opt.qubits`, and call `opt.restore_qubit_order()` before treating `opt.p`
as an MPS in conventional logical order. A persistent layout cannot be
combined with `mode="perm"`.

### Hamiltonian construction and tree state contracts

The four `ham_tn.to_*` operator builders now default to `compress="term"`,
which compresses after each added term. To request workload-selected
construction, pass `compress="auto"`; to force shared state diagrams, use
`compress="automaton"`. Pass `compress=False` to disable numerical
compression. Explicit `max_bond=None` or `False` also disables it; an omitted
cap inherits the builder setting. Specify the construction strategy, bond cap,
and cutoff when reproducing older operator approximations. See
[Hamiltonian builders](../api/operators/hamiltonians.md).

`TreePeps` now permits four virtual bonds per site (rank five including the
physical leg), including the central backbone of `span-middle`. Update code
that assumed a hard three-virtual-bond limit. Non-branching geometries must
request `topology="path"`. Tree compression defaults to live-rank scheduling;
`order="depth"` requests the farthest-first schedule. Native Symmray SVD may
retain a degenerate boundary beyond a requested cap, as documented in the
tree API; a bond cap alone is not a proof of exact output rank.

Dense tree SRC/SDC use directed environments on the original layered target.
Native symmetry tensors reject these routes; use a supported direct, zipup,
or FIT route as appropriate. Odd-parity native TreeFIT projections remain
unsupported and raise explicitly. These backend restrictions should not be
worked around by silently converting fermionic tensors to dense arrays.

For `TreeSampler`, `backend="auto"` retains the dense compatibility path for
Symmray input; request `backend="symmray"` or `"native"` for block-sparse
sampling. See [tree sampling](../api/sampling/tree.md).

## Removed duplicate imports

The backend configuration and linalg helpers now live only in
`pepsy.backends`. The duplicate `pepsy.tensors.*` and
`pepsy.tensors.core.*` imports were removed. Import them from `pepsy.backends`.

The unused aliases `pepsy.experimental.mera`,
`pepsy.optimizers.QMeraParametricEnergyOptimizer`,
`pepsy.sampling.MpsStabSampler`,
`pepsy.optimizers.stabilizer_tn.StabilizerMps`,
`pepsy.tensors.SpinfulFermionHubbard`, and `pepsy.tensors.hrps_to_ttn` were
removed. Use `pepsy.experimental.qmera`,
`pepsy.optimizers.QMeraEnergyOptimizer`,
`pepsy.sampling.StabilizerMpsSampler`,
`pepsy.optimizers.stabilizer_tn.StabilizerMpsSimulator`,
`pepsy.tensors.SpinfulFermion`, and `pepsy.tensors.hrs_to_ttn`, respectively.

## Deprecated aliases

| Deprecated import | Canonical import |
| --- | --- |
| `pepsy.tensors.build_contraction` | `pepsy.tensors.build_optimizer` |
| `pepsy.tensors.hrps_to_mps` | `pepsy.tensors.hrs_to_mps` |
| `pepsy.tensors.hrps_to_peps` | `pepsy.tensors.hrs_to_peps` |
| `pepsy.boundary.normalize` | `pepsy.boundary.peps_normalize` |
| `pepsy.boundary.infidelity` | `pepsy.boundary.peps_infidelity` |
| `pepsy.optimizers.MpsStabOptimizer` | `pepsy.optimizers.StabilizerMpsSimulator` |
| `pepsy.optimizers.TreeStabOptimizer` | `pepsy.optimizers.StabilizerTreeSimulator` |
| `pepsy.optimizers.mera` | `pepsy.optimizers.qmera` |
| `ham_tn.build_mpo(...)` | `ham_tn.to_mpo(...)` |
| `ham_tn.build_pepo(...)` | `ham_tn.to_pepo(...)` |

These aliases emit `DeprecationWarning` when resolved. Applications can make
the transition visible in CI with:

```bash
python -W error::DeprecationWarning -m pytest
```

## Removal policy

The removed imports above are breaking changes and are recorded here for
migration. The remaining aliases in the table still warn and are retained for
the 0.x compatibility window. The root-level facade manifest is maintained in
[`api-manifest.txt`](api-manifest.txt); add root exports only when a concrete
consumer needs them.

## Tree operator conversion

The canonical model-facing conversion methods are `ham_tn.to_mpo(...)`,
`ham_tn.to_pepo(...)`, `ham_tn.to_tree_mpo(...)`, and
`ham_tn.to_tree_pepo(...)`. The first two return Quimb chain/lattice operator
networks; the latter two factor directly over a supplied `TreePlan` or
`TreePepsPlan` without creating a chain MPO. `to_treempo` and
`to_treepepsmpo` are short compatibility aliases for the native tree methods.

`ham_tn.build_mpo(...)` and `ham_tn.build_pepo(...)` remain available as
deprecated wrappers and emit `DeprecationWarning`. The lower-level native
routes `TreePlan.build_tree_operator(...)` and
`Fermion.build_tree_operator(...)` remain available when a model object is
already in hand.
