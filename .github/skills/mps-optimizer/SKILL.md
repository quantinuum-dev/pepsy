---
name: mps-optimizer
description: 'Run, review, debug, or extend pepsy.MpsOptimizer for MPS gate-stream replay, MPO/SVD/DMRG/swap compression, persistent graph layouts, canonical-center diagnostics, normalization, control events, and exact-mode transitions.'
---

# MPS Optimizer in pepsy

Use this skill for `pepsy.MpsOptimizer` and its implementation in
`src/pepsy/optimizers/mps/optimizer.py`. Read the public API documentation at
[`docs/api/optimizers/mps.md`](../../../docs/api/optimizers/mps.md) and the closest
tests before editing.

`mps/_streams.py` owns stream snapshots, symbolic gate resolution, and queue
normalization. `mps/compression.py` owns stateless Quimb compression adapters,
method option groups, and disposable `guess`/`svd_guess` helpers. Replay, FIT
targets, rollback, and canonical-state bookkeeping remain on
`MpsOptimizer`; old helper imports from `optimizer.py` remain compatible.
`mps/_layout_execution.py` owns layout installation, mapping, reordering,
schedule installation, and logical readout. It receives the live optimizer
explicitly and calls its hooks; preserve subclass dispatch through `self`.
Keep public signatures/docstrings on `MpsOptimizer` and keep geometry search
in `mps/layout.py`. Do not introduce a second copy of layout or canonical state.
`mps/_controls.py` owns measurement/reset/cap/conditional execution;
`mps/_norm.py` owns local normalization, represented scale, and norm diagnostics.
These helpers likewise receive the live optimizer and dispatch through its
hooks. The empty `normalization.py` import path remains dependency-free.
`mps/_star.py` applies only to [blocked Ising stars](../../../docs/api/optimizers/blocked_mps.md).
Its hard global parity cap and optional target overlaps are scoped to
simulator replay. Preserve the general Symmray multiplet policy.
For `mps/_star_batch.py`, group equal shapes within each sweep only.
Each optimizer must resume with its own sectors, rank budget and norm.

## Decision guide

Make decisions in this order; each choice owns a different invariant:

1. **State contract.** Use `exact` for a dense reference or cyclic input, and
   a canonical open-boundary MPS mode for local norms, controls, and DMRG. Do
   not make a cyclic MPS look canonical by scanning it—the missing loop
   environment makes a one-center
   norm invalid.
2. **Compression route.** `direct` is the constructor default and preferred
   public name for Quimb direct compression. `mpo` is a silent compatibility
   alias, not a separate algorithm. Use `dmrg2` for explicit variational
   replay, `dmrg` (also `fit`) for one-site FIT from the initialized
   guess by default, and `dmrg3` when a three-site warm-up is useful. Use
   `quimb-<method>` (or its bare method alias) when benchmarking a specific
   Quimb compressor, `svd` for a transparent local split reference, and
   `swap`/`perm` when endpoint movement is the intended representation.
3. **Target versus guess.** `fit_target_strategy` decides how the exact
   operator-applied target is represented (`layered` dense factors versus
   materialized/native MPS). `fit_init_strategy` decides only the disposable
   starting point for FIT (`direct`, random expansion, or `guess-*`). Never
   replace the exact target with the guess, and do not disable an explicit
   `guess-*` merely because the active bonds already reached `chi`.
4. **Cutoff and seed.** `target_cutoff` controls optional target
   materialization, while `cutoff` controls output compression. SRC/SRCMPS
   choose rank through `max_bond` and ignore singular-value cutoff. Forward an
   explicit `compression_seed`/`fit_init_seed` only to the randomized policy;
   never leak it into a contraction-option dictionary.
5. **Control boundaries.** Flush the preceding gate segment before
   `measure`, `reset`, `measure_reset`, `cap`, or feed-forward dispatch. A
   measurement probability belongs to the pre-collapse physical state; a
   post-collapse norm is a separate compression/branch diagnostic. Preserve
   logical site labels in records even when a persistent layout executes on
   physical positions.

When reviewing a change, ask which decision above it changes. If it changes
more than one, keep the conversion or bookkeeping boundary explicit rather
than hiding policy in a mode-specific helper.

## Execution modes

- `fit` / `dmrg` / `dmrg2` / `dmrg3`: local variational compression;
  `dmrg1` is removed. `dmrg` fixes one-site FIT; reject larger block overrides.
  `dmrg2` uses its required two-site warm-up (two
  sweeps by default) followed by one-site refinement, and `dmrg3` uses the
  same fixed warm-up policy with three-site updates, then one two-site
  transition sweep before one-site refinement. `dmrg`/`fit` performs fixed-rank one-site FIT without block SVD updates;
  target preparation and guess construction may still use SVD. Select `dmrg2`
  or `dmrg3` for multi-site updates. One-site FIT accepts any positive `n_iter`.
  Its default `fit_patience=2` is a two-sample same-phase norm window,
  i.e. one stable comparison. Adjacent two-site windows inherit `n_iter` when
  `fit_single_pair_n_iter` is omitted or None; a positive cap selects
  `min(n_iter, fit_single_pair_n_iter)`. Every DMRG mode, including `dmrg2`,
  honors that budget and its convergence controls by default.
  `fit_single_pair_fast_path=True` explicitly requests one exact two-site
  update when a two-site FIT block is selected, without warm-up repetition
  or one-site refinement, before advancing
  to the next gate. Compose with
  [`tensor-fitting`](../tensor-fitting/SKILL.md) for FIT kernel, target, rank
  growth, symmetry, stability, or profiling changes.
- `direct` (default), or another bare/`quimb-<method>` name: native Quimb
  non-local gate/sub-MPO replay with the selected compression method.
  `direct`, `quimb`, and legacy `mpo` normalize to `quimb-direct` internally.
  Keep `mpo-<method>` compatibility, but use algorithm names in new examples.
  Supported methods include `direct`, `dm`, `zipup`, the zipup/SDC/SRC/SRCMPS
  oversampling variants, `fit`, `fit-zipup`, `fit-projector`, and
  `fit-oversample`.
- `svd`: local SVD compression; `swap`: swap-and-split with swap-back.
- `perm`: one Quimb-style swap-and-split path with lazy logical-to-physical
  tracking. It calls the in-place `gate_with_auto_swap_(..., swap_back=False)`
  surface (or the native Symmray equivalent), so routing and the final local
  SVD are one compressed update. It is not a routing modifier: do not add a
  `routing=` keyword or revive `perm-*` / `*-perm` compositions.
- `mix`: phase-independent transactional one-site FIT. Every eligible
  multi-site gate builds a disposable chi-capped `guess-direct` state while
  retaining a separate exact target; this is the same during rank growth and
  after reaching `chi`. One-site gates remain exact/direct, and failed FIT
  transactions restore the committed state before direct/MPO fallback.
  `fit_block_size` is fixed at `1` and `fit_init_strategy` at `guess-direct`;
  use `dmrg` for other initialization policies and `dmrg2`/`dmrg3` for block updates.
- `exact`: fully contracted TensorNetwork replay, without MPS canonical metadata.
  Exact replay preserves operator scale directly; `non_unitary=True` is only
  needed for compressed MPS scale bookkeeping and is accepted in exact
  trajectory paths for compatibility. Automatic normalization remains an MPS
  canonicalization feature.
- `exact-batch`: opt-in fully contracted replay; `batch-exact` normalizes to
  this same mode at construction and `set_mode`. It fuses bounded one-/two-site
  gates, compact diagonal blocks, repeated-support Z/ZZ diagonal runs with
  one or two value pairs after compaction, and consecutive parity-preserving
  gates on one pair where the array backend supports them. A mixed Z/ZZ run
  must group two-class masks by class even if the gates interleave. Two-value
  layers and GPU runs with one-qubit factors require enough saved full-state
  passes.
  It retains exact-mode restrictions and falls back to the reference kernel
  for unsupported arrays. See the [exact-batch audit](../../../docs/development/notes/mps_exact_batch.md).
- `exact-charge` / `exact-batch-charge`: deterministic exact replay of native
  Symmray U1, U1U1, or Z2 gates. `_exact_packed.py` fuses physical legs as it
  contracts the input MPS and reopens only the active support. The batched
  mode reuses shared fusion paths across ordered gates and folds obsolete
  branches before the next contraction. Keep the state packed across
  runs and use `p.to_tensor_network(inds)` for local measurements.
  Test nonadjacent and reversed fermionic supports against ordinary native
  exact replay. See the [packed replay API](../../../docs/api/optimizers/mps.md#packed-symmray-exact-replay).

Simple-update evolution is not an `MpsOptimizer` mode. Use the dedicated
`pepsy.gate_simple` or PEPS simple-update APIs when that gauge-based algorithm
is required.

Keep exact replay separate from MPS code and include the charge modes in
shared exact-mode checks. Switching between the charge modes uses the same
packed state. Switching to ordinary exact replay opens its physical indices.
When switching to an MPS mode, rebuild from explicit physical indices on the
same array backend and canonicalize. Keep persistent layouts in MPS replay
modes so the physical/logical mapping remains valid.

## Persistent layouts

For repeated evolution, use:

```python
opt.apply_layout("quality")
opt.run()
opt.run()  # reuses the same physical order
```

`logical_order[position]` is the logical site stored at a physical MPS
position. In `mode="perm"`, `qubits[position]` exposes the same live mapping
using Quimb's permutation-MPS name; both views must remain synchronized after
every successful gate and control-length change. Outside `perm`, `qubits` is
the identity or the same fixed mapping installed by `apply_layout`. Use
`logical_site(position)`, `position(site)`, `remap_sample`, and `to_dense()`
for readout. A persistent layout never swaps the MPS back.

### Permutation API contract

The permutation update has three coupled steps: map logical gate sites to the
current physical positions, let Quimb route and compress with
`swap_back=False`, then publish the new position-to-logical mapping. Publish
the mapping only after the gate succeeds. The right routed endpoint is left
immediately to the right of the left endpoint, matching Quimb's
`CircuitPermMPS` convention. `restore_qubit_order()` may then perform one
explicit reorder and reset both mapping views to identity.

`mode="swap"` uses the same routing/compression kernel with
`swap_back=True`; it does not update a persistent logical layout. Sub-MPO
events remain unsupported in `perm`, because that mode is deliberately the
single gate-with-swap-and-split API rather than a general MPO compressor.

The reorder is free exactly when `p.max_bond() == 1`: rebuild the product MPS
with tensors in the new order and do not call an SVD swap. If the initial MPS
is entangled, raise by default. Only `allow_lossy_reorder=True` may enable the
one-time SVD reorder, and it must use the caller's `cutoff` rather than a
hardcoded exact cutoff. `cap` control events are rejected because they change
the MPS length; measure/reset events keep recording logical labels.

Do not recommend `run(use_layout_finder=True)` for iterated evolution. It is a
deprecated compatibility path that temporarily reorders, runs, and swaps back.

## Canonical-center contract

`optimizer.info_c["cur_orthog"]` is algorithm state, not cosmetic metadata.

Canonical MPS modes require an open-boundary MPS. Reject cyclic states before
constructor, `set_p()`, or mode-switch mutations because a periodic loop has no
exact one-tensor mixed-canonical norm. Exact mode may contract a cyclic input
before rebuilding an open MPS.

- `_current_orthog` may scan only when the state metadata is unknown.
- Pass the tracked range through Quimb `info` arguments and canonicalization.
- Local Pauli expectations should use `local_expectation_canonical` when
  available and move the center from the tracked range to the support.
- Canonical one-site dense Kraus probabilities and Pauli Born weights use
  projected amplitudes, not cancellation-prone reduced-density-matrix Gram
  forms. Multi-Pauli weights collect parity with an untruncated disposable
  Clifford circuit; never form an exponential dense Pauli matrix for dense
  MPS measurements. Native arrays retain their graded contraction route.
- Keep control norms and exponents separate until forming their ratio,
  including raw FIT measurement norms. Display overflow/underflow must not
  corrupt Born weights or compression loss.
- Norm diagnostics should canonicalize to one center and use its tensor norm;
  do not replace this with a global doubled-network contraction.
- Local non-unitary scale control reuses an authoritative singleton center
  inside the active span, collapsing only a genuinely broad center, and adds
  the removed base-10 scale to `p.exponent`.
- Keep `stabilize_unitary=True` and `non_unitary=True` mutually exclusive;
  unitary working-norm restoration must never cancel physical norm change.
- Every rebuilt/replaced live MPS needs its known canonical span recorded.
- `set_p()` starts a new fidelity interval. Manual normalization and layout
  changes preserve cumulative fidelity but must invalidate/rebase raw unitary
  norm scalars; normalization must also restore a valid one-site center at its
  insertion site.
- Temporary target copies (`p.copy()`) must use isolated metadata and must not
  overwrite the live `info_c` dictionary.
- Trusted internal dense branch clones own tensor arrays and preserve existing
  isometries without constructor/canonicalization scans. Shared append-only
  history records must be detached before publishing coalesced leaves.
- Shot replay inherits ordinary numerical controls through one resolver;
  explicit `run_kwargs` overrides win. Never serialize deprecated sentinels.
- Validate run options before installing a transient layout. Every subsequent
  exit must restore the original logical ordering.
- Dense SRC/random FIT guesses own their active data, so rollback may retain
  the untouched original MPS. If the actual guess aliases the live state,
  isolate rollback before FIT; native warm-starts still copy before mutation.
- FIT may consume an optimizer-owned guess/target to remove redundant copies,
  but mixed mode must still isolate the complete trial before mutation.
- Mixed in-place trial copies and commits must preserve each tensor's
  `left_inds` isometry metadata as well as its native array data.
- After FIT, reuse its final center and norm for stabilization and canonical
  metadata instead of scanning or canonicalizing the active interval again.
- Unitary one-site gates preserve the existing center. Do not replace the
  cache with the gate site. MPO/SVD/swap compression should reuse the
  one-site center left by the backend and read that tensor norm directly;
  collapse a span only when the backend genuinely leaves a broad center.
- Single-gate DMRG target norms should use the canonical dense/native local
  expectation before contracting the already-materialized FIT target. Batch
  fallback work belongs in the `infidelity.target_norm` timing stage.
- Preserve unclipped norm-ratio diagnostics. A significant retained-norm
  overshoot is a broken orthogonal-projection invariant and must raise when
  diagnostic validation is enabled with `finite_check=True`.

After a mutation that invalidates canonicality, either canonicalize explicitly
or invalidate the cache before any canonical-only operation. Unitary one-site
gates preserve the isometry structure; non-unitary one-site gates need explicit
recanonicalization.

Do not transfer diagnostic semantics from `MpsOptimizer` to
`StabilizerMpsSimulator`. The stabilizer coefficient-MPS simulator has its own sparse
normalized-unitary norm-loss contract; read
`.github/skills/stabilizer-tensor-networks/SKILL.md` before changing it.

`TrajectoryEvent` Kraus branches are normalized physical-state updates. The
trajectory runner applies the selected branch with `non_unitary=True`, calls
`normalize()`, and clears `p.exponent` so the next gate sees a truly normalized
MPS. This does **not** turn ordinary-MPS `track_infidelity` (a local normalized
overlap diagnostic) into the STN norm-loss proxy: keep the contracts separate.

## Backend rules

Use Quimb and Autoray APIs. Preserve Symmray arrays and route symmetric target
gates through backend-compatible split/auto-swap paths; never force a dense
NumPy identity into a Symmray contraction. Keep optional Symmray coverage
guarded with `pytest.importorskip("symmray")`.

The MPS gate-stream backend boundary is explicit and single-pass:

- `MpsOptimizer` requires user-supplied gates and sub-MPO tensor data to use
  the same array backend and device as the state. Non-NumPy payloads must also
  match the state dtype because their contractions reject mixed dtypes;
  dense NumPy-to-NumPy dtype promotion remains compatible. Backend/device
  mismatches, and incompatible dtypes, raise a location-specific `TypeError`.
- Constructor, `set_gates`, and `add_gates` normalize a stream once, validate
  that normalized queue once, and install that same queue. `set_p()` validates
  the existing normalized queue against the replacement state before mutation.
  Do not normalize or validate the whole stream again for each replay segment.
- `_execute_mode` receives the already validated payloads and must dispatch
  directly. Do not add a per-segment conversion or `gate_stream.prepare` stage.
  Internal control operators remain the optimizer's responsibility, while
  library-generated trajectory outcomes are converted by the shot runner before
  calling `set_gates`.
- `MpsOptimizer.to_backend(...)` is an explicit caller helper for preparing a
  payload before installing it. Native Symmray gates must retain their charge
  and fermionic metadata; a dense gate cannot be generically promoted.

Native fermionic FIT environments must use graph-planned contraction directly
on the Symmray arrays so dummy-mode conjugate pairs and graded phases determine
the contraction order; do not replace this with an arbitrary pairwise loop or
a temporary `TensorNetwork`. Gate-window FIT keeps a conjugated native working
MPS, contracts real outside overlap environments, applies dual-leg corrections
before local writeback, and resolves odd dummy-mode global phases afterward.
This convention must honor `R`, `L`, and `RL` directly and may reuse compatible
environments across a direction reversal. Native DMRG targets use graded
auto-swap construction. Default/explicit `guess-src` uses charge-conserving
random MPS sketches (SRCMPS), forward sampling environments, and backward
graded QR projectors inside the active window. Keep the exact target separate.
Do not substitute randomized SVD or perform an additional live-state warm
start for this policy. SRC rank uses total `chi` across sectors and ignores
singular-value cutoffs, including `rel` and cumulative modes. Other native
initialization policies retain their graded sector-growth preparation.
`target_cutoff=0.0` may prune only structural zeros using the smallest positive
absolute cutoff; every representable nonzero singular value must remain.
Native FIT never replaces the current MPS with a target copy. Its graded local
SVD and chi-capped auto-swap algebra are responsible for opening compatible
charge sectors; if the current sectors and target are disconnected, raise a
clear disconnected-sector error rather than hiding the failure behind a dense
conversion or global warm start. Dense two-/three-site growth windows select
their disposable FIT `p` with `fit_init_strategy`: direct current MPS,
fixed-rank deterministic random perturbation, active-bond random expansion,
or isolated `guess-<method>` replay (default `guess-src`). The underscore
spelling remains accepted for compatibility. In `auto`, only active bonds below their attainable
physical/`chi` rank are expanded, and the exact gate target remains separate as
`p_g`. Native Symmray/fermionic paths do not use dense random padding.
SRCMPS supports NumPy/Torch sketches and virtual OBC, preserves physical and
boundary indices and dummy modes, and reports `symmray-srcmps` with
`svd_guess_used=False`. One-site FIT keeps its initial sector allocation;
two-site FIT may change it. Mixed `guess-direct` uses the native
chi-capped auto-swap/SVD route on a disposable copy rather than densifying the
state. If `run()` omits `cutoff_mode`, ordinary paths
use `rsum2` while MPO `dm` preserves Quimb's native `rsum1` default; an
explicit mode overrides it. Interior oversampled zipup and `fit-*` replay keep
the local sub-MPO partition and disable nested full-chain array permutation.

## Profiling contract

`finite_check=False` is the default in every mode. Tensor scans and scalar
non-finite/norm-consistency guards are optional diagnostics, not required
for normal optimization. Enabling them warns once per replay about their
cost; owned FIT calls share that warning. Convergence calculations and
explicit quality/overlap diagnostics remain independent.

Cache physical rank ceilings only within replay and invalidate after state,
cap, layout, mode, or external canonical-resynchronization changes; chi/length
changes also require new ceilings. Never cache changing active ranks as if
they were physical ceilings. Mixed replay prepares a FIT window once and
reuses its validated final maximum until a mutation or quality repair. Array
classification uses weak network identity and explicit inheritance through
backend-preserving copies, not first-array-type equivalence between networks.

`run(timing=False)` performs no replay profiling clock reads, accelerator
barriers, or timing-record allocation; mixed summaries leave elapsed time
unset on that path. Enabled timing must remain observational: do not turn on
FIT split diagnostics or another numerical/metadata path merely because clocks
are active. Move optimizer-owned FIT records into the run collector and keep
the defensive deep copy at `get_run_timing()` rather than copying every nested
site record during replay. Stage and FIT totals are hierarchical and contain
documented compatibility overlaps, so never present every field as one
additive total. Resolve synchronized accelerator timing once per session, and
for JAX wait on each actual stage result rather than an older MPS leaf.
For MPO/SVD/swap diagnostics, separate non-unitary target-norm work, the
retained one-center norm read, and scalar log-fidelity bookkeeping in timing
records. In SVD mode measure the non-unitary target before the routed gate
split so both that cutoff and the final chi compression contribute to reported
loss.

## Implementation review checklist

Before changing `optimizer.py`, verify the following ownership boundaries:

- `_normalize_mode` rejects removed `dmrg1` and canonicalizes `fit` to
  one-site `dmrg`. Preserve named DMRG2/3 schedule metadata; prevent a run
  option from turning `dmrg` into a multi-site FIT schedule.
- `_execute_mode` receives backend-prepared payloads and dispatches only gate
  or sub-MPO events. `_run_segmented` owns control-event boundaries.
- Conditional actions reuse the full validated segment settings. Never replace
  the caller's sweep budget, named DMRG schedule, FIT guess, normalization, or
  diagnostic policy with a special one-gate default.
- Caps keep their raw contraction scale and invalidate the unitary norm
  baseline without clearing accumulated compression survival. Keep cap history
  separate from truncation events; do not add norm scans solely to record a cap.
- Trajectory caps flush earlier work and update leakage labels only after
  successful removal. Remove the capped flag and shift higher logical labels,
  including `perm` and selected nested conditional caps. Conditional controls
  must use the same branching and leakage handlers as unconditional controls.
- Coalesced terminal samples with different register lengths use `-1` right
  padding plus per-row `lengths`; valid bits, lengths, probabilities, and leaf
  indices must remain aligned during shuffle. Uniform batches retain their
  existing shape and values.
- Ordinary MPS reset fast paths require a structural product certificate at
  the mapped logical site, not a numerical purity tolerance. Leakage of an
  entangled site branches its hidden reset before installing the placeholder.
  Branch budgets reserve retained leaves and unprocessed parents; hidden
  leakage outcomes also consume the original event's branch-factor budget.
- DMRG builds an isolated exact target and selects an owned guess or a direct
  live-state guess. Rollback retains the original only for an isolated dense
  guess; direct/native paths require a copy. A fallback must restore both
  tensor data and `info_c` before direct MPO replay.
- `_apply_measure_event` computes the Born probability before any frame
  localizer and records compression survival separately. A dense multi-site
  projector should remain a bond-two sub-MPO; native graded states retain
  their metadata-safe route.
- `info_c["cur_orthog"]`, `p.exponent`, and raw unitary norm baselines are
  updated together after every replacement, normalization, layout reorder, or
  control event.
- `where` has one meaning per layer: logical stream locations at the public
  API, mapped physical locations during execution, and logical locations again
  in user-facing measurement/feed-forward records.

## Validation

Activate the environment selected by `AGENTS.md` and any local override first.

Focused optimizer validation:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q \
  tests/test_optimize_mps.py \
  tests/test_optimize_mpo.py \
  tests/test_symmetric_tensors.py
```

Also run `tests/test_public_api.py`, `tests/test_package_layout.py`, and
`tests/test_sampler.py` for public API/readout changes. Add regression tests
for layout persistence, logical sample/dense remapping, entangled reorder
errors, exact-mode transitions, no-rescan center reuse, exponent accounting,
and control-event bookkeeping.

For exact replay changes, run `tests/test_mps_exact_batch.py` and
`tests/test_mps_exact_packed.py` with `-o addopts=''` to include native symmetry,
mode transition, and differentiation checks.
