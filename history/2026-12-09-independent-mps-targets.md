# 2026-12-09 — Independent MPS fitting targets

- Scope: implement independent local RDM targets, an optional compressed
  global MPS reference, and circuit/MPO target preparation for 2D examples.
- Branch / baseline: `develop`, `7f6d17eb`.
- Commit status: working-tree changes; not committed or pushed in this session.

DensityFit accepts MPS RDM targets and a separate global reference, with
an explicit global weight. General unitary circuit light cones contract
MPS ket/bra layers directly. The Ising evaluator supports MPSs with the
commuting-layer cancellation. A helper builds a capped normalized reference
through the existing MpsOptimizer gate/MPO replay.

See the [implementation and upstream audit](../docs/development/notes/2026-12-09-independent-mps-targets.md)
and [runnable 2D example](../examples/density_fit_2d_targets.py).

## Initial implementation validation

- Combined target, DensityFit, Ising, public API and layout selection:
  **102 passed**, including 15 independent-target regressions. The three
  warnings were two existing compatibility aliases and a SciPy trust-region
  runtime warning in the existing density-MPO test.
- Three-step 2D example: passed at output/reference caps 2/4.
- Ruff and Git whitespace checks: passed. Changed Markdown local targets
  were checked; no missing files.
- Full-suite attempt: interrupted after **1,269 passed, 73 skipped and five
  failures** in `test_energy_readout.py`. All five reproduced on baseline
  `7f6d17eb`; this is not a completed or passing full suite.
- MPS replay/compression selection: **266 passed, six failed**. The baseline
  archive produced the identical six failures and pass count.

The baseline was exported to a temporary directory and imported through
that directory's `src`, without modifying the live checkout. The isolated
energy module also exposes namespace-registration order failures. Applying
the existing `_patch_backend_string_namespace_key()` initialization before
the five-test baseline selection reproduced precisely the five failures
seen in the full run.

The energy failures were missing installed Quimb `gen_block_environments`
and `compute_partial_traces` APIs, a cyclic readout that did not raise, and
two Torch tree-gradient tolerances. Their test names are:

- `test_envs_shares_one_sweep_and_rebuilds_after_state_change`
- `test_mps_measure_warns_and_falls_back_without_upstream_batch_api`
- `test_cyclic_mps_envs_readout_matches_full_reference`
- `test_tree_torch_named_readout_gradient_matches_full_contraction[True]`
- `test_tree_torch_named_readout_gradient_matches_full_contraction[vmap]`

The replay failures, identical on baseline and working tree, were:

- `test_nonunitary_overlap_cancels_exponent_and_keeps_torch_gradients[direct]`
- `test_nonunitary_overlap_cancels_exponent_and_keeps_torch_gradients[dmrg]`
- `test_mps_optimizer_accepts_explicitly_prepared_gate`
- `test_mps_optimizer_symbolic_gate_stream_uses_explicit_to_backend`
- `test_mps_optimizer_long_range_dmrg_seeds_disposable_fit_guess[dmrg]`
- `test_mps_optimizer_compression_timing_separates_norm_stages[mpo]`

## Requested careful review

The follow-up review reproduced and corrected single-precision norm
rejection, stored-exponent overflow/underflow, Torch non-leaf copying,
independent density-MPO coefficient names, and reference tag leakage.
Physical-index alignment now also protects against collisions with a
reference's internal indices. RDM-only observable values require a defined
reference, and deterministic reference construction rejects trajectory
streams even when their ordinary gate queue is empty.

The expanded selection initially passed 112 tests. After consolidating an
equivalent Ising dtype case and strengthening the low-precision dense
references, the final combined selection passed **111 tests**, including
**24 target tests** and the additional trajectory rejection assertion.
Single-site general/Ising cones and reference replay also passed direct
probes. The three-step 2D example, Ruff, local documentation links and Git
whitespace checks passed after review. The focused run retained two alias
deprecation warnings and the existing SciPy trust-region runtime warning.

The earlier full-suite and replay baseline limitations above remain
applicable. The full suite was not rerun after these corrections, and no
passing full-suite claim is made. Changes remain uncommitted and unpushed.

## Limits

Light-cone evaluation now uses dense NumPy, Torch or JAX qubit states and
unitary numerical gates. A reference cap of twice the output cap is a heuristic.
Fitting retains its existing NumPy/JAX/Torch backend support and fixed-rank
autodiff semantics. Generic cones do not share every numerical intermediate
across patches. Density MPO positivity remains unenforced.

## Backend and 2D follow-up

The user requested support through the existing `to_backend` workflow and
explicit 2D correctness checks. Light-cone contractions now use the source
backend/device and sample-derived converter for fixed constants. Norm/trace
normalization remains differentiable; Torch/JAX state gradients and JAX JIT
are checked. The Ising density-MPO path also uses backend-native kernels.

Fresh-process example execution exposed missing native stop-gradient
dispatch for both Torch and JAX, masked by prior test imports. A shared,
capability-gated backend initializer now supplies only the missing native
operation and reuses existing namespace isolation. Converter factories,
sample-derived converters, `MpsOptimizer.to_backend` and reference building
use this initialization. Cold-process public workflow regressions were added.

See the [backend implementation and validation scope](../docs/development/notes/2026-12-09-lightcone-backends.md).
The initial combined selection passed 218 tests with two skips. After the
fresh-process fixes, the final combined selection passed **222 tests with
two skips**, including all four cold-process converter/optimizer cases.
Six additional real-input phase-preservation cases and three affordable
2D evolution-MPO/reference cases passed separately: **231 distinct focused
cases passed** across these selections. The normal-run skips were the
two-logical-CPU device case and unavailable CuPy. A separate two-logical-CPU
run passed the nondefault-device check, including packed JAX JIT, comparison
with eager targets, reference construction and fitting on CPU device 1.

The three-step example completed in fresh processes for NumPy, Torch and
JAX. Ruff, local links and whitespace checks passed. Changes remain
uncommitted and unpushed; GPU execution was not tested.

A full collection with `--maxfail=1` stopped at the known baseline
`test_envs_shares_one_sweep_and_rebuilds_after_state_change` failure:
1,127 passed and 72 skipped before the failure. This is the same missing
Quimb `gen_block_environments` API documented above; it is not a passing
full suite. GPU execution is not claimed.
