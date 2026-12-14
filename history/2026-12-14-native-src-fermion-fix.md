# 2026-12-14 — Native fermionic SRC relative-cutoff repair

> Historical randomized-SVD repair, superseded by the
> [native SRCMPS/QR replacement](2026-12-14-native-src-qr.md). The results below measured
> the old native randomized-SVD warm start, which was not genuine SRC.
> Its implementation and compatibility callback have now been removed.

- Scope: verify native U1/U1U1 SRC guesses and dimensions; fix relative-cutoff
  replay without falling back to dense or deterministic compression.
- Branch / baseline: `develop`, `b5998da7`.
- Commit status: working-tree edits, uncommitted and unpushed. Earlier benchmark
  sources/docs remain separate; no installed libraries or environments changed.

## Changes

The [repair record](../docs/development/notes/2026-12-14-native-src-fermion-fix.md)
documents the native representation, dimension invariant, scoped RNG
compatibility callback, graded-QR correction, upstream/environment limits and
the formerly failing Hubbard command. API docs and changelog were updated.

- `_internal/random.py`: supply dtype/device-correct owned RNG sketches to
  Quimb's existing matrix split inside Symmray charge sectors.
- MPS optimizer: pass the block callback for native randomized splits; replace
  unknown-center dense Gram scans with lossless native QR.
- Tests forbid native densification/dense SRC, inspect actual charge-block
  splits and total bond caps, verify physical charges and exact-limit fidelity,
  preserve NumPy/Torch complex64/128, and check reproducibility and gradients.

## Validation

- Native replay, gate-cache and compatibility selection excluding the verified
  baseline periodic-dispatch failure: **226 passed, 5 skipped, 31 deselected**.
  The five skips include four unavailable CUDA cases. The 31 deselections
  include 30 slow native cases and that baseline failure.
- Public API/package layout: **55 passed**.
- Broader normalization/compression selection: **165 passed, 2 failed**.
  Both failures reproduce on an untouched HEAD export: long-range dense DMRG
  expected-rank assertion and MPO timing-stage assertion.
- Standalone precision selection stops after four passes at the baseline
  Torch dense-gradient contraction failure. That test and the periodic direct
  dispatch failure reproduce on the untouched export too.
- Full-suite attempt with `--maxfail=1`: **1127 passed, 72 skipped**, then
  `test_envs_shares_one_sweep_and_rebuilds_after_state_change` fails because
  installed Quimb lacks `TensorNetwork1D.gen_block_environments`. The same
  missing API fails on the untouched HEAD export. No full-suite pass claimed.
- Ruff for `src tests`, Git whitespace and touched-document local links pass.
- Formerly failing full Torch Hubbard relative-cutoff replay: all direct,
  dmrg and dmrg2 trials at chi=4/16 complete; native randomized diagnostics are
  retained. See `/tmp/pepsy_hubbard_modes/2x2_torch_rel_fixed.json`.

Baseline exported to `/tmp/pepsy_native_src_baseline` without changing the
live checkout. Full-suite log: `/tmp/pepsy_hubbard_modes/native_src_full_suite.log`.
GPU, JAX/CuPy randomized replay, every supported dependency version and long-time
large-lattice convergence remain unverified. Autoray 0.8.4 remains below the
declared >=0.9 requirement; no dependency upgrade was attempted.
