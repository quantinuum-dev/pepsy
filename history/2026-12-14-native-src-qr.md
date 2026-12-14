# 2026-12-14 — Native fermionic MPS SRCMPS/QR replacement

- Scope: implement genuine native fermionic `guess-src`; remove the
  randomized-SVD substitute and its cutoff-dependent deterministic fallback.
- Branch / baseline: `develop`, `b5998da7`.
- Publication: user authorized committing and pushing the implementation and
  related examples. This entry accompanies the implementation commit; Git
  records its exact reference. No installed package/environment changes.

## Changes

[`native_src.py`](../src/pepsy/optimizers/mps/native_src.py) owns charge-preserving
random MPS sketches, graph-planned sampling environments and graded QR
projectors. It uses the SRCMPS sketch family explicitly, preserves active-window
boundaries and exact-target ownership, and normalizes sampling environments
to avoid long-window underflow. No SVD occurs inside this initializer.
Native source/gate target preparation and ordinary multi-site FIT retain
their separate SVD policies. NumPy/Torch generators preserve dtype/device and
global RNG state. No installed compressor or global linalg dispatch is patched.

The old MPS `_build_native_randomized_fit_guess` implementation is removed.
The prior turn's randomized-SVD block callback and raw-kernel tests are also
removed; those files now match HEAD. Its lossless native QR correction for
unknown low-precision canonical metadata is retained. Native SRC guesses skip
the additional live-state auto-swap warm start. Diagnostics identify
`symmray-srcmps`, `projector_method="qr"`, `cutoff_used=False` and
`svd_guess_used=False`. Relative and cumulative modes use the same SRC route.

API docs, changelog, module map, domain skill contracts/catalog and the sibling
Hubbard benchmark README reflect the implementation. Historical
[randomized-SVD repair](2026-12-14-native-src-fermion-fix.md) measurements are
marked superseded. Detailed algorithm, measurements and limits are in the
[evidence note](../docs/development/notes/2026-12-14-native-src-qr.md).

## Validation

- Native MPS/fermion gate-cache/compatibility selection: **235 passed,
  2 skipped, 31 deselected**. The CUDA gradient case is unavailable; an
  existing optional test also skips. Deselections include 30 slow cases and
  the separately verified baseline periodic callable-dispatch failure.
- Dedicated SRC checks include no SVD/densification inside the initializer,
  charge/dual/total-rank checks, NumPy/Torch complex64/128, an interior window
  with entangled exterior legs, bitwise target/exterior preservation,
  reproducibility and global RNG preservation, chi=1 connectivity and a
  full-rank Torch gradient comparison with the exact native norm.
  A 256-site complex64 product-state check verifies stable sampling and
  preserved physical product amplitudes without long-overlap underflow.
- Default/explicit native initialization covers both relative single-gate
  and cumulative-cutoff batched replay. Native long-range U1/U1U1/Z2 tests
  also retain their no-temporary-network contraction guard.
- Normalization/compression selection: **161 passed, 6 deselected**; the
  deselected parametrizations belong to two test families with documented
  baseline failures (long-range dense guess rank and MPO norm timing).
- Public API/package layout: **55 passed**.
- Broader Symmray MPS optimizer selection: **32 passed, 1 skipped,
  191 deselected**, including bosonic native compatibility and the default
  cumulative-cutoff fermionic two-site route.
- Full-suite attempt: **1127 passed, 72 skipped**, then the verified baseline
  `test_envs_shares_one_sweep_and_rebuilds_after_state_change` failure because
  installed Quimb's `TensorNetwork1D` lacks `gen_block_environments`.
  Log: `/tmp/pepsy_hubbard_modes/true_src_full_suite.log`. No full pass claimed.
- Ruff `src tests`, Git whitespace, skill catalog and both changed skill
  validators pass.
- Downstream native Hubbard comparisons recover exact Trotter-circuit
  results at sufficient chi (2×2 Torch / 3×2 NumPy). The 12-site ladder
  dmrg2 chi=16 fidelity is `.999781752243` versus direct chi=32. That finite
  reference has fidelity `.999994528407` versus direct chi=64. Raw JSON
  remains under `/tmp/pepsy_hubbard_modes/`.

## Limits and baseline behavior

One-site FIT retains initial charge-sector dimensions; capacity-based sketch
allocation can be poor at small chi. Two-site FIT performed better in these
tests, without a general guarantee. Native SRC currently supports NumPy/Torch
and virtual OBC; GPU execution and other sketch backends are unverified or
explicitly unsupported. The default optimizer mode remains `direct`.

SRC enforces its own total rank cap. Symmray's subsequent global SVD may
retain a whole degenerate multiplet beyond chi. The new batch regression
exposed final bonds `[4,11,4]` for a symmetric hopping stream at chi=8;
both direct and dmrg2 reproduce this on the untouched baseline export.
The SRC guess itself has `[4,8,4]`. This existing SVD policy is preserved;
the dispatch regression uses the full four-site cap, while separate SRC
tests inspect strict truncated sketch ranks.

## Publication follow-up

Before publication, the implementation was rebased onto updated
`origin/develop` at `c6722e05`; the companion examples commit was rebased
onto `origin/main` at `44f9725`. The changelog was the only conflict; both
upstream entries and the native SRC entry were retained.

Post-integration validation: **292 passed, 2 skipped, 31 deselected** for
native MPS, gate-cache, compatibility, public API and package layout;
**32 passed, 1 skipped, 191 deselected** for the Symmray MPS optimizer
selection. Ruff and the updated 15-skill catalog pass. The 2x2 Torch
relative-cutoff Hubbard smoke completes in all three modes at chi=4/16,
recovering exact-circuit fidelity at chi=16. Output:
`/tmp/pepsy_hubbard_modes/post_rebase_src_smoke.json`.
