# 29 December 2026 — Simultaneous open-bond patch updates

On `develop` at baseline `42efbd4b`, added the opt-in
[PepsOptimizer layer update](../docs/api/optimizers/peps.md#simultaneous-patch-compression)
and [multi-cut environments](../docs/api/boundary/sweeps.md#open-peps-environments).
Changes remain unstaged and uncommitted. Nothing was published.
Concurrent CCS, MPS and DMT work stays separate.

The [patch evaluator](../src/pepsy/boundary/_bond_patches.py) shares a
frozen snapshot and cancels disconnected spectators before contraction.
[Batched map ALS](../src/pepsy/bp/_bond_als.py) groups cuts by dimension,
dtype and available rank. [The driver](../src/pepsy/optimizers/peps/_patch_update.py)
installs all maps after fitting. The existing sweep and global defaults
remain unchanged. See [measurements and limits](../docs/development/notes/2026-12-29-patch-bonds.md).

## Checks

- The extended CPU selection passed 418 tests before the final leaf-rank
  check. The autograd test skipped and eight optimizer cases were excluded
  for separate validation with NLopt. All nine passed in the shared environment.
- After the left-map transpose compatibility change and rank grouping fix,
  all [13 new tests](../tests/test_peps_patch_update.py) passed with both
  Quimb 1.15 and 1.16. The final runs passed 22 and 83 tests respectively,
  including overlapping checks. Ruff and `git diff --check` passed.
- The full run with first-failure stopping reached 441 passes and four
  skips before `test_fermionic_long_range_hopping_sign_survives_su_and_bp_gauges`
  raised a Symmray single-index einsum error. The same failure reproduced
  after 441 passes with the leading test files from a clean Git archive of
  the baseline. It passed alone on both trees. The full suite remains
  incomplete. GPU performance and the production Eli trajectory are unverified.

## Follow-up on separate PEPO and PEPS layers

The first implementation materialized a PEPS before obtaining messages.
The PEPO default now runs [grouped L2BP](../docs/api/bp.md#grouped-site-bp)
on the lazy application. [Layered cuts](../src/pepsy/boundary/_layered_bonds.py)
retain separate factors through the patch contraction and reuse only
topology and paths across time steps. ALS receives the same joint densities.
The output contracts the site factors with all fitted maps. Explicit
SU still uses the contracted target. Adjacent physical gate queues can
use grouped BP. The [TFIM example](../examples/tfim_pepo.py) now accepts
`--method patch --initial wall`.

The extended CPU run passed 442 tests, with one autograd skip and eight
NLopt cases excluded. The final overlapping selections passed 131 tests
on Quimb 1.16 and 26 on 1.15, including those nine cases in the latter.
The [17 patch tests](../tests/test_peps_patch_update.py) passed in both.
The full run again stopped at the baseline Symmray failure above. That
test passed in the final focused run. Ruff, local links, the four-step
example and `git diff --check` passed. See the
[numerical checks](../docs/development/notes/2026-12-29-patch-bonds.md)
for two dense replays. The changes remain uncommitted and unpublished.

## Mixed sliding windows

The [window factory](../src/pepsy/boundary/_patch_geometry.py) accepts
a family of shapes in `window_shape`. Combined placements feed the
existing intersection counter. The optimizer uses 16 cached random
greedy trials for layered windows larger than six sites unless the
caller supplies a path optimizer. The example accepts repeated `--window`.
See the [rectangle checks](../docs/development/notes/2026-12-29-patch-bonds.md#mixed-rectangular-windows)
for explicit subset enumeration, cut tensors, path costs and dense overlaps.

The extended CPU selection passed 281 tests. The Quimb 1.15 selection
passed 22 tests. The additional SU check of the common-square subtraction
and contained-window cancellation passed separately in both environments.
Both three-step CLI runs completed. Ruff and `git diff --check` passed.
The full suite stopped at the same baseline Symmray failure after 441 passes
and four skips. It passed in isolation. Changes remain uncommitted and
unpublished.

## Repeated compression and publication

Prepared `codex/peps-patch-compression` from remote `develop` at
`42efbd4b` for the requested commit and push. The isolated branch
excludes concurrent MPS, CCS and DMT edits. Earlier status statements
above describe the pre-publication working tree.

The [layered evaluator](../src/pepsy/boundary/_layered_bonds.py) shares
exact subtree contractions within one snapshot. [Repeated PEPO steps](../docs/api/optimizers/peps.md#repeated-pepo-steps)
support automatic periodic windows, connected covers, transport of
converged messages through the fitted maps, a bounded damped retry
and a conditional second sweep. New controls are opt-in. The
[benchmark](../examples/peps_patch_quench.py) tests D = 4 and 6 with
24 open or 32 periodic cuts and a dense circuit reference. See
[timings and limitations](../docs/development/notes/2026-12-29-patch-bonds.md#repeated-quench-and-conditional-fits).
Transport and correction have mixed results. The periodic 6×6 run
measured speed only. No GPU validation was performed.

The focused CPU suite passed 316 tests. The full run stopped after
441 passes and four skips at the same baseline Symmray failure recorded
above. The isolated branch passed that test alone, all 58 API and
layout checks, and overlapping selections of 36 tests on Quimb 1.16
and 32 on Quimb 1.15. The additional complex64 JAX run required a BP
tolerance above its precision floor. The backend regression compares
the norm of the full state-vector difference relative to the reference
norm. Both Torch and JAX passed. Ruff and whitespace checks passed.
