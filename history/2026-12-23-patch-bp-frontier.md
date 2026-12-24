# 2026-12-23 — BP-guided Frontier in PatchContract

- Branch `develop` at `7a60908b`. Working-tree changes only, no staging,
  commits or publication. Preserved the existing DMT and PEPS optimizer
  edits and the previous sparse Frontier example work.
- Added an opt-in [BP-basis sweep](../docs/api/boundary/sweeps.md#bp-guided-frontier-experimental)
  with local ket fusion, BP, Gram and parity frames, signed merging,
  reverse ranking and adaptive patch order. Kept nonnegative Frontier
  defaults and `FrontierOptimizer` unchanged. Updated the
  [skill](../.github/skills/patch-contraction/SKILL.md), agent routes,
  catalog, bundle, API guide, module map, examples and changelog.
- [Measurement and audit](../docs/development/notes/2026-12-23-patch-bp-frontier.md)
  records the paired replay, [norm driver](../examples/sparse_frontier/patch_norm.py),
  tie-order sensitivity and loop comparison. The approximate scalar has
  no positivity guarantee. BP Frontier supports dense NumPy pairwise
  inputs only. Complex finite-budget accuracy needs separate study.

## Checks in this session

- Project environment, Quimb 1.16.0. [BP Frontier](../tests/test_bp_frontier.py),
  patch contracts, patch Frontier, Frontier optimizer, open patches,
  BP relay, BP cluster patches and sparse Frontier examples gave
  **292 passed, 48 skipped** for missing Torch and JAX. Public API
  and package layout gave **58 passed**. Expected warnings included
  the forced convergence failure and optional optimizer fallbacks.
- Secondary CPU environment, Quimb 1.15.0. Frontier and guided checks
  gave **85 passed, 1 skipped** for unavailable `symmray.networks`.
  The project environment exercised the Symmray guard. Selected Torch
  and JAX patch, open and cluster tests gave **39 passed, 3 skipped**
  with CUDA disabled. No full-suite or accelerator claim.
- Ruff on `src`, `tests` and `examples/sparse_frontier`, skill quick
  validation, repository catalog, local links and `git diff --check`
  passed. Used the secondary environment for Ruff and PyYAML.
