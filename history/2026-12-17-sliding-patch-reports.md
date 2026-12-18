# 2026-12-17 — Sliding patch schedules and contraction reports

- Scope covers Pepsy’s `PatchContract` factories and per-run cost reports.
- Branch `develop` starts from `3ad437e`. The changes are in the working tree.

## Implementation

- `from_connected_regions(tn, L)` enumerates connected supports of sizes 1 through `L`.
- `from_sliding_windows(tn, window_shape, stride=...)` builds translated lattice windows. `cover_region_size=L` optionally checks every connected support through `L` against the window cover.
- `return_report=True` exposes scheduled patches, evaluated regions, contraction jobs, and estimated costs from the trees supplied by `build_optimizer`. Peak memory measures live entries in a single tree. See the [API guide](../docs/api/boundary/sweeps.md).

## Validation

- The BP, patch, boundary, and public API suites passed 288 checks and skipped 36. The Torch-enabled environment passed all 12 patch tests. Ruff and `git diff --check` passed. The full run was stopped after 354 passes and 265 skips while exercising a dense PEPO test.
- A uniform 4×4×4 open scalar network at bond dimension 2 used Quimb 1.16 and Cotengra 0.8.4 with a one-trial `sbplx` optimizer. Connected supports through `L=3` gave 736 patches and 952 evaluated terms. Eight 3×3×3 windows covered every requested support and gave 27 terms. The estimated log10 FLOPs were 3.57 and 6.47, respectively. The estimated log2 peak entries were 3.32 and 13.61. Both matched the uniform network’s analytic contraction within relative error 1e-10.
