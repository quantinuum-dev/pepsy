# 2026-12-14 — Native U1 Hubbard mode validation

- Scope: compare direct/dmrg/dmrg2 with native U1 Hubbard gates and MPS,
  exact small-system references, larger systems, and the SRC guess/defaults.
- Pepsy branch / baseline: `develop`, `b5998da7`.
- Examples branch / baseline: `main`, `7d47ed6`.
- Commit status: new benchmark sources and documentation remain uncommitted;
  nothing staged, committed or pushed. No package algorithm or default changed.

## Changes and evidence

Added two bounded downstream runners and linked their benchmark README.
The [measured report](../docs/development/notes/2026-12-14-native-u1-hubbard-modes.md)
contains settings, independent JW versus native-exact distinctions, source
workflow checks, versions, upstream audit, tables, commands and limitations.
Raw JSON and the initial generated-workflow probe are in
`/tmp/pepsy_hubbard_modes/`; no generated archives enter Git.

## Findings

- Small native runs converge across all modes. Limited-chi ladder FIT improves
  fidelity in these cases, with higher CPU cost and no universal mode ordering.
- Generated 4x2 Etienne prep plus pulse converges at chi=256 to native exact.
- The short-time 24-site OBC chain is stable against chi=32/64; the 12-/16-site
  2D tests still need convergence work. PBC is the physical Hamiltonian;
  every MPS virtual chain in this study is open.
- Constructor default is direct. FIT's default policy is guess-src, implemented
  natively as randomized SVD or deterministic SVD for cumulative cutoffs.
- Torch relative-cutoff randomized guesses fail in installed Quimb's complex
  projection. Default cumulative cutoffs and explicit guess-direct execute.
  No compatibility patch or dependency upgrade was made. Installed Autoray
  .8.4 is below the declared >=.9; no GPU backend is available on this Mac.

## Validation

- Native MPS + gate-cache non-slow selection: **166 passed, 30 deselected**.
- New runners: small smoke runs and the report's larger/reference comparisons.
- Package `ruff check src tests`, new-runner Ruff and whitespace checks pass.
- Full suite, GPU and production-time 2D convergence are unverified.

Any follow-up randomized Torch repair should first isolate the installed
Quimb/Symmray dtype path and validate a supported dependency stack; this
finding does not authorize environment changes or a default-mode change.
