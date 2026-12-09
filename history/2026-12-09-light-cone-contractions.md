# 2026-12-09 — Cached light-cone path search

- Scope — benchmark the 4×4 notebook weight sweep with independent light-cone
  RDMs and a compressed global reference. Add cached search and tree estimates
  to the light-cone APIs.
- Branch and baseline — `develop` at `a4d302e`.
- Commit status — working-tree edits.

Both light-cone classes now provide `contraction_stats()` and accept
`cache_dir`. The default persists the selected tree after 256 search trials
and subtree refinement. The 4×4 sweep completed 120 GPU JIT L-BFGS-B fits
with CPU light-cone targets. The API, backend audit, and measured results are
recorded in the [development note](../docs/development/notes/2026-12-09-light-cone-contractions.md).

The focused light-cone regressions and a CUDA JIT comparison passed. A
temporary copy of the downstream notebook executed all ten code cells
against the new trajectory CSV.

The follow-up absorbed the MPS onsite rotations and replaced boundary
gate pairs with diagonal phases. The scaling benchmark evaluated every
connected three- and four-site patch on the periodic 6×6 and 8×8 lattices.
Removing internal singleton axes fixed the greedy NumPy path on an 8×8
product state. The density-fit and public API selection passed 124 tests
before the singleton fix, and the final focused light-cone selection
passed nine tests. The backend suite passed 47 tests with one skip.
Native CUDA JIT and Torch gradients were also checked.
