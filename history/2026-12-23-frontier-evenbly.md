# 2026-12-23 — Gram basis choice and Evenbly comparison

- Branch `develop` at `7a60908b`. Uncommitted examples and documentation
  only for this follow-up. Existing Frontier, DMT and optimizer edits
  preserved. No staging, commit or publication.
- Clarified [why the Gram eigenvectors are chosen](../docs/api/boundary/sweeps.md#bp-guided-frontier-experimental).
  Added a [paired driver](../examples/sparse_frontier/evenbly.py) for
  Evenbly, Gray and Chan's seven-cut PNE and slab SVD, with finite
  degree-eight loops, Gram sweeps and exact references.
- [Measurements and limitations](../docs/development/notes/2026-12-23-frontier-evenbly.md)
  cover two blocked models, 100 signed networks and 24 PEPS norms.
  The PNE error agreed with the published plot on the blocked models.
  The Ising SVD and random-panel discrepancies remain unresolved.
- [New tests](../examples/sparse_frontier/test_evenbly.py) plus BP Frontier,
  patch Frontier, Frontier optimizer and guided examples gave 90 passed
  and 2 Torch skips in the project environment. The secondary environment
  gave 91 passed and 1 Symmray network skip. Ruff, local links and
  `git diff --check` passed. No full-suite run.
