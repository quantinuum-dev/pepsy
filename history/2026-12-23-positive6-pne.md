# 2026-12-23 — Positive 6×6 PNE and K-state comparison

- Branch `develop` at `7a60908b`. Uncommitted example and documentation
  work. Preserved the other Frontier, DMT and PEPS changes. No staging,
  commits or publication.
- Shared the [factorized single-bond expansion](../examples/sparse_frontier/evenbly.py)
  with a [6×6 driver](../examples/sparse_frontier/positive6.py).
  The [paired measurements](../docs/development/notes/2026-12-23-positive6-pne.md)
  cover 48 scalar networks, three bond layouts, a row control, loop
  series and sparse sweeps. PNE won on accuracy among approximations.
  Cached exact contraction was fastest on these small inputs.
- [New checks](../examples/sparse_frontier/test_positive6.py) plus BP
  Frontier, patch Frontier, Frontier optimizer, sliding PNE, guided and
  Evenbly examples gave 99 passed and 2 Torch skips. The secondary
  environment gave 100 passed and 1 Symmray network skip. Ruff, local
  links and `git diff --check` passed. No full-suite or scaling claim.
