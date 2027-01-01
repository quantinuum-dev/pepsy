# 30 December 2026 — Single-layer PEPO protection and SU loop closures

Continued the [plaquette work](2026-12-30-pepo-plaquette.md) on
`develop` at `36e993c6`. The changes are local and uncommitted.
No staging or push. Preserved concurrent CCS, DMT and MPO edits.

- Added [joint active-pair constraints](../docs/api/optimizers/pepo.md#single-layer-pair-protection)
  using direct single-layer contraction or cached boundary MPSs.
  [SU closures](../docs/api/optimizers/pepo.md#su-gauges-as-messages)
  allow replay with no BP solves. Plaquettes accept extra shells and
  small systems can use the full norm. The defaults are unchanged.
- [Measurements and derivation](../docs/development/notes/2026-12-30-pepo-global.md)
  include the rank condition, dense references, 4×4 Ising controls
  and the loss of positivity at small bond dimension. Matrix-free norm
  application and simultaneous protection of other regions remain open.
- A clean export with eight PEPO Python files passed 472 focused tests
  with 46 skips on Quimb 1.16.0. Quimb 1.15.0 passed 171 PEPO tests
  and the JAX density-fit regression. Ruff, relative paths and whitespace
  checks passed. The full suite was not rerun. The
  [earlier run](2026-12-30-pepo-adaptive.md) stopped on missing JAX.
