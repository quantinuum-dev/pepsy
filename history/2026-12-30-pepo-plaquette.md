# 30 December 2026 — PEPO plaquette corrections

Continued [adaptive replay](2026-12-30-pepo-adaptive.md) on `develop`
at `36e993c6`. Changes are unstaged and uncommitted. No push. Preserved
the other local CCS, DMT and MPO work.

- Added [joint plaquette refinement](../docs/api/optimizers/pepo.md#plaquette-correction)
  for weighted and protected BP, including the SU and DMT comparison
  and an explicit four-site derivation. The default remains unchanged.
- [Dense checks and measurements](../docs/development/notes/2026-12-30-pepo-plaquette.md)
  cover one and two squares, complex gauges, boundary messages and
  the 4×4 Ising stream. The correlated objective improves locally.
  Long-time adaptive pair error sometimes increases.
- A clean export with the seven PEPO Python files passed 406 focused
  tests with 28 optional skips on Quimb 1.16.0. Quimb 1.15.0 passed
  all 133 protected and plaquette tests plus the density-fit test with
  JAX. Ruff and whitespace checks passed. The full suite was not rerun
  for this change. The previous run stopped on missing JAX.
- The method covers only squares touching the gate. Larger loops,
  matrix-free metrics and exact global protection remain open.
