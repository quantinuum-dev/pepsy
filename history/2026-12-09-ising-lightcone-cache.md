# 2026-12-09 — Cache exact Ising light-cone contractions

- Scope — share numerical intermediates across patches and reuse Cotengra
  contraction plans while evolving the density MPO.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

`IsingLightCone` contracts compact boundary tensors and trace intervals,
refreshes all numerical operands on each call, and reuses exact Cotengra
expressions for matching layouts. The torus runner records elapsed target
time, expression hits, and newly compiled expressions at each step.

See the [implementation and validation note](../docs/development/notes/2026-12-09-ising-lightcone-cache.md).

The 20-step torus benchmark reused all 1,064 expressions per step after the
rank-16 layout was established. Warm median target time fell from 11.50 s to
0.148 s. The notebook reads `benchmark_mps16_lightcone_cached_20steps.jsonl`.

87 focused light-cone, DensityFit, public API, and layout tests passed. Ruff
and Git whitespace checks passed.
