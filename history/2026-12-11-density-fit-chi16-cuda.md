# 2026-12-11 — 4×4 DensityFit CUDA trajectory

- Scope covered compiled GPU evolution at bond cap 16 with a 5% RDM error
  allowance and an RDM-only control. Branch `develop` at baseline
  `fbfd1eb` used the MMA changes already present in the working tree.
- Both 20-step runs completed with JAX on an RTX A5000 and the default
  persistent Cotengra planner. Independent dense checks passed for each
  returned state. Both fitters reused the compiled loss layout on steps
  2 through 20.
- MMA stayed inside the bound at every step, with a maximum increase of
  0.58%. At $t=1.40$, MMA retained global fidelity 0.36146 versus 0.00121
  for RDM-only evolution. See the [benchmark](../docs/development/notes/2026-12-11-density-fit-chi16-cuda.md).
- This session added the benchmark record. The code and configuration
  defaults were unchanged during this benchmark session. Results are in the
  working tree.
