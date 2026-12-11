# 2026-12-11 — DensityFit orthogonality center

- Scope covered the numerical gauge of pure MPS fits. Branch `develop` at
  baseline `3ccfdef`. This work is included in the DensityFit canonical
  center commit.

## What changed

- Start and finish joint MPS solves in mixed canonical form. Normalize the
  center core and keep the parameterization fixed within a joint solve.
- Center MPO steps at `L // 2` and gate batches at the rightmost site of the
  last applied gate. `center_site` selects another chain site. Gate windows
  move the center inside the active span without editing exterior cores.
- Reuse the known terminal FIT or DMRG center when moving the gauge. Clear
  isometry metadata on the skeleton used with freely updated parameters.

## Validation

- Adopted Quimb 1.15.0's exact QR gauge moves with a known `cur_orthog` span.
  Checked the [canonicalize API](https://quimb.readthedocs.io/en/main/autoapi/quimb/tensor/tn1d/core/index.html)
  and the installed implementation. The contraction planners and native
  Symmray support are unchanged.
- The three-step JAX MPO probe agreed with dense contractions and a fresh
  fit. It reused the solver and readout compilations on both warm steps at
  about 42 ms per step on CPU.
- Eight focused cases verified the canonical isometries and center norm
  across DMRG, SciPy, Torch, and JAX, as well as the adaptive and window
  paths. Nine further cases covered RDM-first and constrained refinement
  and Torch dtype preservation. Ruff, the skill checks, and the whitespace
  check passed.
- The expanded DensityFit, target, TDVP, JAX solver, public API, and package
  layout selection finished with 318 passes and three skips.
