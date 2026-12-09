# 2026-12-09 — DensityFit MPS and MPO follow-up

- Scope — review the pure MPS and density-MPO paths individually.
- Branch and baseline — `develop`, `a4d302e` plus the previous review edits.
- Commit status — working-tree edits.

Normalize amplitudes before squaring MPS overlaps and normalize the copied
MPO layers before Hilbert–Schmidt contractions. Protect both lazy application
paths from auxiliary bond names that match source physical indices. Skip
the Torch solve when all density-MPO objectives are disabled.

See the [branch-specific findings and upstream evidence](../docs/development/notes/2026-12-09-density-fit-review.md#mps-and-density-mpo-follow-up).

## Validation

- All six new regression cases passed with JAX forced to CPU where used.
- Eight dense comparisons with local dimensions $(2,3,2)$ passed. They
  covered both representations, forward and adjoint action, and NumPy
  and Torch inputs at bond cap two. Fidelity or Hilbert–Schmidt distance,
  ordered RDM errors, weighted complex observables, and total loss agreed
  with direct calculations.
- The DensityFit and independent-target selection passed 66 tests. The
  light-cone, public API, and package-layout selection passed 106 tests
  with one skip. The skipped nondefault-device test passed in a separate
  run with two logical JAX CPU devices.
- Ruff, local documentation links, and Git whitespace checks passed.
  The existing SciPy trust-region warning and alias deprecations remained.

Validation was scoped to the CPU selections above. The work remains
uncommitted on `develop`.
