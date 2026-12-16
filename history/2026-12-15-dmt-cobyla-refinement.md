# 2026-12-15 DMT COBYLA refinement

Added `refine_solver="cobyla"` to the shared constrained DMT solver on
`develop` at `5ac0af9`. The working-tree changes reuse the feasible-iterate
selection and call only objective and constraint values for COBYLA.

The 20-period 4×4 Strang pilot used bond cap 8, connected three-site patches,
120 L-BFGS-B iterations, and 500 COBYLA evaluations per fit. All fits met the
RDM bound. The largest batch fidelity gain was 0.00150. At period 20, fidelity
to exact Strang was 0.06055 for DMT with COBYLA and 0.24142 for direct MPS at
the same bond cap.

Seven focused density-fit tests, a public Torch DMT COBYLA smoke check, and
Ruff passed. The sibling example notebook and its reference CSVs contain the
20-period comparison.
