# 2026-12-12 — Variational density-MPO DMT

- Added `DmtOptimizer.compress_mpo_variational` with a global Frobenius
  objective, optional fixed MPO expectation penalties, and a separate
  physical RDM tolerance on each configured region. The operator function
  `compress_mpo_dmt_variational` delegates to the class method.
- Added `density_tolerance_mode="per_patch"` to the existing DMT fitter.
  Protected DMT initialization can reuse an explicit capped seed. The
  standalone fit restores the input trace and checks the physical output.
- CPU validation covered a lossy two-site fit with implicit and fixed
  expectation references, an impossible full-RDM cap, an input MPO scale
  exponent, and a seeded 4×4 periodic plaquette check.
- The class method and operator wrapper passed all four focused cases.
  The combined optimizer, MPO, public API, and layout run had 120 passes
  and one order-dependent failure in `test_torch_trace_gradient_through_actual_compression`.
  The same `NaN` reproduced on baseline `96e129c` after the optimizer suite,
  and the gradient test passed in isolation on the working tree.
- The changes are in the `develop` working tree at baseline `96e129c`.

[Numerical evidence](../docs/development/notes/2026-12-12-variational-dmt.md)
