# 2026-12-12 — DmtOptimizer replay for density MPOs

- Scope covered density MPO gate queues, fidelity-gated replay, gate windows,
  scalar patch losses, canonical center selection, and an optional protected
  initial guess for the variational fit.
- Work began on `develop` at `54268a4`. The feature is recorded in
  `3deaecb` and `8487f76`. Follow-up fixes and this record were in the
  working tree when written.

Both queue modes use the existing stateful DMT fitter. Exact batches can
read light-cone RDMs or contract the layered target for scalar patch losses.
Fidelity-gated replay uses squared normalized Hilbert–Schmidt overlap and
carries the product across both gate and explicit evolution-MPO steps.
Gate-window fits update only the active span in its canonical gauge.

Dense references checked adjoint replay, a nonconsecutive three-qubit gate,
the fidelity handoff, unit trace, and canonical center placement. Scalar
fits matched dense RDM fits with DMRG, SciPy, and Torch L-BFGS.

The protected initializer reuses the verified DMT sweep with a real
Hermitian basis and the fit's mapped regions. On the six-site 2D test, the
central bond fell from 64 to 32 while both evolved plaquette RDMs agreed
with dense partial traces. The same test with `chi=24` exercised protected
budget rejection. Separate SciPy and Torch L-BFGS probes reduced the loss
from a relaxed seed while retaining unit trace.

- The final optimizer, input validation, public API, and package layout
  selection passed 92 tests. The fitting regression selection passed 46.
- Twenty protected sweep and region tests passed after sharing the
  verification path. Ruff, Markdown link checks, and the Git whitespace
  check passed.
- CUDA memory exhaustion affected an earlier run. The full repository
  matrix did not complete during this verification.

[DMT API](../docs/api/optimizers/dmt.md) ·
[Numerical and upstream notes](../docs/development/notes/2026-12-12-dmt-density-mpo-replay.md)
