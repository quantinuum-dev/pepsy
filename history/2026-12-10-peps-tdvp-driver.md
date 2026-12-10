# 2026-12-10 — Experimental Pepsy TDVP driver

- Branch: `develop` at baseline `d1a7a2b`. Changes are in the working tree.
- The [package driver](../src/pepsy/optimizers/peps/tdvp.py) accepts a dense open
  PEPS and local Hermitian terms. The [boundary implementation](../src/pepsy/boundary/_tdvp.py)
  generalizes the prototype to rectangular lattices. Each midpoint stage
  rebuilds shared ket maps and uses JAX with matrix-free CG.
- The [API guide](../docs/api/optimizers/peps.md#deterministic-real-time-tdvp)
  documents velocity tensors, midpoint diagnostics and the physical-column
  scaling limit. The [XXZ example](../examples/peps_tdvp_xxz.py) uses the package
  driver and retains the independent bit-basis evolution.

## Validation

- The [new tests](../tests/test_peps_tdvp.py) compare the velocity and midpoint
  step against a dense tangent solve on a complex $2\times3$ PEPS, and check
  zero-generator evolution on a single-row JAX PEPS.
- The smoke profile passed 112 tests. The boundary and TDVP selection passed
  13 tests. Ruff, documentation links, and `git diff --check` passed.
- On $4\times4$ with $D=4$ and $\chi_{\mathrm b}=16$, the three short XXZ-family
  runs reproduce the [prototype trajectories](2026-12-10-finite-peps-tdvp.md).
  The Heisenberg run through $t=2$ has maximum relative shifted residual
  $9.94\times10^{-8}$, unshifted residual $1.19\times10^{-2}$, and exact-reference
  infidelity $0.828077$, consistent with the [prior long run](2026-12-10-finite-peps-tdvp-t2.md).
- Prototype integration checked public Quimb PEPS tensor and bond APIs in
  Quimb 1.15.0, with JAX 0.11.2 and Autoray 0.8.4. Importing the driver keeps
  JAX unloaded until construction.
