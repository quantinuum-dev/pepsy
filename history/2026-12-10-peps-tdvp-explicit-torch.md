# 2026-12-10 — Explicit Torch contractions for PEPS TDVP

Working-tree changes on `develop` at baseline `d1a7a2b`. The
[driver](../src/pepsy/optimizers/peps/tdvp.py) uses Torch for NumPy input
when installed and falls back to JAX. Native Torch and JAX PEPS keep their
backend and device. Use `--backend jax` to reproduce the autodiff runs in
the [bond-balancing journal](2026-12-10-peps-tdvp-bond-balancing.md).

The [explicit contractions](../src/pepsy/boundary/_tdvp_explicit.py) propagate
trial tensor insertions through frozen ket compression maps and open the bra
using conjugated factors in reverse contraction order. Column environments
are shared across the force and metric actions. The Torch solver builds the
force once per stage and passes the metric action to the existing joint CG
solver. The [API guide](../docs/api/optimizers/peps.md#deterministic-real-time-tdvp)
gives the contracted equations and backend selection.

## Validation

- The exact $2\times3$ velocity and midpoint references passed on both
  backends. The truncated $3\times3$ Torch velocity and midpoint matched
  JAX under bond balancing, with Torch autograd entry points disabled in
  that regression. A fresh NumPy-input solve used Torch without importing JAX.
- The balanced $4\times4$ Heisenberg runs with $D=4$,
  $\chi_{\mathrm b}=16$, $\Delta t=0.02$, and ridge $10^{-4}$ reached
  $t=0.4$ with exact-reference infidelity $5.726671\times10^{-4}$ for Torch
  and $5.726667\times10^{-4}$ for JAX. CPU time spent in the velocity solves
  was 73 s for Torch and 18 s for JAX in these runs.
- In a $4\times4$ CUDA check on an NVIDIA RTX A5000 at CG tolerance
  $10^{-10}$, the Torch CPU and CUDA projected physical velocities agreed
  to relative $2.11\times10^{-10}$. The midpoint states agreed to relative
  $1.00\times10^{-11}$, with native CUDA state tensors retained.
- The 17 TDVP and boundary tests and 55 public API and package tests passed.
  Ruff and `git diff --check` passed. The checks used Torch 2.14.1, JAX 0.11.2,
  and Quimb 1.15.0 from the existing environment.
