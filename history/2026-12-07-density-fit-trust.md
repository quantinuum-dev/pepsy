# 2026-12-07 — DensityFit large-chain trust-region checks

- Scope — test JAX trust-region refinement for 16- and 20-site Ising
  chains and bound costly Hessian-vector iterations.
- Branch and baseline — `develop`, `bbaff40e`, with DensityFit already in
  the working tree. Working-tree edits.

The benchmark uses sparse Hamiltonian propagation for the larger chains.
At bond eight, trust-NCG matched trust-Krylov's trajectory errors with
less fitting time. At bond sixteen, both uncapped trust runs were
interrupted inside Hessian-vector iterations. The new per-solve budget
completed both the Krylov control and the trust-NCG run with a smaller
initial radius. The [benchmark record](../docs/development/notes/2026-12-07-density-fit.md#larger-ising-runs-with-jax-trust-regions)
has the commands, errors and times.

The JAX/DensityFit selection passed 69 tests. The other solver selection
passed 148 tests with the legacy Autoray compatibility shim enabled.
Without it, the NumPy PEPS normalization case failed after the Torch case
on installed Autoray 0.8.4. The same failure reproduced using the solver
source from `HEAD`. The sparse Hamiltonian and exponential action matched
dense references on six sites. Ruff and whitespace checks passed.
