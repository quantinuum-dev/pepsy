# 2026-12-10 — DensityFit with one capped MPS target

- Scope — Build one capped gate-replay MPS for both DensityFit loss terms
  and report local replay fidelity.
- Branch and baseline — `develop` at `e6482d1`.
- Commit status — Working tree.

[DensityFit.run](../docs/api/fitting/local.md#one-capped-mps-for-both-targets)
accepts `reference_rdms=True`. It defaults the replay cap to `4 * max_bond`,
uses the same MPS for the global overlap and normalized patch RDMs, and
reports replay compression fidelities for DMRG and direct methods.

The [4×4 check](../docs/development/notes/2026-12-10-density-fit-capped-reference.md)
compares both references to exact evolution and reports the rank-16
end-to-end fit.

The combined DensityFit, TDVP, light-cone, public API and package layout
suites passed 244 tests. The skipped JAX device-placement test passed
when rerun with two logical CPU devices. A CuPy CUDA smoke check completed
the new fit with both replay modes and Torch autodiff. Ruff and the Git
whitespace check passed.
