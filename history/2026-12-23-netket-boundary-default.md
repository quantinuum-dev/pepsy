# 2026-12-23 — Configuration-dependent spin boundary defaults

On `develop` at `f0ab27a0`, the NetKet spin default change and tests
are in the working tree. Nothing was staged, committed or published.
Earlier MPO DMT edits remain separate, including the shared changelog
and migration guide.

## Changes

A cap alone requests boundary MPS for the NetKet spin amplitude factories
and Ising and Heisenberg builders. Eligible dense boundaries default to
the [Jacobi sweep](../docs/api/vmc.md#configuration-dependent-density-matrix-compression).
Explicit choices and uncapped exact references remain available. See
[backend evidence](../docs/development/notes/2026-12-23-netket-spin-default.md)
for support limits and the independent velocity test.

## Validation

The focused CPU Jacobi and sampled midpoint selection passed 13 checks
with the GPU environment's libraries and 13 with the Quimb 1.16 overlay.
The broader overlay run passed 51 checks before the final cap validation
and GPU fallback regression. The focused reruns cover those changes.
All 57 API and layout tests passed in the installed Pepsy environment.
Ruff, skill metadata, catalog, local links and diff whitespace were checked.
The full suite was not run.

The separate examples entrypoint suite had 12 failures before the Pepsy
edits. Eight require newer Quimb compressors. The 1.16 overlay passed 41
and left four bubble-mode failures involving the removed `dmrg1` name
and incompatible block size for `dmrg`. Those paths do not run in this
NetKet experiment.

## GPU experiment

The 98-spin run started from the original t = 0.10 two-gate state with
explicit adaptive χ = 16, all flips and fresh mixed sampling per stage.
The first interval reached t = 0.15 in 548 s with a JAX peak of 5.40 GiB.
Both midpoint updates matched NumPy reconstruction exactly. The next
process validated the saved tensor checksum and started sampling for
t = 0.20. Both steps request the same explicit method across the package
default change. At time 0.10 the independent tangent residual was 27%
on 256 samples from the earlier pilot.
Runtime files and progress are in the ignored sibling folder
`pepsy_examples/DMT/store/netket_tvmc_98_20261222/adaptive_t6_20261223/`.
Check `status.txt`, `run.log`, `results.md` and the live host process.
The t = 6 result and convergence in sample count, shift, time step and
PEPS bond dimension remain unverified.

## Publication checks

The NetKet defaults, tests and guides are grouped separately from the
DMT and open-patch edits. Before commit, the CPU Jacobi and midpoint
selection passed 13 tests and the API and layout selection passed 57.
The long GPU run was paused at t = 0.15. Four later t = 1 runs in
`pepsy_examples/DMT/peps_tvmc/` use a separate analytical CPU driver
with direct canonical compression. Their timings and errors apply to
that implementation.
