# 2026-12-11 — Adaptive DensityFit gate batches

- Scope — Batch gates using the local replay fidelity at bond cap $4\chi$
  and use the MPS chain to schedule commuting gates.
- Branch and baseline — `develop` at `de5d5cc`.
- Commit status — Working tree.

[`DensityFit.run_adaptive`](../docs/api/fitting/local.md#adaptive-gate-batches)
accepts gates until a trial compression misses the threshold, fits the
accepted reference, and retries the pending gate from the fitted MPS.
The optional mountain schedule can move disjoint gates and exactly
diagonal overlapping gates. It retains the circuit unitary.

The [benchmark note](../docs/development/notes/2026-12-11-density-fit-adaptive-gates.md)
compares exact one-step results. Mountain ordering saved one fit on each
of the 4×4 and 5×5 samples. The whole-block fit had lower final errors at
the sampled optimizer budget.

The DensityFit target, MPS layout, normalization, and API suites passed
243 tests with three JAX CUDA skips. Separate direct adaptive checks
passed on Torch CPU, JAX CPU, and CuPy CUDA. Ruff and the Git whitespace
check passed. A full-suite attempt stopped at a CuPy trajectory batching
test that also failed on the baseline checkout.

The follow-up review reproduced a wide-gate replay failure with custom
MPS site tags on both the baseline and adaptive paths. Exact sub-MPO
factorization now inherits those tags so the compressor groups both
networks on the same physical sites. Regressions compare dense adjoint
evolution for whole-block and adaptive replay in both modes. The retry
regression now makes a skipped or duplicated gate visible in the final
bond-one state. The updated focused selection passed 247 tests with
three skips. Fifty randomized forward and adjoint schedules agreed with
dense evolution.

Both whole-block and adaptive gate replay now pass the one-site DMRG
settings explicitly to `MpsOptimizer`. The adaptive regression checks the
`guess-src` initializer and block size on every trial. The default replay
and adaptive selection passed 12 focused tests.

Adaptive replay now defaults to a batch infidelity budget of $10^{-6}$
using one minus the product of the local compression fidelities. A
regression with two losses of $6\times10^{-7}$ verifies that replay splits
the batch and resets the budget. Thirteen focused tests passed. The saved
4×4 input completed in five input-order batches and four mountain-order
batches with one-site DMRG replay. Every accepted batch met the budget.
