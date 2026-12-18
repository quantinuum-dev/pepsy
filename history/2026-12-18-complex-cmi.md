# 2026-12-18 — Complex CMI patch sweeps

- Scope — support dense complex amplitudes in individual and batched
  PatchContract CMI sweeps. Baseline `develop` at `9b32449`.

Complex CMI uses a phase-sensitive conditional Schmidt projection. Fixed
and adaptive covers share the existing patch schedule, batch grouping and
frontier budget. The real route keeps its probability-based marginals.
See the [patch API](../docs/api/boundary/sweeps.md#complex-cmi-boundaries) and
[numerical notes](../docs/development/notes/complex_cmi.md).

Three complex128 inputs over 997 four-tensor windows on a shuffled graph
with 1,000 tensors and 1,109 bonds matched an analytic factorized reference
to $1.97\times10^{-14}$ maximum relative error. The NumPy CPU run took about
3.1 s with a batch size of two and a 4,096-entry frontier cap. The reported
peak of 416 entries covered contraction trees across lanes.

Regression coverage includes phase-sensitive adaptive covers, direct SVD
reconstruction, zero slices, separated real and complex lanes, support masks,
frontier budgets and Torch and JAX gradients at a resolved spectrum.
The focused patch, BP, and API suite passed 190 tests with 29 skips. The CPU
Torch and JAX environment passed 56 patch tests with 18 Symmray skips. Ruff
and `git diff --check` passed.

The [flat PEPS benchmark](2026-12-18-complex-flat-peps-benchmark.md) compares
complex CMI with exact contractions, an independent SVD sweep, and D1BP.
