# 2026-12-18 — Sliding graph windows and CMI batches

- Scope — four-tensor windows on irregular graphs, CMI frontier limits,
  and fixed and adaptive CMI batching through the public patch API.
- Baseline — `develop` at `d201620` with the irregular-patch changes in
  [the preceding handoff](2026-12-18-irregular-patch-contraction.md).

Graph windows slide along a weighted-cut order, or an explicit tensor-ID
permutation. Scalar BP uses them as an overlapping cover. Exact and CMI
sweeps absorb each tensor once. The optional frontier limit preflights the
boundary marginals and CMI probe outputs per input. See the [patch API](../docs/api/boundary/sweeps.md).

The CMI sweep preserves shared indices across each cut and renames support
auxiliaries that would collide with future bonds. Adaptive CMI scores probes
in batches, splits lanes by their chosen covers and joins compatible lanes
again. Preset native paths reuse mapped kernels across matching cut layouts.
Fixed-cover JAX tracing remains supported.

## Validation

- A seeded, shuffled irregular graph with 1,000 tensors and 1,109 bonds used
  997 four-tensor windows. Three NumPy CMI lanes, split into chunks of two
  and one, matched an analytic factorized reference to relative error
  $1.3\times10^{-14}$ in about 1.8 s on CPU. Torch CPU matched to relative
  error $1.1\times10^{-14}$ in about 1.4 s, with 3,440 mapped tree cache hits
  and 484 distinct trees.
- On the 1,000-tensor graph with 1,500 pairwise bonds from the
  [preceding benchmark](2026-12-18-irregular-patch-contraction.md), the CMI
  limit of 65,536 entries per input caught a 131,072-entry marginal at step
  41 before dispatch. Scalar BP on its 997 four-site windows converged in six
  iterations with 1,993 weighted terms in about 2.8 s.
- Regressions exercise graph windows, budget checks, exact batching,
  overlapping hyperedges, local support auxiliaries, adaptive lane selection
  and regrouping, and fixed-cover JAX compilation and gradients. The final
  review also covered signed CMI supports and fractional lane exponents on
  integer Torch results.
- The focused patch, BP, and API selection passed 184 tests with 24 skips.
  The Torch and JAX CPU environment passed 45 patch tests with 18 Symmray
  skips. After the review fixes, the focused selection passed 184 tests with
  25 skips and the targeted Torch and JAX run passed all 10 tests. Ruff and
  `git diff --check` passed.
