# Pauli DMT trajectory monitoring and numerical changes

This follow-up implements the [stability review](2026-12-24-dmt-stability-performance.md)
on the working tree at `d361b020`. [Usage](../../api/optimizers/pauli_dmt.md#monitor-a-trajectory)
includes sampling cadence and interpretation.

## Numerical checks

- **Monitoring.** The lifetime summary advances on successful gates.
  It counts a transfer once and records split extrema across all its bonds.
  Positivity labels have no effect on truncation. Replaying the review's
  eight-site circuit at five caps gave 280 accepted gates. Each split
  distance and the sampled purity agreed with independent dense values
  within 1e−10. At χ = 32 the first sampled loss occurred at gate 13,
  with 34 losses in 56 samples. At χ = 64 there were two, first at gate 34.
  The four-site weak-pivot outlier with purity above 62,500 was flagged
  even though both measured RDMs had positive spectra. Evolution continued.
- **Scaling.** A long density preparation periodically extracts a binary
  factor before QR can quantize the center. For external exponent $e$
  and $N$ sites the split distance is

  $$
  {\color{blue}d_{\mathrm{HS}}} =
  2^{N/2+{\color{purple}e}}\|M-A\|_F.
  $$

  This is a physical distance at unit Pauli weight. Normalized samples
  cancel the external factor. Snapshot cores share integer powers that
  sum to $e$, invalidating their one-center gauge. For the 150-site
  weighted product, NumPy complex64 trace improved from 0.964901 to
  1.0000005 and purity from 1.23714 to 1.0000042. Torch and JAX CPU
  adjacent identity gates gave trace and purity within 5e−6 of one.
  [Regressions](../../../tests/test_pauli_dmt_tiers.py) include 192 sites,
  subnormal input, standalone compression and a lossy absolute-cutoff
  check with 160 extra mixed sites. Scaling cannot recover data already
  lost in the input.
- **Feasible seeds.** On the coupled four-site fixture without a reserve,
  comparing the resolved partial completion with zero fill and the paper
  seed reduced the Frobenius error from 0.02333 to 0.02108 at χ = 7
  and 0.02171 to 0.01950 at χ = 8. Both triples remained protected.
  Unresolved pivots can require extra SVDs. There is no general
  monotonicity guarantee.

## Timing and compatibility

**Adopt** NumPy real division into the two component views of one output
for matching complex arrays. Other backends retain their own dispatch.
The [compatibility review](2026-12-24-dmt-review.md#compatibility) applies.
Rechecked Quimb 1.15.0 `array_split` and Autoray 0.11.0 `do` signatures.
No changes to registrations, package versions or dependency requirements.

Compared the complete working tree with a copy from immediately before
this pass. Each experiment ran the [benchmark](../../../examples/pauli_dmt_benchmark.py)
on one pinned CPU, one BLAS thread and NumPy 2.5.2. Two batches of five
warmed samples per version ran in new, previous, previous, new order.
All eight medians decreased in both experiments. The second run gave
the following medians in milliseconds. Other CPU tests ran concurrently.

| Workload | float64 before → after | complex128 before → after |
| --- | ---: | ---: |
| 1D compression | 200.6 → 178.6 | 319.1 → 284.7 |
| 2D compression | 447.2 → 421.3 | 840.2 → 775.7 |
| 1D evolution | 129.2 → 118.1 | 201.1 → 169.9 |
| 2D evolution | 237.3 → 226.3 | 471.6 → 436.9 |

Trace and cap checks passed. Independent compression RDM errors were
below 1.8e−14. The same 5×6 gate from the review at χ = 80 took 161.9 ms
with default checks, 166.2 ms with overlap, 173.1 ms with overlap and two
sampled RDMs, and 202.6 ms with overlap and full error measurement.
The four outputs had identical core values. This single-gate timer excludes
construction and the optional initial trace. GPU behavior is unverified.
