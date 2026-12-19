# 2026-12-19 — Sliding PNE API and patch sweep memory limits

`pepsy.bp.sliding_partitioned_expand` now exposes the bounded slab
recurrence for layered NumPy scalar networks. It defaults to uniform
product caps and accepts oblique and higher-rank product modes. The
result reports each solved width, its estimate, and the first width
blocked by the optional live-entry limit. It retains a base-ten scale
through local contractions and the signed recurrence. The full-width
endpoint gives the exact contraction. [API guide](../docs/api/bp.md#sliding-partitioned-expansion)

`PatchContract` checks `max_peak_entries` before dispatching an exact or
CMI contraction. It counts mapped lanes and uses the tree's per-slice
peak for serial slices. The independent `max_frontier_entries` limit
still applies to materialized marginals and probes per input.
[Patch API guide](../docs/api/boundary/sweeps.md#approximate-boundaries)

The [scaling example](../examples/patch_window_scaling.py) now calls both
public APIs. The rank-two PNE ladder reproduced 1.054% and 0.2003% at
widths three and four on 6×5×4 and 1.852% and 0.3478% on 12×5×4. The
eight-leg CMI runs reproduced 0.6962% and 1.532% on those two inputs.

The new regressions compare every tested width with explicit P/Q
enumeration on real and complex networks. They also cover vanished
sectors, a large scale exponent, sliced contractions, invalid geometry,
singular projectors, and budget stops. CPU Torch and JAX checks exercised
the mapped CMI budget. The implementation uses the existing Quimb and
Cotengra contraction interfaces. The core validation environment used
Quimb 1.16.0, Cotengra 0.8.4, Autoray 0.11.0, and Symmray 0.5.0.
