# Pair RDM reporting cost

Pair-only inventories reuse the right endpoint contraction for each ending
site. For each starting site, the open left contraction advances through
the requested endings. The intervening trace maps and logarithmic scaling
match the general region contraction. Mixed-width inventories continue to
use the general path.

The 4×4 periodic Ising example measured all 120 pairs at bond cap 8 for 64
gates on two CPU threads with Torch complex128. After a warm-up, the old
and shared pair contractions ran twice each in alternating order. Times
are medians, summed over the gate intervals in one period.

| Reporting path | Interval updates (s) | RDM panels (s) | Global difference (s) |
| --- | ---: | ---: | ---: |
| Disabled | 1.939 | — | — |
| Previous | 5.063 | 2.754 | 0.079 |
| Shared pairs | 3.237 | 0.956 | 0.077 |

All three settings matched their gate-by-gate collective moments within
`1e-12`. Timing covers the target reports. The separate exact-trajectory
readout was sampled once at period end. Its corrected statevector–MPO
overlap agreed between gate and period sampling to `2e-12`.

Validated with Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Symmray 0.5.1.dev5+g2105c828f, and Torch
2.14.1+cu126. The change reuses existing reshape, transpose, and matrix
multiplication operations. The CuPy QR case fails on the published baseline
because its device object is unhashable in the Autoray namespace cache.
