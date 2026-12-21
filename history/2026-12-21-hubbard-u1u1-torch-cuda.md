# 2026-12-21 — Periodic Hubbard replay with U(1) × U(1) on Torch CUDA

- Scope covers correctness and replay time for the spinful 1D Hubbard ring.
- Baseline `48d6f09f` on `develop`. These measurements predate
  [fusion-path reuse](2026-12-21-packed-charge-path-reuse.md).

## Setup

The half-filled tests start from the alternating up/down product state with
$N_\uparrow=N_\downarrow=L/2$. The hopping amplitudes are $t_\uparrow=1$
and $t_\downarrow=0.73$, with $U=3$ and
$(\mu_\uparrow,\mu_\downarrow)=(0.17,-0.11)$. The periodic bond carries a
Peierls phase of $0.38$ radians. Two Strang steps of length $0.19$ each
apply an onsite half step, even-bond half step, odd-bond full step, even-bond
half step, and onsite half step. Each step contains $7L/2$ gates.

The device was an NVIDIA RTX A5000. The environment used Torch
`2.14.1+cu126`, Symmray `0.5.0`, and Quimb `1.15.0`. All replay blocks
were CUDA complex128. `MpsOptimizer` used the greedy contraction optimizer.
The wall time synchronizes CUDA before and after `MpsOptimizer.run()` and
includes the initial contraction and gate replay.
Gate and optimizer construction, observables, and reference calculations
were outside the timed interval. Peak allocation is the increase in Torch
CUDA allocated memory during that interval.

The independent reference enumerates the two fixed particle numbers and
applies each hopping rotation with site-major Jordan–Wigner signs. The
state-vector error removes one global phase. Energy per site, doublon
density, separate spin populations, and the seam hopping energy are checked
independently. Larger state vectors are compared directly in the fixed
sector by translating the fused charge index into Fock ordering.

## Half-filled ring

Timing values are medians of three runs through 10 sites. The larger rows
are single-run measurements. Native `exact-batch` uses the existing
Symmray fallback to `exact`.

| Sites | Sector dimension | Gates | `exact` | `exact-batch` | `exact-charge` | `exact-batch-charge` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 36 | 28 | 0.0291 s | 0.0287 s | 0.0361 s | 0.0301 s |
| 6 | 400 | 42 | 0.228 s | 0.221 s | 0.158 s | 0.328 s |
| 8 | 4,900 | 56 | 4.11 s | 3.95 s | 0.486 s | 0.814 s |
| 10 | 63,504 | 70 | — | — | 4.91 s | 15.36 s |
| 12 | 853,776 | 84 | — | — | 8.75 s | 49.32 s |
| 14 | 11,778,624 | 98 | — | — | 53.06 s | — |

At eight sites, packing reduced the live state from 4,900 one-entry blocks to
one block with 4,900 entries. The CUDA peak above the pre-replay allocation
was 2.01 MiB in native exact replay, 0.80 MiB in `exact-charge`, and 1.40 MiB
in `exact-batch-charge`. The 12-site peaks for the packed modes were
50.34 MiB and 62.93 MiB, respectively. The two-site window in
`exact-charge` was faster than the four-site window in
`exact-batch-charge` across the six- to 12-site cases.

The 14-site `exact-charge` run peaked at 698.26 MiB above the pre-replay
allocation. Its state-vector error was $7.30\times10^{-16}$. The energy per
site differed by $8.76\times10^{-14}$ and the seam hopping energy differed
by $1.37\times10^{-14}$. Across the benchmark, the largest state-vector
error was $1.18\times10^{-15}$.

## Additional checks

- All four modes matched the reference for a six-site alternating
  doublon/empty input and a six-site input with three up and two down
  fermions. Both circuits reversed the seam endpoints and changed the sign
  of its Peierls phase. The odd-particle result retained native charge
  `(2, 3)`, in down/up order.
- At four sites, Torch differentiated a weighted state probability through
  three steps with respect to the seam flux. The four exact modes returned
  derivatives that agreed within $4.2\times10^{-17}$. The difference from
  the five-point Jordan–Wigner finite difference was $1.33\times10^{-12}$.
