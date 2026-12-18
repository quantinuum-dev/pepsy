# 2026-12-18 — Cost of connected-region cutoffs for BP and CMI

- Scope — compare the connected-region cutoff on flat open chains and square
  grids. Use one converged set of D1BP messages per input.
- Branch and baseline — `develop`, `2c0c1a6`. Benchmark notes only.

The benchmark uses float64 and one BLAS thread. Region enumeration, the D1BP
solve, the first call on each plan, and subsequent calls are timed separately.
Warm patch timings reuse the geometry and contraction paths. BP timings also
reuse the messages. The numerical references use direct exact greedy trees.
The environment used Quimb 1.16.0 and Cotengra 0.8.4.

## Why the cutoff affects the two methods differently

`from_connected_regions(tn, L)` enumerates all connected supports through
size $L$, starting with singletons. BP contracts the regions with nonzero
inclusion–exclusion coefficients. Their count can exceed the input region
count when disconnected intersections contribute.

CMI consumes each tensor when first seen. With this factory, the singletons
absorb the whole network and the later regions perform no marginal
contractions. Increasing $L$ adds region generation and traversal overhead
while the sweep and its numerical result stay the same. To tune CMI, change
the absorption schedule and shared indices on the resulting cut.

## Open chain, 32 sites at D=3

There are $NL-L(L-1)/2$ candidate intervals for $N$ sites and $L\le N$.
For $L\ge2$ the nonzero BP coefficients on the chain are the length-$L$
windows and their length-$(L-1)$ overlaps. Contracting them independently
costs roughly $O(NLD^2)$ when $L$ is small compared with $N$. The exact
left-to-right sweep needs $O(ND^2)$ work and one length-$D$ frontier.

| L | Input intervals | BP jobs | BP warm ms | CMI jobs | CMI warm ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 32 | 8.65 | 32 | 3.59 |
| 3 | 93 | 59 | 19.38 | 32 | 3.51 |
| 6 | 177 | 53 | 21.62 | 32 | 3.52 |
| 12 | 318 | 41 | 21.55 | 32 | 3.49 |
| 20 | 450 | 25 | 16.01 | 32 | 3.45 |

All estimates agreed with exact to relative tolerance 3e-10. The BP solve
took 7.5 ms. The exact greedy tree took 0.39 ms to plan and 0.31 ms to apply.
At $L=20$ enumeration took 1.50 ms and the first BP patch call took 64.4 ms.

## Same connected regions on a 6×6 D=2 open Ising grid

| L | Input regions | BP jobs | First BP call | Warm BP call | BP relative error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36 | 36 | 19 ms | 16 ms | 62.5% |
| 2 | 96 | 96 | 62 ms | 57 ms | 62.5% |
| 3 | 244 | 294 | 263 ms | 226 ms | 62.5% |
| 4 | 625 | 831 | 973 ms | 814 ms | 22.9% |
| 5 | 1,649 | 2,895 | 4.37 s | 3.45 s | 22.9% |
| 6 | 4,465 | 9,729 | 20.7 s | 13.6 s | 9.81% |

The D1BP solve cost 9.5 ms. At $L=6$ the input supports took 9.2 ms to
enumerate. A separate timing put the first construction of the cached
inclusion–exclusion geometry at about 4.8 s. The first BP call also plans
the region contractions. The 2×2 BP-window cover gave the same
result as all $L=4$ connected regions on this network, with 81 jobs in
62 ms warm. The 2×3 cover gave 16.6% error with 63 jobs in 65 ms.

CMI on the same region lists took about 9.6–9.9 ms warm for every $L$. It
had 36 absorption steps, 71 contraction jobs, and 61.9% relative error
throughout. The exact greedy path took about 0.75 ms to plan and 0.59 ms
to reuse.

## Full-column CMI on the Ising grid

These sweeps slide at stride one across the columns. The first window
absorbs all its columns and future windows absorb one new column each.

| Window | Shared cut bonds | Marginal jobs | Warm ms | Relative error |
| --- | ---: | ---: | ---: | ---: |
| 6×1 | 2 | 11 | 3.05 | 0.893% |
| 6×1 | 4 | 11 | 3.08 | 0.0245% |
| 6×2 | 2 | 9 | 2.78 | 0.820% |
| 6×2 | 4 | 9 | 2.77 | 0.0235% |
| 6×3 | 2 | 7 | 2.54 | 0.633% |
| 6×3 | 4 | 7 | 2.57 | 0.0182% |

For a 10×10 open square, the factory generates 2,137 connected supports
through $L=4$, 18,889 through $L=6$, and 188,607 through $L=8$. These are
geometry counts rather than timed BP contractions at that size.

## Positive-random 6×6 check at D=3

On seed 17, D1BP took 69.7 ms. The connected-region counts matched the Ising
grid. Warm BP patch times were 230 ms at $L=3$, 815 ms at $L=4$, 3.49 s
at $L=5$, and 13.62 s at $L=6$. The $L=6$ relative error was 1.23e-5.
CMI using the connected-region list had 0.233% error in about 10 ms for
every tested $L$. On a 6×1 column sweep with four shared cut bonds, CMI
reduced the error to 8.52e-7 in about 3.4 ms warm. The direct greedy
reference took 0.74 ms warm.

Reproduction scripts and JSON records are in
`/tmp/pepsy-connected-cost-20261218/`.
