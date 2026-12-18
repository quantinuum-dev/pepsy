# 2026-12-17 — Sliding patches and boundary compression on a scalar grid

The requested network has one tensor per site with only virtual bonds. Here $Z$ is the direct scalar contraction. The earlier [PEPS norm experiment](2026-12-17-sliding-patch-bp-4x5.md) used a different target. Baseline is `develop` at `9ab0b0d`. The two experiment scripts run outside the checkout. This handoff is uncommitted.

## Sliding-window measurements

Use open boundaries, virtual dimension two, and strictly positive entries. Run D1BP with absolute tolerance $10^{-12}$, attach its incoming vectors to cut bonds, and use stride-one rectangles with inclusion–exclusion. For all seven nonuniform 4×5 networks and the all-ones control, the counts agree with Pepsy’s public `loop_cluster_expand` API. The full reference uses a greedy exact contraction and, for Ising tensors, a separate spin transfer matrix.

| Input | D1BP relative error | 3×3 windows | 4×4 windows |
| --- | ---: | ---: | ---: |
| 4×5 random positive, five-seed median | 6.42e-3 | 2.09e-6 | 8.40e-7 |
| 4×5 Ising, $\beta=0.35$ | 1.65e-1 | 2.72e-3 | 1.38e-4 |
| 4×5 Ising, $\beta=0.44$ | 3.58e-1 | 1.46e-2 | 1.13e-3 |
| 8×12 Ising, $\beta=0.44$ | 9.60e-1 | 2.67e-1 | 1.06e-1 |

For every 4×5 window, contracting the exterior into one joint boundary tensor gives a patch estimate within $4.5\times10^{-16}$ relative error. Whole-cut column sweeps are exact for every test to the same tolerance. The 4×5 column boundary has $2^4=16$ entries. The full exact contraction and exact column sweep both finish in under 1 ms on the small grid.

## Compressed column boundaries

Absorb one column into a boundary MPS, compress, and advance without a global BP solve. Two options were tested: QR/SVD truncation and a nonnegative order-$k$ Markov representation. The Markov projection uses a prefix and conditional tables from contiguous $(k+1)$-site marginals, with a bond of dimension at most $D^k$. Its factored version extracts the marginals directly from an MPS and agrees with dense projection at relative tolerance $2\times10^{-12}$. It preserves total mass and the selected marginals, including when some conditioning states have zero weight.

| Ising $\beta=0.44$ | 4×5 relative error | 8×12 relative error |
| --- | ---: | ---: |
| Positive Markov, order one, rank ≤2 | 4.38e-2 | 4.29e-1 |
| Positive Markov, order two, rank ≤4 | 3.17e-3 | 1.12e-1 |
| SVD boundary MPS, rank ≤2 | 1.29e-5 | 2.78e-3 |
| SVD boundary MPS, rank ≤4 | 1.72e-14 | 2.54e-7 |
| SVD boundary MPS, rank ≤8 | 1.72e-14 | 3.14e-12 |

The ordinary SVD is substantially more accurate at the same auxiliary rank on these two grids. Its internal factors can have signed entries. The tiny grids measure compression accuracy and are cheap enough for an exact sweep.

## 5×5 single-layer BP convergence

All five positive random grids at $D=2$ reach residual $10^{-12}$ in 22–25 iterations, with relative scalar errors between 0.012% and 0.98%. For positive Ising at $\beta=0.44$, symmetric and slightly biased starts take 15 and 693 iterations, respectively, and both give 45.5% error. At $\beta=0.65$, those starts reach different fixed points with scalar errors of 91.2% and 53.9%. The exact column sweep, direct contraction, and independent Ising reference agree at relative tolerance $10^{-12}$. See `bp_5x5.py` and `bp-5x5-results.json` in the experiment directory.

## 3D single-layer BP convergence

On open 3×3×2 and 3×3×3 grids at $D=2$ and $D=3$, all 44 D1BP runs reached residual $10^{-12}$. The five positive random seeds per shape and bond dimension took 21–25 iterations. On 3×3×3, the relative scalar errors were 0.017–0.341% at $D=2$ and 0.054–0.107% at $D=3$. On the 3×3×3, $D=3$ Potts test at coupling $0.88$, uniform and biased starts reached different estimates with 78.7% and 71.4% error. Forward and reverse exact frontier sweeps agree to relative tolerance $2\times10^{-12}$. An independent Potts spin transfer agrees within $7.8\times10^{-14}$. See `bp_3d.py` and `bp-3d-results.json` in the experiment directory.

## Fixed BP sweeps and sliding 3D patches

Initialize each directed message by summing the source tensor over its other legs, or supply a slightly biased seed for the Potts stress test. Freeze after 0, 1, 2, 4, 8, or 16 full sequential sweeps. Normalize opposite message pairs on a copy, contract the patches and all nonzero-weight overlaps, and use the inclusion–exclusion product. Tree reductions require a BP fixed point, so the benchmark keeps the overlap contractions explicit. The 3×3×3 cube uses eight 2×2×2 windows or six 3×3×2 slabs with all orientations. These require 27 and 63 nonzero-weight contractions, respectively.

On the five positive random 3×3×3, $D=3$ networks, large-patch median relative error is about $9\times10^{-8}$ from the local seed alone and $2\times10^{-8}$ after either one sweep or a strict solve. On the biased $D=3$ Potts $J=0.88$ cube, the slab errors are 4.31% after two sweeps, 4.42% after four, and 38.8% after a strict solve from the same start. Patch accuracy can depend more on the boundary approximation and loop support than on BP residual. See `early_patch_3d.py` and `early-patch-results.json` in the experiment directory.

The methods are described in the literature on [loop-cluster products](https://arxiv.org/abs/2510.05647), [boundary MPS](https://webhome.phy.duke.edu/~kotwal/tensorNetworks/RomanOrus_AnnalsOfPhysics_2014.pdf#page=29), and [partitioned expansions with higher-rank projectors](https://arxiv.org/abs/2512.10910).

Scripts and raw measurements are in `/tmp/pepsy-positive-scalar-patches-20261217/`.
