# 2026-12-17 — Sliding BP patches on a 4×5 PEPS

Benchmarked exact patch interiors with converged D2BP boundaries on an open 4×5, bond-dimension-two PEPS. The baseline is `develop` at `9ab0b0d`. This uncommitted handoff records an experiment through existing APIs.

## Setup

- Five pairs of random real PEPS share entry magnitudes. Each nonnegative member uses the absolute values of its signed partner. Two homogeneous positive PEPS encode the square-lattice Ising Gibbs amplitudes at $\beta=0.35$ and $0.44$.
- As a uniform control, setting every tensor entry to one gives the product-state squared norm $2^{82}$. BP and both sliding-window estimates agree with this value to relative tolerance $10^{-12}$.
- Use fixed-point D2BP, full intersection closure, and the loop-cluster product formula. Compare all connected supports through three and four sites, all translated square windows with stride one, generalized loop regions through nine sites, and the explicit excited-bond series through nine bonds.
- The three-site cutoff has 70 connected triples and agrees with BP. The four-site cutoff has 161 connected four-site regions and agrees with the 12-plaquette product. The six 3×3 windows need 15 nonzero-weight contractions. The two 4×4 windows need three, including their 4×3 intersection.

## Measurements

Relative errors in the squared PEPS norm. Random entries use the median across five seeds per group.

| Method | Signed random | Nonnegative random | Positive Ising, $\beta=0.35$ | Positive Ising, $\beta=0.44$ |
| --- | ---: | ---: | ---: | ---: |
| BP | 1.04e-1 | 3.05e-3 | 1.65e-1 | 3.58e-1 |
| All connected through 3 sites | 1.04e-1 | 3.05e-3 | 1.65e-1 | 3.58e-1 |
| All connected through 4 sites | 2.03e-2 | 1.14e-4 | 2.74e-2 | 9.29e-2 |
| Sliding 3×3 | 9.14e-3 | 1.75e-6 | 2.72e-3 | 1.46e-2 |
| Sliding 4×4 | 2.65e-3 | 7.14e-8 | 1.38e-4 | 1.13e-3 |

After the shared BP solve, the window corrections take median wall times of 12.2 and 5.1 ms. The nine-site generalized-loop calculation takes 592 ms across the four cases where it was run and improves on the 3×3 error in all four. The nine-bond edge series takes 2.72 s at that cutoff. The full exact contraction takes 1.0 ms, so this grid favors exact contraction for speed.

## Exact boundary messages

Column blocking forms a chain. At each cut, retain the joint message over the four ket/bra bond pairs (256 entries at $D=2$). Its result agrees with the full exact contraction to a maximum relative difference of $5.7\times10^{-16}$ and takes a median of 1.81 ms. Independent Ising transfer-matrix norms agree at relative tolerance $5\times10^{-12}$. The relative Frobenius residual of the best product across a top-two versus bottom-two grouping of the central message is 0.238 at $\beta=0.44$, consistent with appreciable correlations across that cut. All D2BP runs met an absolute residual of $10^{-12}$.

[Loop-cluster expansion](https://arxiv.org/html/2510.05647), [Evenbly’s loop series](https://arxiv.org/abs/2409.03108), [weighted trace gauge](https://arxiv.org/abs/1801.05390), [higher-rank projectors in PNE](https://arxiv.org/abs/2512.10910).

The benchmark script, JSON measurements, and plot are under `/tmp/pepsy-patch-bp-4x5-20261217/`. Runs used Python 3.12.16, Quimb 1.16.0, Cotengra 0.8.4, NumPy 2.5.5, greedy contraction paths, and one BLAS thread.
