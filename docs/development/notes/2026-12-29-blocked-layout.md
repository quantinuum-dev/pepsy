# Blocked MPS layouts and CUDA measurements, 2026-12-29

These checks extend the [earlier comparison](2026-12-29-blocked-review.md).
Both additions to the [blocked solver workflow](../../api/optimizers/blocked_mps.md)
are opt-in. The layout experiment uses NumPy. The shorter Torch probes
isolate SVD placement.

## Geometry and accuracy

The [layout search](../../../examples/ccs_layout.py) starts from the
example order and uses absolute couplings alone. For a cut after
block $k$, let $C_k$ contain the interactions across the cut. We minimize

$$
\sum_k \left({\color{blue}\sum_{(i,j)\in C_k}|J_{ij}|}\right)^2 .
$$

Squaring penalizes concentrating many strong couplings on one bond.
The search moves whole blocks. On a cylinder it also tries every cyclic
start and permutation of the contiguous groups of sizes 3, 3 and 2 in
one ring. On diamond it can exchange two spins in different blocks and
tries a second start from the weighted graph Laplacian when its second
eigenvector is unique up to sign. Dimer pairs stay intact. Their order
can depart from [Appendix D.2](https://arxiv.org/pdf/2612.39709v2#page=14).
Each pass takes the best strict improvement, with at most 100 passes
per start. The proxy gives no bound on the final correlation error.

Each cell below is a percentage error against the distinct upper-triangle
reference pairs in [Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19)
for seed zero. All runs used ADV1, spin-flip symmetry, complex64 evolution
and double readout. The ordinary cutoff is $10^{-7}$ at both hard caps.
Adaptive runs at cap 128 used a working cap of 16 and tolerance $10^{-6}$.
Input 32 and weighted 128 come from the earlier comparison. Paper 128
comes from [Table IV](https://arxiv.org/pdf/2612.39709v2#page=18).

| Case | Input 32 | Balanced 32 | Weighted adaptive 128 | Balanced adaptive 128 | Balanced ordinary 128 | Paper 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cylinder 2 ns | 62.131 | 34.442 | 8.828 | 9.827 | 10.584 | 11.267 |
| Cylinder 7 ns | 36.294 | 27.343 | 7.911 | 7.603 | — | 4.919 |
| Cylinder 20 ns | 8.953 | 6.332 | 0.807 | 0.782 | 0.631 | 0.672 |
| Diamond 20 ns | 16.730 | 9.485 | 2.031 | 0.657 | 0.456 | 0.456 |
| Dimer 20 ns | 12.338 | 10.886 | 1.078 | 1.037 | 1.324 | 1.032 |

Balanced blocks improved every seed-zero case at cap 32. At cap 128
with the adaptive settings they improved four of five cases over
weighted placement. Weighted placement retained the smallest 2 ns
error. On the 7 ns cylinder, the adaptive result still exceeds the
paper by 2.684 percentage points. We measured that case at cap 128
only with adaptive settings.

The ordinary balanced diamond error was 0.455884%, matching the
paper to its printed precision. For dimers the published order gave
1.046% at the ordinary cutoff, better than the reordered 1.324%.
Keep the original order for direct dimer comparisons. We have no
author-supplied cylinder or diamond orders. These are seed-zero
checks, and layout choices were explored on this seed.

## Checks beyond seed zero

The [independent simulations](https://github.com/IraitzM/CCS-experiments/tree/bcf19f0773102abf33f58bdcb008220c8afa558b/results/mps)
supply rank-128 predictions $x$ and a reported relative error $e$.
For seeds 1 through 4 the first two columns average
$100\,\|y-x\|/\|x\|$ for each rank-32 prediction $y$ with ordinary
cutoff. These measure agreement between simulations. The
[King archive](https://zenodo.org/records/14063693) remained unavailable,
so the full Table III mean errors are unverified.

| Case | Input distance | Balanced distance | Closer to $x$ | Balanced wins under bound | Input wins under bound | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cylinder 2 ns | 68.083% | 44.384% | 4/4 | 4 | 0 | 0 |
| Cylinder 7 ns | 37.245% | 36.402% | 2/4 | 2 | 1 | 1 |
| Cylinder 20 ns | 9.136% | 9.186% | 3/4 | 3 | 1 | 0 |
| Diamond 20 ns | 19.332% | 12.842% | 4/4 | 3 | 0 | 1 |
| Dimer 20 ns | 16.433% | 14.477% | 3/4 | 3 | 1 | 0 |

The final columns assume $e=\|x-r\|/\|r\|$ for the same unknown
reference $r$ and $e<1$. Completing the square gives
$c=x/(1-e^2)$ and $\|r-c\|=e\|c\|$. For input $a$ and balanced $b$,
the difference $\|a-r\|^2-\|b-r\|^2$ lies in

$$
{\color{blue}\|a-c\|^2-\|b-c\|^2}
\ \mathbin{\pm}\ {\color{purple}2e\|c\|\,\|a-b\|}.
$$

A strictly positive interval favors balanced, a strictly negative one
favors input. We checked all 25 file hashes and the five seed-zero
scores as in the [independent comparison](2026-12-29-blocked-review.md#independent-comparison).
Of the 20 held-out comparisons, 16 moved closer to the independent
simulation. Under the shared-reference assumption, 15 favored balanced,
three favored input and two were inconclusive. The mean distance rose
slightly on the 20 ns cylinder.

All 60 full anneals respected their rank caps and passed
the three-spin G1, zero Z, unit diagonal, symmetry and positive
semidefinite ZZ checks within $10^{-10}$. The largest absolute
squared-norm deviation from one was $2.18\times 10^{-5}$. Replaying diamond at
rank 32 through the final CLI reproduced the exploratory Z and ZZ
arrays exactly.

## SVD placement

The small probe starts two independent plus states on cylinder seeds
0 and 1 using the original layout. It runs four intervals of 0.005 ns
from 0.75 ns on the 2 ns schedule. The other probes start two fresh
plus states with balanced layouts on each geometry and run six intervals
of 0.025 ns from 8 ns on the 20 ns schedule. The initial states differ
from full anneals. Each probe includes gate generation, propagation
and readout after a one-step warmup, with synchronization at both ends.
Timings exclude simulator construction and preparation. The small row
reports medians over three runs. Each larger row is one observation on
a shared RTX A5000 and Xeon W-3375 with one host linear algebra thread.

| Probe | Torch CPU | CUDA gesvd | CUDA with CPU SVD | Speedup over gesvd | Max hybrid pair difference from CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cylinder 32 | 2.59 s | 13.29 s | 6.12 s | 2.17× | 1.48e-6 |
| Cylinder 128 | 33.13 s | 47.83 s | 24.85 s | 1.93× | 5.08e-5 |
| Diamond 128 | 43.30 s | 54.70 s | 31.95 s | 1.71× | 5.71e-4 |
| Dimer 128 | 49.63 s | 77.76 s | 38.60 s | 2.01× | 2.01e-4 |

CPU alone won the small comparison. At cap 128 both seeds reached
the cap on all three geometries. The hybrid runs were 1.29–1.36×
faster than Torch CPU in these windows. They used full thin CPU SVDs
with the same truncation rule. Floating point differences can change
a later split. The largest absolute pair difference from CUDA gesvd
was 0.000987 on diamond. None of these timings measures the speedup
of a full GPU anneal.

## Reproduction and dependency decisions

Follow the [data instructions](2026-12-29-coherent-cores.md#reproduction).
Use the following commands for a complete rank-32 run and a single
seed with the adaptive settings. Omit both adaptive flags for the
ordinary rank-128 cutoff. Use separate output directories for different
settings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --chi 32 \
    --balanced-blocks --diagnostics-only --pdf "$DATA/paper.pdf"
python -m examples.ccs_blocked_mps "$DATA" --name diamond --duration 20 \
    --symmetry --chi 128 --balanced-blocks --adaptive-chi 16 \
    --adaptive-tolerance 1e-6 --pdf "$DATA/paper.pdf"
```

The [dependency audit](2026-12-29-blocked-mps.md#dependency-decisions)
applies to this unchanged environment.

- **Adopt** Torch packing, differentiable transfers and the existing
  Autoray thin SVD dispatch on the CPU. QR, state storage and readout
  stay on the simulation device. The two sectors still compete for
  the same cap within each instance. Tests cover dense and native
  Symmray paths, an empty retained sector, scoped CPU drivers, device
  placement, gradients and resuming per-seed layouts.
- **Defer** padded GPU Gram and QR reductions. Exploratory versions
  produced a large pair discrepancy or a failed factorization.
  The default device SVD path continues to use the registered driver.
