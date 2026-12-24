# Gram pruning and Evenbly's seven-cut expansion · 2026-12-23

**Gram pruning beat seven-cut PNE on the critical Ising scalar at
$K=1536$ and above among the tested budgets.** The first winning point
took about 25 times as long. On the AKLT norm, PNE was more accurate at
every tested budget. For these sizes a cached exact contraction was
already competitive with PNE.

## Comparison

Evenbly, Gray and Chan's [Figs. 13–14](https://arxiv.org/pdf/2512.10910#page=10)
compare partitioned network expansion (PNE) and SVD on a finite $5\times4$
grid with $\chi=16$. The [loop-series paper](https://arxiv.org/abs/2409.03108)
uses infinite PEPS for its main benchmarks. Here **loops 8** is Pepsy's
finite, degree-eight loop series on the same graph as the other methods.

The [driver](../../../examples/sparse_frontier/evenbly.py) uses the seven
bonds in Fig. 13(a). For normalized incoming BP pairs, let $P_j$ be the
rank-one edge projector and $Q_j=I-P_j$. With $Z[\cdot]$ denoting the
contraction with the indicated edge insertions,

$$
Z={\color{blue}\sum_{j=1}^7 Z[Q_1\cdots Q_{j-1}P_j]}
  +{\color{purple}Z[Q_1\cdots Q_7]} .
$$

PNE keeps the blue sum. A contribution is omitted only when all seven
selected bonds are excited together. Gram pruning can discard a
contribution at any cut. Its [local energy criterion](../../api/boundary/sweeps.md#bp-guided-frontier-experimental)
measures how efficiently coordinates represent two adjacent tensors.

## Measured results

Each entry gives absolute relative error $|Z_{\rm approx}/Z-1|$,
**as a fraction**, then median warm evaluation time in milliseconds.
Three timing repeats for each fixed model. For random tensors the
error is the median over 100 inputs. Exact scalar references use
cached Cotengra paths. Common BP setup is separate.

| Method | Critical Ising | AKLT norm | Signed random |
| --- | ---: | ---: | ---: |
| Exact | 0 / 43 | 0 / 37 | 0 / 43 |
| BP | 0.738 / 2 | 0.471 / 2 | 0.00153 / 2 |
| Loops 8 | 0.393 / 401 | 0.131 / 351 | 1.57e-5 / 323 |
| PNE, seven cuts | 1.66e-5 / 47 | 3.78e-8 / 44 | 3.25e-10 / 44 |
| Slab SVD, rank 16 | 2.22e-16 / 30 | 2.02e-9 / 34 | 6.54e-6 / 36 |
| Gram 256 | 1.19e-3 / 256 | 2.48e-2 / 285 | 5.04e-4 / 253 |
| Gram 1024 | 3.80e-5 / 838 | 2.39e-3 / 985 | — |
| Gram 1536 | 1.13e-5 / 1185 | 1.14e-3 / 1350 | — |
| Gram 2048 | 4.48e-6 / 1206 | 6.04e-4 / 1713 | — |
| Gram 4096 | 2.84e-7 / 2157 | 9.60e-5 / 3087 | — |

Median D1BP setup was 24, 103 and 38 ms respectively. Exact and SVD
do not require this solve. Timings exclude path search and model
preparation. The PNE driver factors each active projector into two
caps to exploit the cut, and caches a separate tree for each term.
Gram includes rotation, reverse tables and forward selection.
A $K=4096$ sweep can generate 1,048,576 branches before merging on this
grid. This is an accuracy comparison with measured costs, without a
matched memory or time budget.

**Local concentration.** Average the fraction
$\sum_{i=1}^3\lambda_i/\operatorname{tr}G_e$ over the 31 bonds.
The top three of 15 directions captured 98.8% on Ising, 80.2% on AKLT
and 26.8% on signed seed zero. This is consistent with the observed
advantage of a small basis on Ising. The fraction gives no error bound.

**Additional PEPS check.** Replacing the tensors by fused $D=3$ PEPS
norms gives $\chi=9$. On 12 held-out seeds per family the median errors
were as follows. These are separate inputs from the
[earlier 4×4 experiment](2026-12-23-patch-bp-frontier.md).

| $5\times4$ norm | Loops 8 | Gram 256 | Gram 1024 | PNE |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 2.76e-7 | 3.04e-7 | 1.45e-8 | 1.11e-15 |
| Lognormal | 2.12e-4 | 2.04e-4 | 2.82e-5 | 7.33e-9 |

The uniform PNE estimate is at numerical precision. PNE had smaller
absolute error than Gram on all 24 norms and on all 100 signed inputs
at $K=256$.

## Assumptions and checks

- The Ising block contains $4\times4$ critical spins with a symmetric
  square-root edge factorization. The AKLT block contains $2\times2$
  spin-two sites with a virtual spin-half symmetric projector. Both
  use homogeneous symmetry-preserving BP caps on the exterior per
  [Appendix A](https://arxiv.org/pdf/2512.10910#page=15). A polarized
  exterior defines a different finite target.
- Ising and AKLT BP and PNE errors agree with Fig. 14 to plot precision.
  Our Ising slab SVD reached roundoff, which differs from the paper's
  plot. Its first discarded singular value was about $1.58\times10^{-9}$
  of the leading one. The cause of the discrepancy remains unresolved.
  Signed entries were independently uniform on $[-0.8,1.2]$ at each
  site's actual degree with seeds 0–99. This gives smaller errors than
  the published random panel, including for BP. The sample set is local.
- For the two fixed models and signed seed zero, the individual PNE
  terms agreed within $8\times10^{-15}|Z|$ with `partitioned_expand`
  after restoring the shared normalization. Including the all-$Q$
  residue recovered the exact scalar to the same tolerance.
  [Tests](../../../examples/sparse_frontier/test_evenbly.py) also check
  finite and bulk messages, the slab reconstruction and real and complex
  Gram spectra.
- Reused the [audited environment](2026-12-23-patch-bp-frontier.md#dependency-decisions).
  **Adopt** the existing fixed-point solver and cached Cotengra paths.
  **Prototype** the factored Fig. 13 benchmark in examples only.
  No library behavior or dependencies changed in this comparison.

## Reproduce

Use a fresh process for each run. Add `--output /tmp/results.csv` for
per-method and per-seed values. The fixed-point tolerance is $10^{-10}$.
Gram uses row-major singleton patches, `window=1`, $\alpha=0.8$ and
$K_{\rm env}=K$.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for family in ising aklt; do
    python examples/sparse_frontier/evenbly.py --family "$family" \
        --samples 3 --budgets 256 1024 1536 2048 4096 --spectrum
done
python examples/sparse_frontier/evenbly.py --family signed --samples 100 --spectrum
for family in uniform lognormal; do
    python examples/sparse_frontier/evenbly.py --family "$family" \
        --start 100 --samples 12 --budgets 256 1024
done
```
