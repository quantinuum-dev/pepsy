# Positive single-layer 6×6 contractions · 2026-12-23

**Exact contraction was fastest.** Among approximations the seven
spread-out PNE cuts beat Gram $K=1024$ on all 48 inputs. Gram $K=256$
beat degree-eight loop series on 46. These are closed, single-layer
networks of bond dimension three. A PEPS amplitude with a fixed
physical configuration can have this form. The results concern
entrywise positive scalar networks and exclude PEPS double layers.

## Paired results

The [driver](../../../examples/sparse_frontier/positive6.py) used 24
uniform and 24 lognormal inputs, seeds 0–11 and 100–111 in each family.
Uniform entries were sampled on $[0,1)$ and lognormal entries had
underlying normal parameters $(0,1.25)$. The original and held-out
sets agreed on the main ranking. Each cell gives relative RMSE as
a **fraction** and median elapsed milliseconds, including the common
BP solve where used.

| Method | Uniform | Lognormal |
| --- | ---: | ---: |
| Cached exact | reference / 0.68 | reference / 0.67 |
| Raw top-256, lookahead 0.8 | 1.00 / 13 | 0.979 / 14 |
| BP | 1.41e-3 / 48 | 3.75e-2 / 79 |
| BP + loops 8 | 2.64e-6 / 562 | 1.02e-3 / 592 |
| BP basis, K=256 | 5.24e-8 / 78 | 5.19e-5 / 109 |
| Gram, K=64 | 2.33e-6 / 71 | 6.30e-4 / 102 |
| Gram, K=256 | 3.85e-8 / 82 | 3.19e-5 / 113 |
| Gram, K=1024 | 1.05e-10 / 104 | 8.64e-7 / 132 |
| Sliding row PNE, width 4 | 8.41e-8 / 65 | 1.48e-4 / 95 |
| Central seven bonds | 1.26e-11 / 50 | 5.18e-7 / 81 |
| Four side bonds | 1.23e-15 / 48 | 7.93e-9 / 79 |
| Seven spread-out bonds | 2.32e-16 / 50 | 2.80e-10 / 81 |

The last two uniform results are near float64 roundoff. The median
BP setup took 46 and 77 ms. The seven spread-out terms together took
about 4.4 ms after BP. The cached exact tree used 155,439 estimated
FLOPs and the seven trees used 586,305 before cap operations. Both
had a largest intermediate of 729 entries. Path search across all
PNE controls and reference trees took 2.5–2.7 seconds per run, excluded
from the table. This small grid offers no speed advantage for PNE.
Larger dimensions and memory-constrained contractions require new tests.

## Placement and the omitted loops

The single-bond comparisons adapt the linear expansion of
[Evenbly, Gray and Chan](https://arxiv.org/pdf/2512.10910#page=10)
to our own 6×6 layouts. For $H(i,j)$ join $(i,j)$ to $(i,j+1)$.
For $V(i,j)$ join $(i,j)$ to $(i+1,j)$. Coordinates start at zero.
Each method forms rank-one projectors from the same converged D1BP
messages. The omitted term places $Q=I-P$ on every selected bond.

| Layout | Bonds | First possible omitted degree | Supports at that degree |
| --- | --- | ---: | ---: |
| Central seven | $H(i,2)$ for all six rows plus $V(2,2)$ | 12 | 1 |
| Four sides | $H(0,2), H(5,2), V(2,0), V(2,5)$ | 16 | 1 |
| Spread seven | Four sides plus $H(2,2), V(1,1), V(3,4)$ | 22 | 166 |

The degree count forces the selected edges to be excited and forbids
degree-one vertices at an exact BP fixed point. It counts binary
supports before summing excited labels. The separate sliding control
uses a joint product projector across each row seam and limits runs
of complementary projectors to four rows.

## Checks and reproduction

- All 48 spread-out expansions agreed term by term with
  `partitioned_expand` to $6\times10^{-16}|Z|$ after restoring the
  common scale. Including the residue agreed with an independent greedy
  reference to $3\times10^{-14}|Z|$. The cached exact reference agreed
  with greedy to $5\times10^{-16}|Z|$.
- [Tests](../../../examples/sparse_frontier/test_positive6.py) check
  all layouts, the full-width sliding endpoint and a small exhaustive
  degree count. Reused the [prior environment](2026-12-23-patch-bp-frontier.md#dependency-decisions)
  with single-threaded BLAS, float64, D1BP tolerance $10^{-10}$ and
  Quimb 1.16.0. Gram and plain BP coordinates use the saved site order,
  $\alpha=0.8$, $K_{\rm env}=K$ and a fixed order. No changes to library
  behavior. Timings cover warm calls with one evaluation per sample and
  shuffled method order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/sparse_frontier/positive6.py --output /tmp/positive6.csv
python examples/sparse_frontier/positive6.py --start 100 --output /tmp/positive6-held.csv
```

The driver prints separate summaries. Pool the per-input errors from
both CSV files for the table above.
