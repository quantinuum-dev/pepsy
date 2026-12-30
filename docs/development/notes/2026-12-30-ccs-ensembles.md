# Annealing ensemble comparisons with the King references

The [Table III](https://arxiv.org/pdf/2612.39709v2#page=17) OC-CCS
comparison covers 85 instances. All 12 available means agree within
0.0082 percentage points. The largest difference is for the logarithmic
reconstruction on the 7 ns cylinder. The number of positive inverse
kernels agrees in every case.

## Reference checks

The [input preparation](2026-12-29-coherent-cores.md#reproduction) uses
the corrected ADV1 schedule and 60 pinned disorder files. We used the
extracted `correlations/mps` tree from [King's dataset](https://zenodo.org/records/14063693).
For each case, read the 20 rows of `corrs` in seed order. The row has
2,016 distinct pairs on the cylinder, 1,225 on the diamond and 1,431
on the dimer lattice. The archived reference ranks are 1,024, 1,024,
724, 1,024 and 724 in the row order below.

All five seed-zero rows agree with the horizontal coordinates in
[Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19) within
$9.52\times10^{-11}$. This checks reference selection and pair
ordering for that seed. The reports save a SHA-256 digest of each
full reference array. The original ZIP checksum was unavailable for
the extracted files.

For $N$ seeds, take the arithmetic mean of **individual** relative
errors of the strict upper triangles of the predicted and reference
correlation matrices,

$$
\frac{100}{N}\sum_s
\frac{\|{\color{blue}c_s}-{\color{purple}r_s}\|_2}{\|r_s\|_2}.
$$

The units are percent. Only complete means are reported. The
references are themselves finite-rank simulations.

## Overlapping cores

We rescored [the 100 saved simulations](2026-12-29-coherent-cores.md#disorder-ensembles)
after verifying the instance and schedule digests. Here and in the
bath controls each entry gives **Pepsy / paper**. Inverse counts are
over the paper subset.

| Case | Seeds | Positive | Linear | Inverse | Log |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cylinder 2 ns | 20 | 20 | 1.11452 / 1.1145 | 0.31592 / 0.3159 | 0.39546 / 0.3955 |
| Cylinder 7 ns | 20 | 20 | 2.02097 / 2.0201 | 0.41597 / 0.4189 | 0.43395 / 0.4258 |
| Cylinder 20 ns | 20 | 0 | 28.22000 / 28.2200 | — | 7.91836 / 7.9186 |
| Diamond 20 ns | 5 | 0 | 28.80828 / 28.8083 | — | 9.10161 / 9.1018 |
| Dimer 20 ns | 20 | 1 | 52.40762 / 52.4076 | — | 33.23697 / 33.2371 |

Across all 20 diamond seeds the linear and log means are 30.51780%
and 9.33033%. The paper subset uses seeds 0–4. The sole available
dimer inverse violates a three-spin G1 inequality. Even on the 7 ns
cylinder, two inverse reconstructions and three log reconstructions
violate G1 despite the small average errors.

### Cylinder bath controls

The three cylinder rows above supply the isolated 16-spin 2 ns
and conditional 20-spin 7 and 20 ns rows of
[Table II](https://arxiv.org/pdf/2612.39709v2#page=17). The remaining
rows use independent evolutions of the same 20 instances per case.

| Duration | Spins | Bath | Linear | Inverse | Log |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2 ns | 16 | Conditional | 0.39952 / 0.3995 | 0.31215 / 0.3122 | 0.32685 / 0.3268 |
| 2 ns | 20 | Conditional | 0.31257 / 0.3126 | 0.31017 / 0.3102 | 0.31160 / 0.3116 |
| 7 ns | 20 | Isolated | 15.57917 / 15.5793 | — | 3.41691 / 3.4171 |
| 20 ns | 20 | Isolated | 84.32625 / 84.3262 | — | 36.90074 / 36.9020 |

All 40 conditional inverse kernels were positive. Only 18 of the
20 isolated 7 ns cases and none of the isolated 20 ns cases had
a positive inverse kernel. At 20 ns, conditioning reduces mean log
error from 36.90074% to 7.91836%. All 20 log estimates still violate
a G1 inequality in both runs. We measured 1,500.36 s elapsed and
1,298 MiB peak host RSS for the 80 extra instances in one process.
The 4 GiB setting below limits the simulator's batching budget. It
does not bound total device memory.

## Blocked MPS

Use the first five cylinder seeds at 2 and 7 ns and all 20 seeds
for each 20 ns case, including the diamond. We used spin-flip
symmetry, complex64 NumPy evolution, double readout, an input-order
hard cap of 128 and cutoff $10^{-7}$. [Appendix D.2](https://arxiv.org/pdf/2612.39709v2#page=14)
refers to a separate reproducibility archive for the cylinder and
diamond orders. That archive was unavailable here. We kept the
[example orders](../../../examples/ccs_layout.py) with groups of
3, 3 and 2 consecutive spins on each cylinder ring and 16 triples
followed by one pair on the diamond. The dimer run follows the
specified order with one physical dimer per block and $z$ varying
fastest. Each prediction archive records its full list of spin labels.

| Case | Seeds | Pepsy (%) | Paper (%) | Difference (pp) | Median s | Peak host MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cylinder 2 ns | 5 | 11.57567 | 11.5026 | +0.07307 | 601 | — |
| Cylinder 7 ns | 5 | 5.22534 | 5.2161 | +0.00924 | 2,682 | 653 |
| Cylinder 20 ns | 20 | 1.05173 | 1.0469 | +0.00483 | 923 | 612 |
| Diamond 20 ns | 20 | 3.84236 | 1.6679 | +2.17446 | 1,148 | 536 |
| Dimer 20 ns | 20 | 1.23488 | 1.2268 | +0.00808 | 1,034 | 440 |

Each of the 70 predictions reached rank 128 and passed G1. The
maximum absolute squared-norm drift was $7.20\times10^{-6}$. For
the separate 19-seed cylinder comparison at 20 ns, omitting seed
3 gives 1.07139% against the reported 1.0666%. The Table III
MPS-CCS column includes seed 3.

Median elapsed seconds include construction, preparation, propagation
and readout on a shared CPU. The peak is the maximum per-process Linux
RSS including startup. We reused the five existing 2 ns files after
verifying their input digests. Those files recorded elapsed time only.
The 65 new runs used up to 23 concurrent single-threaded processes.
These times are sensitive to concurrent workloads.

### Diamond at fixed rank 128

The large diamond discrepancy motivated a second run using the existing
[balanced search](2026-12-29-blocked-layout.md#geometry-and-accuracy).
It uses only the couplings of each instance. We held the interaction
data, time grid, initial preparation, rank, precision and cutoff fixed.
The search can exchange spins between blocks as well as reorder them.
Both partitions use the same block sizes.

| Diamond 20 ns | Input | Balanced |
| --- | ---: | ---: |
| Mean error, all 20 (%) | 3.84236 | 1.49768 |
| Mean error, seeds 1–19 (%) | 3.87641 | 1.55251 |
| Median error (%) | 3.70691 | 1.14199 |
| Mean weighted interaction span | 84.451 | 49.075 |
| Mean sum of squared cut weights | 523.86 | 173.91 |

**19 of 20 seeds improved.** Seed 14 worsened from 4.67831% to
4.78797%. Seed 0, used to explore layouts in the earlier study,
gave 0.45588% versus 0.45570% from Figure 7. The balanced mean is
0.17022 percentage points below the paper's 1.6679%. The paper's
order remains unverified. The comparison was selected after seeing
the input-order discrepancy, so it is exploratory.

All balanced runs reached rank 128 and passed G1. The median solver
time was 828 s with maximum host RSS 524 MiB. Concurrent load differed
from the input-order runs, precluding a controlled timing comparison.

### Comparing placement at rank 32

For context, the [rank-32 experiments](2026-12-29-blocked-ensembles.md#reference-coverage)
used weighted placement, a soft cap of 16 and adaptive tolerance
$10^{-4}$. On the five 2 ns seeds the corresponding archived error
was 45.62541% compared with 74.78086% for ordinary input-order
rank 32. Placement and truncation both change in this comparison.

We rescored the [earlier layout experiment](2026-12-29-blocked-layout.md#checks-beyond-seed-zero)
with the King arrays after checking all 50 instance hashes, saved
layouts, rank caps, cutoffs and G1 minima. Both columns use ordinary
rank 32, the same cutoff and the first five seeds. Balanced placement
seeks to reduce the sum over cuts of the squared total absolute coupling
crossing each cut. The last column counts improvements among seeds
1–4, since the earlier study used seed 0 to explore choices.

| Case | Input (%) | Balanced (%) | Improved on seeds 1–4 |
| --- | ---: | ---: | ---: |
| Cylinder 2 ns | 74.78086 | 48.73804 | 4/4 |
| Cylinder 7 ns | 41.59446 | 39.13078 | 2/4 |
| Cylinder 20 ns | 9.07756 | 8.64769 | 3/4 |
| Diamond 20 ns | 23.65513 | 17.01122 | 4/4 |
| Dimer 20 ns | 15.92362 | 13.97167 | 3/4 |

On the 20 ns cylinder, the mean over just seeds 1–4 **increases**
from 9.10863% to 9.22652% despite improvement on three of the four
seeds. The layout objective cannot guarantee a lower physical error.

## Reproduce

Place the extracted directory under `$DATA/correlations`, or supply
`$DATA/correlations.zip`. The optional PDF is the v2 paper. Use
separate output directories for different execution policies. The
[OC-CCS runner](../../../examples/ccs_ensemble.py) used double precision
at 2 ns and mixed precision at longer durations on a shared RTX A5000.
The [MPS runner](../../../examples/ccs_mps_ensemble.py) used one numerical
library thread per seed on a shared Xeon W-3375.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_ensemble "$DATA" oc --backend torch-cuda --memory-budget 4294967296
python -m examples.ccs_ensemble "$DATA" oc --bath-controls --backend torch-cuda --memory-budget 4294967296
python -m examples.ccs_ensemble "$DATA" oc --score-only --pdf "$DATA/paper.pdf"
python -m examples.ccs_ensemble "$DATA" oc --score-only --bath-controls
python -m examples.ccs_mps_ensemble "$DATA" fixed128
python -m examples.ccs_mps_ensemble "$DATA" fixed128 --score-only --pdf "$DATA/paper.pdf"
python -m examples.ccs_mps_ensemble "$DATA" balanced128 --case diamond-20 --block-order balanced
python -m examples.ccs_mps_ensemble "$DATA" fixed32 --chi 32
python -m examples.ccs_mps_ensemble "$DATA" balanced32 --chi 32 --block-order balanced
python -m examples.ccs_mps_ensemble "$DATA" weighted32 --chi 32 --block-order weighted --adaptive-chi 16 --adaptive-tolerance 1e-4
```

For separate workers, give each a unique case and seed, for example
`python -m examples.ccs_mps_ensemble "$DATA" fixed128 --case dimer-20 --predict-seed 17`.
Run the complete scoring pass once every prediction exists.
For the rank-32 placement table, average the first five entries of
`instances` for every case, including the 20 ns rows.
