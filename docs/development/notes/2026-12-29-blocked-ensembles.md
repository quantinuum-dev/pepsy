# Blocked MPS rank, placement and batching, 2026-12-29

The [simulator guide](../../api/optimizers/blocked_mps.md) describes
the controls. The [earlier comparison](2026-12-29-star-compression.md)
covers strict rank selection and single-instance replay. The changes
here keep the supplied block order and ordinary cutoff by default.

## Accuracy and elapsed time

One 64-spin cylinder at 2 ns, seed 0, corrected ADV1, Symmray Z2,
NumPy complex64 propagation, double readout, cutoff $10^{-7}$.
The example order divides each ring into blocks of three, three and
two spins. All 60 imaginary steps and 269 active real steps are
included, along with solver construction and readout. The Xeon
W-3375 was shared, with one thread per numerical library per run.
Each entry is one observation. The first two input timings are from
the earlier comparison. The errors use the 2,016 distinct pairs
digitized from [Figure 7a](https://arxiv.org/pdf/2612.39709v2#page=19).

| Hard cap | Block order | Soft cap | Adaptive tolerance | Seconds | Pair error |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Input | — | — | 73.00 | 62.131% |
| 32 | Weighted | — | — | 70.53 | 37.224% |
| 32 | Input | 16 | 1e-4 | 58.25 | 52.875% |
| 32 | Weighted | 16 | 1e-4 | 55.20 | 38.281% |
| 64 | Input | — | — | 163.08 | 29.264% |
| 64 | Weighted | — | — | 161.81 | 17.721% |
| 64 | Input | 16 | 1e-5 | 117.36 | 27.985% |
| 64 | Weighted | 16 | 1e-5 | 113.04 | 16.828% |
| 128 | Input | — | — | 554.78 | 11.447% |
| 128 | Weighted | 16 | 1e-5 | 223.82 | 12.449% |
| 128 | Weighted | 16 | 1e-6 | 416.94 | 8.828% |

[Table IV](https://arxiv.org/pdf/2612.39709v2#page=18) gives
42.95 s and 61.592% at 32, 251.86 s and 29.458% at 64, and 1,663.64 s
and 11.267% at 128. The authors used a Core Ultra 7 265H. Their exact
block orders are unavailable here. Differences in hardware, concurrent
load and timing scope preclude a controlled implementation speed ratio.

The weighted search reduced the sum of absolute coupling strengths
times block distances from 95.6953 to 80.9922. The total star span
rose from 168 to 169. These are distinct objectives. The change in
finite-rank error matters more than that one additional split per
step for this seed. The method has no optimality guarantee.

The adaptive setting was an experiment. At cap 64 with weighted order,
14,718 splits exceeded the working rank and 3,654 still missed the
local tolerance. At cap 128 the same setting reduced the run time by
about 60% and increased pair error by 1.002 percentage points compared
with the input order and ordinary cutoff. The local tolerance controls
discarded weight at a split. It cannot bound the final error against
the high-rank physical reference.

After the rank-128 result at $10^{-5}$, we tried $10^{-6}$ on the
same seed. The pair error fell 2.619 percentage points below the
ordinary rank-128 run, with 24.8% less elapsed time. This tighter
setting expanded 17,848 splits and missed the requested tolerance at
5,001 of 55,601 splits. The minimum G1 was 0.10673. This is the best
observed seed-zero accuracy in this comparison. The tolerance was
selected using this seed and needs independent validation.

## Batched compression

[Independent Torch streams](../../../src/pepsy/optimizers/mps/_star_batch.py)
advance through the same direct MPS replay loop. Only equal shapes
share a factorization call. Each instance independently chooses its
two sector ranks and restores the center norm.

We compared two seeds, 0 and 1, from the plus state on ADV1 intervals
150–153, with cap 32, complex64 and one warm-up step per path. Times
include four steps and readout for **both** instances. CUDA was
synchronized around the measurements. The RTX A5000 was shared.

| Device | Separate runs | Batched | Maximum change in ZZ |
| --- | ---: | ---: | ---: |
| Torch CPU | 2.75 s | 2.44 s | 0 |
| Torch CUDA | 34.26 s | 27.32 s | 7.45e-6 or less |

The batch executed 1,213 QR calls and 1,271 SVD calls for 2,688
panels of each type. It needed 672 grouped spectrum reads in place
of 1,344 individual reads. Peak Torch allocation rose from 29,989,888
to 32,680,960 bytes on CUDA. The 1.25× CUDA improvement concerns
this short comparison. CPU was faster in the same probe. Gate setup,
sector products, canonicalization and readout still run per instance.

## Reference coverage

[Table III](https://arxiv.org/pdf/2612.39709v2#page=17) uses five
MPS-CCS seeds at 2 and 7 ns on the cylinder and twenty on each 20 ns
case. The five-seed diamond restriction applies to OC-CCS. We checked
the saved predictions from [all 100 OC-CCS cases](2026-12-29-coherent-cores.md)
again. The new [ensemble runner](../../../examples/ccs_mps_ensemble.py)
validates the requested settings, input digest, rank and readout before
reusing a prediction. It computes the arithmetic mean of individual
relative errors only with complete reference coverage.

For the 2 ns cylinder we completed 20 input-order and 20 weighted
adaptive runs at rank 32, plus the five input-order rank-128 runs.
All 45 respected the hard cap, passed the three-spin G1 inequalities
and had squared norm within $8.13\times10^{-6}$ of one. Median times
for the two sets of 20 were 73.04 s and 58.05 s respectively. Weighted
span decreased on all 20 inputs, from 101.29 to 88.98 on average.

The internal comparison below uses Pepsy's own ordinary rank-128
prediction for each seed. We compute the relative Euclidean distance
over the 2,016 pairs, then average the five percentages. This tests
sensitivity to rank and ordering. Table III requires independent
rank-1024 references for this case.

| Seed | Input order, rank 32 vs 128 | Weighted, adaptive rank 32 vs 128 |
| ---: | ---: | ---: |
| 0 | 50.43% | 31.92% |
| 1 | 78.27% | 40.64% |
| 2 | 56.43% | 41.88% |
| 3 | 63.93% | 37.31% |
| 4 | 66.84% | 34.30% |
| Mean | 63.18% | 37.21% |

The weighted variant here uses a soft cap of 16 and tolerance
$10^{-4}$. It was selected after measuring seed zero. All four
additional seeds showed smaller differences as well.

### Availability of archived references

- [King's dataset](https://zenodo.org/records/14063693) lists a
  64.3 MB `correlations.zip`. The file endpoint and API returned 403.
- The [t-VMC repository](https://github.com/therooler/dwave_vmc)
  points to a [second deposition](https://doi.org/10.5281/zenodo.22131893)
  with `data_dwave.zip`. Its download also returned 403. The loader
  supports both directory layouts, tested with synthetic archives.
- [Dryad](https://datadryad.org/dataset/doi%3A10.5061/dryad.7d7wm388g)
  requires authentication for downloads. The [Scigantic catalog](https://scigantic.com/archive/14a7ba8f-88dd-5711-b35a-d200dde31120)
  identifies Zenodo as the storage provider. No authorized local copy
  of the correlations was available. Seed-zero coordinates remain
  separate from any archived mean.

## Reproduction

Use the [input preparation instructions](2026-12-29-coherent-cores.md#reproduction).
The following commands reproduce the standard rank-128 cylinder
prediction, the weighted rank-64 experiment and the first five
rank-128 predictions. For an archived mean, rerun the last command
with `--score-only` in place of `--diagnostics-only` once the archive
is in the data directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_blocked_mps "$DATA" --duration 2 --symmetry --chi 128 \
    --pdf "$DATA/paper.pdf"
python -m examples.ccs_blocked_mps "$DATA" --duration 2 --symmetry --chi 128 \
    --block-order weighted --adaptive-chi 16 --adaptive-tolerance 1e-6 --pdf "$DATA/paper.pdf"
python -m examples.ccs_blocked_mps "$DATA" --duration 2 --symmetry --chi 64 \
    --block-order weighted --adaptive-chi 16 --adaptive-tolerance 1e-5 --pdf "$DATA/paper.pdf"
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --case cylinder-2 \
    --diagnostics-only --pdf "$DATA/paper.pdf"
```

## Dependency decisions

Rechecked the [initial dependency review](2026-12-29-blocked-mps.md#dependency-decisions)
and dispatch on Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4,
Symmray 0.5.0, NumPy 2.5.5, SciPy 1.18.1 and Torch 2.14.1+cu126.

- **Adopt** the existing registered Torch QR and SVD functions on
  stacked matrices. Preserve the forward-only two-dimensional SciPy
  pivoted QR policy by processing each CPU panel separately when set.
- **Adopt** the original direct sweep and Pepsy normalization for each
  batch member. [Regression checks](../../../tests/test_ccs_blocked_batch.py)
  cover different windows, parity layouts, gradients, CPU, CUDA, exact
  ordered readout and ill-formed configurations.
- **Defer** fixed-shape padding, a device-only dynamic rank selector
  and multi-GPU scheduling. No dependencies were changed.
