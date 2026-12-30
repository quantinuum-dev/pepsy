# Cylinder anneals and optimizer interoperability, 2026-12-29

These runs fill the missing ordinary-cutoff 7 ns cell and replace the
six-interval timing probe for the 2 ns cylinder in the [layout review](2026-12-29-blocked-layout.md).
The [blocked solver](../../api/optimizers/blocked_mps.md) retains its defaults.

## Cylinder at 7 ns

We compared the 2,016 distinct spin pairs of seed zero with the reference
extracted from [Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19).
[Table IV](https://arxiv.org/pdf/2612.39709v2#page=18) reports 4.919%
for this seed at $\chi=128$. All rows below use that hard cap, ADV1,
NumPy complex64 evolution, double readout, Z2 spin-flip symmetry, 60
imaginary steps and 941 active real-time intervals. The ordinary cutoff
is a relative squared weight of $10^{-7}$ with no adaptive cap.

| Layout | Error with ordinary cutoff | Wall seconds |
| --- | ---: | ---: |
| Input | 4.8975% | 1926 |
| Weighted | 4.6052% | 1946 |
| Balanced | 4.5969% | 1844 |
| Ring search | 4.4799% | 1796 |
| Shift six and beam search | 4.5428% | 1955 |
| Annealed permutations | 4.7298% | 1906 |

With the same ring layout and a tighter cutoff of $2\times10^{-8}$
the error fell to **4.1954%** in 2,064 seconds. To repeat that run
replace `--cutoff 1e-7` with `--cutoff 2e-8` in the first command below.
The extra time bought a 0.2845 percentage point reduction on seed zero.

The largest change came from removing the adaptive working cap of 16
at tolerance $10^{-6}$. The earlier balanced run gave 7.6028% with that
policy. Ring search starts the balanced search at eight offsets and
chooses the minimum sum of squared crossing weights. The two exploratory
rows used a shifted partition with a beam of 2,048 layouts and an
annealing search over permutations of intact blocks. These two layouts
are retained as JSON in the local archive. The search sees couplings
alone. The reported timing includes solver setup, with the explicit
layout files prepared in advance. Several CPU runs overlapped.

At $\chi=32$, ring search reduced seed-zero error to 26.742% from
27.343% for balanced blocks. For seeds 1–4 we only have a comparison
to an [independent simulation](2026-12-29-blocked-layout.md).
Mean relative distances were 37.245% for input, 36.402% for balanced
and 36.510% for ring search. Ring search matched balanced on two seeds
and was closer on one and farther on one. No King ensemble error can
be inferred from these distances.

## Complete 2 ns Torch replay

One balanced instance at cap 128 ran through `run_batch` on a shared
Xeon W-3375 and RTX A5000, with one CPU thread per process, complex64
and the ordinary cutoff. The timer excludes construction and a separate
warm-up. It includes 60 preparation and 269 active real-time steps and
the final longitudinal readout. CUDA was synchronized before and after.
The purely diagonal tail was skipped on all paths.

| Torch placement | Wall seconds | Error | Largest absolute ZZ change from CPU |
| --- | ---: | ---: | ---: |
| CPU | 385.95 | 10.6439% | 0 |
| CUDA with packed CPU SVD | 494.18 | 10.6451% | 0.003963 |
| CUDA with gesvd | 927.20 | 10.5948% | 0.004018 |

The hybrid run was 1.88 times as fast as CUDA `gesvd`. CPU was fastest
on this instance. These are single timings under shared load. Finite-rank
compression depends on numerical precision and the choice of singular
vectors. No general device policy follows from this test.

## Reproduction and checks

Use the [data instructions](2026-12-29-coherent-cores.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_blocked_mps "$DATA" --duration 7 --chi 128 \
    --symmetry --block-order ring-search --cutoff 1e-7 --pdf "$DATA/paper.pdf"
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --case cylinder-7 \
    --chi 32 --block-order ring-search --diagnostics-only --pdf "$DATA/paper.pdf"
```

We reloaded predictions without pickle, checked finite entries, unit
diagonals, symmetry, vanishing single-spin means, the norm, peak rank,
the minimum pair-probability bound and positive semidefiniteness.
We rescored seed zero and verified the selected ring layouts.

The [upstream audit](2026-12-29-blocked-mps.md#dependency-decisions)
applies to the same installed versions. **Adopt** shared schedule
interpolation, sub-MPO replay, Autoray local transforms and persistent
MPS layouts. The [optimizer comparison](../../../tests/test_ccs_interop.py)
uses the same nonuniform grid and complex product PEPS for overlapping
cores, blocked MPS and dense gates on MPS, MPO and PEPS. It also checks
the [qubit handoff](../../api/optimizers/blocked_mps.md#continue-as-a-qubit-mps)
through logical gates and gradients. **Defer** a default search or
device change given the seed and timing dependence.
