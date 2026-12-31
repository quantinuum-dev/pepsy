# Adaptive coherent cores and response checks, 30 December 2026

The [automatic hybrid](../../api/optimizers/fermionic_blocks.md#select-rank-and-distance-automatically)
reduced the largest final error on the 16-site chain, but missed the
$10^{-3}$ target. A full-sector calculation still fits this system.

## Mirrored Hubbard chain

Run the alternating product with $U/J=-2$, $J\Delta t=0.2$ and the same
ordered hopping layers as the [earlier comparison](2026-12-30-fermionic-hybrid.md).
The CPU trial used NumPy complex128, U1U1, cutoff $10^{-14}$, paired
and shifted layouts, widths 12 and 14, ranks 16, 32, 64, 128 and 256.
We repeated both MPS layouts independently and recovered the selected
joint moments from the stored inputs. The archived full-sector circuit
was used only for scoring. Some Quimb SVDs retried with SciPy `gesvd`.

Pair RMSE pools 496 distinct mode pairs over positive steps 1–30.
The final maximum includes all joint occupations, connected covariances,
spin densities and spin correlations, including diagonals.

| 16-site estimate | Pair RMSE | Maximum at $Jt=6$ |
| --- | ---: | ---: |
| Width 14 overlap | 0.004697 | 0.071505 |
| Fixed hybrid, switch 7 and rank 256 | 0.002031 | 0.045744 |
| Adaptive hybrid | 0.002108 | 0.037166 |

The adaptive run accepted steps 1–11. All passed the exact comparison.
Steps 12–14 also met the target despite failing the sensitivity check.
All later steps missed it. The final switch was 2 at rank 256.
Changing long-range covariance alone cannot repair the overlap means
or doublons. At the last step, even the mean doublon error was 0.001192.

The [driver](../../../examples/ccs_hubbard_adaptive.py) can substitute
full-chain moments **only when explicitly enabled**. These are three
separate all-step CUDA controls for that fallback. Packed runs used one
scale per 32 complex amplitudes and rounded by spin. Memory is for the
ket with scales and excludes working memory.

| Full 16-site solver | Ket bytes | Maximum over time | Final maximum |
| --- | ---: | ---: | ---: |
| Complex64 | 1,325,095,200 | 1.55e−7 | 1.44e−7 |
| Scaled FP16 | 683,294,040 | 3.56e−5 | 1.16e−5 |
| INT12 | 517,657,140 | 9.17e−5 | 2.83e−5 |

In a separate end-to-end run, the hybrid supplied steps 0–11. A full
INT12 sector supplied steps 12–30. The maximum returned error over
the entire trajectory was **0.00006294** at step 9. The last step
gave **0.00002827**, matching the standalone INT12 calculation.
The hybrid alone peaked at 0.05275 at step 29.

Use a double-precision full-chain archive from the
[reference protocol](2026-12-30-hubbard-reliability.md#reproduction).
The optional fallback requires the full sector to fit. If the last
step fails, it pays for evolution through the entire circuit. It gives
no scalable guarantee for 60 sites.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.ccs_hubbard_adaptive --length 16 --widths 12 14 \
  --chis 16 32 64 128 256 --steps 30 --alternate --max-sector-size 16777216 \
  --reference exact16.npz --output adaptive16.npz > adaptive16.csv
python -m examples.ccs_hubbard_adaptive --length 16 --widths 12 14 \
  --chis 16 32 64 128 256 --steps 30 --alternate --max-sector-size 268435456 \
  --device cuda --fallback int12 --reference exact16.npz --output guarded16.npz > guarded16.csv
~~~

### Saved 60-site trajectories

We recombined existing single-layout paired MPS inputs at ranks 16,
32, 64 and 128 with the saved overlap trajectories. Widths 14 and 16
used FP64 and width 18 used scaled FP16 with groups of 256. Thus the
16-to-18 sensitivity also includes a storage change. Score the 7,140
distinct pairs through $Jt=5.2$ against the
[public rank-2,048 TDVP series](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231)
using the [Table III conventions](../../api/optimizers/fermionic_ccs.md#score-a-60-site-quench).
The reference has finite rank and evolves continuous time.

| Widths | Estimator | Pairs RMSE | Covariance RMSE |
| --- | --- | ---: | ---: |
| 14, 16 | Overlap 16 | 0.006294 | 0.004103 |
| 14, 16 | Fixed switch 8, rank 128 | 0.005116 | 0.001833 |
| 14, 16 | Adaptive | 0.005141 | 0.001899 |
| 16, 18 | Overlap 18 | 0.005729 | 0.003161 |
| 16, 18 | Fixed switch 9, rank 128 | 0.005134 | 0.001872 |
| 16, 18 | Adaptive | 0.005102 | 0.001786 |

Only 10 and 12 of 26 readouts respectively passed the stability check.
Both hybrid methods retain the same local probabilities as the wider
cover. Neither hybrid consistently wins the pair comparison.

## Controlled square comparison

The [square driver](../../../examples/ccs_hubbard_square.py) used the
[4×4 vacancy experiment](2026-12-30-hubbard-dynamics.md#square-lattices),
$U/J=8$, $\pi$ flux and eight positive Figure 7 times. Each point is a
fresh three-step circuit. The full sector and all five covers used FP64
on CUDA. Pooled errors below compare with the same discrete full circuit.

| Family | Maximum over time | Pair RMSE |
| --- | ---: | ---: |
| F0 | 0.011492 | 6.31e−4 |
| F1 | 0.005877 | 3.19e−4 |
| F2 | 0.002270 | 1.08e−4 |
| F3 | 0.000744 | 2.16e−5 |
| F4 | 0.0000134 | 3.82e−7 |

Correction on 31 December 2026. Pooling the eight saved F4 pair RMSEs
in `square.csv` gives $3.81570\times10^{-7}$. The previous exponent
was −6. The maximum is unchanged.

Run `python -m examples.ccs_hubbard_square --device cuda > square.csv`.
This establishes convergence on this 4×4 test only. Zenodo returned
HTTP 403 for [Willow Hubbard data](https://zenodo.org/records/17881822)
and the [OTOC circuits](https://zenodo.org/records/15640503), including
the direct API requests. No new hardware results are inferred here.

## Response and scrambling

Use the [response guide](../../api/optimizers/ccs_response.md) for the
model and executable commands. The XY MPS uses internal discarded weight
$10^{-8}$, preparation rank 16 and bath rank 32. The separate Gaussian
reference includes the same Trotter ordering and bypasses preparation
truncation. Every step through $T=0.16n$ is sampled.

| Spins | Far probe relative RMS | Near probe relative RMS | Maximum across both |
| ---: | ---: | ---: | ---: |
| 50 | 0.491% | 0.247% | 0.000426 |
| 60 | 0.437% | 0.321% | 0.000430 |
| 70 | 0.549% | 0.350% | 0.000517 |
| 80 | 0.808% | 0.396% | 0.000448 |
| 90 | 1.273% | 0.387% | 0.000741 |
| 100 | 1.027% | 0.468% | 0.000516 |

The largest pointwise ratio to ideal shot uncertainty at 100,000 shots
per branch was 0.171 or less. For 50 spins at rank 8, the near-probe
relative errors were 36.19% for a displaced 12-spin core, 9.41% for an
aligned one and 36.19% for uniform rank. The [paper's Table II](https://arxiv.org/pdf/2612.17309#page=12)
reports 36.3%, 9.89% and 36.3%. Preparation uses a local sequence of
paired Majorana rotations. Single-species triangular elimination produced
large intermediate entanglement and was discarded. The implemented
site-MPS protocol differs from Table I's uncompressed central tensor.

For the echoes, `python -m examples.ccs_scrambling` uses eight seeded
six-spin circuits with six cycles of non-Clifford rotations and phased
iSWAPs. Each reduced core uses 16 scrambled Sobol histories with singleton
bath spins. The full-core C2 and C4 agree with dense physical powers to
$10^{-12}$. At widths 3, 4, 5 the respective C2 RMSEs were 0.184, 0.213,
0.151 and C4 RMSEs were 0.369, 0.360, 0.178. The eight direct Pauli pairs
per history illustrate diagonal subtraction. The dense comparisons are
for the full correlators. The [unit test](../../../tests/test_ccs_otoc.py)
checks the sampled diagonal separately. The public Willow ensembles,
INT8 kernels and nested control variates were not reproduced.

## Matched ladder benchmark

The [Python driver](../../../examples/ccs_ladder.py) and
[Julia driver](../../../examples/ccs_ladder.jl) use identical open 3×2
ladders initialized in zero. Each of four cycles applies RZ(0.37) on all
sites then RXX(−0.43) on every edge. Read every local Z. Both rotations
use the half-angle convention. The dense control uses direct bit flips.

| Method | Z RMSE | Median ms | Process peak MiB |
| --- | ---: | ---: | ---: |
| OC-CCS width 4 | 0.13281 | 6.94 | 200 |
| OC-CCS full | <1e−14 | 4.91 | 200 |
| Patchwork 4 | 0.01771 | 2.00 | 704 |
| Patchwork 6 | <1e−14 | 1.84 | 697 |
| Majorana cutoff 0.001 | 0.00510 | 3.60 | 708 |
| Majorana uncut | <1e−14 | 5.89 | 706 |
| Temporal rank 4 | 0.02045 | 30.49 | 208 |
| Temporal rank 16 | <1e−14 | 110.65 | 211 |
| PEPS bond 2, BP | 0.12968 | 45.65 | 204 |
| Same PEPS, loop degree 4 | 0.03192 | 92.18 | 204 |
| Same PEPS, loop degree 7 | 0.02784 | 153.92 | 204 |

Each method ran once to warm up then three times in a fresh single-threaded
CPU process per method on a shared machine. Peak RSS includes imports,
compilation and runtime state. Timings exclude startup. The temporal
calculation folds bra and ket and compresses each outer column in time.
The [loop series](../../api/bp.md) corrects only the readout of a
truncated PEPS. These are small implementations of the underlying
methods. They do not reproduce the paper-specific temporal environment
optimizer or large disordered Loop-TN benchmarks. The short timings
give no evidence of a scaling advantage.

Use the [Julia setup](../../api/optimizers/patchwork_hubbard.md#run-the-four-site-check)
at revision `76e7478b` and set `pwp` to that checkout. The run used Julia
1.12.6 and the upstream pinned MajoranaPropagation source.

~~~bash
mkdir -p /tmp/ladder
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for m in dense ccs4 ccs6 temporal4 temporal16 bp loop4 loop7
do
    python -m examples.ccs_ladder --method "$m" > "/tmp/ladder/$m.csv"
done
for m in patch4 patch6 majorana majorana-cut
do
    julia --project="$pwp" examples/ccs_ladder.jl "$pwp" "$m" 4 > "/tmp/ladder/$m.csv"
done
python -m examples.ccs_ladder --score /tmp/ladder/*.csv
~~~

## Numerical environment

The main CPU runs used Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Quimb
1.16.0, Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0. CUDA controls
used an RTX A5000 with CuPy 14.1.1. The combined CUDA and MPS run used
NumPy 2.5.2, SciPy 1.17.1 and Cotengra 0.8.5.dev2. We inspected the
installed tensor contraction, canonical measurement, MPS compression
and gate signatures. **Adopt** the existing public interfaces without
a shim. **Prototype** the cut-dependent XY policy and stochastic echoes.
No backend registration or shared truncation policy changed.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray implementation](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
and [changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).
