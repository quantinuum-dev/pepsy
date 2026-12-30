# OC-CCS benchmark record, 2026-12-29

The [simulator](../../api/optimizers/ccs.md) reproduces the
isolated 2 ns inverse and logarithmic predictions plotted for seed 0
in [Figure 7a](https://arxiv.org/pdf/2612.39709v2#page=19).
The [precision and symmetry checks](#precision-and-spin-flip-symmetry)
cover all three durations for the same seed. The
[cubic runs](#cubic-benchmarks-at-20-ns) complete the five seed-0 cases.
The [disorder ensembles](#disorder-ensembles) cover 100 predictions and
all 85 instances used for the OC-CCS rows of Table III.
The 4×4 polarized quench is a separate test of transfer to another problem.

## 8×8 cylinder

The [notebook](../../../examples/ccs_annealing.ipynb) fetches the v2 PDF,
the seed-0 couplings and corrected ADV1 schedule. The inputs come from a
[pinned copy of the King data](https://github.com/ml-uhh/qubo-benchmark/tree/68ab9f51e4af928088cf1bccd57a6c25fa68bcac/generate/compsup).
We verified the generated couplings against all 120 bonds in that copy.
The [original archive](https://zenodo.org/records/14063693) returned
HTTP 403 during this run. The benchmark therefore uses vector coordinates
from the PDF for this one seed.

The [runner](../../../examples/ccs_annealing.py) reads the marker centers
with `pypdf` and checks both panels give the same reference in pair order.
For the 2 ns cylinder, the horizontal coordinate represents the finite-bond
MPS prediction at $\chi_{\rm ref}=1024$. The vertical coordinate is the
published OC-CCS estimate. For all 2,016 pairs, compute the relative
Euclidean error in percent,

$$
\epsilon_C=100\,
\frac{\left(\sum_{i<j}({\color{purple}C_{ij}}-{\color{blue}C^{\rm ref}_{ij}})^2\right)^{1/2}}
{\left(\sum_{i<j}({\color{blue}C^{\rm ref}_{ij}})^2\right)^{1/2}}.
$$

At $q=16$, $dt=0.005$ ns, 269 of 400 midpoints have nonzero transverse
field. Each row uses the same 693 regions. All three readouts passed the
Appendix G three-spin tests. The minimum left side exceeded 0.105.

| Seed 0 bath | Linear | Inverse | Log | Minimum inverse kernel eigenvalue |
| --- | ---: | ---: | ---: | ---: |
| Isolated | 0.948825% | 0.262788% | 0.323640% | 0.289976 |
| Conditional | 0.324910% | 0.262916% | 0.267476% | 0.289947 |

The isolated inverse error rounds to 0.263% in
[Table IV](https://arxiv.org/pdf/2612.39709v2#page=18). The maximum absolute
differences from the plotted **predictions** were $4.57\times10^{-11}$
or less for inverse and $9.72\times10^{-11}$ or less for log. The drawing
limits this precision. Figure 7a gives no linear or conditional prediction.
Those two comparisons use only its reference axis. Table II averages 20
disorder realizations. We have not reproduced those averages.

The first serial runs took 139.5 s isolated and 142.1 s conditional
with BLAS limited to one thread. These are local CPU observations, including
first use of optional compiled kernels. The paper uses different hardware
and parallelism.

## Reproduction

Use a data directory with `ADV1.csv` at its root and the extracted
`instances/` folder. Pass the v2 PDF for the Figure 7 comparison.

```bash
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --output seed0.npz
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --bath conditional
```

With `correlations.zip` or its extracted `correlations/mps/` folder, omit `--pdf` and choose
`--seed`. `--duration` selects 2, 7 or 20 ns. `--name` selects
`cylinder`, `diamond` or `dimer`. Use `--duration 20` for either cubic model.
Explicit `--core-size` and `--bath` overrides support the Appendix E ablations.
Each run prints failed methods. A mean over successful seeds alone would
change the paper's metric.

With `--pdf`, `error_percent` compares Pepsy with the MPS reference.
`figure_error_percent` compares the published prediction with that
same reference. `max_abs_vs_figure` is the largest absolute difference
between the two predictions for any pair. A small value of the latter
can coexist with a large error against the MPS reference.

| Geometry | Duration (ns) | Cap | Largest | Nonzero weights | Missing pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cylinder | 2 | 16 | 16 | 693 | 376 |
| Cylinder | 7 | 20 | 20 | 781 | 224 |
| Cylinder | 20 | 20 | 20 | 781 | 224 |
| Diamond cubic | 20 | 24 | 24 | 89 | 120 |
| Dimerized cubic | 20 | 20 | 18 | 186 | 240 |

All five nonzero region counts match
[Appendix D.1](https://arxiv.org/pdf/2612.39709v2#page=14).
Full large-core CPU propagation remains expensive.

## Disorder ensembles

We verified the 60 disorder inputs against the pinned GitHub blobs
and ran 20 seeds per case using the corrected ADV1 schedule, a 4 GiB
budget, one RTX A5000 and the precision cutoffs of Appendix D.1.
All 100 solves produced linear and log matrices. Each archived matrix
matched the original output exactly. Positive inverse counts match
[Table III](https://arxiv.org/pdf/2612.39709v2#page=17) in every row.

| Case | Paper inverse | Pepsy on paper subset | Pepsy on all seeds | Linear G1 | Inverse G1 | Log G1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cylinder, 2 ns | 20/20 | 20/20 | 20/20 | 0/20 | 0/20 | 0/20 |
| Cylinder, 7 ns | 20/20 | 20/20 | 20/20 | 5/20 | 2/20 | 3/20 |
| Cylinder, 20 ns | 0/20 | 0/20 | 0/20 | 20/20 | — | 20/20 |
| Diamond cubic, 20 ns | 0/5 | 0/5 | 0/20 | 20/20 | — | 20/20 |
| Dimerized cubic, 20 ns | 1/20 | 1/20 | 1/20 | 20/20 | 1/1 | 20/20 |

G1 columns count seeds with at least one three-spin inequality below
$-10^{-10}$ among available reconstructions. A dash means no prediction
was available. The 2 and 7 ns counts agree with
[Appendix G](https://arxiv.org/pdf/2612.39709v2#page=18).
Seed 14 was the only dimerized cubic case with a positive inverse kernel.
Its reconstructed correlations still violated G1.

The [reference archive](https://zenodo.org/records/14063693) returned
HTTP 403, so the 20-seed mean MPS errors remain unverified. Figure 7
provides the reference for seed 0 only. The runner keeps its comparisons
separate and leaves unavailable means null.

The [ensemble runner](../../../examples/ccs_ensemble.py) uses the main
OC-CCS settings from Table I and the reference dimensions from
[Table III](https://arxiv.org/pdf/2612.39709v2#page=17). It saves one
compressed NPZ per simulation, including the couplings and schedule
digest, numerical settings, plan, norm drift, inverse minimum eigenvalue,
available ZZ matrices and failures. Rerun in the same directory to
resume. Use another directory when changing the inputs or precision.

```bash
python -m examples.ccs_ensemble "$DATA" "$OUTPUT" --backend torch-cuda \
    --memory-budget 4294967296 --diagnostics-only --pdf "$DATA/paper.pdf"
python -m examples.ccs_ensemble "$DATA" "$OUTPUT" --score-only
```

The first command needs the schedule and the 60 instance files.
Omit `--pdf` to skip the separate seed-zero Figure 7 check.
The second reads the MPS references, checks the saved matrices and
scores all cases without evolving any kets. Use `--case cylinder-7` to
limit either command. Summaries keep the five diamond seeds used in
Table III separate from the full set. Errors are arithmetic means of
individual relative errors. Missing predictions or references leave
the corresponding mean unavailable.

## Conditional cylinder at 7 ns

The 7 ns seed-0 calculation used the same corrected schedule and the
reference axis of [Figure 7b](https://arxiv.org/pdf/2612.39709v2#page=19).
All 781 regions ran in 16 batches under a 2 GiB forward memory budget.
Of 1,400 steps, 941 had a nonzero transverse field. The minimum inverse
kernel eigenvalue was 0.114391. All three reconstructions passed the
three-spin inequalities.

```bash
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --duration 7 \
    --backend torch-cuda --memory-budget 2147483648 --no-spin-flip-symmetry
```

| Reconstruction | Pepsy error | Plotted error | Max absolute difference from plotted prediction |
| --- | ---: | ---: | ---: |
| Linear | 1.658067% | Unavailable | Unavailable |
| Inverse | 0.269778% | 0.273717% | 3.69e-4 |
| Log | 0.334753% | 0.329056% | 2.16e-4 |

This is a close numerical comparison with a remaining discrepancy.
[Appendix D.1](https://arxiv.org/pdf/2612.39709v2#page=14) uses single
precision for GPU propagation from 15 spins upward and double precision
for smaller CPU cores. Pepsy used complex128 throughout on the RTX A5000.
On the first 20-spin
rectangle, serial unfused and batched fused local ZZ moments agreed within
$1.5\times10^{-15}$ at steps 500 and 1,400. The full run took 114.96 s
with other processes sharing the GPU.

We repeated the mixed run with `--gpu-min-size paper` and
`--precision paper`. Sending the smaller cores to Torch CPU changed
entries by at most $1.7\times10^{-13}$ compared with the same cutoffs
on CUDA. Separating adjacent transverse half steps did not reproduce
the plotted points either.

For the 279 regions at or above the 15-spin threshold, we also tested
the preparation tolerance of $10^{-12}$ and a 20-iteration limit.
We suppressed X-basis coefficients below $10^{-12}$ when applying
the interaction. All four size groups converged in eight iterations.
The largest Euclidean change from unpruned preparation was
$8.51\times10^{-13}$ before the single-precision conversion and
$4.66\times10^{-10}$ afterward. This checks the prepared kets only.

Changing only the fused complex64 diagonal phase from `sincosf` to
`__sincosf` had the largest effect on agreement. Both versions used
standard transverse rotations, normalized moments and double-precision
reconstruction. All 2,016 pairs were compared in the original order.

| Phase at 7 ns | Inverse error | Log error | Max inverse difference | Max log difference | Max squared-norm drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 0.270280% | 0.336498% | 4.54e-4 | 2.72e-4 | 3.32e-5 |
| Fast diagonal | 0.274255% | 0.328869% | 3.12e-5 | 2.22e-5 | 5.32e-5 |
| Plotted | 0.273717% | 0.329056% | — | — | — |

```bash
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --duration 7 \
    --backend torch-cuda --memory-budget 4294967296 --precision paper --cuda-fast-phase
```

The alternative ran 3,764 fused batch layers with a fast diagonal.
It reduced the maximum inverse difference by about 15 times and
increased norm drift. The paper does not specify the CUDA trigonometric
intrinsics. This sensitivity test leaves a residual and cannot identify
the authors' implementation. Pepsy keeps standard phases by default.

The fast-phase test at 20 ns gave log errors of 6.602835% on the
cylinder, 4.293970% on diamond and 27.866262% on dimerized cubic.
Maximum absolute differences from the corresponding Figure 7
predictions were 3.53e-5, 1.16e-5 and 1.92e-5. This change reduced
the difference for some cases and increased it for others.

## Precision and spin-flip symmetry

The [even sector](../../api/optimizers/ccs.md#use-spin-flip-symmetry)
reproduced the full complex128 matrices across all three durations.
The largest absolute entrywise difference was $1.57\times10^{-12}$.
In the table, errors are relative to the horizontal axis of
[Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19) for **seed 0**.
The plotted column uses the vertical axis of the same panel. These are
single-instance comparisons. The paper averages 20 instances in Table II.

| Duration | Reconstruction | Even complex128 | Even with paper cutoffs | Plotted |
| ---: | --- | ---: | ---: | ---: |
| 2 ns | Inverse | 0.262788% | 0.262788% | 0.262788% |
| 2 ns | Log | 0.323640% | 0.323640% | 0.323640% |
| 7 ns | Inverse | 0.269778% | 0.270280% | 0.273717% |
| 7 ns | Log | 0.334753% | 0.336498% | 0.329056% |
| 20 ns | Log | 6.601497% | 6.601183% | 6.602638% |

At 20 ns the inverse kernel failed positivity with a minimum eigenvalue
near −4146 in all three implementations. We retained the failure and
evaluated linear and log. The log reconstruction violated a three-spin
inequality (minimum −0.03405 with the paper cutoffs). The upper panel at
20 ns shows MPS-CCS. Only the lower panel supplies an OC-CCS prediction.

The [runner](../../../examples/ccs_annealing.py) applies the propagation
cutoffs in [Appendix D.1](https://arxiv.org/pdf/2612.39709v2#page=14).
At 2 ns every core uses double precision. The threshold for complex64
is 15 physical spins at 7 ns and 18 at 20 ns. We used one RTX A5000
for all sizes, double-precision preparation with no amplitude pruning,
and double-precision readout. The paper splits work across CPU and GPU
and prunes small amplitudes during GPU preparation. Matching the cutoffs
alone did not resolve the 7 ns difference.

```bash
for duration in 2 7 20
do
    python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" \
        --backend torch-cuda --memory-budget 2147483648 \
        --duration "$duration" --precision paper
done
```

Use `--precision native` for double precision throughout. Add
`--no-spin-flip-symmetry` to reproduce the full-space reference.
For 2 ns we reused the original NumPy reference. The 7 and 20 ns full
references used Torch CUDA. The following elapsed times are single
observations on a shared device. CUDA synchronization surrounded each
run and the 2 GiB budget let the planner change the number of batches.

| Duration | Even double (s) | Even with paper cutoffs (s) | Max matrix change from full double, paper cutoffs | Max squared-norm drift, paper cutoffs |
| ---: | ---: | ---: | ---: | ---: |
| 2 ns | 3.19 | 3.19 | 3.56e-14 | 3.63e-14 |
| 7 ns | 58.51 | 18.61 | 8.55e-5 | 3.32e-5 |
| 20 ns | 92.37 | 28.08 | 2.45e-5 | 9.46e-5 |

The 2 ns columns describe one double-precision run. An additional
all-complex64 propagation at 2 ns took 1.50 s and changed the inverse
error to 0.262638%. The full-space 20 ns run took 160.71 s.

To isolate storage, we capped the 7 ns run at eight cores per batch and
read only step 20. All three runs used the same 98 batches. Torch's peak
allocation includes the double-precision workspaces. A smaller ket alone
does not guarantee a lower peak.

| Representation | Largest propagating ket | Peak Torch allocation |
| --- | ---: | ---: |
| Full complex128 | 16 MiB | 672.3 MiB |
| Even complex128 | 8 MiB | 340.3 MiB |
| Even with 15-spin cutoff | 4 MiB | 340.3 MiB |

With automatic widths the 7 ns double run used 13 batches and peaked at
1260.4 MiB. The mixed run used 12 batches and peaked at 1700.4 MiB.
Specify a batch cap when peak memory matters more than throughput.

## Cubic benchmarks at 20 ns

We ran the conditional bath on the two cubic graphs using seed 0, the
corrected ADV1 schedule and a 4 GiB forward budget on one RTX A5000.
The single-precision threshold was 14 physical spins. The reference
bond dimensions were 1024 for diamond and 724 for dimerized cubic.
Only the lower panels of [Figure 7d–e](https://arxiv.org/pdf/2612.39709v2#page=19)
show OC-CCS. The table compares logarithmic reconstructions.

| Graph | Pairs | Pepsy error | Plotted error | Max absolute pair difference | Min G1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diamond cubic | 1,225 | 4.293802% | 4.294046% | 1.29e-5 | −0.04610 |
| Dimerized cubic | 1,431 | 27.866289% | 27.866197% | 1.68e-5 | −0.18677 |

Both inverse kernels were indefinite (minimum eigenvalues about −3091
and −213441, respectively). Linear errors were 22.135942% and 47.996134%.
All three 20 ns log reconstructions violated at least one
[Appendix G inequality](https://arxiv.org/pdf/2612.39709v2#page=18).
The close match to the plotted predictions therefore establishes agreement
with the published approximation for this seed, with no guarantee of
physical consistency or accuracy on other seeds.

```bash
for graph in diamond dimer
do
    python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" \
        --name "$graph" --duration 20 --precision paper \
        --backend torch-cuda --memory-budget 4294967296
done
```

## Periodic 4×4 quench

The input is $R_y(\pi/18)|0\rangle$ on each spin. Each period applies
$R_x(0.5)$, then $R_{ZZ}(-0.5)$ on all periodic bonds, then $R_x(0.5)$.
Over periods 1–20 the full-core result agreed with the archived
`torus4x4_dt025_s40/exact-batch.csv` within $7.4\times10^{-15}$ for
$\langle M_Z^2\rangle=N^{-2}\sum_{ij}C_{ij}$. Here the score is the mean
absolute error of **that scalar over time**. Averages exclude step zero.

| Cover | Bath | Linear MAE | Log MAE | Valid inverse steps |
| --- | --- | ---: | ---: | ---: |
| Two 12-spin strips and their 8-spin overlap | Isolated | 0.17615 | 0.17646 | 15/20 |
| Same strips | Frozen mean field | 0.08357 | 0.09965 | 12/20 |
| Same strips | Self-consistent | 0.10436 | 0.11981 | 10/20 |
| Same strips | Conditional | 0.10177 | 0.09526 | 18/20 |
| Full rectangle family, $q=8$ | Isolated | 0.23659 | 0.31257 | 5/20 |
| Full rectangle family, $q=8$ | Frozen mean field | 0.28695 | 0.35849 | 6/20 |
| Full rectangle family, $q=8$ | Self-consistent | 0.21681 | 0.31320 | 6/20 |
| Full rectangle family, $q=8$ | Conditional | 0.33089 | 0.30924 | 10/20 |
| Full rectangle family, $q=9$ | Isolated | 1.00914 | 0.40619 | 3/20 |
| Full rectangle family, $q=9$ | Frozen mean field | 1.02323 | 0.38280 | 3/20 |
| Full rectangle family, $q=9$ | Self-consistent | 1.06357 | 0.34832 | 5/20 |
| Full rectangle family, $q=9$ | Conditional | 1.53120 | 0.40565 | 1/20 |
| Full rectangle family, $q=12$ | Isolated | 0.64864 | 0.30681 | 4/20 |
| Full rectangle family, $q=12$ | Frozen mean field | 0.63966 | 0.35383 | 5/20 |
| Full rectangle family, $q=12$ | Self-consistent | 0.62005 | 0.30121 | 7/20 |
| Full rectangle family, $q=12$ | Conditional | 0.88365 | 0.42624 | 3/20 |

The archived real-Pauli DMT run at $\chi=64$, $\alpha=0.375$,
connected triples, had MAE 0.07374. We rechecked the recorded errors in
`pauli_64_ell3_a0.375.csv` against the same reference. The notebook accepts
its path through `PEPSY_DMT_CSV`. DMT was not rerun. Costs were unmatched.
The conditional bath helped the two strips but hurt the full $q=12$ cover.
In this polarized quench, disconnected overlaps can have nonzero raw
moments. All 224 weighted regions were retained at $q=12$.

## Mean-field checks

Run `python examples/ccs_mean_field.py` for the
[offline two-strip comparison](../../../examples/ccs_mean_field.py).
The full-core reference agreed with the archived exact-batch scalar
within $4.2\times10^{-15}$. Each gate-compatible bath agreed with its
schedule run to $10^{-11}$ in Z and $10^{-10}$ in log ZZ at every read.
For these strips, frozen fields gave the smallest linear MAE and conditional
projection gave the smallest log MAE. With all rectangles at $q=12$,
the self-consistent fields gave the smallest error of the four for both
reconstructions. Changing the cover had the larger impact.

The reciprocal update follows [the original CCS discussion](https://arxiv.org/pdf/2612.17309#page=3)
with independent bath clusters per region. The static variant
freezes the initial product moments. Both adapt mean field to the overlapping
cover. The quantitative quench results above are local measurements.
The [OC-CCS annealing paper](https://arxiv.org/pdf/2612.39709v2#page=10)
uses a different conditional projection.

With `python examples/ccs_mean_field.py --clusters`, each strip's
exterior row can be divided into two adjacent pairs or kept as one
four-spin cluster. In the overlap both exterior rows remain. At the
same 20 readouts the log MAE was 0.119807 for single spins, 0.152340
for pairs and 0.169073 for rows. All three backends gave those values
and passed the Z and ZZ replay checks. Larger bath clusters increased
the error on this cover. This quench is a local test of the reciprocal
model. The paper's conditional anneals use no such clusters.

The [field tests](../../../tests/test_ccs_mean_field.py) compare a coherent
pair and two exterior spins with dense exponentials at every step.
They include a shared bath neighbor and an exterior bond. The two-spin
nonlinear equations were integrated independently with SciPy DOP853.
Halving the step twice from 0.02 ns reduced the Z error by a factor of
four each time within 2%, consistent with second-order evolution.

For the 64-spin seed-0 cylinder at 2 ns, `--bath self-consistent` used
the spin-flip shortcut across the 693 regions. The linear, inverse and log
matrices matched the saved isolated results exactly. This checks symmetry
handling. The tilted quench and independent references exercise nonzero
feedback. On a small grid an explicit $+X$ product also reproduced the
named preparation with the shortcut disabled.

## Shared replay checks

The [replay example](../../../examples/ccs_replay.py) uses one ordered circuit
on six spins with the same snake map, a NumPy bond-one MPS and the equivalent
Pauli product density operator. The common observable is
`PauliMPO.collective_z_squared(6)`. Full-core replay, Pauli DMT at bond
cap 64 and MPS at cap 8 agreed within $2\times10^{-12}$ over three periods.
At period three they gave 0.573441. Log reconstruction on the shared
three-site cover gave 0.665174. The largest disagreement between cores
on a shared ZZ entry was 0.504759. This diagnostic requires no reference
but does not bound the global error.

Replaying the 4×4 discrete gates for 20 periods gave the following
maximum absolute discrepancies against the independent schedule path.
The comparison includes every site, pair and period.

| Cover | Z | Log ZZ | Largest raw ZZ disagreement |
| --- | ---: | ---: | ---: |
| Full 16-spin core | 7.8e-16 | 2.6e-15 | 0 |
| Two strips and their overlap | 8.4e-16 | 5.0e-15 | 0.578148 |
| All 224 weighted regions at cap 12 | 1.7e-14 | 1.9e-14 | 0.947190 |

The full-core gate result agreed with the archived exact scalar within
$3.5\times10^{-15}$. Repeating the seed-0 cylinder benchmark with the new
readouts reproduced all three saved ZZ matrices exactly for each bath.
The largest squared-norm deviations were $4.04\times10^{-14}$ isolated
and $3.19\times10^{-14}$ conditional.

## Native backend validation

The [backend guide](../../api/optimizers/ccs.md#select-a-state-backend)
describes the NumPy and Torch interface. These checks used complex128
with Torch 2.14.1+cu126 and an NVIDIA RTX A5000. Separate tests cover
complex64 state storage, device checks, snapshots, ground preparation
and differentiable replay.

For the polarized 4×4 quench, compare every period of the full core and
the two strips with each bath. Run the following from the repository root.

```bash
python examples/ccs_mean_field.py --backend numpy
python examples/ccs_mean_field.py --backend torch-cpu
python examples/ccs_mean_field.py --backend torch-cuda
```

| Backend | Max scalar difference from current NumPy across traces | Max full-core difference from archived exact-batch |
| --- | ---: | ---: |
| NumPy | 0 | 4.06e-15 |
| Torch CPU | 3.18e-14 | 4.39e-15 |
| Torch CUDA | 4.00e-15 | 4.17e-15 |

For the isolated 64-spin seed-0 cylinder, each rerun covered all 693
regions and 400 steps. The discrepancies below are maximum absolute
entrywise differences from the **saved pre-port NumPy matrices**.
These compare implementations. The Figure 7 errors above compare with
the paper's physical reference. Run `examples/ccs_annealing.py` with the
same data and `--backend` choice to repeat the calculation.

| Backend | Linear | Inverse | Log | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: |
| NumPy | 2.03e-14 | 3.87e-14 | 2.78e-14 | 132.6 |
| Torch CPU | 2.03e-14 | 3.06e-14 | 2.69e-14 | 368.3 |
| Torch CUDA | 1.79e-14 | 4.04e-14 | 2.75e-14 | 236.9 |

Processes ran concurrently, with one BLAS thread each and other checks
sharing the machine. Timings include first use and are unsuitable for a
controlled speed comparison. These runs preceded the batching and fusion
measurements below.

The [gradient checks](../../../tests/test_ccs_gradients.py) use NumPy
central differences for state, gate, field and coupling parameters.
The light-cone validator detaches its Torch snapshot. After validating, CCS
clones the original trainable gate to retain its graph. A second check
at the identity exercises equal eigenvalues. The inverse uses a native
solve and the matrix log uses the divided difference of log with limit
$1/x$ at equality. The [backend tests](../../../tests/test_ccs_backends.py)
also compare a full core with MPS exact-batch and verify the spatial
ordering across boundary operations.

## Batched execution on the 64-spin cylinder

These measurements used full kets before automatic spin-flip reduction.
Use `spin_flip_symmetry=False` for the same representation.

The [execution planner](../../api/optimizers/ccs.md#plan-memory-and-batch-execution)
grouped the 693 seed-0 regions by size into nine batches, the largest
with 110 states. The isolated runs used the same 2 ns schedule, $q=16$,
Torch 2.14.1+cu126, complex128, CuPy 14.1.1 and an NVIDIA RTX A5000.
After one two-step warm-up, we synchronized CUDA on both sides of each
`run_trajectory` call. Each call starts from the ground preparation and
reads only its last requested step. Times include the three reconstructions.

| Steps | Batch size | Fusion | Seconds | Peak Torch allocation (MiB) |
| ---: | --- | --- | ---: | ---: |
| 20 | 1 | Off | 40.274 | 14.8 |
| 20 | 1 | On | 25.765 | 14.8 |
| 20 | Auto | Off | 1.798 | 372.3 |
| 20 | Auto | On | 0.900 | 289.0 |
| 400 | Auto | Off | 14.457 | 372.3 |
| 400 | Auto | On | 2.663 and 1.486 | 289.0 |

At step 20 the maximum entrywise discrepancy across all three matrices
was $3.27\times10^{-14}$ or less relative to the serial unfused run.
At step 400 it was below $4.77\times10^{-14}$ relative to the saved
pre-port NumPy results. The two full fused timings bracket the unfused
run in execution order. These are local measurements with variable load.
The peak uses `torch.cuda.max_memory_allocated`, which excludes CUDA
context and other library allocations.

An independent rerun of step 20 on the final code used 69 batches on
each CPU backend and nine on CUDA. The maximum discrepancies from CUDA
over all three matrices were $2.50\times10^{-14}$ for NumPy and
$1.88\times10^{-14}$ for Torch CPU.

For the conditional 2 ns run, a 96 MiB budget produced 20 batches with a
100,420,096-byte estimate. The three matrices agreed with the saved
conditional results to $3.2\times10^{-14}$. Reproduce the budget check
with the same files as above.

```bash
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --backend torch-cuda \
    --batch-size 128 --memory-budget 100663296 --bath conditional
```

The [execution tests](../../../tests/test_ccs_execution.py) cover unequal
boundary degrees, budgets, ordered projections and matching circuit
streams. The [kernel tests](../../../tests/test_ccs_cuda.py) check the
CUDA stream and numerical agreement. The zero-field gradient check uses
finite differences with missing conditional neighbors in the same batch.

## Review of physics and numerical safeguards

The [original CCS prescription](https://arxiv.org/pdf/2612.17309#page=3)
gives the reciprocal approximation by dropping the product of fluctuations.
Pepsy evolves the spins in each bath cluster jointly, using incoming Z
moments for both ends of each cut. With symmetric initial states those fields
vanish. The [tilted quench](#periodic-44-quench) tests actual feedback.
The [OC-CCS construction](https://arxiv.org/pdf/2612.39709v2#page=3)
uses isolated or conditional boundaries and independent regional solves.
The [guide](../../api/optimizers/ccs.md#what-the-papers-cover) describes
the scope of this implementation.

- **Counting and order.** The review compared 250 small covers with
  direct inclusion-exclusion and 48 mapped schedules with other site
  orderings across the four baths. The maximum discrepancy over the mapped
  results was below $4\times10^{-13}$. Site validation now rejects duplicate
  coordinates and integer aliases within a region before forming sets.
- **Preparation.** When the low-energy doublet is numerically unresolved,
  diagonalizing the full matrix can select a symmetry-breaking vector.
  The [regression](../../../tests/test_ccs_parity_math.py) checks parity
  and the full Hamiltonian residual for an eight-spin ferromagnetic ring
  in both precisions. Full propagation expands the even ground vector.
- **Autodiff.** The [gradient checks](../../../tests/test_ccs_gradients.py)
  compare NumPy finite differences with Torch reverse and forward
  derivatives. They include identity gates, repeated positive eigenvalues,
  a shared bath spin at zero net field and an entirely diagonal schedule.
  The latter keeps a connected zero derivative without rounding the ket.
  At zero splitting the conditional energy uses the zero subgradient.
- **Reconstruction.** A singular all-ones matrix can have a tiny positive
  computed minimum on CUDA. A Cholesky check on borderline spectra
  preserves [linear readouts](../../../tests/test_ccs_batch_reconstruction.py)
  when an inverse fails. No spectral shift or clipping is used.
  A separate test injects a failed spectral exponential after the local
  checks. The direct exponential retry recovers the expected normalized
  pair on NumPy, Torch CPU and CUDA.
- **Planning.** The [execution tests](../../../tests/test_ccs_execution.py)
  check the budget before interpolation, bound the expanded grid by the
  final requested step and check dense even-sector workspace. Forward
  estimates exclude supplied rows, autograd storage and allocator overhead.
- **Regression.** A fresh CUDA run with the paper cutoffs reproduced every
  available entry of the saved cylinder matrices exactly at 2, 7 and 20 ns.
  The unresolved 7 ns discrepancy is largest for inverse, with a maximum
  absolute pair difference of $4.54\times10^{-4}$.

## Implementation and upstream review

- **Adopt** a shared bath configuration with independent mutable exterior
  states. The [schedule adapter](../../../src/pepsy/optimizers/ccs/_ising.py)
  binds the bonds and handles conditional projection. Schedule and replay
  both use the [field model](../../../src/pepsy/optimizers/ccs/_bath.py).
  A [batched implementation](../../../src/pepsy/optimizers/ccs/_batch_field.py)
  groups sparse reductions by degree without sharing exterior states.
  [Multi-spin baths](../../../src/pepsy/optimizers/ccs/_cluster_bath.py)
  share the same cut convention and use exact internal ZZ phases.
  The [cluster tests](../../../tests/test_ccs_cluster_bath.py) include
  independent dense trajectories, gate replay, rollback and gradients.
- **Adopt** Torch transfers between the existing Pepsy CPU and CUDA
  backends. The [dispatcher](../../../src/pepsy/optimizers/ccs/_placement.py)
  overlaps one prefetched CPU batch with CUDA, subject to memory and
  gradient checks. The [placement tests](../../../tests/test_ccs_placement.py)
  exercise both directions of spillover and the fixed split.

- **Adopt** the Pepsy MPS stream parser, light-cone unitary validation,
  DMT coordinate mapping and exact-batch fusion for internal circuit segments.
  Ordered axes are restored at readout. Circuit runs stage the changed
  vectors together. Ising schedules stream one batch at a time.
- **Adopt** Pepsy's `ClusterLattice`, the BP intersection closure, and the
  CPU single-qubit update from MPS exact-batch. Quimb's
  `gen_region_counts(regions, autocomplete=True, autoprune=True)` counts
  subsets. We pass the completed intersection family with `autocomplete=False`
  to retain intersections of three or more maximal rectangles.
- **Adopt** Pepsy's sample converters and Autoray dispatch with native
  NumPy or Torch statevectors, real symmetric spectral functions and
  device-local ground preparation. NumPy retains the SciPy fallback.
  The exact-batch gate classifier now preserves forward duals as well as
  reverse gradients. The tensor gates and DMT kernels are unchanged by CCS.
- **Adopt** the [Torch custom derivative interface](https://docs.pytorch.org/docs/2.14/notes/extending.func.html)
  for the dense ground vector and matrix logarithm. The custom rules
  use first-order responses with fixed primal eigenpairs. The installed
  Torch 2.14.1+cu126 build exposes `forward_ad.unpack_dual`.
- **Compatibility shim.** Under `torch.func` a constant intermediate
  can lack addressable storage even if its own tangent is absent.
  [Array handling](../../../src/pepsy/optimizers/ccs/_arrays.py) checks
  for the transform guard also used by Pepsy's Torch linear algebra.
  While active, small control vectors use scalar reads and the CUDA path
  avoids raw pointers. CPU and CUDA tests cover a frozen field and
  a strong bond through the ground and log rules.
  The [replay regression](../../../tests/test_ccs_gradients.py) also
  exposed a NumPy export of fixed gates under `torch.func.jvp` and
  `torch.func.grad`. The [exact-batch classifier](../../../src/pepsy/optimizers/mps/_exact_batch.py)
  now shares the transform guard with CCS and skips both diagonal and
  structured host inspection. The [MPS check](../../../tests/test_mps_exact_batch.py)
  exercises the CPU affine phase path at a reduced size threshold.
  Higher-order derivatives and general vectorized transforms remain
  unverified.
- **Adopt** optional CuPy compilation for shared-memory X rotations and
  the final ZZ phase on contiguous Torch CUDA buffers. Use Torch's current
  stream. Keep trainable tensors on the differentiable array path.
- **Adopt** dense even-sector indexing for Ising schedules, with the
  omitted flip acting on the complementary word. The [math tests](../../../tests/test_ccs_parity_math.py)
  check dense references and Torch ground derivatives. The
  [symmetry](../../../tests/test_ccs_spin_flip.py) and
  [precision](../../../tests/test_ccs_precision.py) checks exercise
  ordered baths, mixed sizes and fallback. Autoray `astype` and `flip`
  dispatch on NumPy and Torch in the installed stack below.
- **Defer** blocked MPS-CCS and
  DMT-assisted bath dynamics. This path introduces no symmetry, contraction
  or backend dispatch shim. Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
  [Autoray](https://github.com/jcmgray/autoray), [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
  and [changes](https://cotengra.readthedocs.io/en/latest/changelog.html),
  [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  and [source](https://github.com/jcmgray/symmray).

The shared Python 3.12 stack used NumPy 2.5.2, SciPy 1.17.1, Quimb 1.15.0,
Cotengra 0.8.5.dev2+g6d7f7578b, Autoray 0.8.4 and Numba 0.67.0.
The installed Pepsy environment used NumPy 2.5.5, SciPy 1.18.1, Quimb 1.16.0,
Cotengra 0.8.4, Autoray 0.11.0, Symmray 0.5.0 and Numba 0.68.1.
Both exposed the same count signature. See the
[session record](../../../history/2026-12-29-coherent-cores.md) for tests.
