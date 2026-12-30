# Blocked MPS review, 2026-12-29

The [adaptive rank experiment](2026-12-29-blocked-ensembles.md) selected
its settings on the 2 ns cylinder. We held those settings fixed on
the other four cases. Each run used the [blocked solver](../../api/optimizers/blocked_mps.md),
spin-flip symmetry, ADV1, NumPy complex64 propagation and double readout.
The hard cap and the relative discarded-weight cutoff $10^{-7}$ apply
to the two parity sectors together.

## Coverage and consistency

We completed all 70 seed positions from
[Table III](https://arxiv.org/pdf/2612.39709v2#page=17) with weighted
ordering, a hard cap of 32, a working cap of 16 and an adaptive
tolerance of $10^{-4}$. Table III uses a hard cap of 128. These
lower-rank runs test coverage, cost and physical consistency.

| Case | Seeds | Lowest G1 | Median seconds per seed |
| --- | ---: | ---: | ---: |
| Cylinder 2 ns | 5 | 0.06394 | 57.83 |
| Cylinder 7 ns | 5 | 0.0001734 | 156.57 |
| Cylinder 20 ns | 20 | 4.15e-7 | 80.70 |
| Diamond 20 ns | 20 | 2.38e-6 | 99.24 |
| Dimer 20 ns | 20 | 4.39e-8 | 127.42 |

Every case satisfied all three-spin G1 inequalities, had a positive
semidefinite ZZ matrix within $10^{-10}$ and met the global rank cap.
The largest deviation of squared norm from one was $1.50\times10^{-5}$.
We also checked the input digests, physical spin order, zero Z, unit
diagonal, symmetry and split counts. The saved data include another
15 weighted 2 ns runs, 20 ordinary 2 ns rank-32 runs and five ordinary
2 ns rank-128 runs. The [previous notes](2026-12-29-blocked-ensembles.md)
describe those comparisons. The rank-32 runs preceded identity routing.
The final solver was checked against the earlier probe on CPU and CUDA.

To reproduce the lower-rank coverage, follow the
[data instructions](2026-12-29-coherent-cores.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_mps_ensemble "$DATA" "$OUTPUT" --chi 32 \
    --block-order weighted --adaptive-chi 16 --adaptive-tolerance 1e-4 \
    --diagnostics-only --pdf "$DATA/paper.pdf"
```

Replace `--diagnostics-only` with `--score-only` to compute ensemble
means once the King archive is in the input directory. Use the same
settings to validate each saved prediction before scoring.

## Seed zero across the five cases

Pair error uses the distinct upper triangle and the reference
coordinates from [Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19).
The paper columns reproduce [Table IV](https://arxiv.org/pdf/2612.39709v2#page=18).
Input 32 uses the supplied order and the ordinary cutoff. Both weighted
settings use a working cap of 16. Their adaptive tolerances are
$10^{-4}$ at cap 32 and $10^{-6}$ at cap 128.

| Case | Input 32 | Weighted 32 | Paper 32 | Weighted 128 | Paper 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cylinder 2 ns | 62.131% | 38.281% | 61.592% | 8.828% | 11.267% |
| Cylinder 7 ns | 36.294% | 47.737% | 35.669% | 7.911% | 4.919% |
| Cylinder 20 ns | 8.953% | 17.417% | 8.596% | 0.807% | 0.672% |
| Diamond 20 ns | 16.730% | 28.667% | 10.323% | 2.031% | 0.456% |
| Dimer 20 ns | 12.338% | 32.358% | 12.397% | 1.078% | 1.032% |

| Case | Pepsy seconds at cap 128 | Paper seconds at 128 | Splits missing the adaptive tolerance |
| --- | ---: | ---: | ---: |
| Cylinder 2 ns | 416.94 | 1,663.64 | 5,001 / 55,601 |
| Cylinder 7 ns | 1,273.79 | 5,814.35 | 11,921 / 169,169 |
| Cylinder 20 ns | 342.02 | 2,136.20 | 170 / 81,796 |
| Diamond 20 ns | 663.87 | 1,895.95 | 5,504 / 86,636 |
| Dimer 20 ns | 488.90 | 1,313.70 | 2,868 / 113,740 |

The 2 ns case was used for tuning. The rank-32 weighted variant
increased the error on all four other cases. Changing ordering and
tolerance together prevents attribution to either choice alone.
At cap 128 the largest remaining absolute error gap was on the 7 ns
cylinder. The largest error ratio was on the diamond. The authors'
exact cylinder and diamond block orders were unavailable. Leave input
ordering and the ordinary cutoff as defaults.

Pepsy times are single observations on a shared Xeon W-3375, with
one numerical library thread per calculation. They include solver
construction, preparation, real time and readout. The paper used a
Core Ultra 7 265H with different timing boundaries. Adaptive ranks
also change the amount of work. A controlled speed ratio would need
matched hardware, solver settings and accuracy.

For example, reproduce the long cylinder run with

```bash
python -m examples.ccs_blocked_mps "$DATA" --name cylinder --duration 7 \
    --symmetry --chi 128 --block-order weighted --adaptive-chi 16 \
    --adaptive-tolerance 1e-6 --pdf "$DATA/paper.pdf"
```

## Independent comparison

King's [correlation archive](https://zenodo.org/records/14063693)
remained unavailable. We obtained the first five double-precision
rank-128 predictions for each case from
[CCS-experiments](https://github.com/IraitzM/CCS-experiments/tree/bcf19f0773102abf33f58bdcb008220c8afa558b/results/mps).
We verified all 25 files against the Git tree at `bcf19f07`. That
[runner](https://github.com/IraitzM/CCS-experiments/blob/bcf19f0773102abf33f58bdcb008220c8afa558b/scripts/run_mps_ccs.py)
saves pair predictions and relative errors. Its
[reference selection](https://github.com/IraitzM/CCS-experiments/blob/bcf19f0773102abf33f58bdcb008220c8afa558b/src/css_experiments/data.py)
matches the five King bond dimensions. Recomputing the five seed-zero
errors with [Figure 7](https://arxiv.org/pdf/2612.39709v2#page=19)
agreed with the stored percentages to within $10^{-9}$ percentage points.

For each seed let $x$ be Pepsy's pair vector, $a$ the independent
prediction and $r$ the unavailable reference. Given the independent
score $e=\|a-r\|/\|r\|$, set $d=\|x-a\|/\|a\|$ and
$b=e\|x\|/\|a\|$. If both runs use the same reference, the triangle
inequality applied to the three vectors after inversion gives

$$
{\color{blue}|d-b|}\ \leq\ \frac{\|x-r\|}{\|r\|}\ \leq\ {\color{purple}d+b}.
$$

This follows from $I(v)=v/\|v\|^2$ and
$\|I(u)-I(v)\|=\|u-v\|/(\|u\|\|v\|)$ for nonzero vectors.
The interval accounts for the unknown direction of the independent
prediction's error. These are deterministic bounds conditional on
the reported scores. Each column averages the five per-seed values.
The three 20 ns rows cover only five of the twenty Table III seeds.

| Case | Pepsy setting | Distance to independent run | Lower bound | Upper bound |
| --- | --- | ---: | ---: | ---: |
| Cylinder 2 ns | Input 32 | 65.56% | 50.85% | 80.27% |
| Cylinder 2 ns | Weighted adaptive 32 | 38.86% | 26.59% | 51.12% |
| Cylinder 2 ns | Input 128 | 6.16% | 4.10% | 16.42% |
| Cylinder 7 ns | Weighted adaptive 32 | 53.88% | 45.47% | 62.29% |
| Cylinder 20 ns | Weighted adaptive 32 | 18.18% | 17.38% | 18.98% |
| Diamond 20 ns | Weighted adaptive 32 | 22.61% | 14.64% | 30.58% |
| Dimer 20 ns | Weighted adaptive 32 | 26.34% | 24.97% | 27.71% |

The 2 ns rank-128 interval includes the paper's 11.5026% ensemble
error. It is too wide to establish agreement. The ensemble runner
keeps all missing reference means null.

## Compression and dispatch

**Adopt** Quimb 1.16.0 `Tensor.add_tag` to mark identity sites on the
private MPO template. The original operator remains available for
overlap measurements. Direct replay copies the two branches across
gaps. At active sites with two incoming and two outgoing branches
the operator depends only on their relative parity. Each parity product
is computed once per ket block. [Regression tests](../../../tests/test_ccs_star_compression.py)
remove the tags and compare the explicit and routed contractions on
entangled dense and Z2 inputs.

The [two-instance probe](2026-12-29-blocked-ensembles.md#batched-compression)
gave identical saved pair matrices before and after this change for
all four combinations of separate and batched runs on Torch CPU and
CUDA. After the change, CPU took 2.57 s separately and 2.24 s batched.
CUDA took 31.81 s and 27.85 s respectively on the shared RTX A5000.
The change in elapsed time across sessions is too small to attribute
to identity routing alone.

A separate host profile of the batched CUDA probe spent 22.21 of
28.34 s in 1,271 Torch SVD calls. The 672 spectrum transfers took
1.05 s. These host times include synchronization with queued work.
The small independent factorizations and per-bond dependencies limit
throughput. Device memory was ample for this probe.

**Adopt** Pepsy's existing `TorchLinalgConfig.activated()` for the
optional `--svd-driver` setting in the two benchmark runners. With
Torch 2.14.1+cu126 we compared the two non-approximate drivers on the
same four intervals, including readout and synchronizing around the
timed work. Each of three processes warmed both drivers before their
respective measurements. The second process reversed their order.

| CUDA driver | Seconds for both seeds | Median | Max absolute ZZ difference from Torch CPU |
| --- | --- | ---: | ---: |
| `gesvd` | 14.22, 14.78, 14.90 | 14.78 s | 9.68e-6 or less |
| `gesvdj` | 26.40, 28.64, 27.23 | 27.23 s | 8.95e-6 or less |

On this probe `gesvd` was 1.84 times as fast. Within each driver the
three outputs were identical. The maximum difference between drivers
was $2.66\times10^{-6}$. **Defer** changing the library default based
on a single GPU, small panels and a short trajectory. The
[ensemble regression](../../../tests/test_ccs_ensemble.py) checks
driver dispatch, restoration and detection of mixed settings on resume.
