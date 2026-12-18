# 2026-12-18 — Complex CMI versus BP on flat PEPS

- Scope — review the complex CMI sweep and compare its scalar estimates with
  exact contractions, plain D1BP, and D1BP window products. The complex CMI
  implementation is local on top of `develop` at `9b32449`.
- Inputs — open square single-layer PEPS with virtual legs only. The target
  is the complex scalar amplitude. The weak-phase family uses entries
  $\exp(0.7X+0.25iY)$, and the complex-Gaussian family uses $X+iY$, with
  independent standard normal $X,Y$. Every site is Frobenius-normalized.

## Method

The 6×6 cases use bond dimensions $D=2,3$ and seeds 17, 42, and 83 for both
families. The 10×10 check uses $D=3$ and seed 17. Exact row and column sweeps
agree to relative tolerance $3\times10^{-9}$, as do direct greedy
contractions on the 6×6 cases. The error metric is $|z-z_{\rm exact}|/|z_{\rm
exact}|$, so it includes phase error. CMI absorbs one full column per step.
CMI-0, CMI-2, and CMI-4 use centered overlaps of zero, two, or four cut legs.

CPU measurements use complex128 and one BLAS thread on an Intel Xeon
W-3375, with Quimb 1.16.0 and Cotengra 0.8.4. Reported times are warmed
evaluation times. BP timings separate the fixed-point solve from a plain
BP estimate and from window contractions using the frozen messages.

## 6×6 weak-phase inputs

Each table entry is the median relative error and warm time for three seeds.
D1BP converged on all six inputs at tolerance $10^{-10}$. The median solve
took 83 ms at $D=2$ and 69 ms at $D=3$.

| Method | $D=2$ error | $D=2$ ms | $D=3$ error | $D=3$ ms |
| --- | ---: | ---: | ---: | ---: |
| Exact columns | Reference | 1.65 | Reference | 1.76 |
| CMI-0 | 3.28e-3 | 6.64 | 1.06e-3 | 7.40 |
| CMI-2 | 1.05e-4 | 6.83 | 5.49e-5 | 7.93 |
| CMI-4 | 2.51e-6 | 7.08 | 1.37e-5 | 8.75 |
| Plain D1BP | 3.83e-3 | 2.13 | 2.45e-3 | 2.15 |
| D1BP 2×2 windows | 4.23e-4 | 64.4 | 1.85e-4 | 65.2 |
| D1BP 3×3 windows | 1.21e-5 | 56.8 | 5.92e-6 | 57.4 |
| D1BP 4×4 windows | 1.82e-6 | 39.3 | 2.91e-7 | 40.6 |

CMI-4 improved on plain BP by about 1,500× at $D=2$ and 180× at $D=3$ in
median relative error. The 4×4 BP windows gave lower median errors with
higher warm evaluation times.

## 6×6 complex-Gaussian inputs

| Method | $D=2$ median error | $D=3$ median error |
| --- | ---: | ---: |
| CMI-0 | 84.6% | 101% |
| CMI-2 | 54.0% | 101% |
| CMI-4 | 43.4% | 63.9% |
| CMI adaptive, two shared legs | 28.4% | 80.1% |
| Plain D1BP, last parallel iterate | 375% | 102% |
| D1BP 4×4, same frozen messages | 154% | 176% |

None of the six Gaussian cases reached $10^{-10}$ in 240 BP iterations
under the tested configurations. These included undamped parallel updates,
phase-fixed parallel damping at 0.35 and 0.65, sequential DIIS, and
phase-fixed sequential damping at 0.45. The parallel runs in the table
report the last iterate of the 0.65-damped attempt. They are diagnostics of
unconverged boundaries. An extended sequential run at $D=2$, seed 42,
converged in 484 iterations and had 143% error for plain BP and 129% for
4×4 windows. CMI-4 gave 62.2% error on that same input.

The median squared norm discarded on the first CMI-4 cut at $D=3$ rose from
$4.24\times10^{-7}$ on weak-phase inputs to $1.15\times10^{-2}$ on Gaussian
inputs. End-to-end scalar errors are larger on the Gaussian cases.

## 10×10 check and GPU batch

For the weak-phase 10×10, $D=3$ case, CMI-4 had $1.54\times10^{-7}$ error
in 417 ms, and converged 4×4 BP windows had $1.70\times10^{-6}$ error in
267 ms after a 222 ms solve. Exact columns took 70 ms warm. On the Gaussian
case, CMI-4 gave 90.4% error and the tested parallel BP solves failed to
converge. The estimated peak for exact columns was 355,293 entries. It was
2,147,904 entries for CMI-4, including the doubled-network Gram contractions.
On 6×6, $D=3$, the corresponding estimates were 5,211 and 7,371 entries.

On an RTX A5000, a fixed CMI-4 JAX batch of the six 6×6, $D=3$ inputs took
3.45 ms per warm compiled batch with complex64 and highest matmul precision.
The first whole-sweep JIT call took 1.53 s after eager preparation. The
largest relative difference from the complex128 CPU CMI estimates was
$6.03\times10^{-6}$. These timings are for CMI and reported separately
from the CPU BP comparison.

## Review and reproduction

An independent sweep materialized each complex frontier and used a direct
conditional SVD in place of the Gram projection. Across 28 comparisons
covering both families, both grid sizes, and overlaps two and four, the
largest relative difference was $1.05\times10^{-13}$. The reviewed CMI
implementation passed 190 focused tests with 29 skips. A targeted CPU
Torch and JAX run passed all 11 CMI tests.

Benchmark scripts, per-seed complex amplitudes, solver residuals, and raw
timings are in `/tmp/pepsy-complex-flat-peps.HPNUEo/`.
