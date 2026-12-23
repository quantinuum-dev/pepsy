# Analytical Ising tVMC on 23 December 2026

The [backend](../../api/vmc.md#analytical-ising-peps-time-evolution)
reproduces the archived CPU fit. The reduced-sample 98-spin trajectories
show large energy drift. Use the long-time runs to diagnose sensitivity.

## Implementation status and remaining work

Commit `6047a223` adds `AnalyticIsingVMC` and `VMC(..., backend="analytic")`.
The opt-in solver supports dense spin-½ PEPS on open grids with holes,
unequal bond dimensions and site-dependent X, Z and ZZ terms. It includes
mixed Metropolis and heat-bath sampling, a resampled midpoint step and
shift selection on validation chains separate from the held-out test.
The analytical derivatives omit the response of boundary compression
when truncation occurs.

**Use CPU/MPI for the measured 4,096-draw fit.** The RTX A5000 shortened
the solve, but assembling the Gram matrix on the GPU increased total fit
time from 32.96 to 44.19 seconds. Sampling and contractions run on CPU
in both modes. Profile GPU Gram assembly and compare effective samples
per second before choosing hardware for a larger run.

**The main open question is convergence on 98 spins.** The six new runs
used 128 training draws per stage. The earlier production run remains
paused. On one fixed state, increasing the training set from 128 to 4,096
draws reduced held-out error from 59.24% to 15.44% with shift selection.
This leaves the sample count needed for a full trajectory unknown.

### Proposed convergence checks

1. Start from the archived D = 4 state at t = 0.10. Compare 512, 2,048
   and 4,096 training draws per stage through t = 1 at Δt = 0.05, χ = 48,
   shift 10⁻⁴ and zero previous-velocity weight. Track effective sample
   counts, held-out error and energy drift against the early reference.
2. Repeat across independent seeds. Vary one control at a time to test
   validation-selected shifts and Δt = 0.025. Check whether observables
   stabilize within the uncertainty across seeds.
3. Extend the higher-sample runs through t = 6. Compare D = 2 and D = 4
   with fresh readout chains and quantify the effect of their different
   preparation steps before attributing differences to bond dimension.

## Full grid preflight

**Prepared only.** The [pilot preset](../../../examples/analytic_ising_10x10.args)
includes both missing corners. Preflight counted 100 spins, 180 bonds and
36,992 complex parameters at D = 4. This changes the Hamiltonian, so the
98-spin reference below cannot validate this grid. The earlier paused
calculation is unchanged.

The proposed CPU/MPI pilot uses seed 20261230, χ = 48 and two Strang
steps to prepare t = 0.10. It schedules 18 midpoint steps of Δt = 0.05
through t = 1, checkpointing after each completed step. For a first
timing comparison use 16 CPU ranks with one BLAS thread per rank.

- Each stage starts with 16 retained draws per chain and can double to
  32. The 128 training chains give 2,048–4,096 draws. Validation and
  held-out sets each have 16 separate chains. Stop if the training
  observables miss ESS ≥ 1,536 or split R̂ ≤ 1.05 at the cap. The
  endpoint measurement uses 4,096 fresh draws.
- The [fit policy](../../api/vmc.md#analytical-ising-peps-time-evolution)
  uses two balancing sweeps, relative singular cutoff 10⁻⁵ and a 10%
  relative update limit. Among eligible shifts from 10⁻⁵ to 10⁻¹, choose
  the largest within one paired standard error of the best validation
  score. These are proposed thresholds. Their effect on accuracy, mixing
  and elapsed time is unmeasured.
- At the sample cap, a full complex128 design before MPI partitioning
  would occupy 2,890 MiB and one training Gram matrix up to 256 MiB.
  Peak memory also includes derivative caches, eigenvectors, temporary
  arrays and solver workspaces.

From the repository root, preview settings without initializing MPI or
CUDA, sampling, evolving or writing results.

```bash
python examples/analytic_ising_wall.py @examples/analytic_ising_10x10.args --dry-run
```

The preset itself selects preflight. An actual run would require an
explicit `--no-dry-run` after the preset. No job was launched.

**Adopt** Pepsy's existing diagonal PEPS bond balancing and the upper
triangle option of the Hermitian eigensolver for SciPy's Gram update.
The [fixed-input checks](../../../tests/test_vmc_regularization.py)
compare with a direct SVD and check the selection and rejection rules.
The prepared environment uses NumPy 2.5.5 and SciPy 1.18.1. Preflight
checked discovery of mpi4py 4.1.2 only. MPI execution, GPU execution and
trajectory convergence with this policy remain unverified.

## Fresh endpoints at t = 6

All six 98-spin trajectories finished. Values are means ± sample standard
deviations over **three evolution seeds** per bond dimension. The reference
is Eli's archived MPS scan for the same wall. The D = 4 energy discrepancy
is 43.4% of the MPS magnitude. D = 2 gives 47.3%. Neither is converged.

| State | Energy per spin | Imbalance | Anti-aligned bonds |
|---|---:|---:|---:|
| MPS χ = 2,048 | −1.742653 | 0.749846 | 19.747 |
| PEPS D = 2 | −0.9176 ± 0.0325 | 0.5773 ± 0.0132 | 56.03 ± 1.63 |
| PEPS D = 4 | −0.9870 ± 0.0162 | 0.6203 ± 0.0158 | 51.75 ± 0.58 |

Across both stages from t = 5 onward, the D = 2 training and held-out
relative derivative errors averaged 0.24% and 75.13%. D = 4 gave 0.18%
and 73.14%. The largest regularized solve residual in the 708 stages
was 5.44 × 10⁻¹⁴. No SVD was cap-limited. The maximum retained ranks
were 20 and 34 respectively. The original scalar CPU contraction agreed
with the local energies of eight readout configurations per D = 4
trajectory to within 8.3 × 10⁻¹⁴ absolute. Raising the boundary cap
alone would not address the poor held-out predictions.

### Hybrid stage timings

Median seconds across 177 steps per D with 16 CPU ranks and one RTX A5000.
The same site environment supplies both the connected flip and derivative.
Their joint time includes MPI transfer. The components have separate
medians. Setup took 0.005 s for D = 2 and 0.028 s for D = 4 at the
median, with 0.34 s for first device initialization. Peak Torch allocations
during evolution were 26.9 MiB and 260.5 MiB respectively.

| D | Stage | Sampling | Flips and derivatives | Gram | Solve and velocity | Total |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Start | 0.572 | 0.171 | 0.015 | 0.014 | 0.779 |
| 2 | Midpoint | 0.552 | 0.167 | 0.015 | 0.014 | 0.763 |
| 4 | Start | 1.581 | 0.486 | 0.042 | 0.016 | 2.143 |
| 4 | Midpoint | 1.681 | 0.495 | 0.042 | 0.016 | 2.173 |

## Fixed state and identical draws

The last midpoint stage of the earlier Δt = 0.05, seed 20261225 run has
36,544 complex parameters at t = 0.975. The archived file is
`cpu_chi48_20261223/dt050_s20261225/stage0035.npz`. Reorder its snake
columns to row-major order, retain all 4,096 training draws (4,048 distinct)
and use all 512 separate draws for testing. Use χ = 48, relative discarded
norm target 10⁻⁸ and a single shift of 10⁻⁴.

| Six ranks | Contractions and transfers | Gram | Solve and velocity | Total | Relative velocity difference from archive |
|---|---:|---:|---:|---:|---:|
| CPU | 21.42 s | 9.17 s | 2.36 s | 32.96 s | 4.78 × 10⁻¹³ |
| CPU + RTX A5000 | 21.85 s | 21.88 s | 0.45 s | 44.19 s | 4.92 × 10⁻¹² |

Both fits reproduced 1.178% training and 15.247% held-out relative
tangent errors. The largest rank was 11. The peak CUDA allocation was
7.14 GiB. These are individual synchronized warm timings on a shared
Xeon W-3375 host, one BLAS thread per rank, eager complex128 with no JIT.
They exclude sampling and device initialization. The GPU accelerated
the solve. For this workload CPU Gram assembly was faster.

For a separate shift sweep, split the 32 test chains into 16 validation
and 16 held-out chains. Take successively longer prefixes of the training
chains. The held-out column uses only the last 256 draws. All candidates
share one Gram matrix. A repeat at 4,096 returned an identical velocity.

| Training draws | Selected shift | Held-out error | At a fixed shift of 10⁻⁴ |
|---:|---:|---:|---:|
| 128 | 10⁻² | 59.24% | 59.17% |
| 512 | 10⁻⁵ | 34.54% | 34.61% |
| 2,048 | 10⁻⁵ | 23.61% | 23.68% |
| 4,096 | 10⁻⁵ | 15.44% | 16.79% |

On this batch sample count had a larger effect than tuning the shift.
Choosing among 10⁻⁵, 10⁻⁴, 10⁻³ and 10⁻² by validation error does not
guarantee improvement on independent chains.

## Four-spin reference through t = 6

The [small-system check](../../../tests/test_vmc_analytic.py) keeps the
central 2 × 2 wall, removes external gates and compares with exact evolution
from each dimension's own t = 0.10 state. With all 16 strings weighted by
their current Born probabilities and shift 10⁻⁹, the final infidelities are

| D | Δt = 0.05 | Δt = 0.025 | Δt = 0.0125 |
|---:|---:|---:|---:|
| 2 | 0.10776 | 0.10850 | 0.10906 |
| 4 | 0.002089 | 0.0001299 | 0.00000810 |

At D = 2 the mean tangent residual remained near 9.8%. D = 4 resolved
the tangent to below 10⁻⁸ on average, and halving the step reduced
infidelity by about 16×. This isolates the midpoint and exact weighted
fit. Sampling the four-spin problem at Δt = 0.025 with 32 chains,
eight consecutive draws, four validation and four test chains per stage
and shifts 10⁻⁶, 10⁻⁴ and 10⁻² gave much larger final infidelities.
Across the three wall seeds the ranges were 0.60–0.79 (D = 2) and
0.76–0.90 (D = 4). Increasing bond dimension alone cannot resolve
the sampling error.

## Sampling

On the archived t = 1 tensors, initialize from the first draw of each of
128 fresh chains, then record 16 consecutive sweeps with seed 853.
The 50% Metropolis mixture increased mean spin changes per sweep from
9.63 to 10.74. The lag-one imbalance correlation fell from 0.341 to 0.241.
Estimated effective imbalance counts rose from 1,184 to 1,479 in 10.18
and 10.34 seconds respectively. Wall-length effective counts went from
1,816 to 1,780. These short-chain estimates use the pooled draw variance
divided by the variance of the grand mean across independent chains,
capped at 2,048. Both proposals accepted all full sweeps in this check.

### Follow-up on sampling cost and restarts

On the same archived D = 4 state at t = 1, use the first 16 chains
and four draws per chain with seed 853, mix 0.5, χ = 48 and cutoff
10⁻⁸. On one CPU process with one BLAS thread, alternate the order of
the original and updated samplers over five pairs. Median sampling time
fell from 1.965 to 1.615 s (17.8%). All 64 configurations matched
elementwise in every pair. Both paths used 6,413 SVDs with maximum
rank 11. This measures sampling on a fixed state. End-to-end speed and
late-time mixing remain open.

**Adopt** SciPy 1.17.1 complex128 LAPACK `zgeqrf` and `zungqr` for
small reduced QR factorizations. Copy the triangular factor before
materializing Q. NumPy 2.5.2 remains the fallback for larger matrices or
absent SciPy. The compression criterion, sweep proposals and Metropolis
correction are unchanged. The [regressions](../../../tests/test_vmc_analytic.py)
check rank-deficient matrices, compressed derivatives, replay after
interruption, and failure of an individual shift or a midpoint stage.

The [restart guide](../../api/vmc.md#analytical-ising-peps-time-evolution)
describes the new snapshot format and optional stopping limits. A
checkpoint contains the last completed step. Older wall files and the
paused NetKet calculation do not carry this format.

### Batched joins and adaptive sampling

The next check compares the implementation at `d97876d4` with batched
fixed-cut joins and reuse of the sampler's row environments. Both use
the reduced QR above. Keep the same 16 chains from the archived t = 1
state, six retained draws per chain, no burn-in, stride one, seed 853,
mix 0.5 and a single shift 10⁻⁴. Alternate the order across three pairs
on one CPU process with one BLAS thread. Each timed stage includes
sampling, contractions, the Gram matrix and the solve for 96 training
draws. There were no reserved chains in this timing check.

| Stage implementation | Median seconds | Boundary SVDs |
|---|---:|---:|
| Contract after sampling | 5.143 | 17,856 |
| Contract each new draw during sampling | 3.190 | 10,670 |

The stage took **38.0% less time** with identical endpoint walkers and
fitted velocities. The fit reused all 96 distinct local strings.
The new path keeps derivative rows until the fit. Its memory use and
speed at larger sample counts and across MPI ranks remain to be measured.

In a separate sampling check on the same tensors and initial walkers,
start at four draws per chain and double up to 64. Require ESS ≥ 64 and
split R̂ ≤ 1.05 for magnetization, wall length and imbalance. The table
reports the least favorable metric across the three observables.

| Draws per chain | Minimum ESS | Maximum split R̂ |
|---:|---:|---:|
| 4 | 30.0 | 1.263 |
| 8 | 106.1 | 1.181 |
| 16 | 134.9 | 1.055 |
| 32 | 209.6 | 1.058 |
| 64 | 400.7 | 1.029 |

Magnetization determined the stopping point. With the cap set to 16,
the sampler reported `limit_reached`. At 64 it reported `target_met`.
These thresholds illustrate the stopping logic on one fixed state.
The high-sample t = 6 trajectory and independent endpoint checks remain open.

## Wall protocol

The [example](../../../examples/analytic_ising_wall.py) builds the open
10 × 10 wall with two missing corners and 176 edges. Both bond dimensions
start at t = 0.10 from the same product spinors. D = 2 uses one Strang
step of 0.10 and D = 4 uses two of 0.05. The D = 4 parameter vector matches
the archived input bit for bit. Exact input measurements from the local
gate neighborhoods give the following baseline.

| D | Complex parameters | Energy per spin | Imbalance | Anti-aligned bonds |
|---:|---:|---:|---:|---:|
| 2 | 2,544 | −1.742228 | 0.964969 | 15.10785 |
| 4 | 36,544 | −1.742344 | 0.964498 | 15.19273 |

Use a fresh output path. The six runs can take tens of minutes or longer
on a shared host. Logs and checkpoints stay outside Git.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mpiexec --bind-to none -n 16 python -m mpi4py examples/analytic_ising_wall.py \
  --out store/ising-panel --mpi --device cuda --bonds 4 2
```

The seeds are 20261227, 20261228 and 20261229. Each of 59 midpoint steps
uses Δt = 0.10. Each stage advances 192 chains by one sweep, with 128
training, 32 validation and 32 test chains. The shift grid is 10⁻⁴, 10⁻³
and 10⁻². The first stage starts from product-state draws. Subsequent
stages start at the previous endpoints. At t = 6, 128 fresh wall-start
chains use 12 burn-in sweeps and eight draws at stride two. Readout seed
equals evolution seed plus one million. The small sample budget and
coarse step differ from the earlier t = 1 study.

### Previous velocity as a regularization target

At archived stages 1, 9, 19 and 35, using the previous 4,096-draw
velocity as the ridge target reduced prediction error on a 128-draw
test subset. At stage 35, a 128-draw training fit with shift 10⁻⁴
improved from 58.62% to 12.24%. This experiment starts from a much
better sampled previous fit.

In a separate run with seed 20261227, D = 4 and 12 MPI ranks,
`--previous-velocity-weight 0.95` instead carried forward the
low-sample velocity. Mean held-out error at stage times from 5 onward
fell from 70.61% to 48.88%, but final energy per spin moved farther
from the reference, from −0.99646 to −0.65647. Keep the default
weight zero. A smaller derivative residual by itself cannot establish
the accuracy of a trajectory.

## Backend review

**Adopt** public Quimb site, bond and transpose methods, NumPy reduced
QR/SVD and optional SciPy Hermitian updates and Cholesky. The GPU
environment had NumPy 2.5.2, SciPy 1.17.1, Torch 2.14.1+cu126, Quimb
1.15.0, Autoray 0.8.4 and Cotengra 0.8.5.dev2. MPI used a temporary
mpi4py 4.1.2 install with Open MPI 4.1.2. Focused checks also used the
development Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0.
No upstream package was modified. See the
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
and [Autoray source](https://github.com/jcmgray/autoray).

**Defer** symmetric tensors and general path planning. This backend
uses explicit dense row contractions. Reviewed the
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).
