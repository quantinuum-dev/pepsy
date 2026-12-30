# Blocked MPS and OC-CCS GPU validation, 2026-12-29

The MPS timings below used the original Quimb replay with target
overlaps. See the [star compression comparison](2026-12-29-star-compression.md)
for the current default.

[BlockedMpsSimulator](../../api/optimizers/blocked_mps.md) evolves a
single open MPS with X-basis block sites. [CoherentCoreSimulator](../../api/optimizers/ccs.md)
retains the independent overlapping-core method. Measurements here use
the [same input data and error definition](2026-12-29-coherent-cores.md#8×8-cylinder)
as the earlier OC-CCS work.

## Conditional OC-CCS on CUDA

We compared an export of `42efbd4b` to the new code on the same shared
RTX A5000. The seed-zero 7 ns cylinder has 781 weighted regions, 11
batches, $q=20$ and 941 active intervals out of 1400. Every exterior
spin couples to at most one spin in a given core. Both conditional
overlaps agree and the exterior energy shift is constant. The new path
evaluates the angle once and scales static energies during the last
CUDA pass, rounding only after both products. Shared conditional fields
keep the general energy calculation.

| Version | Synchronized times (s) | Median (s) | Peak allocated by Torch (bytes) |
| --- | --- | ---: | ---: |
| Baseline | 18.0981, 18.2678, 18.0758 | 18.0981 | 3,041,270,784 |
| Fused scaling | 12.5622, 12.4196, 12.3896 | 12.4196 | 3,041,270,784 |

Median elapsed time decreased by 31.4% (1.46× speedup). All three
returned matrices matched the saved baseline elementwise in every run.
The maximum norm error was $3.32\times10^{-5}$ and the plan recorded
10,362 fused layers. This comparison concerns this case and hardware.
The paper used a different GPU and CPU/GPU placement.

For reproduction, use `examples.ccs_annealing.simulator` with the
conditional bath, `precision="mixed"`, `mixed_precision_min_size=15`,
a 4 GiB budget, Torch CUDA complex128 and the default even sector.
Keep all sizes on CUDA and standard phase trigonometry. Warm up with a
two-step prefix, then time `run_trajectory(schedule, 0.005, read_steps=[1400])`
under `torch.inference_mode()`, synchronizing CUDA before and after.
The initial pair of processes also ran two 80-step prefixes. Subsequent
process order was new, baseline, baseline, new. Setup and scoring are
excluded. [Device tests](../../../tests/test_ccs_cuda.py) cover single,
double and mixed phases, both trigonometric modes, autograd fallback,
tiling and stream selection.

## MPS reference checks

[Dense comparisons](../../../tests/test_ccs_blocked_mps.py) use an
independent Kronecker product of single-spin exponentials and a
Z-basis energy vector. Seven spins in four mixed-size blocks test the
full complex ket, product input, preparation, nonuniform time intervals,
long-range stars, reordered labels, and Z and ZZ moments. The tests also
compare the minimum total span to exhaustive edge assignment and check
that real-time replay begins in reverse order.

For a longer test, we used the first ring of the seed-zero cylinder with
its eight circumferential bonds in order, blocks of 3, 3 and 2 spins,
$\chi=16$, 60 imaginary steps and 269 active ADV1 steps at 2 ns. The
reference was dense double-precision evolution with the same time grid.
The paper does not specify this exact eight-spin instance.

| Propagation | Relative squared cutoff | Maximum absolute ZZ error |
| --- | ---: | ---: |
| Dense complex128 | 0 | 5.41e-15 |
| Dense complex64 | 0 | 2.72e-6 |
| Dense complex64 | 1e-7 | 3.08e-3 |
| Symmray Z2 complex64 | 1e-7 | 3.08e-3 |

## 64-spin cylinder at 2 ns

The [runner](../../../examples/ccs_blocked_mps.py) used seed zero,
single precision, double readout and a cutoff of $10^{-7}$. We used
the example ring order and the 2,016 reference pairs from
[Figure 7a](https://arxiv.org/pdf/2612.39709v2#page=19). The 24 blocks
gave 56 stars with a total span of 168. Wall times include construction,
preparation, evolution and readout on a Xeon W-3375 with numerical
libraries restricted to one thread. Each row is one run.

| Storage | $\chi$ | Pair error | Maximum absolute Z | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| Dense | 8 | 114.440% | 0.03295 | 70.44 |
| Dense | 32 | 49.804% | 0.00566 | 134.23 |
| Symmray Z2 | 32 | 61.668% | 1.11e-16 | 256.60 |

Only the last row enforces the spin-reversal sector throughout.
[Table IV](https://arxiv.org/pdf/2612.39709v2#page=18) reports 61.592%
and 42.95 s at $\chi=32$ on a Core Ultra 7 265H with compilation and
warm-up excluded. The 0.076 percentage point difference in errors
does not establish pairwise agreement with the authors' MPS predictions.
Their exact block order is unavailable. The timings include different
overheads and machines. The current Pepsy implementation took longer.
Full $\chi=128$ and ensemble comparisons remain unverified.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.ccs_blocked_mps "$DATA" --duration 2 --chi 32 --symmetry \
    --compression quimb --overlap-diagnostics --pdf "$DATA/paper.pdf"
```

All three example lattices passed a one-step Z2 preparation and
real-time check at $\chi=4$. The 2, 7 and 20 ns grids gave 269, 941
and 424 active midpoints as in [Appendix D.2](https://arxiv.org/pdf/2612.39709v2#page=14).

## Dependency decisions

Checked Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4, Symmray 0.5.0,
NumPy 2.5.5, SciPy 1.18.1, Torch 2.14.1+cu126 and CuPy 14.1.1.
Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray), [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
and [changes](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).

- **Adopt** Quimb `MatrixProductOperator(sites=..., L=...)`, Pepsy
  `MpsOptimizer` sub-MPO events and direct compression with `rsum2`.
  Autoray dispatches the local Walsh transforms and transfer contractions.
  SciPy MILP performs the static edge assignment.
- **Adopt** native Symmray `Z2Array.from_dense` with charge zero for
  X-basis operators and states. Virtual star branches carry even and odd
  parity. Native contractions may drop an empty physical charge. Restore
  the full leg using `BlockIndex` and `copy_with` before readout.
  Regressions cover one block, rank one and repeated measurements.
- **Defer** a separate blocked-MPS CUDA compression kernel. Torch CUDA
  uses the shared Pepsy MPS path. No upstream package was modified.
