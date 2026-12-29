# OC-CCS benchmark record, 2026-12-29

The [simulator](../../api/optimizers/ccs.md) reproduces the
isolated 2 ns inverse and logarithmic predictions plotted for seed 0
in [Figure 7a](https://arxiv.org/pdf/2612.39709v2#page=19).
The [7 ns check](#conditional-cylinder-at-7-ns) measures the remaining
discrepancy for the larger conditional cores.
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
That horizontal coordinate represents the finite-bond MPS prediction at
$\chi_{\rm ref}=1024$. The vertical coordinate is the published OC-CCS
estimate. For all 2,016 pairs, compute the relative Euclidean error in percent,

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

With the extracted `correlations/mps/` folder, omit `--pdf` and choose
`--seed`. `--duration` selects 2, 7 or 20 ns. `--name` selects
`cylinder`, `diamond` or `dimer`. Use `--duration 20` for either cubic model.
Explicit `--core-size` and `--bath` overrides support the Appendix E ablations.
Each run prints failed methods. A mean over successful seeds alone would
change the paper's metric.

| Geometry | Duration (ns) | Cap | Largest | Nonzero weights | Missing pairs | Verified here |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cylinder | 2 | 16 | 16 | 693 | 376 | Seed 0 dynamics |
| Cylinder | 7 | 20 | 20 | 781 | 224 | Seed 0 dynamics |
| Cylinder | 20 | 20 | 20 | 781 | 224 | Geometry |
| Diamond cubic | 20 | 24 | 24 | 89 | 120 | Geometry |
| Dimerized cubic | 20 | 20 | 18 | 186 | 240 | Geometry |

All five nonzero region counts match
[Appendix D.1](https://arxiv.org/pdf/2612.39709v2#page=14).
The cubic checks used the corresponding seed-0 graphs. Full large-core
CPU propagation remains expensive.

## Conditional cylinder at 7 ns

The 7 ns seed-0 calculation used the same corrected schedule and the
reference axis of [Figure 7b](https://arxiv.org/pdf/2612.39709v2#page=19).
All 781 regions ran in 16 batches under a 2 GiB forward memory budget.
Of 1,400 steps, 941 had a nonzero transverse field. The minimum inverse
kernel eigenvalue was 0.114391. All three reconstructions passed the
three-spin inequalities.

```bash
python examples/ccs_annealing.py "$DATA" --pdf "$DATA/paper.pdf" --duration 7 \
    --backend torch-cuda --memory-budget 2147483648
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
We have not isolated the source of the difference. On the first 20-spin
rectangle, serial unfused and batched fused local ZZ moments agreed within
$1.5\times10^{-15}$ at steps 500 and 1,400. The full run took 114.96 s
with other processes sharing the GPU.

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
with independent single-spin bath clusters per region. The static variant
freezes the initial product moments. Both adapt mean field to the overlapping
cover. The quantitative quench results above are local measurements.
The [OC-CCS annealing paper](https://arxiv.org/pdf/2612.39709v2#page=10)
uses a different conditional projection.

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

## Implementation and upstream review

- **Adopt** a shared bath configuration with independent mutable exterior
  states. The [schedule adapter](../../../src/pepsy/optimizers/ccs/_ising.py)
  binds the bonds and handles conditional projection. Schedule and replay
  both use the [field model](../../../src/pepsy/optimizers/ccs/_bath.py).
  A [batched implementation](../../../src/pepsy/optimizers/ccs/_batch_field.py)
  groups sparse reductions by degree without sharing exterior states.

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
  No changes to the existing exact-batch solver, tensor gates or DMT kernels.
- **Adopt** optional CuPy compilation for shared-memory X rotations and
  the final ZZ phase on contiguous Torch CUDA buffers. Use Torch's current
  stream. Keep trainable tensors on the differentiable array path.
- **Defer** parity-reduced storage, blocked MPS-CCS and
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
