# Gate-by-gate compression on a 4×4 torus

The [quench](../2026-12-29-patch-bonds.md#repeated-quench-and-conditional-fits)
uses 32 nearest-neighbor gates per period, including eight periodic bonds.
The first two periods fit exactly at D = 4. The dense reference evolves
all 65,536 amplitudes with the same Trotter circuit. Fidelities are
squared normalized overlaps. See the [reproduction commands](../../../../tools/peps_pbc/README.md).

![Fidelity and squared magnetization across the four compressed periods](trajectories.png)

## Sequential fits

Each gate starts from a simple-update (SU) truncation in the current
gauge. Pin both sites to every translated window, normalize each reduced
environment by its pre-gate norm and combine all orientations and
intersections in a signed sum. Hermitianize the sum and clip negative
eigenvalues to zero. Restore the unit reference norm, run five ALS sweeps
and extract the active SU spectrum with a weighted SVD.

| Method | F at 4 | F at 5 | F at 6 | M² at 6 |
| --- | ---: | ---: | ---: | ---: |
| Simple update | 0.83441 | 0.05448 | 0.30098 | 0.88673 |
| 2×2 | 0.93451 | 0.63382 | 0.01838 | 0.66204 |
| 2×3 + 3×2 | 0.96554 | 0.63277 | 0.12717 | 0.27447 |
| 2×4 + 4×2 | 0.97422 | 0.56540 | 0.09929 | 0.39451 |
| 2×3 + 3×2, only windows containing both sites | 0.94791 | 0.44270 | 0.26557 | 0.59773 |
| 2×3 + 3×2, extra gauge sweeps | 0.96531 | 0.47777 | 0.30481 | 0.86419 |
| Dense reference | 1 | 1 | 1 | 0.57237 |

The [nine trajectories](trajectories.csv) show a large improvement through
period five. Every trajectory has low fidelity at period six. Retaining
only the seven mixed windows containing the active pair gives the lowest
[mean absolute error](summary.csv) in squared magnetization over periods
3–6, 0.02568 versus 0.12228 with SU. This comparison uses one quench and
one order of the gates.

## Checks with identical inputs

The [single-gate checks](common.csv) use SU snapshots before gate zero
of periods 3–6 and before gates 8, 16, 24 and 31 of period five. Both seam
directions are represented. Contract the ket with 14 open spectator spins
and two open QR indices to obtain the exact Gram matrix. Check the resulting
fidelities against dense vectors.

| Method | Mean true fidelity | Gates beating SU |
| --- | ---: | ---: |
| Simple update | 0.990312 | — |
| 2×2 | 0.989998 | 6 of 8 |
| 2×3 + 3×2 | 0.994632 | 8 of 8 |
| Exact reduced environment + ALS | 0.998802 | 8 of 8 |

For a [whole-period replay](replay.csv), start each method from the
same SU input and compare with exact evolution of that input.

| Period | SU | 2×2 | 2×3 + 3×2 |
| --- | ---: | ---: | ---: |
| 4 → 5 | 0.01398 | 0.46503 | 0.23743 |
| 5 → 6 | 0.03489 | 0.00859 | 0.32457 |

The input for the second row already has fidelity 0.05448 to the dense
trajectory. Following it more accurately for one period can still give
poor overlap with the dense evolution from the original product state.

The [independent checks](checks.csv) rebuild inclusion-exclusion counts,
close each boundary explicitly, clip the signed matrix and solve a weighted
least-squares sweep. Relative discrepancies were below 3e-13 on a bulk
bond and both seam directions. All 896 patch fits preserved or decreased
the fitted cost within 1e-10. At period six the mixed estimate required
[clipping](clipping.csv) on every gate, averaging 13.91 negative eigenvalues
out of 64. Zeroing those directions leaves their true physical cost unknown.

## Simultaneous PEPO comparison

The [frozen comparison](frozen.csv) uses the same period-four patch state
and selects all 32 maps before inserting any of them. The reference for
step fidelity is exact evolution of this state. The single-bond tests
leave the other 31 gates exact.

| Method | Mean single-bond fidelity | All 32, step fidelity |
| --- | ---: | ---: |
| Parallel BP alone | 0.984980 | 0.006335 |
| Connected regions through ℓ = 2, five ALS sweeps | 0.883906 | 0.005783 |
| Exact environment, five ALS sweeps | 0.995344 | 0.648907 |
| Exact environment, 25 ALS sweeps | 0.995346 | 0.647326 |

The [independent replay](audit.csv) checks the graph, open boundaries,
partial projections and D = 6 endpoint. On the period-five input,
reconstructing the 32-map state from the split ZZ gates gave relative
vector error below 3e-15. The [parallel BP trajectories](pure_bp.csv)
with and without DIIS reached the same final fidelity after a damped retry.
The [Quimb gate controls](gates.csv) include both orders for simple
update and BP refreshed once per period. These benchmarks leave the
optimizer defaults unchanged.
