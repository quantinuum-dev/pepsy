# Simple-update patch boundaries on 2026-12-23

[PatchContract](../../api/boundary/sweeps.md#simple-update-boundaries)
can close every region of a dense scalar cover with the same SU weights.
It accepts an ordinary input for automatic gauging or a matched SU core
and external weights for repeated covers. The region expansion skips the
BP solve and retains full intersections.

## Execution and dependencies

**Adopt** Quimb's [simple-update gauge convention](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.gauge_all_simple)
and [array splits](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/decomp/index.html#quimb.tensor.decomp.array_split).
Checked `gauge_all_simple`, `tensor_gauge_simple_bond` and batched
`array_split` in Quimb 1.15.0 and 1.16.0. The sequential schedule uses
Quimb's sweep. Both parallel schedules group tensor-disjoint edges by
color once per call. Threads reuse the same pool across a sweep's colors.
The [batched implementation](../../../src/pepsy/bp/_batched_su.py) groups
compatible endpoints within each color, preserving updates between colors.
For dressed left and right matrices with the active weight inserted once,
the reduced split is

$$
A=Q_A R,\quad B=L Q_B,\quad
{\color{blue}R L}=U {\color{purple}\Sigma} V^\dagger.
$$

The new cores use $Q_A U$ and $V^\dagger Q_B$ with the spectator
weights removed. Normalizing the singular values transfers their common
factor to the network. The split keeps all singular values. At finite
sweep count the different order can change the approximate region product.

**Compatibility shim** — reuse the existing dense dispatch check.
In the [Autoray](https://github.com/jcmgray/autoray) build with Torch,
`copy` detaches a tensor. Live weights keep their gradient through the
SU split and scalar closure. The public snapshot helper remains detached.
**Defer** path optimization and native block-sparse batching. The
[dependency audit](2026-12-23-patch-contraction-fixes.md#dependency-checks)
records the same Python, backend and contraction library versions and
upstream references used here.

## CPU timings

NumPy 2.5.2 with Quimb 1.15.0, float64 and one BLAS thread on a shared CPU.
For each case, start `default_rng(381)`, draw a 10×10 open square network
with `TN2D_from_fill_fn` using `uniform(.2, 1., shape) / D` and rename
bonds in index-map order with zero-padded numbers. Two SU sweeps cover
180 bonds in four colors of 50, 50, 48 and 32. Times in milliseconds are
medians after a warm-up, seven runs for gauging and five for the complete
2×2 sliding windows. Each complete call rebuilds the gauges and contracts
289 signed regions with a warm plan. Timings measure these examples only.

| Work | D | Quimb | Pepsy sequential | 4 threads | Batched, limit 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gauging | 3 | 154 | 157 | 238 | 23 |
| Gauging | 5 | 191 | 199 | 334 | 40 |
| Gauging and windows | 3 | — | 461 | 518 | 316 |
| Gauging and windows | 5 | — | 485 | 595 | 299 |

The batched and threaded window values agreed within $1.2\times10^{-13}$
relative error across the two fixtures. Different update orders can produce
different values. Python still schedules groups, gathers arrays and returns
results to tensors. The batched path reduces the number of QR and SVD
calls. Thread overhead exceeded the benefit of independent small splits here.

## Validation

All 680 selected tests passed across patch contraction, frontier, sliding
PNE, BP, backend, API and package layout modules. The first layout run
could not import Pepsy because its isolated subprocess ignores
`PYTHONPATH`. The passing run used a temporary Python 3.12 environment
pointing to this checkout and the same existing packages. The 16 SU
tests passed again after updating the sequential Torch residual readout.
Ruff and `git diff --check` passed.

The [gauge tests](../../../tests/test_bp_local_gauges.py) compare external
spectra and residuals with individually updated Quimb bonds in the same
colors. They reconstruct a real and complex PEPS, exercise a shrinking
bond and cover zero and large singular values. The
[patch tests](../../../tests/test_patch_contract.py) compare automatic
and frozen weights, forbid BP solves, refresh changed inputs and exercise
complex Torch CPU, CUDA and JAX CPU contraction. With a full 2×3 window
the largest absolute difference between Torch gradients and the exact
float64 reference was below $3\times10^{-14}$ on both CPU and CUDA.

The full suite in the native symmetry environment stopped after 424
passes and 329 skips at the [previously reproduced density-fit assertion](2026-12-23-patch-contraction-fixes.md#suite-results-and-limits).
The planner passes `optlib="cmaes"` and the test expects it omitted.

## Final review

Sequential SU failed on a pair with zero overlap and another with
$10^{-180}$ overlap. The default patch path now warns and retries from
the original network with scaled batched splits when a numerical error
or nonfinite weights prevent normalization. Explicit schedules retain
their order and can still encounter Quimb's normalization limit. A single
unscaled covering region returns its product directly, preserving the
device and dtype even when the overlap vanishes.

After these corrections a separate export of the staged tree passed
56 focused tests with Quimb 1.16.0 and 24 with 1.15.0. These selections
overlap. The earlier 680-test run preceded the final review.
