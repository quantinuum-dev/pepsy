# Open PEPS patches, 23 December 2026

The public [open patch contraction](../../api/boundary/sweeps.md#open-peps-environments)
reproduced 192 saved reduced environments within $1.4\times10^{-14}$ relative
Frobenius error on CPU. The [ALS adapter](../../api/bp.md#open-patch-als)
retains the same pre-gate basis for all regions and the fit target.

## What was checked

The local horizontal-wall benchmark uses a 10×10 open PEPS with two inactive
corners, D = 4, NumPy complex128 and separate online SU gauges. The central
gates run along and across the wall at four offsets 0, 0.13820925, 0.2764185
and 0.552837 radians. There are 32 pre-gate snapshots per protocol.
The inhomogeneous T = 6 export supplies layers 4, 10, 15 and 20. The Strang
control supplies steps 10, 40, 120 and 240 at Δt = 0.025. The exported
layers have no assigned intermediate times.

The downstream record is `pepsy_examples/experiments/mps_magnetization/benchmark/docs/2026-12-23-horizontal-wall-environments.md`.
The local snapshot directory is `store/wall-env-d4-20261223` under that
benchmark. The comparison used its positive transverse placement and a
4×4 cluster with x and y each in 3 through 6. For each saved core, prepare
the pair with the original gauges and no BP solve. Compare the following
three results against the archived normalized matrices. These timings are
medians for the 32 Eli snapshots with one BLAS thread on a shared CPU.
They include plan misses and exclude pair preparation and fitting.

| Cover | Signed terms | Largest relative difference, both protocols | Median ms |
| --- | ---: | ---: | ---: |
| Sliding 2×2 | 17 | 1.39e−14 | 16.1 |
| Sliding 4×3 in physical x,y | 3 | 8.23e−15 | 29.6 |
| Direct 4×4 | 1 | 6.81e−15 | 46.2 |

All 64 sliding 4×3 gate targets matched the saved arrays. The largest
departure of their reference-normalized squared norms from one was
$1.56\times10^{-15}$. The matrix comparison measures agreement with the
prototype. A separate dense oracle in the [tests](../../../tests/test_patch_open.py)
checks physical outputs and a cut virtual link.

## Local fit comparison

For each of the 32 Eli gates, fit the same reduced target using Quimb ALS
with rank 4, six sweeps, zero tolerance and default SVD initialization.
Score every fitted tensor with the same direct 4×4 problem's `cost` method.
The table reports the per-gate ratio to the fit using that reference.

| Fit environment | Median cost ratio | Maximum cost ratio |
| --- | ---: | ---: |
| Pair with SU closure | 1.293190 | 3.445026 |
| Sliding 2×2 | 1.126260 | 2.547216 |
| Sliding horizontal 4×3 | 1.000023 | 1.000976 |
| Direct 4×4 | 1 | 1 |

The 4×3 fit had lower reference cost than both the SU and 2×2 fits for
all 32 gates. The reference still uses SU on exterior bonds. Neither the
reference nor the cost ratios establish global fidelity. These fits used
frozen snapshots and did not change the trajectory.

## Numerical review

**Adopt** Quimb's region counting after Pepsy closes the family under
all intersections. With a common support, factoring it out before
autocomplete can lose the intersection containing only that support.
The three-site regression forces this case and checks PSD correction
after the signed sum. Fixed-point tree pruning is disabled on this route.

**Adopt** the existing Cotengra tree cache with fresh operand arrays.
Use a reusable path optimizer when planning multiple region shapes.
For the wall benchmark this was `ReusableRandomGreedyOptimizer` with
96 repeats, seed 381 and no parallel search. A single stateful
`RandomGreedyOptimizer` reused across unrelated shapes failed during
path search on the installed development version.

**Adopt** Pepsy's existing Hermitian PSD correction for raw cut D2BP
messages. On the layer-20 across-wall example at Δθ = 0.13820925,
40 DIIS iterations left a maximum message residual of 8.64e−5.
The raw closures gave an imaginary reference contribution up to 6.34e−7
relative to its real part. The corrected example ran through ALS while
retaining the convergence warning. This correction does not establish a
fixed point.

The audit checked the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray dispatch](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray source](https://github.com/jcmgray/symmray). Local probes
covered `gen_region_counts`, `gauge_simple_insert`, `TensorNetwork.contract`,
`ContractionTree.contract` and Autoray dispatch. Shared versions were
Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b, NumPy 2.5.2,
Torch 2.14.1+cu126 and JAX 0.11.2. Isolated checks used Quimb 1.16.0,
Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0.

**Defer** native block-sparse open patches and compiled execution of the
new estimator. The existing graded reduced-update test passed separately.
The dense patch tests exercise NumPy, Torch CPU gradients and eager JAX CPU.
GPU execution of the new contraction was not verified.
