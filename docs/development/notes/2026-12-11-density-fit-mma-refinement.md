# MMA refinement for 4×4 DensityFit

RDM-first fits default to NLopt MMA when NLopt is installed. MMA uses the
autodiff gradient of the refinement objective and the scaled RDM inequality.
`refine_solver="trust-constr"` selects SciPy's matrix-free trust-region solve.
The fallback uses that solver when NLopt is unavailable. Fits with explicit
hard bounds default to `trust-constr` and accept `refine_solver="mma"`.
Both solvers retain the best candidate inside the same RDM budget.
[NLopt Python API](https://nlopt.readthedocs.io/en/latest/NLopt_Python_Reference/#nonlinear-constraints)

## 4×4 MPO step

Use an open square in snake order. Apply the nearest-neighbor ZZ phases at
$J\Delta t=0.07$ to product diagonal amplitudes in chain-edge order, capping
their MPS rank at two. Convert those amplitudes to a diagonal MPO and apply
the two on-site X half rotations at field $1.05$. This gives a bond-two
approximation to the Ising step. All fitting and dense checks use the action
of this same supplied MPO.

Start with a normalized complex128 random MPS, seed 52, at each requested
bond cap. Use all connected patches of width two or three and greedy
contraction paths. The CPU first stage uses 16 JAX L-BFGS steps with learning
rate 0.5. Both refiners start at the same stage-one state. Their two-second
optimizer time limits are checked at NLopt evaluations and SciPy iteration
callbacks. Times include solver setup and final feasibility checks and can
exceed the limit. Compile both derivative paths before timing the second
stage. Use at most 200 objective evaluations for MMA or 200 iterations for
`trust-constr`.

## CPU results

| MPS cap | Patch width and count | RDM slack | MMA infidelity | MMA (s) | `trust-constr` infidelity | `trust-constr` (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 sites, 24 | 0 | 0.00917760 | 0.94 | 0.01578528 | 2.03 |
| 2 | 2 sites, 24 | 5% | 0.00917760 | 1.24 | 0.01487402 | 2.09 |
| 4 | 3 sites, 52 | 0 | 0.00361455 | 2.51 | 0.01777060 | 2.14 |
| 4 | 3 sites, 52 | 5% | 0.00361619 | 2.04 | 0.01776539 | 2.15 |

The zero-slack RDM limits were 0.00034056 and 0.00023826. The corresponding
MMA mean squared errors were 0.00020730 and 0.00005386, with maximum patch
errors 0.00147574 and 0.00025698. Independent dense contraction checks
confirmed the two returned MMA states' infidelities, RDM errors, and bond
caps. The stage-one infidelities were 0.02495972 and 0.02380630.

## CUDA check

On an RTX A5000, use bond cap four and the same 52 three-site patches. Six
Torch L-BFGS outer steps with up to four inner iterations supplied a shared
seed with infidelity 0.01842706 and mean RDM error 0.00012947. At zero slack,
MMA reached infidelity 0.01309337 in 4.68 seconds, with independently checked
mean RDM error 0.00012947 and maximum patch error 0.00051599. `trust-constr`
kept the seed after 5.53 seconds. At 5% slack, MMA reached 0.01662094 in 2.12
seconds with error 0.00013358 under the 0.00013595 bound. `trust-constr` kept
the seed after 5.83 seconds. The nominal two-second timer is coarse for these
CUDA callbacks.

JAX 0.11.2, Torch 2.14.1+cu126, NLopt 2.11.0, and SciPy 1.17.1 supplied the
solver backends. Both methods use the same stable block residuals and
matrix-free autodiff functions. The measurements cover a single time step
at the stated ranks, with stage-one runtime and compilation outside the
timed region.
