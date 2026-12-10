# 2026-12-09 — DensityFit CuPy preparation and CUDA autodiff

- Scope — Keep CuPy compression and readouts on CUDA and expose the autodiff framework.
- Branch and baseline — `develop` at `b27f9de`, with existing DensityFit edits.
- Commit status — working-tree edits.

CuPy inputs retain CuPy through target preparation and seed compression.
`autodiff_backend` selects Torch or JAX on the same CUDA device, and the
fitted network returns as CuPy. Native Torch and JAX input states retain
their framework. See the [API guide](../docs/api/fitting/local.md#backend-and-cuda-placement)
and [compatibility note](../docs/development/notes/2026-12-09-density-fit-cupy.md).

Six CUDA regressions passed for gate MPS and density MPO inputs. The
three-step 2D CuPy example completed with each autodiff framework. CUDA
probes passed for native JAX and Torch L-BFGS. The DensityFit and
density-target suites passed 48 and 45 CPU cases, respectively. The public
API and package-layout checks passed all 55 cases.
