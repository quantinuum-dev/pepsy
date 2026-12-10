# 2026-12-09 — DensityFit trust-region settings

- Scope — Run the periodic 4×4 RDM-only Strang MPO benchmark on JAX GPU and expose first-stage stopping controls.
- Branch and baseline — `develop`, `a4d302e`, with existing DensityFit work in the checkout.
- Commit status — working-tree edits.

Weighted `DensityFit` solves use SciPy trust-NCG with a 100-iteration cap and
public `ftol` and `gtol` options. The trust-region callback compares accepted
loss values. The existing local-first mode keeps L-BFGS-B for the stage that
sets the RDM bound. Trust-constr performs its second stage.

The benchmark passes an MPO directly to `DensityFit` with global weight zero
and RDM weight one. Its fixed set contains 280 connected four-site patches.
The batched readout supports local-only objectives, and each patch's JAX
gather uses a permutation of the computational basis. This preserves the
gradient and Hessian while reducing scatter contention on the GPU.

The focused DensityFit, solver and public API selection passed all 339 tests
on CPU. A separately compiled direct-density comparison matched the batched
readout value, gradient and Hessian to absolute tolerance `1e-12`. Ruff and
Git whitespace checks passed. The GPU runs use the RTX A5000 and JAX 0.11.2.

## GPU benchmark

The complex128 `(0, 1)` run completed all 40 steps at $\Delta t=0.25$ with
MPS bond cap 16, MPO bond cap 128, `ftol=1e-8`, and `gtol=1e-6`. Every step
reached the 64-product Hessian-vector budget after 1–11 outer iterations
with a median of 8. The RDM fit improved at all 40 steps. At $t|J|=10$ the
mean patch error was `8.55836e-4`, the overlap infidelity against the MPO
target was `0.441019`, and trajectory infidelity against the uncompressed
Strang circuit was `0.957105`. The 40 step timings sum to 361.92 seconds.
The compiled loss layout was reused at 38 steps and the maximum deviation
of the squared norm from one was `2.22e-15`.

The local output is in
`pepsy_examples/DMT/store/densityfit_mpo_local_trust_100_c128.uOFOax/`.
The uncapped double-precision pilot was stopped during its first solve.

See the [DensityFit API](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)
and the [SciPy optimizer callback documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html).
