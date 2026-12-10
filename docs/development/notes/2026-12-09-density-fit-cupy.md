# CuPy preparation and CUDA autodiff for DensityFit

**Adopt** the existing CuPy compression and contraction dispatch for CuPy
states. It covers gate replay, exact circuit or MPO target readouts, seed
compression, and one-site RDM warm-up. Use DLPack to share the prepared CUDA
arrays with Torch or JAX, making device-local contiguous copies where
required. Convert the fitted cores back to CuPy before restoring a density
MPO's physical basis. SciPy and NLopt still use host optimizer coordinates.
[CuPy DLPack](https://docs.cupy.dev/en/stable/reference/generated/cupy.from_dlpack.html) ·
[JAX DLPack](https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html) ·
[Torch DLPack](https://docs.pytorch.org/docs/stable/dlpack.html)

**Compatibility shim** for Autoray 0.8.4. Register an identity operation for
CuPy `stop_gradient` when missing. Quimb 1.15.0 uses its existing CuPy direct
guess fallback for DMRG replay when native SRC noise is unavailable. No
upstream linear algebra routine is replaced. The test environment used
CuPy 14.1.1, JAX 0.11.2, Torch 2.14.1+cu126, Cotengra 0.8.4, Cotengrust
0.2.1, and Symmray 0.5.1.dev5+g2105c828f on the RTX A5000.
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Mapped gate backend audit](2026-12-09-density-fit-mapped-gates.md)

Six CUDA regressions check that Quimb compressors receive CuPy tensors,
that both autodiff frameworks receive CUDA tensors, and that outputs return
to the input device. The checks cover gate-based MPS inputs in `complex64`
and `complex128` and density MPOs. Using full precision for JAX matrix
products by default keeps the single-precision seed loss within `2e-6`
of the CuPy evaluation. Both `jax-lbfgs` and `torch-lbfgs` also reduced the
gate-based loss in a separate CUDA probe.
