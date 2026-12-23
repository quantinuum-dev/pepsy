# NetKet spin boundary selection on 2026-12-23

The [spin builders](../../api/vmc.md#jax-boundary-compression) now honor a
standalone cap and prefer the existing configuration-dependent density
matrix method for compatible dense JIT boundaries. The user can inspect
`boundary_method` on the amplitude function or Flax model. The
[migration entry](../api-migration.md#unreleased-netket-spin-boundary-default)
describes the exact and Quimb overrides.

## Backend review

**Adopt** the existing Pepsy kernel and its differentiated subspace rule.
Resolve support at construction time, before tracing. Require a compatible
layout, cap, precision and options. The explicit method retains strict
errors. Implicit selection leaves other boundaries on the existing Quimb
path. A numerical failure during evaluation propagates to the caller.

The Python 3.12 runtime has JAX and jaxlib 0.11.2, NetKet 3.22.4, Flax
0.12.10, Quimb 1.15.0, Autoray 0.8.4 and Cotengra 0.8.5.dev2. Symmray
is absent in that environment. A process-local test overlay uses Quimb
1.16.0, Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0. The installed
JAX exceeds the declared extra bound. Its Hermitian eigensolver exposes
`implementation` and `EighImplementation.JACOBI`.

**Retain** the existing Quimb adapter. Local inspection found
`contract_boundary(mode=...)` on 1.15 and `contract_boundary(method=...)`
on 1.16. Autoray resolves JAX Hermitian diagonalization in both environments.
See the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
and [Autoray source](https://github.com/jcmgray/autoray).

**Defer** changes to contraction-path optimization and symmetry dispatch.
The selection does not modify Cotengra or convert sparse arrays. Reviewed
the [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray source](https://github.com/jcmgray/symmray).

## Evidence and limits

The [Jacobi regressions](../../../tests/test_netket_jacobi_boundary.py)
cover automatic and explicit dispatch, the Quimb fallback, complex
amplitudes, and real and imaginary log derivatives. The
[sampled midpoint](../../../tests/test_netket_tdvp.py) uses both choices
on a truncated 6×6 spin PEPS. In the 98-spin benchmark the first GPU
configuration at time 0.10 gave a relative difference of 1.89 × 10⁻¹¹
over 98 flip ratios against eager Quimb. For that string and its neighbors,
the new cap-only CPU factory agreed with Quimb to 3.15 × 10⁻¹⁰ in relative
amplitude norm.

The earlier two-step experiment started on a shared-projector state at
time 2. Its first adaptive velocity had a 0.26% relative tangent residual
on the fit and 49% on 64 independent strings reweighted to the same
adaptive contraction. The effective weight count was 60.8. This isolated
sample shows why solving the sampled linear system accurately cannot
establish trajectory convergence. The fresh adaptive trajectory starts
at time 0.10 and remains a separate experiment.
