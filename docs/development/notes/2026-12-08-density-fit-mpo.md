# DensityFit for mixed states

DensityFit expresses an MPO in a local Hilbert–Schmidt orthonormal Hermitian
basis with $B_0=I/\sqrt d$. Fixing every traced site's index to zero gives
the partial trace after multiplication by the corresponding $\sqrt d$
factors. Frobenius norms of RDM differences are invariant under this basis
change. Real variational tensors give a Hermitian operator, and dividing
one core by the trace preserves the bond cap.

The evolution target keeps $W$, $\rho$, and $W^\dagger$ in separate MPO
layers. The warm start uses zip-up and ordinary FIT in the vectorized basis.
A real block representation takes the real part of the entire vector before
compression back to the requested bond cap. If truncation discards the
trace sector, a product of the target one-site densities initializes the
optimizer. The shared gradient solver
optimizes every candidate core. The JAX cache signature includes the state
representation and tensor layout, and numerical targets remain dynamic.

## Upstream checks

- Adopted the installed Quimb 1.15.0 MPO application and transpose APIs.
  `apply(..., contract=False)` retains the target layers, and
  `H.partial_transpose(range(L))` constructs the operator adjoint. The
  vectorized networks reuse Quimb overlaps and Cotengra 0.8.4 plans.
  [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
  [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)
- Reused the dense-backend dispatch with Autoray 0.8.4, JAX 0.8.2 and
  Torch 2.9.1. The differentiable contractions do not call SVD. The
  existing SciPy 1.18.0 trust-region calls consume Hessian-vector products.
  [Autoray repository](https://github.com/jcmgray/autoray)
  [SciPy trust-region options](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)
- Symmray 0.5.1.dev5+g2105c828f remains outside the dense DensityFit path.
  [Symmray array documentation](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)

## Validation

The [density fit tests](../../../tests/test_density_fit.py) compare normalized
conjugation, complex expectations, nonconsecutive patch reductions, and
squared Hilbert–Schmidt error to dense references. They cover JAX
`trust-krylov` with changed step data on a reused layout, Torch `trust-ncg`,
direct single-site compression, and feasibility with a fixed complex
expectation. The Torch MPS case also runs `trust-ncg`.

All 15 DensityFit tests, 55 public API and layout tests, and 210 solver tests
passed. The solver selection excluded the NumPy PEPS SciPy budget case after
reproducing its Cotengra/Autoray namespace failure on baseline `2137d687`
with the Torch case executed first. Ruff and the Git whitespace check passed.
