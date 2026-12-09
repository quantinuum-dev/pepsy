# RDM-first DensityFit with constrained refinement

The first gradient solve minimizes the mean squared Frobenius RDM error
$\color{purple}{E_{\ell}}$ against the normalized, layered post-step target.
The second solve starts at the first solution, optimizes the global distance
or larger-patch error, and enforces the inequality

$$
\color{purple}{E_{\ell}(v)}\le (1+s)E_{\ell}(v_{\rm loc}).
$$

With zero slack, a reduction in the short-patch error is also feasible. This
bound applies to the mean error against the target. It allows changes to
individual marginal matrices whose combined error stays within the bound.
The optimizer retains the first-stage solution when it finds no improved,
feasible second-stage iterate.

## Upstream and implementation

- Adopted SciPy 1.18 `NonlinearConstraint` and `trust-constr` for the second
  solve. The existing JAX and Torch host callbacks supply gradients and
  Hessian-vector products for both the objective and the constraint.
  The constraint Hessian is a `LinearOperator` and its numerical limit is
  checked again before installing the output. The first solve continues
  to use `GradientOptimizer` and its method-specific budgets.
  [SciPy `trust-constr`](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustconstr.html)
  [SciPy `NonlinearConstraint`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.NonlinearConstraint.html)
- Reused Pepsy's `ClusterLattice` connected support enumeration. Previous
  MPO seeds contract each input core into the existing Hermitian basis
  before real compression. The [density MPO audit](2026-12-08-density-fit-mpo.md#upstream-checks)
  records the installed Quimb, Cotengra, Autoray and backend versions.

## Validation

The combined DensityFit, public API and package-layout selection passed 76
tests. Dense references cover global and larger-patch improvement, zero-slack
JAX and positive-slack Torch fits, the ten connected triples on a $2\times3$
lattice, both previous-state initializers, and the density MPO adjoint action.
The JAX trust-Krylov MPO regression emitted a SciPy trial-step warning and
passed its dense result checks. A separate complex64 MPS run preserved its
dtype and accepted an improvement within the zero-slack bound. Ruff and the
Git whitespace check passed.
