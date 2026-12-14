# 2026-12-14 — DMT refiner curvature

Compared Hessian models for stage-two DMT refinement on `develop` at
`34565e8` with the working-tree DMT changes. The benchmark used a temporary
harness around the existing refiner. This uncommitted entry records the
results. Production solver code was untouched.

Two runs in reverse order reused the [3×3 MPO step](2026-12-14-dmt-refiner-comparison.md),
with Torch CPU, complex128, bond dimension four, 12 two-site RDM patches,
400 real parameters, and a nominal two-second warm solve per refiner. The
same first-stage seed had infidelity 0.0154074 and a mean squared Frobenius
RDM error cap of $2.79833\times 10^{-5}$ at `local_slack=0.0`.

| Second-stage solver | Median infidelity | Median RDM error |
| --- | ---: | ---: |
| NLopt MMA | 0.005289 | $2.70001\times 10^{-5}$ |
| NLopt CCSAQ with default curvature | 0.004365 | $2.73436\times 10^{-5}$ |
| SciPy `trust-constr`, exact Hessian-vector products | 0.015026 | $2.66671\times 10^{-5}$ |
| `trust-constr`, damped BFGS for both Hessians | 0.010234 | $1.80781\times 10^{-5}$ |
| `trust-constr`, SR1 for both Hessians | 0.009766 | $1.51989\times 10^{-5}$ |
| `trust-constr`, damped BFGS for the objective | 0.014866 | $2.62220\times 10^{-5}$ |
| `trust-constr`, damped BFGS for the constraint | 0.013578 | $2.35129\times 10^{-5}$ |

All 14 returned MPSs improved fidelity and met the RDM bound. The independent
dense check on the first MMA result gave infidelity 0.00528853 and RDM error
$2.70001\times 10^{-5}$. Elapsed times ranged from 2.02 to 2.28 seconds because
the solvers check the budget at different points. They all reached the budget.
These results measure short-budget progress on one small CPU case.

MMA uses adaptive curvature in its separable model and accepts the scalar
`rho_init`. CCSAQ supports a positive semidefinite Hessian approximation
through the NLopt C API. The installed NLopt 2.11.0 Python `opt` has no
Hessian-preconditioner method. The installed SciPy 1.17.1 BFGS and SR1 updates
store dense matrices. A damped Gauss–Newton product is a candidate for
larger MPSs. It could use residual derivatives through tensor contractions
while retaining the existing objective and feasibility check.

[NLopt algorithms](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/#mma-method-of-moving-asymptotes-and-ccsa)
· [NLopt Hessian preconditioning](https://nlopt.readthedocs.io/en/latest/NLopt_Reference/#preconditioning-with-approximate-hessians)
· [SciPy constraint Hessian interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.NonlinearConstraint.html)
