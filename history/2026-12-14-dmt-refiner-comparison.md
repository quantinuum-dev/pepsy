# 2026-12-14 — DMT constrained refiner comparison

Compared stage-two solvers from Pepsy `develop` at `34565e8` with the
working-tree DMT changes. Production solver code was untouched.

The CPU comparison used the [existing square-grid MPO step](../docs/development/notes/2026-12-11-density-fit-mma-refinement.md)
with a bond-two evolution MPO, complex128 MPS cores and zero RDM slack.
The 4×4 case used JAX and three-site patches. The 3×3 case used Torch and
two-site patches. Within each case, all solvers started at the same
first-stage result and reused Pepsy's autodiff objective, scaled RDM
constraint, and feasible-candidate selection. The nominal budget was two
seconds after warming the derivatives. NLopt and SciPy check that budget
at different points, so some calls ran longer. Stage-one fitting and
compilation were outside the budget. The bond-four comparisons ran twice,
with the order reversed for the second run.

| Refiner | 3×3, χ = 4 median infidelity | 4×4, χ = 4 median infidelity |
| --- | ---: | ---: |
| NLopt MMA | 0.005416 | 0.003614 |
| NLopt CCSAQ | 0.004365 | 0.003614 |
| MMA with `inner_maxeval=5` | 0.004176 | 0.003617 |
| SciPy SLSQP | 0.004030 | 0.003621 |
| NLopt SLSQP | 0.009569 | 0.023806 |
| SciPy `trust-constr` | 0.015026 | 0.017140 |
| `trust-constr` with initial radius 0.1 | 0.014846 | 0.017344 |

The 4×4 stage-one infidelity was 0.023806. The independent dense check
confirmed that the first MMA run lowered both infidelity to 0.00361448 and
mean RDM error from $2.38257\times10^{-4}$ to $5.38906\times10^{-5}$.
The largest individual patch error of that returned MPS was
$2.57085\times10^{-4}$. The constraint used the mean over patches.

The 3×3 bond-two case had 128 real parameters and started at infidelity
0.019642. MMA and CCSAQ reached 0.015769 and 0.015698. Both SLSQP variants
returned the seed within the budget. The SciPy trust-region run with radius
0.1 reached 0.018911.
The 4×4 bond-two case had 240 real parameters. MMA, CCSAQ, and SciPy SLSQP
all reached 0.00917760, in 0.80 s, 0.63 s, and 0.30 s respectively.
The single bond-two run on each grid illustrates the dependence on the
starting state and constraint geometry.

Two callback checks used NLopt 2.11.0 and SciPy 1.17.1. In a two-variable
MMA test, `inner_gradients=0` requested gradients on ten callbacks and
values alone on 79. The default requested gradients on all 80 callbacks.
Pepsy currently evaluates a gradient even when NLopt requests only a
value. A separate two-variable `trust-constr` test started at exact
constraint equality. `keep_feasible=True` stalled at the seed and the
default setting reached the feasible optimum.

[NLopt algorithm options](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/#mma-method-of-moving-asymptotes-and-ccsa)
· [SciPy trust-region options](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustconstr.html)
· [SciPy SLSQP options](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)
