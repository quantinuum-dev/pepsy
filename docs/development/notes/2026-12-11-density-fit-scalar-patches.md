# DensityFit scalar patch contractions

The later [square-grid checks](2026-12-11-density-fit-scalar-grids.md) record
the default selection and Torch L-BFGS tracing. This note records the
initial scalar implementation and its chain benchmark.

`rdm_loss="scalar"` uses the exact pure-MPS patch objective for an evolution
MPO. The target is the layered $W|\psi\rangle$, including when the global
overlap uses a capped reference. For each patch, exchange bra connections
between two copies at retained sites and trace within each copy at the
other sites. This closes the physical indices site by site and evaluates
$\operatorname{Tr}(\rho_A\sigma_A)$, including each purity as a special case.
The target exteriors and purities enter the gradient loss as fixed arrays.
Fits with compatible layouts reuse the gradient function with fresh arrays.

At fixed virtual ranks, the sitewise contraction order has work linear in
the patch's chain span. For a 24-site open complex128 MPS and evolution MPO
with bond caps two and random seeds 123 and 456, the default cached,
parallel, 256-trial Cotengra planner found these target-purity trees with
`COTENGRA_NUM_WORKERS=2`. The patches start at the left end. `max_size()`
reports the largest intermediate in elements.

| Patch sites | Largest intermediate | Cotengra estimated FLOPs |
| ---: | ---: | ---: |
| 4 | 32 | 2,244 |
| 12 | 32 | 8,392 |
| 24 | 32 | 16,545 |

Two Torch L-BFGS steps on those patches, seeded with the input state and
using only the patch objective, reduced the mean Frobenius loss from
1.748982 to 1.748423. With the target purity trees already planned,
the first CPU run took 49.66 s including the remaining path searches. A
fresh fitter reusing the disk cache took 0.63 s and gave the same loss.
CuPy input optimized through Torch on an RTX A5000 gave the same result
within $3\times10^{-14}$ and returned complex128 CuPy arrays on the GPU.

The largest intermediate depends on virtual ranks and chosen order. A
sitewise cut through the eight-layer target purity can carry up to
$(\chi\kappa)^4$ elements. The dense path can be cheaper for short patches
at large virtual ranks. Independent
second-moment contractions can also cancel near exact agreement.

The Torch complex128 scalar and dense gradients agreed to an absolute
maximum of $8.9\times10^{-16}$ on a five-site case. A complex-core directional
finite difference agreed with scalar autodiff to $2.9\times10^{-10}$.
CPU Torch L-BFGS tests compare the final fit with the dense objective for
exact and capped global references, including a weighted external MPO.
The JAX check reuses the loss layout with a different evolution MPO.
Separate probes compared single-site values, NumPy SRC seeding followed by
JAX autodiff, and constrained patch and refinement diagnostics.

This adopts the existing Quimb norm, selection, packing, and contraction
APIs. Validation used Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Torch 2.14.1+cu126, and JAX 0.11.2.
