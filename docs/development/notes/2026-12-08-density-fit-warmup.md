# One-site RDM warm-up for DensityFit

`FIT` sweeps a mixed-canonical center using Quimb QR with the remainder
absorbed into the next tensor. RDM updates start from the current center.
Closed exterior environments are built from the fixed side once, advanced
on the moving side, and reused when the direction reverses. Window halves
hold the retained physical indices and stay fixed during a site update.
Cached transfer contractions pair the two MPS layers with the environment
without materializing their full product.

For a normalized MPS center, an adjoint contraction with each patch
residual gives the gradient direction. The update projects onto the norm
sphere's tangent plane and backtracks against the exact local residual.
For a real density MPO center $a$, the cached trace functional $t$ fixes
$t^\mathsf{T}a=1$. The projected least-squares direction lies in
$\ker(t^\mathsf{T})$, and applying the RDM maps to that direction gives
the exact line minimizer. Trial contractions preserve the input precision
and device. Site updates use patches containing that site. A full RDM
evaluation after each pass decides whether to retain the pass.

## Upstream checks

Reused the installed Quimb 1.15.0 `tensor_contract`, `left_canonize_site`
and `right_canonize_site`. QR retains the single virtual bond's name and
absorbs its remainder into the neighboring core. This lets previously
finalized exteriors survive the reversal. Cotengra 0.8.4 supplies contraction
paths with Autoray 0.8.4 dispatch. The dense path uses the existing JAX 0.8.2
and Torch 2.9.1 backends. Symmray 0.5.1.dev5+g2105c828f stays outside the
DensityFit input contract. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)
[Autoray repository](https://github.com/jcmgray/autoray)
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)

## Validation and timing

The combined DensityFit, public API, and package-layout selection passed
80 tests. The warm-up cases cover both JAX and Torch, nonconsecutive patches,
two accepted passes, and a JAX trust-Krylov continuation. The separate FIT
hot-path and kernel selection passed 122 tests and reproduced the same five
legacy failures on baseline `2137d687`. Ruff and the Git whitespace check
passed.

The timing fixture used 12 sites, bond cap two, length-three windows,
complex128 arrays, a random bond-two target MPO, and the previous-state
initializer. Timings are medians of three CPU runs after two preparation
runs for each configuration, with JAX and a greedy contraction plan.
With a six-step trust-Krylov budget, two warm-up sweeps lowered the final
MPS patch error from 0.962 to 0.0341 and the MPO patch error from 0.172 to
0.0251. The end-to-end time increased from 10 to 70 ms for MPS and from
17 to 74 ms for MPO in this small fixture.
