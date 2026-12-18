# 2026-12-18 — Native MPS replay autodiff

- Scope covers unrolled Torch DMRG2 and zero-cutoff JAX replay for native
  fermionic MPS.
- Branch and baseline are `develop` and `75d4b83`.
- The initial implementation was validated in the development working tree.

Native Torch FIT guesses and rollback states now own their blocks through
differentiable copies. The SRC initializer keeps the graph through the
target contractions and retains its existing sketch rank allocation.
With stabilized complex SVD and `cutoff=0`,
the four-site U(1)×U(1) Hubbard gradient agreed with the independent
Jordan–Wigner calculation within $5.35\times10^{-11}$. The five-site
spinless gradient agreed within $7.6\times10^{-15}$. The default SRC
initializer, the direct-compressed guess, and the direct warm start all
passed. The derivative through a two-site hopping coefficient evaluated
at zero was 0.112928494679, in agreement with the analytic result for
`exact-batch`, `direct`, and `dmrg2`.
The derivative of a live nearest-neighbor density interaction evaluated at
zero also agreed with central differences in all three modes.

For native JAX at zero cutoff, the split uses Symmray's shape-based sector
allocation and enforces the total bond budget. The eager and traced paths
use the same allocation. A binding `chi` can retain different directions
than global spectral selection. The default DMRG2 path starts from the
current state and runs fixed sweeps. The normalized observable's norm check
and the compressed replay norm check accept traced values, including batched
values. JAX gate creation uses fixed charge support and the caches retain
concrete payloads only. Use `include_hamiltonian=False` with live JAX
model couplings to request a replay-only Strang stream.

CPU `jit(vmap(value_and_grad))` agreed with independent ordered products
for a two-site Hubbard U(1)×U(1) circuit and a three-site spinless U(1)
circuit in all three modes. The inputs varied both step time and hopping
scale. Forward observable errors stayed within $1.2\times10^{-16}$ and
gradient errors against independent central differences were at most
$1.1\times10^{-9}$. The native Torch implicit FIT option still requires
dense arrays.

For the Hubbard dimer with the binding budget `chi=3`, direct and DMRG2
both retained bond dimension three. Their gradient error against finite
differences of their own compressed replay was $1.05\times10^{-9}$.

CUDA `jit(vmap(value_and_grad))` passed for all three modes on a
three-site Hubbard U(1)×U(1) circuit that included a non-neighbor bond.
Forward observable errors were within $4.4\times10^{-17}$ and gradient
errors against independent central differences were within
$1.8\times10^{-11}$. The run used JAX 0.11.2, Symmray 0.5.0, Quimb 1.16.0,
and `JAX_PLATFORMS=cuda,cpu` for the host-side norm checks.

Checks used standalone programs in
`/tmp/pepsy-native-mps-replay-review.GGgxl1`. The existing focused MPS,
symmetric tensor, and Torch FIT regression selection passed 471 cases.
The narrower replay and gate selection rerun after the zero-coefficient
change passed 101 cases.
[Previous failure and zero-cutoff review](2026-12-18-native-mps-chi-and-gradients.md)
