# Complex CMI boundary projection

## 2026-12-18

The dense complex route interprets each slice $A_s$ at a fixed shared index
$s$ as a bipartite amplitude. On the smaller exclusive space it contracts
$G_s=A_sA_s^\dagger$ as a network with one conjugate copy. If $u_s$ is the
leading eigenvector, the carried factors represent $u_s(u_s^\dagger A_s)$.
This projection minimizes the rank-one error in Frobenius norm and is
invariant under rephasing of $u_s$. Tensor rescaling for the Gram contraction
keeps squared magnitudes in range. The projection uses the original input
scale. For adaptive cover selection, the classical conditioning weight is
$\operatorname{tr}(G_s)$ and the slice score is twice its normalized
Schmidt entropy. See [Watrous, Quantum entropy and source coding](https://cs.uwaterloo.ca/~watrous/TQI/TQI.5.pdf).

The implementation adopts Quimb's dense conjugation and explicit index
relabeling, Cotengra contraction trees, and Autoray's native Hermitian
eigensolvers. Installed versions were Quimb 1.16.0, Cotengra 0.8.4,
Autoray 0.11.0 and Symmray 0.5.0. Tests also covered Quimb 1.15.0 with CPU
Torch and JAX. The backend eigendecompositions have spectral-gap constraints
on differentiation. [Torch eigendecomposition](https://docs.pytorch.org/docs/stable/generated/torch.linalg.eigh.html) ·
[JAX eigendecomposition](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.eigh.html)

The optional frontier cap counts the entries of the Gram output, as well
as carried factors. The path report covers contraction work. It excludes
the cost of diagonalizing the Gram matrix.
