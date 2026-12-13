# Density MPO gate replay in DmtOptimizer

Represent the density operator in an orthonormal local Hermitian basis. Gate
targets keep the factors for $U$ and $U^\dagger$ separate until contraction.
The light cone traces the exterior of the density MPO directly. In a scalar
patch contraction, both copies instead select the identity coefficients
on traced sites and join their open Hermitian coefficient indices.

The capped replay trial scores

$$
{\color{blue}F_{\mathrm{HS}}}(\rho,\sigma)
= \frac{|\operatorname{Tr}(\rho^\dagger\sigma)|^2}
{\operatorname{Tr}(\rho^\dagger\rho)\operatorname{Tr}(\sigma^\dagger\sigma)}.
$$

The same product of retained fidelities carries across gate and evolution-MPO
steps. Each rejected step starts its RDM fit from the last accepted MPO.
The fitter restores the canonical gauge and puts the trace normalization on
the selected center core. Gate windows use real transfer factors on the active
span and fix the exterior in the window gauge.

## Protected initial guess

White et al. truncate the free connected block after exposing the trace
and the protected marginals on each cut. Pepsy's explicit region selection
extends this protection to mapped plaquettes. The initializer assembles the
fit target as an uncapped tensor train, removes its complex gauge before
truncation, then uses the shared DMT sweep with the trace covector
$\sqrt d\,e_0$. The sweep preserves the selected regions of the seed in a
real orthonormal basis. The global reference and the variational loss remain
independent inputs. [White et al., Section III and Appendix B](https://arxiv.org/pdf/1707.01506#page=4)

## Upstream compatibility

The development environment used Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1, and Symmray
0.5.1.dev5+g2105c828f. Adopted the installed Quimb public QR factorization
and tensor-network gate application. The ordinary dense MPO route retains
Cotengra contraction planning. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
· [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)

Use ordinary indexing to select the identity coordinate and capture static
dtypes before tracing the Torch loss. This avoids the lazy `take` axis
signature and dynamic dtype dependency in Autoray 0.8.4.
[Autoray](https://github.com/jcmgray/autoray)

The implementation retains the existing dense, open-boundary input contract.
[Symmray array documentation](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)

[Public API](../../api/optimizers/dmt.md) · [Regression tests](../../../tests/test_dmt_optimizer.py)
