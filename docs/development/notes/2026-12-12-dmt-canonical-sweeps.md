# Canonical center during DMT sweeps

This note records the initial one-site policy. The current API keeps a
consistent canonical center at fit boundaries with any solver, and uses
SciPy by default. [DmtOptimizer API](../../api/optimizers/dmt.md#canonical-rdm-updates).

The initial policy defaulted weighted pure-MPS fits to one-site sweeps. Each
one-site update acts at the normalized orthogonality center. The QR move leaves the
state invariant and makes the following site the next center. Padding the
candidate to the feasible ranks at the start of the fit fixes its bond
profile throughout both sweep directions. Replay can retain smaller ranks
until the RDM handoff. [DmtOptimizer API](../../api/optimizers/dmt.md#canonical-rdm-updates).

**Adopt** Quimb's public right-canonicalization and adjacent-site
canonicalization methods. Quimb 1.15.0's `normalize=True` uses a subscript
assignment that reinserts the center into the tensor order. Normalize its
data in place to preserve reusable packed layouts. Installed Autoray
`0.8.4`, Cotengra `0.8.5.dev2+g6d7f7578b`, and Symmray
`0.5.1.dev5+g2105c828f` keep their existing dispatch and planner responsibilities.
[Quimb 1D canonicalization](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/core/index.html#quimb.tensor.tn1d.core.TensorNetwork1DFlat.right_canonicalize).

The six-site regressions inspect both sides of each tensor update during
exact-gate, compressed-gate, and MPO handoffs. They check the normalized
center, the isometries on both sides, and the `[2, 3, 3, 3, 2]` bond
profile at `chi=3`. The return center is checked at the midpoint and at an
explicitly requested site. The exact-gate case also checks the RDM warm-up.

The final review checked both gate modes with variable bond ranks. Both
stateful fits use the same midpoint as the fixed-layout fit. A SciPy
regression inspects the packed center of a previous-state seed, starting
from an MPS with norm three. Scaling the center to unit norm before packing
keeps the solver's coordinates independent of the input scale.
