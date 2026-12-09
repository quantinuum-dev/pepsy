# DensityFit correctness review

`DensityFit` now keeps previous-MPO seed selection invariant under positive
rescaling of a valid evolution target. The review also fixes site-tag
alignment, validates independent local targets, and restores constrained
JAX refinement with the installed SciPy.

## Implementation

- [`density.py`](../../../src/pepsy/fitting/density.py) prepares independent
  targets, builds a capped seed, runs the solves, and reports diagnostics.
- [`_density_objective.py`](../../../src/pepsy/fitting/_density_objective.py)
  owns the normalized readouts and differentiable objectives shared by the
  pure MPS and density MPO branches.
- [`_density_refine.py`](../../../src/pepsy/fitting/_density_refine.py)
  owns feasibility recovery and matrix-free refinement.

An MPO seed can lose its trace sector under rank truncation. With
`initial_guess="previous"`, compare the compressed trace to the original
seed trace. In a two-site test, multiplying the evolution MPO by $10^{10}$
previously replaced a valid previous state with a product of target
marginals. The fit now starts from the same state for both scales.

The layered evolution target and an independent global reference each
have their own normalization. Validate the evolution target when its
RDMs are requested. Remove tag collisions on auxiliary copies before
Quimb groups tensors by the candidate's site tags.

Weighted observables can supply a refinement objective with
`global_weight=0`. The same short-patch error bound applies as in global
or larger-patch refinement.

## Upstream check

The workspace interpreter reported Quimb 1.15.0, Autoray 0.8.4,
Cotengra 0.8.4, Symmray 0.5.1.dev5+g2105c828f, SciPy 1.17.1,
JAX 0.11.2, Torch 2.14.1+cu126, and NumPy 2.5.2.

- **Adopt** the existing Quimb packing, lazy MPO application, environment,
  and 1D compression APIs. Site-tag alignment and target checks use Pepsy
  working copies and the existing planner. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
  [Cotengra docs](https://cotengra.readthedocs.io/en/latest/) ·
  [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
  [Autoray](https://github.com/jcmgray/autoray)
- **Adopt** matching iterate and tangent dtypes at the SciPy callback
  boundary. SciPy 1.17.1 constructed an untyped linear operator for
  `hessp` and probed it with an `int8` vector. JAX's JVP rejected that
  vector against a floating-point iterate. The callbacks keep the
  original Hessian products and cast the probes to the iterate dtype.
  [SciPy minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) ·
  [SciPy LinearOperator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html)
- **Defer** native Symmray support for the dense DensityFit objective.
  [Symmray array docs](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) ·
  [Symmray source](https://github.com/jcmgray/symmray)

## MPS and density-MPO follow-up

**MPS.** The fidelity now squares the normalized overlap amplitude. For
float32 inputs with finite, positive squared norms, applying the square
first could overflow or underflow at a common input scale of $10^{12}$
or $10^{-12}$. The lower bound on infidelity also prevents a rounded
complex64 self-fidelity above one.

**Density MPO.** The Hilbert–Schmidt distance now uses overlaps of
trace-normalized layers. Raw overlap contractions squared input scales
such as $10^{22}$ or $10^{-22}$ in complex64 before trace normalization.
Quimb's existing `make_overlap(..., return_all=True)` exposes both copied
layers for rescaling. With every objective disabled, Torch now returns the
normalized initializer without asking SciPy to differentiate a constant.

**Shared application.** Quimb's lazy application relabels operator outputs
before combining the layers. A virtual bond with the same name could then
become a hyperedge inside the auxiliary MPO. Both branches now isolate
such bonds on the working copy before applying the operator. The dense
overlap formulas still require representable norms or traces, and the
Hermitian density-MPO parameterization still allows negative eigenvalues.
