# Independent local and global MPS targets

DensityFit now accepts fixed local RDMs independently of its global MPS
reference. The [API guide](../../api/fitting/local.md#independent-local-rdms-and-global-mps-reference)
owns usage and the [2D example](../../../examples/density_fit_2d_targets.py)
shows repeated evolution.

## Implemented

For a normalized candidate with output cap $\chi$, the combined objective is

$$
\mathcal L(v)=
{\color{purple}\lambda E_{\mathcal A}(v;R)}+
{\color{blue}\gamma(1-|\langle\widetilde\phi_\kappa|v\rangle|^2)}.
$$

The reference cap $\kappa$, output cap $\chi$, and evolution-MPO bond $D_W$
are independent. `rdm_targets` works with MPS and density-MPO candidates.
`global_target` supplies a separate reference; `global_weight=0` skips its
loss and diagnostics. The existing local-first constrained solve and
optional one-site warm-up use the independently supplied RDMs. Changing
nonzero weights or numerical targets does not change the compiled layout.

`CircuitLightCone` snapshots numerical unitary qubit gates, selects backward
cones for each ordered patch, and contracts separate MPS ket/bra layers.
Unitary gates disjoint from the backward support cancel exactly. Calls
refresh numerical operands and cache Cotengra expressions by labeled graph
and shapes. No density MPO or evolved MPS is constructed. `IsingLightCone`
uses this contraction path for MPSs with a smaller cone: exterior-exterior
$ZZ$ gates cancel because the middle layer commutes.

`build_mps_reference` delegates deterministic gate or full-MPO replay to
`MpsOptimizer`, restores permutation order, caps and normalizes the owned
result. It does not mutate the evolution input. A reference at $2\chi$ is an
explicit approximation, not a certified projection or error bound.

For an affordable MPO, local RDMs retain the uncompressed $W|\psi\rangle$
target even when a separate compressed global MPS is supplied. Explicit
RDMs take precedence over this local readout. Soft-observable references
follow the selected global reference when one is supplied.

## Cost and limits

Targets are built once per time step. Candidate RDMs and their derivatives
are recomputed during optimization; numerical environments are not reused
after candidate tensors change. Compiled structures remain reusable.
Materializing a $k$-qubit patch requires $4^k$ entries, and deep light cones
can still have expensive exact contractions. The general circuit evaluator
does not yet share all numerical prefix contractions across different cones.

Light-cone inputs and fitting support dense NumPy/JAX/Torch arrays after the
[backend follow-up](2026-12-09-lightcone-backends.md). Nonunitary gates cannot use exterior gate
cancellation and are rejected by `CircuitLightCone`. Native symmetry,
fermionic circuits and general local dimensions are outside this evaluator.
No new positive-density parameterization is introduced.

## Upstream audit

Inspected installed signatures for Quimb 1.15.0 `gate`, `make_norm`,
`gate_with_op_lazy`, `normalize` and `compress`, and Cotengra 0.8.4
`array_contract_expression`. Autoray is 0.8.4, Cotengrust 0.2.1,
Symmray 0.5.1.dev5+g2105c828f, JAX 0.8.2 and Torch 2.9.1.

- **Adopt:** public lazy Quimb gates/norm networks and Cotengra array
  expressions. Checked the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
  [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
  [changelog](https://cotengra.readthedocs.io/en/latest/changelog.html).
- **Adopt:** existing dense dispatch and replay infrastructure; checked
  [Autoray](https://github.com/jcmgray/autoray). The existing planner factory
  retains its Cotengra fallback; no new Cotengrust requirement is added.
- **Defer:** native Symmray circuit light cones after checking the
  [array documentation](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  and [repository](https://github.com/jcmgray/symmray).

## Validation

The focused regressions compare general and commuting Ising light cones with
dense evolution on a six-site 2D graph, including reordered patches and a
periodic seam. They check numerical refresh and path reuse, independent
local/global references, a finite-difference gradient, JAX/Torch solves,
Hessian-vector solvers, local-only/global-only modes, constrained refinement,
physical-index alignment, and owned reference construction.

The initial three-step 2D example ran with output cap two and reference cap four.
Its mean squared patch errors were approximately $3.22\times10^{-6}$,
$2.43\times10^{-4}$ and $1.26\times10^{-3}$. These are errors against each
step's local targets, not a long-time exact-state error estimate.

Final suite status is recorded in the [session handoff](../../../history/2026-12-09-independent-mps-targets.md).

## Additional review corrections

- Single-precision input norms used a double-precision imaginary-part
  threshold. Mixed-precision gates could also produce a different norm
  precision from the RDM contraction. Use a common dtype, dtype-aware checks,
  and restore the exact Hermiticity/trace invariants after contraction.
  Unitarity validation uses promoted arithmetic and a bounded tolerance.
- Stored MPS exponents of $\pm400$ overflowed or underflowed the reference
  norm. Their positive global scale cancels; strip it on the owned state
  and before final normalization.
- Python deepcopy rejected Torch non-leaf input tensors. Clone detached
  arrays and replay under `torch.no_grad()`, preserving caller data and
  derivatives. Reuse the existing capability-gated backend string-namespace
  shim at this frontend boundary; no new linalg policy is installed.
- Independently vectorized density MPOs could choose different coefficient
  names. Align those outputs and rename colliding reference internals first.
  Apply the same collision protection to MPS reference outputs. Restore the
  candidate's site tags after reference-based initialization.
- RDM-only seeds cannot define unspecified post-step observable values.
  Require an evolution/global reference or explicit expectation references.
- Trajectory streams have an empty ordinary replay queue. Reject their
  explicit trajectory flag as well as ordinary control event types when
  building a deterministic global reference.

The reviewed three-step example completed at the same caps, with local
errors approximately $3.22\times10^{-6}$, $2.03\times10^{-4}$ and
$1.06\times10^{-3}$. These measurements describe the reviewed run; they do
not establish solver convergence or reference-cap convergence.
