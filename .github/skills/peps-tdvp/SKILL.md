---
name: peps-tdvp
description: Implement, debug, or benchmark Pepsy's deterministic finite-PEPS real-time TDVP, including boundary-MPS compression, explicit Torch tangent contractions, coupled velocity solves, and exact quench comparisons.
---

# PEPS TDVP

Check the supported inputs, equations, measured scope, and proposed
improvements. [PEPS optimizer API](../../../docs/api/optimizers/peps.md#deterministic-real-time-tdvp)
· [Design and plan](../../../docs/development/plans/peps_tdvp.md).

Route sampled real-time evolution to [Pepsy tVMC](../pepsy-tvmc/SKILL.md)
and stochastic reconfiguration for optimization to [Pepsy VMC](../pepsy-vmc/SKILL.md).
Route patch-RDM fitting and density MPO evolution to the
[DmtOptimizer skill](../dmt-optimizer/SKILL.md).

## Solve and contraction invariants

- Treat the input as a dense open-boundary PEPS with fixed bond sizes and
  Hermitian one-site and nearest-neighbor terms. Preserve site index order,
  tensor tags, array backend, and device.
- Build compression maps at each midpoint stage. Use the same frozen ket
  construction on both sides of the overlap throughout the force evaluation
  and the CG solve. This makes the projected metric a Gram action up to
  roundoff. A new contraction route needs a positive semidefinite metric
  before it can use CG.
- Cache the ordinary environments. A metric action propagates the running
  sum of one-site trial insertions and pulls it back through the open bra
  tensors. Compute the local-term force once per stage. Keep the site
  velocities coupled in one linear solve.
- The Torch route implements the tangent and adjoint explicitly under
  `torch.no_grad()`. The JAX route differentiates the same frozen-boundary
  contraction for reference. Keep the force, metric action, and midpoint
  update comparable across routes.
- Report the requested cap and the retained ranks. The current frozen-ket
  route uses $r=\lfloor\sqrt{\chi_{\mathrm b}}\rfloor$ per half and a merged
  column cap $r^2$. A nominal cap change within the same $r$ leaves this
  approximation level the same.
- With bond balancing, solve in the balanced coordinates and return the
  velocity in the input coordinates. Use `balance_mode="gram"` with
  positive `balance_sweeps` to test mixed virtual-bond gauges. Compare
  gauges using the projected **physical** tangent.
  The driver commits a step after both velocity solves succeed.

## Validation and profiling

- Use the exact complex $2\times3$ tangent solve for the force, velocity, and midpoint
  state. Use the truncated Torch/JAX and equivalent-gauge cases to validate
  changes to compression, backend execution, and balancing.
  [Focused tests](../../../tests/test_peps_tdvp.py).
- For trajectory convergence, hold the seeded TFIM state, Hamiltonian, and shared times fixed.
  Vary actual retained rank, time step, ridge, or PEPS bond dimension
  independently. [TFIM quench](../../../examples/peps_tdvp_tfim.py) ·
  [Reference settings and checkpoints](../../../history/2026-12-10-peps-tdvp-tfim-refinement.md).
- Collect normalized fidelity, $m_x$, nearest-neighbor $ZZ$, and energy
  drift. Record raw norm, actual shift, shifted and unshifted residuals, and
  solve time separately. `--velocity-error` contracts the **full** PEPS
  tangent against the phase-projected Schrödinger velocity at the current
  state. It probes a different error from the compressed CG residual.
- Profile map preparation, force construction, and repeated metric actions
  on the same backend, device, retained ranks, and tolerance. Compare the
  physical velocity and the trajectory before treating a faster contraction
  as equivalent.
- Torch `profile=True` reports timings and central-bond gauge probes.
  Large weakly shifted Torch solves use a rank-96 sketch of the coupled
  metric. Set `preconditioner_rank=0` for a matched ordinary CG comparison.
  Compare total matvecs including setup, true residual, and physical velocity
  at the same shift.
- When diagnosing stability, hold the retained ranks fixed. Check the force
  by finite differences with frozen maps and probe $S$ along virtual-bond
  gauge directions. Compare ridge settings using both residuals and the
  full-space projected velocity. Verify gauge projection against that same
  physical velocity. Include preconditioner setup time and check integration
  error through normalized overlap at a smaller time step.
  [Fixed-cap stability audit](../../../history/2026-12-10-peps-tdvp-stability-audit.md).

The PEPS optimizer owns the solve and integrator. [Driver](../../../src/pepsy/optimizers/peps/tdvp.py).
The boundary subsystem owns the frozen maps and tangent action.
[Boundary setup](../../../src/pepsy/boundary/_tdvp.py) ·
[Explicit contractions](../../../src/pepsy/boundary/_tdvp_explicit.py).
