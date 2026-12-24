---
name: pepsy-tvmc
description: Prepare, implement, resume, profile or validate sampled real-time PEPS evolution (tVMC) in Pepsy. Use for AnalyticIsingVMC, sampled TDVP, Ising wall preflight, adaptive chains, ridge selection, checkpoint recovery, CPU/MPI versus CUDA fits and convergence across seeds or bond dimensions.
---

# Pepsy tVMC

Start with the requested outcome. Use the [usage guide](../../../docs/howto/tvmc.md)
for commands, the [VMC API](../../../docs/api/vmc.md#analytical-ising-peps-time-evolution)
for options and the [module map](../../../docs/development/modules/vmc.md#analytical-spin-backend)
for code changes. Follow [AGENTS.md](../../../AGENTS.md) for environment and scope.

## Select the implementation

| Request | Route |
| --- | --- |
| Dense open spin-½ PEPS with uniform Ising couplings | `pepsy.vmc.AnalyticIsingVMC` |
| Real site-dependent X, Z and ZZ terms | `MCState` and `VMC(..., backend="analytic")` with an `OperatorSum` |
| Explicit Torch or NetKet/JAX evolution, fermions, symmetry or energy optimization | [Pepsy VMC](../pepsy-vmc/SKILL.md) for engine-specific support and tests |
| Deterministic finite-PEPS TDVP | [PEPS TDVP](../peps-tdvp/SKILL.md) |

Preserve an explicitly selected engine. Confirm the state, Hamiltonian
signs, site order, active sites, preparation time, requested endpoint and
reference before comparing runs. The analytical model uses
$H=J\sum_{\langle ij\rangle}Z_iZ_j-h\sum_i X_i$. Symbolic coefficients
enter directly. The full 100-spin and corner-cut 98-spin walls differ.

## Match the requested action

- **Prepare only.** Inspect settings or build the requested driver without
  sampling or stepping. For the [full 10×10 wall](../../../docs/howto/tvmc.md#preview-the-wall)
  use a single process with `--dry-run` last. Report geometry, sample
  budget, time interval, output path and what remains unverified.
  Leave paused runs untouched.

  ```bash
  python examples/analytic_ising_wall.py @examples/analytic_ising_10x10.args --dry-run
  ```

- **Diagnose a fit.** Use retained spins at their original parameters.
  Compare velocities, costs and held-out errors on identical batches.
  `model.fit(...)` leaves the PEPS unchanged. A fixed fit does not test
  chain mixing or the integration error.
- **Evolve or resume.** Use the authorized resources and a fresh output
  location. Check [restart settings](../../../docs/howto/tvmc.md#resume-a-completed-step)
  before continuing. Keep the last complete checkpoint on rejection.
  Report the failing stage and diagnostic before changing a guard or
  proposing a different numerical protocol.

## Preserve analytical tVMC behavior

- Keep spins in row-major `model.sites` order and retain the
  `(draw, chain, site)` axes. Restore repeated draws after deduplication.
  Train on one group of chains, choose shifts on validation chains and
  reserve a separate group for held-out errors. Adaptive sampling checks
  training spin observables only.
- Build environments at the current stage parameters. Compression freezes
  the external environments for analytical derivatives. Check exact small
  systems before attributing drift to the sampler or solver.
- A complete step needs a predictor and a resampled midpoint. Publish the
  update only after both succeed. Measure accepted tensors on fresh chains.
  Record both stage reports and distinguish total energy from energy per site.
- Compare CPU/MPI and CUDA using the same states, draws, precision and
  contraction settings. Include sampling, contractions, transfers, Gram
  construction and the solve. CUDA fits on rank zero while sampling and
  environment contractions stay on CPU. Report peak memory separately.

## Verify and hand off

For a preflight regression, use this one test from the repository root.

```bash
python -m pytest -q -o addopts='' tests/test_vmc_regularization.py::test_preflight_full_grid_and_legacy_wall_without_launch
```

For fixed-fit changes use [the regularization tests](../../../tests/test_vmc_regularization.py).
For sampling, integration or restart changes choose the corresponding
[analytical tests](../../../tests/test_vmc_analytic.py) within the requested
execution scope. That file also contains trajectories and device tests.
Use [portable API tests](../../../tests/test_vmc_api.py) for dispatch changes.

Report what was prepared, executed or resumed, the last verified time,
and the evidence for accuracy and cost. A small solve residual alone
cannot establish convergence. Use the [diagnostic guide](../../../docs/howto/tvmc.md#interpret-the-results)
to choose the next check.
