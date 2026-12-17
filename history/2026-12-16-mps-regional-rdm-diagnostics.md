# 2026-12-16 · MPS regional RDM diagnostics

- Scope and status. Added opt-in [regional RDM errors](../docs/api/optimizers/mps.md#regional-rdm-errors)
  on `develop` at baseline `133061e`. This entry accompanies the implementation
  and regression tests.
- `MpsOptimizer.run(rdm_diagnostics=True, rdm_regions=...)` records the
  Frobenius error for each logical support, the RMS, and the worst support.
  Progress displays the summary at completion. The getter reads the latest
  report without contracting anything.
- The default target uses exact circuit light cones from the entry state.
  An independently advanced reference supports comparisons across replay
  calls. Both readouts use trace-one RDMs and `auto-hq`. Logical labels
  remain aligned through persistent layouts, permutations, and compiled
  schedule site orders. The exact target uses the layout's selected execution
  order. The reordered one-site regression previously reported $\sqrt{2}$
  for a lossless replay.
- Adopted Quimb's public `partial_trace_exact` with Cotengra's `auto-hq`.
  Checked Quimb 1.15.0 / Cotengra 0.8.5.dev / Autoray 0.8.4 and Quimb
  1.16.0 / Cotengra 0.8.4 / Autoray 0.11.0.
  [Quimb RDM API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tnag/core/index.html),
  [Cotengra optimizers](https://cotengra.readthedocs.io/en/latest/).
- Validation. 204 tests passed and 3 skipped across MPS diagnostics, layout,
  normalization, public API, and package layout. Fifteen RDM checks passed
  with Quimb 1.15. On a $2\times3$ weighted graph state, all connected
  regions of size $\ell=2,3,4$ matched independent dense error measurements
  at $\chi=1,2,8$. A Torch CPU probe matched dense partial traces while
  preserving gradients on the live MPS. A separate probe reused four
  connected triples from `DmtOptimizer.patches`. Ruff and whitespace checks
  passed.

The [4×4 open Ising follow-up](../docs/development/notes/2026-12-16-mps-rdm-fidelity-4x4.md)
compares products of local RDM fidelities with the exact statevector
trajectory through $t=5$. The benchmark and independent audit are
reproducible from the linked examples.
