# 2026-12-12 — Default DMRG handoff for DmtOptimizer

Branch `develop` started at `80cd5ac` with the `DmtOptimizer` API and both
gate policies in the working tree. The handoff changes are in the working
tree.

Both stateful batched gate modes begin with `MpsOptimizer(mode="dmrg")`
at `chi` and carry the retained fidelity product across calls. The first
trial at or below 0.9995 is retried from the accepted MPS through the
chosen DMT mode. The switch persists across calls and queue changes. A
separate per-gate floor remains optional in the stateful API. The legacy
stateless fitter keeps opt-in replay. [Handoff API](../docs/api/optimizers/dmt.md#dmrg-handoff).

The four-application, four-site CPU Ising example retained 0.9995492
after the first two applications. In application three it rejected a trial
with product 0.9993617, then fitted the remaining ten gates. Application
four used DMT for all twelve gates. All RDM audits completed.

The focused gate and replay selection passed 85 tests, including forward
and adjoint handoff in both modes. Public API and layout passed 57 tests.
The skill validators, Ruff, and Git whitespace check passed.
