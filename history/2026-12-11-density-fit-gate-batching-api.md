# 2026-12-11 — DensityFit batching API and scalar gate patches

- Scope — Select whole-block or adaptive fitting for a full gate list through `DensityFit.run` and support tensor-network patch contractions for both modes.
- Branch and baseline — `develop` at `bbf5d7b` with existing planner, weighted-observable, and MPO scalar-loss changes in the working tree.
- Commit status — Working tree.

[`gate_batching`](../docs/api/fitting/local.md#adaptive-gate-batches) selects
whole-block or adaptive fitting. The adaptive mode uses one shared capped
MPS reference per batch. Whole-block mode can use a shared MPS reference
with `reference_rdms=True`.

[`rdm_loss="scalar"`](../docs/api/fitting/local.md#scalar-patch-contractions)
uses the same closed replica contractions for shared MPS references as for
layered MPO targets. The exact MPO target is still kept separate when a
capped overlap reference is supplied. The scalar gate route requires a
gradient solver. Exact circuit light-cone targets and the larger-cap patch
comparison use the dense route.

The contraction audit verified that the existing dense gate fits materialize
RDMs and that the scalar objective can use a capped MPS reference directly.
Tests compare scalar and dense fits over whole-block and multi-batch gate
lists, guard against dense patch readouts, and check that closed patch
networks use the fitter's planner. Small whole-block and adaptive runs also
used the default cached Cotengra hyperoptimizer with a fresh cache. Installed
Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b, Symmray
0.5.1.dev5+g2105c828f, and Torch 2.14.1+cu126 were used for that check.

The DensityFit and public API selection passed 207 tests with 11 CUDA
skips. The follow-up scalar gate selection passed all three tests,
including early solver validation on an empty adaptive stream. NumPy/JAX
and Torch CPU gradient fits reduced the loss in both batching modes.
After the working tree gained automatic scalar selection for MPO steps,
33 gate, scalar, and target tests passed with four CUDA skips.
Ruff and the Git whitespace check passed.
