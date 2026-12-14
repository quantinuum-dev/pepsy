# 2026-12-14 — Complete connected-region DMT and cut reuse

- Scope: check the paper construction, support all physical connected
  ℓ-site 2D regions, improve the shared API and measure acceleration.
- Branch / baseline: `develop`, `371dc7da`, with the preceding uncommitted
  [review fixes](2026-12-14-dmt-review-fixes.md) preserved.
- Commit status: uncommitted; nothing pushed.

## Implemented

- `square_lattice_dmt_regions(..., kind="connected", region_size=ell)`
  reuses `ClusterPlan` to enumerate every connected square-graph region of
  exactly ℓ sites. It handles periodic seams, mapper order and installed
  storage layouts. Budget exhaustion raises without returning a partial
  inventory; the single whole-lattice request avoids proper-subset enumeration.
- `MpoOptimizer.dmt_lattice_regions` forwards the size and enumeration budget.
  The same inventory can be supplied to protected compression or RDM fitting.
- Optimized cuts reuse their strict protected bases when computing their
  paper seed and retain fixed target projections/scales across candidate
  checks. Reuse is confined to one immutable cut. Guards and tolerances remain.
- The maintained benchmark exposes connected size, truncation method,
  region selection and alternating-refinement budget.
- API guides distinguish protected-SVD, optimized fixed-border completion
  and variational `DmtOptimizer` fitting.

## Paper and performance evidence

See the [mathematical check and measurements](../docs/development/notes/2026-12-14-dmt-connected-regions.md).
The original paper's rule is the connected-residual protected SVD. The 2D
extension preserves the explicitly inventoried physical RDMs of the current
post-gate target; plaquettes alone omit some connected triples. This does
not certify untruncated long-time dynamics or global positivity.

Matched complex128 CPU compression, five alternating repetitions after
warm-up, measured 2.5–5.3% lower end-to-end time for optimized cuts across
three fixtures. Old/new core arrays were identical; independently measured
regional defects stayed below `1.1e-14`. Protected-SVD timing was essentially
unchanged. No large general speedup is claimed.
A separate same-input 6×6 comparison measured approximately 2.7× cheaper
compression for real Pauli storage versus ordinary complex MPO storage,
with the same physical regional/global errors. Preparation, conversion and
validation are outside timing; this is a representation-specific result,
not an additional kernel speedup.

## Validation

- Initial paper/kernel/ordinary compression selection: 104 passed.
- New exhaustive inventory and physical-preservation selection: 34 passed;
  the whole-region shortcut is also checked in the broad run below.
- Benchmark CLI: 4×4 connected-triple optimized compression and four-gate
  3×3 protected-SVD replay passed their independent regional checks.
  Replay includes an interior routed update.
- Broader DMT/API/package selection: **564 passed, 1 skipped**. The skip
  requires unavailable CuPy. This includes the paper's independent complete-
  basis reference, native NumPy/Torch/JAX cases and public API/package checks.
- Ruff `src tests` plus the changed benchmark, whitespace and local
  documentation-link checks: passed.

The first version of the new test used expensive global Pauli dense readouts;
it was interrupted and replaced by independent product-mixture RDM oracles
and ordinary ket/bra trace contractions. The physical assertion tolerances
were retained. A zero-step protected-seed check selects dense RDM differences
so its reported squared error is resolved below the scalar purity
cancellation floor.

Checks activate `genpy`; benchmark BLAS/OMP/Accelerate thread counts are one.
No dependencies were changed during this task. The earlier shared PennyLane
pin conflict and installed Quimb `gen_block_environments` full-suite blocker
remain as recorded in the preceding handoff. No full-suite pass is claimed.
