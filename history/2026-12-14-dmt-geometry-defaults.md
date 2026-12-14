# 2026-12-14 — Connected spin regions by default

- Scope: user clarified that ℓ means every connected region with exactly ℓ
  spins and requested removal of the old plaquette selector, default caching,
  JSON geometry definitions, and synchronized Pepsy/examples changes.
- Baselines: Pepsy `develop` at `371dc7da`; examples `main` at `ebdb55a`.
- Status at validation: working-tree changes; commit/push authorized by the
  user's initial request, pending final checks. Earlier review and connected-
  region handoffs describe their original uncommitted validation state.

## Implemented

- `square_lattice_dmt_regions(..., region_size=ell)` and the MPO optimizer
  wrapper now select every physical nearest-neighbor-connected ℓ-spin
  support, with ℓ=3 by default. The entire `kind` selector is removed.
  Open/periodic boundaries, mapping and installed storage order are retained.
- Geometry planning uses a bounded 128-entry in-memory cache by default.
  Canonical JSON includes schema version, square shape, periodicity, ℓ,
  coordinate-to-logical labels, storage order and enumeration budget.
  Input configuration JSON uses ordinary helper kwargs via `json.loads`.
  No disk cache or evolving tensor/protected numerical data is stored here.
- Whole-lattice requests avoid enumerating proper subsets. Smaller budgets
  cannot reuse a larger-budget cached result to bypass their limit.
- API docs, migration guide and benchmark CLI use spin count directly.
  The benchmark default is now every connected triple.
- Existing compression regressions retain their original explicit fixed-
  shape supports through a test-only fixture. Their numerical expectations
  and tolerances are unchanged. The new suite independently exhausts physical
  connected subsets, including nontrivial maps, layouts and periodic seams.
  Historical plaquette benchmark scripts likewise build explicit supports,
  retaining the meaning of their existing saved measurements and labels.
- Sibling `pepsy_examples/DMT/dmt.py` now defaults to connected triples and
  exposes `--region-size`, removing `--regions`. Its full ZZ update now
  builds the forward MPO for the current `U @ rho @ U†` convention; existing
  dense tests verify both physical legs for full and interval updates.
  Archived outputs are unchanged and explicitly distinguished in its README.

The numerical construction and unchanged-environment upstream audit are
recorded in the preceding [connected-region handoff](2026-12-14-dmt-connected-regions.md)
and [review fixes](2026-12-14-dmt-review-fixes.md).
The owning [region contract](../docs/api/operators/pauli_mpo.md#physical-lattice-regions)
contains JSON usage and cache boundaries.

## Validation

- Focused geometry/cache/vector/API/package checks: **134 passed**.
- Downstream dense gate, native Torch and folded-torus region checks:
  **8 passed**. The independent graph oracle finds 96 triples and 280
  four-spin supports on the periodic folded 4×4 lattice.
- Broader DMT/optimizer/replay/vector/API/package selection: **590 passed,
  1 skipped** (unavailable CuPy), including native NumPy/Torch/JAX coverage.
- Benchmark CLI default: 4×4, all 52 connected triples, χ=64, optimized
  zero-refinement split; maximum independent regional error `5.05e-15`.
  Single repeat: validation of the new default, not a timing comparison.
- Changed MPO and Pauli optimizer documentation examples executed successfully.
- Historical benchmark inventories match their original fixed supports on
  3×2/3×3/4×4; dense-Hamiltonian model checked only on 3×2.
- Ruff and whitespace checks passed for the changed package/tests/examples
  and the two downstream Python files. All **114** local file links in the
  changed package Markdown and this handoff resolve.

The first broad run stopped after 295 passes at the obsolete 36-L-shape
assertion in the optimizer wrapper test. Its expected connected-triple
inventory is 42 on a periodic 3×3 lattice, including six cyclic straight
lines; the final run uses that corrected contract.

Checks use the required `genpy` interpreter and local Pepsy source, single
BLAS threads and `/tmp` caches. No environment changes during this stage.
The earlier installed-Quimb full-suite blocker and shared PennyLane/Autoray
pin conflict remain as recorded in the review handoff; no full-suite or
clean shared-environment result is claimed.
