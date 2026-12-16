# 2026-12-16 — DMT input normalization for MPO and MPS

- Scope: normalize incoming density MPO and pure MPS states before DMT
  evolution/target construction, while retaining candidate normalization.
- Branch / baseline: `develop`, `f2653596`; initial working tree clean.
- Publication: user authorized commit and push after validation.

## Implemented

- Native scaled-chain normalization of owned live/working inputs, with no
  change in bond ranks or caller tensors. Reused precision/device handling.
- Applied to exact/compressed gates, evolution-MPO targets, direct fits and
  shared replay preparation. Legacy `DensityFit` behavior remains unchanged.
- General nonunitary targets still use normalized readouts; the candidate
  denominator remains inside the loss.
- Documented the algorithm and unchanged audit in the
  [numerical note](../docs/development/notes/2026-12-16-dmt-input-normalization.md).

## Validation

- Final input-normalization/DMT replay/patching selection: **140 passed** in
  21.70 s, including all 40 new normalization cases. Log:
  `/tmp/pepsy-dmt-normalization-checked.log`.
- Broader target/replay selection before the final invalid-input guards:
  **275 passed, 11 skipped** in 68.60 s. Log:
  `/tmp/pepsy-dmt-normalization-final.log`.
- Existing variational MPO checks, including physical input-trace restoration:
  **4 passed** in 3.19 s.
- Ruff `src tests`, whitespace and local Markdown link checks passed.
- The previous full-suite Quimb `gen_block_environments` blocker remains;
  no new full-suite or GPU pass is claimed.
