# 24 December 2026 — Pauli DMT code and skill review

The user asked for a second review of the [driver changes](2026-12-24-pauli-dmt-tiers.md),
clearer code comments and updated agent guidance. Work remains unstaged and
uncommitted on `develop` at `b64217c6`. The earlier edits to ordinary MPO
interval replay guidance are preserved.

- [Region tiers](../src/pepsy/operators/_pauli_dmt.py) now own independent
  rank-aware candidate caches. Budget rejections skip diagnostic QR and
  per-split marginal checks. The [regression](../tests/test_pauli_dmt_tiers.py)
  checks plan builds, live projections and accepted verification panels.
- Clarified physical Pauli normalization, transfer weighting, observable
  covectors, cover selection and the lifetime of per-gate measurements.
  The [review note](../docs/development/notes/2026-12-24-pauli-dmt-tiers.md#follow-up-review)
  records the measured scope.
- Updated the [MPO-DMT skill](../.github/skills/mpo-dmt/SKILL.md), its
  [Pauli driver reference](../.github/skills/mpo-dmt/references/pauli-driver.md),
  UI metadata, catalog and bundle. The skill validator, catalog validator,
  mathematical kernel probe, bundle and local link checks passed.
- The final focused CPU run passed 216 tests covering Pauli DMT, overlap,
  tiers, planning, verification policy and lattice cases. One Torch test
  emitted a rank-deficient QR warning. Ruff and diff whitespace checks
  passed. The full repository suite and GPU backends were not run.
- Long benchmark jobs stayed stopped. Earlier 5 × 6 results and the previous
  replay archive predate this follow-up.
