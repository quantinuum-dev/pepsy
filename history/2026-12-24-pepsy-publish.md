# 24 December 2026 — Review and publish the Pepsy changes

The user requested review, commit and push to `develop`. The branch
and remote began at `d361b020`. This entry accompanies the publication
commit for the [original review](2026-12-24-dmt-review.md),
[numerical fixes](2026-12-24-dmt-numerical-fixes.md) and
[trajectory summary](2026-12-24-dmt-trajectory-summary.md).
No further solver changes were needed during this pass.

- Quimb 1.15 CPU selections passed 281 DMT tests including 10 JAX
  cases, plus 370 MPS and PEPS tests. Separate identity transfers
  covered one to 1,090 sites and preserved trace and normalized purity
  within 5e−5 on these product inputs.
- The Quimb 1.16 environment passed 116 smoke cases. A separate
  overlapping API, layout, MPS and DMT selection passed 278 with eight
  skips. Ruff, the two CI type checks, the DMT math probe, the skill
  catalog and staged whitespace checks passed.
- Built the source distribution and wheel from an isolated export
  using the installed setuptools and its bundled wheel package. All
  ten changed library files in the wheel matched the Git index. A
  fresh interpreter imported the wheel and recorded three consecutive
  positivity losses with three accepted gates.
- These are focused CPU results. GPU and the complete suite were
  not rerun. The [earlier baseline comparison](../docs/development/notes/2026-12-24-dmt-review.md#repository-wide-comparison)
  records the 130 existing failures in that environment.
