# 2026-12-16 — second DMT patching review

- Scope: user-requested review of the existing DMT patching implementation.
- Branch / baseline: `develop`, `943a7ea3`, with the uncommitted
  [patching work](2026-12-16-dmt-patching.md) preserved.
- Commit status: working-tree edits; nothing staged, committed or pushed.

## Finding and fix

Patched MPS `fit_step(state)` rejected its default scalar loss when called
without a gate, evolution MPO or separate global reference. Reproduced the
error before repair. The direct input now supplies the fixed replica target,
as for direct density-MPO compression. Gate and evolution-MPO targets keep
their existing policies. The patch planner and normalization are unchanged.

## Added checks

- Independent connected-support coverage for sizes one through four,
  mixed rectangles and periodic seams.
- Direct compression of MPS and density MPO inputs against dense losses.
- Repeated coordinate-mapped gates, adjoints, implicit and fixed operator
  references against independently evolved targets.
- Confirmed that a density-MPO rank change rebuilds its cached layout,
  followed by reuse once the ranks stabilize; targets remain fresh.
- Updated the owning API guide and changelog.

## Validation

- The original 43 patching cases passed before review changes.
- Expanded patching/replay/target selection: **242 passed, 11 skipped** in
  98.69 s, including all 57 patching cases. Log:
  `/tmp/pepsy-dmt-patching-review.log`.
- Ruff `src tests`, whitespace and changed local Markdown link checks pass.
- Reused the same unchanged installed-library audit. The previously
  reproduced full-suite Quimb `gen_block_environments` blocker remains;
  no new full-suite or GPU pass is claimed.
