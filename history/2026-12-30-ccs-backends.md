# CCS replay and backend revision, 30 December 2026

Branch `develop`. Baseline `cd9da0d6`. Prepared as a separate CCS commit
in an isolated worktree to preserve concurrent MPO, DMT and PEPO work.

- Fixed native nonlocal MPO replay, dense norm checks and OTOC contact
  detection and selection. Added graded MPS backend selection to the
  simulator and Hubbard drivers. Kept the sector device API explicit.
- Shared the Schmidt tail calculation while retaining the XY sweep and
  its inclusive bound. Updated the CCS skill, catalog, routing and prompt.
- [Numerical checks and validation](../docs/development/notes/2026-12-30-ccs-backends.md)
  include the original reproducers, CPU/CUDA tests and broad suite
  limitations. The focused suite passed 1,307 tests with two skips.
  Ruff, the skill validators, catalog and whitespace checks passed.
- The long-time Hubbard error and the paper-specific INT12 discrepancy
  remain open. No paper-scale data was regenerated.
