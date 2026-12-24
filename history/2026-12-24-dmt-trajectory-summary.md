# 24 December 2026 — Implement the DMT review recommendations

The user requested all four changes from the
[stability review](2026-12-24-dmt-stability-performance.md). Branch
`develop` began at `d361b020` with the earlier fixes still unstaged.
All edits remain in the working tree. No staging, commit or push.

- [Trajectory monitoring](../docs/api/optimizers/pauli_dmt.md#monitor-a-trajectory)
  records errors and positivity loss without modifying accepted states.
  [Evidence](../docs/development/notes/2026-12-24-dmt-trajectory-summary.md)
  covers dense checks, precision, limits and single-thread CPU timings.
- [Binary scaling](../src/pepsy/operators/_pauli_dmt.py) protects
  long density preparations. [Seed selection](../src/pepsy/operators/_dmt_refine.py)
  compares feasible border completions. [NumPy division](../src/pepsy/operators/pauli_mpo.py)
  fills one complex output using component views.
- The 30-module CPU selection covered 1,077 cases. The non-JAX run
  passed 1,014 with four skips and one existing float32 trace xfail.
  The 54 JAX cases passed in five groups. The final six-module
  non-JAX rerun passed 172 including the four new cases added during
  the broader run. Combined coverage was 1,072 passes without counting
  reruns twice.
- In the source-only environment, the isolated package-layout subprocess
  could not import Pepsy with `python -I`. The installed Quimb 1.16
  environment passed all 58 API and layout tests, and 190 with 21 skips
  including the DMT selection. Ruff, the math probe, skill catalog,
  API example, relative links and whitespace passed.
- GPU and the full repository suite were not rerun. The
  [previous full-suite limitations](2026-12-24-dmt-numerical-fixes.md)
  remain open.
