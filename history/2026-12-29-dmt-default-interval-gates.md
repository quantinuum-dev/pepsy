# 29 December 2026 — Automatic DMT intervals and analytic RZZ

Working tree on `develop` at `0920f093`. Changes are unstaged and
uncommitted. The scalar-observable and coherent-core work is separate.
No simulation workers, pinned source snapshots or archived data changed.

- Both [Pauli entry points](../docs/api/optimizers/pauli_dmt.md#dense-gates-on-distant-sites)
  apply distant gates by interval. The shared compiler accepts Pepsy's
  four-axis `rzz(theta)` as well as dense matrices. The two Torch lattice
  examples reuse prepared maps. The Pauli lattice default is float64.
- [Ordinary replay](../docs/api/optimizers/mpo.md#dmt-gate-stream-replay)
  compiles fixed two-qubit conjugations into matrix units. Tests for
  the previous routes explicitly request canonical or full schedules.
  Trainable Torch payloads keep the previous ordinary replay route.
- [Construction and CPU checks](../docs/development/notes/2026-12-29-pauli-dense-gates.md#default-compiler-timings-on-29-december)
  cover both pictures, transfer ranks, weighted maps and archived circuits.
  The measured speedup applies to construction. Full trajectories can
  differ at finite bond dimension after a change in compression order.

The 15-module CPU selection passed 646 tests with three optional CuPy
skips and 38 JAX cases deselected. Separate checks passed two eager JAX
replay cases and direct JAX ZZ construction in both bases. A final focused
rerun passed 66 tests including new ordinary ZZ coverage and the updated
lattice examples. The public API and package layout passed 58 tests.
The documentation examples, Torch Heisenberg helper, skill validation,
catalog, Ruff and whitespace checks passed. The full repository suite,
GPU timing and end-to-end production trajectories were not run.
