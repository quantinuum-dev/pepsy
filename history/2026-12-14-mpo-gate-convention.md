# 2026-12-14 — MPO gate convention

- Scope covered the upper and lower actions of `MpoOptimizer` across
  replay modes, including cached and full DMT.
- Pepsy `develop` started at `79ca040` with existing connected-region and
  DMT refinement edits. This session's edits are in the working tree.
- Dense pairs now apply $U O Y^\dagger$. Quimb sub-MPO compression shares
  one implementation for exact targets, FIT guesses and live replay.
  The full-MPO DMT sandwich applies $U\rho U^\dagger$.
- Pepsy's Trotter builder and examples now pass the physical gate arrays.
  Symbolic and Kraus replay keep their earlier physical actions.
- Gaugy's replay adapter still compensates for the earlier Pepsy convention.
  Its upper payload currently uses a transpose and its lower payload
  assumes elementwise conjugation. Pepsy Examples also has a caller that
  passes an adjoint MPO to the earlier full sandwich. Both need the migration
  when using this version of Pepsy.
- The baseline reproduces the standalone CuPy DMT failure with Autoray's
  unhashable CuPy device key. The Torch QR observation and affected gates
  are recorded in the implementation note.

The default-environment optimizer, Trotter, projector and API selection
passed 263 tests with 8 skips. The CPU DMT selection passed 277 with 3
GPU skips. The MPO benchmark, DMT optimizer and example selection passed
69 on CPU. The isolated Quimb 1.16.0 convention selection passed 37 tests,
including native auto-swap, and the dense probe passed for all 19
compressors. Ruff and `git diff --check` passed. The repository-wide
run was still in progress at handoff.

## Follow-up

Gaugy now reads Pepsy's replay capability and translates its physical
right factors for either Pepsy convention. In Pepsy, wide-gate norm targets,
custom MPO tags and indices, and lower gates on rectangular MPOs were
checked against dense matrix multiplication. PEPO conjugation and raw
one-sided PEPO gates were checked separately through their public entry
points. PEPS optimizer gates now use the state's declared physical labels.
The broader selection passed 641 tests on Quimb 1.16.0 and 552 on Quimb
1.15.0, with eight skips in the latter. These counts precede the last
custom PEPS label regression. The final PEPS/PEPO selection passed 56
tests on 1.16.0. Its focused counterpart passed 20 on 1.15.0.

The staged commit was checked in a clean index snapshot on Quimb 1.16.0
and Autoray 0.11.0. The 97 focused tests passed with the other DMT changes
excluded from the snapshot.

[Implementation and verification](../docs/development/notes/2026-12-14-mpo-gate-convention.md)
· [Migration](../docs/development/api-migration.md#unreleased-mpo-gate-convention)
