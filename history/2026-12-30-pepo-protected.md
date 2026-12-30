# 30 December 2026 — Real Pauli PEPO and protected SVD

The user requested a first implementation, commit and push on Pepsy
`develop` at baseline `7b452989`. This entry accompanies the implementation
commit. Unrelated local CCS and fermionic MPO work is excluded.

- Added native `PauliPEPO` storage and
  [protected replay](../docs/api/optimizers/pepo.md#protected-svd) in both
  bases with weighted coordinates, SU or BP norm metrics, linear trace BP,
  two-sided DMT and a one-sided projected split.
- The [4×4 statevector comparison](../docs/development/notes/2026-12-30-pepo-protected.md)
  measures physical errors independently of the frozen constraints. Loop
  expansions and patch corrections remain deferred.
- A snapshot containing just this code on the baseline passed 238 tests
  under Quimb 1.15 in an isolated editable installation. The selection
  covered both PEPO optimizer modules, public API, package layout, Pauli
  DMT and DMT cutoffs. This also resolved an earlier isolated import failure
  in the shared interpreter where Pepsy was only on `PYTHONPATH`.
- Under Quimb 1.16 the PEPO and public/layout selection passed 137 tests
  with four optional Torch skips. The first environment covered these
  cases. Ruff, relative links and whitespace checks passed. The full
  repository suite was not run.
- Scope remains open qubit lattices with dense NumPy double precision.
  Protection applies to frozen messages. Exact physical marginals on loops,
  long-time accuracy and positivity are not guaranteed.
