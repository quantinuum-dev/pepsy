# 2026-12-30 — Native and real fermionic MPO DMT

User scope covered algorithm development for Hubbard and Etienne replay,
with small comparisons before further optimization. Branch `develop`
started at `43b78b43`. Changes are unstaged and unpublished. Concurrent
CCS work in the checkout is separate.

- Added opt-in paired density truncation and
  [real Majorana coefficients](../docs/api/operators/mpo_dmt.md#real-majorana-mpo).
  The [numerical record](../docs/development/notes/2026-12-30-fermionic-dmt.md)
  gives conventions, block counts and limitations. Existing defaults remain.
- The [fermion tests](../tests/test_mpo_fermion_dmt.py) and focused MPO,
  Pauli DMT, preservation, CCS interop, public API and package layout
  selection passed with 465 passes and 51 optional skips. Torch, JAX and
  CuPy were unavailable. Ruff and diff checks passed. No full suite.
- Sibling examples checked the 2×2 one-hole quench against the full sector
  and Etienne pairing against exact MPS. The 4×4 and 6×6 quench comparisons
  used the earlier native default. Neither prototype has a large-lattice
  convergence study. Positivity and long-time accuracy remain open.

## Follow-up review

The checkout advanced to `e2151f80` through separate CCS work. The DMT
changes remain unstaged. The [paired allocator](../src/pepsy/operators/_symmetric_dmt.py)
now balances free ranks in inverse charges when truncating. A 4×4 test
exposed an opposite-charge split outside the numerical gap tolerance.
The fix reduced the imaginary residual but left a large spin error.
The [review](../docs/development/notes/2026-12-30-fermionic-dmt.md#review-of-longer-hubbard-replays)
records the diagnosis and the negative eigenvalues on 2×2.

The same focused package selection passed with 467 passes and 51 skips
after adding U1 and U1U1 cases. Five sibling example tests passed.
New 2×2 checks cover the full density and real coefficients. At 4×4
and 6×6 the small paired caps still disagreed with CCS and PwP. Only
4×4 had a full-sector reference among those larger runs.

## Standard split audit

On the same branch and baseline, the follow-up audit corrected native
optimized rank allocation, stabilized the [shared Schur solve](../src/pepsy/operators/_dmt_refine.py)
and fixed asymmetric charge pruning in distance reports. The
[numerical checks](../docs/development/notes/2026-12-30-fermionic-dmt.md#checking-the-two-standard-splits)
cover dense and Pauli comparisons, independent Fock evolution and
lossy protected cuts. The native Hubbard example now selects either
standard split, implicit triples and complete per-gate diagnostics.

Fourteen focused package files passed with 616 passes and 68 skips.
Five example tests passed. Ruff and diff checks passed. No full suite,
accelerator validation, commit or publication. Separate CCS edits
continued in this checkout. Adjoint ties, positivity and small-cap
Hubbard trajectory accuracy remain limitations.

## Strict protection and Hermiticity checks

The checkout reached `ca254506` through independent CCS work. The DMT
changes remain local on `develop`. Added native protected observables,
cross-sector scalar correction, shared region covers, and the opt-in
[paired optimized split](../docs/api/operators/mpo_dmt.md#paired-density-truncation).
The [numerical record](../docs/development/notes/2026-12-30-fermionic-dmt.md#hermiticity-and-observable-protection)
includes the 4×4 first-loss bound, the 192-gate results, the tradeoff
between final spin and pair errors and the Etienne near-degeneracy.
The retry is a heuristic. It checks the same tolerance against a fresh
candidate. Strict CPU NumPy coverage leaves positivity, small-cap
accuracy, relaxed constraints, interval replay and accelerators open.

The broad DMT and related selection before the retry had 1,384 passes,
275 skips, one expected failure and eight variational fitter failures
under Quimb 1.16.0. Seven needed JAX. The fixed-batch FLOP assertion
also failed in an untouched archive of `ca254506`. All eight passed
in a separate CPU environment with Quimb 1.15.0 and JAX. The latter
environment also passed 284 shared NumPy, Torch and JAX solver tests.
After the retry the focused selection passed with 777 passes and
118 skips. All 56 native tests and ten sibling example tests passed
after the final changes. They cover the retry, extreme gauge and
exponent handling and the independent 4×4 bound. Ruff, relative link
and diff checks passed.
No full repository suite, commit or publication.

## Charge-aware Hubbard follow-up

Implemented native per-gate observable selection, adaptive channel
protection and the [orbital transfer filter](../docs/development/notes/2026-12-30-fermionic-dmt.md#orbital-cuts-and-drift).
The opt-in `paired-stabilized` method only projects a candidate that
already passed the adjoint check and validates the capped result again.
The physical trace supports four-mode pair measurements. Existing
truncation defaults are unchanged. The sibling Hubbard driver supports
several MPO traversals, adjacent spin orbitals, current and pair
schedules, and an independent first-layer density bound.

The focused Pepsy selection passed 1,002 tests with 136 optional skips
in the CPU environment. It covers the native replay, physical traces,
Pauli splits, preservation, CCS interop, symmetry tests and public API.
The sibling Hubbard and pairing selection passed 17 tests. These
include signed Fock permutations, a lossy 32-mode regression without
dense conversion, and independent Schmidt bounds. Ran the Hubbard docs
example and both timestep conventions. The [larger-cap record](../docs/development/notes/2026-12-30-fermionic-dmt.md#larger-caps-on-the-44-square)
separates failed Hermiticity guards from completed runs. Results and
scratch diagnostics are local. No dependency or concurrent CCS changes
were needed for these additions.

## XY comparison and neutral degeneracies

The [XY control](../docs/development/notes/2026-12-30-fermionic-dmt.md#xy-spin-control)
compares unrestricted dense and real Pauli trajectories with U1 spin
and fermionic MPOs. For singleton regions the opt-in stabilized method
can resolve neutral ties in physical Hermitian coordinates. The
[independent rank enumeration](../tests/test_mpo_dmt_xy.py) checks
all caps from 4 through 16 on a single central cut. It also forbids
dense conversion during the native split. The expanded Pepsy selection
passed 1,003 tests with 136 skips. After deterministic ordering of
cross-charge ties, 70 focused tests passed with two optional Torch
skips. The final sibling selection passed 25 tests. Ruff, relative
links, the three Hubbard API snippets and diff checks passed.

The 4×4 orbital run with paired optimization at 256 finished at spin
0.450809. The spinful runs at 64 and 128 were interrupted, with only
prefix measurements available. Earlier experimental projections
are logged separately from the shipped methods. The XY tests show
that exact number commutation and a Hermitian candidate can still
leave errors outside the initial particle sector. Neither positivity
nor fixed-sector support is enforced. Results remain local and
uncommitted.
