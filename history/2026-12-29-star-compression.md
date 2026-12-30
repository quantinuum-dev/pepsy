# 2026-12-29 — Strict star compression and preparation diagnostics

Branch `develop`, baseline `42efbd4b`. This extends the [blocked MPS
work](2026-12-29-blocked-mps.md). The changes are unstaged and
uncommitted. Nothing was pushed. Other DMT, boundary and PEPS edits
in the shared checkout are outside this task.

[BlockedMpsSimulator](../docs/api/optimizers/blocked_mps.md) selects
a [direct star compressor](../src/pepsy/optimizers/mps/_star.py)
inside the existing MPS replay loop. Both parities share a strict cap.
Target overlaps during preparation are opt-in. General MPS replay
preserves its existing diagnostic and multiplet behavior.

The [validation record](../docs/development/notes/2026-12-29-star-compression.md)
includes CPU timings, double-precision comparisons, a short device
probe and alternative compressors. The 2 ns cylinder at rank 32 took
73.00 s, down from 256.15 s. Single-precision pair error increased
by 0.4632 percentage points. The two double-precision ZZ matrices
matched within 7.81e-13. The rank 64 run took 163.08 s and had
29.264% pair error. The hardware comparison is limited by shared
GPU load and unknown author block order. Rank 128 and ensemble
errors remain unverified.

The [star tests](../tests/test_ccs_star_compression.py) and blocked MPS
tests passed on NumPy and Torch including CUDA. The base environment
passed 212 CCS checks. The smoke selection passed 116 tests. Ruff,
catalog validation, skill checks, documentation links and whitespace
checks passed.

The expanded MPS, CCS and gate-stream selection had 1,580 passes,
two skips and seven failures in `test_mps_gpu_backend.py`.
`test_unitary_ledger_reads_only_one_boolean_per_replay` failed on
direct, SVD, swap, perm, DMRG2 and mix. The Torch CPU linear algebra
rescale check reads a boolean for finite factors. The JAX case of
`test_backend_ledger_matches_cpu_and_preserves_state_dtype[jax-False]`
differed from the NumPy infidelity by about 4.94e-6 at tolerance 3e-6.
All seven reproduced when running the complete backend file on the
pre-change export. The direct case passed when selected first in
isolation, so test order matters.

The public API, import, MPO, tensor and sampler selection passed
572 checks with three sampler failures. The same three reproduced
on the export from before this change in the same environment.

- `test_mps_sampler_detects_symmray_u1u1_product_without_densifying`
- `test_mps_sampler_symmray_fermionic_sector_probabilities_are_exhaustive[U1U1]`
- `test_mps_sampler_symmray_torch_blocks_stay_on_torch`

The full repository suite was not run. Local measurements and
comparison scripts are in the ignored
`store/ccs-stars-20261229/ccs-star-results.zip`.
