# 2026-12-14 — MPO DMRG compression review

Reviewed Pepsy `develop` at `34565e8` with the existing working-tree edits. The review used Quimb `1.16.0`, Autoray `0.11.0`, and Symmray `0.5.0` in `py312-pepsy`.

## Confirmed findings

- [`dmrg1` rank check](../src/pepsy/optimizers/mpo/optimizer.py#L2847). With a two-site input of bond dimension four, `chi=2`, and `fit_init_strategy="direct"`, the full-chain rank check locks the schedule into one-site FIT. The output still has bond dimension four. `dmrg2` compresses the same input to two.
- [Batched MPO target](../src/pepsy/optimizers/mpo/optimizer.py#L2604). The materialized batch path omits the gate factorization cutoff. Starting from the two-site identity, apply the upper-only gate $I+10^{-6}X\otimes Y$ at `chi=4` with both cutoffs zero. The materialized target with `k_2q_batch=2` drops the small term, giving Frobenius error $2\times10^{-6}$. The same one-gate queue with `k_2q_batch=1` and the batched layered target both agree with the dense reference to roundoff.

## Validation

- The MPO optimizer, alignment, Trotter, and operator convention suites returned 215 passes and 14 skips.
- The DMT and density fitting suites returned 155 passes, 96 skips, and one test blocked by missing JAX. The blocked test passed in a seven-test CPU check that exposed the existing JAX and Torch packages to the test process while retaining Quimb `1.16.0` and Autoray `0.11.0`.
- An independent two-site complex sandwich at `chi=2` matched the best rank-two Frobenius error to roundoff in `dmrg`, `dmrg2`, and `dmrg3`. The default `dmrg1` warm start stayed within the cap and gave a relative excess error of $4.0\times10^{-6}$ on that input.

Only this review note was added. The findings remain open.

## Follow-up fixes

- Batched materialized targets pass `target_cutoff` through to the dense gate split, matching the single-gate path.
- `dmrg1` checks the active bond cap before taking the fixed-rank one-site path. Full-chain latching also requires the MPO to be within `chi`.
- The three regression cases failed before the fix and passed afterward on Quimb `1.16.0` and `1.15.0`. The MPO optimizer, alignment, Trotter, and operator convention suites returned 218 passes and 14 skips on `1.16.0`. Ruff and `git diff --check` passed.
- The core DMT and density fitting suites returned 155 passes and 96 skips. The single JAX-dependent test deselected from that run passed in a seven-test CPU selection with the existing Torch and JAX packages exposed to the test process. The broader optional-backend run was stopped during JAX compilation after ten passes.

The fixes and tests are in the working tree on `develop`.
