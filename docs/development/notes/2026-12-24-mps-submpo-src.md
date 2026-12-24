# Seed handling for explicit sub-MPO replay

On 2026-12-24 the dense NumPy path used Python 3.12, NumPy 2.5.2,
Quimb 1.15.0, Autoray 0.8.4 and Cotengra 0.8.5.dev2+g6d7f7578b.
The active environment exposed a Symmray namespace without the fermionic
constructor used in the sub-MPO tests.

## Compatibility decision

Adopt the existing [capability check](../../../src/pepsy/_internal/quimb.py)
for explicit sub-MPO events. The installed Quimb SRC compressor lacks
a named seed parameter. Passing even `seed=None` through the generic
options reached Cotengra's `_build_expression` and raised a TypeError.
The [MPS optimizer](../../../src/pepsy/optimizers/mps/optimizer.py)
now passes the seed separately to `run_seeded_quimb`, as for the FIT
guess. That helper omits absent seeds, uses the compressor argument
where supported, and serializes seeded calls to older Quimb builds.
Legacy calls can change the process-wide Quimb random stream.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray), [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
and [release notes](https://cotengra.readthedocs.io/en/latest/changelog.html),
and the Symmray [array guide](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray). The installed dispatch
and failure determined the compatibility choice. No dependency edits.

## Focused checks

The [regression](../../../tests/test_mps_compression_modes.py) checks finite
unseeded output, a rank cap, repeatability and distinct seeded outputs
for a complex128 state. The surface-code example separately compared
one rightward FIT sweep with dense projections from an independently
constructed SRC guess. The maximum absolute difference was 2e−14.

The SRC, sub-MPO, seed, guess and periodic dispatch selection across
`test_mps_compression_modes.py`, `test_optimize_mps.py` and
`test_quimb_compat.py` produced 70 passes and four failures. All four
also failed from an isolated archive of `816d9840` in the same environment.

- `test_mps_optimizer_long_range_dmrg_seeds_disposable_fit_guess[dmrg]`
  observed bond dimension 2 where the test expected 4.
- `test_mps_optimizer_rejects_dense_symmray_submpo_blocks` lacked
  `TN_fermionic_from_edges_rand`.
- `test_mps_optimizer_submpo_method_and_optimize_are_forwarded` observed
  a different contraction optimizer argument.
- `test_periodic_direct_requires_callable_dispatch` lacked callable dispatch.

The dense CPU replay was exercised here. Native Symmray, GPU replay and a
second Quimb installation remain unverified.
