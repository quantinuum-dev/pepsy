# FU native dense ALS dispatch

Scope: isolated branch `codex/fu-native-dense-als`, based on `ee22198`.
Shared develop is unchanged. The downstream FU resolution campaign snapshots
this tested source explicitly; no release or develop merge is performed.

A χ=6, norm-boundary χ=36 CUDA prefix failed when a reduced local tensor
exceeded 512 entries. Installed Quimb's `dense_solve='auto'` then constructed
a SciPy TNLinearOperator with Torch complex128 dtype. This is a dispatch
failure, not a failed SVD or an out-of-memory event.

ReducedPair now passes the existing public `dense_solve=True` option to
Quimb's ALS. The reduced norm is already dense. This retains native local
eigh/PSD solves without forming the expanded physical-identity metric or
changing χ, dtype, cutoff, tolerances, initialization or gate order.

Classification: adopt an existing public option. Rechecked the official
[Quimb fitting API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/fitting/index.html),
Quimb/Cotengra changelogs and Autoray/Symmray repositories. Installed dependency
versions are unchanged from the native PEPO FU audit. No library is vendored
or upgraded.

Validation: 178 PEPO/native-pair tests pass, including four new χ=6 tests
covering complex64/128 on Torch CPU and CUDA and guarding against SciPy
operator dispatch. Another 61 PEPS FU tests pass. Whole src/tests Ruff passes.
The failed large local solve now completes a 5×5 CUDA prefix at χ=6/36.
The initial test's default boundary cutoff was replaced with zero to make its
independent dense-fidelity comparison exact rather than weakening tolerances.
