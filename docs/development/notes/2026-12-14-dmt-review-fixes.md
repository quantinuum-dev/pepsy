# DMT cutoff scaling and reference diagnostics

The review fixes preserve protected data at extreme external scales and keep
reference-accuracy diagnostics independent of the selected fitting loss.

## Cutoff conversion

The ordinary MPO adapter converts an absolute physical cutoff into stored-core
units before entering the scaled bond kernel. For `sum2`, this conversion
uses twice the logarithmic external scale. With a density MPO exponent of
`-160` and cutoff `1e-6`, the equivalent threshold exceeds float range even
though the MPO and public cutoff are valid.

The adapter now saturates this threshold at the largest finite float, matching
the existing scaled-kernel policy. The cutoff still acts only on the free
residual. Regressions cover `abs`, `sum1` and `sum2`, compare in stored units,
and independently verify every protected triple after lossy compression.

## Reference-accuracy diagnostics

`reference_check_max_bond` previously disabled the automatic scalar RDM loss.
Consequently, requesting an accuracy report changed the loss contractions and
the one-site sweep implementation. A six-site complex128 regression showed
fitted amplitude differences up to `3.39e-9` despite matching loss readouts.

The diagnostic now reads its comparison matrices separately while retaining
the configured scalar or dense loss and its cached layout. Explicit
`rdm_loss="scalar"` also accepts the comparison report. Regressions retain the
original amplitude tolerances and cover both replay modes, all three loss
settings, NumPy/Torch, and pure-MPS/density-MPO targets.

The separate norm-call-count failure was test setup: MPS exponent capability
detection probes a class norm twice on a cold process. The reference test now
establishes that capability before measuring normalization calls. Its exact
one-normalization assertion remains unchanged.

## Dependency audit

Classification: **adopt** Autoray's fixed namespace invalidation; no shim or
installed-library patch is added. A warmed native Quimb/Torch SVD followed by
`TorchLinalgConfig(stabilized=True)` produces a NaN protected-observable
gradient with Autoray 0.8.4 and 0.9.0. The same regression passes with 0.9.1
and 0.11.0. The package requirement is therefore `autoray>=0.9.1`.

The local interpreter is Python 3.12. Installed versions used for the main
checks are Quimb 1.15.0, Autoray 0.11.0, Cotengra 0.8.4,
Symmray 0.5.1.dev5+g2105c828f, NumPy 2.5.2, Torch 2.9.1, JAX 0.8.2,
SciPy 1.18.0 and NLopt 2.11.0. Autoray 0.9.0/0.9.1 were probed through
isolated `/tmp` installs with the same interpreter. The 0.9.1 ordinary-MPO
DMT, refinement and contraction-dependency selection returned **65 passed**.

Installed signatures checked: `tensor_network_1d_compress` exposes
`max_bond`, `cutoff`, `method` and `optimize`; MPS `compress` accepts split
options through `**compress_opts`; `TensorNetwork.norm` exposes
`strip_exponent` and contraction options. These fixes do not change the
compression algorithm, native Symmray capability boundary or public signatures.

Upstream sources checked:
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) and
[source](https://github.com/jcmgray/symmray).

See the [session handoff](../../../history/2026-12-14-dmt-review-fixes.md)
for final validation and shared-environment status.
