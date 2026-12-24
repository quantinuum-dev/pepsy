# Positive norm environments for PEPS full update

The [two-site optimizer](../../api/optimizers/peps.md#two-site-full-update)
now uses the positive part of the Hermitian norm environment for reduced
fits. This supersedes the default in the [Hermitian-only study](2026-12-23-peps-hermitian-environment.md).
Truncated PEPS pairs keep the SU initial guess. The outer QR/LQ bases
stay fixed. No environment gauge or Cholesky shortcut was added.

## Checkpoint replays

The 98-spin horizontal wall used second-order Strang evolution,
$\Delta t=0.05$, smart gate order, direct boundary MPS compression at
$\chi=2D^2$, Torch complex128 on an RTX A5000, seed 435 and at most
20 ALS iterations per gate. Each Hermitian-only trajectory reported a
nonpositive local norm before the target norm check stopped evolution.
For each case we loaded the last complete checkpoint, rebuilt caches
and ran the next 176 pair gates with explicit projection.

| D | Step replayed | ALS fits | Fits with negative eigenvalues clipped | Exact SVD |
| --- | --- | --- | --- | --- |
| 2 | 50 | 176 | 3 | 0 |
| 3 | 4 | 176 | 166 | 0 |
| 5 | 3 | 176 | 176 | 0 |
| 6 | 5 | 170 | 170 | 6 |

All 698 fitted pairs converged. All 704 local overlaps were valid and
all four saved outputs were finite. The counts include any negative
weight, however small. Rebuilding the caches can change the inputs to
the fit. These replays test the previously failing steps only. The
independent trajectories starting at zero are separate.

## Implementation and evidence

**Adopt** the existing Pepsy spectral projection with a zero floor.
The optimizer resolves an omitted setting and `psd_project=None`
to `True`. The explicit `False` path retains signed residuals.
The indefinite-matrix test compares the actual ALS input against an
independent Hermitian eigendecomposition with negative eigenvalues
clipped. The initial default failed this check.

The [same-session dependency review](2026-12-23-peps-fu-su-warmstart.md#dependency-review)
applies. No upstream dispatch or package requirements changed. Checks
used Torch 2.14.1+cu126, Quimb 1.15.0, Cotengra 0.8.5.dev2+g6d7f7578b,
Cotengrust 0.2.1 and Autoray 0.8.4. Autoray is below the declared
minimum. Symmray was unavailable.
