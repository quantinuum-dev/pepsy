# Hermitian environments for reduced PEPS ALS

The [two-site PEPS driver](../../api/optimizers/peps.md#two-site-full-update)
now passes the Hermitian part of the reduced norm matrix to standard
ALS. It preserves negative directions without a Cholesky test, spectral
projection or spectrum diagnostics. The smaller Quimb block solves retain
their existing regularization. Native PEPO, weighted QR, reduced L-BFGS
and explicit environment gauges retain their projection defaults.

The residual keeps its sign. Negative values cannot satisfy the residual
stopping criterion. The existing local overlap validator rejects nonpositive
norms and out-of-range fidelities beyond roundoff. A missing local estimate
invalidates the accumulated product. The solver still needs a positive
target norm for normalization.

## Timing on the horizontal wall

One complex128 pair from the saved layer 11 PEPS used the central horizontal
gate from layer 12, a simple-update guess, D = 4 and a direct boundary MPS
with cap 32. The 64 by 64 Hermitian matrix had positive minimum eigenvalue
on this pair. Timings are synchronized wall-clock medians on a shared
RTX A5000, alternating the order after warm-up.

| Operation | Repeats per method | Hermitian only | Projected |
| --- | ---: | ---: | ---: |
| Matrix preparation including diagnostics | 51 | 12.1 ms | 22.6 ms |
| Reduced fit including matrix preparation | 7 | 456.0 ms | 465.3 ms |

Both fits used 15 sweeps and returned local fidelity 0.999720193252324
to roundoff. The fit times exclude boundary construction. Their interquartile
ranges overlap. These measurements do not establish a trajectory speedup.
In the original optimized circuit, 166 of 3,168 fitted gates had nonzero
negative spectral weight, with a maximum ratio of 0.208 to positive weight.
Those logs predate SU initialization. Results can differ on indefinite pairs.

## Checks

The CPU optimizer and gauge selection passed 292 tests with 87 skips.
Two additional fidelity tests covered rollback and accumulation.
The new indefinite fixture passes its original negative direction to ALS,
keeps the signed normalized cost of -1/7 and reports the out-of-range
overlap as unavailable. The temporary installed package passed 58 API and
layout tests. The sibling benchmark passed 25 focused checks, including
restoring projection for older checkpoints.

**Adopt** the existing Autoray adjoint and norm operations, Quimb ALS and
Pepsy local overlap validator. The [dependency review](2026-12-23-peps-fu-su-warmstart.md#dependency-review)
applies to this same checkout and unchanged environment. The Torch CPU
and CUDA paths exercised complex128 Hermitian averaging and the projected
control. No new dependency or installed-package changes were needed.
