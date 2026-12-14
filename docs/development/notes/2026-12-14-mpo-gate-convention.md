# MPO gate convention

Quimb orders an MPO's dense axes as upper (row) then lower (column).
Pepsy adopts its output/input gate order across MPO replay. Direct index
gating contracts `U` on the upper leg and `Y.conj()` on the lower leg.
Sub-MPO compression uses matrix multiplication and takes `U` and
`Y.conj().T` as its left and right factors. The DMT matrix-unit transfer
uses the same index contraction as direct gating. Reversing the support
permutes the site axes within each group.

Quimb 1.15.0 uses Pepsy's layer-compression fallback. Quimb 1.16.0 supplies
the forward auto-swap sandwich and applies the original gate to both
layers with `dagger=False`. The full-MPO DMT sandwich uses Quimb's lazy
left and right multiplication before the protected sweep.
[Quimb MPO API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/core/index.html#quimb.tensor.tn1d.core.MatrixProductOperator.gate_sandwich_with_auto_swap).

The complex128 regressions compare against dense matrix products for
independent upper and lower gates, one-sided actions, and bare gates.
The native auto-swap check uses a reversed distant support. The DMT
checks compare full, cached adjacent, routed and one-site updates with
independent physical targets.

The independent dense product probe passed for all 19 Quimb 1.16.0
compression methods using Autoray 0.11.0. Quimb 1.15.0 passed for the 15
methods in that build. The Torch gate regressions also exercise a lazy
`U.mH` view through replay and norm diagnostics.

The lossy Torch gradient regression retains its original physical
generator. Its transpose exercises rank-deficient QR and gives the same
gradient discrepancy before and after the API change (autograd
`-0.246625`, dense finite difference `-0.238132`). Reproduced with
Torch 2.14.1+cu126, Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b and Symmray 0.5.1.dev5+g2105c828f.

[API migration](../api-migration.md#unreleased-mpo-gate-convention).

## Replay compatibility follow-up

Sub-MPO compression uses the selected leg's dimensions and the target's
site tags. It restores outer legs outside the sparse gate support after
Quimb's lazy application. Wide nonunitary gates use sub-MPO norm targets.
The rank check for unitary gate tensors groups all output and input axes.

The PEPO sandwich paths apply the same forward action. Raw lower-leg
gating contracts directly against the column indices, so `Y.conj()`
implements right multiplication by $Y^\dagger$. PEPS gate replay takes
its physical labels from the supplied state.

The latest released Quimb is 1.16.0. Its changelog documents the boundary
selector rename and the new compression defaults. The checks use public
gate APIs with explicit numerical controls. The existing namespace fallback
also covers PEPS and PEPO on older Autoray with CuPy.
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html).
