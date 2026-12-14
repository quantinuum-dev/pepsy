# Native fermionic MPS SRC with QR projectors

**Native MPS `guess-src` now uses random charge-conserving MPS sampling
environments and graded QR projectors. Its randomized-SVD substitute is
removed.** This supersedes the
[historical compatibility repair](2026-12-14-native-src-fermion-fix.md).

## Algorithm and ownership

The implementation is
[`native_src.py`](../../../src/pepsy/optimizers/mps/native_src.py).
It implements the random-MPS sketch variant, **SRCMPS**, described by
[Quimb's compression API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/compress/index.html#quimb.tensor.tn1d.compress.tensor_network_1d_compress_srcmps).
This is distinct from Quimb's product-noise `src` sketch family; both use
random TN environments and projector sweeps. See the
[SRC paper](https://arxiv.org/abs/2504.06475) for the underlying compression
method. Installed Quimb 1.15.0's SRCMPS source was inspected; online docs
describe a newer development version and are not an installed-API guarantee.

1. Start from the existing exact native gate target, kept separate from FIT's
   disposable guess. Extract the active interval logically, including its
   original open boundary legs.
2. Reserve a connected charge path and distribute each sketch bond's total
   dimension budget in rounds across the target's sector capacities. For U1
   charges are integers; for U1U1 they are pairs. Matching left/right indices
   have opposite duals, with

   $$
   {\color{blue}D}=\sum_q {\color{purple}D_q}\le\chi.
   $$

3. Fill allowed native sketch blocks using owned NumPy/Torch generators,
   retaining physical indices, dtype/device and fermionic dummy modes.
   Reindex sketch bonds and conjugate with Symmray's grading convention.
4. Contract forward sampling environments with public `tensor_contract` and
   normalize their arbitrary sampling scale to avoid long-window underflow.
   Sweep backward, forming graded QR projectors with `stabilized=False`.
   Each contraction is graph-planned directly on native arrays. The final
   site also uses `tensor_contract`, avoiding the installed SRCMPS wrapper's
   temporary `TensorNetwork.contract` call.
5. Write the projected window into an owned state. Exterior tensors and
   boundary indices retain their values. Run ordinary FIT against the
   unchanged exact target, without a second live-state auto-swap warm start.

No SVD occurs inside this initializer. Exact native target construction and
subsequent two-site FIT can still use their usual native SVDs. SRC sketch
rank depends on `chi`, not `cutoff` or `cutoff_mode`; cumulative cutoffs no
longer select a deterministic-SVD fallback. `cutoff_mode="rel"` works on the
tested NumPy/Torch CPU paths. Diagnostics report `symmray-srcmps`, QR
projectors, `cutoff_used=False`, and `svd_guess_used=False`.

The old MPS randomized-SVD builder and its temporary dtype/RNG compatibility
callback were removed. The lossless native QR correction for unknown
low-precision canonical centers is retained. MPO optimizer initialization is
outside this change; the constructor's default MPS mode remains `direct`.

## Accuracy measurements

The existing downstream `check_mps_modes.py` runner was reused with
`--guess guess-src --cutoff-mode rel`, complex128, U1, virtual OBC, eight FIT
sweeps, snake mapping and the same native Hubbard/Strang circuit as the
[preceding comparison](2026-12-14-native-u1-hubbard-modes.md).
No environment or installed dependency was modified.

The 3×2 NumPy check uses two dt=.2 steps and an independent sparse JW
oracle for the **same Trotter circuit**, rather than exact continuous-time
Hamiltonian evolution:

| chi | direct fidelity | dmrg fidelity | dmrg2 fidelity |
| ---: | ---: | ---: | ---: |
| 4 | .598505 | .133431 | .718063 |
| 16 | .995794 | .982842 | .996591 |
| 64 | 1 | 1 | 1 |

At chi=64 the largest energy-density error among these modes is below
`6e-15`. The 2×2 Torch CPU check, three dt=.2 steps, also reaches fidelity one
at chi=16 for direct/dmrg/dmrg2, with energy-density errors below `2e-15`.

The larger **12-site 6×2** NumPy check uses one dt=.2 step. Its reference is
direct chi=32, not an exact state:

| chi | direct fidelity | dmrg fidelity | dmrg2 fidelity |
| ---: | ---: | ---: | ---: |
| 8 | .972270 | .758269 | .978153 |
| 16 | .999735 | .912767 | .999782 |

A separate reference check gives fidelity `.999994528407` between direct
chi=32 and chi=64. This bounds the interpretation of the finite-reference
comparison; it does not establish long-time or thermodynamic convergence.

One-site FIT cannot change the initial sketch's sector dimensions. The
capacity-based allocation can perform poorly at small chi, as the table
shows. Two-site FIT can redistribute sectors and improved this tested case;
no claim of universal superiority over direct compression is made.

The SRC guess's total cap is strict. Downstream Symmray global SVD has an
existing whole-degenerate-multiplet retention policy, so final FIT/direct
outputs can exceed `chi` at an exactly degenerate truncation boundary.
A four-site spinful U1 hopping sequence `(0,3), (2,1), (0,1)` with chi=8
produces final bonds `[4,11,4]` in both direct and dmrg2 on the untouched
`b5998da7` export as well as the current code. The SRC initializer itself
returns `[4,8,4]` before FIT. This work preserves that downstream SVD policy;
it does not claim a strict final-state cap for every degenerate input.

Raw JSON artifacts are outside Git under `/tmp/pepsy_hubbard_modes/`:
`3x2_true_src_numpy.json`, `2x2_true_src_torch.json`,
`6x2_true_src_numpy.json`, and `6x2_true_src_reference_check.json`.

## Validation boundary

Tests forbid native densification and SVD inside the SRC builder, inspect
sector maps, total ranks, physical charges and output precision, and compare
small Hubbard circuits to native exact targets. Dedicated checks cover an
interior window with both exterior boundaries entangled, bitwise target and
exterior preservation, same-seed reproduction, different-seed behavior,
chi=1 connectivity, unchanged global RNGs, and a Torch gradient comparison
to the exact native norm at full rank. A 256-site complex64 product-state
check covers long-window sampling stability. Single-gate and batched paths cover
relative and cumulative cutoff modes without an algorithm fallback.

Sketch generation currently supports NumPy and Torch and requires virtual
OBC. CUDA tests exist but skip on this machine. Other sketch backends raise
explicitly; GPU execution and all dependency-version combinations remain
unverified. The environment remains Quimb 1.15.0, Autoray 0.8.4, Symmray
0.5.1.dev5+g2105c828f and Torch 2.9.1. Autoray is still below the declared
>=0.9 requirement. Full validation counts and baseline-only failures are in
the [session handoff](../../../history/2026-12-14-native-src-qr.md).
