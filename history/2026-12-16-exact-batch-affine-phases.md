# 2026-12-16 · Dense replay of diagonal and basis-permutation gates

- Scope covers Torch CPU `exact-batch` replay of physical gates compiled from
  the periodic 5×6 BCH5 MPO timesteps in `pepsy_examples`.
- Branch `develop`, baseline `39fc577`. Working-tree changes, uncommitted.

[`_exact_affine.py`](../src/pepsy/optimizers/mps/_exact_affine.py) tracks the
basis permutation of each monomial gate and expresses its weights as a parity
polynomial on the input bits. A long run with an identity net permutation
executes as one diagonal factor evaluated by a Walsh transform. The special
path covers large Torch CPU complex64 and complex128 states without gradients.
Other inputs and nonidentity permutations use the bounded gate batches.

The 0.025 and 0.0125 BCH5 gate lists contain 3,158 and 3,242 one- and two-qubit
matrices, respectively. The batch count drops from 645 and 666 to 137 for each
list. On 4,096 independent bitstrings per list, the maximum factor discrepancy
is \(1.7\times10^{-14}\) against the original parity rotations.

The 30-qubit Torch CPU complex128 run finished both branches at
\(t|J|=0.025\). The coarse replay took 517 s and the two fine steps took
972 s including dense output and readout. The squared-magnetization gap
was \(1.69980\times10^{-5}\), compared with \(1.80375\times10^{-5}\) from
the original MPO at validation bond cap 192.

`pytest -q -o addopts='' tests/test_mps_exact_batch.py -k 'not symmray'` gave
27 passes and 6 skips. The full selection's baseline Symmray fallback test
fails because the installed source checkout lacks
`TN_abelian_from_edges_rand`. Ruff and whitespace checks passed for the edits.
Installed Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.5 development, and Torch
2.14.1 were inspected together with upstream documentation. The change uses
public Torch tensor operations and existing Quimb tensor metadata.
