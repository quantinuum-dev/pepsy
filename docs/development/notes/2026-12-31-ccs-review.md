# Review of CCS coupling and scaling, 31 December 2026

The review of `e3d5f20a` found two large temporary allocations. Both
fixes leave the [self-consistent fit](2026-12-31-ccs-coupling.md) and
its three rank controls unchanged.

## Hubbard bath projection

The [Schmidt control](../../api/optimizers/fermionic_ccs.md#schmidt-bath-control)
built a Gram matrix on the exterior basis. Even a short exterior may
contain every particle, leaving only one complementary determinant.
For a block of shape $m \times n$, the solver now diagonalizes a Gram
matrix of order $\min(m,n)$. It transposes the block back after projection.
Each cut still uses one rank budget across charge sectors.

With three up particles on a 20-site chain, a ten-site core starting
at position 10 and a rank cap of three, the largest matrix fell from
$120 \times 120$ to $10 \times 10$. This reduces the number of entries
in that matrix by a factor of 144. The full ket still has 1,140 entries.

- For a product ket at this filling and a cap of 1,000, NumPy and CuPy
  left the ket unchanged with either exterior. Both reported a dimension
  bound of $1+10+10+1=22$ and zero discarded weight.
- Compared two alternating steps to dense interleaved Fock SVD for every
  up and down filling on four, five and six sites. Used complex Gaussian
  states with seed 518, rank three, and bath widths one and half the
  chain rounded down, in both orders. Across 440 two-sided steps the
  maximum amplitude error was $3.56 \times 10^{-15}$ and the maximum
  absolute discarded-weight error was $9.30 \times 10^{-16}$.
- Repeated the [16-site CUDA control](2026-12-31-ccs-embedding.md#reproduction)
  with width six and rank 1,008 against the saved full-circuit reference.
  The peak error over 30 steps remained $7.12 \times 10^{-4}$. Full-sector
  storage limits this result to small systems. Scalable long-time
  accuracy at $10^{-3}$ remains open.

## Stochastic echoes

The [diagonal estimator](../../api/optimizers/ccs_response.md#shared-history-otocs)
previously drew every Pauli label in a history batch at once. Each draw
now holds at most 1 MiB of labels. Long histories finish all their pairs
before the next history starts. Kets, contacts and samples have separate
memory costs.

For the eight-spin [ladder](../../../examples/ccs_echo_scaling.py) with
five cycles, circuit seed 13, sites 0 and 7, core width four and cut 12,
used 32 random histories in one requested batch, 1,024 pairs per history
and sampling seed 22. The previous 2 MiB draw became two 1 MiB draws.
All contacts, C2, C4 and diagonal samples matched exactly.
[Regression tests](../../../tests/test_ccs_scaling.py) also force a split
within one history and a partial final batch.

## Additional checks

- Replayed four self-consistent steps on six sites at bath and interface
  ranks one through three and twice that rank inside the core. For each of
  U1U1, U1, Z2 and Z2Z2, the final bond sizes, norm and particle numbers
  agreed with `e3d5f20a` in all three runs.
- Reran all 24 eight- and twelve-spin ladder cases on a clean copy of
  `e3d5f20a`. The Z and ZZ RMSE, maximum imaginary part and maximum error
  matched the [comparison](2026-12-31-ccs-embedding.md) data exactly.
  Timing was outside this check.
- Reused the [upstream audit](2026-12-31-ccs-embedding.md#reproduction)
  for the same environment and checked the installed signatures again.
  **Adopt** NumPy 2.5.2 and CuPy 14.1.1 `linalg.eigh` and NumPy
  `Generator.integers`. No dependency or dispatch changes.

## Validation

Applied the code and test changes to an isolated copy of `e3d5f20a`.
The focused run passed 886 tests with one skip for missing `pypdf`.
All nine Hubbard dynamics tests passed in a second environment with
`pypdf`, including the skipped case. The smoke suite passed 117 tests.
Ruff passed. These runs exclude the full nightly suite.

~~~bash
python -m pytest -q -o addopts='' -rs tests/test_ccs_*.py \
    tests/test_coherent_core.py tests/test_public_api.py tests/test_package_layout.py
python -m pytest -q -o addopts='' -rs tests/test_ccs_hubbard_dynamics.py
python -m pytest -q
python -m ruff check src tests examples/ccs_*.py
~~~
