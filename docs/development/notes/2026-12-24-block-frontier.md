# Disjoint block BP and Gram · 2026-12-24

[Block Gram](../../api/boundary/sweeps.md#disjoint-block-bp-and-gram)
reduced the absolute relative scalar error versus block BP on all 48
small positive grids tested at $K=16$. Both used the same blocked BP
point. Compared with Gram on the original graph it improved 41 of 48.
The latter comparison changes the BP problem as well as the basis.

## Implemented

Each disjoint patch contracts to one exact dense tensor. For a pair
of patches $A,B$, fuse their parallel edges $E_{AB}$ before running
D1BP. Local norm fusion precedes blocking for a PEPS ket.

$$
{\color{blue}d_{AB}}=\prod_{e\in E_{AB}}d_e,\qquad
{\color{purple}n_A}=\prod_{B\sim A}d_{AB},\qquad
{\color{green}r_{AB}}=d_{AB}-1 .
$$

The optional `max_block_entries` checks every dense block size $n_A$
before any contraction. Gram rotates all $r_{AB}$ residual directions
and preserves the BP column. Only the subsequent K-state sweep truncates
assignments. Use the [public tests](../../../tests/test_block_frontier.py)
for manual reconstruction, adaptive order, partial edge blocks, path
reuse, ket scaling, input preservation and budget failures.

## Fixed-order measurements

Mean absolute relative error, $\operatorname{mean}|Z_K/Z-1|$, with
exact greedy contraction of the original network as reference.

| Entries | Seeds | Original Gram | Block BP | Block Gram |
| --- | --- | ---: | ---: | ---: |
| Uniform | 0–11 | 6.28e−6 | 5.61e−5 | 1.13e−6 |
| Lognormal | 0–11 | 4.18e−5 | 6.21e−4 | 2.26e−5 |
| Uniform | 100–111 | 1.01e−5 | 6.53e−5 | 2.30e−6 |
| Lognormal | 100–111 | 1.19e−4 | 3.90e−4 | 2.98e−5 |

Replayed the [manual experiment](../../../history/2026-12-24-frontier-block-gram.md)
and added seeds 100–111. Use Quimb `TN2D_from_fill_fn(fill, 6, 6, 2)`,
open boundaries and NumPy float64. For each seed use a fresh
`rng = np.random.default_rng(seed)` with `rng.random(shape)` or
`rng.lognormal(size=shape)`. Keep the same nine row-major 2×2 patches
in each run. For the original graph, pass the block plan's `patches`
to the ordinary Gram constructor. Its BP and Gram estimates coincide
here because a binary edge leaves only one residual direction.

For the manual reference, contract each patch in row-major order with
`qtn.tensor_contract` and greedy planning, then call `fuse_multibonds()`
on the network of nine tensors. Use one singleton per coarse tensor.
Solve D1BP per graph with both tolerances $10^{-10}$, 1000 iterations
maximum and DIIS disabled. Freeze the converged messages across bases.
Use environment ranking, $\alpha=0.8$, reverse cap equal to $K$ and
window one. Check automatic blocking with both frozen and fresh BP.

All automatic results matched manual blocking at $K=16$ and $256$.
At $256$ no rows were pruned and the maximum relative error against
the exact original network was $5.11\times10^{-15}$. This comparison
measures accuracy at fixed K. Equal K allows different memory and
runtime costs. General live-leg rebasing, hypergraph BP and DEM decoder
performance remain unverified.

## PEPS squared norms

At $K=16$ block Gram improved on block BP for 22 of 24 kets. Two
signed cases favored block BP. These are mean absolute relative errors
against the inner product of the full, explicitly contracted ket.

| Ket entries | Block BP | Block Gram | Lower error with Gram |
| --- | ---: | ---: | ---: |
| Normal | 2.56e−2 | 4.06e−3 | 10/12 |
| Uniform | 3.64e−5 | 1.79e−8 | 12/12 |

Use `qtn.PEPS.rand(4, 4, bond_dim=2, phys_dim=2, dtype="float64", seed=seed)`
for seeds 100–111. For the uniform ensemble replace each tensor in
`ket.tensors` order with `rng.random(t.shape)` using a fresh NumPy
generator for that seed. Use `norm="2norm"`, four 2×2 blocks and the
same ranking and BP settings as above. All solves converged. A fresh
solve reproduced the frozen block Gram errors. Both block bases kept
every row at $K=256$ with maximum relative error below $2.7\times10^{-15}$.

## Dependency check

Primary CPU run on Python 3.12.16 with NumPy 2.5.5, Quimb 1.16.0,
Cotengra 0.8.4, Autoray 0.11.0 and Symmray 0.5.0. Inspected installed
contraction, multibond fusion, tree, NumPy einsum and D1BP signatures.

- **Adopt** public [Quimb](https://quimb.readthedocs.io/en/latest/changelog.html)
  contraction with explicit outputs and tensor preservation, then
  `fuse_multibonds_()`. Reuse the existing [Cotengra](https://cotengra.readthedocs.io/en/latest/)
  tree cache with the requested optimizer. Greedy tests need no
  Cotengrust, KaHyPar or CMA-ES. Checked the
  [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html).
- **Prototype** the opt-in block bases on the existing pairwise NumPy
  path. No compatibility shim or dependency change.
- **Defer** new [Autoray dispatch](https://github.com/jcmgray/autoray)
  and [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  on this path. Reviewed [Symmray source](https://github.com/jcmgray/symmray).
  Preserve the existing backend guards.
