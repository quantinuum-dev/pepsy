# 2026-12-23 — Which BP loop contributions does K-state pruning lose?

- Scope was to explain the [PEPS norm gap](../docs/development/notes/2026-12-23-guided-frontier.md)
  after the [positivity diagnostic](2026-12-23-frontier-norm-positivity.md).
- Branch `develop` at `7a60908b` with the uncommitted example.
  Temporary probes only. No source edits, staging, commits or push.

## Frozen selection

On the original real positive 4×4 PEPS norms, replay the actual forward
masks of [method B](../examples/sparse_frontier/guided.py) at $K=256$.
Tag each nonzero BP digit by a formal variable once when opening its
bond. Carry coefficients through degree eight by dense contraction with
and without those masks. The unmasked sums through four and eight agreed
with [direct enumeration](../examples/sparse_frontier/complex_bench.py)
within $10^{-10}$ of the exact scalar. This separates raw contributions
by degree before Quimb's multi-excitation resummation.

For uniform seeds 0–11 the RMS of the missing degree-four contribution
was 0.002614% of the exact norm. Restoring that signed difference alone
reduced relative RMSE from 0.002788% to 0.001083%. Restoring all missing
terms through degree eight gave 0.00003672%. These retrospective corrections
use exact information. For lognormal samples, degrees six and seven
contributed larger RMS deficits than degree four.

At the busiest cuts four plaquettes each expose two excited edges.
Their complete supports require $1+4(9-1)^2=257$ labels with vacuum.
The original K = 256 selection retained 174 of those 256 excited labels
on average on uniform inputs. Even K = 257 achieved only 0.002739%.
On the saved 6×6 flat order, all crossing plaquette supports fit in 25
labels. Other excitations compete for the same budget.

## Basis controls

Using the [dual frames](../examples/sparse_frontier/bp_basis.py), keep
digit zero fixed. For the two incident site tensors divided by their
vacuum elements, unfold the eight excited rows at that bond into $A,B$.
Use a common orthogonal eigenbasis of

$$
{\color{blue}G_e}=A A^\top+B B^\top,\qquad
{\color{purple}F'_i}=F_i\,\mathrm{diag}(1,U_e),\quad i\in e .
$$

Compute all rotations from the original tensors before either sweep.
Duality and exact norm agreement held within $10^{-12}$. Untruncated
degree coefficients through eight were unchanged to that tolerance.
The two largest diagonal entries of $G_e$ accounted for 31.6% of its
trace on average for uniform inputs, rising to 57.7% after rotation.

Relative RMSE (%) on the original seeds, fixed order and exponent 0.8.
Only the exact-suffix control expands the reverse budget to full capacity.
The parity control replaces each exchanged pair of BP digits by its
normalized sum and difference.

| Method | Uniform | Lognormal |
|---|---:|---:|
| Original B | 0.002788 | 0.16878 |
| Exact suffix, original basis | 0.000767 | 0.06869 |
| Parity basis | 0.000802 | 0.06400 |
| Local Gram basis | 0.00006888 | 0.03324 |
| BP loops 8, Quimb 1.16 | 0.00004714 | 0.13605 |

Both parity and Gram rotations kept the relative Hermiticity defect below
$10^{-10}$ on every tested cut. Every sample still had a negative
eigenvalue in the Hermitian part at some cut. The Gram choice improved
all 24 original inputs. It reduced the missing uniform degree-four
contribution to 0.00003512% RMS.

On fresh seeds 100–111 the Gram rotation improved 23 of 24 inputs.
Uniform RMSE changed from 0.004408% to 0.00006831% (loops 0.00003675%).
Lognormal RMSE changed from 0.2060% to 0.05274% (loops 0.07648%).
The rotation is experimental. No timing, complex-state or scaling claims.
