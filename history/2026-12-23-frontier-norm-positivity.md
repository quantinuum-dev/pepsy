# 2026-12-23 — Positivity of BP + K norm boundaries

- Scope was to check whether the loss of positive semidefiniteness explains
  the PEPS norm errors in the [guided study](../docs/development/notes/2026-12-23-guided-frontier.md).
- Branch `develop` at `7a60908b` with the existing uncommitted example.
  Temporary diagnostics only. This handoff is unstaged. No commit or push.

The [norm builder](../examples/sparse_frontier/positive_bench.py) already
sums the physical index before fusing each ket and bra pair. For the
24 positive real 4×4 inputs, method B at K = 256 reproduced all previous
errors. Undo the BP basis on each cut before grouping all ket indices
against all bra indices. Exact boundaries were PSD within roundoff.
Every sample had at least one cut with a Hermiticity defect and negative
eigenvalues in the Hermitian part, both above relative tolerance 1e-10.

After eight sites, finish with the exact remaining network. Relative
RMSE in percent over seeds 0–11 for each family was

| Family | As pruned | Symmetrize and clip | Also restore BP vacuum overlap |
|---|---:|---:|---:|
| Uniform | 0.001827 | 0.002704 | 0.001866 |
| Lognormal | 0.12338 | 0.35445 | 0.14294 |

Clipping was a single dense diagnostic at the midpoint. It can increase
the overlap with a PSD suffix. No PSD-preserving sweep was tested.
Independent flat 4×4 grids with the same dimension 9, order and K gave
full-sweep errors of 0.000199% and 0.01842%. This controls cut size only.
Different entry statistics and correlations prevent causal attribution.
