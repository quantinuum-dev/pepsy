# From K-state Frontier to a sparse MPS

[Pepsy's K-state Frontier](../../docs/api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
retains up to $K$ complete assignments. This **experimental example** keeps
up to $K-1$ reusable interval patterns plus the BP vacuum. Several disjoint
patterns can appear in one assignment. Shared tails need only one bond state.

| Boundary with $m$ legs of dimension $D$ | Stored entries |
| --- | ---: |
| Dense tensor | $O(D^m)$ |
| Dense MPS | $O(mD\chi^2)$ |
| K-state Frontier | $O(mK)$ |
| Sparse MPS transitions | $O(m\chi b)$ |

Here $\chi$ bounds the number of states at one bond. Each incoming state
has at most $b$ nonzero transitions across **all** emitted symbols and
outgoing states. In practice the branching is uneven. The exact transition
count is $\sum_i \operatorname{nnz}(A_i)$. The table excludes search,
string keys and temporary contraction workspace.

$$
{\color{purple}\widetilde T}(r_1,\ldots,r_m)
=\sum_{a_1,\ldots,a_{m-1}}\prod_{i=1}^m
{\color{green}A_i}(a_{i-1},{\color{blue}r_i},a_i),
\qquad a_0=a_m=0.
$$

State zero is idle. For example, paths `1100` and `0011` of weights
$u$ and $v$ can also generate `1111` with weight $uv$. A stored connected
coefficient $c$ for `1111` changes that value to $uv+c$. This is why $K$
can be much smaller than the number of represented assignments.
After the [BP basis change](bp_basis.py) coefficients can be signed.
The truncated result has no lower-bound guarantee.

## One K-state update with Quimb

Run `python examples/sparse_frontier/hyperindex.py` to keep a shared state
index open, generate $K D$ branches and merge equal outputs before pruning.
The [order comparison](../../docs/development/notes/2026-12-24-frontier-hyperindices.md)
shows when contracting repeated slices before gathering can reduce the work.

## Environment-aware BP + K

Use [`PatchContract`](../../docs/api/boundary/sweeps.md#bp-guided-frontier-experimental)
for the package implementation. Start with a fixed schedule to compare
`"bp"`, `"parity"` and `"gram"` on the same real PEPS ket.

```python
from pepsy.boundary import PatchContract

patches = [(tid,) for tid in ket.tensor_map]
for basis in ("bp", "parity", "gram"):
    options = dict(basis=basis, norm="2norm", max_states=256)
    plan = PatchContract(patches, boundary="frontier", frontier_options=options)
    z2, report = plan.contract(ket, return_report=True)
    print(basis, z2, report.frontier_reverse_branches)
```

Run the [PEPS norm comparison](patch_norm.py) from the repository root.
It compares all three bases and order-eight loop series to the full
state norm using common D1BP messages. Add `--start 100` for the held-out
seeds or `--window 3` for adaptive order.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/sparse_frontier/patch_norm.py
```

For a closed scalar network, including an already fused norm, use
`norm="1norm"`. See the [measurements](../../docs/development/notes/2026-12-23-patch-bp-frontier.md).

### Evenbly benchmark

Compare Gram pruning with BP, loop series, seven-cut PNE and slab SVD
on the same $5\times4$ network. The [benchmark driver](evenbly.py)
reports absolute relative errors as fractions. Use `--spectrum` to
inspect the mean cumulative weight of the local Gram directions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/sparse_frontier/evenbly.py --family ising --budgets 256 1536 --spectrum
```

See [results, timing and reproduction limits](../../docs/development/notes/2026-12-23-frontier-evenbly.md)
for the Ising, AKLT, signed random and PEPS norm runs.

For positive single-layer grids run `python examples/sparse_frontier/positive6.py`.
The [6×6 comparison](../../docs/development/notes/2026-12-23-positive6-pne.md)
uses three single-bond PNE layouts, a sliding row expansion, BP,
degree-eight loops, raw top-K and environment-guided BP and Gram sweeps.

### Packed-label reference

The [guided sweep](guided.py) retains complete BP-basis assignments, including
the zero assignment. A reverse sweep estimates the **joint** contribution of
the remaining network. Run from `examples/sparse_frontier` on a closed,
pairwise grid with one positive NumPy tensor per site and uniform bond size.

```python
from bp_basis import solve
from grid_cases import networks, order_for
from guided import guided_strings
from k_chi import bp_strings
from sparse_paths import SparsePathPlan

t = next(networks())
plan = SparsePathPlan(t, k=256, order=order_for(6), axis="spatial")
messages = solve(t).messages
a, _ = bp_strings(t, plan, messages)
b, _ = guided_strings(t, plan, messages)
c, _ = guided_strings(t, plan, messages, window=3, ranking="magnitude")
d, trace = guided_strings(t, plan, messages, window=3)
print(a, b, c, d, t.contract(all, optimize="greedy"))
print([row[0].tid for row in trace])
```

After summing coincident labels, rank the nonzero assignments by

$$
S_s = |{\color{blue}L_s}|\,|{\color{green}\widehat R_s}|^\alpha,
\qquad 0\leq\alpha\leq1.
$$

The sweep carries the signed or complex prefix $L_s$. The estimated
suffix $\widehat R_s$ affects selection only. Set `alpha=0` for magnitude
ranking. The default is 0.8. Each reverse table keeps `env_k` assignments
(default $K$) by magnitude. Missing entries have zero score for an exact
suffix. After any reverse truncation, use the smallest retained magnitude
for missing entries to avoid treating an unseen continuation as impossible.

With `window=1` the plan fixes the site order. Larger windows also try
adjacent sites among the next pending tensors. Each trial must preserve a
completion within the original peak cut width. The first trial in each
returned row won the comparison. Its `loss` is the estimated fraction of
absolute contribution discarded on that cut. See the
[objective and measured trade-offs](../../docs/development/notes/2026-12-23-guided-frontier.md).

Reverse tables store $O(N K_{\rm env})$ packed labels and weights for $N$
sites. Labels must fit signed 64-bit integers. A trial opening $b$ legs
can generate $K D^b$ branches. The sparse MPS options `chi`, `b`, `beam`
and Gram refitting do not apply to complete assignments. Complex inputs
require converged BP with nondegenerate message pairs and nonzero vacuum
coefficients. Cancellation can make the local loss a poor predictor of
the final scalar error.

Run the [four-way benchmark](guided_bench.py) in a fresh process from the
repository root. Append `--quick` for a single 3×3 check.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/sparse_frontier/guided_bench.py --output /tmp/guided.csv
```

## Independent budgets

After top-K selection, set `chi` to cap the states on **each retained bond**.
The default `chi=None` preserves the original algorithm. A shared suffix is
one state. With `b=None`, an SVD-free pass ranks these states using absolute transition
weights and keeps idle plus at most $\chi-1$ suffixes. A discarded suffix
removes every pattern using it. This can leave fewer than K patterns.

For example, pass `k=256, chi=32, beam=4096` to `SparsePathPlan`.
`chi_cuts` counts bonds pruned at a step and `chi_dropped` counts the
patterns removed by this second pass. Neither budget caps temporary arrays.
See the [budget study](../../docs/development/notes/2026-12-22-frontier-budgets.md)
for the capacity bound, all 48 settings and baseline comparisons.

### Branching states

Set `b` to a positive integer to enable [prefix and suffix sharing](branching.py).
It caps the outgoing transitions per row across all symbols and destinations.
The idle self-loop counts as one transition. With `b=1` only the vacuum survives.

```text
                 weighted edge
                      ↓
   10 ───────┬── 0, +0.25 ────── 01      10001
             └── 1, −0.30 ──┐            10111
   11 ────────── 1, +0.40 ──┴─── 11      11111
  prefix                        suffix
```

Each pattern has exactly one weighted edge. The other transitions carry
unit weight. Here the first two paths share the prefix `10`. The last two
share the suffix `11`. No path produces `11011` from these patterns alone.

By default the compiler visits patterns in descending absolute weight and
prefers a weighted edge near the middle. It tries other positions before
discarding a pattern. This replaces the absolute-mass state pruning pass.
`chi_dropped` counts patterns that cannot fit the bond caps alone.
`branch_dropped` counts additional rejections when enforcing the row cap.
`max_outgoing` includes idle. `branching_rows` counts nonidle rows with
multiple outgoing transitions. Incremental updates extend through pending
branches before joining the remaining deterministic suffixes.

See the [branching comparison](../../docs/development/notes/2026-12-22-frontier-branching.md)
for matched results, including cases where larger b increased error.

### Gram ranking and weight redistribution

Enable the two experiments independently with a positive `b`.

```python
plan = SparsePathPlan(tn, k=256, candidate_k=512, chi=16, b=16, beam=4096,
                      ranking="gram", refit=True, order=order, max_window=7)
z, trace = plan.contract(tn, incremental=True, return_report=True)
```

1. Collect up to `candidate_k` patterns by magnitude, counting the vacuum.
   The default is `k`. A larger pool lets the ranking change the top K.
2. `ranking="gram"` scores the cost of deleting one weighted transition
   from the candidate MPS $U$. Keep the vacuum and the top $K-1$ patterns,
   then enforce $\chi$ and $b$ in that order of priority.
3. `refit=True` adjusts one surviving weight at a time in the packed MPS $X$.
   The vacuum, unit edges and graph stay fixed.

$$
{\color{purple}w_q}\gets{\color{purple}w_q}
+\frac{\langle{\color{green}F_q},{\color{blue}U}-X\rangle}
{\langle{\color{green}F_q},{\color{green}F_q}\rangle},
\qquad {\color{green}F_q}=\partial X/\partial w_q.
$$

The [Gram contractions](gram.py) use dense virtual environments and sparse
cores. They require no SVD or full physical boundary. `pool_dropped` counts
rejections between the pool and K. With refitting enabled, `error2_before`
and `error2_after` measure $\|U-X\|_F^2$ in the normalized BP basis.
`refit_updates` counts changed weights.

**Keep the default magnitude ranking and refitting off for now.** In the
[paired study](../../docs/development/notes/2026-12-22-frontier-gram.md),
the combined method reduced local error and increased final $Z$ RMSE
in all six settings.

## Quick start

Use an installed Pepsy checkout. Run this snippet from `examples/sparse_frontier`.
Inputs must be closed 2D or 3D grids with one positive real or complex
NumPy tensor per site, pairwise edges and a common bond dimension.
Gram ranking and refitting currently support real tensors only.

```python
import numpy as np
import quimb.tensor as qtn
from sparse_paths import SparsePathPlan

tn = qtn.TN3D_from_fill_fn(np.random.default_rng(900).random, 4, 4, 4, 2)
order = tuple(next(iter(tn.tag_map[tn.site_tag(*p)]))
              for p in sorted(tn.gen_site_coos()))
plan = SparsePathPlan(tn, k=256, chi=16, b=16, beam=4096, order=order, max_window=7)
z, report = plan.contract(tn, incremental=True, return_report=True)
print(z, sum(s.projected for s in report), sum(s.unresolved for s in report))
```

Omit `incremental=True` for full projection. Omitting `order` requests
Pepsy's Cotengra search. The chosen order must fit `max_window` (default 4).
`beam` bounds the number of unfinished prefixes, defaulting to `candidate_k`.
Increase it if any step reports `unresolved=True`.

From the repository root, run the tests and optional benchmarks separately.
The scripts write local CSVs under `examples/sparse_frontier/results/`.
The 5³ reference alone stores several arrays of length $2^{24}$.

```bash
python -m pytest -q -o addopts='' examples/sparse_frontier
python examples/sparse_frontier/incremental_check.py
python examples/sparse_frontier/matched_3d.py
python examples/sparse_frontier/cube_5.py
python examples/sparse_frontier/k_chi.py
python examples/sparse_frontier/k_chi_report.py
python examples/sparse_frontier/branching_bench.py
python examples/sparse_frontier/k_chi_report.py --branching
python examples/sparse_frontier/gram_bench.py
python examples/sparse_frontier/gram_diagnostic.py
```

The budget, branching and Gram studies each write raw and summary CSVs.
The dense 6×6 diagnostic writes `gram_cuts.csv` separately.
The report commands generate `k_chi.html` and `branching.html` in the
local results directory. Open either file in a browser to switch metrics.

## Positive grids and PEPS norms

Compare BP, edge-loop corrections, complete K-state assignments, sparse
MPS and dense MPS against exact contraction on 6×6 flat grids and 4×4
PEPS norms. Both inputs have bond dimension 3 before doubling. Source
entries are uniform or lognormal. See the [results and timing protocol](../../docs/development/notes/2026-12-22-frontier-positive.md).

Run the [driver](positive_bench.py) in a fresh process from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    python examples/sparse_frontier/positive_bench.py
```

Open `examples/sparse_frontier/results/positive.html` to switch the grid,
distribution and error metric. The raw samples, summaries and preparation
times are in `positive.csv`, `positive_summary.csv` and `positive_setup.csv`.

## Complex grids and PEPS norms

The [complex comparison](../../docs/development/notes/2026-12-22-frontier-complex.md)
uses centered complex Gaussian entries and a control with uniform real
and imaginary parts in $(0,1)$ before rescaling. For the PEPS norm, the
bra is conjugated before fusion.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    python examples/sparse_frontier/complex_bench.py
```

Open `examples/sparse_frontier/results/complex.html`. The CSVs retain
both quadratures, BP convergence attempts, preparation times and summaries.
The [driver](complex_bench.py) explicitly sums loop configurations through
eight edges. It reports BP and loops only for converged solves.

For the centered flat ensemble, bypass BP with
`plan.contract(tn, basis="original", pivot=True)`. The [sparse sweep](sparse_paths.py)
selects a reference assignment from the current boundary and temporarily
swaps its digits with zero before full projection. This helps numerical
stability at full capacity. Strong cancellation can still make truncated
answers inaccurate. Pivoting requires `incremental=False`.

## Measured results

The following 2026-12-22 measurements used the original experiment on
Pepsy base `991beb6b` with the local Frontier additions. Timings vary by
machine and version. [Matched benchmarks](matched_3d.py) and the
[5³ calculation](cube_5.py) regenerate the comparisons.

**Local projection helps on long cuts when few retained paths cross the edit.**
It reproduced the full sparse sweep at $K=256$ on every benchmark here.
The 3D Ising results favor sparse Frontier over the two BP loop cutoffs in
accuracy. A conventional boundary MPS achieved smaller errors in less time.

## What stays unchanged?

```text
                next site
                     ↓
left segment ─── [ active cores ] ─── right segment
               ↗                 ↘
       weighted prefixes      fixed suffixes
```

1. Fuse the affected sparse cores and absorb the site in the BP basis.
   Extend the edited interval until each zero-symbol environment returns
   to the idle state at its outer interface. Even a tiny nonzero component
   can force a longer scan.
2. Recompute connected coefficients inside the interval. Paths crossing
   the left interface enter with their old weights. Each pending state on
   the right emits one known suffix. Include paths crossing both interfaces.
3. Compete for the same $K-1$ slots globally, reserving one for the vacuum.
   Exterior patterns can still be evicted. Reuse a CSR matrix only if the
   full transition signature, including weights, matches the previous step.

$$
{\color{purple}\mathcal P_{t+1}} =
\operatorname{Top}_{K-1}^{|\cdot|}
\left({\color{blue}z_0\mathcal P_{\rm exterior}}
\cup {\color{green}\mathcal C_{\rm active+crossing}}\right)/z_0 .
$$

Here $z_0$ is the new vacuum scale. Rank **before** dividing. In the
$5^3$ run two raw scores one floating-point step apart became equal after
normalization. The [regression tests](test_path_segments.py) cover this
case, path crossings, cache invalidation and exterior eviction.

The sparse sweep uses no SVD and allocates no full cut tensor. It still
scans the saved paths and core signatures. A local window of $q$ legs
can cost exponentially in $q$. Pending prefixes can also join many tails.
There is no general $O(NK)$ guarantee.

## Sweep time at K = 256

| Network | Full ms | Local ms | Projected / full cores | CSR hits |
|---|---:|---:|---:|---:|
| Random 24×24, D = 3 | 1551 | 744 | 3539 / 13340 | 9009 |
| Random 4³, D = 2 | 185 | 184 | 850 / 1008 | 101 |
| Ising 4³ | 189 | 203 | 1005 / 1008 | 150 |
| Ising 5³ | 588 | 581 | 2622 / 3100 | 581 |

On 24×24 the median sweep ran **2.08× faster**. Including BP, median time
fell from 1.93 s to 1.11 s. On the 5³ cube, 85% of the cores still needed
projection. Most of the time savings disappeared. CSR hits count exact
transition signatures found in the previous step, including equal cores
in different positions.

The [24×24 check](incremental_check.py) uses three positive random $D=3$
networks, a [saved Cotengra order](orders.json) and identical
BP messages for both sweeps. Timing excludes BP in this table. The 24×24
comparison checks implementation agreement, with no exact reference.
The [enumeration replay](dense_reference.py) covers 108 smaller
networks and 336 comparisons. The largest difference divided by the exact
scalar was $1.12\times10^{-14}$ or less.

## Partition functions

Each entry gives **relative error in percent / median milliseconds**.
For random tensors the error is $\sqrt{\operatorname{mean}[(\hat Z/Z-1)^2]}$,
reported as a percent over five independent uniform samples (seeds 900–904).
For Ising it is the absolute relative error of one fixed zero-field
ferromagnet. Three repetitions measure timing only.

### Ising, open boundary, D = 2

| Method | 8×8, β = 0.44 | 4³, β = 0.22 | 5³, β = 0.22 |
|---|---:|---:|---:|
| BP | 86.6 / 12 | 27.3 / 18.2 | 52.1 / 38.2 |
| BP + loops 4 | 67.8 / 45.4 | 17.3 / 122 | 41.6 / 285 |
| BP + loops 6 | 61.8 / 123 | 16.2 / 947 | 34.4 / 2384 |
| Sparse K = 64 | 0.475 / 73.8 | 13.4 / 130 | 43 / 306 |
| Sparse K = 256 | <1e-10 / 86.8 | 1.2 / 218 | 6.82 / 613 |
| Sparse K = 1024 | <1e-10 / 94.3 | 0.292 / 607 | 2.53 / 5677 |
| MPS χ = 8 | 3.68e-8 / 4.8 | 0.0985 / 16.2 | 0.858 / 51.1 |
| MPS χ = 16 | <1e-10 / 4.9 | 9.38e-5 / 33.9 | 0.016 / 144 |
| MPS χ = 32 | <1e-10 / 4.9 | 1.46e-6 / 107 | 0.00069 / 612 |
| Exact reference | 0 / 6.4 | 0 / 149 | 0 / 3717 |

On the 5³ cube, MPS χ = 32 and sparse K = 256 both took about 0.61 s.
Frontier's relative error was about 9,900 times that of MPS.
Sparse K = 256 reduced the
error of degree-6 loops by a factor of five and ran 3.9 times faster.

### Independent positive random tensors

| Method | 8×8, D = 2 | 4³, D = 2 | 3³, D = 3 |
|---|---:|---:|---:|
| BP | 0.314 / 45.7 | 0.272 / 72.6 | 0.0154 / 21.6 |
| BP + loops 4 | 0.0515 / 77.4 | 0.00859 / 176 | 0.000381 / 51.1 |
| BP + loops 6 | 0.0226 / 153 | 0.00738 / 989 | 0.000463 / 248 |
| Sparse K = 64 | 0.0014 / 98.8 | 0.0444 / 179 | 0.0161 / 55.8 |
| Sparse K = 256 | 2.28e-7 / 117 | 0.00951 / 256 | 0.00906 / 86.1 |
| Sparse K = 1024 | <1e-10 / 127 | 0.00104 / 613 | 0.00105 / 192 |
| MPS χ = 8 | 1.42e-8 / 4.8 | 0.00886 / 16 | 0.0108 / 7.1 |
| MPS χ = 16 | <1e-10 / 4.9 | 0.000239 / 34 | 0.000541 / 17.4 |
| MPS χ = 32 | <1e-10 / 4.9 | 9.75e-6 / 110 | 2.91e-5 / 59.5 |
| Exact reference | 0 / 6.2 | 0 / 150 | 0 / 14.3 |

On the 3³ random tensors, even K = 1024 had higher error than degree-4
loops. Raising the loop cutoff to six also increased the error slightly.

### How the timings were matched

- Both boundary algorithms follow the same layer order, cut ordering and
  local leg routing. The [dense MPS](matched_mps.py) uses the original
  positive basis, QR center moves and local SVD. The [sparse sweep](sparse_paths.py)
  uses BP and [local projection](path_segments.py). $K$ counts patterns and
  $\chi$ caps each bond. Compare accuracy at a given time.
- Both BP methods include the same D1BP solve (tolerance $10^{-10}$).
  Pepsy's `loop_series_expand` includes its default multi-excitation
  correction. Degrees 4 and 6 bound the number of excited edges. No terms
  were skipped. CPU times use one BLAS thread and warm geometry. Order
  planning and first loop calls are recorded separately in the raw files.
- The exact reference is a Pepsy singleton patch sweep except for $5^3$.
  The [exact spin transfer](cube_5.py) stores one representative per pair
  of globally reversed layer configurations. It sums over both orientations
  of each layer using $2^{24}$ stored weights. It agreed with exact tensor
  contraction on cubes of side 2–4 within $4\times10^{-14}$ at $\beta=0.22$.
  The $5^3$ reference time is a single measurement.
- Two 3³ random cases (seeds 900 and 901, $K=64$) had a prefix bound
  that could still affect selection. Widening the beam from 64 to 512
  cleared both flags and changed each scalar by less than $10^{-11}$
  in relative terms. This diagnostic concerns selection at the current step.
  It gives no error bound on $Z$.
- These samples test a one-dimensional MPS on an open grid. They do not
  establish asymptotic scaling, the best 3D contraction order, or which
  higher-order loops were recovered.

## Next experiment

Measure candidate orders by the number of live paths crossing each edit
as well as cut width. A 3D layer has two spatial directions. A single
chain can place neighboring sites far apart, making a local edit span
many cores. Compare different chain layouts at fixed time on the same
networks before increasing K.
