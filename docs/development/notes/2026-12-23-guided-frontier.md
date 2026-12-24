# Environment-aware BP + K · 2026-12-23

**Start with environment ranking in the original order when K is fixed.**
At $K=256$ it reduced absolute error on 50 of 53 random inputs and
reduced relative RMSE in all six families. Adaptive ordering improved
the RMSE further on both PEPS norm ensembles and the random cube, at
additional cost. This is an [example](../../../examples/sparse_frontier/README.md#environment-aware-bp--k)
for closed NumPy grids. Pepsy's public Frontier defaults are unchanged.

## What each trial measures

[Leverrier and Urbanke, §3.3](https://arxiv.org/pdf/2606.20513v1#page=5)
use a suffix score in decoding. Here the target is a scalar partition
function. The [implementation](../../../examples/sparse_frontier/guided.py)
keeps a second, magnitude-pruned table for each cut in reverse order.
Dual BP frames give a bilinear pairing, including for complex arrays.
Each forward step sums signed contributions with identical labels
before protecting the vacuum and ranking the remaining rows.

$$
{\color{blue}Z}=\sum_s L_s R_s,\qquad
{\color{green}S_s}=|L_s|\,|\widehat R_s|^{\alpha},\qquad
{\color{purple}\epsilon_v}=
\frac{\sum_{s\ {\rm dropped}} |L_s\widehat R_s|}
     {\sum_s |L_s\widehat R_s|}.
$$

Here $L_s$ is the merged prefix after absorbing candidate site $v$,
and $\widehat R_s$ estimates the remaining contraction for the same
boundary assignment. Only the unscored coefficients continue. Reverse
normalizations cancel. Missing labels get the minimum retained magnitude
after reverse truncation. With an exact suffix they have weight zero.
The loss is local and unsigned. Cancellations and missing states prevent
a relative error guarantee for $Z$.

| Variant | Order | Ranking |
|---|---|---|
| A | Fixed | Magnitude, original [BP + K](../../../examples/sparse_frontier/k_chi.py) |
| B | Fixed | Environment, $\alpha=0.8$ |
| C | Adaptive | Magnitude, use the environment for ordering only |
| D | Adaptive | Environment, $\alpha=0.8$ |

C and D start at the first site. At each step, try the next site and
adjacent alternatives among the first three pending sites. Moving a
site forward must leave the remaining order feasible at the original
peak cut width. Reuse the untouched reverse suffix and absorb the
remaining window sites in reverse order. Choose the lowest

$$
{\color{purple}J_v}=\epsilon_v+
10^{-7}\frac{{\color{blue}n_v}}{\max_u n_u},
\qquad n_v = k_{\rm in}D^{b_v}.
$$

Here $b_v$ counts newly opened legs. The penalty uses forward branch
count as a work estimate. All trial and reverse work is included in
measured time. Ties favor the original pending order. C and D optimize
for their own retained sets, so their orders can differ.

## Paired results

Each cell gives **relative RMSE in percent / median milliseconds**.
The column for loops uses degree 8 in 2D and degree 6 in 3D. All
methods include the same D1BP solve. B, C and D use $K_{\rm env}=K$.
Storing the reverse tables costs $O(N K_{\rm env})$ keys and weights.
Equal K does not imply equal memory or time.

### K = 64

| Input | A | B | C | D |
|---|---:|---:|---:|---:|
| 6×6 uniform | 0.01288 / 55.8 | 0.0001387 / 66.4 | 0.01533 / 78 | 0.001183 / 78.3 |
| 6×6 lognormal | 0.5049 / 75.6 | 0.06573 / 85.9 | 0.5607 / 94.3 | 0.0747 / 94.2 |
| 4×4 norm, uniform | 0.08071 / 22.8 | 0.03879 / 29.4 | 0.08182 / 50.6 | 0.03623 / 47.9 |
| 4×4 norm, lognormal | 1.752 / 36.7 | 1.33 / 44.5 | 1.757 / 61.5 | 1.215 / 60.2 |
| 3³ uniform | 0.01531 / 49 | 0.005344 / 57.5 | 0.01516 / 90.7 | 0.002818 / 89.4 |
| 4³ Ising | 18.93 / 43.9 | 7.194 / 71.1 | 19.29 / 126 | 7.229 / 120 |

### K = 256

| Input | A | B | C | D |
|---|---:|---:|---:|---:|
| 6×6 uniform | 0.000419 / 58.6 | 0.000004455 / 72.8 | 0.000419 / 83.4 | 0.000004455 / 84.9 |
| 6×6 lognormal | 0.04906 / 79.1 | 0.004767 / 89.5 | 0.04931 / 98.9 | 0.003646 / 99.8 |
| 4×4 norm, uniform | 0.0335 / 32 | 0.002788 / 49.2 | 0.03281 / 100 | 0.002111 / 106 |
| 4×4 norm, lognormal | 1.017 / 47.2 | 0.1688 / 63.6 | 0.8997 / 116 | 0.1068 / 128 |
| 3³ uniform | 0.01487 / 55.2 | 0.0003159 / 69.8 | 0.0114 / 143 | 0.000288 / 140 |
| 4³ Ising | 5.129 / 51.2 | 3.305 / 97.2 | 4.978 / 188 | 3.349 / 200 |

### Controls

| Input | BP | Loops | A 128 | A 512 | A 1024 |
|---|---:|---:|---:|---:|---:|
| 6×6 uniform | 0.1296 / 51.9 | 0.0001845 / 630 | 0.002363 / 56.6 | 0.00005055 / 60.4 | 0.000002512 / 63.9 |
| 6×6 lognormal | 3.575 / 72.1 | 0.114 / 576 | 0.1622 / 76.3 | 0.01651 / 79.6 | 0.00195 / 82.4 |
| 4×4 norm, uniform | 0.08132 / 17.7 | 0.00004714 / 158 | 0.05884 / 26.2 | 0.01566 / 44.5 | 0.003626 / 63.3 |
| 4×4 norm, lognormal | 3.382 / 31.1 | 0.1361 / 178 | 1.353 / 40.5 | 0.643 / 59.4 | 0.28 / 81.5 |
| 3³ uniform | 0.01538 / 45.6 | 0.0004729 / 579 | 0.01537 / 50.9 | 0.009723 / 62.9 | 0.003456 / 71.6 |
| 4³ Ising | 27.28 / 37.3 | 6.13 / 2320 | 13.64 / 47.8 | 2.773 / 58.3 | 2.212 / 75.5 |

The larger forward budgets matter. A at 1024 beat B at 256 on both
6×6 grids and the Ising cube in accuracy and median time. B at 256
outperformed A at 1024 on both norm ensembles and the random cube.
The order search selected the original order for all 12 uniform 6×6
grids at 256. On the same grids at 64, D increased RMSE relative to B.
Loop corrections remained more accurate on the uniform PEPS norms.

## Protocol and checks

- [Reproduction command](../../../examples/sparse_frontier/README.md#environment-aware-bp--k)
  and [driver](../../../examples/sparse_frontier/guided_bench.py).
  The 728 evaluations cover 56 runs of 13 settings, including additional
  A controls at 128, 512 and 1024. Warm CPU, one BLAS thread, one timed
  pass per input and setting, shuffled A–D jobs. Times exclude topology
  planning, loop enumeration, warmup and exact references. A second
  run reproduced all 728 relative errors and trial counts. The tables
  show the final run. Timings vary with host load.
- Open grids. The [positive study](2026-12-22-frontier-positive.md)
  defines the uniform and lognormal samples (seeds 0–11). Flat 6×6
  uses $D=3$ and the saved Cotengra order. The 4×4 PEPS norms fuse
  $D=3$ ket and bra legs into $D=9$ and use row order. Cubes use
  layer order. Random 3³ tensors use $D=3$, uniform seeds 900–904.
  The 4³ ferromagnetic Ising model uses $D=2$, zero field, unit coupling
  and $\beta=0.22$. Three repetitions time one fixed input.
- Exact references use untruncated patch sweeps. The 4³ Ising result
  $8.047060539498978\times10^{20}$ also matched a direct greedy
  contraction to relative error below $10^{-14}$. [Tests](../../../examples/sparse_frontier/test_guided.py)
  compare each trial with independent dense suffix contractions,
  check complex phases, $K=1$, replay, full capacity and network scale.
- A separate temporary pilot contracted greedy binary trees with exact
  leaves and magnitude pruning at each internal node. Unpruned results
  agreed on five 3×3 grids. At 256 the uniform 6×6 and random cube
  errors were 0.0232% and 0.0194%, respectively. Both exceeded A.
  One greedy tree per geometry gives limited evidence. No binary-tree
  interface was added.

## Dependency audit

**Adopt** the existing BP frames, order plans and signed merge.
**Prototype** guided selection in the example only. **Defer** backend
extensions and general tree scheduling. No installed libraries changed.

Benchmarks used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Quimb 1.16.0,
Autoray 0.11.0, Cotengra 0.8.4 and Symmray 0.5.0. Cotengrust was absent.
Checked NumPy dispatch, D1BP, Quimb contraction and tree signatures,
Cotengra tree paths and vector reduction. The legacy check used Quimb
1.15.0, Autoray 0.8.4 and Cotengra 0.8.5.dev2. With that combination
eager BP can cache NumPy before lazy vector reduction. The standalone
driver reuses the positive benchmark's lazy warmup in a fresh process.

**Loop comparison.** Quimb 1.16 includes the tensor count in the
multi-excitation suppression exponent. With the same 12 sets of degree-8
weights on uniform 6×6 grids, using a unit divisor reproduced the
[earlier](2026-12-22-frontier-positive.md) 0.00126037% error. The installed
default divisor of 36 gave 0.00018451%. All reported comparisons here
use the installed default.

Checked the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray repository](https://github.com/jcmgray/autoray),
[Cotengra docs](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray).
