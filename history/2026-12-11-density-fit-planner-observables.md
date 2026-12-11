# 2026-12-11 — DensityFit planner and MPO expectations

- Scope — Use the full cached parallel trial budget and keep weighted external MPO targets layered.
- Branch and baseline — `develop` at `bbf5d7b`.
- Commit status — Working tree.

DensityFit uses the Pepsy builder with `parallel=True`, 256 trials, and
`max_time=None`. The `parallel-256` cache separates these plans from the
earlier search policy. The optimizer also reaches dense direct reference
compression and the reference norm. [Planner note](../docs/development/notes/2026-12-09-density-fit-planner.md#full-budget-parallel-search-on-2026-12-11)

With an evolution MPO, weighted observables contract the original MPS,
evolution and observable MPOs, and bra layers in one network. A capped
global reference changes the global overlap target, while the implicit
weighted expectation still comes from the layered MPO action. Explicit
observable references retain their value. [Loss definition](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)

A dense four-site check verified the weighted sum and the five target
layers and three fitted layers passed to `contract(all, optimize=...)`.
The uncached search completed 256 trials, and a new fitter in cache-only
mode reproduced the results with either global target.

The reference and target selection passed 42 tests. The default planner
and dense weighted-loss tests passed. The MPS compression and
normalization selection passed 165 cases. The long-range one-site DMRG
rank assertion and the nonunitary MPO timing assertion failed on both
the working tree and the baseline. Ruff and the Git whitespace check passed.

## Torch L-BFGS and patch width

A CPU check of Torch L-BFGS matched dense MPO-evolution losses in both
complex precisions with exact and capped global references. On an
eight-site Ising step fitted to bond two, the weighted loss fell from
0.03692219 to 0.03529902 and agreed with SciPy L-BFGS-B. The tuned run
used `lr=1`, strong-Wolfe line search, `max_iter=6`, and 12 outer steps.

On an RTX A5000, a separate eight-site Ising check used four three-site
patches and global, patch, and external weights of 1, 4, and 3. Native
Torch reduced the weighted loss from 0.05563708 to 0.05196618. CuPy with
Torch autodiff and a bond-four global reference reduced it from
0.05508867 to 0.05148174. Both used `lr=1`, strong-Wolfe line search,
`max_iter=4`, 12 outer steps, and greedy contractions. A four-site
Torch CUDA check also passed using the new default planner and reopened
its disk cache in a separate fitter.

A six-site layered MPO probe evaluated the squared patch error with
three scalar replica contractions. The results agreed with explicit
RDMs within $1.8\times10^{-15}$ for connected patches of 1, 3, and 5
sites. The target purity, target–candidate cross term, and candidate
purity used eight, six, and four layers, respectively.
