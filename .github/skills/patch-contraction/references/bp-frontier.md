# BP-guided K-state patch sweeps

Use [PatchContract](../../../../docs/api/boundary/sweeps.md#bp-guided-frontier-experimental)
for explicit or searched schedules on dense NumPy pairwise networks.
Use [belief propagation](../../belief-propagation/SKILL.md) for the solver
and loop corrections.

## Choose an input and a budget

1. For a closed scalar network, including a pre-fused norm, choose
   `norm="1norm"`. For a PEPS ket with dangling physical legs use
   `norm="2norm"` to compute its squared norm. Keep the tensor IDs,
   ket-major fused indices and exponent convention consistent.
2. Set `boundary="frontier"` and `frontier_options` with `max_states=K`
   and `basis="bp"`. Compare `"gram"` at fixed order and budget.
   `"parity"` requires real ket-bra assignments and symmetric messages.
   Leave `selection`, `lookahead` and `seed` to the nonnegative sweep.
3. Use `contract`. A fresh solve must satisfy the D1BP residual tolerance.
   Reuse converged incoming vectors on the same working network with
   `messages=...`. Frozen inputs receive no convergence certificate.
   Set `bp_options={"run_bp": True}` for a warm start.
4. Compare `ranking="magnitude"` and `"environment"` with `window=1`.
   Then increase `window` to isolate order effects. Hold `env_k`,
   `alpha`, tie order and the BP point fixed across paired runs.

## Preserve the numerical contract

- Check `_frontier_basis.py` under [boundary](../../../../src/pepsy/boundary).
  Opposite frames obey $F_a F_b^\top=I$. Keep the BP column fixed.
  Use conjugate rotations at opposite ends for complex Gram frames.
- [Merge](../../../../src/pepsy/boundary/_frontier_kernels.py) all signed or
  complex contributions with the same complete outgoing label before
  ranking. The vacuum consumes one slot when nonzero. Use the
  [joint reverse table](../../../../src/pepsy/boundary/_bp_frontier.py)
  on precisely the complementary tensors for every candidate.

$$
{\color{blue}S_s}=|L_s|\,|{\color{purple}\widehat R_s}|^\alpha,
\qquad {\color{green}w_s}=L_s\quad\text{on retained labels}.
$$

- Each patch owns its first-occurrence tensors throughout reordering.
  Preserve the original peak cut width and evaluate the unchanged suffix
  plus delayed blocks exactly once per continuation. Peak branch work
  can exceed $K$. Check proposal and reverse costs separately.
- Magnitude loss is a local heuristic. Preserve complex phases and report
  any imaginary norm component. Pruning can lose Hermiticity or positivity.
  Avoid clipping, absolute values of the final scalar and implicit device
  transfers.

## Validate

Run the closest [public route tests](../../../../tests/test_bp_frontier.py)
and [independent dense suffix checks](../../../../examples/sparse_frontier/test_guided.py)
after activating the project environment.

```bash
python -m pytest -q -o addopts='' tests/test_bp_frontier.py tests/test_patch_frontier.py tests/test_frontier_optimizer.py examples/sparse_frontier/test_guided.py
```

Check $K=1$ against BP for singleton patches and an unpruned sweep
against an exact scalar or the explicitly contracted ket's squared norm.
At finite $K$ compare the actual scalar error, chosen order and branches.
For comparisons with [loop series](../../../../examples/sparse_frontier/patch_norm.py)
report degree, BP convergence, library versions, seeds and separate setup
from sweep time. Check the reference scale before quoting relative errors.
