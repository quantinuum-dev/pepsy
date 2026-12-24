# 2026-12-24 — Frontier hyperindices and local contraction order

Explored the sparse $K$ to $K D$ update on `develop` at `816d9840`.
Working-tree example and documentation only. Nothing staged, committed
or published. Preserved unrelated optimizer and DMT work.

- The [example](../examples/sparse_frontier/hyperindex.py) keeps the
  shared state index open in Quimb. Contracting a repeated slice first
  helped at $K=1024$ and cost more at $K=16,64$ on this patch.
  [Derivation and timings](../docs/development/notes/2026-12-24-frontier-hyperindices.md)
  cover the local step. Automatic choice remains a proposal.
- Checked a small hypergraph against exact contraction, unpruned
  `FrontierOptimizer` and a pruned `PatchContract` replay. Both local
  orders also matched dense einsum on 100 random positive cases with
  repeated labels allowed, maximum absolute difference $3.56\times10^{-15}$
  or less. Cotengra counts matched the two formulas at all three sizes.
- Frontier optimizer, patch Frontier, BP Frontier and guided example
  tests gave 84 passed and two skipped for missing Torch. Both guards
  passed separately with Torch on CPU. Ruff, local links and
  `git diff --check` passed. No full suite or accelerator run.
