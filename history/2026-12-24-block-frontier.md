# 2026-12-24 — Disjoint block BP and Gram in PatchContract

Implemented the [block bases](../docs/api/boundary/sweeps.md#disjoint-block-bp-and-gram)
on `develop` at baseline `816d9840`. This commit includes the related
K-state plan, example and measurements from this session. The earlier
handoffs describe their status before the user requested publication.
Unrelated optimizer and DMT edits remain outside this commit.

The [patch runner](../src/pepsy/boundary/patches.py) now contracts
disjoint blocks and fuses parallel bonds before D1BP. The geometry cache
separates partial edge tiles from sliding windows. The optional output
size check runs before local norm fusion. The working graph exposes
message keys and tie order. Reports retain original tensor IDs.

[Accuracy and dependency record](../docs/development/notes/2026-12-24-block-frontier.md)
extends the [manual probe](2026-12-24-frontier-block-gram.md) with
fresh seeds and PEPS norms. At K = 16 block Gram improved on block BP
for 48/48 positive scalar grids and 22/24 PEPS norms. No speedup or
decoder result established. General live-leg grouping remains
[proposed](../docs/development/plans/k_state_frontier.md).

## Validation

- [Block checks](../tests/test_block_frontier.py), BP and nonnegative
  Frontier, Frontier optimizer, patch contract, guided and Evenbly tests
  passed on CPU. Quimb 1.16.0 gave 173 passed and 39 Torch/JAX skips.
  Quimb 1.15.0 gave 192 passed and 20 Symmray/CUDA skips. CUDA was
  disabled in the second environment. No full suite run.
- Public API and package layout gave 58 passed. The documented example,
  local links, skill catalog, Ruff on source and tests, and
  `git diff --check` passed. Ruff ran in the second environment.
