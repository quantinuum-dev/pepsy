# K-state Frontier in Pepsy

Make the sparse boundary reusable across patches and let Cotengra choose
when to expand repeated input assignments.

**Status** · Proposed on 2026-12-24 against `develop` at `816d9840`.
The [sparse sweep](../../api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
and [BP-guided sweep](../../api/boundary/sweeps.md#bp-guided-frontier-experimental)
are experimental. The [local order probe](../notes/2026-12-24-frontier-hyperindices.md)
and [decoder study](../notes/2026-12-24-dem-frontier-basis.md) are working-tree
evidence. [Static block BP and Gram](../notes/2026-12-24-block-frontier.md)
are implemented in the working tree. The sparse tree executor and decoder
integration below remain proposed.

## First deliverable · one verifiable update

Keep the implementation in [pepsy.boundary](../modules/boundary.md).
Start with a private state shared by the existing kernels. Store ordered
live indices and dimensions, a label matrix with one column per assignment,
weights and their scale convention. The same column selects every live leg.
Keep the nonnegative log weights separate from signed or complex coefficients.

For $k\le K$ inputs, let $g(a)$ be the old labels that survive and $y$
the new labels. Contract the patch to get $P$ and then merge contributions.

$$
{\color{purple}M_{g,y}}=
\sum_{a:g(a)=g}{\color{green}w_a}\,{\color{blue}P_{a,y}}.
$$

One new leg of dimension $D$ creates at most $kD$ branches. Several create
up to $k\prod_j D_j$. Keep surviving hyperindices through their last use.
Apply the existing ranking or sampling policy only after merging complete
labels. A guide changes selection. Preserve the existing mass correction
for reweighted sampling.

**Acceptance.** Turn the [four-tensor example](../../../examples/sparse_frontier/hyperindex.py)
into a regression. Compare every output label and weight with independent
dense enumeration before pruning, then check the 32 branches, 16 merged
rows and 8 retained rows. Include repeated joint inputs, mixed dimensions,
and signed cancellation. Keep the existing singleton gather as the baseline.

## Implementation sequence

### 1. Execute a supplied local tree

- Extend the [local contraction](../../../src/pepsy/boundary/_frontier_kernels.py)
  on nonnegative NumPy inputs first. Fix patch order, pruning points and K.
  Each subtree reads only a subset of old legs. Group the rows by that
  subset, evaluate each distinct assignment once, and gather both children
  into the parent's row order. A child independent of the state is shared.
- Keep the state index and new outputs explicit in Quimb. Never form the
  Cartesian product of the two children's row sets. Restore input row
  multiplicities before weighting and merging.
- Compare all 15 binary trees of the example and randomized small patches
  against the first deliverable. Exercise overlaps, local traces, zeros,
  extreme scales and a wide cut that cannot be allocated densely. Preserve
  the existing path for unsupported plans and explicit user orders.

### 2. Choose an order and control memory

- Use Cotengra to generate a bounded set of local trees. Cache topology,
  dimensions, outputs and subtree dependencies. Refresh row counts, inverse
  maps and tensor values for each input. Leave the global sweep order fixed.
- Estimate each node's work from its distinct rows times its cost per row.
  Include grouping, gathers, temporary storage and dispatch overhead. Always
  compare with the direct kernel. The [timing probe](../notes/2026-12-24-frontier-hyperindices.md#follow-up-probe-with-cotengra)
  found that minimizing arithmetic alone can lose on small patches.
- Report planning and warm execution separately, including peak live bytes,
  rows per subtree, branches, merged rows and retained rows. K bounds retained
  rows only. If using chunks, merge duplicates across chunks before global
  selection. A memory limit must never silently reduce K.
- Start opt-in through `PatchContract`. Keep `FrontierOptimizer` for closed
  scalar Quimb calls. A plain dense path cannot encode sparse execution.
  Consider automatic dispatch only after measuring end-to-end gains across
  both repeated and mostly unique inputs, including the cost of choosing.

### 3. Support small open outputs and test decoder workloads

Keep a small dense output vector per sparse key, with an explicit joint
ranking rule. Count keys, scalar entries and bytes separately. Test two
components against two exact scalar contractions, including an impossible
component and a rare positive one. Preserve relative scaling across outputs.

Pepsy owns the generic update, output axes and guide interface. Tensy owns
fault masks, observed syndromes, logical readout and the specialized XOR
kernel. A single binary fault already has at most two branches per key.
Compare connected groups of faults with that baseline before expanding
the downstream integration. Reuse the plan across shots.

Hold the fault order fixed first. Compare posterior error, decision
disagreement, missing reachable sectors, invalid weights and throughput on
identical shots at matched memory and time. Changing fault groups changes
where pruning occurs. Evaluate this separately from local tree selection.

### 4. Evaluate basis changes and acceleration independently

Keep positive environment-guided ranking as the decoder control. Test
signed BP coordinates separately on supported pairwise graphs. A binary
leg has only one direction left after fixing the BP column.
[Disjoint blocks](../../api/boundary/sweeps.md#disjoint-block-bp-and-gram)
now combine parallel bonds before BP and Gram rotation. Full sweeps have
been checked on small pairwise networks. Grouping arbitrary live legs,
decoder sector validity and end-to-end decoder accuracy remain open.

Profile batched NumPy replay before choosing accelerator kernels. Separate
compilation, transfer, grouping and contraction costs. Keep backend support
explicit. Public state exports and changes to defaults require their own
API review, tests and [stability assessment](../../stability.md).

## Regression coverage

Use the [dictionary reference](../../../tests/_frontier_reference.py),
[patch checks](../../../tests/test_patch_frontier.py),
[Quimb adapter checks](../../../tests/test_frontier_optimizer.py) and
[BP checks](../../../tests/test_bp_frontier.py). Verify unpruned results,
fixed-order finite-K behavior, deterministic ties, seeded sampling and
reuse with changed data. Report changes caused by floating-point ordering
near ties. Follow the [test profiles](../testing.md) for broader validation.
