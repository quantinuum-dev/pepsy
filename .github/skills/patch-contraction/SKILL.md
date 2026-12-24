---
name: patch-contraction
description: Design, benchmark, or maintain Pepsy PatchContract, sliding windows, overlap inclusion–exclusion, fixed-point BP tree reduction, K-state Frontier, BP + K environment-aware pruning, Gram and parity bases for PEPS norms, and adaptive patch order.
---

# Pepsy patch contractions

Use this skill for window and connected-region covers, patch sweep
boundaries, geometry reuse, and scalar overlap costs. Use the
[belief propagation skill](../belief-propagation/SKILL.md) for the BP
solver, D2BP, and other loop expansions.

## Pick the contraction route

- For sparse scalar sweeps, use `boundary="frontier"` and an explicit
  `max_states` budget. The original nonnegative route supports top-K and
  reweighted sampling. Read [BP + K](references/bp-frontier.md) for
  signed coefficients, reverse environments, Gram and parity rotations,
  PEPS squared norms, adaptive order and comparisons against loop series.
- Use `PatchContract.from_sliding_windows` for lattice covers and
  `from_connected_regions` or explicit tensor-ID patches for other graphs.
  For mixed window orientations, pass the union of all intended placements
  as one cover. The scalar BP path builds the intersection family and its
  signed coefficients. [Scalar region cache](../../../src/pepsy/bp/cluster.py)
- For exact and CMI sweeps, follow the ordered-frontier contract and retain
  the requested output indices. For closed scalar D1BP covers, use
  `boundary="bp"` and multiplicative inclusion–exclusion. A scalar
  `contract(tn, messages=...)` uses the supplied caps directly by default.
  `contract_bp(tn, norm="1norm")` runs scalar BP by default and exposes
  convergence diagnostics.
- Keep geometry and paths reusable where topology and index dimensions
  agree. Recompute tensor values and boundary messages for the actual
  input. Compare covers on the same frozen messages when measuring the
  effect of geometry. [PatchContract API](../../../docs/api/boundary/sweeps.md)

## Reduce closed scalar BP covers

For frozen product caps, any disconnected region factors over its
components. Split by internal bond incidence and sum the signed
coefficients of identical components. This factorization also applies
to disconnected intersections with unconverged caps.

For positive closed pairwise networks, a BP fixed point lets a leaf
contract to the outgoing message already used as the neighboring
cap, times the leaf's singleton scalar. Use opposite-message overlap
one on each bond. If $K(R)$ is the graph left by repeatedly removing
vertices with internal degree zero or one from region $R$, then

$$
{\color{blue}\log Z_R^{\rm BP}}
= \log Z_{K(R)}^{\rm BP}
  + {\color{purple}\sum_{i\in R\setminus K(R)} \log Z_{\{i\}}^{\rm BP}},
\qquad Z_\varnothing^{\rm BP}=1.
$$

Keep those singleton factors or use the equivalent BP baseline
normalization. Split disconnected cores, combine equal regions by
their signed coefficients, and discard coefficients that sum to zero
before scheduling contractions. Count actual bond incidences when
opposing tensor sites can share multiple bonds. A path connecting
two cycles can survive the reduction. Preserve contributions on
open outputs and joint boundaries under their own contraction rules.

Pepsy already offers per-region pruning via
`PatchContract(..., boundary="bp", bp_options={"autoreduce": True})`.
It normalizes tensors to retain the BP baseline. The Patchwork
prototype also combines coefficients across equivalent reduced regions.
The public pruning path can emit repeated jobs for the same core.
[Scalar BP implementation](../../../src/pepsy/bp/cluster.py)

Use leaf reduction after confirming a fixed point for the same
network and messages. With `run_bp=False`, the convergence check
does not certify supplied messages. Keep the full regions for
uniform caps, one-step BP, or a short BP budget unless local
message consistency is verified or the pruning error is explicitly
bounded. For positive tensors, a componentwise bound on the
outgoing-vector to replacement-vector ratio bounds the scalar
error from each leaf removal. [Pruning analysis and measurements](../../../history/2026-12-19-sparse-patchwork-windows.md)

## Validate a scalar BP cover change

Compare pruned and unpruned scalar products with the same verified
fixed point before comparing to an exact network reference. When
changing pruning, check a finite-sweep case, a tree with a loop
attached, and any supported topology whose bond incidence differs
from its neighbor count. Report actual region jobs, signed
coefficient merging, BP and schedule setup time, and warm contraction
time separately. Use the
[PatchContract tests](../../../tests/test_patch_contract.py) for the
sweep and reporting interfaces.
