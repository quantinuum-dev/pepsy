# 2026-12-12 — DensityFit exact gate batches

Branch `develop` started at `80cd5ac` with the gate modes already in the
working tree. The batching changes are in the working tree.

Exact mode defaults to chunks of eight gates, with `gate_batch_size` and
the `gate_batching="whole"` override exposed through `DensityFit.run`. Each
batch builds its exact layered and lightcone targets from the preceding
fitted MPS and reports losses relative to that batch's targets. The
compressed mode keeps fidelity-based replay batching.
[API guide](../docs/api/fitting/local.md#exact-gate-targets).

For the 56-gate 4×4 Ising step at bond eight, Cotengra's greedy plan for the
layered norm went from a largest intermediate of 524,288 elements in the
whole step to at most 32,768 across the seven batches. The overlap estimate
was 16,384 for the whole step and at most 32,768 across the batches. The
probe used the same input MPS for all plans and measured tensor sizes from
the trees. The gate limit bounds layers per fit and contraction size still
depends on connectivity.

The focused selection passed 41 tests, including forward and adjoint exact
batching against dense targets and compressed replay fidelity. Public API
and package layout passed 55 tests. Ruff and the Git whitespace check passed.
