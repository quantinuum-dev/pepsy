# 2026-12-22 — Frontier contraction probes

- Scope was a feasibility review of a Quimb call and K-state compression.
- Branch `develop` at `991beb6b` with the [local Frontier work](2026-12-22-patch-frontier.md).
- Probes ran in memory. Only this handoff was added. Nothing staged or committed.

## Findings

With Quimb 1.15.0 and Cotengra 0.8.5.dev2+g6d7f7578b, a temporary optimizer
returned a `ContractionTree` subclass whose `get_contractor` called the current
[patch runner](../src/pepsy/boundary/patches.py) on incoming arrays. On 6×6
classical Ising at inverse temperature 0.44, `tn.contract(all, optimize=probe)`
with explicit scalar output matched the same order at K = 4, 64 (reweighted)
and 4096. The installed Cotengra shortcuts one or two operands. Check small
networks, caches, exponent handling and explicit unsupported options before
offering an adapter. A separate tiny TN merged eight branches to four labels
and applied a fixed two-row projector. Choosing rows remained value-dependent.

## Seeded comparison

With `selection="reweighted"`, K = 64, seed 42 and lookahead 0.8, doubling
tensor 0 gave a single-run ratio 1.875246835 on both routes. At the first
selection difference, a common shift in log scores changed the normalized
offset drawn from integer intervals. This affects paired comparisons and
does not establish bias. Fixed singleton order for reproduction:

```text
35 34 33 32 31 30 24 25 26 27 28 29 23 22 21 20 19 18
12 13 14 15 16 17 6 0 7 1 8 2 9 3 10 4 11 5
```

A probe factored out exactly reversible powers of two from each input before
lookahead and contraction, restoring their product once. The same-seed
ratios then matched 2, 4, 8 and 1/8 on this order. Consider a regression
with [extreme dynamic ranges](../tests/test_patch_frontier.py) before adoption.
No changes to the implementation and no new suite run.
