# 2026-12-17 — BP-free boundary messages from overlapping marginals

Prototype of conditional closure on virtual cut bonds of the positive, single-layer 3×3×3 scalar network at $D=3$. Baseline is `develop` at `9ab0b0d`. The experiments are outside the checkout and this handoff is uncommitted.

## Method

Advance one plane at a time. Each outgoing boundary has nine virtual variables. Split it into top $A$, middle $C$, and bottom $B$ rows. Contract directly for the two normalized marginals $p(A,C)$ and $p(B,C)$, preserve the mass separately, and pass the factors $p(A,C)$ and $p(B\mid C)$. The shared row remains common to both factors. The routine stores two six-leg tables of 729 entries each. It can widen the overlap to five bonds, with seven-leg tables of 2,187 entries each. No BP messages enter the sweep.

The adaptive variant estimates $I(a;b\mid C)$ for each opposing pair using only five-leg probe marginals. Above the trial threshold $10^{-4}$ nats, promote the strongest opposing pair to the shared set. This is a pairwise proxy for the full $I(A;B\mid C)$. The full CMI equals the KL loss of the sewn distribution for the given boundary and is evaluated from the full table only as a diagnostic.

The method adapts the overlapping conditional closure of [Rudolph and Holmes](https://arxiv.org/html/2612.06180) from measurement outcomes to nonnegative virtual boundary weights. The separate `mi_boundary.py` experiment forms local active halos and chooses up to two parents per virtual variable by conditional mutual information. That experiment assembles the global scalar from telescoping patch-insertion ratios, which cancel cavity normalization. The one-parent case is the [Chow–Liu tree](https://doi.org/10.1109/TIT.1968.1054142).

## Measurements

Relative error in the direct scalar contraction, with five-seed medians in the random row. The independent baseline retains the one-bond marginals from the same sequential plane sweep.

| Input | Independent boundary | Three shared bonds | Adaptive overlap |
| --- | ---: | ---: | ---: |
| Positive random | 2.52e-4 | 2.48e-5 | 2.48e-5 |
| Positive Potts, $J=0.70$ | 28.9% | 1.10% | 0.368% |
| Positive Potts, $J=0.88$ | 71.8% | 5.83% | 1.59% |
| Positive Potts, $J=1.30$ | 99.8% | 6.42% | 1.35% |

The adaptive rule chose five shared bonds on both cuts in every Potts test, and on one of ten cuts in the random tests. Full CMI reconstructed from entropies agrees with the directly evaluated KL loss to absolute tolerance $10^{-11}$ on every tested cut. Exact references use a direct frontier contraction. The earlier two-sweep BP patch run had 4.31% error on the $J=0.88$ cube and lower error than conditional sewing on the positive random seeds.

The local-halo test verifies exact telescoping with full cavities. With two-site activation blocks and radius three, two-parent closure improves the $J=0.88$ error from 78.7% for independent halo marginals to 23.4%. This prototype materializes the local boundary for comparison, while the sewn plane sweep only extracts the requested marginals in its approximation path.

The scripts and raw measurements are in `/tmp/pepsy-positive-scalar-patches-20261217/` under `mi_boundary*.py`, `mi-boundary-results.json`, and `mi-sewn-results.json`.
