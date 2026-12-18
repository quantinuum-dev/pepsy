# Commuting diagonal gates in DMT

Target purity $\operatorname{Tr}(\rho_A^2)$ is invariant under unitaries
supported within $A$ or its complement. The DMT planner removes that local
suffix from the backward RDM cone. Within the preceding diagonal block,
local gates commute with crossing gates and can move into the suffix. The
candidate-target cross trace retains the original RDM cone.

For diagonal two-qubit gates, the layered MPS uses tagged COPY and phase
factors. The fixed gate tags specify the equal spin indices, and a bounded
cache stores their merges by gate topology. Applying the merges to a closed
contraction identifies the input and output spin indices and removes the
redundant COPY factors. Changes to MPS entries and phase angles can reuse the
same JAX or Torch contraction program. The path search uses the resulting
hypergraph, and the budget reads its tree without evaluating the scalar
contraction.

The check used Quimb 1.15.0, Cotengra 0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1,
and Autoray 0.8.4. The archived periodic 4×4 state at χ=8 has 32 ZZ gates.
Each 3×3 patch retains 12 crossing gates for target purity and 24 gates
for the cross trace. The following estimates use one batch and the same
limits of 10 log₁₀ FLOPs and 25 log₂ peak live tensor bytes.

| Paths | Log₁₀ FLOPs | Log₂ peak live tensor bytes |
| --- | ---: | ---: |
| Best CMA-ES or Optuna path per term before diagonal reduction | 9.5087 | 21.7022 |
| 256-trial Optuna on the compact diagonal networks | 8.9111 | 21.5978 |

The new paths reduce estimated work by 74.7%. Target purity drops from
2,125,969,792 to 433,820,272 FLOPs in the saved per-term estimates. A fresh
cache-only budget planner reproduced the compact plan. These figures are tree
estimates for the full scalar networks. An independent
[Quimb `full_simplify`](https://quimb.readthedocs.io/en/latest/circuit/circuit.html)
check with the `D` pass reproduced the same 51 paths and estimates.
