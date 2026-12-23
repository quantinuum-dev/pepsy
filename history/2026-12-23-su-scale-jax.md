# 2026-12-23 — SU scaling, multibonds and JAX

Branch `develop` started at `5549a921`. This entry accompanies the
follow-up SU commit for `origin/develop`. Existing DMT and VMC edits
remain outside the commit.

- [Batched SU](../src/pepsy/bp/_batched_su.py) tracks the base-ten
  normalization and compiles direct JAX sweeps with on-device stopping.
  [Gauge setup](../src/pepsy/bp/gauges.py) fuses shared bonds and their
  weights before coloring, with an opt-out.
- [Scalar regions](../src/pepsy/bp/cluster.py) and
  [mapped contractions](../src/pepsy/tensors/_batch.py) carry signed
  local scales through the contraction tree. See the [gauge tests](../tests/test_bp_local_gauges.py)
  and [patch tests](../tests/test_patch_contract.py).
- Review fixed division by zero for all-zero spectator weights and
  preserved the derivative of a zero overlap in the scaled product.
  [Validation and CPU measurements](../docs/development/notes/2026-12-23-su-scale-jax.md)
  distinguish the earlier 697-test selection from review checks and
  record the existing density-fit failure. JAX GPU remains unverified.
