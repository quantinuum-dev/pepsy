# 2026-12-10 — Dense MPO block plans

The 4×4 BCH5 propagator benchmark needed Pepsy's folded second-order exponential
with final MPO cap 71. The wider analytical MPO reached rank 4,971 and ran out
of memory while enumerating virtual-pair metadata before numerical compression.

On `develop` at baseline `185d168`, dense plans now store the adjacent bond
labels and charges once and generate each Cartesian block on access. Counts,
block recipes, and sparse and automaton plans preserve their existing semantics.
The [block-plan source](../src/pepsy/operators/mpo_block_plan.py) and
[API guide](../docs/api/operators/higher_order_mpo.md) cover the change.

The [MPO tests](../tests/test_mpo.py) passed 135 tests, including the regression
for dense plans. The three Torch autodiff failures also reproduce with the
baseline block-plan module in the same environment. Ruff and whitespace checks
passed. The changes are local and uncommitted.

The 4×4 BCH5 retry built and compressed the folded order-2 MPO to rank 71
in about 345 seconds. Dense application reached fidelity 0.8130 against
exact BCH5 at $t|J|=0.5$ using step 0.05. The downstream comparison is in
`pepsy_examples/DMT/README.md`.
