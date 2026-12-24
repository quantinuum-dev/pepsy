"""Check the 6 by 6 layouts, rank-one contractions and residual support counts."""

from itertools import product

import cotengra as ctg
import numpy as np
import pytest
from bp_basis import solve
from evenbly import BondExpansion
from matched_3d import random_template
from positive_bench import sample
from positive6 import first_omitted, layouts, seam_estimate

from pepsy.bp import partitioned_expand


def test_minimum_degree_against_exhaustive_small_grid():
    grid = random_template((2, 3), 2)
    cuts = tuple(grid.bond((0, j), (1, j)) for j in range(3))
    allowed = []
    for active in product((0, 1), repeat=len(grid.ind_map)):
        excited = {ix for ix, flag in zip(grid.ind_map, active, strict=True) if flag}
        if not excited.issuperset(cuts):
            continue
        if all(len(excited.intersection(t.inds)) != 1 for t in grid.tensors):
            allowed.append(len(excited))
    assert first_omitted(grid, cuts) == (min(allowed), allowed.count(min(allowed)))


@pytest.mark.parametrize("family", ["uniform", "lognormal"])
def test_six_by_six_pne_matches_independent_scalar_and_residue(family):
    grid = random_template((6, 6), 3)
    tn = sample(grid, 103, family)[0]
    bp = solve(tn)
    exact = tn.contract(all, optimize="greedy")
    assert seam_estimate(tn, bp.messages, 6) == pytest.approx(exact, rel=1.e-12)
    degrees = {"pne4": 16, "pne7": 22, "center7": 12}
    for name, cuts in layouts(tn).items():
        assert len(set(cuts)) == len(cuts)
        assert first_omitted(grid, cuts)[0] == degrees[name]
        benchmark = BondExpansion(tn, cuts, ctg.GreedyOptimizer)
        full = partitioned_expand(tn, cuts, norm="1norm", run_bp=False, messages=bp.messages,
                                  include_residue=True, optimize="greedy")
        assert full.estimate == pytest.approx(exact, rel=1.e-12)
        values = np.array(list(full.term_values.values()))
        assert full.terms[-1].residue
        actual = np.array(list(benchmark.terms(tn, bp.messages)))
        np.testing.assert_allclose(actual/exact, values[:-1]/values.sum(), rtol=1.e-10, atol=1.e-14)
        assert abs(actual.sum()/exact + values[-1]/values.sum() - 1.) < 1.e-13
