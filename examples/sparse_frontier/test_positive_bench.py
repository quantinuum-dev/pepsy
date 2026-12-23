"""Check the paired positive benchmark against independent small references."""
import json

import numpy as np
import pytest
import quimb.tensor as qtn
from grid_cases import networks
from matched_mps import boundary_mps
from positive_bench import make_jobs, norm_check, report, sample, summarize


@pytest.mark.parametrize("family", ["uniform", "lognormal"])
def test_fused_peps_norm_and_full_bond_mps(family):
    template = qtn.TN2D_from_fill_fn(np.ones, 4, 4, 9)
    t, ket = sample(template, 7, family)
    z = t.contract(all, optimize="greedy")
    assert abs(norm_check(ket, z)) < 1.e-11
    plan = make_jobs(template)["mps", 0, 0, 81, 0]
    assert boundary_mps(t, plan, 81) == pytest.approx(z, rel=1.e-11)
    assert max(m.before for m in plan.layout) == 5
    assert all(np.all(site.data == 1.) for site in template.tensors)


def test_uniform_flat_matches_previous_study():
    template = qtn.TN2D_from_fill_fn(np.ones, 6, 6, 3)
    t, ket = sample(template, 0, "uniform")
    assert ket is None
    for a, b in zip(t.tensors, next(networks()).tensors, strict=True):
        np.testing.assert_array_equal(a.data, b.data)


def test_report_measures_relative_error_and_median_time():
    rows = [dict(grid="flat", family="uniform", method="bp", degree=0, k=0, chi=0, b=0,
                 relative_error=error, total_ms=ms, exact_ms=.5, unresolved=None)
            for error, ms in ((-.03, 4.), (.04, 2.))]
    summary = summarize(rows)
    data = json.loads(report(summary).split('type="application/json">')[1].split('</script>')[0])
    assert data[0]["samples"] == 2
    assert data[0]["rmse_pct"] == pytest.approx(np.sqrt(12.5))
    assert data[0]["median_pct"] == pytest.approx(3.5)
    assert data[0]["worst_pct"] == pytest.approx(4.)
    assert data[0]["total_ms"] == 3.
