"""Independent scrambling and common-observable benchmark controls."""

import numpy as np
import pytest

from examples.ccs_echo_scaling import ladder, physical_echo, study
from examples.ccs_ladder import dense
from examples.ccs_method_comparison import reference, simulate
from examples.ccs_scrambling import exact
from pepsy.optimizers import OtocCoreSimulator


@pytest.mark.parametrize("sampling", ["random", "sobol"])
@pytest.mark.parametrize("pairs", [0, 3])
def test_batch_reproduces_individual_histories(sampling, pairs):
    gates = ladder(8, 7, 22)
    auto = OtocCoreSimulator(8, gates, probe=0, butterfly=7, core_size=4)
    outside = [i for i in range(8) if i not in auto.core]
    sim = OtocCoreSimulator(
        8, gates, probe=0, butterfly=7, core=auto.core, bath_clusters=[outside[:2]]
    )
    kwargs = dict(
        seed=14, histories=8, sampling=sampling, cut=18 if pairs else None, pauli_pairs=pairs
    )
    separate = sim.run(**kwargs)
    for size in (3, 8, 11):
        out = sim.run(batch_size=size, **kwargs)
        assert out["contacts"] == separate["contacts"]
        np.testing.assert_allclose(out["samples"], separate["samples"], atol=1e-12)
        if pairs:
            np.testing.assert_allclose(
                out["diagonal_samples"], separate["diagonal_samples"], atol=1e-12
            )
            assert out["c4_off"] == pytest.approx(separate["c4_off"], abs=1e-12)


def test_deterministic_bath_branches_and_cut_batch():
    gates = [("X", 1), ("H", 0), ("CZ", 1, 0), ("CZ", 0, 2), ("H", 0)]
    sim = OtocCoreSimulator(3, gates, probe=0, butterfly=0, core_size=1)
    with np.errstate(all="raise"):
        out = sim.run(histories=4, batch_size=3)
    assert out["contacts"] == (((2, 1, -1), (3, 2, 1)),) * 4
    with pytest.raises(ValueError, match="batch_size"):
        sim.run(batch_size=0)


def test_physical_statevector_oracle_and_replicates():
    gates = ladder(6, 6, 99)
    np.testing.assert_allclose(physical_echo(6, gates), exact(gates), atol=1e-13)
    small, full = study(8, 7, 44, [4, 8], 8, 3, 5)
    assert small["contacts"] > 0 and small["c2_se"] >= 0
    assert full["c4"] == pytest.approx(full["c4_exact"], abs=1e-12)
    assert full["c2_se"] == pytest.approx(0, abs=1e-12)
    (large,) = study(24, 6, 1, [6], 4, 2, 3, reference=False)
    assert large["c2_exact"] is large["c4_exact"] is None


@pytest.mark.parametrize("method,cap", [("ccs", 6), ("dmt", 16), ("mps", 8), ("pepo", 4)])
def test_ladder_all_methods_agree_in_untruncated_first_cycle(method, cap):
    target = reference(6, 1)
    np.testing.assert_allclose(target[0, :6], dense(1), atol=1e-13)
    values, drift, _ = simulate(method, cap, 6, 1)
    np.testing.assert_allclose(values, target, atol=1e-11, rtol=0)
    if drift is not None:
        assert drift < 1e-11
