"""Fixed-fault measurement replay on both stabilizer tensor networks."""

import math

import pytest

from pepsy import (
    MeasurementBranch,
    StabilizerMpsSimulator,
    StabilizerTreeSimulator,
    enumerate_measurement_branches,
)

pytest.importorskip("stim")


@pytest.fixture(params=[StabilizerMpsSimulator, StabilizerTreeSimulator])
def simulator(request):
    return request.param(3)


def test_real_t_magic_check_and_branch_checkpoints(simulator):
    simulator.apply([("h", 0), ("t", 0)])
    stream = [
        ("h", 1), ("t", 1), ("h", 1), ("measure", "Z", 1),
        ("if", -1, 1, ("z", 0)),
        # Controlled H_XY = (I ⊗ T) CX (I ⊗ T†).
        ("h", 2), ("tdg", 0), ("cx", 2, 0), ("t", 0),
        ("measure", "X", 2),
    ]
    branches = {leaf.record: leaf for leaf in enumerate_measurement_branches(simulator, stream)}
    assert set(branches) == {(0, 0), (1, 1)}
    logical_axis = [(1 / math.sqrt(2), axis, 0) for axis in "XY"]
    for bit, expected in enumerate([math.cos(math.pi / 8)**2, math.sin(math.pi / 8)**2]):
        branch = branches[bit, bit]
        assert isinstance(branch, MeasurementBranch)
        assert branch.probability == pytest.approx(expected)
        assert branch.optimizer.expectation_pauli_sum(logical_axis) == pytest.approx((-1)**bit)
        assert branch.optimizer.norm() == pytest.approx(1.0)
        assert [event.event_index for event in branch.measurements] == [3, 9]

    recovery = branches[1, 1].optimizer.copy()
    recovery.apply([("z", 0)])
    assert recovery.expectation_pauli_sum(logical_axis) == pytest.approx(1.0)
    assert branches[1, 1].optimizer.expectation_pauli_sum(logical_axis) == pytest.approx(-1.0)
    assert simulator.measurements == []
    assert simulator.expectation_pauli_sum(logical_axis) == pytest.approx(1.0)


def test_hidden_reset_branches_keep_weights_and_feedback_uses_visible_record(simulator):
    simulator.apply([("x", 2), ("measure", "Z", 2)])
    branches = enumerate_measurement_branches(simulator, [
        ("h", 0), ("cx", 0, 1), ("reset", 0),
        ("if", -1, 1, ("x", 2)), ("measure_reset", "Z", 2),
    ])
    assert [branch.record for branch in branches] == [(0,), (0,)]
    assert [branch.probability for branch in branches] == pytest.approx([0.5, 0.5])
    assert sorted(branch.optimizer.expectation("Z", 1) for branch in branches) == [-1, 1]
    for branch in branches:
        assert [event.outcome for event in branch.optimizer.measurements] == [-1, 1]
        assert branch.optimizer.expectation("Z", 0) == pytest.approx(1.0)
        assert branch.optimizer.expectation("Z", 2) == pytest.approx(1.0)
    assert [event.outcome for event in simulator.measurements] == [-1]


def test_postselection_preserves_mass_and_stops_impossible_branches(simulator):
    branches = enumerate_measurement_branches(simulator, [
        ("h", 0), ("measure", "Z", 0, -1), ("measure", "Z", 0),
    ])
    assert len(branches) == 1
    assert branches[0].record == (1, 1)
    assert branches[0].probability == pytest.approx(0.5)
    assert enumerate_measurement_branches(simulator, [
        ("measure", "Z", 0, -1), ("measure", "Z", 1),
    ]) == ()


def test_enumeration_rejects_random_faults_and_caps_its_frontier(simulator):
    with pytest.raises(ValueError, match="fixed faults"):
        enumerate_measurement_branches(simulator, [("x_error", 0.1, 0)])
    with pytest.raises(RuntimeError, match="branch cap"):
        enumerate_measurement_branches(
            simulator, [("h", 0), ("measure", "Z", 0)], max_branches=1,
        )
    assert simulator.expectation("Z", 0) == pytest.approx(1.0)
