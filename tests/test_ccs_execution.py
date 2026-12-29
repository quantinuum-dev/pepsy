"""Independent checks of the CCS plan, split evolution and staged replay."""

import autoray as ar
import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.optimizers.ccs import _planning

SCHEDULE = [(0, 0.93, 0.23), (0.08, 0, 0.77), (0.16, -0.4, 0.6), (0.24, 0, 0.52), (0.32, 0, 0.49)]
ANGLES = np.linspace(-0.62, 0.98, 8)
KETS = np.column_stack([np.cos(ANGLES), np.exp(1j * np.arange(8)) * np.sin(ANGLES)])


@pytest.fixture(
    params=[
        "numpy",
        pytest.param("cpu", marks=pytest.mark.optional),
        pytest.param("cuda", marks=pytest.mark.optional),
    ]
)
def converter(request):
    if request.param == "numpy":
        return backend_numpy(dtype=np.complex128)
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("No CUDA")
    return build_backend(request.param, torch.complex128, set_default=False)


def _check_results(expected, actual, atol=3e-12):
    assert expected.failures.keys() == actual.failures.keys()
    assert expected.matrices.keys() == actual.matrices.keys()
    np.testing.assert_allclose(ar.to_numpy(actual.z), ar.to_numpy(expected.z), atol=atol, rtol=0)
    for key, matrix in expected.matrices.items():
        np.testing.assert_allclose(
            ar.to_numpy(actual.matrices[key]), ar.to_numpy(matrix), atol=atol, rtol=0
        )
    assert actual.info["max_norm_error"] < atol
    assert actual.info["max_overlap_disagreement"] == pytest.approx(
        expected.info["max_overlap_disagreement"], abs=atol
    )


@pytest.mark.parametrize("bath", ["isolated", "conditional", "mean-field", "self-consistent"])
def test_mixed_size_overlap_matches_serial_across_baths(converter, bath):
    # Some exteriors see both endpoints, others just one. Several regions
    # have different boundary degrees in the same bucket.
    graph = ClusterLattice(8, tuple((i, i + 1) for i in range(7)) + ((0, 2), (3, 5), (6, 0)))
    opts = dict(
        lattice=graph,
        core_size=3,
        regions=[(i, i + 1, i + 2) for i in range(6)],
        bath=bath,
        hamiltonian=np.linspace(-1.1, 0.94, len(graph.edges)),
        initial_state=KETS,
        diagnostics=True,
        to_backend=converter,
    )
    ref = CoherentCoreSimulator(**opts, batch_size=1, cuda_fusion=False)
    batched = CoherentCoreSimulator(**opts, batch_size=4)
    reads = [0, 1, 4, 6, 8]
    expected = ref.run_trajectory(SCHEDULE, 0.04, read_steps=reads)
    result = batched.run_trajectory(SCHEDULE, 0.04, read_steps=reads)
    plan = batched.execution_plan(readouts=len(reads))
    assert plan["max_batch_size"] == 4 and plan["batches_by_size"] == {3: 2, 2: 2}
    for i in reads:
        _check_results(expected[i], result[i])
    result[0].info["execution_plan"]["batches_by_size"].clear()
    assert result[1].info["execution_plan"]["batches_by_size"] == {3: 2, 2: 2}
    assert batched.info["execution_plan"]["batches_by_size"] == {3: 2, 2: 2}


def test_ordered_conditional_sites_keep_the_full_projected_dynamics(converter):
    graph = ClusterLattice(8, ((0, 3), (1, 3), (2, 3), (1, 2), (3, 4), (4, 5), (5, 6), (6, 7)))
    opts = dict(
        lattice=graph,
        core_size=3,
        regions=[(0, 1, 2), (3, 4, 5), (5, 6, 7)],
        bath="conditional",
        hamiltonian=-0.51,
        initial_state=KETS,
        diagnostics=True,
        to_backend=converter,
    )
    sim = CoherentCoreSimulator(**opts)
    assert sim.execution_plan()["ordered_regions"] == 1
    assert sim.execution_plan()["max_batch_size"] == 2
    ref = CoherentCoreSimulator(**opts, batch_size=1, cuda_fusion=False)
    _check_results(ref.run(SCHEDULE, 0.04), sim.run(SCHEDULE, 0.04))


def test_equivalent_replay_with_different_live_inputs_and_reversed_operands(converter):
    regions = [(i, i + 1) for i in range(0, 8, 2)]
    gates = [("ry", 0.52, i) for i in range(0, 8, 2)]
    gates += [("CNOT", i + 1, i) for i in range(0, 8, 2)] + [("rzz", 0.62, 1, 2)]
    opts = dict(
        initial_state=KETS,
        gates=gates,
        core_size=2,
        regions=regions,
        diagnostics=True,
        to_backend=converter,
    )
    sim = CoherentCoreSimulator(**opts)
    ref = CoherentCoreSimulator(**opts, batch_size=1)
    assert sim.execution_plan()["max_batch_size"] == 4
    for step in (0, 2, 1):
        a = sim.run(steps=step)
        b = ref.run(steps=step)
        _check_results(b, a)
        assert a.info["uncovered_gates"] == (8,)
        for r, state in ref.state.items():
            np.testing.assert_allclose(ar.to_numpy(sim.state[r]), ar.to_numpy(state), atol=1e-13)
    # An asymmetric local stream cannot be applied once to all four cores.
    sim.add_gates([("X", 0)])
    ref.add_gates([("X", 0)])
    assert sim.execution_plan()["batches"] == 2
    _check_results(ref.run(), sim.run())


@pytest.mark.parametrize("parameter", ["batch_size", "memory_budget"])
@pytest.mark.parametrize("bad", [0, -2, 1.5, True, "invalid"])
def test_invalid_limits(parameter, bad):
    with pytest.raises(ValueError, match=parameter):
        CoherentCoreSimulator(KETS, core_size=2, **{parameter: bad})


def test_budget_shrinks_batches_or_rejects_before_allocation(monkeypatch):
    opts = dict(
        initial_state=KETS,
        core_size=2,
        regions=[(i, i + 1) for i in range(0, 8, 2)],
        hamiltonian=-1,
        diagnostics=True,
    )
    serial = CoherentCoreSimulator(**opts, batch_size=1, memory_budget=None)
    plan = serial.execution_plan()
    limit = plan["estimated_peak_bytes"]
    fixed = plan["fixed_bytes"]
    monkeypatch.setattr(
        _planning, "available_device_memory", lambda _: 2 * (fixed + 2 * (limit - fixed))
    )
    sim = CoherentCoreSimulator(**opts)
    assert sim.execution_plan()["max_batch_size"] == 2
    expected = serial.run(SCHEDULE, 0.04)
    _check_results(expected, sim.run(SCHEDULE, 0.04))
    sim.memory_budget = limit
    assert sim.execution_plan()["max_batch_size"] == 1
    saved = sim.info
    monkeypatch.setattr(
        sim, "_accumulators", lambda _: pytest.fail("allocated before rejecting budget")
    )
    with pytest.raises(MemoryError, match="memory_budget"):
        sim.run_trajectory(SCHEDULE, 0.04, read_steps=[0, 2, 4])
    assert sim.info == saved
    sim.memory_budget = limit - 1
    with pytest.raises(MemoryError, match="2-spin"):
        sim.execution_plan()


def test_replay_budget_preserves_both_live_generations():
    sim = CoherentCoreSimulator(
        KETS, [("rzz", 0.8, 1, 2), ("rx", 0.12, 2)], core_size=2, bath="self-consistent"
    )
    first = sim.run()
    plan = sim.execution_plan()
    assert plan["fixed_bytes"] > 2 * sim.statevector_bytes
    sim.memory_budget = 1
    with pytest.raises(MemoryError):
        sim.run()
    np.testing.assert_array_equal(sim.measure().z, first.z)
    assert sim.info == first.info


def test_plan_includes_fused_replay_operators():
    # Two disjoint CNOTs can form a dense four-qubit exact-batch operator.
    sim = CoherentCoreSimulator(KETS[:4], core_size=4)
    before = sim.execution_plan()["fixed_bytes"]
    sim.set_gates([("CNOT", 0, 1), ("CNOT", 2, 3)])
    extra = sim.execution_plan()["fixed_bytes"] - before
    assert extra >= 16 * 16 * KETS.itemsize


@pytest.mark.optional
def test_fusion_selected_on_cuda_and_fallback_handles_missing_compiler(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA")
    from pepsy.optimizers.ccs import _cuda

    backend = build_backend("cuda", torch.complex128, set_default=False)
    sim = CoherentCoreSimulator(
        KETS, hamiltonian=-0.6, core_size=3, batch_size=8, to_backend=backend, diagnostics=True
    )
    result = sim.run(SCHEDULE, 0.04)
    count = result.info["execution_plan"]["fused_layers"]
    if _cuda._kernel(sim._arrays.sample.device.index, True) is not None:
        assert count > 0
    monkeypatch.setattr(_cuda, "_kernel", lambda *args: None)
    fallback = sim.run(SCHEDULE, 0.04)
    assert fallback.info["execution_plan"]["fused_layers"] == 0
    _check_results(result, fallback)
