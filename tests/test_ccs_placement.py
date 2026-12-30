"""Schedule placement, bounded overlap and native device transfers in CCS."""

from threading import get_ident

import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator
from pepsy.optimizers.ccs import _placement, _planning

GRAPH = ClusterLattice(7, tuple((i, i + 1) for i in range(6)))
REGIONS = [(i, i + 1, i + 2) for i in range(5)]
ANGLES = np.linspace(0.38, 1.12, 7)
KETS = np.stack((np.cos(ANGLES), 1j * np.sin(ANGLES)), axis=1)
SCHEDULE = [(0, 1.2, 0.12), (0.04, 0.67, 0.34), (0.08, 0.2, 0.53)]
OPTIONS = dict(core_size=3, lattice=GRAPH, regions=REGIONS)
MODEL = dict(**OPTIONS, hamiltonian=np.linspace(-0.5, 0.8, 6), memory_budget=None)


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch


@pytest.mark.parametrize("bad", [0, -2, True, False, "bad", 2.5, [2]])
def test_invalid_threshold(bad):
    with pytest.raises(ValueError, match="gpu_min_size"):
        CoherentCoreSimulator(KETS, gpu_min_size=bad, **MODEL)


def test_placement_requires_a_schedule():
    with pytest.raises(ValueError, match="Ising schedule"):
        CoherentCoreSimulator(KETS, gpu_min_size="auto", **OPTIONS)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("torch", marks=pytest.mark.optional)])
def test_cpu_only_backend_never_moves_to_cuda(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = build_backend("cpu", torch.complex128, set_default=False)
    else:
        convert = backend_numpy(np.complex128)
    opts = dict(**MODEL, to_backend=convert)
    baseline = CoherentCoreSimulator(KETS, **opts).run(SCHEDULE, 0.02)
    for threshold in ("auto", 1):
        sim = CoherentCoreSimulator(KETS, gpu_min_size=threshold, **opts)
        plan = sim.execution_plan()
        assert plan["devices_by_size"] == {2: "cpu", 3: "cpu"}
        assert plan["estimated_peak_bytes_by_device"] == {"cpu": plan["estimated_peak_bytes"]}
        result = sim.run(SCHEDULE, 0.02)
        assert result.info["backend"] == backend
        np.testing.assert_allclose(result.z, baseline.z, atol=1e-13)


def test_clustered_environment_bytes_and_ordered_dispatch():
    opts = dict(**OPTIONS, bath="self-consistent", bath_clusters=[(0, 1, 2, 3)])
    replay = CoherentCoreSimulator(KETS, **opts)
    ordinary = CoherentCoreSimulator(KETS, **OPTIONS)
    item = np.dtype("complex128").itemsize
    # Each replay stores current and staged exterior kets, including singles.
    exterior = sum(
        2 ** len(set(range(4)) - set(r)) + 2 * len(set(range(4, 7)) - set(r))
        for r in replay.region_weights
    )
    plan = replay.execution_plan()
    assert plan["fixed_bytes"] - ordinary.execution_plan()["fixed_bytes"] == 2 * item * exterior
    for initial, ordered in [(KETS, len(replay.region_weights)), ("plus", 0)]:
        schedule = CoherentCoreSimulator(initial, hamiltonian=-1, **opts)
        assert schedule.execution_plan()["ordered_regions"] == ordered


@pytest.mark.optional
@pytest.mark.parametrize(
    ("initial", "kwargs"),
    [
        ("plus", {}),
        ("ground", {"bath": "conditional"}),
        (KETS, {"bath": "mean-field", "bath_magnetization": 0.37}),
        (KETS, {"bath": "self-consistent"}),
        (KETS, {"bath": "self-consistent", "bath_clusters": [(1, 2, 3)]}),
    ],
)
def test_split_batches_compute_on_both_devices_and_return_cuda(cuda, monkeypatch, initial, kwargs):
    torch = cuda
    opts = dict(
        **MODEL,
        **kwargs,
        batch_size=2,
        diagnostics=True,
        to_backend=build_backend("cuda", torch.complex128, set_default=False),
    )
    ref = CoherentCoreSimulator(initial, **opts, cuda_fusion=False)
    sim = CoherentCoreSimulator(initial, **opts, gpu_min_size=3)
    device = sim.backend_device
    assert ref.execution_plan()["devices_by_size"] == {2: device, 3: device}
    plan = sim.execution_plan(readouts=3, schedule_steps=4)
    assert plan["devices_by_size"] == {2: "cpu", 3: device}
    assert set(plan["estimated_peak_bytes_by_device"]) == {"cpu", device}
    assert plan["estimated_peak_bytes"] == max(plan["estimated_peak_bytes_by_device"].values())
    reads = [0, 1, 4]
    expected = ref.run_trajectory(SCHEDULE, 0.02, read_steps=reads)
    observed = set()
    main = get_ident()
    solve = _placement._solve

    def record(inputs, regions, *args):
        local, start, fields = inputs
        assert start.device == fields.device == local._bonds.device
        assert local._arrays.sample.device == fields.device
        observed.add((len(regions[0]), fields.device.type, get_ident() == main))
        yield from solve(inputs, regions, *args)

    monkeypatch.setattr(_placement, "_solve", record)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = sim.run_trajectory(SCHEDULE, 0.02, read_steps=reads)
    torch.cuda.current_stream().wait_stream(stream)
    assert observed == {(2, "cpu", False), (3, "cuda", True)}
    assert sim.info["execution_plan"]["concurrent"]
    for step in reads:
        assert str(actual[step].z.device) == device
        assert not expected[step].failures, (step, expected[step].failures)
        assert not actual[step].failures, (step, actual[step].failures)
        torch.testing.assert_close(actual[step].z, expected[step].z, rtol=0, atol=2e-12)
        assert actual[step].matrices.keys() == expected[step].matrices.keys()
        for name, matrix in expected[step].matrices.items():
            torch.testing.assert_close(actual[step].matrices[name], matrix, rtol=0, atol=2e-11)


@pytest.mark.optional
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_automatic_placement_and_mixed_precision(cuda, dtype):
    torch = cuda
    convert = build_backend("cuda", getattr(torch, dtype), set_default=False)
    opts = dict(**MODEL, to_backend=convert)
    native = CoherentCoreSimulator("plus", **opts, gpu_min_size="auto")
    result = native.run(SCHEDULE, 0.02)
    plan = result.info["execution_plan"]
    assert plan["gpu_min_size"] == 14
    assert plan["devices_by_size"] == {2: "cpu", 3: "cpu"}
    assert result.z.is_cuda and result.z.dtype == native.to_backend(KETS).real.dtype
    reference = CoherentCoreSimulator("plus", **opts).run(SCHEDULE, 0.02)
    torch.testing.assert_close(result.correlation_matrix, reference.correlation_matrix)
    mixed = dict(**opts, precision="mixed", mixed_precision_min_size=3)
    sim = CoherentCoreSimulator("plus", **mixed, gpu_min_size="auto")
    output = sim.run(SCHEDULE, 0.02)
    plan = output.info["execution_plan"]
    assert plan["gpu_min_size"] == 3
    assert plan["devices_by_size"] == {2: "cpu", 3: sim.backend_device}
    assert plan["propagation_dtypes"] == {2: "complex128", 3: "complex64"}
    reference = CoherentCoreSimulator("plus", **mixed).run(SCHEDULE, 0.02)
    torch.testing.assert_close(output.correlation_matrix, reference.correlation_matrix)


@pytest.mark.optional
@pytest.mark.parametrize("coupling", [0.0, -0.37])
def test_offloaded_gradients_preserve_state_bonds_fields_and_schedule(cuda, monkeypatch, coupling):
    torch = cuda
    convert = build_backend("cuda", torch.complex128, set_default=False)
    x = torch.tensor(
        [0.51, coupling, 0.25, 0.65], dtype=torch.float64, device="cuda", requires_grad=True
    )

    def objective(p, threshold):
        angles = p[0] + torch.arange(7, device=p.device, dtype=p.dtype) * 0.09
        initial = torch.stack((torch.cos(angles), 1j * torch.sin(angles)), dim=1)
        schedule = torch.tensor(SCHEDULE, dtype=p.dtype, device=p.device)
        schedule[1, 1] = p[3]
        sim = CoherentCoreSimulator(
            initial,
            **OPTIONS,
            to_backend=convert,
            hamiltonian=p[1],
            bath="mean-field",
            bath_magnetization=p[2],
            gpu_min_size=threshold,
            cuda_fusion=False,
        )
        result = sim.run(schedule, 0.02)
        assert result.info["execution_plan"].get("concurrent", False) is False
        return result.z.sum() + result.matrices["linear"].sum()

    def reject(*args, **kwargs):
        pytest.fail("autograd must stay on the calling thread")

    monkeypatch.setattr(_placement, "_prefetch", reject)
    ref = objective(x, None)
    (expected,) = torch.autograd.grad(ref, x)
    actual = objective(x, 3)
    (grad,) = torch.autograd.grad(actual, x)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(grad, expected, rtol=0, atol=1e-10)
    fw = torch.autograd.forward_ad
    with fw.dual_level():
        dual = fw.make_dual(x.detach(), torch.ones_like(x))
        _, tangent = fw.unpack_dual(objective(dual, 3))
        torch.testing.assert_close(tangent, expected.sum(), rtol=0, atol=1e-10)
    if hasattr(torch, "func"):
        _, tangent = torch.func.jvp(lambda p: objective(p, 3), (x.detach(),), (torch.ones_like(x),))
        torch.testing.assert_close(tangent, expected.sum(), rtol=0, atol=1e-10)


@pytest.mark.optional
def test_clustered_split_preserves_cross_device_log_gradient(cuda):
    torch = cuda
    convert = build_backend("cuda", torch.complex128, set_default=False)
    bonds = torch.as_tensor(MODEL["hamiltonian"], device="cuda").requires_grad_()
    direction = torch.linspace(0.1, 0.6, len(bonds), dtype=bonds.dtype, device=bonds.device)

    def objective(values, threshold):
        sim = CoherentCoreSimulator(
            KETS,
            **OPTIONS,
            to_backend=convert,
            hamiltonian=values,
            bath="self-consistent",
            bath_clusters=((0, 1, 2), (4, 5, 6)),
            gpu_min_size=threshold,
            reconstruction="log",
        )
        result = sim.run(SCHEDULE, 0.02)
        if threshold is not None:
            plan = result.info["execution_plan"]
            assert plan["devices_by_size"] == {2: "cpu", 3: str(values.device)}
            assert not plan["concurrent"]
        return result.z_sq

    ref = objective(bonds, None)
    (expected,) = torch.autograd.grad(ref, bonds)
    actual = objective(bonds, 3)
    (grad,) = torch.autograd.grad(actual, bonds)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(grad, expected, rtol=0, atol=1e-11)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(bonds.detach(), direction)
        _, tangent = torch.autograd.forward_ad.unpack_dual(objective(dual, 3))
    torch.testing.assert_close(tangent, direction @ expected, rtol=0, atol=1e-11)


@pytest.mark.optional
def test_small_cpu_budget_streams_each_readout_without_a_worker(cuda, monkeypatch):
    sim = CoherentCoreSimulator(
        "plus",
        **MODEL,
        gpu_min_size=3,
        batch_size=1,
        to_backend=build_backend("cuda", cuda.complex128, set_default=False),
    )
    reads = [0, 1, 4]
    expected = sim.run_trajectory(SCHEDULE, 0.02, read_steps=reads)
    plan = sim.info["execution_plan"]
    assert plan["concurrent"]
    # Allow the host solve but no queue of trajectory readouts.
    limit = plan["estimated_peak_bytes_by_device"]["cpu"] - 1
    monkeypatch.setattr(_planning, "_budget", lambda sim, d: limit if d == "cpu" else None)
    actual = sim.run_trajectory(SCHEDULE, 0.02, read_steps=reads)
    plan = sim.info["execution_plan"]
    assert not plan["concurrent"]
    assert plan["estimated_peak_bytes_by_device"]["cpu"] <= limit
    assert plan["devices_by_size"] == {2: "cpu", 3: sim.backend_device}
    for step in reads:
        cuda.testing.assert_close(
            actual[step].correlation_matrix, expected[step].correlation_matrix
        )


@pytest.mark.optional
def test_only_auto_can_spill_an_over_budget_size(cuda, monkeypatch):
    torch = cuda
    opts = dict(
        **MODEL,
        to_backend=build_backend("cuda", torch.complex128, set_default=False),
        precision="mixed",
        mixed_precision_min_size=3,
        batch_size=1,
    )
    automatic = CoherentCoreSimulator("plus", gpu_min_size="auto", **opts)
    explicit = CoherentCoreSimulator("plus", gpu_min_size=3, **opts)
    device = automatic.backend_device
    limit = explicit.execution_plan(schedule_steps=4)["estimated_peak_bytes_by_device"][device] - 1
    automatic.memory_budget = explicit.memory_budget = limit
    with pytest.raises(MemoryError, match="3-spin"):
        explicit.run(SCHEDULE, 0.02)
    plan = automatic.run(SCHEDULE, 0.02).info["execution_plan"]
    assert plan["spilled_sizes"] == (3,)
    assert plan["devices_by_size"] == {2: "cpu", 3: "cpu"}
    assert plan["estimated_peak_bytes"] <= limit
    # Exhaust the host budget instead. The CUDA model should stay usable.
    monkeypatch.setattr(_planning, "_budget", lambda sim, d: 1 if d == "cpu" else None)
    with pytest.raises(MemoryError, match="2-spin"):
        explicit.execution_plan()
    plan = automatic.execution_plan()
    assert plan["spilled_sizes"] == (2,)
    assert plan["devices_by_size"] == {2: device, 3: device}
