"""Precision, device selection and charge checks for the exact-sector solver."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator
from pepsy.optimizers.ccs import _fermion_sector as sectors


_INITIAL = ((1, 0), (0, 1), (1, 0), (0, 0))


def _chain(**options):
    return FermionicCoreSimulator(_INITIAL, core_size=3, t=1, U=-2, formula="mirrored", **options)


def _assert_matches(result, reference, tol):
    for name in ("occupations", "joint_occupations"):
        values = getattr(result, name)
        assert isinstance(values, np.ndarray) and values.dtype == np.float64
        np.testing.assert_allclose(values, getattr(reference, name), atol=tol, rtol=0)


def test_mixed_precision_signed_cover_and_fixed_parent(monkeypatch):
    reference = _chain()
    sim = _chain(dtype=np.complex64)
    assert sim.backend_info()["dtype"] == "complex64"
    assert sim.statevector_bytes * 2 == reference.statevector_bytes
    reads = [0, 1, 3, 24]
    expected = reference.run_trajectory(0.37, steps=24, read_steps=reads)
    prepare = sectors._prepare

    def check_storage(circuit, xp, dtype, bath=None):
        state, phase, layers, up, down = prepare(circuit, xp, dtype, bath)
        assert state.dtype == phase.dtype == np.complex64
        for layer in layers:
            for _, (_, _, diagonal, coeff) in layer:
                assert diagonal.dtype == np.float32 and coeff.dtype == np.complex64
        return state, phase, layers, up, down

    with monkeypatch.context() as mp:
        mp.setattr(sectors, "_prepare", check_storage)
        series = sim.run_trajectory(0.37, steps=24, read_steps=reads)
        mobile = sim.run_spin_bath(0.37, steps=3)
    _assert_matches(mobile[3], reference.run_spin_bath(0.37, steps=3)[3], 2e-6)
    for k in reads:
        assert series[k].info["dtype"] == "complex64"
        _assert_matches(series[k], expected[k], 2e-6)
        np.testing.assert_allclose(
            series[k].occupations.reshape(-1, 2).sum(0), (2, 1), atol=2e-14, rtol=0
        )
    # Normalizing probabilities within a region must preserve signed cover defects.
    assert series[3].diagnostics()["min_pair_probability"] < 0
    for order in (1, 2):
        actual = sim.run_parent(0.37, (1, 2), steps=3, bath_order=order)
        exact = reference.run_parent(0.37, (1, 2), steps=3, bath_order=order)
        assert actual.info["statevector_bytes"] * 2 == exact.info["statevector_bytes"]
        _assert_matches(actual, exact, 1e-6)
    with pytest.raises(ValueError, match="max_sector_size"):
        _chain(dtype="complex64", max_sector_size=9).run_parent(0.3, (1, 2), bath_order=2)


def test_invalid_precision_and_zero_norm():
    for dtype in ("float32", "float64", "int64", "complex17", None):
        with pytest.raises(ValueError, match="dtype"):
            _chain(dtype=dtype)
    with pytest.raises(FloatingPointError, match="norm"):
        sectors._moments(np.zeros((1, 1), dtype=np.complex64), np.ones((1, 1)), np.ones((1, 1)))


@pytest.mark.integration
def test_in_place_rotations_match_vectorized_reference_on_both_spin_axes(monkeypatch):
    # More than 2**18 amplitudes triggers the optional Numba path. Unequal
    # spin populations exercise different strides for the transposed ket.
    initial = [(0, 1), (1, 0)] * 5 + [(0, 1), (0, 0)]
    options = dict(core_size=12, t=1, U=-2, formula="mirrored", peierls_angle=0.31)
    model = FermionicCoreSimulator(initial, **options)
    with monkeypatch.context() as mp:
        mp.setattr(sectors, "_rotation_kernel", lambda: sectors._rotate)
        reference = model.run(0.2, steps=2)
    _assert_matches(model.run(0.2, steps=2), reference, 2e-13)
    single = FermionicCoreSimulator(initial, dtype="complex64", **options)
    _assert_matches(single.run(0.2, steps=2), reference, 1e-6)


def test_no_implicit_device_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    _chain(dtype="complex64").run(0.2)
    with pytest.raises(ImportError, match="CuPy"):
        _chain(device="cuda")
    for device in ("cuda:-1", "cuda:", "gpu", "cpu:0"):
        with pytest.raises(ValueError, match="device"):
            _chain(device=device)
    runtime = SimpleNamespace(getDeviceCount=lambda: 0, is_hip=False)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    with pytest.raises(RuntimeError, match="available CUDA"):
        _chain(device="cuda")
    runtime.getDeviceCount = lambda: 1
    with pytest.raises(ValueError, match="outside"):
        _chain(device="cuda:1")


@pytest.mark.optional
@pytest.mark.parametrize("dtype,tol", [("complex64", 1e-6), ("complex128", 5e-14)])
def test_cuda_sector_matches_cpu_double(monkeypatch, dtype, tol):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount() or cp.cuda.runtime.is_hip:
            pytest.skip("Requires a CUDA device")
    except RuntimeError:
        pytest.skip("CUDA runtime unavailable")
    current = cp.cuda.runtime.getDevice()
    device = f"cuda:{current}"
    assert sectors.validate_execution("cuda", dtype) == (device, dtype)
    # Unequal sector sizes, a nonlocal edge and complex phases test the
    # transposed view, determinant parity and conjugate update together.
    options = dict(
        lattice=ClusterLattice(4, ((2, 1), (1, 0), (2, 3), (0, 3))),
        core_size=4,
        t=1.1,
        U=[1.3, 0, 0.7, -1.2],
        peierls_angle=[0.35, 0.17, 0, -0.25],
    )
    reference = FermionicCoreSimulator(_INITIAL, **options).run(0.43, steps=5)
    parent = _chain().run_parent(0.37, (1, 2), steps=3, bath_order=1)
    moments = sectors._moments

    def check_device(state, up, down, xp):
        assert xp is cp and state.device.id == current and state.dtype == np.dtype(dtype)
        mean, joint = moments(state, up, down, xp)
        assert isinstance(mean, np.ndarray) and isinstance(joint, np.ndarray)
        assert mean.dtype == joint.dtype == np.float64
        return mean, joint

    monkeypatch.setattr(sectors, "_moments", check_device)
    with cp.cuda.Stream(non_blocking=True):
        sim = FermionicCoreSimulator(_INITIAL, device=device, dtype=dtype, **options)
        assert sim.backend_info() == dict(backend="cupy", device=device, dtype=dtype)
        series = sim.run_trajectory(0.43, steps=5, read_steps=[0, 2, 5])
        np.testing.assert_array_equal(series[0].occupations, np.ravel(_INITIAL))
        _assert_matches(series[5], reference, tol)
        np.testing.assert_allclose(series[5].diagnostics()["number_variances"], 0, atol=5e-14)
        chain = _chain(device="cuda", dtype=dtype)
        _assert_matches(chain.run_parent(0.37, (1, 2), steps=3, bath_order=1), parent, tol)
        filled = ((1, 0),) * 4
        frozen = FermionicCoreSimulator(filled, device=device, dtype=dtype, **options)
        np.testing.assert_array_equal(frozen.run(0.2).occupations, np.ravel(filled))
    assert cp.cuda.runtime.getDevice() == current
