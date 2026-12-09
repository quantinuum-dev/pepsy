"""Backend-native light cones on a 2x3 lattice with periodic row seams."""

from contextlib import nullcontext
from pathlib import Path
import os
import subprocess
import sys

import autoray as ar
import numpy as np
import pytest
import quimb.tensor as qtn

from _mps_test_helpers import _dense_operator_rdm, _dense_qubit_rdm, _evolve_dense_qubits
from pepsy.backends import backend_infer, backend_jax, backend_numpy, backend_torch
from pepsy.fitting import DensityFit
from pepsy.operators import CircuitLightCone, IsingLightCone
from pepsy.optimizers import MpsOptimizer
from pepsy.optimizers.mps import build_mps_reference

pytestmark = pytest.mark.mps

EDGES = ((0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5), (0, 2), (3, 5))
PATCHES = ((5, 3), (1, 4, 0), (2,))


def _backend(backend, dtype):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        return nullcontext(), backend_torch(dtype=getattr(torch, dtype))
    if backend == "jax":
        jax = pytest.importorskip("jax")
        context = jax.enable_x64()
        # Create the converter inside its x64 context too.
        with context:
            convert = backend_jax(dtype=dtype)
        return jax.enable_x64(), convert
    return nullcontext(), backend_numpy(dtype=np.dtype(dtype))


def _gates(ising):
    if ising:
        rx = np.array([[np.cos(.23), -1j * np.sin(.23)], [-1j * np.sin(.23), np.cos(.23)]])
        zz = np.diag(np.exp(.31j * np.array([1., -1., -1., 1.])))
        onsite = [(rx, (i,)) for i in range(6)]
        return onsite + [(zz, edge) for edge in EDGES] + onsite
    rng = np.random.default_rng(151)
    gates = []
    for support in [(0,), *EDGES, (4,)]:
        size = 2 ** len(support)
        gate, _ = np.linalg.qr(rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size)))
        gates.append((gate, support))
    return gates


def _mixed_state():
    first = np.array([[.7, .12j], [-.12j, .3]])
    second = np.array([[.4, .08], [.08, .6]])
    return .65 * qtn.MPO_product_operator([first] * 6) + .35 * qtn.MPO_product_operator([second] * 6)


def _dense_targets(state, gates):
    dense = np.asarray(ar.to_numpy(state.to_dense()), dtype=np.complex128)
    if isinstance(state, qtn.MatrixProductOperator):
        basis = np.eye(64, dtype=complex)
        unitary = np.stack([_evolve_dense_qubits(column, gates, 6) for column in basis.T], axis=1)
        target = unitary @ dense @ unitary.conj().T
        target /= np.trace(target)
        return {patch: _dense_operator_rdm(target, patch, 6) for patch in PATCHES}
    target = _evolve_dense_qubits(dense, gates, 6)
    return {patch: _dense_qubit_rdm(target, patch, 6) for patch in PATCHES}


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize("kind", ["circuit_mps", "ising_mps", "ising_mpo"])
def test_2d_lightcones_match_dense_without_downloading_state(backend, dtype, kind, monkeypatch):
    context, convert = _backend(backend, dtype)
    with context:
        state = (_mixed_state() if kind == "ising_mpo" else
                 qtn.MPS_rand_state(6, 3, dtype="complex128", seed=152))
        state.apply_to_arrays(convert)
        state.exponent = .37
        gates = [(convert(gate), sites) for gate, sites in _gates(kind != "circuit_mps")]
        host_gates = [(np.asarray(ar.to_numpy(gate)), sites) for gate, sites in gates]
        cone = (CircuitLightCone(6, gates, PATCHES, contraction_opt="greedy") if kind == "circuit_mps" else
                IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31, contraction_opt="greedy"))
        snapshots = [np.asarray(ar.to_numpy(t.data)).copy() for t in state]
        expected = _dense_targets(state, host_gates)
        original_numpy = ar.to_numpy

        def no_device_download(value):
            assert ar.infer_backend(value) not in {"torch", "jax"}, "State or RDM copied to NumPy"
            return original_numpy(value)

        with monkeypatch.context() as patcher:
            patcher.setattr(ar, "to_numpy", no_device_download)
            panels = cone(state)
        initial_cache = cone.contraction_cache_info()
        signature = backend_infer(state)
        tolerance = 3e-5 if dtype == "complex64" else 5e-12
        for patch, panel in panels.items():
            assert backend_infer(panel) == signature
            np.testing.assert_allclose(ar.to_numpy(panel), expected[patch], atol=tolerance, rtol=0.)
            np.testing.assert_allclose(np.trace(ar.to_numpy(panel)), 1., atol=tolerance, rtol=0.)
        for tensor, snapshot in zip(state, snapshots):
            np.testing.assert_array_equal(ar.to_numpy(tensor.data), snapshot)

        # Change numerical tensors without changing topology or bond shapes.
        signs = np.array([[1., -1.], [-1., 1.]]) if kind == "ising_mpo" else np.array([1., -1.])
        state[0].modify(data=state[0].data * convert(signs))
        updated = cone(state)
        expected = _dense_targets(state, host_gates)
        for patch, panel in updated.items():
            np.testing.assert_allclose(ar.to_numpy(panel), expected[patch], atol=tolerance, rtol=0.)
        assert cone.contraction_cache_info().misses == initial_cache.misses
        assert cone.contraction_cache_info().hits > initial_cache.hits


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_to_backend_reference_and_density_fit_complete_2d_step(backend):
    pytest.importorskip("jax")  # NumPy fitting also uses the JAX solver.
    context, convert = _backend(backend, "complex128")
    with context:
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=153)
        state.apply_to_arrays(convert)
        adapter = MpsOptimizer(state, [], chi=4, contraction_opt="greedy")
        gates = [(adapter.to_backend(convert(gate)), sites) for gate, sites in _gates(True)]
        targets = CircuitLightCone(6, gates, PATCHES, contraction_opt="greedy")(state)
        reference = build_mps_reference(state, gates, max_bond=4, contraction_opt="greedy")
        fit = DensityFit(2, patches=PATCHES, initial_guess="previous", n_steps=3, contraction_opt="greedy")
        result, info = fit.run(state, rdm_targets=targets, global_target=reference, return_info=True)
        assert backend_infer(result) == backend_infer(state) == backend_infer(reference)
        assert result.max_bond() <= 2 and reference.max_bond() <= 4
        assert info["loss"] < info["initial_loss"]
        vector = np.asarray(ar.to_numpy(result.to_dense())).ravel()
        expected = np.mean([np.linalg.norm(_dense_qubit_rdm(vector, p, 6) - ar.to_numpy(targets[p])) ** 2
                            for p in PATCHES])
        assert info["density_error"] == pytest.approx(expected, abs=2e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_to_backend_density_mpo_fit_uses_native_2d_targets(backend, monkeypatch):
    pytest.importorskip("jax")
    context, convert = _backend(backend, "complex128")
    with context:
        state = _mixed_state()
        state.apply_to_arrays(convert)
        cone = IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31, contraction_opt="greedy")
        targets = cone(state)
        target_ids = {id(panel) for panel in targets.values()}
        to_numpy = ar.to_numpy

        def check_no_download(value):
            assert ar.infer_backend(value) == "numpy" or id(value) not in target_ids
            return to_numpy(value)

        with monkeypatch.context() as patcher:
            patcher.setattr(ar, "to_numpy", check_no_download)
            result, info = DensityFit(2, patches=PATCHES, n_steps=3, initial_guess="previous",
                                      contraction_opt="greedy").run(state, rdm_targets=targets, return_info=True)
        assert backend_infer(result) == backend_infer(state)
        dense = ar.to_numpy(result.to_dense())
        np.testing.assert_allclose(dense, dense.conj().T, atol=2e-12)
        np.testing.assert_allclose(np.trace(dense), 1., atol=2e-12)
        expected = np.mean([np.linalg.norm(_dense_operator_rdm(dense, p, 6) - ar.to_numpy(targets[p])) ** 2
                            for p in PATCHES])
        assert info["density_error"] == pytest.approx(expected, abs=2e-12)
        assert info["density_error"] < info["initial_density_error"]


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_affordable_2d_evolution_mpo_and_separate_reference(backend):
    pytest.importorskip("jax")
    context, convert = _backend(backend, "complex128")
    with context:
        gates = _gates(True)
        basis = np.eye(64, dtype=complex)
        unitary = np.stack([_evolve_dense_qubits(column, gates, 6) for column in basis.T], axis=1)
        operator = qtn.MatrixProductOperator.from_dense(unitary, dims=[2] * 6, cutoff=1e-13)
        operator.apply_to_arrays(convert)
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=158)
        state.apply_to_arrays(convert)
        targets = _dense_targets(state, gates)
        reference = build_mps_reference(state, mpo=operator, max_bond=4, contraction_opt="greedy")
        result, info = DensityFit(2, patches=PATCHES, initial_guess="previous", n_steps=0,
                                  contraction_opt="greedy").run(state, operator, global_target=reference,
                                                                 return_info=True)
        assert backend_infer(result) == backend_infer(state) == backend_infer(reference)
        assert info["local_target_source"] == "evolution_mpo"
        assert info["global_target_source"] == "supplied_reference"
        vector = np.asarray(ar.to_numpy(result.to_dense())).ravel()
        expected = np.mean([np.linalg.norm(_dense_qubit_rdm(vector, p, 6) - targets[p]) ** 2 for p in PATCHES])
        assert info["density_error"] == pytest.approx(expected, abs=2e-11)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("kind", ["mps", "mpo"])
def test_real_states_keep_complex_ising_phases_on_their_backend(backend, kind):
    context, convert = _backend(backend, "float32")
    with context:
        state = (qtn.MPS_computational_state("000000", dtype="float32") if kind == "mps" else
                 qtn.MPO_product_operator([np.diag([.8, .2]).astype("float32")] * 6))
        state.apply_to_arrays(convert)
        expected = _dense_targets(state, _gates(True))
        panels = IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31,
                               contraction_opt="greedy")(state)
        signature = backend_infer(state)
        assert signature["dtype"] == "float32"
        for patch, panel in panels.items():
            info = backend_infer(panel)
            assert info["backend"] == backend and info["device"] == signature["device"]
            assert info["dtype"] == "complex64"
            np.testing.assert_allclose(ar.to_numpy(panel), expected[patch], atol=3e-5, rtol=0.)
        assert max(np.max(np.abs(ar.to_numpy(panel).imag)) for panel in panels.values()) > .01
        assert backend_infer(state) == signature


@pytest.mark.parametrize("kind", ["circuit_mps", "ising_mps", "ising_mpo"])
def test_one_lightcone_plan_can_switch_array_backends(kind):
    gates = _gates(kind != "circuit_mps")
    cone = (CircuitLightCone(6, gates, PATCHES, contraction_opt="greedy") if kind == "circuit_mps" else
            IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31, contraction_opt="greedy"))
    state = (_mixed_state() if kind == "ising_mpo" else
             qtn.MPS_rand_state(6, 2, dtype="complex128", seed=155))
    expected = _dense_targets(state, gates)
    for backend in ("numpy", "torch", "jax", "numpy"):
        context, convert = _backend(backend, "complex128")
        with context:
            candidate = state.copy()
            candidate.apply_to_arrays(convert)
            for patch, panel in cone(candidate).items():
                assert ar.infer_backend(panel) == backend
                np.testing.assert_allclose(ar.to_numpy(panel), expected[patch], atol=5e-12, rtol=0.)


def test_jax_nondefault_device_kept_through_2d_fitting():
    jax = pytest.importorskip("jax")
    if len(jax.devices("cpu")) < 2:
        pytest.skip("Requires two logical CPU devices; set XLA_FLAGS=--xla_force_host_platform_device_count=2")
    with jax.enable_x64():
        device = jax.devices("cpu")[1]
        convert = backend_jax(device=device, dtype="complex128")
        state = qtn.MPS_rand_state(6, 2, dtype="complex128", seed=156)
        state.apply_to_arrays(convert)
        gates = [(convert(gate), sites) for gate, sites in _gates(True)]
        cone = IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31, contraction_opt="greedy")
        params, skeleton = qtn.pack(state)
        targets = jax.jit(lambda arrays: cone(qtn.unpack(arrays, skeleton)))(params)
        for patch, eager in cone(state).items():
            np.testing.assert_allclose(ar.to_numpy(targets[patch]), ar.to_numpy(eager), atol=2e-12)
        assert all(panel.devices() == {device} for panel in targets.values())
        reference = build_mps_reference(state, gates, max_bond=4, contraction_opt="greedy")
        result = DensityFit(2, patches=PATCHES, n_steps=2, initial_guess="previous",
                             contraction_opt="greedy").run(state, rdm_targets=targets, global_target=reference)
        assert all(tensor.data.devices() == {device} for tensor in reference)
        assert all(tensor.data.devices() == {device} for tensor in result)


def test_jax_backend_initializes_native_stop_gradient():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        convert = backend_jax(dtype="float64")
        value = convert(2.)
        derivative = jax.jit(jax.grad(lambda x: ar.do("stop_gradient", x) ** 2))(value)
        assert float(derivative) == 0.


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("route", ["factory", "optimizer_identity"])
def test_backend_workflow_in_fresh_process(backend, route):
    pytest.importorskip(backend)
    script = r'''
from contextlib import nullcontext
import sys
import numpy as np
import autoray as ar
import quimb.tensor as qtn
from pepsy.backends import backend_torch, backend_jax
from pepsy.operators import CircuitLightCone
from pepsy.optimizers import MpsOptimizer
from pepsy.optimizers.mps import build_mps_reference
from pepsy.fitting import DensityFit

backend, route = sys.argv[1:]
context = nullcontext()
if backend == "jax":
    import jax
    import jax.numpy as jnp
    context = jax.enable_x64()
else:
    import torch
with context:
    if route == "factory":
        convert = (backend_jax(dtype="complex128") if backend == "jax" else
                   backend_torch(dtype=torch.complex128))
    else:
        convert = jnp.asarray if backend == "jax" else lambda x: torch.as_tensor(x, dtype=torch.complex128)
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=157)
    state.apply_to_arrays(convert)
    gate = convert(np.array([[1,0,0,0], [0,1,0,0], [0,0,0,1], [0,0,1,0]], dtype=complex))
    if route == "optimizer_identity":
        optimizer = MpsOptimizer(state, [], chi=4, contraction_opt="greedy")
        assert optimizer.to_backend(gate) is gate
        optimizer.set_gates([(gate, (0, 2))])
        optimizer.run()
        assert abs(float(abs(optimizer.p.norm())) - 1.) < 1e-12
    else:
        assert ar.do("stop_gradient", gate).dtype == gate.dtype
        gates = [(gate, (0, 2))]
        patches = ((0, 2), (1, 3))
        targets = CircuitLightCone(4, gates, patches, contraction_opt="greedy")(state)
        reference = build_mps_reference(state, gates, max_bond=4, contraction_opt="greedy")
        result = DensityFit(2, patches=patches, initial_guess="previous", n_steps=1,
                             contraction_opt="greedy").run(state, rdm_targets=targets, global_target=reference)
        assert all(ar.infer_backend(t.data) == backend for t in result)
'''
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run([sys.executable, "-c", script, backend, route], cwd=root,
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("kind", ["circuit_mps", "ising_mps", "ising_mpo"])
def test_lightcone_state_gradients_and_jax_jit(backend, kind):
    context, convert = _backend(backend, "complex128")
    with context:
        state = (_mixed_state() if kind == "ising_mpo" else
                 qtn.MPS_rand_state(6, 2, dtype="complex128", seed=154))
        state.apply_to_arrays(convert)
        gates = [(convert(gate), sites) for gate, sites in _gates(kind != "circuit_mps")]
        cone = (CircuitLightCone(6, gates, PATCHES, contraction_opt="greedy") if kind == "circuit_mps" else
                IsingLightCone(6, EDGES, PATCHES, x_angle=.23, zz_angle=-.31, contraction_opt="greedy"))
        base = state[0].data
        weights = convert(np.array([[.2, .1], [.1, -.3]]) if kind == "ising_mpo" else
                          np.linspace(-.3, .4, base.size if backend != "torch" else base.numel()).reshape(base.shape))

        def objective(theta):
            candidate = state.copy()
            candidate[0].modify(data=base * (1 + theta * weights))
            panel = cone(candidate)[PATCHES[0]]
            return ar.do("sum", (panel.conj() * panel).real)

        if backend == "torch":
            import torch

            theta = torch.tensor(.07, dtype=torch.float64, requires_grad=True)
            derivative, = torch.autograd.grad(objective(theta), theta)
            actual = derivative.item()
        else:
            import jax
            import jax.numpy as jnp

            evaluate = jax.jit(jax.value_and_grad(objective))
            _, derivative = evaluate(jnp.asarray(.07))
            actual = float(derivative)
            # A second numerical input must reuse the compiled expression safely.
            assert np.isfinite(float(evaluate(jnp.asarray(.08))[0]))
        step = 1e-5
        expected = float((objective(.07 + step) - objective(.07 - step)) / (2 * step))
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-6)
