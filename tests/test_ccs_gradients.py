"""Torch derivatives of coherent-core observables against NumPy central differences."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import CoherentCoreSimulator

pytestmark = pytest.mark.optional


@pytest.fixture(params=["cpu", "cuda"])
def check_gradients(request):
    torch = pytest.importorskip("torch")
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    convert = build_backend(device, torch.complex128, set_default=False)
    numpy_convert = backend_numpy(np.complex128)

    def check(observable, values):
        point = np.asarray(values, dtype=np.float64)
        params = torch.tensor(point, device=device, requires_grad=True)
        result = observable(torch, params, convert)
        (actual,) = torch.autograd.grad(result, params)

        def reference(x):
            return observable(np, x, numpy_convert)

        assert result.item() == pytest.approx(reference(point), abs=2e-12, rel=0)
        step = 1e-6
        expected = [
            (reference(point + d) - reference(point - d)) / (2 * step)
            for d in step * np.eye(len(point))
        ]
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-6, atol=2e-9)
        return actual

    return check


def _product(xp, angles):
    return xp.stack((xp.cos(angles), 1j * xp.sin(angles)), axis=1)


def test_trainable_identity_and_product_mps_keep_off_diagonal_derivatives(check_gradients):
    def readout(xp, x, convert):
        psi = qtn.MPS_product_state(tuple(_product(xp, x[:2])))
        c, s = xp.cos(x[2] / 2), -1j * xp.sin(x[2] / 2)
        gate = xp.stack((c, s, s, c)).reshape(2, 2)
        sim = CoherentCoreSimulator(psi, [(gate, 0)], core_size=2, to_backend=convert)
        return sim.run().z[0]

    # RX(0) is diagonal, but the derivative of RX at zero is off diagonal.
    grad = check_gradients(readout, [0.46, -0.38, 0.0])
    assert grad[2].item() == pytest.approx(np.sin(0.92), abs=1e-13)


@pytest.mark.parametrize("bath", ["isolated", "mean-field", "self-consistent", "conditional"])
def test_schedule_state_bond_and_field_gradients(check_gradients, bath):
    graph = ClusterLattice(3, ((0, 1), (1, 2), (2, 0)))

    def readout(xp, x, convert):
        # The third bond crosses both cuts and the middle spin is subtracted.
        model = CoherentCoreSimulator(
            _product(xp, x[:3]),
            lattice=graph,
            regions=[(0, 1), (1, 2)],
            core_size=2,
            hamiltonian=x[3:6],
            bath=bath,
            to_backend=convert,
            reconstruction="linear",
        )
        times = xp.stack((0 * x[6], 0 * x[7] + 0.15))
        schedule = xp.stack((times, x[6:8], x[8:10]), axis=1)
        result = model.run(schedule, dt=0.05)
        return result.z_mag + result.z_sq

    grad = check_gradients(readout, [0.58, -0.41, 0.84, 0.41, -0.52, 0.63, 0.72, 0.23, 0.29, 1.1])
    if bath != "isolated":
        assert abs(grad[5]) > 1e-5


@pytest.mark.parametrize("reconstruction", ["inverse", "log"])
def test_nonlocal_reconstruction_and_live_bath_gradients(check_gradients, reconstruction):
    def readout(xp, x, convert):
        # No region contains both endpoints of this RZZ gate. Only mean
        # fields transport its effect, including across run boundaries.
        sim = CoherentCoreSimulator(
            _product(xp, x[:3]),
            [("rzz", x[3], 2, 0), ("rx", 0.47, 2), ("ry", 0.62, 0), ("rzz", x[4], 0, 1)],
            core_size=2,
            bath="self-consistent",
            to_backend=convert,
            reconstruction=reconstruction,
        )
        sim.run()
        result = sim.run()
        return result.correlation_matrix[0, 2]

    grad = check_gradients(readout, [0.58, -0.41, 0.84, 4 * np.pi + 0.31, -0.62])
    assert abs(grad[3]) > 1e-5


def test_zero_frozen_field_still_has_nonzero_derivative(check_gradients):
    graph = ClusterLattice(2, ((0, 1),))

    def readout(xp, x, convert):
        sim = CoherentCoreSimulator(
            "plus",
            lattice=graph,
            core_size=1,
            bath="mean-field",
            bath_magnetization=x,
            hamiltonian=-0.7,
            to_backend=convert,
        )
        return sim.run([(0.0, 1.0, 0.5), (0.2, 0.7, 0.9)], dt=0.05).z_mag

    grad = check_gradients(readout, [0.0, 0.0])
    assert abs(grad[0]) > 0.1


@pytest.mark.parametrize("batch_size", [1, "auto"])
def test_conditional_zero_crossing_with_unequal_boundary_degrees(check_gradients, batch_size):
    # Only the first row has a shared exterior spin. The last row's first
    # site has no exterior, so a padded energy must have zero derivative.
    graph = ClusterLattice(6, ((0, 2), (1, 2), (0, 1), (2, 3), (3, 5), (4, 5)))

    def readout(xp, x, convert):
        sim = CoherentCoreSimulator(
            _product(xp, x[:6]),
            lattice=graph,
            regions=[(0, 1), (2, 3), (4, 5)],
            core_size=2,
            bath="conditional",
            batch_size=batch_size,
            cuda_fusion=False,
            hamiltonian=[0.41, -0.59, 0.33, 0.26, 0.47, -0.56],
            to_backend=convert,
        )
        zero = 0 * x[6]
        rows = [
            (zero, x[6], zero + 0.5),
            (zero + 0.125, x[6], zero + 0.5),
            (zero + 0.25, zero + 0.8, zero + 0.7),
        ]
        return sim.run(xp.stack([xp.stack(r) for r in rows]), dt=0.125).z_mag

    check_gradients(readout, [0.58, -0.41, 0.84, -0.21, 0.76, 0.34, 0.0])
