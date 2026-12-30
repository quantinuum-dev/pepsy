"""Physical, graded, and scaled open-MPO trace conventions."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.tensors import Fermion, ps_to_mpo, trace_mpo


@pytest.mark.parametrize("spinful", [True, False])
@pytest.mark.parametrize("length", [1, 3])
def test_odd_fock_projector_has_unit_trace_and_keeps_identity(spinful, length):
    pytest.importorskip("symmray")
    model = Fermion(spinful=spinful, symmetry="U1")
    identity = model.observable("identity")
    occupied = (0, 1) if spinful else 1
    rho = ps_to_mpo(length, fermion=model, occupations=[occupied] + [0] * (length - 1))
    assert trace_mpo(rho) == pytest.approx(1.0)
    assert trace_mpo(rho, model.observable("number"), 0) == pytest.approx(1.0)
    np.testing.assert_array_equal(identity.to_dense(), np.eye(4 if spinful else 2))
    assert all(t.data.charge == 0 and t.data.fermionic for t in rho)
    for tensor in rho:
        tensor.transpose_(*reversed(tensor.inds))
    assert trace_mpo(rho) == pytest.approx(1.0)
    rho.exponent = 2
    assert trace_mpo(rho) == pytest.approx(100)
    assert trace_mpo(rho, identity, 0, normalize=True) == pytest.approx(1)
    rho.exponent = 400
    assert trace_mpo(rho, identity, 0, normalize=True) == pytest.approx(1)


def test_trace_dense_nonhermitian_reversed_support_and_gradient():
    torch = pytest.importorskip("torch")
    a = np.array([[2, 1j], [1, 3]])
    b = np.array([[0, 2], [1j, 1]])
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    rho = qtn.MPO_product_operator([a, np.eye(2), b])
    rho.apply_to_arrays(lambda v: torch.tensor(v, dtype=torch.complex128, requires_grad=True))
    gate = torch.tensor(np.kron(x, z), dtype=torch.complex128)
    value = trace_mpo(rho, gate, (2, 0))
    expected = np.trace(x @ b) * np.trace(z @ a) * 2
    assert value.item() == pytest.approx(expected)
    value.imag.backward()
    assert all(t.data.grad is not None for t in rho)


def test_native_mpo_backend_and_input_errors():
    torch = pytest.importorskip("torch")
    pytest.importorskip("symmray")
    from pepsy.backends import backend_torch

    model = Fermion(to_backend=backend_torch("cpu", dtype=torch.complex128))
    rho = ps_to_mpo(2, fermion=model)
    assert trace_mpo(rho).dtype == torch.complex128
    with pytest.raises(TypeError, match="grading"):
        trace_mpo(rho, np.eye(4), 0)
    with pytest.raises(ValueError, match="distinct"):
        trace_mpo(rho, model.hopping_operator(), (1, 1))
    with pytest.raises(ValueError, match="open bond-one"):
        ps_to_mpo(2, fermion=model, chi=2)
    with pytest.raises(ValueError, match="occupations"):
        ps_to_mpo(2, fermion=model, occupations={0: 1})
    with pytest.raises(ValueError, match="occupations"):
        ps_to_mpo(2, fermion=model, occupations={False: 1, True: 0})
    with pytest.raises(ValueError, match="require fermion"):
        ps_to_mpo(2, occupations=[1, 0])
    zero = qtn.MPO_product_operator([np.diag([1, -1]), np.eye(2)])
    with pytest.raises(ValueError, match="zero trace"):
        trace_mpo(zero, np.eye(2), 0, normalize=True)
