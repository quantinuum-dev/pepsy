"""Shared small reference builders for MPS regression tests."""


import autoray as ar
import numpy as np
import quimb.tensor as qtn


def _assert_canonical_center(state, center):
    for site in range(state.L):
        tensor = state[site]
        if site == center:
            np.testing.assert_allclose(np.linalg.norm(ar.to_numpy(tensor.data)), 1., atol=2e-12)
            continue
        neighbor = site + (1 if site < center else -1)
        bond = state.bond(site, neighbor)
        matrix = ar.to_numpy(tensor.transpose(*[ix for ix in tensor.inds if ix != bond], bond).data)
        matrix = matrix.reshape(-1, matrix.shape[-1])
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=2e-12)


def _evolve_dense_qubits(vector, gates, length):
    """Apply ordered qubit gates without tensor-network compression."""
    vector = vector.reshape(-1)
    for gate, sites in gates:
        rest = tuple(i for i in range(length) if i not in sites)
        order = tuple(sites) + rest
        block = vector.reshape((2,) * length).transpose(order).reshape(2 ** len(sites), -1)
        vector = (gate.reshape(2 ** len(sites), -1) @ block).reshape((2,) * length)
        vector = vector.transpose(np.argsort(order)).reshape(-1)
    return vector / np.linalg.norm(vector)


def _dense_qubit_rdm(vector, patch, length):
    """Form an ordered patch RDM from a possibly unnormalized state vector."""
    order = patch + tuple(i for i in range(length) if i not in patch)
    block = vector.reshape((2,) * length).transpose(order).reshape(2 ** len(patch), -1)
    return block @ block.conj().T / np.vdot(vector, vector).real


def _dense_operator_rdm(matrix, patch, length):
    """Trace an operator densely, retaining the declared patch order."""
    order = patch + tuple(i for i in range(length) if i not in patch)
    axes = order + tuple(i + length for i in order)
    block = matrix.reshape((2,) * (2 * length)).transpose(axes)
    size, rest = 2 ** len(patch), 2 ** (length - len(patch))
    return np.trace(block.reshape(size, rest, size, rest), axis1=1, axis2=3)


def _non_unitary_entangling_gate():
    """Return a small two-site filter that creates entanglement from |++>."""
    return np.diag([1.0, 0.5, 0.5, 2.0]).astype(complex)


def _two_branch_flip_submpo(*, L, sites, targets, w0=0.7, w1=0.3):
    """Return ``w0 * I + w1 * prod(X_targets)`` as a sparse-site MPO."""
    eye = np.eye(2, dtype=np.complex128)
    flip = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sites = tuple(sites)
    targets = set(targets)
    branch0 = [eye.copy() for _site in sites]
    branch1 = [flip.copy() if site in targets else eye.copy() for site in sites]
    branch0[0] *= w0
    branch1[0] *= w1
    mpo0 = qtn.MPO_product_operator(
        branch0,
        sites=sites,
        L=L,
        upper_ind_id="k{}",
        lower_ind_id="b{}",
    )
    mpo1 = qtn.MPO_product_operator(
        branch1,
        sites=sites,
        L=L,
        upper_ind_id="k{}",
        lower_ind_id="b{}",
    )
    return mpo0.add_MPO(mpo1)


def _mps_data_norm(mps):
    """Return the MPS norm without its stored global exponent."""
    mps_data = mps.copy()
    mps_data.exponent = 0.0
    return mps_data.norm()
