"""Compare Gaugy's ordered BCH MPO to independent dense splittings."""

from itertools import combinations

import numpy as np
import pytest
import quimb as qu
import quimb.tensor as qtn
from scipy.linalg import expm, logm

from pepsy.interop import bch_hamiltonian_mpo
from pepsy.operators import PauliMPO


pytestmark = [pytest.mark.optional, pytest.mark.integration, pytest.mark.mps]


@pytest.mark.parametrize("symmetric", [False, True])
def test_bch_hamiltonian_mpo_order_and_time(symmetric):
    gaugy = pytest.importorskip("gaugy")
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    a = .7 * np.kron(x, np.eye(2)) + .2 * np.eye(4)
    b = 1.1 * np.kron(z, z)
    ax = gaugy.PauliExponential.from_pauli_terms(
        [((0,), "X", .7), ((0,), "I", .2)], prefactor=-.5j if symmetric else -1j,
    )
    bz = gaugy.PauliExponential.from_pauli_terms([((1, 0), "ZZ", 1.1)], prefactor=-1j)
    tail = gaugy.PauliExponential(ax.terms, prefactor=-.3j)
    factors = (ax, bz, ax if symmetric else tail)

    errors = []
    for dt in (.04, .02):
        effective = bch_hamiltonian_mpo(factors, 2, dt=dt).to_dense()
        step = expm((-0.5j if symmetric else -.3j) * dt * a) @ expm(-1j * dt * b) @ expm(ax.prefactor * dt * a)
        np.testing.assert_allclose(effective, effective.conj().T, atol=1e-13)
        errors.append(np.linalg.norm(1j * logm(step) / dt - effective))
    assert errors[0] / errors[1] == pytest.approx(16. if symmetric else 8., rel=.025)


def test_bch_hamiltonian_mpo_matches_digital_magnetism_eq_s17():
    gaugy = pytest.importorskip("gaugy")
    nsites, dt, j, h = 16, .25, -1., 2.
    edges = tuple((4 * x + y, 4 * ((x + dx) % 4) + (y + dy) % 4)
                  for x in range(4) for y in range(4) for dx, dy in ((1, 0), (0, 1)))
    x_terms = [((site,), "X", h) for site in range(nsites)]
    zz_terms = [(edge, "ZZ", j) for edge in edges]
    x_half = gaugy.PauliExponential.from_pauli_terms(x_terms, prefactor=-.5j)
    zz = gaugy.PauliExponential.from_pauli_terms(zz_terms, prefactor=-1j)
    factors = (x_half, zz, x_half)
    raw = bch_hamiltonian_mpo(factors, nsites, dt=dt, edges=edges, compression_cutoff=None)
    mpo = bch_hamiltonian_mpo(factors, nsites, dt=dt, edges=edges, estimate_compression_error=True)

    # Independent coefficients from the paper, including the periodic seams.
    expected = [(h - 4 * dt**2 * j**2 * h / 3, (site,), "X") for site in range(nsites)]
    for edge in edges:
        expected.extend(((j + dt**2 * h**2 * j / 3, edge, "ZZ"), (-dt**2 * h**2 * j / 3, edge, "YY")))
    for center in range(nsites):
        neighbors = {b if a == center else a for a, b in edges if center in (a, b)}
        expected.extend((-2 * dt**2 * h * j**2 / 3, (a, center, b), "ZXZ")
                        for a, b in combinations(sorted(neighbors), 2))
    actual = {word: value for value, word in raw.pepsy_pauli_mpo.terms}
    reference = {word: value for value, word in PauliMPO.from_terms(nsites, expected).terms}
    assert actual == pytest.approx(reference, rel=1e-13)

    # The coefficient matrix in a product Pauli basis has the same rank
    # as the operator Schmidt matrix, including its purely local terms.
    ranks = []
    for cut in range(1, nsites):
        left = {word: i for i, word in enumerate(sorted({word[:cut] for word in reference}))}
        right = {word: i for i, word in enumerate(sorted({word[cut:] for word in reference}))}
        coefficients = np.zeros((len(left), len(right)), dtype=complex)
        for word, value in reference.items():
            coefficients[left[word[:cut]], right[word[cut:]]] = value
        ranks.append(np.linalg.matrix_rank(coefficients))
    assert mpo.bond_sizes() == ranks
    assert mpo.max_bond() < raw.max_bond()
    report = mpo.pepsy_numerical_compression_report
    assert abs(report.operator_frobenius_relative_error) < 1e-12

    rng = np.random.default_rng(17)
    kets = rng.normal(size=(nsites, 2)) + 1j * rng.normal(size=(nsites, 2))
    kets /= np.linalg.norm(kets, axis=1, keepdims=True)
    means = {letter: np.einsum("si,ij,sj->s", kets.conj(), qu.pauli(letter), kets) for letter in "IXYZ"}
    energy = sum(value * np.prod([means[letter][site] for site, letter in enumerate(word)])
                 for word, value in reference.items())
    state = qtn.MPS_product_state(kets)
    assert qtn.expec_TN_1D(state.H, mpo, state) == pytest.approx(energy, abs=1e-12)
