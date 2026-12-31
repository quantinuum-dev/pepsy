"""Independent physical checks for scheduled damping and 2D DMT."""

from functools import reduce
from itertools import product

import autoray as ar
import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import PauliDampingMPO, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import MpoOptimizer, PauliDMT
from test_mpo_daoe import damp_dense
from test_mpo_dmt_replay import dense, embed, gate, marginal, mixture


def _fractions(rho, n):
    matrices = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1.0, -1.0]),
    ]
    mass = np.zeros(n + 1)
    for word in product(range(4), repeat=n):
        string = reduce(np.kron, [matrices[i] for i in word])
        mass[sum(i != 0 for i in word)] += abs(np.vdot(string, rho)) ** 2
    return mass / mass.sum()


def _zero(n, alpha=1.0, convert=np.asarray):
    core = convert(np.array([0.5, 0.0, 0.0, 0.5 * alpha])[None, None])
    return PauliMPO.from_pauli_cores([core] * n)


@pytest.mark.parametrize("alpha", [1.0, 0.35])
@pytest.mark.parametrize("every,positions", [(None, (3, 6)), (2, (2, 4, 6)), (4, (4,))])
def test_native_damping_keeps_physical_metric_across_repeated_periods(alpha, every, positions):
    queue = [(gate(4), (3, 0)), (np.diag([1.0, 1j]), (1,)), (gate(5), (1, 2))]
    corners = square_lattice_dmt_regions(2, 2, region_shape="L")
    driver = PauliDMT(
        _zero(4, alpha),
        queue,
        max_bond=16,
        regions=corners,
        pauli_weight=alpha,
        check_regions=True,
        rdm_check_every=1,
        diagnostic_regions=corners,
    )
    damping = PauliDampingMPO(4, 1, 0.35)
    actual = driver.run(steps=2, daoe=damping, daoe_every=every, daoe_diagnostics=True)
    assert all(ar.get_dtype_name(a) == "float64" for a in actual.to_pauli_cores())
    events = driver.get_daoe_reports()
    assert tuple(e["after_gate"] for e in events) == positions
    assert driver.summary.gates == driver.summary.samples == 6 + len(events)
    assert driver.time == 0.0
    rho = np.zeros((16, 16), complex)
    rho[0, 0] = 1.0
    for i, (g, support) in enumerate(queue * 2, 1):
        u = embed(g, support, 4)
        rho = u @ rho @ u.conj().T
        if i in positions:
            event = events[positions.index(i)]
            filtered = damp_dense(rho, damping)
            np.testing.assert_allclose(
                event["weight_fractions_before"], _fractions(rho, 4), atol=1.0e-11
            )
            np.testing.assert_allclose(
                event["weight_fractions_after"], _fractions(filtered, 4), atol=1.0e-11
            )
            assert event["norm_before"] == pytest.approx(np.linalg.norm(rho))
            assert event["norm_filtered"] == pytest.approx(np.linalg.norm(filtered))
            assert event["filter_hs_error"] == pytest.approx(np.linalg.norm(filtered - rho))
            assert event["recompression_norm_ratio"] == pytest.approx(1.0)
            rho = filtered
    np.testing.assert_allclose(driver.physical_state.to_dense(), rho, atol=1.0e-11)
    np.testing.assert_allclose(
        driver.get_pauli_weight_fractions(), _fractions(rho, 4), atol=1.0e-11
    )


@pytest.mark.parametrize("mode", ["daoe", "dmt"])
def test_ordinary_physical_spectrum_separates_lossy_recompression_from_filter(mode):
    initial, _, _ = mixture(4, rank=12)
    initial.exponent = 0.67
    damping = PauliDampingMPO(4, 1, 0.28)
    opt = MpoOptimizer(initial, chi=8, mode=mode, contraction_opt="greedy")
    before = dense(initial)
    np.testing.assert_allclose(
        opt.get_pauli_weight_fractions(), _fractions(before, 4), atol=1.0e-12
    )
    filtered = damp_dense(before, damping)
    options = dict(measure_errors=True, check_regions=True) if mode == "dmt" else {}
    actual = dense(opt.apply_daoe(damping, daoe_diagnostics=True, **options))
    (event,) = opt.get_daoe_reports()
    np.testing.assert_allclose(
        event["weight_fractions_before"], _fractions(before, 4), atol=1.0e-12
    )
    np.testing.assert_allclose(event["weight_fractions_after"], _fractions(actual, 4), atol=1.0e-12)
    assert event["norm_before"] == pytest.approx(np.linalg.norm(before))
    assert event["norm_after"] == pytest.approx(np.linalg.norm(actual))
    assert event["norm_filtered"] == pytest.approx(np.linalg.norm(filtered))
    assert event["filter_hs_error"] == pytest.approx(np.linalg.norm(before - filtered))
    assert event["recompression_norm_ratio"] == pytest.approx(
        np.linalg.norm(actual) / np.linalg.norm(filtered)
    )
    assert np.linalg.norm(actual - filtered) > 1e-7
    if mode == "dmt":
        assert event["dmt_report"].global_hs_error == pytest.approx(
            np.linalg.norm(actual - filtered)
        )


@pytest.mark.parametrize("native", [True, False])
def test_real_norm_growth_is_detected_before_commit_despite_preserved_corner_densities(native):
    # DMT has to restore correlations to fit the low rank while preserving
    # all eight corners. The exact filter always reduces the input norm.
    corners = square_lattice_dmt_regions(2, 3, region_shape="L")
    damping = PauliDampingMPO(6, 3, 1.2)
    if native:
        driver = PauliDMT(_zero(6), max_bond=2, regions=corners, check_regions=True)
        opts = {}
    else:
        initial = qtn.MPO_product_operator([np.diag([1.0, 0.0])] * 6)
        driver = MpoOptimizer(initial, chi=2, mode="dmt", contraction_opt="greedy")
        opts = dict(regions=corners, check_regions=True)

    def read():
        return driver.physical_state.to_dense() if native else dense(driver.p)

    before = read()
    center = driver.info_c.copy()
    with pytest.raises(FloatingPointError, match="recompression norm ratio"):
        driver.apply_daoe(damping, daoe_max_norm_ratio=1.05, **opts)
    np.testing.assert_array_equal(read(), before)
    assert driver.info_c == center and driver.get_daoe_reports() == ()
    driver.apply_daoe(damping, daoe_max_norm_ratio=2.0, **opts)
    (event,) = driver.get_daoe_reports()
    assert 1.1 < event["recompression_norm_ratio"] < 1.2
    assert event["norm_filtered"] < event["norm_before"]
    after = read()
    for r in corners:
        np.testing.assert_allclose(marginal(after, 6, r), marginal(before, 6, r), atol=2.0e-12)


def test_native_failed_filter_rolls_back_its_gate_and_sample_history():
    corners = square_lattice_dmt_regions(2, 3, region_shape="L")
    driver = PauliDMT(
        _zero(6),
        [(np.array([[0.0, 1.0], [1.0, 0.0]]), (0,))],
        max_bond=2,
        regions=corners,
        check_regions=True,
        rdm_check_every=1,
    )
    before = driver.physical_state.to_dense()
    summary = driver.summary
    center = driver.info_c.copy()
    with pytest.raises(FloatingPointError, match="recompression norm ratio"):
        driver.run(daoe=PauliDampingMPO(6, 3, 1.2), daoe_max_norm_ratio=1.05)
    np.testing.assert_array_equal(driver.physical_state.to_dense(), before)
    assert driver.summary == summary and driver.info_c == center
    assert driver.get_daoe_reports() == ()


def test_native_traceless_heisenberg_and_schedule_validation():
    op = PauliMPO.from_terms(4, [(1.0, "IXYZ")])
    driver = PauliDMT(op, [(gate(9), (3, 0))], mode="heisenberg", variant="operator", max_bond=16)
    damping = PauliDampingMPO(4, 1, 0.17)
    for value in (True, 0.99, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="daoe_max_norm_ratio"):
            driver.run(daoe=damping, daoe_max_norm_ratio=value)
    assert driver.apply_daoe(max_weight=4, gamma=1.0) is None
    assert driver.summary.gates == 0
    u = embed(gate(9), (3, 0), 4)
    expected = damp_dense(u.conj().T @ op.to_dense() @ u, damping)
    result = driver.run(daoe=damping)
    np.testing.assert_allclose(result.to_dense(), expected, atol=1.0e-12)
    assert driver.get_daoe_reports()[0]["norm_after"] == pytest.approx(np.linalg.norm(expected))


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backend_native_filter_and_spectrum(backend):
    lib = pytest.importorskip(backend)
    convert = lib.as_tensor if backend == "torch" else lib.numpy.asarray
    driver = PauliDMT(_zero(4, convert=convert), max_bond=16)
    driver.apply_daoe(max_weight=1, gamma=0.2, daoe_max_norm_ratio=1.0)
    assert all(ar.infer_backend(c) == backend for c in driver.state.to_pauli_cores())
    (event,) = driver.get_daoe_reports()
    np.testing.assert_allclose(
        event["weight_fractions_before"], np.array([1, 4, 6, 4, 1]) / 16, atol=3.0e-6
    )
    assert event["recompression_norm_ratio"] == pytest.approx(1.0, abs=1.0e-5)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_complex_mpo_spectrum_on_native_backend(backend):
    lib = pytest.importorskip(backend)
    initial, _, _ = mixture(4, rank=4, dtype="complex64")
    reference = _fractions(dense(initial), 4)
    initial.apply_to_arrays(lib.as_tensor if backend == "torch" else lib.numpy.asarray)
    driver = MpoOptimizer(initial, mode="dmt", chi=16, contraction_opt="greedy")
    np.testing.assert_allclose(driver.get_pauli_weight_fractions(), reference, atol=1.0e-6)
    driver.apply_daoe(max_weight=2, gamma=0.25, daoe_max_norm_ratio=1.0)
    assert all(ar.infer_backend(t.data) == backend for t in driver.p)


def test_weight_spectrum_of_long_product_avoids_a_dense_operator(monkeypatch):
    from math import comb

    def forbidden(*args, **kwargs):
        pytest.fail("A dense density matrix is infeasible at this size")

    monkeypatch.setattr(qtn.MatrixProductOperator, "to_dense", forbidden)
    monkeypatch.setattr(PauliMPO, "to_dense", forbidden)
    n = 48
    initial = qtn.MPO_product_operator([np.diag([1.0, 0.0])] * n)
    initial.exponent = 310.0
    opt = MpoOptimizer(initial, mode="daoe", chi=4, contraction_opt="greedy")
    native = PauliDMT(_zero(n, 0.5), max_bond=4, pauli_weight=0.5)
    expected = np.array([comb(n, w) / 2**n for w in range(n + 1)])
    for driver in (native, opt):
        np.testing.assert_allclose(driver.get_pauli_weight_fractions(), expected, atol=2.0e-13)
    opt.apply_daoe(max_weight=3, gamma=0.1, daoe_max_norm_ratio=1.0)
    (record,) = opt.get_daoe_reports()
    assert np.isinf(record["norm_before"])
    assert record["recompression_norm_ratio"] == pytest.approx(1.0, abs=1.0e-10)


def test_2d_native_example_has_exact_reference_and_interval():
    from examples.pauli_daoe_2d import compare

    rows = list(
        compare(shape=(2, 3), steps=2, chi=64, gammas=(0.0, 0.1), interval=2, check_regions=True)
    )
    assert all(r["pair_rms"] < 1.0e-11 for r in rows)
    assert all("norm_filtered" not in r for r in rows[:-1])
    assert rows[-1]["high_weight_after"] < rows[-1]["high_weight_before"]


def test_exchange_reference_and_spin_sum_rule():
    from examples.pauli_daoe_transport import compare

    # Give the conservative split room for both protected borders in
    # addition to the unconstrained middle-cut rank of 64.
    rows = list(compare(steps=2, chi=128, gammas=(0.0, 0.1)))
    assert all(r["sum_error"] < 1.0e-11 for r in rows)
    assert rows[0]["profile_rms"] < 1.0e-11
    assert rows[1]["profile_rms"] < 1.0e-11
    assert rows[2]["profile_rms"] < 1.0e-11
    assert rows[3]["profile_rms"] > 1.0e-10
