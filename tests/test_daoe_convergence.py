"""Physical calibration of adaptive DAOE, weak damping fits and lattice controls."""

import numpy as np
import pytest
import quimb.tensor as qtn

from examples import pauli_daoe_convergence as study
from pepsy.operators import PauliDampingMPO, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import DAOEExtrapolation, MpoOptimizer, PauliDMT, extrapolate_daoe
from test_mpo_daoe import damp_dense
from test_mpo_dmt_replay import dense, embed, gate, mixture, mpo_marginal
from test_pauli_dmt_daoe import _zero


@pytest.mark.parametrize("mode", ["native", "dmt", "daoe"])
def test_adaptation_rebuilds_each_filter_in_physical_metric(mode):
    queue = [(gate(4), (3, 0)), (gate(8), (0, 1)), (gate(31), (2, 0))]
    corners = square_lattice_dmt_regions(2, 2, region_shape="L")
    rho = np.zeros((16, 16), complex)
    rho[0, 0] = 1
    if mode == "native":
        driver = PauliDMT(
            _zero(4, 0.4), queue, max_bond=16, regions=corners, pauli_weight=0.4, check_regions=True
        )
        options = {}
    else:
        initial = qtn.MPO_product_operator([np.diag([1.0, 0.0]).astype(complex)] * 4)
        driver = MpoOptimizer(initial, queue, chi=16, mode=mode, contraction_opt="greedy")
        options = dict(cutoff=0.0)
        if mode == "dmt":
            options.update(dmt_regions=corners, dmt_check_regions=True)
    damping = PauliDampingMPO(4, 1, 0.6)
    actual = driver.run(daoe=damping, daoe_every=1, daoe_max_relative_change=0.05, **options)
    reports = driver.get_daoe_reports()
    assert np.ptp([r["gamma"] for r in reports]) > 1.0e-5
    for (g, sites), report in zip(queue, reports, strict=True):
        u = embed(g, sites, 4)
        before = u @ rho @ u.conj().T
        assert 0 < report["gamma"] < report["gamma_cap"] == damping.gamma == 0.6
        rho = damp_dense(before, PauliDampingMPO(4, 1, report["gamma"]))
        delta = np.linalg.norm(rho - before)
        assert delta / np.linalg.norm(before) == pytest.approx(0.05, abs=1e-12)
        assert report["filter_relative_change"] <= report["max_relative_change"] == 0.05
        assert report["filter_hs_error"] == pytest.approx(delta)
        assert report["recompression_norm_ratio"] == pytest.approx(1.0)
    result = driver.physical_state.to_dense() if mode == "native" else dense(actual)
    np.testing.assert_allclose(result, rho, atol=1.0e-11)


@pytest.mark.parametrize("budget,cap", [(0.04, 0.5), (0.9, 0.1), (1e-15, 1e9)])
def test_single_string_analytic_limit(budget, cap):
    word = PauliMPO.from_terms(4, [(1.0, "IXYZ")])
    driver = PauliDMT(word, mode="heisenberg", variant="operator", max_bond=16)
    driver.apply_daoe(max_weight=1, gamma=cap, daoe_max_relative_change=budget)
    (report,) = driver.get_daoe_reports()
    gamma = min(cap, -np.log1p(-budget) / 2)
    assert report["gamma"] == pytest.approx(gamma, abs=0.0, rel=1.0e-12)
    np.testing.assert_allclose(
        driver.state.to_dense(), word.to_dense() * np.exp(-2 * gamma), atol=1.0e-12
    )


@pytest.mark.parametrize("native", [False, True])
def test_adaptive_identity_and_validation(native):
    driver = (
        PauliDMT(_zero(4), max_bond=16)
        if native
        else MpoOptimizer(qtn.MPO_identity(4), chi=16, mode="daoe", contraction_opt="greedy")
    )
    damping = PauliDampingMPO(4, 1, 0.3)
    for budget in (True, -1.0, 1.01, np.nan, np.inf, "0.2"):
        with pytest.raises(ValueError, match="daoe_max_relative_change"):
            driver.apply_daoe(damping, daoe_max_relative_change=budget)
        with pytest.raises(ValueError, match="daoe_max_relative_change"):
            driver.run(daoe=damping, daoe_max_relative_change=budget)
    before = driver.state.to_dense() if native else dense(driver.p)
    driver.apply_daoe(damping, daoe_max_relative_change=0)
    assert driver.get_daoe_reports() == ()
    np.testing.assert_array_equal(driver.state.to_dense() if native else dense(driver.p), before)


def test_adaptive_lossy_sweep_preserves_corner_densities():
    initial, _, _ = mixture(9, rank=64)
    corners = square_lattice_dmt_regions(3, 3, map_mode="snake-row-major", region_shape="L")
    driver = MpoOptimizer(initial, chi=24, mode="dmt", contraction_opt="greedy")
    result, report = driver.apply_daoe(
        max_weight=3,
        gamma=0.2,
        daoe_max_relative_change=0.005,
        regions=corners,
        check_regions=True,
        measure_errors=True,
        return_report=True,
    )
    (event,) = driver.get_daoe_reports()
    assert 0 < event["gamma"] < 0.2
    assert event["filter_relative_change"] == pytest.approx(0.005)
    assert report.global_hs_error > 1.0e-6 and result.max_bond() <= 24
    for corner in corners:
        np.testing.assert_allclose(
            mpo_marginal(result, corner), mpo_marginal(initial, corner), atol=2.0e-12
        )


def test_adaptation_preserves_separate_recompression_guard():
    corners = square_lattice_dmt_regions(2, 3, region_shape="L")
    driver = PauliDMT(_zero(6), max_bond=2, regions=corners, check_regions=True)
    before = driver.state.to_dense()
    with pytest.raises(FloatingPointError, match="recompression norm ratio"):
        driver.apply_daoe(
            max_weight=3, gamma=1.2, daoe_max_relative_change=0.99, daoe_max_norm_ratio=1.05
        )
    np.testing.assert_array_equal(driver.state.to_dense(), before)
    assert driver.summary.gates == 0 and not driver.get_daoe_reports()


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_adaptation_backend(backend):
    lib = pytest.importorskip(backend)
    convert = lib.as_tensor if backend == "torch" else lib.numpy.asarray
    driver = PauliDMT(_zero(4, 0.5, convert), pauli_weight=0.5, max_bond=16)
    driver.apply_daoe(max_weight=1, gamma=0.5, daoe_max_relative_change=0.04)
    (report,) = driver.get_daoe_reports()
    # Product input has binomial physical weight fractions.
    change = -np.expm1(-report["gamma"] * np.arange(1, 4))
    assert np.sqrt(np.dot([6, 4, 1], change**2) / 16) == pytest.approx(0.04, abs=1.0e-6)


def test_extrapolation_preserves_sample_shape_complex_entries_and_order():
    g = np.array([0.02, 0.005, 0.01, 0.015])
    target = np.arange(8).reshape(2, 2, 2) + 2j
    values = np.stack([target + x * (1 - 3j) + x * x * target for x in g])
    fit = extrapolate_daoe(g, values, degree=2)
    assert isinstance(fit, DAOEExtrapolation)
    assert fit.gammas == tuple(g) and fit.degree == 2
    np.testing.assert_allclose(fit.estimate, target, atol=1.0e-12)
    assert fit.fit_rms < 1.0e-12
    assert fit.amplification == pytest.approx(np.linalg.norm(fit.weights, ord=1))
    assert fit.condition_number > 1
    scaled = extrapolate_daoe(g[::-1] * 1.0e-30, values[::-1], degree=2)
    np.testing.assert_allclose(scaled.weights, fit.weights[::-1], atol=1.0e-12)
    assert scaled.condition_number == pytest.approx(fit.condition_number)


def test_extrapolate_exact_single_string_recovers_undamped_value_at_second_order():
    op = PauliMPO.from_terms(4, [(1.0, "IXYZ")])
    errors = []
    for h in [0.02, 0.01, 0.005]:
        gammas = [h, 2 * h]
        amplitudes = []
        for gamma in gammas:
            driver = PauliDMT(op, mode="heisenberg", variant="operator", max_bond=16)
            driver.apply_daoe(max_weight=1, gamma=gamma)
            amplitudes.append(np.vdot(op.to_dense(), driver.state.to_dense()) / 16)
        fit = extrapolate_daoe(gammas, amplitudes)
        assert fit.fit_rms is None and fit.estimate.shape == ()
        assert fit.weights == pytest.approx((2.0, -1.0))
        errors.append(abs(fit.estimate - 1))
    assert np.allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.025)


@pytest.mark.parametrize(
    "gammas,values,degree",
    [
        (0.1, [1.0, 2.0], 1),
        ([0.0, 1.0], [1.0, 2.0], 1),
        ([0.1, 0.1], [1.0, 2.0], 1),
        ([0.1, np.inf], [1.0, 2.0], 1),
        ([0.1, True], [1.0, 2.0], 1),
        ([0.1, 0.2], [1.0, np.nan], 1),
        ([0.1, 0.2], [1.0], 1),
        ([0.1, 0.2], [1.0, 2.0], 2),
        ([0.1, 0.2], [1.0, 2.0], True),
        ([0.1, 0.2], [1.0, 2.0], 3),
        ([1.0, 1.0 + 1e-11], [1.0, 2.0], 1),
    ],
)
def test_unsafe_extrapolation_inputs(gammas, values, degree):
    with pytest.raises(ValueError):
        extrapolate_daoe(gammas, values, degree=degree)


def test_cone_reference_matches_full_vector_including_nonadjacent_edges():
    model = study.bench.problem(3, 4, 0.2)
    _, edges, vectors, _ = study.bench.small.grid_input(3, 4, "snake-row-major", 0.6)
    pairs = [tuple(sorted(edge)) for edge in edges]
    psi = model["psi"]
    refs = study._references(pairs, vectors, model["field_gate"], 0.2, 2, 0.6)
    for step, (kind, ref) in enumerate(refs, 1):
        psi = study.bench.vector_step(psi, model)
        assert kind == "statevector"
        for pair, local in zip(pairs, ref, strict=True):
            exact = study.bench.ref.vector_marginal(psi, pair, 12)
            cone = study._cone_pair(pair, edges, vectors, model["field_gate"], 0.2, step)
            np.testing.assert_allclose(cone, exact, atol=2.0e-13)
            np.testing.assert_allclose(local, 0.6 * exact + 0.1 * np.eye(4), atol=2.0e-13)


def test_large_grid_limits_reference_to_early_times():
    _, edges, vectors, _ = study.bench.small.grid_input(5, 5, "snake-row-major", 0.6)
    refs = list(study._references(edges[:1], vectors, np.eye(2), 0.2, 3, 0.6))
    assert [kind for kind, _ in refs] == ["light-cone", "light-cone", None]
    assert refs[-1][1] is None


def test_convergence_study_controls_and_physical_measurements():
    rows = list(study.study(shape=(2, 2), steps=2, chis=(16, 24), check_regions=True))
    assert len(rows) == 24
    assert {r["method"] for r in rows} == {"fixed", "adaptive", "undamped", "extrapolated"}
    assert all(r["trace_error"] < 1.0e-11 for r in rows)
    for r in rows:
        if r["chi"] == 16:
            assert r["chi_delta"] is None
        else:
            assert r["previous_chi"] == 16 and r["chi_delta"] < 1.0e-11
        if r["method"] == "undamped" or r["step"] == 1:
            assert r["pair_rms"] < 1.0e-11
        if r["method"] == "extrapolated":
            assert r["amplification"] == pytest.approx(2.0)
            assert r["fit_window_delta"] >= 0 and r["fit_rms"] >= 0
        elif r["method"] == "undamped":
            assert r["hs_norm"] == pytest.approx(np.sqrt(0.6**2 + (1 - 0.6**2) / 16))
        else:
            assert r["hs_norm"] == pytest.approx(r["norm_filtered"] * r["recompression_ratio"])
