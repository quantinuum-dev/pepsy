"""Exact selected-region/correlator/MPO protection against independent traces."""

import json
import math

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import PauliMPO, compress_mpo_dmt, prepare_dmt_observables, select_dmt_regions, square_lattice_dmt_regions
from pepsy.optimizers import DmtOptimizer, MpoOptimizer, PauliDMT
from pepsy.tensors import OneDMap
from test_mpo_dmt_replay import dense as mpo_dense, embed as embed_gate, marginal
from test_pauli_dmt_large import product_mixture


def collective_z2(n):
    """Bond-three exact (sum_i Z_i)^2, independent of DMT's constraint code."""
    core = np.zeros((3, 3, 4))
    core[0, 0, 0] = core[1, 1, 0] = core[2, 2, 0] = 1.
    core[0, 1, 3], core[1, 2, 3], core[0, 2, 0] = 1., 2., 1.
    return PauliMPO.from_pauli_cores([core[:1], *[core.copy() for _ in range(n - 2)], core[:, 2:]])


def expectation(operator, state):
    return np.trace(dense(operator) @ dense(state))


def dense(operator):
    return mpo_dense(operator.to_mpo() if isinstance(operator, PauliMPO) else operator)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
@pytest.mark.parametrize("normalized", [False, True])
def test_collective_z_squared_constructor_matches_every_basis_state(n, normalized):
    operator = PauliMPO.collective_z_squared(n, normalized=normalized)
    bits = np.arange(2**n)
    total = sum(1 - 2 * ((bits >> i) & 1) for i in range(n))
    expected = np.diag(total**2 / (n**2 if normalized else 1))
    np.testing.assert_allclose(dense(operator), expected, atol=1e-14, rtol=1e-14)
    assert max(operator.pauli_bond_dimensions, default=1) <= 3


def test_selected_connected_regions_cover_vertical_diagonal_and_layout_requests():
    mapper = OneDMap(3, 3, mode="row-major")
    _, labels = mapper.build()
    required = [(labels[0, 0], labels[1, 0]), (labels[0, 0], labels[1, 1])]
    all_regions = square_lattice_dmt_regions(3, 3, mapper=mapper)
    chosen = square_lattice_dmt_regions(3, 3, mapper=mapper, required_supports=required)
    assert 0 < len(chosen) < len(all_regions)
    assert all(len(r) == 3 and r in all_regions for r in chosen)
    assert all(any(set(s) <= set(r) for r in chosen) for s in required)
    assert chosen is square_lattice_dmt_regions(3, 3, mapper=mapper, required_supports=list(reversed(required)))
    assert select_dmt_regions(9, all_regions, required=required) == chosen
    assert select_dmt_regions(9, all_regions, required=[]) == ()
    with pytest.raises(ValueError, match="covers"):
        square_lattice_dmt_regions(3, 3, region_size=2, mapper=mapper, required_supports=required)
    order = (8, 0, 1, 2, 3, 4, 5, 6, 7)
    opt = MpoOptimizer(qtn.MPO_identity(9), chi=16, mode="dmt", contraction_opt="greedy")
    opt.apply_layout(order)
    chosen = opt.dmt_lattice_regions(mapper, required_supports=required)
    assert all(any({order.index(i) for i in s} <= set(r) for r in chosen) for s in required)


def test_json_selected_supports_participate_in_geometry_cache():
    config = json.loads('{"lx":3,"ly":3,"region_size":3,"required_supports":[[0,4]],"map_mode":"row-major"}')
    first = square_lattice_dmt_regions(**config)
    assert square_lattice_dmt_regions(**config) is first
    config["required_supports"][0][1] = 8
    with pytest.raises(ValueError, match="covers"):
        square_lattice_dmt_regions(**config)


def test_empty_supports_skip_candidate_inventory_budget():
    assert square_lattice_dmt_regions(3, 3, required_supports=[], max_clusters=1) == ()
    with pytest.raises(ValueError, match="max_clusters"):
        square_lattice_dmt_regions(3, 3, max_clusters=1)


@pytest.mark.parametrize("warm_inventory", [False, True])
def test_different_support_selections_share_candidate_inventory(monkeypatch, warm_inventory):
    from pepsy.operators import cluster_plan, pauli_dmt_geometry as geometry

    cache = geometry._square_lattice_regions_json
    cache.cache_clear()
    builds = []
    original = cluster_plan.ClusterPlan

    def counted(*args, **kwargs):
        builds.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cluster_plan, "ClusterPlan", counted)
    options = dict(lx=3, ly=3, region_size=3, map_mode="row-major")
    try:
        if warm_inventory:
            square_lattice_dmt_regions(**options)
        first = square_lattice_dmt_regions(**options, required_supports=[(0, 4)])
        second = square_lattice_dmt_regions(**options, required_supports=[(4, 8)])
        candidates = square_lattice_dmt_regions(**options)
        assert len(builds) == 1
        assert first == select_dmt_regions(9, candidates, required=[(0, 4)])
        assert second == select_dmt_regions(9, candidates, required=[(4, 8)])
    finally:
        cache.cache_clear()


@pytest.mark.parametrize("side", ["auto", "left", "right", "both", "scalar"])
@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
@pytest.mark.parametrize("ordinary", [False, True])
def test_lossy_observable_and_region_protection(side, method, ordinary):
    initial, _, _ = product_mixture(6, rank=48, strength=.7)
    z2 = collective_z2(6)
    # A complex non-Hermitian observable exposes transpose/conjugation errors.
    other = PauliMPO.from_terms(6, [(1. + .2j, (0, 3, 5), "XYZ"), (.3j, (1, 4), "YX")])
    observables = (z2, other.to_mpo())
    regions = ((0, 5), (1, 4))
    before = dense(initial)
    original = before.copy()
    options = dict(max_bond=24, cutoff=0., regions=regions, protected_observables=observables,
                   observable_side=side, truncation=method, max_refinement_sweeps=0, return_report=True)
    result, report = compress_mpo_dmt(initial.to_mpo(), **options) if ordinary else initial.compress_dmt(**options)
    after = dense(result)
    assert max(report.final_bond_dimensions) <= 24
    assert np.linalg.norm(after - before) > 1e-7
    for op, error in zip(observables, report.protected_observable_errors):
        np.testing.assert_allclose(expectation(op, result), np.trace(dense(op) @ before), atol=3e-11, rtol=3e-12)
        assert error < 3e-11
    for region in regions:
        np.testing.assert_allclose(marginal(after, 6, region), marginal(before, 6, region), atol=3e-12, rtol=3e-12)
    np.testing.assert_array_equal(dense(initial), original)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("side", ["auto", "scalar"])
def test_native_backend_observable_only_compression(backend, ordinary, side):
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    z2 = collective_z2(6)
    expected = expectation(z2, initial)
    if ordinary:
        initial = initial.to_mpo()
    if backend == "torch":
        torch = pytest.importorskip("torch")
        convert = lambda a: torch.as_tensor(a, dtype=torch.complex128 if ordinary else torch.float64)
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        convert = lambda a: jnp.asarray(a, dtype=jnp.complex128 if ordinary else jnp.float64)
    else:
        convert = np.asarray
    if ordinary:
        initial.apply_to_arrays(convert)
    else:
        initial = PauliMPO.from_pauli_cores([convert(a) for a in initial.to_pauli_cores()])
    sample = initial[0].data if ordinary else initial.to_pauli_cores()[0]
    native_observable = PauliMPO.collective_z_squared(6, normalized=False, like=sample)
    options = dict(max_bond=8, cutoff=0., regions=(), protected_observables=native_observable, observable_side=side,
                   truncation="optimized", max_refinement_sweeps=0, return_report=True)
    result, report = compress_mpo_dmt(initial, **options) if ordinary else initial.compress_dmt(**options)
    np.testing.assert_allclose(expectation(z2, result), expected, atol=2e-11, rtol=2e-12)
    assert str(result.arrays[0].dtype if ordinary else result.to_pauli_cores()[0].dtype).endswith("complex128" if ordinary else "float64")
    assert report.protected_observable_errors[0] < 2e-11


@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
@pytest.mark.parametrize("update", ["canonical", "interval"])
@pytest.mark.parametrize("side", ["auto", "scalar"])
def test_replay_refreshes_current_targets_and_observable_payloads(method, update, side):
    initial, _, _ = product_mixture(6, rank=24, strength=.7)
    opt = MpoOptimizer(initial.to_mpo(), chi=8, mode="dmt", contraction_opt="greedy")
    observable = collective_z2(6).to_mpo()
    z, x = np.diag([1., -1.]), np.array([[0., 1.], [1., 0.]])
    gate = expm(-.21j * (np.kron(z, x) + .4 * np.kron(x, z)))
    for step, sites in enumerate(((1, 2), (1, 2), (0, 5))):
        if step == 1:
            # NumPy writes have no version token. A new call must read them.
            observable[2].data[..., 0, 1] += .27
        before = dense(opt.p)
        full = embed_gate(gate, sites, 6)
        target = full @ before @ full.conj().T
        opt.set_gates([(gate, sites)]).run(
            dmt_regions=(), dmt_protected_observables=[observable], dmt_truncation=method,
            dmt_update=update, dmt_observable_side=side, dmt_diagnostics=True, cutoff=0., fidelity_samples=0,
        )
        np.testing.assert_allclose(expectation(observable, opt.p), np.trace(dense(observable) @ target), atol=2e-11, rtol=2e-12)
        assert opt.p.max_bond() <= 8


@pytest.mark.parametrize("separate_bra", [False, True])
@pytest.mark.parametrize("chi", [24, 64])
def test_distant_diagonal_interval_preserves_regions_and_observables(monkeypatch, separate_bra, chi):
    initial, _, _ = product_mixture(6, rank=48, strength=.7)
    regions = ((0, 1, 4), (1, 2, 4), (1, 4, 5))
    z2 = PauliMPO.collective_z_squared(6)
    x2 = PauliMPO.from_pauli_cores(
        [core[..., (0, 3, 2, 1)] for core in z2.to_pauli_cores(copy=False)]
    )
    observables = (z2, x2)
    x = np.array([[0., 1.], [1., 0.]])
    opt = MpoOptimizer(initial.to_mpo(), [(expm(-.13j * x), (2,))],
                       chi=chi, mode="dmt", contraction_opt="greedy")
    options = dict(dmt_update="interval", dmt_regions=regions, dmt_region_selection="min_cover",
                   dmt_protected_observables=observables, dmt_truncation="optimized",
                   dmt_check_regions=True, dmt_measure_errors=True, cutoff=0., fidelity_samples=0)
    opt.run(**options)
    where = (4, 1)
    ket = np.diag(np.exp(-1j * np.array([.17, -.12, -.23, .18])))
    bra = np.diag(np.exp(-1j * np.array([.16, -.10, -.24, .18]))) if separate_bra else ket
    target = embed_gate(ket, where, 6) @ dense(opt.p) @ embed_gate(bra, where, 6).conj().T

    def full_target(*args, **kwargs):
        pytest.fail("A warm diagonal gate should use the interval transfer.")

    monkeypatch.setattr(opt, "_build_mpo_target", full_target)
    payload = (ket.reshape((2,) * 4), bra) if separate_bra else ket
    opt.set_gates([(payload, where)]).run(**options)
    actual = dense(opt.p)
    assert opt.p.max_bond() <= chi
    hs_error = np.linalg.norm(actual - target)
    if chi == 64:
        np.testing.assert_allclose(actual, target, atol=2e-12)
    else:
        assert hs_error > 1e-8
    for region in regions:
        np.testing.assert_allclose(marginal(actual, 6, region), marginal(target, 6, region), atol=2e-11)
    for observable in observables:
        operator = dense(observable)
        np.testing.assert_allclose(np.trace(operator @ actual), np.trace(operator @ target), atol=2e-11)
    report, = opt.get_dmt_reports()
    assert not report.preservation_errors
    assert max(report.protected_observable_errors) < 2e-11
    assert report.global_hs_error == pytest.approx(hs_error, abs=2e-11)


def test_pauli_persistent_gate_and_interval_keep_post_action_observables():
    from pepsy.operators._pauli_dmt import _gate_transfer

    initial, _, _ = product_mixture(6, rank=24, strength=.7)
    z2 = collective_z2(6)
    run = PauliDMT(initial, max_bond=8, regions=(), protected_observables=z2, diagnostics=True)
    z, x = np.diag([1., -1.]), np.array([[0., 1.], [1., 0.]])
    gate = expm(-.2j * np.kron(z, x))
    for interval in (False, True, False):
        before = dense(run.state)
        full = embed_gate(gate, (1, 2), 6)
        target = full @ before @ full.conj().T
        if interval:
            transfer = _gate_transfer(gate, run.state.to_pauli_cores()[0], "conjugate").reshape(4, 4, 4, 4)
            # Exact operator-Schmidt decomposition of this two-site transfer.
            u, s, vh = np.linalg.svd(transfer.transpose(0, 2, 1, 3).reshape(16, 16), full_matrices=False)
            left = (u * s).reshape(4, 4, 16).transpose(2, 0, 1)[None]
            right = vh.reshape(16, 4, 4)[:, None]
            run.apply_transfer_mpo(1, (left, right))
        else:
            run.apply_gate(gate, (1, 2))
        np.testing.assert_allclose(expectation(z2, run.state), np.trace(dense(z2) @ target), atol=2e-11, rtol=2e-12)
    before = dense(run.state)
    with pytest.raises(ValueError, match="same open chain"):
        run.set_protected_observables(collective_z2(5))
    np.testing.assert_array_equal(dense(run.state), before)
    replacement = PauliMPO.from_terms(6, [(1., (0, 5), "XY")])
    assert run.set_protected_observables(replacement, observable_side="right") is run
    full = embed_gate(gate, (1, 2), 6)
    target = full @ before @ full.conj().T
    run.apply_gate(gate, (1, 2))
    np.testing.assert_allclose(expectation(replacement, run.state), np.trace(dense(replacement) @ target), atol=2e-11, rtol=2e-12)


@pytest.mark.parametrize("absorb", ["left", "right"])
def test_scalar_weighted_interval_protects_large_observable_and_dependent_rows(absorb):
    initial, _, _ = product_mixture(6, rank=24, strength=.7)
    rng = np.random.default_rng(190)
    # This sum has 16 independent channels across the middle cut. Its
    # complex expectation supplies two real equations on the weighted state.
    terms = [(rng.normal() + 1j*rng.normal(), a+b+"II"+a+b) for a in "IXYZ" for b in "IXYZ"]
    energy = PauliMPO.from_terms(6, terms)
    zz = collective_z2(6)
    metric = np.array([1., .375, .375, .375])
    state = PauliMPO.from_pauli_cores([a * metric for a in initial.to_pauli_cores()])
    opts = dict(max_bond=8, pauli_weight=.375, regions=(), max_refinement_sweeps=0,
                protected_observables=(energy, zz, zz, PauliMPO.from_terms(6, [(0., "IIIIII")])))
    # One real X rotation commutes with the weighting. Expand the interval
    # with identities to force lossy cuts in both sweep directions.
    c, s = np.cos(.31), np.sin(.31)
    transfer = np.eye(4)
    transfer[2:, 2:] = [[c, -s], [s, c]]
    ops = [np.eye(4).reshape(1, 1, 4, 4)] * 6
    ops[0] = transfer.reshape(1, 1, 4, 4)
    unitary = np.kron(expm(-.155j * np.fliplr(np.eye(2))), np.eye(32))
    target = unitary @ dense(initial) @ unitary.conj().T
    with pytest.raises(ValueError, match="protected budget"):
        PauliDMT(state, **opts).apply_transfer_mpo(0, ops, absorb=absorb)
    driver = PauliDMT(state, observable_side="scalar", **opts)
    report = driver.apply_transfer_mpo(0, ops, absorb=absorb)
    actual = dense(driver.physical_state)
    assert max(report.final_bond_dimensions) <= 8
    assert any(b.truncation_method.endswith("+scalar") for b in report.bond_reports)
    assert np.linalg.norm(actual-target) > 1e-6
    assert max(report.protected_observable_errors) < 1e-11
    assert all(a.dtype == np.float64 for a in driver.state.to_pauli_cores())
    for op in (energy, zz):
        np.testing.assert_allclose(np.trace(dense(op) @ (actual-target)), 0., atol=1e-11)
    np.testing.assert_allclose(np.trace(actual), 1., atol=1e-12)


def test_scalar_positive_cutoff_corrects_loss_even_at_unchanged_factor_width():
    rho, _, _ = product_mixture(2, rank=9, strength=.8)
    zz = collective_z2(2)
    result, report = rho.compress_dmt(
        max_bond=4, regions=(), protected_observables=zz, observable_side="scalar",
        truncation="protected-svd", cutoff=.01, return_report=True)
    cut, = report.bond_reports
    assert cut.final_bond == cut.input_rank == 4
    assert cut.discarded_weight > 1e-4
    np.testing.assert_allclose(expectation(zz, result), expectation(zz, rho), atol=1e-13)
    np.testing.assert_allclose(cut.discarded_weight, np.linalg.norm(dense(result)-dense(rho))/2, atol=1e-13)


def test_unresolved_scalar_constraints_roll_back_instead_of_relaxing():
    rho = PauliMPO.from_terms(2, [(.25, "II"), (.1, "ZZ")])
    driver = PauliDMT(rho, regions=(), max_bond=1, observable_side="scalar",
                      protected_observables=collective_z2(2))
    before = dense(driver.state)
    identity = np.eye(4, dtype=complex).reshape(1, 1, 4, 4)
    with pytest.raises(FloatingPointError, match="scalar observable"):
        driver.apply_transfer_mpo(0, (identity, identity))
    np.testing.assert_array_equal(dense(driver.state), before)
    assert driver.summary.splits == 0


def test_invalid_protection_rejects_before_inplace_write():
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    before = dense(initial)
    for options in (
        {"protected_observables": ["ZZ"]},
        {"protected_observables": collective_z2(5)},
        {"protected_observables": collective_z2(6), "observable_side": "bad"},
        {"protected_observables": collective_z2(6), "constraint_mode": "relaxed"},
    ):
        with pytest.raises((ValueError, TypeError)):
            initial.compress_dmt(max_bond=8, inplace=True, **options)
        np.testing.assert_array_equal(dense(initial), before)
    with pytest.raises(ValueError, match="protected budget"):
        initial.compress_dmt(max_bond=1, regions=(), protected_observables=collective_z2(6), inplace=True)
    np.testing.assert_array_equal(dense(initial), before)


@pytest.mark.parametrize("entry", ["compress", "sandwich", "interval"])
def test_optimizer_manual_methods_protect_observables(entry):
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    z2 = collective_z2(6)
    opt = MpoOptimizer(initial.to_mpo(), chi=8, mode="dmt", contraction_opt="greedy")
    options = dict(regions=(), protected_observables=z2, return_report=True,
                   max_refinement_sweeps=0, cutoff=0.)
    if entry == "compress":
        result, report = opt.compress_dmt(**options)
    elif entry == "sandwich":
        result, report = opt.apply_mpo_sandwich(qtn.MPO_identity(6, dtype="complex128"), **options)
    else:
        transfer = np.eye(4, dtype="complex128").reshape(1, 1, 4, 4)
        result, report = opt.apply_transfer_mpo(0, [transfer] * 6, **options)
    assert result.max_bond() <= 8
    np.testing.assert_allclose(expectation(z2, result), expectation(z2, initial), atol=2e-11, rtol=2e-12)
    assert report.protected_observable_errors[0] < 2e-11


def test_observable_and_state_exponents_are_in_physical_report_units():
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    state, obs = initial.to_mpo(), collective_z2(6).to_mpo()
    state.exponent, obs.exponent = 2., -3.
    result, report = compress_mpo_dmt(state, max_bond=8, regions=(), protected_observables=obs,
                                      cutoff=0., max_refinement_sweeps=0, return_report=True)
    expected, actual = expectation(obs, state), expectation(obs, result)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    assert report.protected_observable_errors[0] < 2e-12
    assert result.exponent == state.exponent


@pytest.mark.parametrize("exponent", [-400., 400.])
@pytest.mark.parametrize("entry", ["compress", "sandwich", "interval", "replay"])
@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
@pytest.mark.parametrize("prepared", [False, True])
def test_opposite_extreme_exponents_keep_finite_protected_expectations(exponent, entry, method, prepared):
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    state, obs = initial.to_mpo(), collective_z2(6).to_mpo()
    expected = expectation(obs, state)
    state.exponent, obs.exponent = exponent, -exponent
    if prepared:
        obs = prepare_dmt_observables(obs)
    opt = MpoOptimizer(state, chi=8, mode="dmt", contraction_opt="greedy")
    options = dict(regions=(), protected_observables=obs, cutoff=0.,
                   truncation=method, max_refinement_sweeps=0)
    if entry == "compress":
        # Observables retain reports even when the caller does not request one.
        opt.compress_dmt(**options)
    elif entry == "sandwich":
        opt.apply_mpo_sandwich(qtn.MPO_identity(6, dtype="complex128"), **options)
    elif entry == "interval":
        transfer = np.eye(4, dtype="complex128").reshape(1, 1, 4, 4)
        opt.apply_transfer_mpo(0, [transfer] * 6, **options)
    else:
        # Exercise a full target, cached adjacent split, cached one-site update,
        # and nonlocal full target with the same extreme external scale.
        zz = np.diag([1., -1., -1., 1.])
        gate = expm(-.13j * zz)
        opt.set_gates([(gate, (1, 2)), (gate, (1, 2)),
                       (np.diag([1., 1j]), (0,)), (gate, (0, 5))]).run(
            cutoff=0., dmt_regions=(), dmt_protected_observables=obs,
            dmt_truncation=method, fidelity_samples=0,
        )
    assert opt.p.exponent == exponent
    assert opt.p.max_bond() <= 8
    # The opposite metadata scales cancel exactly. Avoid materializing either
    # 10**400 factor in this independent physical expectation oracle.
    unscaled = opt.p.copy()
    unscaled.exponent = 0.
    np.testing.assert_allclose(expectation(collective_z2(6), unscaled), expected,
                               atol=3e-11, rtol=3e-12)
    reports = opt.get_dmt_reports()
    assert reports
    for report in reports:
        assert all(math.isfinite(error) and error < 3e-11
                   for error in report.protected_observable_errors)
        assert all(math.isfinite(error) and error < 3e-11
                   for bond in report.bond_reports for error in bond.protected_observable_errors)
        assert not report.preservation_errors


@pytest.mark.parametrize("log_scale", [-1000., 1000.])
def test_observable_error_combines_external_scale_before_exponentiation(log_scale):
    from pepsy.operators._dmt_observables import observable_errors

    assert observable_errors(((.75, log_scale),), ((.5, log_scale),),
                             log_scale=-log_scale) == pytest.approx((.25,))


def test_unrepresentable_diagnostic_magnitudes_do_not_fail_compression():
    from pepsy.operators._pauli_dmt import _rescale_norm

    assert _rescale_norm(0., 1000.) == 0.
    assert _rescale_norm(1., 1000.) == math.inf
    assert _rescale_norm(1., -1000.) == 0.
    assert _rescale_norm(1e-200, 400 * math.log(10.)) == pytest.approx(1e200)


@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
def test_qutrit_lossy_observable_protection_and_gate_replay(method):
    rng = np.random.default_rng(1512)
    factor = rng.normal(size=(81, 24)) + 1j * rng.normal(size=(81, 24))
    rho = factor @ factor.conj().T
    rho /= np.trace(rho)
    state = qtn.MatrixProductOperator.from_dense(rho, dims=[3] * 4, cutoff=0.)
    observable = qtn.MPO_rand(4, 2, phys_dim=3, dtype="complex128", seed=1512)
    operator = np.asarray(observable.to_dense())
    result, report = compress_mpo_dmt(
        state, max_bond=8, regions=(), protected_observables=observable, cutoff=0.,
        truncation=method, max_refinement_sweeps=0, return_report=True,
    )
    actual = np.asarray(result.to_dense())
    assert np.linalg.norm(actual - rho) > 1e-5
    np.testing.assert_allclose(np.trace(operator @ actual), np.trace(operator @ rho), atol=1e-12)
    opt = MpoOptimizer(result, chi=8, mode="dmt", contraction_opt="greedy")
    for sites in ((0, 3), (1, 2)):
        generator = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
        gate = expm(-.05j * (generator + generator.conj().T))
        # Embed in physical order independently of MPO gate/transfer helpers.
        order = list(sites) + [i for i in range(4) if i not in sites]
        inverse = np.argsort(order)
        full = np.kron(gate, np.eye(9)).reshape((3,) * 8)
        full = full.transpose(tuple(inverse) + tuple(4 + inverse)).reshape(81, 81)
        target = full @ actual @ full.conj().T
        opt.set_gates([(gate, sites)]).run(
            cutoff=0., dmt_regions=(), dmt_protected_observables=observable,
            dmt_truncation=method, fidelity_samples=0,
        )
        actual = np.asarray(opt.p.to_dense())
        np.testing.assert_allclose(np.trace(operator @ actual), np.trace(operator @ target), atol=1e-12)
        assert opt.p.max_bond() <= 8
        assert opt.get_dmt_reports()[-1].protected_observable_errors[0] < 1e-12


def test_traceless_operator_variant_and_zero_observable():
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    initial = initial - PauliMPO.identity(6, coefficient=1 / 64)
    z2 = collective_z2(6)
    zero = PauliMPO.identity(6, coefficient=0.)
    result, report = initial.compress_dmt(max_bond=8, regions=(), variant="operator",
                                          protected_observables=[z2, zero], return_report=True)
    np.testing.assert_allclose(expectation(z2, result), expectation(z2, initial), atol=2e-11, rtol=2e-12)
    assert report.protected_observable_errors[1] == 0.


def test_observable_virtual_gauge_does_not_remove_small_protected_channels():
    initial, _, _ = product_mixture(6, rank=24, strength=.7)
    z2 = collective_z2(6)
    cores = list(z2.to_pauli_cores())
    scales = np.array([1e-20, 1., 1e20])
    cores[2] = cores[2] * scales[None, :, None]
    cores[3] = cores[3] / scales[:, None, None]
    gauged = PauliMPO.from_pauli_cores(cores)
    np.testing.assert_allclose(dense(gauged), dense(z2), atol=2e-13, rtol=2e-13)
    result = initial.compress_dmt(max_bond=8, regions=(), protected_observables=gauged,
                                  observable_side="left", cutoff=0., truncation="protected-svd")
    np.testing.assert_allclose(expectation(z2, result), expectation(z2, initial), atol=2e-11, rtol=2e-12)


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("dtype,exponent,tolerance", [("float32", 30, 2e-4), ("float64", 200, 2e-11)])
def test_extreme_observable_channel_gauges_preserve_measurement(ordinary, backend, dtype, exponent, tolerance, request):
    module = pytest.importorskip(backend)
    convert = lambda a: np.asarray(a, dtype=dtype)
    if backend == "torch":
        convert = lambda a: module.as_tensor(a, dtype=getattr(module, dtype))
    elif backend == "jax":
        previous = module.config.x64_enabled
        request.addfinalizer(lambda: module.config.update("jax_enable_x64", previous))
        module.config.update("jax_enable_x64", True)
        jnp = pytest.importorskip("jax.numpy")
        convert = lambda a: jnp.asarray(a, dtype=dtype)
    initial, _, _ = product_mixture(6, rank=24, strength=.7, dtype=dtype)
    reference = collective_z2(6)
    expected = expectation(reference, initial)
    cores = list(reference.to_pauli_cores())
    scales = np.array([10.**-exponent, 1., 10.**exponent])
    cores[2] = cores[2] * scales[None, :, None]
    cores[3] = cores[3] / scales[:, None, None]
    observable = PauliMPO.from_pauli_cores([convert(a) for a in cores])
    if ordinary:
        state = initial.to_mpo()
        state.apply_to_arrays(lambda a: convert(a.real))
        observable = observable.to_mpo()
        result, report = compress_mpo_dmt(
            state, max_bond=8, regions=(), protected_observables=observable,
            observable_side="left", cutoff=0., truncation="protected-svd", return_report=True)
    else:
        state = PauliMPO.from_pauli_cores([convert(a) for a in initial.to_pauli_cores()])
        result, report = state.compress_dmt(
            max_bond=8, regions=(), protected_observables=observable,
            observable_side="left", cutoff=0., truncation="protected-svd", return_report=True)
    assert np.linalg.norm(dense(result) - dense(state)) > 1e-5
    np.testing.assert_allclose(expectation(reference, result), expected, atol=tolerance, rtol=tolerance)
    assert report.protected_observable_errors[0] < tolerance


@pytest.mark.parametrize("dtype,exponent", [("float32", 30), ("float64", 300)])
def test_unrepresentable_observable_normalization_fails_before_commit(dtype, exponent):
    state = qtn.MatrixProductOperator([np.eye(2, dtype=dtype) / 2])
    observable = qtn.MatrixProductOperator([np.diag([10.**exponent, 10.**-exponent]).astype(dtype)])
    opt = MpoOptimizer(state, chi=1, mode="dmt", inplace=True, contraction_opt="greedy")
    before = dense(opt.p)
    info = dict(opt.info_c)
    with pytest.raises(FloatingPointError, match="observable normalization underflows"):
        opt.compress_dmt(regions=(), protected_observables=observable)
    np.testing.assert_array_equal(dense(opt.p), before)
    assert opt.info_c == info


def test_observable_conversion_underflow_fails_before_commit():
    state = qtn.MatrixProductOperator([np.eye(2, dtype="float32") / 2])
    observable = qtn.MatrixProductOperator([np.diag([1e-50, -1e-50])])
    observable.exponent = 50.
    opt = MpoOptimizer(state, chi=1, mode="dmt", inplace=True, contraction_opt="greedy")
    before = dense(opt.p)
    with pytest.raises(FloatingPointError, match="observable conversion underflows"):
        opt.compress_dmt(regions=(), protected_observables=observable)
    np.testing.assert_array_equal(dense(opt.p), before)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dtype,scale,exponent,tolerance", [
    ("complex64", 1e-40, 40., 5e-4), ("complex128", 1e-310, 310., 3e-11),
])
@pytest.mark.parametrize("n", [1, 6])
def test_subnormal_observable_cores_with_finite_physical_scale(backend, dtype, scale, exponent, tolerance, n):
    initial, _, _ = product_mixture(6, rank=24, strength=.7)
    state = initial.to_mpo() if n == 6 else qtn.MatrixProductOperator([np.diag([.7, .3]).astype(dtype)])
    observable = collective_z2(6).to_mpo() if n == 6 else qtn.MatrixProductOperator([np.diag([1., -1.]).astype(dtype)])
    expected = expectation(observable, state) * math.exp(math.log(scale) + exponent * math.log(10.))
    state.apply_to_arrays(lambda a: np.asarray(a, dtype=dtype))
    observable.apply_to_arrays(lambda a: np.asarray(a, dtype=dtype))
    site = n // 2
    observable[site].modify(data=observable[site].data * np.asarray(scale, dtype=dtype))
    observable.exponent = exponent
    if backend == "torch":
        torch = pytest.importorskip("torch")
        state.apply_to_arrays(torch.as_tensor)
        observable.apply_to_arrays(torch.as_tensor)
    result, report = compress_mpo_dmt(
        state, max_bond=8, regions=(), protected_observables=observable,
        cutoff=0., max_refinement_sweeps=0, return_report=True)
    reference = collective_z2(6).to_mpo() if n == 6 else qtn.MatrixProductOperator([np.diag([1., -1.])])
    actual = expectation(reference, result) * math.exp(math.log(scale) + exponent * math.log(10.))
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
    if n == 6:
        assert np.linalg.norm(dense(result) - dense(state)) > 1e-5
    assert all(math.isfinite(error) and error < tolerance for error in report.protected_observable_errors)


def test_torch_observable_path_keeps_state_arrays_native(monkeypatch):
    torch = pytest.importorskip("torch")
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    state = initial.to_mpo()
    state.apply_to_arrays(lambda a: torch.as_tensor(a, dtype=torch.complex128))
    z2 = collective_z2(6)

    def forbidden(*args, **kwargs):
        pytest.fail("Protected-observable contraction moved a Torch array to NumPy")

    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "numpy", forbidden)
        result = compress_mpo_dmt(state, max_bond=8, regions=(), protected_observables=z2)
    np.testing.assert_allclose(expectation(z2, result), expectation(z2, initial), atol=2e-11, rtol=2e-12)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("measure_errors", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_connected_regions_observable_list_and_cached_replay_keep_arrays_native(backend, measure_errors, prepared, monkeypatch, request):
    from contextlib import nullcontext

    import autoray as ar

    from pepsy.backends import TorchLinalgConfig
    from pepsy.optimizers.mpo import dmt as driver

    module = pytest.importorskip(backend)
    if backend == "torch":
        convert = lambda a: module.as_tensor(a, dtype=module.complex128)
        array_type = module.Tensor
        policy = TorchLinalgConfig(cpu_svd="torch", cpu_qr="torch", svd_fallback="none",
                                  qr_rank_policy="native", quimb_split_drivers=True).activated()
    else:
        previous = module.config.x64_enabled
        request.addfinalizer(lambda: module.config.update("jax_enable_x64", previous))
        module.config.update("jax_enable_x64", True)
        jnp = pytest.importorskip("jax.numpy")
        convert = lambda a: jnp.asarray(a, dtype=jnp.complex128)
        array_type = module.Array
        policy = nullcontext()
    initial, _, _ = product_mixture(6, rank=64, strength=.7)
    state = initial.to_mpo()
    state.apply_to_arrays(convert)
    references = (collective_z2(6).to_mpo(),
                  PauliMPO.from_terms(6, [(1. + .2j, (0, 3, 5), "XYZ"), (.3j, (1, 4), "YX")]).to_mpo())
    observables = [o.copy() for o in references]
    for observable in observables:
        observable.apply_to_arrays(convert)
    if prepared:
        observables = prepare_dmt_observables(observables)
    regions = square_lattice_dmt_regions(2, 3, region_size=3)
    opt = MpoOptimizer(state, chi=48, mode="dmt", contraction_opt="greedy")
    info = opt.info_c
    original_asarray, original_array, original_to_numpy = np.asarray, np.array, ar.to_numpy

    def guarded(function):
        def call(value, *args, **kwargs):
            # JAX item()/tolist() use np.asarray internally. Permit scalar
            # reports and integer planning indices, never floating core arrays.
            metadata = any(kind in str(getattr(value, "dtype", "")) for kind in ("int", "bool"))
            if isinstance(value, array_type) and math.prod(value.shape) != 1 and not metadata:
                pytest.fail("DMT copied a native numerical array to NumPy")
            return function(value, *args, **kwargs)
        return call

    def forbidden(*args, **kwargs):
        pytest.fail("DMT used a host matrix factorization or rebuilt its warm workspace")

    with policy, monkeypatch.context() as context:
        context.setattr(np, "asarray", guarded(original_asarray))
        context.setattr(np, "array", guarded(original_array))
        context.setattr(ar, "to_numpy", guarded(original_to_numpy))
        context.setattr(np.linalg, "qr", forbidden)
        context.setattr(np.linalg, "svd", forbidden)
        import scipy.linalg
        context.setattr(scipy.linalg, "qr", forbidden)
        context.setattr(scipy.linalg, "svd", forbidden)
        if backend == "torch":
            context.setattr(module.Tensor, "numpy", guarded(module.Tensor.numpy))
        compressed, report = opt.compress_dmt(
            cutoff=0., regions=regions, protected_observables=observables,
            truncation="protected-svd", region_selection="min_cover", max_refinement_sweeps=0,
            check_regions=False, measure_errors=measure_errors, return_report=True)
        context.setattr(driver, "_prepare_mpo_dmt", forbidden)
        context.setattr(opt, "_build_mpo_target", forbidden)
        phase = np.diag([1., 1j])
        opt.set_gates([(phase, (2,))]).run(
            cutoff=0., dmt_regions=regions, dmt_protected_observables=observables,
            dmt_truncation="protected-svd", dmt_region_selection="min_cover",
            dmt_measure_errors=measure_errors, dmt_diagnostics=True, fidelity_samples=0)
    before, actual = dense(initial), dense(compressed)
    delta = actual - before
    assert np.linalg.norm(delta) > 1e-8
    for region in regions:
        np.testing.assert_allclose(marginal(actual, 6, region), marginal(before, 6, region), atol=3e-12)
    for observable in references:
        np.testing.assert_allclose(expectation(observable, compressed), expectation(observable, initial), atol=3e-11)
    if measure_errors:
        errors = [np.linalg.norm(marginal(delta, 6, region)) for region in regions]
        assert report.global_hs_error == pytest.approx(np.linalg.norm(delta), abs=3e-12)
        assert report.max_local_rdm_error == pytest.approx(max(errors), abs=3e-12)
        assert report.rms_local_rdm_error == pytest.approx(np.linalg.norm(errors) / np.sqrt(len(errors)), abs=3e-12)
    else:
        assert report.global_hs_error is report.max_local_rdm_error is report.rms_local_rdm_error is None
    assert opt.info_c is info and info["cur_orthog"] == (2, 2)
    full = embed_gate(phase, (2,), 6)
    np.testing.assert_allclose(dense(opt.p), full @ actual @ full.conj().T, atol=3e-12)
    assert all(str(t.data.dtype).endswith("complex128") for t in opt.p)


@pytest.mark.parametrize("ordinary", [False, True])
def test_torch_protected_expectation_gradient_matches_uncompressed_target(ordinary):
    torch = pytest.importorskip("torch")
    from pepsy.backends import TorchLinalgConfig

    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    z2 = collective_z2(6)
    cores = [torch.as_tensor(a, dtype=torch.float64) for a in initial.to_pauli_cores()]
    parameter = torch.tensor(.17, dtype=torch.float64, requires_grad=True)
    perturbation = torch.zeros_like(cores[0])
    perturbation[..., 3] = .1 * cores[0][..., 0]
    cores[0] = cores[0] + parameter * perturbation
    state = PauliMPO.from_pauli_cores(cores)
    target = state.to_mpo().to_dense(to_qarray=False)
    operator = torch.as_tensor(dense(z2), dtype=target.dtype)
    expected = torch.trace(operator @ target).real
    expected_grad, = torch.autograd.grad(expected, parameter, retain_graph=True)
    options = dict(max_bond=8, cutoff=0., regions=(), protected_observables=z2,
                   max_refinement_sweeps=0, truncation="protected-svd")
    with TorchLinalgConfig(stabilized=True, quimb_split_drivers=True, svd_gap_rtol=1e-9).activated():
        result = compress_mpo_dmt(state.to_mpo(), **options) if ordinary else state.compress_dmt(**options).to_mpo()
        value = torch.trace(operator @ result.to_dense(to_qarray=False)).real
        actual_grad, = torch.autograd.grad(value, parameter)
    assert torch.isfinite(actual_grad)
    torch.testing.assert_close(value, expected, atol=2e-11, rtol=2e-12)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-9, rtol=2e-7)


def test_density_optimizer_seed_uses_physical_observable_basis():
    initial, _, _ = product_mixture(6, rank=24, strength=.5)
    z2 = collective_z2(6)
    fit = DmtOptimizer(
        initial.to_mpo(), chi=8, patches=((0,),), initial_guess="dmt", solver="dmrg", n_steps=0,
        rdm_loss="dense", mps_cumulative_fidelity=None, contraction_opt="greedy",
        dmt_seed_options={"protected_observables": [z2], "max_refinement_sweeps": 0},
    )
    result, info = fit.fit_step(initial.to_mpo(), return_info=True)
    np.testing.assert_allclose(expectation(z2, result), expectation(z2, initial), atol=2e-11, rtol=2e-12)
    assert info["dmt_seed"].protected_observable_errors[0] < 2e-11
