"""Exact selected-region/correlator/MPO protection against independent traces."""

import json

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from pepsy.operators import PauliMPO, compress_mpo_dmt, select_dmt_regions, square_lattice_dmt_regions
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


@pytest.mark.parametrize("side", ["auto", "left", "right", "both"])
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
def test_native_backend_observable_only_compression(backend, ordinary):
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
    options = dict(max_bond=8, cutoff=0., regions=(), protected_observables=native_observable,
                   truncation="optimized", max_refinement_sweeps=0, return_report=True)
    result, report = compress_mpo_dmt(initial, **options) if ordinary else initial.compress_dmt(**options)
    np.testing.assert_allclose(expectation(z2, result), expected, atol=2e-11, rtol=2e-12)
    assert str(result.arrays[0].dtype if ordinary else result.to_pauli_cores()[0].dtype).endswith("complex128" if ordinary else "float64")
    assert report.protected_observable_errors[0] < 2e-11


@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
def test_replay_refreshes_current_targets_and_observable_payloads(method):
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
            dmt_diagnostics=True, cutoff=0., fidelity_samples=0,
        )
        np.testing.assert_allclose(expectation(observable, opt.p), np.trace(dense(observable) @ target), atol=2e-11, rtol=2e-12)
        assert opt.p.max_bond() <= 8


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
