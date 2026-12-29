"""Ordinary MPO DMT replay against independent physical density matrices."""

import numpy as np
import pytest
import quimb.tensor as qtn
from scipy.linalg import expm

from _dmt_test_helpers import fixed_square_regions
from pepsy.operators import compress_mpo_dmt
from pepsy.operators.pauli_mpo import _host_array
from pepsy.optimizers import MpoOptimizer
from pepsy.tensors import OneDMap


def mixture(n, rank=48, seed=321, dtype="complex128"):
    rng = np.random.default_rng(seed)
    weights = rng.uniform(.2, 1., rank)
    weights /= weights.sum()
    v = rng.normal(size=(rank, n, 3))
    v *= .5 / np.linalg.norm(v, axis=-1, keepdims=True)
    local = np.empty((rank, n, 2, 2), dtype=complex)
    local[..., 0, 0] = (1 + v[..., 2]) / 2
    local[..., 1, 1] = (1 - v[..., 2]) / 2
    local[..., 0, 1] = (v[..., 0] - 1j * v[..., 1]) / 2
    local[..., 1, 0] = (v[..., 0] + 1j * v[..., 1]) / 2
    arrays = [weights[:, None, None] * local[:, 0]]
    for site in range(1, n - 1):
        core = np.zeros((rank, rank, 2, 2), dtype=complex)
        core[np.arange(rank), np.arange(rank)] = local[:, site]
        arrays.append(core)
    arrays.append(local[:, -1])
    return qtn.MatrixProductOperator([a.astype(dtype) for a in arrays]), weights, local


def product_marginal(weights, local, region):
    result = np.zeros((2 ** len(region),) * 2, dtype=complex)
    for w, factors in zip(weights, local):
        value = np.ones((1, 1))
        for site in region:
            value = np.kron(value, factors[site])
        result += w * value
    return result


def mpo_marginal(mpo, region):
    """Independent host contraction of only the requested ket/bra legs."""
    value = np.ones(1, dtype=complex)
    for i in range(mpo.L):
        bonds = (mpo.bond(i - 1, i),) if i else ()
        bonds += (mpo.bond(i, i + 1),) if i + 1 < mpo.L else ()
        tensor = mpo[i].transpose(*(bonds + (mpo.upper_ind(i), mpo.lower_ind(i))))
        core = _host_array(tensor.data).reshape(value.shape[-1], -1, 2, 2)
        if i in region:
            value = np.moveaxis(np.tensordot(value, core, axes=(-1, 0)), -3, -1)
        else:
            value = value @ np.trace(core, axis1=2, axis2=3)
    k = len(region)
    panel = value[..., 0].transpose(tuple(range(0, 2 * k, 2)) + tuple(range(1, 2 * k, 2)))
    return panel.reshape(2**k, 2**k) * 10. ** mpo.exponent


def dense(mpo):
    return mpo_marginal(mpo, tuple(range(mpo.L)))


def marginal(matrix, n, region):
    value = matrix.reshape((2,) * (2 * n))
    remaining = n
    for i in reversed(range(n)):
        if i not in region:
            value = np.trace(value, axis1=i, axis2=i + remaining)
            remaining -= 1
    return value.reshape(2**remaining, 2**remaining)


def embed(gate, where, n):
    """Binary-basis oracle that preserves the caller's support order."""
    out = np.zeros((2**n, 2**n), dtype=complex)
    for col in range(2**n):
        bits = [(col >> (n - 1 - i)) & 1 for i in range(n)]
        local_col = sum(bits[site] << (len(where) - 1 - i) for i, site in enumerate(where))
        for local_row in range(2**len(where)):
            row_bits = list(bits)
            for i, site in enumerate(where):
                row_bits[site] = (local_row >> (len(where) - 1 - i)) & 1
            row = sum(b << (n - 1 - i) for i, b in enumerate(row_bits))
            out[row, col] = gate[local_row, local_col]
    return out


def gate(seed=15):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    return expm(-.13j * (h + h.conj().T))


@pytest.mark.parametrize("update", ["canonical", "full"])
def test_measured_replay_errors_use_each_exact_post_gate_target(update, monkeypatch):
    from pepsy.operators import _pauli_dmt, mpo_dmt

    initial, _, _ = mixture(6, rank=14)
    initial.exponent = .6
    regions = ((0, 2), (1, 2, 3), (3, 4, 5))
    queue = [(gate(3), (2, 3)), (gate(4), (1, 2)), (gate(5), (4, 1)), (np.diag([1., .8]), (2,))]
    opt = MpoOptimizer(initial, queue, chi=1, mode="dmt", contraction_opt="greedy")
    actual = dense(initial)
    differences = []
    panel_reads = []
    original_panels = _pauli_dmt._region_trace_data

    def read_panels(*args, **kwargs):
        panel_reads.append(1)
        return original_panels(*args, **kwargs)

    monkeypatch.setattr(_pauli_dmt, "_region_trace_data", read_panels)
    monkeypatch.setattr(mpo_dmt, "_region_trace_data", read_panels)

    def read_gated_error(candidate):
        nonlocal actual
        payload, support = queue[len(differences)]
        full = embed(payload, support, initial.L)
        target = full @ actual @ full.conj().T
        actual = dense(candidate)
        differences.append(actual - target)
        return True

    with pytest.warns(RuntimeWarning) as warnings:
        opt.run(dmt_regions=regions, dmt_update=update, dmt_measure_errors=True,
                dmt_constraint_mode="relaxed", dmt_preservation_check="off", finite_check=read_gated_error,
                timing=True, fidelity_samples=0)
    assert any("constraints were relaxed" in str(warning.message) for warning in warnings)
    assert len(panel_reads) == (6 if update == "canonical" else 8)
    reports = opt.get_dmt_reports()
    assert len(reports) == len(queue)
    for report, delta in zip(reports, differences):
        errors = [np.linalg.norm(marginal(delta, initial.L, region)) for region in regions]
        assert report.max_local_rdm_error == pytest.approx(max(errors), abs=2e-12)
        assert report.rms_local_rdm_error == pytest.approx(np.linalg.norm(errors) / np.sqrt(len(errors)), abs=2e-12)
        assert report.global_hs_error == pytest.approx(np.linalg.norm(delta), abs=2e-12)
        assert not report.check_regions
    assert all(report.global_hs_error > 1e-5 for report in reports[:3])
    if update == "canonical":
        assert reports[-1].global_hs_error == 0.
        stages = opt.get_run_timing()["stages"]
        assert stages["dmt.local"]["calls"] == stages["dmt.routed"]["calls"] == 1
        assert stages["dmt.target"]["calls"] == 1


def test_protected_svd_name_and_alias_produce_the_same_state():
    initial, _, _ = mixture(6, rank=14)
    opts = dict(max_bond=12, cutoff=0.)
    actual = compress_mpo_dmt(initial, truncation="protected-svd", **opts)
    for method in ("paper", None):
        expected = compress_mpo_dmt(initial, truncation=method, **opts)
        np.testing.assert_array_equal(dense(actual), dense(expected))


@pytest.mark.parametrize("chi, inplace, unit_trace", [(2, False, True), (4, True, True), (4, False, False)])
def test_native_mpo_sandwich_reports_after_the_full_sweep(chi, inplace, unit_trace, monkeypatch):
    torch = pytest.importorskip("torch")
    from pepsy.operators import _pauli_dmt as kernel

    rng = torch.Generator().manual_seed(77)
    matrix = torch.randn((8, 8), dtype=torch.complex128, generator=rng)
    unitary = torch.linalg.qr(matrix).Q
    ket = torch.randn(8, dtype=torch.float64, generator=rng)
    ket /= ket.norm()
    rho = torch.outer(ket, ket)
    operator = qtn.MatrixProductOperator.from_dense(
        unitary, dims=[2] * 3, cutoff=0., site_tag_id="U{}",
        upper_ind_id="out{}", lower_ind_id="in{}",
    )
    operator.exponent = .2
    stored_rho = rho / 10**.3 if unit_trace else rho
    initial = qtn.MatrixProductOperator.from_dense(stored_rho, dims=[2] * 3, cutoff=0.)
    initial.exponent = -.1
    initial[1].add_tag("density")
    operator[1].add_tag("operator")
    exact = (unitary @ stored_rho.to(unitary.dtype) @ unitary.mH) * 10**.3
    opt = MpoOptimizer(initial, chi=chi, mode="dmt", inplace=inplace, contraction_opt="greedy")
    stages = []
    array_split = kernel.array_split
    compress_sweep = kernel._PauliDMTWorkspace.compress_sweep

    def observe_prepare(*args, method, **kwargs):
        if not stages:
            assert method == "qr"
        return array_split(*args, method=method, **kwargs)

    def observe_sweep(workspace, **kwargs):
        assert workspace.center == 0
        assert max(workspace.original_bonds) > 4
        for core in workspace.cores[1:]:
            matrix = core.permute(0, 2, 1).reshape(core.shape[0], -1)
            identity = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
            torch.testing.assert_close(matrix @ matrix.mH, identity, atol=2e-13, rtol=0)
        stages.append("sweep")
        return compress_sweep(workspace, **kwargs)

    def reject_conversion(*args, **kwargs):
        pytest.fail("The MPO sandwich left the native Torch backend")

    as_tensor = torch.as_tensor

    def native_as_tensor(value, *args, **kwargs):
        if isinstance(value, np.ndarray):
            reject_conversion()
        return as_tensor(value, *args, **kwargs)

    monkeypatch.setattr(kernel, "array_split", observe_prepare)
    monkeypatch.setattr(kernel._PauliDMTWorkspace, "compress_sweep", observe_sweep)
    monkeypatch.setattr(torch.Tensor, "numpy", reject_conversion)
    monkeypatch.setattr(torch, "from_numpy", reject_conversion)
    monkeypatch.setattr(torch, "as_tensor", native_as_tensor)
    original_state, original_info = opt.p, opt.info_c.copy()
    original_cores = tuple(t.data for t in opt.p.tensors)
    with pytest.raises(ValueError, match="truncation"):
        opt.apply_mpo_sandwich(operator, truncation="invalid")
    if unit_trace:
        with pytest.raises(FloatingPointError, match="requires unit trace"):
            opt.apply_mpo_sandwich(2 * operator, density_norm_guard=True)
    assert opt.p is original_state and opt.info_c == original_info
    assert all(t.data is a for t, a in zip(opt.p.tensors, original_cores))
    result, report = opt.apply_mpo_sandwich(
        operator, regions=((0,), (1,), (2,)), cutoff=0., return_report=True,
        constraint_mode="relaxed", check_regions=False, measure_errors=True,
    )

    assert stages == ["sweep"]
    assert len(report.bond_reports) == 2
    assert result.max_bond() <= chi
    assert (result is initial) == inplace
    assert result.exponent == pytest.approx(.3)
    assert result[1].data.dtype == unitary.dtype
    assert "density" in result[1].tags and "operator" not in result[1].tags
    assert operator.site_tag_id == "U{}" and "operator" in operator[1].tags
    assert opt.info_c["cur_orthog"] == (2, 2)
    assert opt.get_dmt_reports() == (report,)
    actual = result.to_dense(to_qarray=False)
    if unit_trace:
        assert abs(actual.trace().item() - 1) < 2e-13
        assert actual.norm().item() <= 1 + 2e-13
    delta = actual - exact
    panel = delta.reshape((2,) * 6)
    errors = torch.stack([torch.einsum(eq, panel).norm() for eq in
                          ("abcdbc->ad", "abcadc->bd", "abcabd->cd")])
    assert report.global_hs_error == pytest.approx(delta.norm().item(), abs=2e-12)
    assert report.max_local_rdm_error == pytest.approx(errors.max().item(), abs=2e-12)
    assert report.rms_local_rdm_error == pytest.approx(errors.square().mean().sqrt().item(), abs=2e-12)
    if chi == 4:
        torch.testing.assert_close(delta, torch.zeros_like(delta), atol=2e-13, rtol=0)
    else:
        assert report.global_hs_error > 1e-3


def test_default_density_norm_guard_uses_qr_on_fitting_bonds(monkeypatch):
    from pepsy.operators import _pauli_dmt as kernel

    def reject_svd(*args, **kwargs):
        pytest.fail("An exact guard check should not decompose a fitting bond with SVD")

    monkeypatch.setattr(kernel, "_svd", reject_svd)
    identity = qtn.MPO_product_operator([np.eye(2)] * 2)
    physical = qtn.MPO_product_operator([np.diag([.8, .2]), np.diag([1., 0.])])
    optimizer = MpoOptimizer(physical, chi=4, mode="dmt", contraction_opt="greedy")
    np.testing.assert_allclose(
        dense(optimizer.apply_mpo_sandwich(identity, cutoff=0.)), dense(physical), atol=2e-14,
    )

    indefinite = qtn.MPO_product_operator([np.diag([1.1, -.1]), np.diag([1., 0.])])
    optimizer = MpoOptimizer(indefinite, chi=4, mode="dmt", contraction_opt="greedy")
    before = optimizer.p
    with pytest.raises(FloatingPointError, match="Frobenius norm bound"):
        optimizer.apply_mpo_sandwich(identity, cutoff=0.)
    assert optimizer.p is before
    output = optimizer.apply_mpo_sandwich(identity, cutoff=0., density_norm_guard=False)
    np.testing.assert_allclose(dense(output), dense(indefinite), atol=2e-14)


def test_lattice_regions_follow_installed_layout_and_periodic_connected_triples():
    mapper = OneDMap(3, 3)
    opt = MpoOptimizer(qtn.MPO_identity(9), chi=16, mode="dmt", contraction_opt="greedy")
    logical_order = (7, 1, 2, 3, 4, 5, 6, 0, 8)
    opt.apply_layout(logical_order)
    regions = opt.dmt_lattice_regions(mapper, region_size=3, periodic=True)
    assert len(regions) == 42  # includes six straight cyclic three-spin lines
    _, sites = mapper.build()
    wrapped_corner = tuple(sorted(logical_order.index(sites[p]) for p in ((0, 0), (2, 0), (0, 2))))
    assert wrapped_corner in regions
    assert wrapped_corner not in opt.dmt_lattice_regions(mapper, region_size=3)
    with pytest.raises(ValueError, match="one position per MPO site"):
        opt.dmt_lattice_regions(OneDMap(2, 3))


@pytest.mark.parametrize("kind,cap", [("plaquettes", 40), ("l_shapes", 24)])
def test_2d_replay_checks_every_local_density_of_each_untruncated_target(kind, cap):
    initial, _, _ = mixture(9, rank=64)
    regions = fixed_square_regions(3, 3, map_mode="snake-row-major", kind=kind)
    supports = [(0, 5), (8, 1), (3, 4), (2, 1), (7, 8), (0, 1), (4, 5), (6, 2), (6, 7)]
    gates = [(gate(20 + i), w) for i, w in enumerate(supports)]
    saved_gates = [g.copy() for g, _ in gates]
    before = dense(initial)
    reference = before
    checked = []

    def check(candidate):
        nonlocal reference
        g, where = gates[len(checked)]
        full = embed(g, where, 9)
        target = full @ reference @ full.conj().T
        actual = dense(candidate)
        for region in regions:
            np.testing.assert_allclose(marginal(actual, 9, region), marginal(target, 9, region), atol=2e-12)
        assert abs(np.trace(actual) - np.trace(target)) < 2e-12
        reference = actual
        checked.append(1)
        return True

    opt = MpoOptimizer(initial, gates, chi=cap, mode="dmt", contraction_opt="greedy")
    with pytest.warns(RuntimeWarning, match="finite_check"):
        result = opt.run(cutoff=0., dmt_regions=regions, dmt_diagnostics=True, finite_check=check,
                         timing=True, fidelity_samples=0)
    assert len(checked) == len(gates)
    assert result.max_bond() <= cap
    assert max(b.discarded_weight for r in opt.get_dmt_reports() for b in r.bond_reports) > 1e-8
    assert opt.info_c["cur_orthog"] == (7, 7)
    assert len(opt.get_dmt_reports()[-1].bond_reports) == 1
    assert opt.norm_diagnostics()["cumulative_fidelity"] is None
    assert opt.get_norm_events() == []
    stages = opt.get_run_timing()["stages"]
    assert stages["dmt.interval"]["calls"] == 3
    assert stages["dmt.local"]["calls"] == 6
    assert {"dmt.target", "dmt.routed"}.isdisjoint(stages)
    np.testing.assert_array_equal(dense(initial), before)
    for (g, _), saved in zip(gates, saved_gates):
        np.testing.assert_array_equal(g, saved)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("variant", ["density", "operator"])
@pytest.mark.parametrize("exponent", [0., 2.])
def test_untruncated_replay_matches_complex_ket_bra_oracle_and_repeats(inplace, variant, exponent):
    initial, _, _ = mixture(4, rank=12)
    initial.exponent = exponent
    g, b = gate(), gate(32)
    queue = [((g, b), (3, 0)), ((np.diag([1., 1j]), None), (1,))]
    expected = dense(initial)
    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", inplace=inplace, contraction_opt="greedy")
    for _ in range(2):
        expected = embed(g, (3, 0), 4) @ expected @ embed(b, (3, 0), 4).conj().T
        expected = embed(np.diag([1., 1j]), (1,), 4) @ expected
        result = opt.run(cutoff=0., dmt_variant=variant)
        np.testing.assert_allclose(dense(result), expected, atol=2e-13)
    assert (result is initial) == inplace


def test_manual_dmt_compression_matches_operator_api():
    initial, _, _ = mixture(9)
    regions = fixed_square_regions(3, 3)
    expected = compress_mpo_dmt(initial, max_bond=30, regions=regions)
    opt = MpoOptimizer(initial, [], chi=30, contraction_opt="greedy")
    result, report = opt.compress_dmt(regions=regions, return_report=True)
    np.testing.assert_allclose(dense(result), dense(expected), atol=2e-13)
    assert opt.get_dmt_reports() == (report,)
    assert opt.mode == "quimb-direct"


@pytest.mark.parametrize("shape,cap", [
    ((4, 3), 48), ((4, 4), 64),
    pytest.param((6, 6), 96, marks=pytest.mark.slow),
    pytest.param((8, 8), 128, marks=pytest.mark.slow),
])
def test_larger_2d_computational_basis_mpo_against_positive_product_oracle(shape, cap):
    initial, weights, local = mixture(np.prod(shape), rank=max(72, cap + 8))
    regions = fixed_square_regions(*shape, map_mode="snake-row-major")
    result, report = compress_mpo_dmt(initial, max_bond=cap, regions=regions, return_report=True)
    assert result.max_bond() <= cap
    # Hilbert-Schmidt weights shrink exponentially with chain length for
    # trace-one densities. Use the maximally mixed norm as a physical scale.
    assert max(b.discarded_weight for b in report.bond_reports) > 1e-8 * 2. ** (-initial.L / 2)
    for region in regions:
        np.testing.assert_allclose(mpo_marginal(result, region), product_marginal(weights, local, region), atol=2e-11)
    np.testing.assert_allclose(mpo_marginal(result, ()), [[1.]], atol=2e-11)


def test_atomic_failure_and_transactional_steps_restore_dmt_state():
    initial, _, _ = mixture(9)
    opt = MpoOptimizer(initial, [(gate(), (0, 5))], chi=4, mode="dmt", contraction_opt="greedy")
    before = dense(opt.p)
    with pytest.raises(ValueError, match="protected budget"):
        opt.run(cutoff=0., dmt_regions=fixed_square_regions(3, 3))
    np.testing.assert_array_equal(dense(opt.p), before)
    assert opt.get_dmt_reports() == ()
    assert not opt._dmt_compression_seen
    assert opt.last_run_status == "failed"


@pytest.mark.parametrize("options,error", [
    ({"target_cutoff": 1e-8}, ValueError), ({"submpo_method": "src"}, ValueError),
    ({"fit_fallback": "svd"}, ValueError), ({"layout": [0, 1, 2, 3]}, ValueError),
    ({"dmt_regions": []}, ValueError), ({"dmt_variant": "bad"}, ValueError),
])
def test_incompatible_controls_fail_before_any_replay(options, error):
    opt = MpoOptimizer(qtn.MPO_identity(4), [(gate(), (0, 3))], chi=16, mode="dmt", contraction_opt="greedy")
    before = [a.copy() for a in opt.p.arrays]
    with pytest.raises(error):
        opt.run(**options)
    for a, b in zip(opt.p.arrays, before):
        np.testing.assert_array_equal(a, b)


def test_full_target_gate_factorization_has_no_hidden_cutoff(monkeypatch):
    original = qtn.MatrixProductOperator.from_dense.__func__
    cutoffs = []

    def checked(cls, *args, **kwargs):
        cutoffs.append(kwargs.get("cutoff"))
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(qtn.MatrixProductOperator, "from_dense", classmethod(checked))
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (0, 3))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.run(cutoff=0., dmt_update="full")
    assert cutoffs and all(c == 0. for c in cutoffs)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax", pytest.param("cupy", marks=pytest.mark.optional)])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_native_backend_replay_and_numpy_gate_constants(backend, dtype, request):
    module = pytest.importorskip(backend)
    initial, _, _ = mixture(4, rank=16, dtype=dtype)
    if backend == "torch":
        initial.apply_to_arrays(lambda a: module.as_tensor(a))
    elif backend == "jax":
        previous = module.config.x64_enabled
        request.addfinalizer(lambda: module.config.update("jax_enable_x64", previous))
        module.config.update("jax_enable_x64", True)
        jnp = pytest.importorskip("jax.numpy")
        initial.apply_to_arrays(jnp.asarray)
    elif backend == "cupy":
        try:
            if not module.cuda.runtime.getDeviceCount():
                pytest.skip("No CUDA device.")
        except module.cuda.runtime.CUDARuntimeError:
            pytest.skip("CUDA runtime unavailable.")
        initial.apply_to_arrays(module.asarray)
    g = gate().astype(dtype)
    before = dense(initial)
    queue = [(g, (0, 3)), (g, (2, 1)), (g, (3, 0))]
    reference = before
    checked = []

    def check(candidate):
        nonlocal reference
        _, where = queue[len(checked)]
        full = embed(g, where, 4)
        target = full @ reference @ full.conj().T
        for r in [(0, 1, 2), (1, 2, 3)]:
            np.testing.assert_allclose(mpo_marginal(candidate, r), marginal(target, 4, r),
                                       atol=2e-6 if dtype == "complex64" else 1e-12)
        reference = dense(candidate)
        checked.append(1)
        return True

    opt = MpoOptimizer(initial, queue, chi=10, mode="dmt", contraction_opt="greedy")
    with pytest.warns(RuntimeWarning, match="finite_check"):
        result = opt.run(finite_check=check, timing=True)
    assert len(checked) == 3
    stages = opt.get_run_timing()["stages"]
    assert stages["dmt.local"]["calls"] == 1
    assert stages["dmt.interval"]["calls"] == 2
    assert {"dmt.target", "dmt.routed"}.isdisjoint(stages)
    assert result[0].data.dtype == initial[0].data.dtype
    assert result[0].data.device == initial[0].data.device


def test_completed_steps_survive_failure_without_whole_run_atomicity():
    initial, _, _ = mixture(4, rank=16)
    g = gate()
    opt = MpoOptimizer(initial, [(g, (0, 3)), (g, (1, 2))], chi=10, mode="dmt", contraction_opt="greedy")
    checks = []

    def check(p):
        checks.append(dense(p))
        return len(checks) == 1

    with pytest.warns(RuntimeWarning, match="finite_check"):
        with pytest.raises(FloatingPointError, match="non-finite"):
            opt.run(cutoff=0., dmt_diagnostics=True, finite_check=check, atomic=False)
    np.testing.assert_allclose(dense(opt.p), checks[0], atol=1e-13)
    assert len(opt.get_dmt_reports()) == 1


def test_previous_fidelity_ledger_is_suppressed_after_dmt_and_resets_with_new_state():
    initial, _, _ = mixture(4, rank=16)
    opt = MpoOptimizer(initial, [(gate(), (0, 3))], chi=10, mode="svd", contraction_opt="greedy")
    opt.run(cutoff=0.)
    old_events = opt.get_norm_events()
    assert opt.norm_diagnostics()["cumulative_fidelity"] is not None
    opt.compress_dmt(variant="operator")
    assert opt.get_norm_events() == old_events
    assert opt.norm_diagnostics()["cumulative_fidelity"] is None
    opt.set_gates([(gate(2), (1, 2))])
    opt.run(mode="svd", cutoff=0.)
    assert opt.norm_diagnostics()["cumulative_fidelity"] is None
    opt.set_mpo(initial)
    opt.run(mode="svd", cutoff=0.)
    assert opt.norm_diagnostics()["cumulative_fidelity"] is not None


def test_atomic_rollback_restores_backend_dtype_after_complex_promotion():
    initial = qtn.MPO_identity(4, dtype="float64") / 16
    opt = MpoOptimizer(initial, [(gate(), (0, 3)), (gate(), (1, 2))],
                       chi=16, mode="dmt", contraction_opt="greedy")
    old_dtype = opt.backend_dtype
    count = []

    def check(p):
        count.append(1)
        return len(count) == 1

    with pytest.warns(RuntimeWarning, match="finite_check"):
        with pytest.raises(FloatingPointError):
            opt.run(cutoff=0., finite_check=check)
    assert opt.backend_dtype == old_dtype
    assert all(a.dtype == np.float64 for a in opt.p.arrays)


def test_torch_full_replay_gradient_of_protected_local_observable():
    torch = pytest.importorskip("torch")
    from pepsy.backends import TorchLinalgConfig

    initial, _, _ = mixture(4, rank=16)
    rho = dense(initial)
    rng = np.random.default_rng(33)
    h = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    # Keep the original physical generator for this lossy gradient regression.
    h = h.T + h.conj()
    observable = embed(np.diag([1., -1.]), (0,), 4)

    def reference(angle):
        u = embed(expm(-1j * angle * h), (0, 3), 4)
        v = embed(expm(-1j * angle * h), (2, 1), 4)
        w = embed(expm(-1j * angle * h), (3, 1), 4)
        return np.trace(observable @ w @ v @ u @ rho @ u.conj().T @ v.conj().T @ w.conj().T).real

    initial.apply_to_arrays(lambda a: torch.as_tensor(a))
    angle = torch.tensor(.13, dtype=torch.float64, requires_grad=True)
    with TorchLinalgConfig(stabilized=True, quimb_split_drivers=True, svd_gap_rtol=1e-9).activated():
        g = torch.matrix_exp(-1j * angle * torch.as_tensor(h))
        opt = MpoOptimizer(initial, [(g, (0, 3)), (g, (2, 1)), (g, (3, 1))],
                           chi=10, mode="dmt", contraction_opt="greedy")
        result = opt.run(cutoff=0., timing=True)
        assert opt.get_run_timing()["stages"]["dmt.target"]["calls"] == 1
        # Native contraction of a one-site observable, without host readout.
        value = torch.ones(1, dtype=torch.complex128)
        for i in range(result.L):
            bonds = (result.bond(i - 1, i),) if i else ()
            bonds += (result.bond(i, i + 1),) if i + 1 < result.L else ()
            t = result[i].transpose(*(bonds + (result.upper_ind(i), result.lower_ind(i))))
            a = t.data.reshape(value.shape[0], -1, 2, 2)
            diagonal = torch.diagonal(a, dim1=2, dim2=3)
            traced = diagonal[..., 0] - diagonal[..., 1] if i == 0 else diagonal.sum(-1)
            value = value @ traced
        value.real.sum().backward()
    expected = (reference(.130001) - reference(.129999)) / .000002
    assert abs(expected) > 1e-8
    np.testing.assert_allclose(angle.grad, expected, rtol=3e-3, atol=2e-7)


@pytest.mark.parametrize("where", [(2,), (0, 3)])
def test_nonunitary_gate_changes_trace_physically_without_hidden_normalization(where):
    initial, _, _ = mixture(4, rank=16)
    operator = np.diag(np.linspace(.2, .8, 2**len(where)))
    full = embed(operator, where, 4)
    expected = full @ dense(initial)
    opt = MpoOptimizer(initial, [((operator, None), where)], chi=10, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0.)
    assert abs(np.trace(expected) - 1.) > .1
    for r in [(0, 1, 2), (1, 2, 3)]:
        np.testing.assert_allclose(mpo_marginal(result, r), marginal(expected, 4, r), atol=1e-12)


def test_fixed_layout_preserves_logical_queue_and_physical_regions():
    local = [np.diag([.55 + .02 * i, .45 - .02 * i]) for i in range(6)]
    source = qtn.MPO_product_operator(local)
    g = gate()
    opt = MpoOptimizer(source, [(g, (0, 5))], chi=64, mode="dmt", contraction_opt="greedy")
    order = [3, 0, 4, 1, 5, 2]
    opt.apply_layout(order)
    regions = fixed_square_regions(3, 2, site_order=opt.logical_order)
    before = dense(opt.p)
    positions = tuple(order.index(i) for i in (0, 5))
    full = embed(g, positions, 6)
    expected = full @ before @ full.conj().T
    result = opt.run(cutoff=0., dmt_regions=regions)
    assert opt.logical_order == order
    for r in regions:
        np.testing.assert_allclose(mpo_marginal(result, r), marginal(expected, 6, r), atol=1e-12)


def test_larger_2d_identity_density_is_stationary_under_unitary_replay():
    source = qtn.MPO_identity(16, dtype="complex128") / 2**16
    regions = fixed_square_regions(4, 4, map_mode="snake-row-major")
    queue = [(gate(i), w) for i, w in enumerate([(0, 15), (1, 14), (6, 9)])]
    opt = MpoOptimizer(source, queue, chi=32, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0., dmt_regions=regions)
    assert result.max_bond() <= 32
    for r in regions:
        np.testing.assert_allclose(mpo_marginal(result, r), np.eye(16) / 16, atol=1e-12)
    np.testing.assert_allclose(opt.norm_diagnostics()["state_norm"], 2.**-8, rtol=1e-11)


@pytest.mark.parametrize("dtype,expected", [("complex64", 1e-6), ("complex128", 1e-12)])
def test_ordinary_compression_defaults_resolve_auto_and_preserve_explicit_zero(dtype, expected):
    initial, _, _ = mixture(6, rank=24, dtype=dtype)
    result, report = compress_mpo_dmt(initial, max_bond=14, return_report=True)
    opt = MpoOptimizer(initial, [], chi=14, contraction_opt="greedy")
    manual, class_report = opt.compress_dmt(return_report=True)
    assert report.cutoff == class_report.cutoff == expected
    assert report.cutoff_mode == class_report.cutoff_mode == "rel"
    np.testing.assert_allclose(dense(manual), dense(result), atol=1e-6 if dtype == "complex64" else 1e-14)
    _, zero = compress_mpo_dmt(initial, max_bond=14, cutoff=0., return_report=True)
    assert zero.cutoff == 0.


def test_local_nonunitary_density_update_keeps_physical_trace_and_norm():
    initial, _, _ = mixture(4, rank=16)
    loss = np.diag([.2, .4, .6, .8])
    queue = [(gate(), (0, 3)), ((loss, None), (2, 1))]
    reference = dense(initial)
    checked = []

    def check(candidate):
        nonlocal reference
        if not checked:
            full = embed(queue[0][0], queue[0][1], 4)
            target = full @ reference @ full.conj().T
        else:
            target = embed(loss, (2, 1), 4) @ reference
        for r in [(0, 1, 2), (1, 2, 3)]:
            np.testing.assert_allclose(mpo_marginal(candidate, r), marginal(target, 4, r), atol=1e-12)
        reference = dense(candidate)
        checked.append(1)
        return True

    opt = MpoOptimizer(initial, queue, chi=10, mode="dmt", contraction_opt="greedy")
    with pytest.warns(RuntimeWarning, match="finite_check"):
        result = opt.run(finite_check=check, timing=True)
    assert opt.get_run_timing()["stages"]["dmt.local"]["calls"] == 1
    assert abs(np.trace(reference) - 1) > .1
    np.testing.assert_allclose(opt.norm_diagnostics()["state_norm"], np.linalg.norm(reference), atol=1e-13)
    saved = dense(result)
    opt.set_gates([(gate(), (0, 3)), ((np.zeros((4, 4)), None), (1, 2))])
    with pytest.raises(ValueError, match="resolved nonzero trace"):
        opt.run()
    np.testing.assert_array_equal(dense(opt.p), saved)


def test_routed_failure_preserves_source_for_full_protected_fallback(monkeypatch):
    import pepsy.operators.mpo_dmt as kernel

    original, calls = kernel._apply_pair_exact, []

    def fail_after_move(*args, **kwargs):
        original(*args, **kwargs)
        calls.append(1)
        raise ValueError("DMT temporary protected budget exceeds the cap")

    monkeypatch.setattr(kernel, "_apply_pair_exact", fail_after_move)
    initial, _, _ = mixture(5, rank=12)
    queue = [(gate(), (0, 1)), (gate(32), (4, 0))]
    expected = dense(initial)
    for payload, where in queue:
        full = embed(payload, where, 5)
        expected = full @ expected @ full.conj().T
    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0., timing=True, dmt_update="canonical")
    assert calls == [1]
    assert opt.get_run_timing()["stages"]["dmt.target"]["calls"] == 2
    np.testing.assert_allclose(dense(result), expected, atol=2e-13)


def test_routing_preserves_regions_with_temporary_budget_above_final_cap(monkeypatch):
    from pepsy.operators._pauli_dmt import _PauliDMTWorkspace, _ProtectedBudgetError

    initial, _, _ = mixture(6, rank=32)
    regions = [(0, 1, 2, 3), (2, 3, 4, 5)]
    cap = 18
    original, injected = _PauliDMTWorkspace.split_pair, []

    def tighter_temporary_budget(self, bond, transfer=None, **kwargs):
        if (not injected and self.regions != tuple(regions) and bond == 2
                and transfer is not None and self.max_bond == cap):
            # Exercise a temporary conservative bound above the final cap;
            # all actual decompositions and marginal checks remain active.
            injected.append(1)
            raise _ProtectedBudgetError(bond, cap, 1, cap)
        return original(self, bond, transfer, **kwargs)

    monkeypatch.setattr(_PauliDMTWorkspace, "split_pair", tighter_temporary_budget)
    queue = [(gate(7), (1, 2)), (gate(8), (0, 5))]
    reference, checked = dense(initial), []

    def check(candidate):
        nonlocal reference
        payload, where = queue[len(checked)]
        full = embed(payload, where, 6)
        target = full @ reference @ full.conj().T
        for r in regions:
            np.testing.assert_allclose(mpo_marginal(candidate, r), marginal(target, 6, r), atol=2e-12)
        assert candidate.max_bond() <= cap
        reference = dense(candidate)
        checked.append(1)
        return True

    opt = MpoOptimizer(initial, queue, chi=cap, mode="dmt", contraction_opt="greedy")
    with pytest.warns(RuntimeWarning, match="finite_check"):
        opt.run(cutoff=0., dmt_regions=regions, finite_check=check, dmt_diagnostics=True,
                timing=True, dmt_update="canonical")
    assert opt.get_run_timing()["stages"]["dmt.target"]["calls"] == 1
    assert opt.get_run_timing()["stages"]["dmt.routed"]["calls"] == 1
    assert injected == [1]
    assert max(b.final_bond for b in opt.get_dmt_reports()[-1].bond_reports) > cap


@pytest.mark.parametrize("where", [(0, 5), (4, 1)])
def test_benchmark_reduced_density_gate_oracle_matches_dense_target(where):
    from examples.mpo_dmt_benchmark import unitary_target_panels

    initial, _, _ = mixture(6, rank=12)
    payload = gate()
    full = embed(payload, where, 6)
    expected = full @ dense(initial) @ full.conj().T
    regions = [(), (0, 1), (2, 3), (0, 2, 3, 5)]
    panels = unitary_target_panels(initial, payload, where, regions)
    for region, panel in panels.items():
        np.testing.assert_allclose(panel, marginal(expected, 6, region), atol=3e-14)


def test_benchmark_global_compression_error_matches_dense_difference():
    from examples.mpo_dmt_benchmark import compression_relative_error

    initial, weights, local = mixture(6, rank=24)
    result = compress_mpo_dmt(initial, max_bond=12)
    reference = dense(initial)
    expected = np.linalg.norm(dense(result) - reference) / np.linalg.norm(reference)
    assert expected > 1e-4
    assert compression_relative_error(result, weights, local) == pytest.approx(expected, rel=2e-10)


@pytest.mark.parametrize("g,width", [
    (np.kron(np.eye(2), np.array([[0., 1.], [1., 0.]])), 1),
    (np.eye(4)[[0, 1, 3, 2]], 4),
    (np.diag(np.exp(-1j * 1e-9 * np.array([1, -1, -1, 1]))), 4),
    (gate(7), 16),
])
def test_default_interval_factorizes_ordered_dense_gate_in_native_matrix_units(g, width, monkeypatch):
    from pepsy.optimizers.mpo import dmt

    initial = qtn.MPO_product_operator([np.diag([.4 + .04*i, .6 - .04*i]) for i in range(5)])
    where = (4, 0)
    full = embed(g, where, 5)
    expected = full @ dense(initial) @ full.conj().T
    transfer = dmt._transfer_mpo_dmt
    calls = []

    def checked(mpo, workspace, start, cores, **kwargs):
        calls.append(start)
        assert len(cores) == 5 and cores[1] is cores[2] is cores[3]
        assert cores[0].shape == (1, width, 4, 4)
        assert cores[-1].shape == (width, 1, 4, 4)
        assert all(c.dtype == g.dtype for c in cores)
        return transfer(mpo, workspace, start, cores, **kwargs)

    monkeypatch.setattr(dmt, "_transfer_mpo_dmt", checked)
    opt = MpoOptimizer(initial, [(g.reshape((2,) * 4), where)], chi=16, mode="dmt", contraction_opt="greedy")
    actual = opt.run(cutoff=0., timing=True)
    assert calls == [0] and "dmt.target" not in opt.get_run_timing()["stages"]
    np.testing.assert_allclose(dense(actual), expected, atol=2e-13, rtol=0.)


@pytest.mark.parametrize("backend", ["numpy", "torch", pytest.param("cupy", marks=pytest.mark.optional)])
def test_default_interval_handles_first_and_repeated_diagonal_gates(backend):
    initial, _, _ = mixture(5, rank=16)
    where = (4, 1)
    diagonal = np.diag(np.exp(1j * np.array([.2, -.3, .4, -.1])))
    full = embed(diagonal, where, 5)
    expected = dense(initial)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        initial.apply_to_arrays(torch.as_tensor)
        diagonal = torch.as_tensor(diagonal)
    elif backend == "cupy":
        cp = pytest.importorskip("cupy")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                pytest.skip("No CUDA device.")
        except cp.cuda.runtime.CUDARuntimeError:
            pytest.skip("CUDA runtime unavailable.")
        initial.apply_to_arrays(cp.asarray)
        diagonal = cp.asarray(diagonal)
    opt = MpoOptimizer(initial, [(diagonal, where)], chi=16, mode="dmt", contraction_opt="greedy")
    for options in ({}, {}, {"dmt_update": "interval"}):
        result = opt.run(cutoff=0., timing=True, fidelity_samples=0, **options)
        stages = opt.get_run_timing()["stages"]
        assert stages["dmt.interval"]["calls"] == 1
        assert {"dmt.target", "dmt.compress", "dmt.routed"}.isdisjoint(stages)
        expected = full @ expected @ full.conj().T
        np.testing.assert_allclose(dense(result), expected, atol=2e-12, rtol=0.)


@pytest.mark.parametrize("diagonal", [
    np.exp(-.17j * np.array([1, -1, -1, 1])),
    np.array([.4 + .1j, -.1j, -.1j, .4 + .1j]),
])
def test_ordinary_zz_conjugation_is_analytic_on_coherent_inputs(monkeypatch, diagonal):
    from pepsy.operators import mpo_dmt

    def forbidden(*args, **kwargs):
        pytest.fail("Structured ZZ gates should bypass generic factorization.")

    monkeypatch.setattr(mpo_dmt, "_two_site_transfer_mpo", forbidden)
    initial, _, _ = mixture(4, rank=8)
    gate = np.diag(diagonal)
    full = embed(gate, (3, 0), 4)
    expected = full @ dense(initial) @ full.conj().T
    opt = MpoOptimizer(initial, [(gate, (3, 0))], chi=16, mode="dmt", contraction_opt="greedy")
    result = opt.run(timing=True, cutoff=0.)
    assert "dmt.target" not in opt.get_run_timing()["stages"]
    np.testing.assert_allclose(dense(result), expected, atol=2e-13, rtol=0)


def test_first_interval_caps_oversized_spectators_after_exact_action():
    initial, _, _ = mixture(6, rank=32)
    where = (0, 2)
    diagonal = np.diag(np.exp(1j * np.array([.2, -.3, .4, -.1])))
    full = embed(diagonal, where, 6)
    target = full @ dense(initial) @ full.conj().T
    opt = MpoOptimizer(initial, [(diagonal, where)], chi=12, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0., timing=True, dmt_check_regions=True, fidelity_samples=0)
    stages = opt.get_run_timing()["stages"]
    assert stages["dmt.interval"]["calls"] == 1 and "dmt.target" not in stages
    assert result.max_bond() <= opt.chi
    assert np.linalg.norm(dense(result) - target) > 1e-8
    for start in range(4):
        region = tuple(range(start, start + 3))
        np.testing.assert_allclose(mpo_marginal(result, region), marginal(target, 6, region),
                                   atol=2e-12, rtol=0.)


def test_failed_first_interval_retries_from_intact_source(monkeypatch):
    from pepsy.optimizers.mpo import dmt

    initial, _, _ = mixture(4, rank=12)
    diagonal = np.diag([1., 1j, -1j, 1.])
    full = embed(diagonal, (0, 3), 4)
    expected = full @ dense(initial) @ full.conj().T
    opt = MpoOptimizer(initial, [(diagonal, (0, 3))], chi=16, mode="dmt", contraction_opt="greedy")
    transfer = dmt._transfer_mpo_dmt

    def fail_after_transfer(*args, **kwargs):
        transfer(*args, **kwargs)
        raise FloatingPointError("simulated interval preservation failure")

    monkeypatch.setattr(dmt, "_transfer_mpo_dmt", fail_after_transfer)
    result = opt.run(cutoff=0., timing=True, fidelity_samples=0)
    stages = opt.get_run_timing()["stages"]
    assert stages["dmt.interval"]["calls"] == stages["dmt.target"]["calls"] == 1
    np.testing.assert_allclose(dense(result), expected, atol=2e-12, rtol=0.)


@pytest.mark.parametrize("update,stage", [("canonical", "dmt.routed"), ("interval", "dmt.interval")])
@pytest.mark.parametrize("side", ["ket", "bra"])
def test_distant_density_updates_keep_nonunitary_target_scale(side, update, stage):
    initial, _, _ = mixture(5, rank=16)
    initial.exponent = 2.
    loss = np.diag([.2, .4, .6, .8])
    payload = (loss, None) if side == "ket" else (None, loss)
    queue = [(gate(), (1, 2)), (payload, (4, 0))]
    first = embed(queue[0][0], (1, 2), 5)
    expected = first @ dense(initial) @ first.conj().T
    full = embed(loss, (4, 0), 5)
    expected = full @ expected if side == "ket" else expected @ full
    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", contraction_opt="greedy")
    result = opt.run(cutoff=0., timing=True, dmt_update=update)
    assert opt.get_run_timing()["stages"][stage]["calls"] == 1
    assert opt.get_run_timing()["stages"]["dmt.target"]["calls"] == 1
    assert abs(np.trace(expected) - 100.) > 10.
    np.testing.assert_allclose(dense(result), expected, atol=2e-12)


@pytest.mark.parametrize("exponent,inplace", [(0., False), (2., True)])
@pytest.mark.parametrize("kind", ["pair", "ket", "bra", "tensor"])
def test_local_updates_match_dense_ket_bra_and_actual_canonical_gauge(exponent, inplace, kind):
    initial, _, _ = mixture(5, rank=20)
    initial.exponent = exponent
    g, b = gate(), gate(31)
    payload = {"pair": (g, b), "ket": (g, None), "bra": (None, b),
               "tensor": (g.reshape((2,) * 4), b.reshape((2,) * 4))}[kind]
    queue = [(gate(20), (0, 4)), (payload, (3, 2)), (payload, (0, 1)),
             (payload, (2, 1)), (gate(33), (4, 0)), (payload, (2, 1))]
    reference = dense(initial)
    checked = []

    def check(candidate):
        nonlocal reference
        p, where = queue[len(checked)]
        k, br = p if isinstance(p, tuple) else (p, p)
        ket = np.eye(4) if k is None else k.reshape(4, 4)
        bra = np.eye(4) if br is None else br.reshape(4, 4)
        target = embed(ket, where, 5) @ reference @ embed(bra, where, 5).conj().T
        np.testing.assert_allclose(dense(candidate), target, atol=3e-11)
        reference = dense(candidate)
        checked.append(1)
        return True

    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", inplace=inplace, contraction_opt="greedy")
    with pytest.warns(RuntimeWarning, match="finite_check"):
        result = opt.run(cutoff=0., dmt_variant="operator", finite_check=check,
                         dmt_diagnostics=True, timing=True)
    stages = opt.get_run_timing()["stages"]
    assert stages["dmt.local"]["calls"] == 4
    assert stages["dmt.interval"]["calls"] == 2
    assert {"dmt.target", "dmt.routed"}.isdisjoint(stages)
    assert (result is initial) == inplace
    center = opt.info_c["cur_orthog"][0]
    assert center == 2
    for site in range(result.L):
        t = result[site]
        if site == center:
            assert t.left_inds is None
            continue
        bond = result.bond(site, site + 1) if site < center else result.bond(site - 1, site)
        matrix = _host_array(t.transpose(*(tuple(i for i in t.inds if i != bond) + (bond,))).data)
        matrix = matrix.reshape(-1, t.ind_size(bond))
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=2e-12)


@pytest.mark.parametrize("inplace", [False, True])
def test_canonical_cache_survives_run_boundaries_and_one_site_actions(monkeypatch, inplace):
    from pepsy.optimizers.mpo import dmt

    initial, _, _ = mixture(6, rank=32)
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=12, mode="dmt", inplace=inplace,
                       contraction_opt="greedy")
    info = opt.info_c
    opt.run(cutoff=0., dmt_diagnostics=True, fidelity_samples=0)

    def forbidden(*args, **kwargs):
        raise AssertionError("warm canonical replay rebuilt a full target/workspace")

    monkeypatch.setattr(dmt, "_compress", forbidden)
    monkeypatch.setattr(opt, "_build_mpo_target", forbidden)
    monkeypatch.setattr(type(opt.p), "calc_current_orthog_center", forbidden)
    z = np.diag([1., -1.])
    one = expm(-.17j * np.array([[.4, 1. + .3j], [1. - .3j, -.4]]))
    actions = [(one, (4,)), ((np.diag([.7, 1.2]), None), (0,)),
               (gate(12), (2, 1)), ((None, one), (3,)), (gate(13), (4, 5))]
    for payload, where in actions:
        before = dense(opt.p)
        ket, bra = payload if isinstance(payload, tuple) else (payload, payload)
        target = before
        if ket is not None:
            target = embed(ket, where, 6) @ target
        if bra is not None:
            target = target @ embed(bra, where, 6).conj().T
        opt.set_gates([(payload, where)])
        opt.run(cutoff=0., dmt_diagnostics=True, fidelity_samples=0)
        assert opt.info_c is info
        actual = dense(opt.p)
        for j in range(4):
            region = tuple(range(j, j + 3))
            np.testing.assert_allclose(marginal(actual, 6, region), marginal(target, 6, region), atol=2e-12)
        assert opt.p.max_bond() <= 12
        assert abs(np.trace(actual) - np.trace(target)) < 1e-12
        center = info["cur_orthog"][0]
        for site in range(6):
            if site == center:
                assert opt.p[site].left_inds is None
                continue
            bond = opt.p.bond(site, site + 1) if site < center else opt.p.bond(site - 1, site)
            t = opt.p[site]
            data = _host_array(t.transpose(*(tuple(i for i in t.inds if i != bond) + (bond,))).data)
            matrix = data.reshape(-1, t.ind_size(bond))
            np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=2e-12)
        np.testing.assert_allclose(np.trace(marginal(actual, 6, (0,)) @ z),
                                   np.trace(marginal(target, 6, (0,)) @ z), atol=1e-12)


def test_full_dmt_update_remains_an_explicit_every_gate_reference():
    initial, _, _ = mixture(4, rank=12)
    queue = [(gate(), (0, 1)), (np.diag([1., 1j]), (3,)), (gate(16), (1, 2))]
    opt = MpoOptimizer(initial, queue, chi=16, mode="dmt", contraction_opt="greedy")
    info, expected = opt.info_c, dense(initial)
    for _ in range(2):
        for g, where in queue:
            full = embed(g, where, 4)
            expected = full @ expected @ full.conj().T
        opt.run(cutoff=0., dmt_update="full", fidelity_samples=0, timing=True)
        np.testing.assert_allclose(dense(opt.p), expected, atol=2e-13)
        assert opt.info_c is info
        assert opt.get_run_timing()["stages"]["dmt.compress"]["calls"] == len(queue)


@pytest.mark.parametrize("options, expected_sweeps", [({}, 0), ({"dmt_max_refinement_sweeps": 2}, 2)])
def test_dmt_replay_refinement_budget_defaults_to_zero(options, expected_sweeps):
    initial, _, _ = mixture(6, rank=14)
    opt = MpoOptimizer(initial, [(gate(), (2, 3))], chi=12, mode="dmt", contraction_opt="greedy")

    opt.run(dmt_truncation="optimized", dmt_diagnostics=True, **options)

    report, = opt.get_dmt_reports()
    assert opt._dmt_canonical_cache.workspace.max_refinement_sweeps == expected_sweeps
    assert bool(sum(bond.refinement_sweeps for bond in report.bond_reports)) == bool(expected_sweeps)


@pytest.mark.parametrize("update", ["sandwich", "transfer"])
@pytest.mark.parametrize("options, expected_sweeps", [({}, 0), ({"max_refinement_sweeps": 2}, 2)])
def test_direct_dmt_gate_refinement_budget_defaults_to_zero(update, options, expected_sweeps):
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, chi=16, mode="dmt", contraction_opt="greedy")
    regions = [(0, 2, 3)]

    if update == "sandwich":
        identity = qtn.MPO_identity(4, dtype="complex128")
        opt.apply_mpo_sandwich(identity, regions=regions, cutoff=0., **options)
    else:
        transfer = np.eye(4).reshape(1, 1, 4, 4)
        opt.apply_transfer_mpo(1, (transfer,), regions=regions, cutoff=0., **options)

    workspace = opt._dmt_canonical_cache.workspace
    assert workspace.truncation == "optimized"
    assert workspace.max_refinement_sweeps == expected_sweeps
    np.testing.assert_allclose(dense(opt.p), dense(initial), atol=2e-13)


@pytest.mark.parametrize("change", ["array", "transpose", "state", "set_mpo", "canonize", "sync",
                                    "buffer_and_sync", "mode", "chi", "chi_lower", "cutoff", "regions",
                                    "truncation", "diagnostics", "checks", "exponent", "info"])
def test_canonical_cache_rebuilds_after_state_or_policy_changes(monkeypatch, change):
    from pepsy.optimizers.mpo import dmt

    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (1, 2))], chi=16, mode="dmt", contraction_opt="greedy")
    info = opt.info_c
    opt.run(cutoff=0., fidelity_samples=0)
    options = dict(cutoff=0., fidelity_samples=0)
    if change == "array":
        opt.p[0].modify(data=opt.p[0].data.copy() * 1.001)
    elif change == "transpose":
        opt.p[0].transpose_(*reversed(opt.p[0].inds))
    elif change == "state":
        opt.p = opt.p.copy()
    elif change == "set_mpo":
        opt.set_mpo(initial)
    elif change == "canonize":
        opt.canonize_mpo(opt.p, 0)
    elif change == "sync":
        opt.p.canonicalize_(0)
        opt.sync_canonicalization()
    elif change == "buffer_and_sync":
        opt.p[0].data[...] *= 1.001
        opt.sync_canonicalization()
    elif change == "mode":
        opt.set_mode("direct").set_mode("dmt")
    elif change == "chi":
        opt.chi = 32
    elif change == "chi_lower":
        opt.chi = 8
    elif change == "cutoff":
        options["cutoff"] = 1e-13
    elif change == "regions":
        options["dmt_regions"] = [(0, 1), (2, 3)]
    elif change == "truncation":
        options.update(dmt_truncation="optimized", dmt_max_refinement_sweeps=0)
    elif change == "diagnostics":
        options["dmt_diagnostics"] = True
    elif change == "checks":
        options["dmt_check_regions"] = True
    elif change == "exponent":
        opt.p.exponent += 1
    else:
        opt.info_c["cur_orthog"] = (0, opt.p.L - 1)
    before = dense(opt.p)
    target = embed(gate(), (1, 2), 4)
    calls, compress = [], dmt._compress

    def counted(*args, **kwargs):
        calls.append(1)
        return compress(*args, **kwargs)

    monkeypatch.setattr(dmt, "_compress", counted)
    opt.run(**options)
    assert calls == [1]
    assert opt.info_c is info
    expected = target @ before @ target.conj().T
    assert opt.p.max_bond() <= opt.chi
    if change in {"cutoff", "chi_lower"}:
        # A residual cutoff can change unprotected global data even at this
        # cap; the contract remains preservation of each current target RDM.
        for region in ((0, 1, 2), (1, 2, 3)):
            np.testing.assert_allclose(marginal(dense(opt.p), 4, region),
                                       marginal(expected, 4, region), atol=2e-12)
    else:
        np.testing.assert_allclose(dense(opt.p), expected, atol=2e-12)


@pytest.mark.parametrize("atomic", [True, False])
def test_canonical_cache_is_consistent_after_a_failed_warm_gate(atomic):
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.run(cutoff=0., fidelity_samples=0)
    info, before = opt.info_c, dense(opt.p)
    good = gate(16)
    opt.set_gates([(good, (2, 3)), (np.full((2, 2), np.nan + 0j), (0,))])
    with pytest.raises(FloatingPointError, match="nonfinite"):
        opt.run(cutoff=0., fidelity_samples=0, atomic=atomic)
    assert opt.info_c is info
    full = embed(good, (2, 3), 4)
    expected = before if atomic else full @ before @ full.conj().T
    np.testing.assert_allclose(dense(opt.p), expected, atol=2e-13)
    opt.set_gates([(good, (0, 1))])
    opt.run(cutoff=0., fidelity_samples=0)
    full = embed(good, (0, 1), 4)
    np.testing.assert_allclose(dense(opt.p), full @ expected @ full.conj().T, atol=2e-13)


def test_torch_buffer_version_invalidates_canonical_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    from pepsy.optimizers.mpo import dmt

    torch.set_num_threads(1)
    initial, _, _ = mixture(4, rank=12)
    initial.apply_to_arrays(lambda a: torch.tensor(a, dtype=torch.complex128))
    opt = MpoOptimizer(initial, [(gate(), (1, 2))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.run(cutoff=0., fidelity_samples=0)
    with torch.no_grad():
        opt.p[0].data.mul_(1.001)
    expected = dense(opt.p)
    calls, compress = [], dmt._compress

    def counted(*args, **kwargs):
        calls.append(1)
        return compress(*args, **kwargs)

    monkeypatch.setattr(dmt, "_compress", counted)
    opt.run(cutoff=0., fidelity_samples=0)
    full = embed(gate(), (1, 2), 4)
    np.testing.assert_allclose(dense(opt.p), full @ expected @ full.conj().T, atol=2e-13)
    assert calls == [1]


@pytest.mark.parametrize("value", ["none", False])
def test_dmt_update_option_is_validated_without_changing_state(value):
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (1, 2))], chi=16, mode="dmt", contraction_opt="greedy")
    before = dense(opt.p)
    with pytest.raises(ValueError, match="dmt_update"):
        opt.run(dmt_update=value)
    np.testing.assert_array_equal(dense(opt.p), before)


def test_manual_compression_seeds_the_default_canonical_replay_cache(monkeypatch):
    from pepsy.optimizers.mpo import dmt

    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.compress_dmt(cutoff=0., check_regions=False, max_refinement_sweeps=0)
    before = dense(opt.p)

    def forbidden(*args, **kwargs):
        raise AssertionError("manual DMT preparation was discarded")

    monkeypatch.setattr(dmt, "_compress", forbidden)
    opt.run(cutoff=0., fidelity_samples=0)
    full = embed(gate(), (0, 1), 4)
    np.testing.assert_allclose(dense(opt.p), full @ before @ full.conj().T, atol=2e-13)


@pytest.mark.parametrize("variant", ["density", "operator"])
def test_warm_one_site_zero_trace_respects_the_selected_variant(variant):
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.run(cutoff=0., dmt_variant=variant, fidelity_samples=0)
    before = dense(opt.p)
    opt.set_gates([((np.zeros((2, 2)), None), (2,))])
    if variant == "density":
        with pytest.raises(ValueError, match="nonzero trace"):
            opt.run(cutoff=0., dmt_variant=variant, fidelity_samples=0)
        np.testing.assert_allclose(dense(opt.p), before, atol=1e-15)
    else:
        opt.run(cutoff=0., dmt_variant=variant, fidelity_samples=0)
        assert np.linalg.norm(dense(opt.p)) == 0.


def test_warm_torch_one_site_gate_retains_complex128_gradients():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    initial, _, _ = mixture(4, rank=12)
    initial.apply_to_arrays(lambda a: torch.tensor(a, dtype=torch.complex128))
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode="dmt", contraction_opt="greedy")
    opt.run(cutoff=0., fidelity_samples=0)
    before = torch.tensor(dense(opt.p), dtype=torch.complex128)
    angle = torch.tensor(.21, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.complex128)
    z = torch.diag(torch.tensor([1., -1.], dtype=torch.complex128))
    unitary = torch.matrix_exp(-1j * angle * x)
    opt.set_gates([(unitary, (1,))])
    opt.run(cutoff=0., fidelity_samples=0)
    value = torch.ones(1, dtype=torch.complex128)
    for site in range(4):
        bonds = (opt.p.bond(site - 1, site),) if site else ()
        bonds += (opt.p.bond(site, site + 1),) if site < 3 else ()
        t = opt.p[site].transpose(*(bonds + (opt.p.upper_ind(site), opt.p.lower_ind(site))))
        core = t.data.reshape(value.shape[0], -1, 2, 2)
        operator = z if site == 1 else torch.eye(2, dtype=torch.complex128)
        value = torch.einsum("a,abij,ji->b", value, core, operator)
    full = torch.kron(torch.eye(2, dtype=torch.complex128), torch.kron(unitary, torch.eye(4, dtype=torch.complex128)))
    observable = torch.kron(torch.eye(2, dtype=torch.complex128), torch.kron(z, torch.eye(4, dtype=torch.complex128)))
    exact = torch.trace(observable @ full @ before @ full.mH).real
    actual_grad, = torch.autograd.grad(value[0].real, angle, retain_graph=True)
    exact_grad, = torch.autograd.grad(exact, angle)
    torch.testing.assert_close(value[0].real, exact, atol=2e-13, rtol=1e-12)
    torch.testing.assert_close(actual_grad, exact_grad, atol=2e-13, rtol=1e-12)
    assert all(t.data.dtype == torch.complex128 for t in opt.p)


def test_warm_jax_one_site_gate_keeps_the_cached_center(monkeypatch):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from pepsy.optimizers.mpo import dmt

    with jax.enable_x64(True):
        initial, _, _ = mixture(4, rank=12)
        initial.apply_to_arrays(lambda a: jnp.asarray(a, dtype=jnp.complex128))
        opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode="dmt", contraction_opt="greedy")
        opt.run(cutoff=0., fidelity_samples=0)
        before, info = dense(opt.p), opt.info_c
        one = np.diag([1., 1j])
        opt.set_gates([(one, (2,))])

        def forbidden(*args, **kwargs):
            raise AssertionError("JAX warm replay rebuilt its canonical workspace")

        monkeypatch.setattr(dmt, "_compress", forbidden)
        opt.run(cutoff=0., fidelity_samples=0)
        full = embed(one, (2,), 4)
        np.testing.assert_allclose(dense(opt.p), full @ before @ full.conj().T, atol=2e-13)
        assert opt.info_c is info and info["cur_orthog"] == (2, 2)
        assert all(t.data.dtype == jnp.complex128 for t in opt.p)


@pytest.mark.parametrize("mode", ["direct", "svd", "dmrg"])
@pytest.mark.parametrize("update", ["canonical", "full"])
def test_nondefault_dmt_update_is_rejected_for_other_modes(mode, update):
    initial, _, _ = mixture(4, rank=12)
    opt = MpoOptimizer(initial, [(gate(), (0, 1))], chi=16, mode=mode, contraction_opt="greedy")
    before = dense(opt.p)
    with pytest.raises(ValueError, match="dmt_.*require"):
        opt.run(dmt_update=update)
    np.testing.assert_array_equal(dense(opt.p), before)
