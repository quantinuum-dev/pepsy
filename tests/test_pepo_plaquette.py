"""Physical references for joint trace maps and loop corrections."""

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.operators import PauliPEPO
from pepsy.optimizers import PepoOptimizer


def _example(width):
    rng = np.random.default_rng(102)
    network = qtn.PEPS.rand(2, width, 2, phys_dim=4, dtype="float64", seed=88)
    for t in network:
        data = rng.normal(size=t.shape) * 0.23
        data[(0,) * data.ndim] = 1
        t.modify(data=data)
    gate = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    return PauliPEPO(network), gate, ((1, 1), (0, 1))


def _pair(rho, width, sites, gate=None):
    """Dense sandwich or unnormalized partial trace, in the supplied gate order."""
    n = 2 * width
    axes = [width * x + y for x, y in sites]
    order = axes + [i for i in range(n) if i not in axes]
    order += [n + i for i in order]
    panel = rho.reshape((2,) * (2 * n)).transpose(order).reshape(4, 2 ** (n - 2), 4, 2 ** (n - 2))
    if gate is None:
        return np.trace(panel, axis1=1, axis2=3)
    target = np.einsum("ai,ixjy,bj->axby", gate, panel, gate.conj())
    return target.reshape((2,) * (2 * n)).transpose(np.argsort(order)).reshape(rho.shape)


def _weighted_norm(rho, width, alpha):
    # Transform all 4**n Pauli coefficients directly on the dense operator.
    n = 2 * width
    pauli = np.array(
        [
            np.eye(2),
            [[0.0, 1], [1, 0]],
            [[0, -1j], [1j, 0]],
            np.diag([1.0, -1.0]),
        ]
    ).reshape(4, 4).conj() / np.sqrt(2)
    pauli[1:] *= alpha
    axes = [j for i in range(n) for j in (i, i + n)]
    coeff = rho.reshape((2,) * (2 * n)).transpose(axes).reshape((4,) * n)
    for _ in range(n):
        coeff = np.tensordot(coeff, pauli, axes=(0, 1))
    return np.linalg.norm(coeff)


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("alpha", [0.4, 1.0])
@pytest.mark.parametrize("protection", [None, "adaptive", "trace"])
@pytest.mark.parametrize("native", [True, False])
def test_complete_plaquette_matches_dense_metrics(width, alpha, protection, native):
    op, gate, sites = _example(width)
    if not native:
        op = op.to_pepo()
        # A nonunitary complex gauge makes bra/ket and transpose errors visible.
        a, b = sites[0], (1, 0)
        ix = op.bond(a, b)
        gauge = np.array([[1.0, 0.25j], [0.6 + 0.1j, 1j]])
        op[a].gate_(gauge, ix)
        op[b].gate_(np.linalg.inv(gauge).T, ix)
    initial = (op.to_pepo() if native else op).to_dense()
    target = _pair(initial, width, sites, gate)
    opt = PepoOptimizer(
        op,
        [(gate, sites)],
        chi=4,
        mode="protected-svd" if protection else "weighted-svd",
        protection=protection,
        environment="bp",
        pauli_weight=alpha,
        bp_iterations=100,
        loop_correction="plaquette",
    )
    out = opt.run()
    assert out.max_bond() <= 4
    actual = (out.to_pepo() if native else out).to_dense()
    delta = actual - target
    (info,) = opt.get_step_records()
    assert info["loop_plaquettes"] == width - 1
    assert info["loop_error"] == pytest.approx(
        _weighted_norm(delta, width, alpha) / _weighted_norm(target, width, alpha), abs=1e-12, rel=0
    )
    assert info["loop_error"] <= info["loop_initial_error"]
    if protection is None:
        assert info["loop_updates"] > 0
        assert "loop_trace_error" not in info
        return
    assert info["border_residual"] < 1e-10
    assert info["loop_trace_error"] <= info["loop_initial_trace_error"] + 1e-12
    assert info["loop_trace_error"] == pytest.approx(
        abs(np.trace(delta) / np.trace(target)), abs=1e-12
    )
    pair_error = np.linalg.norm(_pair(delta, width, sites)) / np.linalg.norm(
        _pair(target, width, sites)
    )
    assert info["loop_pair_residual"] == pytest.approx(pair_error, abs=1e-12, rel=0)
    if info.get("effective_protection") == "projected-pair":
        assert pair_error <= info["loop_initial_pair_residual"] + 1e-12
    if native:
        np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)


def test_plaquette_cuts_use_incoming_messages_on_independent_branches():
    op, gate, _ = _example(3)
    # Give the two sites outside the left square a trivial shared bond.
    # Their nontrivial incoming trace and norm messages are now exact.
    outside = (0, 2), (1, 2)
    bond = op.network.bond(*outside)
    for site in outside:
        op.network[site].gate_(np.array([[1.0, 0.4]]), bond)
    sites = (0, 0), (1, 0)
    target = _pair(op.to_pepo().to_dense(), 3, sites, gate)
    opt = PepoOptimizer(
        op,
        [(gate, sites)],
        chi=3,
        mode="protected-svd",
        protection="trace",
        environment="bp",
        pauli_weight=0.4,
        bp_iterations=100,
        bp_tol=1e-12,
        loop_correction="plaquette",
    )
    delta = opt.run().to_pepo().to_dense() - target
    (info,) = opt.get_step_records()
    assert info["loop_plaquettes"] == 1
    assert info["loop_error"] == pytest.approx(
        _weighted_norm(delta, 3, 0.4) / _weighted_norm(target, 3, 0.4), abs=1e-11, rel=0
    )
    assert info["loop_pair_residual"] == pytest.approx(
        np.linalg.norm(_pair(delta, 3, sites)) / np.linalg.norm(_pair(target, 3, sites)),
        abs=1e-11,
        rel=0,
    )


@pytest.mark.parametrize("env", ["su", "bp"])
@pytest.mark.parametrize("trace", ["exact", "boundary-mps"])
@pytest.mark.parametrize("alpha", [0.4, 1.0])
@pytest.mark.parametrize("native", [True, False])
def test_joint_trace_and_wide_patch_against_dense_operator(env, trace, alpha, native):
    op, gate, sites = _example(4)
    if not native:
        op = op.to_pepo()
        # The complex gauge crosses the right boundary of the active column.
        a, b = sites[0], (1, 2)
        ix = op.bond(a, b)
        g = np.array([[1, 0.3j], [0.4 - 0.1j, 0.8j]])
        op[a].gate_(g, ix)
        op[b].gate_(np.linalg.inv(g).T, ix)
    initial = (op.to_pepo() if native else op).to_dense()
    # Nonunitary evolution must retain the new unnormalized pair.
    gate = gate @ np.diag([0.7, 1.2, 1.4, 0.9])
    target = _pair(initial, 4, sites, gate)
    opts = dict(
        chi=4,
        mode="protected-svd",
        environment=env,
        pauli_weight=alpha,
        bp_iterations=50,
        trace_environment=trace,
        boundary_chi=16 if trace == "boundary-mps" else None,
    )
    for loop, radius in (("plaquette", 0), ("plaquette", 1), ("full", 0)):
        opt = PepoOptimizer(op, [(gate, sites)], loop_correction=loop, loop_radius=radius, **opts)
        output = opt.run()
        actual = (output.to_pepo() if native else output).to_dense()
        (info,) = opt.get_step_records()
        assert info["kept_rank"] == 4 < info["target_rank"]
        assert info["protected_residual"] < 1e-11 and info["trace_error"] < 1e-11
        assert info["border_residual"] is None and "trace_converged" not in info
        assert info["loop_error"] <= info["loop_initial_error"]
        assert info["trace_map_rank"] > 1
        np.testing.assert_allclose(
            _pair(actual, 4, sites), _pair(target, 4, sites), atol=1e-11, rtol=0
        )
        if loop == "plaquette" and radius == 0:
            assert info["loop_cuts"] == 2 and info["loop_sites"] == 6
            assert info["loop_boundary"] == env
        else:
            assert info["loop_plaquettes"] == 3 and info["loop_sites"] == 8
            assert info["loop_cuts"] == 0
            assert info["loop_error"] == pytest.approx(
                _weighted_norm(actual - target, 4, alpha) / _weighted_norm(target, 4, alpha),
                abs=1e-12,
                rel=0,
            )


def test_truncated_boundary_protects_its_own_map_only():
    op, gate, sites = _example(4)
    target = _pair(op.to_pepo().to_dense(), 4, sites, gate)
    opt = PepoOptimizer(
        op,
        [(gate, sites)],
        chi=4,
        mode="protected-svd",
        trace_environment="boundary-mps",
        boundary_chi=1,
        pauli_weight=0.4,
    )
    actual = opt.run().to_pepo().to_dense()
    (info,) = opt.get_step_records()
    assert info["protected_residual"] < 1e-12
    assert info["boundary_axis"] == "y" and info["boundary_chi"] == 1
    assert np.linalg.norm(_pair(actual - target, 4, sites)) > 1e-4


@pytest.mark.parametrize("axis", [0, 1])
def test_growing_overlapping_squares_preserves_custom_geometry(axis):
    network = qtn.PEPS.rand(
        4,
        4,
        2,
        phys_dim=4,
        dtype="float64",
        seed=101,
        x_tag_id="Row{}",
        y_tag_id="Col{}",
        site_tag_id="S{}-{}",
    )
    for tensor in network:
        data = tensor.data * 0.2
        data[(0,) * tensor.ndim] = 1.0
        tensor.modify(data=data)
    network[2, 2].add_tag("spectator")
    op = PauliPEPO(network)
    sites = (1, 1), ((1, 2) if axis == 0 else (2, 1))
    gate = _example(3)[1]
    opts = dict(
        chi=4, mode="protected-svd", pauli_weight=0.4, loop_correction="plaquette", loop_radius=1
    )
    opt = PepoOptimizer(
        op, [(gate, sites)], trace_environment="boundary-mps", boundary_chi=32, **opts
    )
    actual = opt.run()
    (info,) = opt.get_step_records()
    assert info["boundary_axis"] == "xy"[axis]
    assert (info["loop_plaquettes"], info["loop_sites"], info["loop_cuts"]) == (7, 14, 4)
    assert actual.network[2, 2].tags == network[2, 2].tags
    assert actual.network.x_tag_id == "Row{}" and actual.network.y_tag_id == "Col{}"
    # Compare the complete active block without expanding 4**16 entries.
    direct = PepoOptimizer(op, [(gate, sites)], trace_environment="exact", **opts).run()

    def block(state):
        left, right = (state.network[site] for site in sites)
        return left @ right

    np.testing.assert_allclose(block(actual).data, block(direct).data, atol=1e-10, rtol=0)


def test_boundary_cache_excludes_strip_and_invalidates_changed_sides():
    op, gate, sites = _example(4)
    field = np.array([[1, 0.2j], [0, 0.8]])
    gates = [
        (gate, sites),
        (gate, sites[::-1]),
        (field, (0, 3)),
        (gate, sites),
        (gate, ((1, 2), (1, 1))),
        (gate, sites),
    ]
    opts = dict(chi=4, mode="protected-svd", environment="su", pauli_weight=0.4)
    opt = PepoOptimizer(op, gates, trace_environment="boundary-mps", boundary_chi=64, **opts)
    actual = opt.run().to_pepo().to_dense()
    records = opt.get_step_records()
    assert [r["boundary_hits"] for r in records] == [0, 2, 1, 0, 1]
    assert records[3]["boundary_axis"] == "x"
    other = PepoOptimizer(op, gates, trace_environment="exact", **opts)
    np.testing.assert_allclose(actual, other.run().to_pepo().to_dense(), atol=1e-10, rtol=0)


def test_su_gauges_close_both_layers_without_bp(monkeypatch):
    from pepsy.optimizers import _pepo_protected as replay

    def fail(*args, **kwargs):
        pytest.fail("SU closures must not solve BP")

    monkeypatch.setattr(replay, "one_norm_bp", fail)
    monkeypatch.setattr(replay, "two_norm_bp", fail)
    op, gate, _ = _example(3)
    sites = (0, 0), (1, 0)
    absorbed = op.copy()
    gauges = {}
    for i in range(2):
        ix = op.network.bond((i, 1), (i, 2))
        gauges[ix] = np.array([1.0, 0.15 + 0.1 * i])
        # sqrt(lambda) on the retained index contributes once to the
        # linear trace and twice to the double-layer norm.
        absorbed.network[i, 1].gate_(np.diag(np.sqrt(gauges[ix])), ix)
    opts = dict(
        chi=3,
        mode="protected-svd",
        protection="trace",
        environment="su",
        trace_environment="su",
        loop_correction="plaquette",
        pauli_weight=0.4,
    )
    opt = PepoOptimizer(op, [(gate, sites)], su_gauges=gauges, **opts)
    other = PepoOptimizer(absorbed, [(gate, sites)], **opts)
    output = opt.run().copy()
    expected = other.run()
    for i in range(2):
        ix = output.network.bond((i, 1), (i, 2))
        output.network[i, 1].gate_(np.diag(np.sqrt(gauges[ix])), ix)
    np.testing.assert_allclose(
        output.to_pepo().to_dense(), expected.to_pepo().to_dense(), atol=1e-11
    )
    (info,) = opt.get_step_records()
    (ref,) = other.get_step_records()
    assert info["loop_boundary"] == "su" and info["loop_cuts"] == 2
    assert "trace_checks" not in info and "norm_checks" not in info
    for key in ("loop_error", "loop_initial_error", "loop_trace_error", "loop_pair_residual"):
        assert info[key] == pytest.approx(ref[key], abs=1e-12)
    assert len(gauges) == 2 and len(opt.su_gauges) == 3


def test_opt_in_su_gauges_follow_the_basis_across_runs():
    op, gate, sites = _example(3)
    second = (gate, ((0, 0), (0, 1)))
    opts = dict(
        chi=3, mode="weighted-svd", environment="su", loop_correction="plaquette", pauli_weight=0.4
    )
    combined = PepoOptimizer(op, [(gate, sites), second], **opts).run()
    separate = PepoOptimizer(op, [(gate, sites)], su_gauges={}, **opts)
    separate.run()
    separate.gates = [second]
    actual = separate.run()
    np.testing.assert_allclose(
        actual.to_pepo().to_dense(), combined.to_pepo().to_dense(), atol=1e-11
    )
    assert len(separate.su_gauges) == 2
    for ix, s in separate.su_gauges.items():
        assert s.shape == (actual.network.ind_size(ix),)
        assert max(s) == 1.0
        for bad in (s[:-1], -s, s * np.nan, s.astype(complex)):
            with pytest.raises(ValueError, match="su_gauges"):
                PepoOptimizer(actual, su_gauges={ix: bad}, **opts)


def test_joint_rank_feasibility_and_constructive_solution():
    op, gate, sites = _example(2)
    target = _pair(op.to_pepo().to_dense(), 2, sites, gate)
    opts = dict(mode="protected-svd", trace_environment="exact", pauli_weight=0.4)
    opt = PepoOptimizer(op, [(gate, sites)], chi=2, **opts)
    actual = opt.run().to_pepo().to_dense()
    (info,) = opt.get_step_records()
    assert info["solver"] == "joint-construct"
    assert info["trace_map_rank"] == info["kept_rank"] == 2
    np.testing.assert_allclose(_pair(actual, 2, sites), _pair(target, 2, sites), atol=1e-12)
    with pytest.raises(ValueError, match="pair rank"):
        PepoOptimizer(op, [(gate, sites)], chi=1, **opts).run()
    with pytest.raises(FloatingPointError, match="max_weighted_norm_ratio"):
        PepoOptimizer(op, [(gate, sites)], chi=2, max_weighted_norm_ratio=1.1, **opts).run()
    with pytest.raises(ValueError, match="pauli_weight"):
        PepoOptimizer(op, [(gate, sites)], chi=2, **{**opts, "pauli_weight": 1e-5}).run()


@pytest.mark.parametrize("trace", ["exact", "boundary-mps"])
def test_joint_trace_budget_and_rollback(trace):
    from pepsy.bp._compression_utils import CompressionBudgetError

    op, gate, sites = _example(4)
    opt = PepoOptimizer(
        op,
        [(np.diag([1.0, 0.3]), (0, 0)), (gate, sites)],
        mode="protected-svd",
        chi=4,
        trace_environment=trace,
        boundary_chi=8 if trace == "boundary-mps" else None,
        su_gauges={},
        loop_max_elements=1,
    )
    with pytest.raises(CompressionBudgetError, match=trace):
        opt.run(physical_diagnostics="trace")
    np.testing.assert_array_equal(opt.state.to_pepo().to_dense(), op.to_pepo().to_dense())
    assert not opt.su_gauges and not opt.get_step_records() and not opt.get_physical_diagnostics()


@pytest.mark.parametrize(
    "options",
    [
        dict(trace_environment="wrong"),
        dict(trace_environment="boundary-mps"),
        dict(trace_environment="boundary-mps", boundary_chi=True),
        dict(trace_environment="boundary-mps", boundary_chi=8, fit_mode="dmrg"),
        dict(trace_environment="exact", boundary_chi=4),
        dict(trace_environment="exact", protection="adaptive"),
        dict(trace_environment="exact", truncation="projected"),
        dict(trace_environment="su", bp_schedule="local"),
        dict(trace_environment="su", mode="weighted-svd"),
        dict(su_gauges={"missing": [1.0]}),
        dict(su_gauges={}, environment="bp"),
    ],
)
def test_invalid_trace_options(options):
    op, _, _ = _example(2)
    with pytest.raises(ValueError):
        PepoOptimizer(op, chi=4, **{"mode": "protected-svd", **options})
