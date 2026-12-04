"""Coefficient-frame compression parity with the ordinary MPS engine."""

import numpy as np
import pytest

pytest.importorskip("stim")
qtn = pytest.importorskip("quimb.tensor")

from pepsy.optimizers import MpsOptimizer, StabilizerMpsSimulator
from pepsy.optimizers.stabilizer_tn.operators import pauli_combo_submpo

pytestmark = [pytest.mark.core, pytest.mark.optional]


@pytest.mark.parametrize("subnormal_pivot", [False, True])
def test_torch_direct_qr_recovers_ill_scaled_factors(subnormal_pivot):
    """Exercise the Quimb split on QR inputs from two cultivation failures."""
    torch = pytest.importorskip("torch")
    from quimb.tensor.decomp import qr_stabilized

    from pepsy import TorchLinalgConfig, backend_torch

    if subnormal_pivot:
        a = -0.4999999999999999
        b = -3.987463999926792e-17
        c = -2.2227587494850775e-162j
        zero_row = [0, 0, 0, 0]
        entries = [
            [-0.5 + 1.2724376887743234e-178j, a - 2.222758749485078e-162j,
             a + 1.272437688774323e-178j, -a - 1.272437688774323e-178j],
            zero_row,
            [0, b + 1.0147598952275332e-194j, b + c, -b - c],
            zero_row,
            [0, 0, -5e-324, 5e-324],
            zero_row,
            zero_row,
            zero_row,
        ]
    else:
        a = -5.635362925894617e-132 + 1.0322269502586205e-132j
        b = -7.718751440188806e-34
        c = -8.699593140047135e-165 + 1.593500651782085e-165j
        entries = [
            [-0.5, -0.5, -0.5, 0.5],
            [a, a, a, -a],
            [0, b, 5.04638506981551e-87 - 3.153990668634693e-88j, -b],
            [0, c, 5.62252958306471e-218 - 1.3972805757420904e-218j, -c],
        ]
    x = torch.tensor(entries, dtype=torch.complex128, device="cpu")
    with TorchLinalgConfig().activated():
        sim = StabilizerMpsSimulator(2, to_backend=backend_torch(dtype=x.dtype))
        assert sim.mode == "direct"
        q, _, r = qr_stabilized(x)
    torch.testing.assert_close(q @ r, x, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(
        q.mH @ q, torch.eye(4, dtype=x.dtype, device=x.device),
        rtol=1e-13, atol=1e-13,
    )


@pytest.mark.parametrize("dtype_name", ["complex64", "complex128"])
def test_torch_direct_qr_phase_handles_extreme_pivots(dtype_name):
    torch = pytest.importorskip("torch")
    from quimb.tensor.decomp import sgn

    from pepsy import backend_torch

    dtype = getattr(torch, dtype_name)
    StabilizerMpsSimulator(2, to_backend=backend_torch(dtype=dtype))
    limits = torch.finfo(dtype)
    tiny = limits.tiny / 16
    pivots = torch.tensor(
        [0, complex(-tiny, tiny), -2j, complex(limits.max, limits.max)],
        dtype=dtype, device="cpu",
    )
    unit = 2.0 ** -0.5
    expected = torch.tensor(
        [1, complex(-unit, unit), -1j, complex(unit, unit)], dtype=dtype, device="cpu",
    )
    torch.testing.assert_close(sgn(pivots), expected)


@pytest.mark.parametrize("dtype_name, large_power", [("complex64", 95), ("complex128", 970)])
def test_torch_qr_recovers_mixed_scale_batch(dtype_name, large_power):
    torch = pytest.importorskip("torch")
    import autoray as ar

    from pepsy import TorchLinalgConfig

    dtype = getattr(torch, dtype_name)
    zero = torch.zeros((), dtype=torch.empty((), dtype=dtype, device="cpu").real.dtype)
    tiny = torch.nextafter(zero, torch.ones_like(zero)) * 16
    identity = torch.eye(4, dtype=dtype, device="cpu")
    x = torch.stack([torch.full_like(identity, tiny), identity * 2.0**large_power])
    with TorchLinalgConfig().activated():
        q, r = ar.do("linalg.qr", x)
    torch.testing.assert_close(q @ r, x, rtol=1e-6, atol=0)
    torch.testing.assert_close(q.mH @ q, identity.expand_as(q), rtol=1e-6, atol=1e-6)


def test_torch_svd_retries_native_linalg_error(monkeypatch):
    torch = pytest.importorskip("torch")
    import autoray as ar

    from pepsy import TorchLinalgConfig

    native = torch.linalg.svd
    x = torch.tensor([[1j, 2], [3, 4j], [5, 6j]], dtype=torch.complex128, device="cpu")

    def fail_unscaled(matrix, *args, **kwargs):
        if matrix is x:
            raise torch.linalg.LinAlgError("SVD failed to converge")
        return native(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", fail_unscaled)
    with TorchLinalgConfig().activated():
        u, s, vh = ar.do("linalg.svd", x)
    torch.testing.assert_close((u * s) @ vh, x, rtol=1e-13, atol=1e-13)


def test_torch_cpu_simulation_preserves_explicit_linalg_policy():
    torch = pytest.importorskip("torch")
    import autoray as ar

    from pepsy import TorchLinalgConfig, backend_torch, get_torch_linalg_config

    config = TorchLinalgConfig(stabilized=True)
    with config.activated():
        names = ("linalg.qr", "linalg.svd")
        before = [ar.get_lib_fn("torch", name) for name in names]
        StabilizerMpsSimulator(2, to_backend=backend_torch(dtype=torch.complex128))
        assert get_torch_linalg_config() is config
        assert all(ar.get_lib_fn("torch", name) is func for name, func in zip(names, before))
        ar.register_function("torch", "linalg.qr", torch.linalg.qr)
        config.register()
        assert ar.get_lib_fn("torch", "linalg.qr") is before[0]


def test_torch_svd_recovers_ill_scaled_fit_warm_start():
    """Exercise the Quimb split on the DMRG2 cultivation warm-start input."""
    torch = pytest.importorskip("torch")
    from quimb.tensor.decomp import svd_truncated

    from pepsy import TorchLinalgConfig, backend_torch

    x = torch.tensor(
        [
            [1.0000000000000002 - 1.7431527984210484e-32j, -7.676318106267663e-295],
            [-2.2204460492503126e-16 - 6.106226635438352e-17j, 0],
            [-6.403622560606764e-98 + 6.714120887169306e-131j, 0],
            [4.755678635863145e-113 - 2.111536022470393e-145j, 0],
        ],
        dtype=torch.complex128,
        device="cpu",
    )
    with TorchLinalgConfig().activated():
        StabilizerMpsSimulator(2, mode="dmrg2", to_backend=backend_torch(dtype=x.dtype))
        u, s, vh = svd_truncated(x, absorb=None)
    torch.testing.assert_close((u * s) @ vh, x, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("mode", ["dmrg", "dmrg1", "dmrg2", "dmrg3"])
def test_torch_coefficient_fit_uses_backend_safe_warm_start(mode, monkeypatch):
    torch = pytest.importorskip("torch")
    from pepsy import backend_torch
    from pepsy._internal import quimb as quimb_compat

    monkeypatch.setattr(
        quimb_compat, "quimb_1d_compression_method_supports_seed", lambda method: False,
    )
    settings = dict(chi=2, exact_cooling=False, to_backend=backend_torch(dtype=torch.complex128))
    gates = [("rxx", 0.37, 0, 3)]
    direct = StabilizerMpsSimulator(4, **settings).apply(gates)
    with pytest.warns(RuntimeWarning, match="direct FIT warm start"):
        fitted = StabilizerMpsSimulator(4, mode=mode, **settings).apply(gates)

    diag = fitted.get_fit_diagnostics()
    assert diag["fit_init_strategy_requested"] == "guess_src"
    assert diag["fit_init_strategy"] == "guess_direct"
    assert diag["guess_method"] == "direct"
    assert diag["guess_used"]
    assert fitted.state.max_bond() <= 2
    a = direct.state.p.to_dense().ravel()
    b = fitted.state.p.to_dense().ravel()
    assert b.device.type == "cpu" and b.dtype == torch.complex128
    fidelity = torch.vdot(a, b).abs().square() / (a.norm().square() * b.norm().square())
    assert float(fidelity) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("mode", ["dmrg2", "dmrg3"])
@pytest.mark.parametrize("fast_path", [False, True])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_adjacent_coefficient_fit_matches_mps_budget_and_state(mode, fast_path, dtype):
    """The same exact target uses the same budget and yields the same state."""
    state = qtn.MPS_rand_state(4, 2, dtype=dtype, seed=91)
    mpo, where = pauli_combo_submpo(
        0.8, -0.6j, {1: "X", 2: "X"}, 4, dtype=dtype,
    )
    options = dict(
        n_iter=5, fit_rtol=None, fit_single_pair_fast_path=fast_path,
        cutoff=0.0,
    )
    ordinary = MpsOptimizer(
        state.copy(), [("submpo", mpo, where)], chi=2, mode=mode,
    )
    stabilizer = StabilizerMpsSimulator(
        state.copy(), [("submpo", mpo, where)], chi=2, mode=mode,
        exact_cooling=False, compression_seed=17,
    )
    ordinary.run(compression_seed=17, **options)
    stabilizer.run(**options)
    for optimizer in [ordinary, stabilizer]:
        diagnostic = optimizer.get_fit_diagnostics()
        assert diagnostic["iterations"] == (1 if fast_path else 5)
    assert stabilizer.get_fit_diagnostics()["fit_single_pair_fast_path"] is fast_path
    a = ordinary.to_dense().ravel()
    b = stabilizer.state.p.to_dense().ravel()
    # Normalize away engine-specific diagnostic scale, retaining direction.
    fidelity = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
    assert fidelity == pytest.approx(1.0, abs=2e-6 if dtype == "complex64" else 1e-10)
    assert stabilizer.state.p.max_bond() <= 2


@pytest.mark.parametrize("method", ["direct", "zipup", "src"])
def test_coefficient_native_compression_matches_mps_state(method):
    """Both wrappers apply the same coefficient sub-MPO through Quimb."""
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=19)
    mpo, where = pauli_combo_submpo(
        0.8, -0.6j, {0: "X", 3: "Z"}, 4, dtype="complex128",
    )
    ordinary = MpsOptimizer(
        state.copy(), [("submpo", mpo, where)], chi=2, mode=method,
    )
    stabilizer = StabilizerMpsSimulator(
        state.copy(), [("submpo", mpo, where)], chi=2, mode=method,
        compression_seed=17,
    )
    ordinary.run(compression_seed=17, cutoff=0.0)
    stabilizer.run(cutoff=0.0)
    a, b = ordinary.to_dense().ravel(), stabilizer.state.p.to_dense().ravel()
    fidelity = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
    assert fidelity == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("mode", ["dmrg", "fit", "dmrg2", "dmrg3"])
@pytest.mark.parametrize("n_iter,pair_cap,expected", [(5, None, 5), (5, 3, 3), (3, 5, 3)])
def test_adjacent_budget_cap_and_default_block_match_mps(mode, n_iter, pair_cap, expected):
    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=91)
    mpo, where = pauli_combo_submpo(.8, -.6j, {1: "X", 2: "X"}, 4, dtype="complex128")
    # Use an identical deterministic guess to isolate schedule/target parity
    # from the engines' different randomized SRC seed streams.
    settings = dict(
        n_iter=n_iter, fit_single_pair_n_iter=pair_cap, fit_rtol=None,
        fit_init_strategy="guess-direct",
    )
    ordinary = MpsOptimizer(state.copy(), [("submpo", mpo, where)], chi=2, mode=mode)
    sim = StabilizerMpsSimulator(
        state.copy(), [("submpo", mpo, where)], chi=2, mode=mode,
    )
    ordinary.run(**settings)
    sim.run(**settings)
    assert ordinary.get_fit_diagnostics()["iterations"] == expected
    diag = sim.get_fit_diagnostics()
    assert diag["iterations"] == expected
    assert diag["block_size"] == (1 if mode in {"dmrg", "fit"} else 2)
    a, b = ordinary.to_dense().ravel(), sim.state.p.to_dense().ravel()
    fidelity = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
    assert fidelity == pytest.approx(1., abs=1e-10)
    assert sim._fit_single_pair_n_iter is None


@pytest.mark.parametrize("mode", ["dmrg", "fit"])
@pytest.mark.parametrize("block", [2, 3, True])
def test_one_site_mode_rejects_block_override_before_mutation(mode, block):
    sim = StabilizerMpsSimulator(3, [("rxx", .3, 0, 2)], mode=mode, chi=2)
    before = sim.state.p.to_dense().copy()
    with pytest.raises(ValueError, match="fixes fit_block_size to 1"):
        sim.run(fit_block_size=block)
    np.testing.assert_array_equal(sim.state.p.to_dense(), before)
    assert len(sim._queue) == 1
    assert sim._fit_block_size is None


@pytest.mark.parametrize("cap", [0, -1, True, 2.5, "3"])
def test_invalid_pair_cap_rejected_before_mutation(cap):
    sim = StabilizerMpsSimulator(3, [("rxx", .3, 0, 2)], mode="dmrg2", chi=2)
    before = sim.state.p.to_dense().copy()
    with pytest.raises(ValueError, match="fit_single_pair_n_iter"):
        sim.run(fit_single_pair_n_iter=cap, n_iter=7)
    np.testing.assert_array_equal(sim.state.p.to_dense(), before)
    assert len(sim._queue) == 1
    assert sim._fit_n_iter == 8


@pytest.mark.parametrize("mode", ["dmrg", "dmrg2", "dmrg3"])
def test_pair_cap_does_not_leak_into_long_window_or_next_run(mode, monkeypatch):
    from pepsy.fitting.local import FIT

    calls = []
    original = FIT.run_gate

    def observe(fit, *args, **kwargs):
        calls.append(kwargs["n_iter"])
        return original(fit, *args, **kwargs)

    monkeypatch.setattr(FIT, "run_gate", observe)
    sim = StabilizerMpsSimulator(4, chi=2, mode=mode, exact_cooling=False)
    sim.set_gates([("rxx", .3, 0, 1), ("rxx", .4, 0, 3)]).run(
        n_iter=5, fit_single_pair_n_iter=3, fit_rtol=None,
    )
    assert calls == [3, 5]
    calls.clear()
    sim.set_gates([("rxx", .3, 0, 1)]).run(n_iter=4, fit_rtol=None)
    assert calls == [4]


def test_shot_replay_inherits_pair_cap_and_supports_override(monkeypatch):
    from pepsy.fitting.local import FIT

    calls = []
    original = FIT.run_gate

    def observe(fit, *args, **kwargs):
        calls.append(kwargs["n_iter"])
        return original(fit, *args, **kwargs)

    monkeypatch.setattr(FIT, "run_gate", observe)
    sim = StabilizerMpsSimulator(3, [("rxx", .3, 0, 1)], chi=2, mode="dmrg2", exact_cooling=False)
    sim.run(shots=2, strategy="independent", n_iter=5, fit_single_pair_n_iter=3, fit_rtol=None)
    assert calls and set(calls) == {3}
    calls.clear()
    sim.run(shots=2, strategy="independent", n_iter=5, fit_single_pair_n_iter=3,
            fit_rtol=None, run_kwargs={"fit_single_pair_n_iter": 4})
    assert calls and set(calls) == {4}


@pytest.mark.parametrize("where_terms", [{0: "X", 3: "Z"}, {1: "X", 2: "Z"}])
def test_oversample_controls_match_mps_and_preserve_caller_options(where_terms):
    from copy import deepcopy

    state = qtn.MPS_rand_state(4, 2, dtype="complex128", seed=91)
    mpo, where = pauli_combo_submpo(.8, -.6j, where_terms, 4, dtype="complex128")
    settings = {
        "max_bond_oversample": 3,
        "cutoff_oversample": 0.,
        "cutoff_mode_oversample": "rel",
        "compress_opts_final": {"cutoff": 0., "cutoff_mode": "rsum2"},
    }
    saved = deepcopy(settings)
    ordinary = MpsOptimizer(state.copy(), [("submpo", mpo, where)], chi=2, mode="zipup-oversample")
    sim = StabilizerMpsSimulator(state.copy(), [("submpo", mpo, where)], chi=2, mode="zipup-oversample")
    ordinary.run(compression_opts=settings, cutoff=0.)
    sim.run(compression_opts=settings, cutoff=0.)
    a, b = ordinary.to_dense().ravel(), sim.state.p.to_dense().ravel()
    fidelity = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
    assert fidelity == pytest.approx(1., abs=1e-10)
    assert sim.state.p.max_bond() <= 2
    assert settings == saved
    assert sim._compression_opts == {}


@pytest.mark.parametrize("mode,settings,error", [
    ("dmrg2", {"max_bond_oversample": 3}, NotImplementedError),
    ("zipup-oversample", {"max_bond_oversample": 0}, ValueError),
    ("direct", {"unknown": 1}, ValueError),
    ("direct", [], TypeError),
])
def test_invalid_compression_options_leave_queue_and_configuration_unchanged(mode, settings, error):
    sim = StabilizerMpsSimulator(3, [("rxx", .3, 0, 2)], chi=2, mode=mode)
    before = sim.state.p.to_dense().copy()
    with pytest.raises(error):
        sim.run(compression_opts=settings, n_iter=7)
    np.testing.assert_array_equal(sim.state.p.to_dense(), before)
    assert len(sim._queue) == 1
    assert sim._compression_opts == {}
    assert sim._fit_n_iter == 8


def test_shot_replay_forwards_compression_options(monkeypatch):
    seen = []
    original = StabilizerMpsSimulator._apply_quimb_submpo

    def observe(sim, *args, **kwargs):
        seen.append(dict(sim._compression_opts))
        return original(sim, *args, **kwargs)

    monkeypatch.setattr(StabilizerMpsSimulator, "_apply_quimb_submpo", observe)
    mpo, where = pauli_combo_submpo(.8, -.6j, {0: "X", 2: "Z"}, 3, dtype="complex128")
    sim = StabilizerMpsSimulator(
        3, [("submpo", mpo, where)], chi=2, mode="zipup-oversample",
    )
    sim.run(shots=2, strategy="independent",
            compression_opts={"max_bond_oversample": 3})
    assert seen == [{"max_bond_oversample": 3}] * 2
    assert sim._compression_opts == {}


def test_compression_options_restore_after_failed_operator_update(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("injected compressor failure")

    monkeypatch.setattr(StabilizerMpsSimulator, "_apply_quimb_submpo", fail)
    mpo, where = pauli_combo_submpo(.8, -.6j, {0: "X", 2: "Z"}, 3, dtype="complex128")
    sim = StabilizerMpsSimulator(
        3, [("submpo", mpo, where)], chi=2, mode="zipup-oversample",
    )
    before = sim.state.p.to_dense().copy()
    with pytest.raises(RuntimeError, match="injected compressor failure"):
        sim.run(compression_opts={"max_bond_oversample": 3}, fit_single_pair_n_iter=2)
    np.testing.assert_array_equal(sim.state.p.to_dense(), before)
    assert len(sim._queue) == 1
    assert sim._compression_opts == {}
    assert sim._fit_single_pair_n_iter is None


def test_branch_sum_fallback_rejects_explicit_compression_options():
    sim = StabilizerMpsSimulator(3, chi=2, mode="zipup-oversample")
    sim._compression_opts = {"max_bond_oversample": 3}
    before = sim.state.p.to_dense().copy()
    with pytest.raises(NotImplementedError, match="branch-sum"):
        sim._apply_operator_sum([(1., {0: "X"})], unitary=True)
    np.testing.assert_array_equal(sim.state.p.to_dense(), before)


def test_new_controls_are_not_installed_when_later_configuration_is_invalid():
    sim = StabilizerMpsSimulator(3, [("rxx", .3, 0, 2)], chi=2, mode="zipup-oversample")
    with pytest.raises(ValueError, match="fit_init_seed"):
        sim.run(compression_opts={"max_bond_oversample": 3},
                fit_single_pair_n_iter=2, fit_init_seed=-1)
    assert len(sim._queue) == 1
    assert sim._compression_opts == {}
    assert sim._fit_single_pair_n_iter is None
