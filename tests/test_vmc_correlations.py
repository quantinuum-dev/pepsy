"""Phase and Born-mixture oracles for two-time VMC measurements."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from pepsy.vmc import BornBridge, TDVPPhase, connected_two_time_correlation


def test_phase_transport_recovers_branch_relative_schrodinger_phase():
    first = np.array([1., 0.], dtype=complex)
    second = np.array([0., 1.], dtype=complex)
    probe = np.array([[0., 1.], [1., 0.]])
    tracked = [TDVPPhase(0., 1.), TDVPPhase(0., -2.)]
    raw = [first, second]
    for time, gauges in ((.1, (.3, -.2)), (.3, (-.6, .9)), (.5, (.2, -.4))):
        current = [base * np.exp(1j * gauge) for base, gauge in zip((first, second), gauges, strict=True)]
        energies = (1. + time, -2. + 2 * time)
        restored = [phase.advance(time, np.vdot(old, new), energy) * new
                    for phase, old, new, energy in zip(tracked, raw, current, energies, strict=True)]
        raw = current
        expected = np.exp(1j * (3 * time - time**2 / 2))
        assert connected_two_time_correlation(*restored, probe) == pytest.approx(expected)


def test_born_mixture_matches_exact_complex_connected_correlation():
    reference = np.array([np.sqrt(.75), .5j])
    branch = np.array([.5j, np.sqrt(.75)])
    probe = np.array([[.2, -.3j], [.3j, 1.]])
    exact = connected_two_time_correlation(reference, branch, probe, insertion_norm=.7)
    sampled = connected_two_time_correlation(
        reference, branch, probe, insertion_norm=.7,
        reference_samples=[0, 0, 0, 1], branch_samples=[0, 1, 1, 1],
    )
    assert abs(exact.imag) > .01
    assert sampled == pytest.approx(exact)


def test_born_mixture_allows_disjoint_branch_support():
    result = connected_two_time_correlation(
        [1., 0.], [0., 1j], np.array([[0., 1.], [1., 0.]]),
        reference_samples=[0], branch_samples=[1],
    )
    assert result == 1j


def test_sampled_bridge_recovers_norm_ratio_overlap_and_complex_probe():
    a = np.array([np.sqrt(.75), .5j])
    b = np.array([.5j, -np.sqrt(.75)])
    probe = np.array([[.2, -.3j], [.3j, 1.]])
    a_sample, b_sample = [0, 0, 0, 1], [0, 1, 1, 1] * 2
    la, lb = np.log(a) - 300., np.log(b) + 300.
    batches = [np.column_stack((la[sample], lb[sample])) for sample in (a_sample, b_sample)]
    bridge = BornBridge(*batches)
    assert bridge.log_norm_ratio == pytest.approx(600., abs=1e-12)
    assert bridge.overlap == pytest.approx(np.vdot(a, b), abs=1e-12)
    acted = np.log(probe @ b) + 300.
    transition = bridge.matrix_element(acted[a_sample], acted[b_sample])
    mean = np.mean((probe @ a)[a_sample] / a[a_sample]).real
    expected = connected_two_time_correlation(a, b, probe)
    assert transition - mean * bridge.overlap == pytest.approx(expected, abs=1e-12)


def test_sampled_bridge_disjoint_support_needs_norm_ratio():
    a_sample = [[-100., -np.inf]]
    b_sample = [[-np.inf, 200. + np.pi / 2 * 1j]]
    with pytest.raises(ValueError, match="shared support"):
        BornBridge(a_sample, b_sample)
    bridge = BornBridge(a_sample, b_sample, log_norm_ratio=300.)
    assert bridge.overlap == 0j
    assert bridge.matrix_element([200. + np.pi / 2 * 1j], [-np.inf]) == pytest.approx(1j)


def test_sparse_pump_probe_reproduces_two_by_two_reference():
    path = Path(__file__).parents[1] / "examples" / "tfim_netket_pump_probe.py"
    example = runpy.run_path(str(path))
    zz, x, probe = example["sparse_model"](2)
    background, inserted = example["sparse_handoff"](zz, x, probe, 2, -.90)
    insertion_norm = np.linalg.norm(inserted)
    a = example["evolve"](zz, x, background, -.90, [-.84])[0]
    b = example["evolve"](zz, x, inserted / insertion_norm, -.90, [-.84])[0]
    actual = connected_two_time_correlation(a, b, probe, insertion_norm=insertion_norm)
    assert actual == pytest.approx(.016865774735033714 - .0058371843125883715j, abs=2e-12)


def test_pump_probe_handoff_reloads_peps_insertion_norm_and_phase(tmp_path, monkeypatch):
    pytest.importorskip("netket")
    import quimb.tensor as qtn

    examples = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    functions = runpy.run_path(str(examples / "tfim_netket_pump_probe.py"))
    states = [qtn.PEPS.rand(2, 2, bond_dim=2, dtype="complex128", seed=i) for i in (4, 5)]
    states[1].multiply_(1j, spread_over=1)
    states[1].exponent = -.25
    for tensor in states[1]:
        tensor.transpose_(*reversed(tensor.inds))
    insertion = {"mean": .4, "insertion_norm": .31, "infidelity": .02, "background_overlap": [0., .01]}
    path = tmp_path / "native_handoff.npz"
    settings = {"size": 2, "bond": 2, "t_probe": -.9}
    functions["save_native_handoff"](path, states, settings, insertion)
    args = SimpleNamespace(handoff=path, peps_insertion=False, **settings)
    loaded, restored_insertion = functions["prepared_branches"](args, None, None)
    assert restored_insertion == insertion
    for state, recovered in zip(states, loaded, strict=True):
        assert [t.inds for t in recovered] == [t.inds for t in state]
        np.testing.assert_allclose(recovered.to_dense(optimize="greedy"), state.to_dense(optimize="greedy"))
