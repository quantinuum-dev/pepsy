"""State-level coupling, projected overlap and connected Hubbard moments."""

from math import prod

import numpy as np
import pytest

from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator


pytest.importorskip("symmray")
MODEL = dict(
    initial_state=[(1, 0), (0, 1), (1, 0), (0, 0), (0, 1), (1, 0)],
    t=[1.1, -0.7, 0.9, 1.2, -0.8],
    peierls_angle=0.43,
    U=2.1,
    formula="mirrored",
)
SINGLE = tuple((i,) for i in range(6))


def test_connected_spins_and_exact_feedback_on_grouped_core():
    blocks = ((0,), (1,), (2, 3), (4,), (5,))
    sim = FermionicMpsSimulator(**MODEL, blocks=blocks, chi=4)
    options = dict(steps=4, read_steps=[0, 1, 4])
    exact = FermionicCoreSimulator(**MODEL, core_size=6).run_trajectory(0.29, **options)
    result = sim.run_self_consistent(0.29, core=[2, 3], core_chi=4, interface_chi=16, **options)
    sign = np.kron(np.eye(6), [[1, -1]])
    for step, row in result.items():
        assert row.compare(exact[step])["max_error"] < 2e-12
        assert row.info["max_sweeps"] == 16
        assert row.info["fit_converged"]
        assert all(e["sweeps"] == 0 for e in row.info["fit_history"])
        assert row.info["bond_caps"] == (4, 16, 16, 4)
        connected = row.connected_spin_correlations
        np.testing.assert_allclose(connected, sign @ row.covariance @ sign.T, atol=1e-14)
        np.testing.assert_allclose(connected.sum(axis=1), 0, atol=1e-12)
    assert np.linalg.norm(result[4].connected_spin_correlations[:2, 2:4]) > 0.01


@pytest.mark.parametrize("symmetry", ["U1U1", "U1", "Z2Z2", "Z2"])
def test_coupled_single_block_core_with_active_truncation(symmetry):
    sim = FermionicMpsSimulator(
        **MODEL, blocks=((0,), (1,), (2, 3), (4,), (5,)), chi=4, symmetry=symmetry
    )
    opts = dict(core=(2, 3), core_chi=4, interface_chi=(5, 6), steps=4)
    direct = sim.run_embedded(0.33, **opts)[4]
    fit = sim.run_self_consistent(0.33, **opts)[4]
    assert fit.info["bond_caps"] == direct.info["bond_caps"] == (4, 5, 6, 4)
    assert fit.info["fit_history"][-1]["sweeps"] >= 2
    assert fit.info["norm_squared"] == pytest.approx(1, abs=1e-11)
    assert fit.info["charge"] == direct.info["charge"]
    assert np.isfinite(fit.connected_spin_correlations).all()


def test_crossing_score_includes_short_pairs_and_excludes_bath_pairs():
    from examples.ccs_hubbard_embedding import _score

    ref = FermionicCoreSimulator(**MODEL, core_size=6).run(0.4, steps=3)
    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4)
    live = sim.run_self_consistent(0.4, core=(2, 3), core_chi=6, steps=3)[3]
    delta = ref.connected_spin_correlations - live.connected_spin_correlations
    cross = delta[2:4, [0, 1, 4, 5]]
    score = _score({3: live}, {3: ref}, separation=5, core=(2, 3))
    assert score["crossing_rmse"] == pytest.approx(np.linalg.norm(cross) / np.sqrt(8))
    assert score["far_connected_rmse"] == pytest.approx(abs(delta[0, 5]))


@pytest.mark.parametrize("depth", [1, 2])
def test_fermionic_fit_overlap_matches_physical_vector_and_keeps_target(depth):
    from pepsy.optimizers.ccs._fermion_feedback import fit_step

    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=24)
    sim.run(0.4, steps=5)
    target = sim.optimizer.p

    def vector(state):
        # A fused Symmray index only enumerates occupied charge sectors.
        # Keep physical legs separate to compare the same Fock basis.
        ket = state.contract(all, output_inds=state.site_inds, optimize="greedy")
        legs = tuple(
            state[i].data.indices[state[i].inds.index(state.site_ind(i))] for i in range(state.L)
        )
        # Contracting virtual legs prunes empty sectors again.
        out = np.asarray(ket.data.copy_with(indices=legs).to_dense()).ravel()
        assert out.size == 4**6
        return out

    a = vector(target)
    caps = (3, 5, 8, 6, 3)
    fitted, record = fit_step(target, caps, 0.0, 6, 1e-8, depth)
    b = vector(fitted)
    np.testing.assert_array_equal(vector(target), a)
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b), abs=1e-11)
    fidelity = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a) * np.vdot(b, b)).real
    assert record["fidelity"] == pytest.approx(fidelity, abs=1e-12)
    assert record["fidelity"] > record["initial_fidelity"] + 1e-6
    assert min(np.diff(record["trace"])) >= -1e-12
    assert record["sweeps"] == len(record["trace"])
    assert all(x <= c for x, c in zip(fitted.bond_sizes(), caps, strict=True))


def test_fit_is_carried_across_unread_steps_and_does_not_replace_published_state():
    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=3, cutoff=1e-14)
    sim.run(0.11)
    saved = sim.optimizer
    args = dict(core=(2, 3), core_chi=8, interface_chi=(4, 6), steps=5)
    fit = dict(max_sweeps=2, rtol=0)
    rows = sim.run_self_consistent(0.34, **args, **fit, read_steps=range(6))
    last = sim.run_self_consistent(0.34, **args, **fit)[5]
    direct = sim.run_embedded(0.34, **args)[5]
    assert last.compare(rows[5])["max_error"] < 1e-12
    assert last.compare(direct)["max_error"] > 1e-5
    assert sim.optimizer is saved
    assert last.info["bond_caps"] == direct.info["bond_caps"] == (3, 4, 8, 6, 3)
    assert len(rows[1].info["fit_history"]) == 1
    history = last.info["fit_history"]
    assert len(history) == 5 and not last.info["fit_converged"]
    assert any(not r["converged"] for r in history)
    assert last.info["compression_survival"] == pytest.approx(
        prod(r["fidelity"] * r["working_survival"] for r in history), abs=1e-12
    )
    assert last.info["norm_squared"] == pytest.approx(1, abs=1e-11)
    np.testing.assert_allclose(last.diagnostics()["particle_numbers"], (3, 2), atol=1e-11)


def test_hybrid_keeps_explicit_interfaces_and_default_follows_bath():
    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4)
    args = dict(core=(2, 3), core_chi=8, steps=2)
    default = sim.run_embedded(0.3, **args)[2]
    explicit = sim.run_embedded(0.3, **args, interface_chi=4)[2]
    assert explicit.compare(default)["max_error"] < 1e-13
    overlap = FermionicCoreSimulator(**MODEL, core_size=5)
    hybrid, report = sim.run_hybrid(
        0.3, **args, overlap=overlap, mps_from=4, lower_chis=(2, 3), interface_chi=(6, 7)
    )
    assert hybrid[2].info["interface_chi"] == (6, 7)
    assert report["mps"][2].info["bond_caps"] == (4, 6, 8, 7, 4)
    with pytest.raises(ValueError, match="together"):
        sim.run_hybrid(0.3, overlap=overlap, mps_from=4, interface_chi=3)


@pytest.mark.parametrize(
    "options",
    [
        dict(interface_chi=0),
        dict(interface_chi=[1, 2, 3]),
        dict(interface_chi=(3, True)),
        dict(work_factor=1),
        dict(max_sweeps=1),
        dict(rtol=float("nan")),
        dict(rtol=-1.0),
    ],
)
def test_invalid_coupling_controls(options):
    sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4)
    with pytest.raises((ValueError, TypeError)):
        sim.run_self_consistent(0.1, core=(2, 3), core_chi=8, **options)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_native_torch_fit(device, precision):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from pepsy.backends import build_backend

    converter = build_backend(device, dtype=getattr(torch, precision), set_default=False)

    def run(backend):
        sim = FermionicMpsSimulator(**MODEL, blocks=SINGLE, chi=4, cutoff=1e-10, to_backend=backend)
        return sim.run_self_consistent(
            0.28, core=(2, 3), core_chi=9, interface_chi=(5, 7), max_sweeps=2, steps=3
        )[3]

    result = run(converter)
    assert result.info["array_backend"] == "torch"
    assert result.info["device"].split(":")[0] == device
    assert result.info["fit_history"][-1]["sweeps"] == 2
    assert result.compare(run(None))["max_error"] < (1e-4 if precision == "complex64" else 1e-10)
