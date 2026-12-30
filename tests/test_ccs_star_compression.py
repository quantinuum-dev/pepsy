"""Hard bond limits, canonical direct compression and preparation diagnostics."""

import numpy as np
import pytest

from pepsy.backends import backend_numpy, build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import BlockedMpsSimulator, MpsOptimizer
from pepsy.optimizers.mps._star import _select_ranks


def test_global_ranks_keep_stable_ties_and_respect_combined_budget():
    even = np.array([4.0, 2.0, 1.0])
    odd = np.array([3.0, 2.0, 1.0])
    counts, loss, norm = _select_ranks([even, odd], 3, 0.0)
    assert counts == (2, 1)
    assert norm == 35 and loss == pytest.approx(6 / 35)
    assert _select_ranks([even, odd], 6, 0.05)[0] == (3, 2)
    assert _select_ranks([even, odd], 6, 0.06)[0] == (2, 2)
    assert _select_ranks([even, odd], 6, 0.0)[0] == (3, 3)
    assert _select_ranks([np.ones(1), np.ones(1)], 1, 0.99)[0] == (1, 0)
    with pytest.raises(FloatingPointError):
        _select_ranks([np.zeros(3)], 2, 0.1)


def _converter(device):
    if device == "numpy":
        return backend_numpy(np.complex64)
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return build_backend(device, torch.complex64, set_default=False)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("cutoff", [0.0, 1e-7])
@pytest.mark.parametrize("pairs,width", [(1, 1), (6, 3), (6, 6)])
def test_equal_schmidt_values_have_hard_global_cap(pairs, width, cutoff, device):
    pytest.importorskip("symmray")
    # Each cross-cut ZZ rotation produces a Bell pair. Before the final
    # truncation the middle spectrum is flat with twice the requested rank.
    chi = 1 << (pairs - 1)
    solver = BlockedMpsSimulator(
        lattice=ClusterLattice(2 * pairs, [(i, pairs + i) for i in range(pairs)]),
        blocks=[range(i, i + width) for i in range(0, 2 * pairs, width)],
        hamiltonian=1.0,
        chi=chi,
        cutoff=cutoff,
        spin_flip_symmetry=True,
        diagnostics=True,
        to_backend=_converter(device),
    )
    result = solver.run([(0, 0, 1), (0.125, 0, 1)], 0.125)
    info = result.info
    assert max(solver.optimizer.p.bond_sizes()) == info["max_bond"] == chi
    assert max(info["peak_bond_dimensions"]) == chi
    assert max(info["max_discarded_weights"]) == pytest.approx(0.5, abs=3e-5)
    assert info["checked_stars"] == pairs
    assert info["max_norm_balance_error"] < 3e-5
    assert info["max_isometry_error"] < 3e-5
    assert info["max_normalization_error"] < 3e-5
    assert info["norm_squared"] == pytest.approx(1.0, abs=5e-5)
    assert float(abs(result.z).max()) < 1e-12


def _example(*, symmetry=False, chi=4, **kw):
    return BlockedMpsSimulator(
        "ground",
        lattice=ClusterLattice(7, [(0, 5), (2, 4), (1, 5), (1, 2), (3, 4), (5, 6), (5, 3), (5, 4)]),
        hamiltonian=[0.33, -0.41, 0.2, 0.73, -0.9, 0.65, 0.7, -0.54],
        blocks=((0, 2, 4), (3,), (6,), (5, 1)),
        chi=chi,
        cutoff=1e-7,
        spin_flip_symmetry=symmetry,
        imaginary_steps=2,
        **kw,
    )


SCHEDULE = [(0, 2.0, 0.7), (0.12, 0.9, 1.4)]


@pytest.mark.parametrize("symmetry", [False, pytest.param(True, marks=pytest.mark.optional)])
def test_identity_routing_matches_explicit_mpo_on_entangled_blocks(symmetry):
    if symmetry:
        pytest.importorskip("symmray")
    from pepsy.optimizers.mps._star import GAP_TAG

    solver = BlockedMpsSimulator(
        lattice=ClusterLattice(5, [(0, 4), (1, 3), (2, 4)]),
        blocks=[(0,), (1, 2), (3,), (4,)],
        hamiltonian=[0.7, 0.5, -0.3],
        chi=8,
        grouping="edges",
        spin_flip_symmetry=symmetry,
    )
    solver.run(SCHEDULE, 0.03)
    policy = solver._new_optimizer()._star_compression
    state = solver.optimizer.p
    _, mpo, sites = solver._model.stars[0].cached_event(-0.2j)
    assert [i for i in sites if GAP_TAG in mpo[i].tags] == [1, 2]
    routed, _ = policy.open_window(state, mpo, sites)
    mpo.drop_tags(GAP_TAG)
    explicit, _ = policy.open_window(state, mpo, sites)
    for i in (1, 2):
        assert routed[i].keys() == explicit[i].keys()
        for key, block in routed[i].items():
            np.testing.assert_array_equal(block, explicit[i][key])


@pytest.mark.parametrize("symmetry", [False, pytest.param(True, marks=pytest.mark.optional)])
@pytest.mark.parametrize("chi", [2, 32])
def test_star_matches_quimb_including_interior_gaps_and_canonical_metadata(symmetry, chi):
    if symmetry:
        pytest.importorskip("symmray")
    solver = _example(symmetry=symmetry, chi=chi, diagnostics=True)
    ref = _example(symmetry=symmetry, chi=chi, compression="quimb")
    results = solver.run_trajectory(SCHEDULE, 0.03, read_steps=[0, 1, 4])
    expected = ref.run_trajectory(SCHEDULE, 0.03, read_steps=[0, 1, 4])
    for step, row in results.items():
        np.testing.assert_allclose(
            row.correlation_matrix, expected[step].correlation_matrix, atol=2e-11
        )
        info = row.info
        assert info["checked_stars"] == (2 + step) * info["star_count"]
        assert sum(info["bond_splits"]) == (2 + step) * info["star_span"]
        assert info["max_isometry_error"] < 1e-11
        assert info["max_norm_balance_error"] < 1e-11
    p = solver.optimizer.p
    lo, hi = solver.optimizer.info_c["cur_orthog"]
    assert lo == hi and abs(p.exponent) < 1e-13
    np.testing.assert_allclose(p[lo].norm(), p.norm(), atol=1e-11)
    assert solver.optimizer._star_compression is None
    # A new anneal cannot inherit either truncation counters or cached gate data.
    again = solver.run(SCHEDULE, 0.03)
    assert again.info["bond_splits"] == results[4].info["bond_splits"]
    np.testing.assert_allclose(again.correlation_matrix, results[4].correlation_matrix, atol=1e-12)


@pytest.mark.parametrize("compression", ["star", "quimb"])
def test_preparation_overlap_is_optional_and_observational(monkeypatch, compression):
    measured = _example(compression=compression, overlap_diagnostics=True)
    expected = measured.run(SCHEDULE, 0.03)
    last = expected.info["last_preparation_overlap"]
    assert last["error"] is None and 0 < last["local_fidelity"] <= 1

    def forbidden(*args, **kwargs):
        pytest.fail("disabled overlap must skip target and contraction")

    monkeypatch.setattr(MpsOptimizer, "_build_lazy_submpo_target", staticmethod(forbidden))
    monkeypatch.setattr(MpsOptimizer, "_record_nonunitary_overlap", forbidden)
    solver = _example(compression=compression)
    actual = solver.run(SCHEDULE, 0.03)
    assert "last_preparation_overlap" not in actual.info
    np.testing.assert_allclose(actual.correlation_matrix, expected.correlation_matrix, atol=1e-12)
    np.testing.assert_allclose(
        solver.optimizer.p.to_dense(), measured.optimizer.p.to_dense(), atol=1e-12
    )


def test_invalid_compression_controls():
    with pytest.raises(ValueError, match="compression"):
        _example(compression="invalid")
    with pytest.raises(ValueError, match="diagnostics"):
        _example(compression="quimb", diagnostics=True)
    for flag in ("diagnostics", "overlap_diagnostics"):
        with pytest.raises(TypeError, match=flag):
            _example(**{flag: 1})


@pytest.mark.optional
@pytest.mark.parametrize("symmetry", [False, True])
def test_dynamic_spectrum_selection_retains_torch_derivatives(symmetry):
    torch = pytest.importorskip("torch")
    if symmetry:
        pytest.importorskip("symmray")
    j = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    solver = BlockedMpsSimulator(
        lattice=ClusterLattice(2, [(0, 1)]),
        blocks=[(0,), (1,)],
        hamiltonian=j,
        chi=2,
        cutoff=0.0,
        spin_flip_symmetry=symmetry,
        to_backend=build_backend("cpu", torch.complex128, set_default=False),
    )
    zz = solver.run([(0, 1.0, 1.0), (0.125, 1.0, 1.0)], 0.125).correlation_matrix[0, 1]
    (grad,) = torch.autograd.grad(zz, j)
    theta = np.pi * 0.7 / 2
    assert zz.item() == pytest.approx(-np.sin(theta), abs=1e-12)
    assert grad.item() == pytest.approx(-np.pi / 2 * np.cos(theta), abs=1e-12)


@pytest.mark.optional
def test_quimb_reference_reports_an_oversized_multiplet():
    pytest.importorskip("symmray")
    solver = BlockedMpsSimulator(
        lattice=ClusterLattice(2, [(0, 1)]),
        blocks=[(0,), (1,)],
        hamiltonian=1.0,
        chi=1,
        compression="quimb",
        spin_flip_symmetry=True,
        to_backend=backend_numpy(np.complex64),
    )
    # Exact ties depend on the LAPACK backend. A reference may keep one
    # value normally or diagnose a multiplet, never report rank two as valid.
    try:
        result = solver.run([(0, 0.0, 1.0), (0.125, 0.0, 1.0)], 0.125)
    except ValueError as exc:
        assert "degenerate multiplet" in str(exc)
        assert solver.optimizer is None
    else:
        assert result.info["max_bond"] == 1
