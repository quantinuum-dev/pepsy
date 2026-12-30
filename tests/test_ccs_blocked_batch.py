"""Checks for weighted block placement, adaptive caps and independent batched replay."""

import numpy as np
import pytest

from pepsy.backends import build_backend
from pepsy.operators import ClusterLattice
from pepsy.optimizers import BlockedMpsSimulator
from pepsy.optimizers.mps._star import _select_ranks

SCHEDULE = [(0, 1.1, 0.75), (0.05, 0.9, 1.25), (0.1, 0, 1.5), (0.15, 0, 1.5)]
BLOCKS = ((0, 1), (2,), (3, 4), (5,), (6,))
BONDS = np.array([-0.25, 0.5, 1.3, -1.9, 0.75, -0.2, -1.1, 0.7])


def _solver(j=1.0, *, chi=3, initial="ground", **options):
    lattice = ClusterLattice(7, [(0, 1), (1, 2), (1, 6), (0, 5), (2, 3), (2, 4), (4, 6), (2, 6)])
    return BlockedMpsSimulator(
        initial,
        lattice=lattice,
        blocks=BLOCKS,
        hamiltonian=BONDS * j,
        chi=chi,
        imaginary_steps=2,
        **options,
    )


def test_block_order_reduces_span_without_changing_exact_physics():
    rng = np.random.default_rng(42)
    kets = rng.normal(size=(7, 2)) + 1j * rng.normal(size=(7, 2))
    kets /= np.linalg.norm(kets, axis=1, keepdims=True)
    fixed = _solver(initial=kets, chi=128, cutoff=0)
    ordered = _solver(initial=kets, chi=128, cutoff=0, block_order="weighted")
    a, b = [s.run(SCHEDULE, 0.025) for s in (fixed, ordered)]
    order = b.info["block_permutation"]
    assert tuple(BLOCKS[i] for i in order) == ordered.blocks
    assert ordered.blocks != BLOCKS
    assert b.info["weighted_span"] < b.info["input_weighted_span"]
    locations = {site: i for i, block in enumerate(ordered.blocks) for site in block}
    expected = sum(
        abs(j) * abs(locations[u] - locations[v])
        for (u, v), j in zip(ordered.lattice.edges, BONDS, strict=True)
    )
    assert b.info["weighted_span"] == pytest.approx(expected)
    assert _solver(block_order="weighted").blocks == ordered.blocks
    np.testing.assert_allclose(a.z, b.z, atol=1e-12)
    np.testing.assert_allclose(a.correlation_matrix, b.correlation_matrix, atol=1e-12)


def test_adaptive_uses_combined_weight_before_discarding():
    # Squared values are 81, 16, 2, 1, in mixed parity order.
    spectra = [np.array([9.0, 2.0**0.5]), np.array([4.0, 1.0])]
    ranks, lost, _ = _select_ranks(spectra, 4, 0.0, (1, 0.04))
    assert ranks == (1, 1)
    assert lost == pytest.approx(0.03)
    assert _select_ranks(spectra, 4, 0.0, (1, 0.02))[0] == (2, 1)
    assert _select_ranks(spectra, 4, 0.0, (1, 0.2))[0] == (1, 0)
    assert _select_ranks(spectra, 2, 0.0, (1, 0.005))[0] == (1, 1)
    assert _select_ranks(spectra, 4, 0.05, (3, 0.1))[0] == (1, 1)
    assert _select_ranks([np.ones(2)], 2, 0.0, (1, 0.5))[0] == (2,)


def test_adaptive_counts_budget_pressure_and_preserves_strict_cap():
    opts = dict(chi=2, cutoff=0, adaptive_chi=1, adaptive_tolerance=1e-12)
    row = _solver(**opts).run(SCHEDULE, 0.025)
    assert max(row.info["peak_bond_dimensions"]) == 2
    assert sum(row.info["expanded_splits"]) > 0
    assert sum(row.info["tolerance_misses"]) > 0
    for n, used, mean in zip(
        row.info["bond_splits"],
        row.info["expanded_splits"],
        row.info["mean_bond_dimensions"],
        strict=True,
    ):
        assert mean == pytest.approx(1 + used / n) if n else mean == 0
    # Equal caps and ordinary cutoff must reproduce the default.
    a = _solver(adaptive_chi=3).run(SCHEDULE, 0.025)
    b = _solver().run(SCHEDULE, 0.025)
    np.testing.assert_array_equal(a.correlation_matrix, b.correlation_matrix)


@pytest.mark.parametrize(
    "options",
    [
        dict(block_order="sorted"),
        dict(adaptive_chi=4),
        dict(adaptive_chi=0),
        dict(adaptive_chi=1, adaptive_tolerance=1e-10),
        dict(adaptive_chi=1, adaptive_tolerance=np.nan),
        dict(adaptive_chi=2, compression="quimb"),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        _solver(**options)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("symmetry", [False, True])
@pytest.mark.parametrize("svd_device", ["same", "cpu"])
def test_independent_batched_stars_match_single_streams(device, symmetry, svd_device):
    torch = pytest.importorskip("torch")
    if symmetry:
        pytest.importorskip("symmray")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    options = dict(
        to_backend=build_backend(device, torch.complex128, set_default=False),
        spin_flip_symmetry=symmetry,
        diagnostics=True,
        adaptive_chi=1,
    )
    sims = [
        _solver(**options),
        _solver(0.6, **options),
        _solver(0.7, chi=2, grouping="edges", block_order="weighted", **options),
    ]
    kw = dict(time_grid=[0, 0.02, 0.05, 0.08, 0.1, 0.15], skip_diagonal_tail=True)
    expected = [s.run(SCHEDULE, **kw) for s in sims]
    results = BlockedMpsSimulator.run_batch(sims, SCHEDULE, svd_device=svd_device, **kw)
    counts = results[0].info["batch"]
    assert counts["qr_calls"] < counts["qr_panels"]
    assert counts["svd_device"] == svd_device
    if svd_device == "same":
        assert counts["svd_calls"] < counts["svd_panels"]
        assert counts["spectrum_transfers"] < sum(sum(r.info["bond_splits"]) for r in results)
    else:
        assert counts["svd_calls"] == counts["svd_panels"] > counts["cpu_svd_groups"] > 0
        assert "spectrum_transfers" not in counts
        if device == "cuda":
            assert counts["svd_bytes_to_cpu"] > 0 and counts["svd_bytes_from_cpu"] > 0
    for sim, ref, row in zip(sims, expected, results, strict=True):
        assert row.info["evolved_steps"] == 4
        assert row.info["max_bond"] <= sim.chi
        assert row.info["checked_stars"] == 6 * row.info["star_count"]
        assert row.info["bond_splits"] == ref.info["bond_splits"]
        assert row.info["peak_bond_dimensions"] == ref.info["peak_bond_dimensions"]
        np.testing.assert_allclose(
            row.info["sum_discarded_weights"], ref.info["sum_discarded_weights"], atol=1e-12
        )
        assert row.info["max_norm_balance_error"] < 1e-10
        assert sim.optimizer._star_compression is None
        assert sim.optimizer.info_c["cur_orthog"][0] == sim.optimizer.info_c["cur_orthog"][1]
        torch.testing.assert_close(
            row.correlation_matrix, ref.correlation_matrix, atol=2e-10, rtol=0
        )
        torch.testing.assert_close(row.z, ref.z, atol=1e-12, rtol=0)


def test_batch_requires_independent_compatible_instances():
    s = _solver()
    with pytest.raises(ValueError, match="svd_device"):
        BlockedMpsSimulator.run_batch([s], SCHEDULE, 0.025, svd_device="invalid")
    for group in ([], [s, s], [s, _solver()]):
        with pytest.raises(ValueError):
            BlockedMpsSimulator.run_batch(group, SCHEDULE, 0.025)
    assert s.optimizer is None


@pytest.mark.optional
def test_batch_keeps_cpu_pivoted_qr_policy_and_handles_no_stars():
    torch = pytest.importorskip("torch")
    from pepsy.backends import TorchLinalgConfig

    convert = build_backend("cpu", torch.complex128, set_default=False)
    only = BlockedMpsSimulator(
        "ground",
        lattice=ClusterLattice(2, [(0, 1)]),
        blocks=[(0, 1)],
        chi=1,
        hamiltonian=-0.5,
        imaginary_steps=2,
        to_backend=convert,
    )
    sims = [_solver(to_backend=convert), _solver(0.5, to_backend=convert), only]
    with TorchLinalgConfig(cpu_qr="scipy_pivoted").activated():
        expected = [s.run(SCHEDULE, 0.05) for s in sims]
        rows = BlockedMpsSimulator.run_batch(sims, SCHEDULE, 0.05)
    stats = rows[0].info["batch"]
    assert stats["qr_calls"] == stats["qr_panels"] > 0
    assert stats["svd_calls"] < stats["svd_panels"]
    for ref, actual in zip(expected, rows, strict=True):
        torch.testing.assert_close(actual.correlation_matrix, ref.correlation_matrix)
    previous = only.optimizer
    with pytest.raises(ValueError, match="preparation steps"):
        BlockedMpsSimulator.run_batch(
            [only, _solver(initial="plus", to_backend=convert)], SCHEDULE, 0.05
        )
    assert only.optimizer is previous


@pytest.mark.optional
def test_packed_svd_honors_cpu_driver_and_drops_a_whole_sector(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("symmray")
    import scipy.linalg

    from pepsy.backends import TorchLinalgConfig

    drivers = []
    original = scipy.linalg.svd

    def track_driver(*args, **kwargs):
        drivers.append(kwargs.get("lapack_driver"))
        return original(*args, **kwargs)

    sim = _solver(
        chi=1,
        spin_flip_symmetry=True,
        to_backend=build_backend("cpu", torch.complex64, set_default=False),
    )
    expected = sim.run(SCHEDULE, 0.05)
    monkeypatch.setattr(scipy.linalg, "svd", track_driver)
    with TorchLinalgConfig(cpu_svd="scipy_gesvd").activated():
        (row,) = BlockedMpsSimulator.run_batch([sim], SCHEDULE, 0.05, svd_device="cpu")
    assert len(drivers) == row.info["batch"]["svd_panels"] > row.info["batch"]["cpu_svd_groups"]
    assert set(drivers) == {"gesvd"}
    assert row.info["max_bond"] == 1
    torch.testing.assert_close(
        row.correlation_matrix, expected.correlation_matrix, rtol=0, atol=1e-5
    )


@pytest.mark.optional
@pytest.mark.parametrize("device,svd_device", [("cpu", "same"), ("cpu", "cpu"), ("cuda", "cpu")])
def test_batched_torch_gradients_are_separate(device, svd_device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    j = torch.tensor([0.37, 0.7], dtype=torch.float64, device=device, requires_grad=True)
    sims = [
        BlockedMpsSimulator(
            lattice=ClusterLattice(2, [(0, 1)]),
            blocks=[(0,), (1,)],
            hamiltonian=v,
            chi=2,
            cutoff=0.0,
            to_backend=build_backend(device, torch.complex128, set_default=False),
        )
        for v in j
    ]
    rows = BlockedMpsSimulator.run_batch(
        sims, [(0, 1.0, 1.0), (0.125, 1.0, 1.0)], 0.125, svd_device=svd_device
    )
    assert rows[1].correlation_matrix.device.type == device
    (grad,) = torch.autograd.grad(rows[1].correlation_matrix[0, 1], j)
    assert grad[0].item() == pytest.approx(0, abs=1e-12)
    assert grad[1].item() == pytest.approx(-np.pi / 2 * np.cos(np.pi * 0.7 / 2), abs=1e-12)
