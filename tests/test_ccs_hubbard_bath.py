"""Check the tile convention and error aggregation without a full 32-mode run."""

import csv

import numpy as np
import pytest

from examples import ccs_hubbard_bath as bath
from examples.ccs_hubbard import quench


def test_tile_ownership_and_index_tiebreak():
    tiles = list(bath.tile_parents(11))
    assert sorted(p for tile, _ in tiles for p in tile) == list(np.ndindex(4, 4))
    for tile, parent in tiles:
        assert len(set(parent)) == 11 and set(tile).issubset(parent)
    # Five sites at distance two tie at total distance twelve.
    # Increasing x + 4y selects indices 3, 7 and 10 over 12 and 13.
    assert set(tiles[0][1]) == set(np.ndindex(3, 3)) | {(3, 0), (3, 1)}
    with pytest.raises(ValueError, match="parent"):
        list(bath.tile_parents(3))


def test_tile_readout_places_results_in_physical_order():
    sim, signs = quench("square4", 5)
    local, size, count = bath.tile_readout(sim, 0, 1)
    signs[5] = 0
    np.testing.assert_allclose(local[0], signs, atol=1e-14)
    np.testing.assert_allclose(local[1], 0, atol=1e-14)
    assert size > 0 and count > 4
    local, _, _ = bath.tile_readout(sim, 0.6, 1)
    for tile, parent in bath.tile_parents(5):
        own = sim.run_parent(0.2, parent, steps=3, bath_order=1)
        for site in tile:
            i, j = sim.lattice.sites.index(site), own.sites.index(site)
            np.testing.assert_allclose(local[:, i], (own.spin_density[j], own.double_occupancy[j]))


def test_statistics_pool_time_after_spatial_averaging():
    values = np.zeros((2, 2, 16))
    values[0, 0, :2] = [1, 1]
    values[1, 1, :] = 0.5
    score = bath.errors(values, np.zeros_like(values), np.tile([1, -1], 8))
    assert score["staggered_spin"] == 0
    assert score["local_spin"] == 0.25
    assert score["local_doublon"] == score["mean_doublon"] == pytest.approx(0.5 / np.sqrt(2))


def test_study_saves_independent_time_grids(tmp_path, monkeypatch):
    studies = list(bath.studies())
    assert len(studies[0][3]) == 20
    assert set(bath.COMMON).issubset(studies[0][3])
    assert studies[-1][3] == (40, 80, 100, 120)
    assert studies[-1][4] == "full64"
    assert [r[-1] for r in studies if r[2] == 2] == [None, None, 32, 256]
    # Small tile parents exercise the same file writer and subset indexing.
    subset = [
        ("ref", 4, 0, (6, *bath.COMMON), "ref", None),
        ("11-h3", 5, 1, (6, *bath.COMMON), "ref", 32),
    ]
    monkeypatch.setattr(bath, "studies", lambda: subset)
    bath.run_study("cpu", tmp_path, repack="spin")
    with np.load(tmp_path / "11-h3.npz") as data:
        assert data["spin"].shape == data["doublon"].shape == (5, 16)
        assert data["repack"] == "spin"
    with (tmp_path / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["points"]) for r in rows] == [5, 5, 4]
    assert float(rows[-1]["staggered_spin"]) > 0
