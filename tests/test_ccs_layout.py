"""Check benchmark partitions on synthetic graphs without any reference data."""

import numpy as np
import pytest

from examples.ccs_annealing import FOLDERS
from examples.ccs_layout import balanced_blocks, default_blocks


def _check_rings(layout):
    assert sorted(sum(layout, [])) == list(range(64))
    for row in range(8):
        groups = [b for b in layout if b[0] // 8 == row]
        assert sorted(map(len, groups)) == [2, 3, 3]
        for group in groups:
            assert group == [8 * row + (group[0] + k) % 8 for k in range(len(group))]


def _cost(blocks, edges, weights):
    # Independent enumeration of the cuts crossed by each interaction.
    location = {spin: i for i, block in enumerate(blocks) for spin in block}
    loads = np.zeros(len(blocks) - 1)
    for (a, b), weight in zip(edges, weights, strict=True):
        left, right = sorted((location[a], location[b]))
        loads[left:right] += abs(weight)
    return loads @ loads


@pytest.mark.parametrize("name", ["cylinder", "diamond", "dimer"])
def test_balanced_layout_reduces_crossing_weight_and_preserves_structure(tmp_path, name):
    initial = default_blocks(name)
    n = sum(map(len, initial))
    if name == "cylinder":
        edges = [(i, i + 8) for i in range(56)]
        edges += [(i, (i // 8) * 8 + (i + 1) % 8) for i in range(64)]
    else:
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, n - 1)]
    weights = np.random.default_rng(21).integers(-10, 11, size=len(edges))
    weights[-1] = -1000
    source = tmp_path / "instances" / FOLDERS[name]
    source.mkdir(parents=True)
    i, j = np.array(edges).T
    np.savez(source / "seed03.npz", i=i, j=j, Jij=weights)
    result = balanced_blocks(tmp_path, name, 3)
    assert result == balanced_blocks(tmp_path, name, 3)
    assert sorted(sum(result, [])) == list(range(n))
    assert sorted(map(len, result)) == sorted(map(len, initial))
    assert _cost(result, edges, weights) < _cost(initial, edges, weights)
    if name == "cylinder":
        _check_rings(result)
        assert any(56 in group and 63 in group for group in result)
        searched = balanced_blocks(tmp_path, name, 3, ring_search=True)
        assert searched == balanced_blocks(tmp_path, name, 3, ring_search=True)
        assert _cost(searched, edges, weights) <= _cost(result, edges, weights)
        _check_rings(searched)
    elif name == "dimer":
        assert sorted(map(tuple, result)) == sorted(initial)


def test_no_layout_changes_on_tied_disconnected_diamond(tmp_path):
    source = tmp_path / "instances" / FOLDERS["diamond"]
    source.mkdir(parents=True)
    np.savez(source / "seed00.npz", i=[0, 2], j=[1, 3], Jij=[0.0, 0.0])
    result = balanced_blocks(tmp_path, "diamond", 0)
    assert list(map(tuple, result)) == default_blocks("diamond")
    np.savez(source / "seed01.npz", i=[], j=[], Jij=[])
    assert balanced_blocks(tmp_path, "diamond", 1) == result
    np.savez(source / "seed02.npz", i=[0], j=[1], Jij=[np.nan])
    with pytest.raises(ValueError, match="finite real coupling"):
        balanced_blocks(tmp_path, "diamond", 2)
