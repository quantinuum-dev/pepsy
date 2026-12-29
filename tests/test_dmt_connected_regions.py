"""Connected physical supports and their independently checked DMT marginals."""

from itertools import combinations, product
import json

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.operators import square_lattice_dmt_regions
from pepsy.optimizers import DmtOptimizer, MpoOptimizer
from pepsy.tensors import OneDMap
from test_mpo_dmt_replay import dense, marginal, mpo_marginal, product_marginal
from test_pauli_dmt_large import _P, product_mixture


def _connected_inventory(shape, size, periodic, mapping):
    """Brute-force subsets and graph reachability, independent of ClusterPlan."""
    sites = tuple(product(*(range(n) for n in shape)))

    def adjacent(a, b):
        distances = tuple(abs(x - y) for x, y in zip(a, b))
        return (sum(distances) == 1 or periodic and any(
            shape[axis] > 1 and distances[axis] == shape[axis] - 1 and distances[1 - axis] == 0
            for axis in range(2)
        ))

    regions = set()
    for subset in combinations(sites, size):
        reached = {subset[0]}
        while True:
            following = reached | {b for a in reached for b in subset if adjacent(a, b)}
            if following == reached:
                break
            reached = following
        if len(reached) == size:
            regions.add(tuple(sorted(mapping[site] for site in subset)))
    return tuple(sorted(regions))


@pytest.mark.parametrize("shape", [(3, 3), (2, 2), (1, 4)])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("mode", ["snake-row-major", "row-major"])
def test_every_connected_size_matches_exhaustive_physical_oracle(shape, periodic, mode):
    mapper = OneDMap(*shape, mode=mode)
    _, logical = mapper.build()
    order = tuple(reversed(range(np.prod(shape))))
    positions = {site: position for position, site in enumerate(order)}
    mapping = {site: positions[label] for site, label in logical.items()}
    for size in range(1, np.prod(shape) + 1):
        regions = square_lattice_dmt_regions(
            *shape, region_size=size, periodic=periodic, mapper=mapper, site_order=order,
        )
        assert regions == _connected_inventory(shape, size, periodic, mapping)


@pytest.mark.parametrize("periodic", [False, True])
def test_default_is_every_connected_three_spin_region(periodic):
    mapper = OneDMap(4, 4)
    _, mapping = mapper.build()
    assert square_lattice_dmt_regions(4, 4, periodic=periodic) == (
        _connected_inventory((4, 4), 3, periodic, mapping)
    )
    assert square_lattice_dmt_regions(4, 4, region_size=3, periodic=periodic) is (
        square_lattice_dmt_regions(4, 4, periodic=periodic)
    )


@pytest.mark.parametrize("options", [
    {"region_size": None}, {"region_size": 0}, {"region_size": True}, {"region_size": 1.5}, {"region_size": 10},
    {"region_size": 4, "max_clusters": 0}, {"region_size": 4, "max_clusters": True},
])
def test_connected_inventory_rejects_invalid_sizes_and_budgets(options):
    with pytest.raises(ValueError):
        square_lattice_dmt_regions(3, 3, **options)


def test_connected_inventory_budget_never_silently_drops_regions():
    with pytest.raises(ValueError, match="max_clusters"):
        square_lattice_dmt_regions(4, 4, region_size=4, max_clusters=20)
    assert square_lattice_dmt_regions(6, 6, region_size=36, max_clusters=1) == (
        tuple(range(36)),
    )


def test_json_configuration_reuses_default_cache_across_key_order_and_mapper_objects():
    from pepsy.operators.pauli_dmt_geometry import _square_lattice_regions_json as cache

    cache.cache_clear()
    config = json.loads('{"lx":4,"ly":3,"region_size":3,"map_mode":"row-major","periodic":true}')
    regions = square_lattice_dmt_regions(**config)
    assert square_lattice_dmt_regions(**dict(reversed(tuple(config.items())))) is regions
    assert square_lattice_dmt_regions(4, 3, mapper=OneDMap(4, 3, mode="row-major"), periodic=True) is regions
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 2
    assert isinstance(regions, tuple) and all(isinstance(r, tuple) for r in regions)


@pytest.mark.parametrize("change", [
    {"region_size": 4}, {"lx": 3, "ly": 4}, {"periodic": True}, {"map_mode": "row-major"},
    {"site_order": [1, 0, *range(2, 12)]}, {"max_clusters": 100_001},
])
def test_cached_geometry_separates_every_semantic_input(change):
    from pepsy.operators.pauli_dmt_geometry import _square_lattice_regions_json as cache

    cache.cache_clear()
    config = dict(lx=4, ly=3, region_size=3, periodic=False, map_mode="snake", max_clusters=100_000)
    original = square_lattice_dmt_regions(**config)
    config.update(change)
    actual = square_lattice_dmt_regions(**config)
    mapper = OneDMap(config["lx"], config["ly"], mode=config["map_mode"])
    _, mapping = mapper.build()
    order = config.get("site_order", list(range(12)))
    stored = {coordinate: order.index(logical) for coordinate, logical in mapping.items()}
    assert actual == _connected_inventory(mapper.shape, config["region_size"], config["periodic"], stored)
    assert cache.cache_info().misses == 2
    assert square_lattice_dmt_regions(4, 3) is original


def test_cached_warm_inventory_cannot_bypass_smaller_budget():
    square_lattice_dmt_regions(4, 4, region_size=4)
    with pytest.raises(ValueError, match="max_clusters"):
        square_lattice_dmt_regions(4, 4, region_size=4, max_clusters=20)


def test_geometry_cache_is_bounded():
    from pepsy.operators.pauli_dmt_geometry import _square_lattice_regions_json as cache

    cache.cache_clear()
    for budget in range(5, 145):
        square_lattice_dmt_regions(2, 2, region_size=1, max_clusters=budget)
    assert cache.cache_info().currsize == cache.cache_info().maxsize == 128


@pytest.mark.parametrize("kind", ["plaquettes", "l_shapes", "triples", "connected"])
def test_geometry_uses_size_instead_of_removed_shape_selector(kind):
    with pytest.raises(TypeError, match="kind"):
        square_lattice_dmt_regions(3, 3, kind=kind)


def test_optimizer_connected_inventory_follows_installed_layout():
    import quimb.tensor as qtn

    mapper = OneDMap(3, 3, mode="snake-row-major")
    order = (7, 1, 2, 3, 4, 5, 6, 0, 8)
    opt = MpoOptimizer(qtn.MPO_identity(9), chi=16, mode="dmt", contraction_opt="greedy")
    opt.apply_layout(order)
    _, mapping = mapper.build()
    stored = {site: order.index(logical) for site, logical in mapping.items()}
    regions = opt.dmt_lattice_regions(mapper, region_size=4, periodic=True)
    assert regions == _connected_inventory((3, 3), 4, True, stored)


@pytest.mark.parametrize("size,cap", [(3, 40), (4, 128)])
@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
@pytest.mark.parametrize("ordinary", [False, True])
def test_lossy_compression_preserves_every_connected_region(size, cap, method, ordinary):
    rho, weights, local = product_mixture(9, rank=160, strength=.5)
    regions = square_lattice_dmt_regions(3, 3, region_size=size)
    local_matrices = np.einsum("anp,pij->anij", local, _P)
    if ordinary:
        from pepsy.operators import compress_mpo_dmt

        result, report = compress_mpo_dmt(
            rho.to_mpo(), max_bond=cap, regions=regions, truncation=method, cutoff=0.,
            max_refinement_sweeps=0, region_selection="min_cover", return_report=True,
        )
        assert result.max_bond() <= cap
    else:
        result, report = rho.compress_dmt(
            max_bond=cap, regions=regions, truncation=method, cutoff=0.,
            max_refinement_sweeps=0, region_selection="min_cover", return_report=True,
        )
        assert max(result.pauli_bond_dimensions) <= cap
    output = result if ordinary else result.to_mpo()
    assert max(b.discarded_weight for b in report.bond_reports) > 1e-8
    for region in regions:
        np.testing.assert_allclose(mpo_marginal(output, region), product_marginal(weights, local_matrices, region),
                                   atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("method", ["protected-svd", "optimized"])
@pytest.mark.parametrize("update", ["interval", "canonical"])
def test_gate_replay_protects_complete_post_gate_connected_inventory(method, update):
    from pepsy.operators._pauli_dmt import _region_pattern_cached

    rho, _, _ = product_mixture(9, rank=160, strength=.5)
    mapper = OneDMap(3, 3, mode="snake")
    opt = MpoOptimizer(rho.to_mpo(), [], chi=40, mode="dmt", contraction_opt="greedy")
    regions = opt.dmt_lattice_regions(mapper, region_size=3)
    assert regions == square_lattice_dmt_regions(3, 3, mapper=mapper, region_size=3)
    z, x = np.diag([1., -1.]), np.array([[0., 1.], [1., 0.]])
    gate = expm(-.19j * (np.kron(z, z) + .27 * np.kron(x, z)))
    _, mapping = mapper.build()
    # First adjacent, then a physical neighbor spanning distant MPO positions.
    supports = ((mapping[(0, 0)], mapping[(0, 1)]), (mapping[(0, 0)], mapping[(1, 0)]))
    assert abs(supports[0][0] - supports[0][1]) == 1
    assert abs(supports[1][0] - supports[1][1]) > 1
    # Revisit the same geometry with changed tensors. The interval path keeps
    # its plan in the workspace, while SWAP routing revisits the pattern cache.
    patterns = None
    for step, sites in enumerate(supports + (supports[-1],)):
        cache_before = _region_pattern_cached.cache_info()
        before = dense(opt.p)
        exact = np.eye(2**9).reshape((2,) * 9 + (2**9,))
        evolved = np.tensordot(gate.reshape((2,) * 4), exact, axes=((2, 3), sites))
        labels = list(sites) + [i for i in range(9) if i not in sites]
        full = evolved.transpose(tuple(np.argsort(labels)) + (9,)).reshape(2**9, 2**9)
        target = full @ before @ full.conj().T
        opt.set_gates([(gate, sites)]).run(
            cutoff=0., dmt_regions=regions, dmt_truncation=method, dmt_region_selection="min_cover",
            dmt_check_regions=True, dmt_diagnostics=True, dmt_update=update,
        )
        after = dense(opt.p)
        if step == 1:
            patterns = opt._dmt_canonical_cache.workspace.region_patterns
        elif step == 2:
            cache_after = _region_pattern_cached.cache_info()
            if update == "interval":
                assert patterns is not None
                assert opt._dmt_canonical_cache.workspace.region_patterns is patterns
            else:
                assert cache_after.hits > cache_before.hits
            assert cache_after.misses == cache_before.misses
        assert opt.p.max_bond() <= 40
        for region in regions:
            np.testing.assert_allclose(marginal(after, 9, region), marginal(target, 9, region),
                                       atol=3e-12, rtol=3e-12)


def test_connected_inventory_is_shared_with_density_optimizer_protected_seed():
    rho, _, _ = product_mixture(9, rank=64, strength=.5)
    target = rho.to_mpo()
    regions = square_lattice_dmt_regions(3, 3, region_size=3)
    opt = DmtOptimizer(target, chi=40, patches=regions, initial_guess="dmt", n_steps=0,
                       solver="dmrg", mps_cumulative_fidelity=None, contraction_opt="greedy",
                       rdm_loss="dense",
                       dmt_seed_options={"region_selection": "min_cover", "max_refinement_sweeps": 0})
    result, info = opt.run(global_target=target, return_info=True)
    assert info["initial_density_error"] < 1e-22
    for region in regions:
        np.testing.assert_allclose(mpo_marginal(result, region), mpo_marginal(target, region),
                                   atol=3e-12, rtol=3e-12)
