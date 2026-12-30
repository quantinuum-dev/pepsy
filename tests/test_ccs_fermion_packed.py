"""CPU checks of scaled half and signed twelve-bit Hubbard sectors."""

from math import comb

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator
from pepsy.optimizers.ccs import _fermion_packed as packed
from pepsy.optimizers.ccs import _fermion_sector as sectors


_INITIAL = ((0, 1), (1, 0)) * 3 + ((0, 1), (0, 0))
_FORMATS = ("scaled-fp16", "int12")


@pytest.mark.parametrize(
    "storage,bytes32,bytes256",
    [
        ("scaled-fp16", 9_751_227_200, 9_492_568_800),
        ("int12", 7_387_322_800, 7_128_664_400),
    ],
)
def test_width_18_budget_includes_scales_without_allocating(storage, bytes32, bytes256):
    initial = ((0, 1), (1, 0)) * 9
    options = dict(t=1, U=-2, core_size=18, storage=storage)
    count = comb(18, 9) ** 2
    with pytest.raises(ValueError, match=str(count)):
        FermionicCoreSimulator(initial, **options)
    for block_size, expected in ((32, bytes32), (None, bytes256)):
        sim = FermionicCoreSimulator(
            initial, block_size=block_size, max_sector_size=count, **options
        )
        assert sim.statevector_bytes == expected
        assert sim.backend_info()["block_size"] == (block_size or 256)


@pytest.mark.parametrize("storage", _FORMATS)
@pytest.mark.parametrize("block_size", (32, 256))
def test_actual_layout_and_independent_tail_scale(storage, block_size):
    shape = 3, block_size + 7
    state = packed._PackedKet(shape, (2, block_size + 2), storage, block_size)
    assert state.payload.dtype == (np.float16 if storage == "scaled-fp16" else np.uint8)
    assert state.scales.shape == (3, 2) and state.scales.dtype == np.float32
    assert state.payload.nbytes + state.scales.nbytes == packed.packed_bytes(
        shape, storage, block_size
    )
    tile = np.zeros(shape, dtype=np.complex64)
    tile[0, :4] = [-2047 + 2047j, 2047 - 2047j, -1 - 1j, 1 + 2j]
    tile[0, -1] = -2e-23j
    tile[1, 1] = 1e-37
    data, scales = packed._pack(tile.copy(), storage, block_size)
    assert scales[1, 0] == np.finfo(np.float32).tiny
    assert np.count_nonzero(scales) == 3
    if storage == "int12":
        # Independent little-endian encodings, including both sign boundaries.
        np.testing.assert_array_equal(
            data[0, :4], [[1, 248, 127], [255, 23, 128], [255, 255, 255], [1, 32, 0]]
        )
    else:
        np.testing.assert_array_equal(data[0, 0], [-32768, 32768])
    restored = packed._unpack(data, scales.repeat(block_size, axis=1)[:, : shape[1]])
    assert restored.dtype == np.complex64
    np.testing.assert_allclose(restored[0], tile[0], rtol=6e-4, atol=0)
    np.testing.assert_array_equal(restored[2], 0)


def _rounded_reference(initial, layers, interaction, storage, block_size, repack="gate"):
    """Full-matrix rounding independent of the streaming implementation."""
    up, down = (sectors._Basis(spin) for spin in zip(*initial))
    state = np.zeros((len(up.positions), len(down.positions)), dtype=np.complex64)
    state[up.initial, down.initial] = 1

    def quantize():
        for start in range(0, state.shape[1], block_size):
            block = state[:, start : start + block_size]
            peak = np.maximum(abs(block.real), abs(block.imag)).max(axis=1, keepdims=True)
            scale = peak / np.float32(32768 if storage == "scaled-fp16" else 2047)
            scale[peak == 0] = 1
            for part in (block.real, block.imag):
                x = part / scale
                if storage == "scaled-fp16":
                    part[:] = x.astype(np.float16).astype(np.float32) * scale
                else:
                    part[:] = np.rint(x) * scale

    def hops(layer, spins):
        for i, j, angles, phase in layer:
            for spin in spins:
                view, basis, angle = (state, state.T)[spin], (up, down)[spin], angles[spin]
                if angle:
                    a, b, d, c = basis.rotation(i, j, angle, phase)
                    sectors._rotate(view, (a, b, np.float32(d), c.astype(np.complex64)))
                    if repack == "gate":
                        quantize()

    energy = (up.occupations * interaction) @ down.occupations.T
    if repack == "spin":
        hops(layers[0], (0,))
        quantize()
        hops(layers[0], (1,))
        state *= np.exp(-1j * energy).astype(np.complex64)
        hops(layers[1], (1,))
        quantize()
        hops(layers[1], (0,))
        quantize()
    else:
        hops(layers[0], (0, 1))
        state *= np.exp(-1j * energy).astype(np.complex64)
        quantize()
        hops(layers[1], (1, 0) if layers[1] == layers[0][::-1] else (0, 1))
    return sectors._moments(state, up.occupations, down.occupations)


@pytest.mark.parametrize("storage", _FORMATS)
def test_spin_sweep_rounds_once_per_strip_including_partial_groups(monkeypatch, storage):
    sim = FermionicCoreSimulator(
        _INITIAL, core_size=8, t=1, U=np.linspace(-2, 1, 8), peierls_angle=0.31,
        storage=storage, block_size=32, repack="spin",
    )
    expected = _rounded_reference(_INITIAL, *sim._circuit(0.33), storage, 32, repack="spin")
    # 56 rows and 70 columns. Force three column and three row strips.
    monkeypatch.setattr(packed, "_SWEEP_LIMIT", 56 * 32)
    actual = sim.run(0.33)
    assert actual.info["repack"] == "spin"
    np.testing.assert_allclose(actual.joint_occupations, expected[1], rtol=0, atol=3e-15)
    monkeypatch.setattr(packed, "_SWEEP_LIMIT", 56 * 32 - 1)
    with pytest.raises(ValueError, match="slab"):
        sim.run(0.33)


@pytest.mark.parametrize("storage", _FORMATS)
@pytest.mark.parametrize("formula", ("mirrored", "symmetric"))
def test_streamed_hops_round_each_gate_across_block_boundaries(monkeypatch, storage, formula):
    options = dict(core_size=8, t=1, U=-2, formula=formula, peierls_angle=0.31)
    if formula == "symmetric":
        options["lattice"] = ClusterLattice(8, [(i, (i + 1) % 8) for i in range(8)])
    sim = FermionicCoreSimulator(_INITIAL, storage=storage, block_size=32, **options)
    expected = _rounded_reference(_INITIAL, *sim._circuit(0.33), storage, 32)
    # Force the 56 by 70 sector into tiny tiles, including pairs spanning
    # separate column tiles and a six-value tail.
    monkeypatch.setattr(packed, "_TILE", 32)
    unpack = packed._unpack
    sizes = []

    def check_tile(payload, scales):
        sizes.append(scales.size)
        return unpack(payload, scales)

    monkeypatch.setattr(packed, "_unpack", check_tile)
    result = sim.run(0.33)
    assert max(sizes) == 32
    np.testing.assert_allclose(result.occupations, expected[0], rtol=0, atol=3e-15)
    np.testing.assert_allclose(result.joint_occupations, expected[1], rtol=0, atol=3e-15)


@pytest.mark.parametrize("storage", _FORMATS)
@pytest.mark.parametrize("block_size", (32, 256))
@pytest.mark.parametrize("repack", ("gate", "spin"))
def test_packed_trajectory_and_full_bath_against_double(storage, block_size, repack):
    options = dict(core_size=8, t=1, U=-2, formula="mirrored", peierls_angle=0.3)
    initial = tuple(x[::-1] for x in _INITIAL)
    ref = FermionicCoreSimulator(initial, **options)
    sim = FermionicCoreSimulator(
        initial, storage=storage, block_size=block_size, repack=repack, **options
    )
    # The canonical exchange makes a 56 by 70 ket from a 70 by 56 sector.
    assert sim.statevector_bytes == packed.packed_bytes((56, 70), storage, block_size)
    series = sim.run_trajectory(0.2, steps=5, read_steps=[0, 2, 5])
    expected = ref.run_trajectory(0.2, steps=5, read_steps=[0, 2, 5])
    np.testing.assert_array_equal(series[0].occupations, np.ravel(initial))
    tol = 0.0005 if storage == "scaled-fp16" else 0.001
    for k, result in series.items():
        assert result.info["storage"] == storage and result.info["block_size"] == block_size
        assert result.info["dtype"] == "complex64"
        assert result.occupations.dtype == result.joint_occupations.dtype == np.float64
        np.testing.assert_allclose(
            result.joint_occupations, expected[k].joint_occupations, rtol=0, atol=tol
        )
        stats = result.diagnostics()
        np.testing.assert_allclose(stats["particle_numbers"], (4, 3), rtol=0, atol=1e-14)
        np.testing.assert_allclose(stats["number_variances"], 0, atol=5e-14)
    parent = sim.run_parent(0.2, (1, 2), bath_order=6, steps=5)
    assert parent.info["statevector_bytes"] == sim.statevector_bytes
    np.testing.assert_allclose(
        parent.joint_occupations, series[5].joint_occupations[2:6, 2:6], rtol=0, atol=1e-15
    )


@pytest.mark.parametrize("storage", _FORMATS)
@pytest.mark.parametrize("repack", ("gate", "spin"))
def test_spin_exchange_reuse_matches_independent_signed_parents(storage, repack):
    sim = FermionicCoreSimulator(
        [(1, 0), (0, 1)] * 5,
        core_size=8,
        t=1,
        U=-2,
        formula="mirrored",
        storage=storage,
        repack=repack,
        block_size=32,
        dtype="complex64",
    )
    observed = sim.run(0.27, steps=2)
    assert observed.info["distinct_circuits"] == 2
    mean = np.zeros(20)
    covariance = np.zeros((20, 20))
    for region, weight in sim.region_weights.items():
        local = sim.run_parent(0.27, region, steps=2)
        idx = [2 * i + spin for i in region for spin in (0, 1)]
        mean[idx] += weight * local.occupations
        covariance[np.ix_(idx, idx)] += weight * local.covariance
    joint = covariance + np.outer(mean, mean)
    np.fill_diagonal(joint, mean)
    np.testing.assert_allclose(observed.joint_occupations, joint, rtol=0, atol=2e-15)


@pytest.mark.parametrize("storage", _FORMATS)
@pytest.mark.parametrize("repack", ("gate", "spin"))
def test_frozen_up_sector_single_row_across_multiple_blocks(storage, repack):
    initial = ((0, 1), (0, 0)) * 4
    options = dict(core_size=8, t=1, U=2, formula="first-order")
    sim = FermionicCoreSimulator(initial, storage=storage, block_size=32, repack=repack, **options)
    result = sim.run(0.21, steps=2)
    reference = FermionicCoreSimulator(initial, **options).run(0.21, steps=2)
    np.testing.assert_array_equal(result.occupations[::2], 0)
    np.testing.assert_allclose(
        result.joint_occupations, reference.joint_occupations, rtol=0, atol=0.001
    )


def test_explicit_packed_storage_and_norm_guards():
    def model(**opts):
        return FermionicCoreSimulator(_INITIAL, core_size=8, t=1, U=-2, **opts)

    with pytest.raises(ValueError, match="complex64"):
        model(storage="int12", dtype="complex128")
    with pytest.raises(ValueError, match="storage"):
        model(storage="int16")
    with pytest.raises(ValueError, match="repack"):
        model(repack="spin")
    with pytest.raises(ValueError, match="repack"):
        model(storage="int12", repack="unknown")
    with pytest.raises(ValueError, match="block_size"):
        model(block_size=32)
    with pytest.raises(ValueError, match="block_size"):
        model(storage="scaled-fp16", block_size=64)
    with pytest.raises(TypeError, match="block_size"):
        model(storage="int12", block_size=32.5)
    state = packed._PackedKet((1, 1), (0, 0), "int12", 32)
    state.scales.fill(0)
    with pytest.raises(FloatingPointError, match="norm"):
        state.moments(np.ones((1, 1)), np.ones((1, 1)))
