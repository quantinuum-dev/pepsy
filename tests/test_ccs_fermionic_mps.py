"""Native spinful blocks, inter-block compression and physical readout."""

import sys
import warnings

import numpy as np
import pytest
from scipy.linalg import expm

from pepsy.backends import (
    backend_infer,
    backend_numpy,
    build_backend,
    get_default_array_backend,
    set_default_array_backend,
)
from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator, FermionicMpsSimulator, MpsOptimizer, SymDMRG2
from pepsy.optimizers.ccs.fermionic_mps import _moments, _numbers
from pepsy.tensors import Fermion, OneDMap, ps_to_mps

pytest.importorskip("symmray")


_CHAIN = dict(
    initial_state=[(0, 1), (1, 0), (0, 1), (0, 0), (0, 1), (1, 0)],
    t=1,
    U=-2,
    formula="mirrored",
)
_BLOCKS = ((0, 1), (2, 3), (4, 5))


@pytest.mark.parametrize("device", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_grouped_backend_tracks_state_gates_and_moments(device, dtype):
    if device == "numpy":
        convert = backend_numpy(dtype=dtype)
    else:
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Requires CUDA")
        convert = build_backend(device, dtype=getattr(torch, dtype), set_default=False)
    args = dict(initial_state=[(1, 0), (0, 1), (0, 0), (1, 0)], t=1, U=-2, formula="mirrored")
    exact = FermionicCoreSimulator(**args, core_size=4)
    assert exact.backend == exact.array_backend == "numpy"
    assert exact.backend_dtype == "complex128" and exact.backend_device == "cpu"
    sim = FermionicMpsSimulator(**args, blocks=_BLOCKS[:2], chi=16, to_backend=convert)
    info = sim.backend_info()
    assert sim.backend == "symmray" and sim.backend_dtype == dtype
    assert sim.array_backend == ("numpy" if device == "numpy" else "torch")
    assert sim.backend_device.split(":")[0] == ("cuda" if device == "cuda" else "cpu")
    original = Fermion(spinful=True).hopping_gate(0.2, t=1)
    converted = sim.to_backend(original)
    assert converted.fermionic and converted.charge == original.charge
    assert backend_infer(converted) == info
    assert backend_infer(original)["array_backend"] == "numpy"
    for gate, _ in sim.hubbard_gates(0.2, steps=2):
        assert backend_infer(gate) == info
    results = sim.run_trajectory(0.2, steps=3, read_steps=[0, 1, 3])
    assert sim.optimizer.backend_info() == sim.backend_info() == info
    assert sim.to_backend(converted) is converted
    for step, row in results.items():
        assert info.items() <= row.info.items()
        assert row.occupations.dtype == row.joint_occupations.dtype == np.float64
        assert row.compare(exact.run(0.2, steps=step))["max_error"] < (
            3e-6 if dtype == "complex64" else 2e-12
        )


def test_hubbard_defaults_are_independent_of_global_torch_placement():
    torch = pytest.importorskip("torch")
    previous = get_default_array_backend()
    try:
        build_backend("cpu", dtype=torch.complex64, set_default=True)
        sim = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=8)
        sector = FermionicCoreSimulator(**_CHAIN, core_size=4)
        for solver in (sim, sector):
            assert solver.array_backend == "numpy" and solver.backend_dtype == "complex128"
            solver.run(0.1, steps=1)
            assert solver.array_backend == "numpy" and solver.backend_dtype == "complex128"
    finally:
        set_default_array_backend(previous)


def test_graded_conversion_requires_native_matching_symmetry():
    sim = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=8)
    with pytest.raises(TypeError, match="Symmray"):
        sim.to_backend(np.eye(4))
    with pytest.raises(TypeError, match="symmetry"):
        sim.to_backend(Fermion(spinful=True, symmetry="Z2").observable("number_up"))
    with pytest.raises(TypeError, match="to_backend"):
        FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=8, to_backend="cuda")


def test_convergence_checks_each_read_and_leaves_saved_mps_unchanged():
    sim = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=64)
    saved = sim.run(0.1)
    previous = sim.optimizer
    estimates, report = sim.run_convergence(
        0.2, lower_chis=(16, 32), steps=3, read_steps=iter([3, 0, 1]), atol=1e-11
    )
    assert sim.optimizer is previous and sim.info == saved.info
    assert report["stable"] and list(estimates) == [0, 1, 3]
    assert report["history"][16][0]["max_change"] is None
    assert report["history"][64][3]["peak_bonds"] == (estimates[3].info["peak_step_bond"],)
    exact = FermionicCoreSimulator(**_CHAIN, core_size=6).run(0.2, steps=3)
    np.testing.assert_allclose(estimates[3].joint_occupations, exact.joint_occupations, atol=1e-12)


def test_layout_mixture_and_rank_sensitivity():
    alt = ((0,), (1, 2), (3, 4), (5,))
    sim = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=8, cutoff=1e-14)
    estimates, report = sim.run_convergence(
        0.2, lower_chis=[4, 6], steps=3, read_steps=[0, 3], atol=1e-10, alternate_blocks=alt
    )
    assert sim.optimizer is None and not report["stable"]
    assert report["stable_by_step"] == {0: True, 3: False}
    assert report["history"][8][0]["max_change"] == 0
    last = report["history"][8][3]
    assert last["layout_spread"] > 1e-6
    assert last["max_change"] >= last["pair_rms_change"] > 1e-6
    a = sim.run(0.2, steps=3)
    b = FermionicMpsSimulator(**_CHAIN, blocks=alt, chi=8, cutoff=1e-14).run(0.2, steps=3)
    est = estimates[3]
    assert est.info["estimator"] == "layout-mixture"
    assert [r["blocks"] for r in est.info["components"]] == [_BLOCKS, alt]
    np.testing.assert_allclose(
        est.joint_occupations, (a.joint_occupations + b.joint_occupations) / 2
    )
    diff = a.occupations - b.occupations
    np.testing.assert_allclose(
        est.covariance, (a.covariance + b.covariance) / 2 + np.outer(diff, diff) / 4, atol=1e-14
    )
    assert est.diagnostics()["min_covariance_eigenvalue"] > -1e-12


def test_convergence_rejects_invalid_ladders_and_layouts():
    sim = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=16)
    for ranks in [(4,), (4, 4), (8, 4), (0, 4), (4, 16)]:
        with pytest.raises(ValueError, match="lower_chis"):
            sim.run_convergence(0.2, lower_chis=ranks)
    with pytest.raises(ValueError, match="atol"):
        sim.run_convergence(0.2, lower_chis=(4, 8), atol=np.inf)
    with pytest.raises(ValueError, match="alternate_blocks"):
        sim.run_convergence(0.2, lower_chis=(4, 8), alternate_blocks=_BLOCKS)


@pytest.mark.parametrize(
    "symmetry, charge", [("U1U1", (3, 2)), ("U1", 5), ("Z2Z2", (1, 0)), ("Z2", 1)]
)
def test_mirrored_native_trajectory_matches_full_sector(symmetry, charge):
    exact = FermionicCoreSimulator(**_CHAIN, core_size=6)
    model = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=16, symmetry=symmetry)
    backend = model.backend_info()
    assert backend == dict(
        backend="symmray", array_backend="numpy", dtype="complex128", device="cpu"
    )
    args = dict(steps=6, read_steps=[6, 1, 0, 3, 1])
    ref = exact.run_trajectory(0.2, **args)
    results = model.run_trajectory(0.2, **args)
    assert list(results) == [0, 1, 3, 6]
    for step, row in results.items():
        assert row.sites == ref[step].sites
        assert row.info["charge"] == charge
        assert backend.items() <= row.info.items()
        np.testing.assert_allclose(
            row.joint_occupations, ref[step].joint_occupations, atol=2e-12, rtol=0
        )
        np.testing.assert_allclose(row.occupations, ref[step].occupations, atol=2e-12, rtol=0)
    assert isinstance(model.optimizer, MpsOptimizer)
    assert model.optimizer.backend_info() == model.backend_info() == backend
    arrays = [t.data for t in model.optimizer.p]
    assert len(arrays) == len(_BLOCKS)
    assert all(a.fermionic and str(a.symmetry) == symmetry and a.num_blocks > 1 for a in arrays)
    assert all(str(g.symmetry) == symmetry and g.fermionic for g, _ in model.hubbard_gates(0.2))


def test_symdmrg_dimer_converts_back_to_native_before_hubbard_replay():
    initial = [(1, 0), (0, 1)]
    model = FermionicMpsSimulator(initial, blocks=((0,), (1,)), chi=4, t=1, U=2)
    f = model.fermion
    p = ps_to_mps(2, fermion=f, occupations=initial, dtype="complex128")
    mpo = f.hamiltonian(((0, 1),), t=1, U=2).to_mpo(L=2, compress=False)
    dmrg = SymDMRG2(
        mpo,
        p,
        chi=4,
        bond_dims=[1, 2, 4, 4],
        cutoffs=[1e-13],
        compute_initial_energy=False,
        local_solver="dense",
    )
    dmrg.solve(max_sweeps=8, tol=1e-12)
    native = dmrg.fermionic_state(fermion=f)
    assert native[0].data.fermionic
    operators = tuple(_numbers(f, model.blocks, model.max_elements))

    # In the singlet and symmetric doublon basis, the Hamiltonian is 2x2.
    # A relative sign error can leave ground-state densities unchanged
    # while changing the subsequent doublon probability.
    hop = np.array([[0, -2], [-2, 0]])
    interaction = np.diag([0, 2])
    energies, vectors = np.linalg.eigh(hop + interaction)
    assert dmrg.energy == pytest.approx(energies[0], abs=1e-12)
    _, before, _ = _moments(native, operators)
    assert before[0, 1] == pytest.approx(abs(vectors[1, 0]) ** 2 / 2, abs=1e-12)
    evolution = MpsOptimizer(native, model.hubbard_gates(0.2, steps=3), chi=4, mode="svd")
    evolution.run(cutoff=0)
    half = expm(-0.1j * hop)
    step = half @ expm(-0.2j * interaction) @ half
    target = np.linalg.matrix_power(step, 3) @ vectors[:, 0]
    _, after, _ = _moments(evolution.p, operators)
    assert after[0, 1] == pytest.approx(abs(target[1]) ** 2 / 2, abs=1e-12)


def test_finite_bath_maintains_charge_and_consistent_pairs_across_reads():
    model = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=4, cutoff=1e-14)
    sparse, info = model.run(0.2, steps=6, return_info=True)
    assert info == model.info
    assert info["bond_sizes"] == (4, 4)
    assert info["peak_step_bond"] == 4
    assert info["norm_squared"] == pytest.approx(1, abs=1e-12)
    assert 0 < info["compression_survival"] < 1
    rows = model.run_trajectory(0.2, steps=6, read_steps=range(7))
    np.testing.assert_allclose(rows[6].joint_occupations, sparse.joint_occupations, atol=1e-12)
    assert rows[6].info["compression_survival"] == pytest.approx(info["compression_survival"])
    for row in rows.values():
        checks = row.diagnostics()
        np.testing.assert_allclose(checks["particle_numbers"], (2, 3), atol=1e-12, rtol=0)
        np.testing.assert_allclose(checks["number_variances"], 0, atol=1e-12)
        assert checks["min_pair_probability"] >= -1e-12
        assert checks["min_covariance_eigenvalue"] >= -1e-12


def test_square_mapper_with_one_or_several_blocks():
    graph = ClusterLattice.square(2, 2)
    options = dict(
        initial_state=dict(zip(graph.sites, [(1, 0), (0, 1), (1, 1), (0, 0)])),
        lattice=graph,
        mapper=OneDMap(2, 2, mode="snake"),
        formula="square",
        U=8,
        t=[(-1) ** a[0] if a[0] == b[0] else 1 for a, b in graph.edges],
    )
    exact = FermionicCoreSimulator(**options, core_size=4).run(0.23, steps=3)
    for blocks in (((0, 1, 2, 3),), ((0,), (1,), (2, 3))):
        model = FermionicMpsSimulator(**options, blocks=blocks, chi=16)
        row = model.run(0.23, steps=3)
        assert row.sites == exact.sites
        np.testing.assert_allclose(
            row.joint_occupations, exact.joint_occupations, atol=1e-12, rtol=0
        )
        if len(blocks) == 1:
            assert row.info["bond_sizes"] == ()


def test_fresh_zero_step_and_failed_run_preserve_last_published_optimizer(monkeypatch):
    model = FermionicMpsSimulator(**_CHAIN, blocks=_BLOCKS, chi=16)
    assert model.optimizer is None
    row = model.run(0.2, steps=0)
    np.testing.assert_array_equal(row.occupations, np.ravel(_CHAIN["initial_state"]))
    assert row.info["compression_survival"] is None
    previous = model.optimizer

    def fail(*args, **kwargs):
        raise RuntimeError("test split failure")

    monkeypatch.setattr(MpsOptimizer, "run", fail)
    with pytest.raises(RuntimeError, match="split failure"):
        model.run_trajectory(0.2, read_steps=[0, 1])
    assert model.optimizer is previous and model.info == row.info


def _two_site_hop():
    return FermionicMpsSimulator(
        [(1, 0), (0, 1)],
        t=1,
        U=0,
        formula="first-order",
        blocks=((0,), (1,)),
        chi=1,
    )


def test_tied_singular_values_report_actual_bond(monkeypatch):
    model = _two_site_hop()
    # At pi/4 both spins hop with probability 1/2. The four Schmidt
    # coefficients are exactly 1/2, but an expm can split them by one
    # ulp. Pin only the half-amplitudes in this test's gate so the
    # multiplet check exercises an exact tie on every BLAS build.
    gates = model.hubbard_gates(np.pi / 4)
    hop, sites = gates[0]
    assert sites == (0, 1)
    hop.apply_to_arrays(
        lambda block: np.where(abs(abs(block) - 0.5) < 1e-14, np.round(2 * block) / 2, block)
    )
    monkeypatch.setattr(model, "hubbard_gates", lambda *args, **kwargs: gates)
    with pytest.warns(RuntimeWarning, match="above chi=1"):
        row = model.run(np.pi / 4)
    rank = model.optimizer.p.max_bond()
    assert row.info["peak_step_bond"] == rank == 4
    assert row.info["bond_sizes"] == (rank,)
    np.testing.assert_allclose(row.occupations, 0.5, atol=1e-14, rtol=0)


def test_physical_hop_warns_exactly_when_the_native_split_exceeds_chi():
    model = _two_site_hop()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        row = model.run(np.pi / 4)
    rank = model.optimizer.p.max_bond()
    assert 1 <= rank <= 4
    assert row.info["peak_step_bond"] == rank
    assert row.info["bond_sizes"] == (rank,)
    overflow = [w for w in caught if "above chi=1" in str(w.message)]
    assert len(overflow) == int(rank > model.chi)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"chi": 0}, "positive"),
        ({"cutoff": np.nan}, "cutoff"),
        ({"symmetry": "SU2"}, "symmetry"),
        ({"blocks": ((0,), (1, 3))}, "partition"),
        ({"blocks": ((0, 1, 2), (3, 4, 5))}, "max_elements"),
        ({"max_elements": 65535}, "max_elements"),
        ({"initial_state": [(0, 0)], "blocks": ((0,),)}, "at least two"),
    ],
)
def test_invalid_setup_before_allocation(override, message):
    options = dict(_CHAIN, blocks=_BLOCKS, chi=4)
    options.update(override)
    with pytest.raises(ValueError, match=message):
        FermionicMpsSimulator(**options)


def test_hubbard_cli_reports_native_rank_and_rejects_mixed_options(tmp_path, monkeypatch):
    from examples.ccs_hubbard import main, quench

    path = tmp_path / "moments.npz"
    args = [
        "ccs_hubbard",
        "--case",
        "square4",
        "--time",
        "0",
        "--block-size",
        "2",
        "--chi",
        "8",
        "--output",
        str(path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    with np.load(path, allow_pickle=False) as data:
        assert data["symmetry"] == "U1U1"
        assert data["backend"] == "symmray" and data["array_backend"] == "numpy"
        np.testing.assert_array_equal(data["charge"], [[8, 7]])
        np.testing.assert_allclose(data["norm_squared"], [1.0], atol=1e-12)
        assert data["bond_sizes"].shape == (1, 7)
        assert data["joint_occupations"].shape == (1, 32, 32)
        np.testing.assert_array_equal(data["occupations"][0, ::2].sum(), 7)
    with pytest.raises(ValueError, match="Sector options"):
        quench("chain16", None, block_size=2, chi=8, dtype="complex64")
    with pytest.raises(ValueError, match="require --block-size"):
        quench("chain16", 4, mps_backend="numpy")
    sim, _ = quench("chain16", None, block_size=2, chi=8, mps_dtype="complex64")
    assert sim.backend_dtype == "complex64" and sim.array_backend == "numpy"
    with pytest.raises(ValueError, match="require --block-size"):
        quench("chain16", 4, chi=8)
