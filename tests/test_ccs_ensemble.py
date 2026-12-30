"""Offline checks for the paper scoring workflow. No benchmark downloads."""

from hashlib import sha256
from io import BytesIO
import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from examples import ccs_annealing as runner
from examples import ccs_blocked_mps as single
from examples import ccs_ensemble as ensemble
from examples import ccs_mps_ensemble as mps


def test_mps_table_counts_and_rescoring_are_complete(tmp_path, monkeypatch):
    assert [mps.TABLE_III_MPS[c][0] for c in runner.CASES] == [5, 5, 20, 20, 20]
    case = ("cylinder", 2)
    n = 64
    refs = np.zeros((20, n * (n - 1) // 2))
    refs[:, 0] = 0.5
    source = tmp_path / "instances" / runner.FOLDERS[case[0]]
    source.mkdir(parents=True)
    for i in range(20):
        (source / f"seed{i:02d}.npz").write_bytes(bytes([i]))
    np.savetxt(tmp_path / "ADV1.csv", [[0, 5.596, 0.113], [1, 0, 1]])
    output = tmp_path / "saved"
    computed = []

    def build(data, name, seed, order, **settings):
        from types import SimpleNamespace

        assert settings["chi"] == 128 and settings["spin_flip_symmetry"]
        computed.append(seed)
        matrix = np.eye(n)
        matrix[0, 1] = matrix[1, 0] = 0.5 if seed < 5 else 0
        result = SimpleNamespace(
            info=dict(chi=128, max_bond=2, peak_bond_dimensions=[2], norm_squared=1.0),
            z=np.zeros(n),
            correlation_matrix=matrix,
        )
        return SimpleNamespace(run=lambda *a, **kw: result)

    monkeypatch.setattr(mps, "solver_for", build)
    monkeypatch.setattr(mps, "figure7", lambda *a: (2 * refs[0], {"mps": refs[0]}))
    args = dict(data=tmp_path, output=output, case=case)
    worker = {**args, "output": tmp_path / "worker"}
    with pytest.raises(ValueError, match="seed"):
        mps.run_case(**worker, predict_seed=5)
    with pytest.raises(ValueError, match="no scoring"):
        mps.run_case(**worker, predict_seed=2, score_only=True)
    for _ in range(2):
        assert mps.run_case(**worker, predict_seed=3) is None
    assert computed == [3]
    assert not list(worker["output"].glob("*.json"))
    with np.load(worker["output"] / "cylinder-2-128-03.npz") as row:
        meta = json.loads(row["metadata"].item())
        assert meta["inputs"]["seed"] == 3 and meta["group"] == [3]
    computed.clear()
    with pytest.raises(ValueError, match="CUDA"):
        mps.run_case(**args, svd_driver="gesvd", diagnostics_only=True)
    with pytest.raises(ValueError, match="Torch device"):
        mps.run_case(**args, svd_device="cpu", diagnostics_only=True)
    with pytest.raises(ValueError, match="no CUDA"):
        mps.run_case(**args, device="cuda", svd_device="cpu", svd_driver="gesvd")
    for kwargs in (dict(blocks=[[0]]), dict(block_order="weighted")):
        with pytest.raises(ValueError, match="partition"):
            mps.run_case(**args, balanced_blocks=True, **kwargs)
    with pytest.raises(ValueError, match="cylinder"):
        mps.run_case(tmp_path, output, ("diamond", 20), block_order="ring-search")
    diagnostic = mps.run_case(**args, diagnostics_only=True, pdf="paper.pdf")
    assert computed == list(range(5))
    with pytest.raises(ValueError, match="settings changed"):
        mps.run_case(**args, diagnostics_only=True, score_only=True, cutoff=1e-8)
    assert diagnostic["figure_7_seed_0"]["error_percent"] == pytest.approx(50)
    assert diagnostic["figure_7_seed_0"]["max_abs_vs_figure"] == 0
    assert diagnostic["subset_mean_error_percent"] is None
    with pytest.raises(FileNotFoundError):
        mps.run_case(**args, score_only=True)
    monkeypatch.setattr(mps, "references", lambda *a: refs)
    with pytest.raises(FileNotFoundError):
        mps.run_case(**args, all_seeds=True, score_only=True)
    result = mps.run_case(**args, all_seeds=True)
    assert computed == list(range(20))
    assert result["subset_mean_error_percent"] == 0
    assert result["reference_sha256"] == sha256(refs.tobytes()).hexdigest()
    assert result["all_20_mean_error_percent"] == 75
    assert mps.run_case(**args, score_only=True, all_seeds=True) == result
    assert computed == list(range(20))
    with pytest.raises(ValueError, match="settings changed"):
        mps.run_case(**args, block_order="weighted", score_only=True)
    saved = output / "cylinder-2-128-00.npz"
    with np.load(saved, allow_pickle=False) as row:
        meta = json.loads(row["metadata"].item())
        z, zz = row["z"], row["zz"]
    zz[0, 1] = zz[1, 0] = 1.1
    ensemble._write(saved, meta, dict(z=z, zz=zz))
    with pytest.raises(ValueError, match="Invalid blocked MPS"):
        mps.run_case(**args, score_only=True)
    zz[0, 1] = zz[1, 0] = 0.5
    ensemble._write(saved, meta, dict(z=z, zz=zz))
    (source / "seed02.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Inputs"):
        mps.run_case(**args, score_only=True)
    refs[2, 0] = np.nan
    with pytest.raises(ValueError, match="20 finite"):
        mps.run_case(**args, score_only=True)


@pytest.mark.optional
def test_cuda_ensemble_driver_is_scoped_and_part_of_resume_key(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("symmray")
    from pepsy.backends import TorchLinalgConfig, build_backend, get_torch_linalg_config

    case = ("cylinder", 2)
    monkeypatch.setitem(mps.TABLE_III_MPS, case, (2, 0.0))
    monkeypatch.setitem(mps.SPINS, "cylinder", 3)
    monkeypatch.setattr(mps, "integration_grid", lambda duration: np.array([0, 0.05]))
    schedule = np.array([[0, 1, 1], [0.05, 1, 1]])
    monkeypatch.setattr(mps, "anneal_schedule", lambda *args: schedule)
    folder = tmp_path / "instances" / runner.FOLDERS["cylinder"]
    folder.mkdir(parents=True)
    for i in range(2):
        (folder / f"seed{i:02d}.npz").write_bytes(bytes([i]))

    def build(data, name, seed, order, **settings):
        return mps.BlockedMpsSimulator(
            lattice=runner.ClusterLattice(3, [(0, 2)]),
            blocks=order,
            hamiltonian=0.3 + seed,
            chi=settings["chi"],
            spin_flip_symmetry=True,
            to_backend=build_backend("cuda", torch.complex64, set_default=False),
        )

    drivers = []
    svd = torch.linalg.svd

    def record_driver(*args, **kwargs):
        drivers.append(kwargs.get("driver"))
        return svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", record_driver)
    monkeypatch.setattr(mps, "solver_for", build)
    opts = dict(
        data=tmp_path, output=tmp_path / "out", case=case, device="cuda",
        blocks=[[0], [1], [2]], batch_size=2, diagnostics_only=True,
    )
    previous = TorchLinalgConfig(svd_driver="gesvdj")
    with previous.activated():
        result = mps.run_case(**opts, svd_driver="gesvd")
        assert drivers and set(drivers) == {"gesvd"}
        assert get_torch_linalg_config() == previous
        assert result["settings"]["svd_driver"] == "gesvd"
        with pytest.raises(ValueError, match="settings changed"):
            mps.run_case(**opts, svd_driver="gesvdj", score_only=True)


@pytest.mark.optional
def test_per_seed_layout_and_cpu_svd_survive_singleton_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from pepsy.backends import build_backend

    case = ("diamond", 20)
    monkeypatch.setitem(mps.TABLE_III_MPS, case, (3, 0.0))
    monkeypatch.setitem(mps.SPINS, "diamond", 3)
    grid = np.array([0, 0.05])
    monkeypatch.setattr(mps, "integration_grid", lambda duration: grid)
    monkeypatch.setattr(mps, "anneal_schedule", lambda *a: np.array([[0, 1, 1], [0.05, 1, 1]]))
    folder = tmp_path / "instances" / runner.FOLDERS["diamond"]
    folder.mkdir(parents=True)
    layouts = [[[i], [(i + 1) % 3], [(i + 2) % 3]] for i in range(3)]
    for i in range(3):
        (folder / f"seed{i:02d}.npz").write_bytes(bytes([i]))
    monkeypatch.setattr(mps, "find_balanced_blocks", lambda data, name, seed, **kw: layouts[seed])
    built = []

    def build(data, name, seed, order, **settings):
        assert order == layouts[seed]
        built.append(seed)
        return mps.BlockedMpsSimulator(
            lattice=runner.ClusterLattice(3, [(0, 2)]), blocks=order, hamiltonian=0.5,
            chi=settings["chi"], to_backend=build_backend("cpu", torch.complex64, set_default=False),
        )

    monkeypatch.setattr(mps, "solver_for", build)
    output = tmp_path / "out"
    opts = dict(
        data=tmp_path, output=output, case=case, device="cpu", batch_size=2,
        balanced_blocks=True, diagnostics_only=True, chi=2,
    )
    result = mps.run_case(**opts, svd_device="cpu")
    assert built == [0, 1, 2]
    with np.load(output / "diamond-20-2-02.npz", allow_pickle=False) as row:
        meta = json.loads(row["metadata"].item())
    assert meta["inputs"]["blocks"] == layouts[2]
    assert meta["info"]["batch"]["cpu_svd_groups"] > 0
    assert mps.run_case(**opts, svd_device="cpu", score_only=True) == result
    with pytest.raises(ValueError, match="settings changed"):
        mps.run_case(**opts, score_only=True)
    layouts[1] = layouts[0]
    with pytest.raises(ValueError, match="settings changed"):
        mps.run_case(**opts, svd_device="cpu", score_only=True)
    assert built == [0, 1, 2]


def test_seed_average_is_not_a_pooled_norm():
    m = np.eye(3)
    m[0, 1] = m[1, 0] = 0.4
    m[0, 2] = m[2, 0] = 0.2
    rows = []
    for seed, ref in enumerate(([0.2, 0.2, 0], [0.4, 0.2, 0])):
        predictions = {"linear": m}
        if seed == 0:
            predictions["inverse"] = m
        rows.append({"scores": runner.score(predictions, np.asarray(ref), {})})
    result = ensemble.aggregate(rows)
    assert result["linear"]["mean_error_percent"] == pytest.approx(50 / np.sqrt(2))
    assert result["inverse"]["available"] == 1
    assert result["inverse"]["mean_error_percent"] is None
    assert result["log"]["available"] == 0
    assert result["log"]["mean_error_percent"] is None


def test_table_iii_uses_the_first_five_diamond_seeds():
    rows = []
    for i in range(20):
        scores = {"log": {"error_percent": i, "min_G1": -1e-11 if i < 5 else -1e-9}}
        rows.append(dict(seed=i, scores=scores))
    result = ensemble.summarize(("diamond", 20), rows)
    table = result["table_iii_subset"]["log"]
    assert table["mean_error_percent"] == 2
    assert table["g1_violations"] == 0
    assert table["difference_pp"] == pytest.approx(2 - 9.1018)
    assert result["all_20"]["log"]["mean_error_percent"] == 9.5
    assert result["all_20"]["log"]["g1_violations"] == 15
    with pytest.raises(ValueError, match="seed"):
        ensemble.summarize(("diamond", 20), rows[1:] + rows[-1:])


def test_bath_controls_use_separate_predictions_and_targets(tmp_path, monkeypatch):
    case = ("cylinder", 7)
    assert len(ensemble.BATH_CONTROLS) == 4
    args = dict(data=tmp_path, output=tmp_path, case=case, score_only=True)
    with pytest.raises(ValueError, match="Table II cylinder"):
        ensemble.run_case(**args, control=(20, "conditional"))
    with pytest.raises(ValueError, match="Figure 7"):
        ensemble.run_case(**args, control=(20, "isolated"), pdf="v2.pdf")
    monkeypatch.setitem(ensemble.SPINS, "cylinder", 3)
    monkeypatch.setattr(ensemble, "references", lambda *args: np.ones((20, 3)))
    for i in range(20):
        path = tmp_path / f"cylinder-7-20-isolated-{i:02d}.npz"
        meta = dict(
            name="cylinder", duration=7, seed=i, failures={"inverse": "indefinite"},
            inverse_min_eigenvalue=-0.1,
            settings=dict(core_size=20, bath="isolated", dt=0.005),
        )
        ensemble._write(path, meta, dict(linear=np.eye(3), log=np.eye(3)))
    result = ensemble.run_case(**args, control=(20, "isolated"))
    assert "table_iii_subset" not in result
    assert result["all_20"]["linear"]["paper_error_percent"] == 15.5793
    assert result["all_20"]["linear"]["mean_error_percent"] == 100
    assert result["all_20"]["linear"]["difference_pp"] == pytest.approx(100 - 15.5793)
    assert result["all_20"]["inverse"]["mean_error_percent"] is None
    assert result["all_20"]["inverse"]["difference_pp"] is None
    with pytest.raises(FileNotFoundError):
        ensemble.run_case(**args)
    meta["settings"]["bath"] = "conditional"
    ensemble._write(path, meta, dict(linear=np.eye(3), log=np.eye(3)))
    with pytest.raises(ValueError, match="Wrong bath"):
        ensemble.run_case(**args, control=(20, "isolated"))


def test_rescore_twenty_predictions_from_king_zip(tmp_path, monkeypatch):
    path = tmp_path / "predictions"
    path.mkdir()
    n = 54
    reference = np.zeros((20, n * (n - 1) // 2))
    for seed in range(20):
        m = np.eye(n)
        m[0, 1] = m[1, 0] = reference[seed, 0] = (seed + 1) / 30
        metadata = dict(
            name="dimer",
            duration=20,
            seed=seed,
            failures={},
            inverse_min_eigenvalue=0.2,
            settings=dict(backend="numpy", inputs_sha256=str(seed)),
        )
        ensemble._write(
            path / f"dimer-20-{seed:02d}.npz", metadata, dict(linear=m, inverse=m, log=m)
        )
    opts = dict(data=tmp_path, output=path, case=("dimer", 20), score_only=True)

    def figure(pdf, column):
        assert pdf == "example.pdf" and column == 4
        return 2 * reference[0], {"log": reference[0]}

    monkeypatch.setattr(ensemble, "figure7", figure)
    diagnostic = ensemble.run_case(**opts, diagnostics_only=True, pdf="example.pdf")
    assert diagnostic["figure_7_seed_0"]["log"]["error_percent"] == pytest.approx(50)
    assert diagnostic["figure_7_seed_0"]["log"]["max_abs_vs_figure"] == 0
    assert "error_percent" not in diagnostic["instances"][0]["scores"]["log"]
    assert diagnostic["reference_chi"] is None
    assert diagnostic["all_20"]["log"]["available"] == 20
    assert diagnostic["all_20"]["log"]["mean_error_percent"] is None
    with pytest.raises(FileNotFoundError):
        ensemble.run_case(**opts)
    payload = BytesIO()
    np.savez(payload, corrs=reference)
    with ZipFile(tmp_path / "correlations.zip", "w") as z:
        z.writestr(
            "correlations/mps/3d_(3, 3, 3)_precision256/20ns/chi724/"
            "correlations_uppertriangular_20_seeds.npz",
            payload.getvalue(),
        )
    result = ensemble.run_case(**opts)
    assert result["reference_chi"] == 724
    assert result["reference_sha256"] == sha256(reference.tobytes()).hexdigest()
    assert not result["inputs_verified"]
    assert result["settings"] == {"backend": "numpy"}
    assert result["all_20"]["linear"]["mean_error_percent"] == 0
    assert json.loads((path / "dimer-20-scores.json").read_text()) == result
    assert (path / "dimer-20-diagnostics.json").exists()
    with pytest.raises(ValueError, match="Wrong benchmark"):
        ensemble._read(path / "dimer-20-00.npz", opts["case"], 1)
    source = tmp_path / "instances" / runner.FOLDERS["dimer"]
    source.mkdir(parents=True)
    (source / "seed00.npz").write_bytes(b"different")
    schedule = tmp_path / "ADV1.csv"
    np.savetxt(schedule, [[0, 5.596, 0.113], [1, 0, 1]])
    with pytest.raises(ValueError, match="Inputs changed"):
        ensemble.run_case(**opts)
    schedule.unlink()
    last = path / "dimer-20-19.npz"
    metadata["settings"]["backend"] = "torch-cuda"
    ensemble._write(last, metadata, dict(linear=m, inverse=m, log=m))
    with pytest.raises(ValueError, match="Inconsistent execution settings"):
        ensemble.run_case(**opts)
    m[0, 1] = np.nan
    ensemble._write(last, metadata, dict(linear=m, inverse=m, log=m))
    with pytest.raises(ValueError, match="Invalid linear"):
        ensemble._read(last, opts["case"], 19)


def test_alternative_data_dwave_bundle_and_ambiguous_entries(tmp_path):
    relative = "correlations/mps/2d_(8, 8)_precision256/2ns/chi1024/"
    relative += "correlations_uppertriangular_20_seeds.npz"
    payload = BytesIO()
    data = np.arange(20 * 2016, dtype=float).reshape(20, 2016)
    np.savez(payload, corrs=data)
    path = tmp_path / "data_dwave.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("data_dwave/" + relative, payload.getvalue())
    np.testing.assert_array_equal(runner.references(tmp_path, "cylinder", 2, 1024), data)
    with ZipFile(path, "a") as archive:
        archive.writestr(relative, payload.getvalue())
    with pytest.raises(ValueError, match="Expected one"):
        runner.references(tmp_path, "cylinder", 2, 1024)


def test_prediction_resume_checks_inputs_and_backend(tmp_path, monkeypatch):
    # Use the real loader and solver on three spins with one time step.
    case = ("cylinder", 2)
    monkeypatch.setitem(ensemble.CASES, case, (2, "isolated", 2, 1024, 0))
    monkeypatch.setitem(ensemble.SPINS, "cylinder", 3)
    folder = tmp_path / "instances" / runner.FOLDERS["cylinder"]
    folder.mkdir(parents=True)
    instance = folder / "seed00.npz"
    instance.write_bytes(b"same")
    np.savetxt(tmp_path / "ADV1.csv", [[0, 5.596, 0.113], [1, 0, 1]])
    calls = []

    def model(data, name, seed, q, bath, **options):
        calls.append(seed)
        return runner.CoherentCoreSimulator(
            "plus",
            lattice=runner.ClusterLattice(3, [(0, 1), (1, 2)]),
            core_size=q,
            hamiltonian=-1,
            bath=bath,
            **options,
        )

    monkeypatch.setattr(ensemble, "simulator", model)
    path = tmp_path / "test.npz"
    for _ in range(2):
        ensemble._predict(tmp_path, path, case, 0, "numpy", None, "auto")
    assert calls == [0]
    with pytest.raises(ValueError, match="changed"):
        ensemble._predict(tmp_path, path, case, 0, "torch-cuda", None, "auto")
    instance.write_bytes(b"new")
    with pytest.raises(ValueError, match="changed"):
        ensemble._predict(tmp_path, path, case, 0, "numpy", None, "auto")


def test_paper_thresholds_count_physical_spins():
    assert runner.paper_threshold("cylinder", 2) > 64
    assert runner.paper_threshold("cylinder", 7) == 15
    assert runner.paper_threshold("cylinder", 20) == 18
    assert runner.paper_threshold("diamond", 20) == runner.paper_threshold("dimer", 20) == 14


def test_single_cli_saves_selected_layout_cutoff_and_backend(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "instances" / runner.FOLDERS["cylinder"]
    folder.mkdir(parents=True)
    edges = [(i, i + 8) for i in range(56)]
    edges += [(i, i // 8 * 8 + (i + 1) % 8) for i in range(64)]
    i, j = np.array(edges).T
    np.savez(folder / "seed00.npz", i=i, j=j, Jij=np.linspace(-1, 1, len(edges)))
    monkeypatch.setattr(single, "integration_grid", lambda duration: [0, 0.01])
    monkeypatch.setattr(single, "anneal_schedule", lambda *a: [(0, 1, 1), (0.01, 1, 1)])
    build = single.solver_for
    monkeypatch.setattr(single, "solver_for", lambda *a, **kw: build(*a, imaginary_steps=1, **kw))
    out = tmp_path / "single.npz"
    args = [
        "ccs_blocked_mps", str(tmp_path), "--output", str(out), "--block-order", "ring-search",
        "--chi", "2", "--cutoff", "2e-8",
    ]
    monkeypatch.setattr(sys, "argv", args)
    single.main()
    report = json.loads(capsys.readouterr().out)
    assert report["blocks"] == single.balanced_blocks(tmp_path, "cylinder", 0, ring_search=True)
    assert report["device"] == "numpy" and report["cutoff"] == 2e-8
    assert report["max_bond"] == 2 and report["order"] == "ring-search"
    with np.load(out, allow_pickle=False) as saved:
        assert json.loads(saved["metadata"].item()) == report
        assert saved["zz"].shape == (64, 64)
    monkeypatch.setattr(sys, "argv", [*args, "--svd-device", "cpu"])
    with pytest.raises(SystemExit):
        single.main()
    assert "Torch device" in capsys.readouterr().err
