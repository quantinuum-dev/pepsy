"""Offline checks for the paper scoring workflow. No benchmark downloads."""

from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from examples import ccs_annealing as runner
from examples import ccs_ensemble as ensemble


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
    assert result["settings"] == {"backend": "numpy"}
    assert result["all_20"]["linear"]["mean_error_percent"] == 0
    assert json.loads((path / "dimer-20-scores.json").read_text()) == result
    assert (path / "dimer-20-diagnostics.json").exists()
    with pytest.raises(ValueError, match="Wrong benchmark"):
        ensemble._read(path / "dimer-20-00.npz", opts["case"], 1)
    last = path / "dimer-20-19.npz"
    metadata["settings"]["backend"] = "torch-cuda"
    ensemble._write(last, metadata, dict(linear=m, inverse=m, log=m))
    with pytest.raises(ValueError, match="Inconsistent execution settings"):
        ensemble.run_case(**opts)
    m[0, 1] = np.nan
    ensemble._write(last, metadata, dict(linear=m, inverse=m, log=m))
    with pytest.raises(ValueError, match="Invalid linear"):
        ensemble._read(last, opts["case"], 19)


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
