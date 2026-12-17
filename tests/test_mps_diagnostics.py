"""Contracts for MPS report formatting and timing summaries."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import quimb as qu
import quimb.tensor as qtn

from pepsy.operators import ClusterLattice, square_lattice_dmt_regions
from pepsy.optimizers import MpsOptimizer
from pepsy.optimizers.mps.diagnostics import _summarize_fit_timing
from pepsy.tensors import OneDMap


pytestmark = [pytest.mark.core, pytest.mark.mps]


@pytest.mark.parametrize("mode", ["direct", "mpo", "quimb-direct", "fit", "dmrg2",
                                 "dmrg3", "mix", "svd", "swap", "perm", "exact", "batch-exact"])
def test_public_progress_style_matches_standalone_native_bar(mode, monkeypatch):
    created = []

    class Bar:
        def __init__(self, **options):
            created.append(options)

        def update(self, n):
            pass

        def set_postfix(self, values):
            pass

        def close(self):
            pass

    monkeypatch.setattr("tqdm.tqdm", Bar)
    state = qtn.MPS_computational_state("00", dtype="complex128")
    opt = MpsOptimizer(state, [(qu.pauli("X"), (0,))], chi=2, mode=mode)
    opt.run(progbar=True)
    assert len(created) == 1
    style = MpsOptimizer.progress_style(mode)
    assert style == {key: created[0][key] for key in ("ascii", "colour")}
    style["colour"] = "changed"
    assert MpsOptimizer.progress_style(mode)["colour"] == created[0]["colour"]


@pytest.mark.parametrize("mode", ["direct", "dm", "zipup", "svd", "swap", "perm",
                                 "dmrg", "dmrg2", "dmrg3", "mix", "exact", "exact-batch"])
def test_caller_owned_progress_receives_native_gate_updates_without_changing_replay(mode):
    class Display:
        def __init__(self):
            self.n = 0
            self.updates = []
            self.postfixes = []
            self.closes = 0

        def update(self, n):
            self.n += n
            self.updates.append(n)

        def set_postfix(self, values):
            self.postfixes.append(dict(values))

        def close(self):
            self.closes += 1

    state = qtn.MPS_computational_state("0000", dtype="complex128")
    stream = [(qu.hadamard(), (0,)), (qu.CNOT(), (0, 2)), (qu.pauli("Y"), (1,))]
    quiet = MpsOptimizer(state, stream, chi=2, mode=mode)
    visible = MpsOptimizer(state, stream, chi=2, mode=mode)
    display = Display()
    for _ in range(2):
        quiet.run(cutoff=0., n_iter=2)
        visible.run(progbar=display, cutoff=0., n_iter=2)
        np.testing.assert_allclose(visible.to_dense(), quiet.to_dense(), atol=1e-12)
        assert visible.logical_order == quiet.logical_order
        assert visible.info_c == quiet.info_c
        assert visible.p.exponent == quiet.p.exponent
    assert display.n == 2 * len(stream)
    assert display.closes == 0
    if mode != "exact-batch":
        assert {"~F", "bond" if mode == "mix" else "bnd"} <= display.postfixes[-1].keys()
    display.close()
    assert display.closes == 1


@pytest.mark.parametrize("reference_kind", ["exact_run", "supplied"])
def test_regional_rdm_errors_match_dense_after_permutation(reference_kind):
    state = qtn.MPS_computational_state("0000", dtype="complex128")
    gates = [(qu.hadamard(), (0,)), (qu.CNOT(), (0, 3)), (qu.CNOT(), (3, 1))]
    opt = MpsOptimizer(state, gates, chi=1, mode="perm")
    quiet = opt.copy()
    target_dense = np.zeros(16, dtype="complex128")
    target_dense[[0, 13]] = 1 / np.sqrt(2)
    reference = None
    if reference_kind == "supplied":
        reference = MpsOptimizer(state, gates, chi=4, mode="exact-batch")
        reference.run()

    regions = [(0, 3), (2,), (1, 2)]
    opt.run(cutoff=0., rdm_diagnostics=True, rdm_regions=regions, rdm_reference=reference)
    quiet.run(cutoff=0.)
    assert opt.logical_order != list(range(4))
    assert opt.logical_order == quiet.logical_order
    assert opt.info_c == quiet.info_c
    np.testing.assert_allclose(opt.to_dense(), quiet.to_dense())
    current = opt.to_dense().reshape(-1)
    current /= np.linalg.norm(current)
    expected = {
        sites: np.linalg.norm(
            qu.partial_trace(current, (2,) * 4, sites)
            - qu.partial_trace(target_dense, (2,) * 4, sites)
        )
        for sites in regions
    }
    report = opt.get_rdm_diagnostics()
    assert report["reference"] == reference_kind
    assert report["region_errors"] == pytest.approx(expected)
    assert report["rms_local_rdm_error"] == pytest.approx(np.linalg.norm(list(expected.values())) / np.sqrt(3))
    assert report["max_local_rdm_error"] == pytest.approx(max(expected.values()))
    assert expected[report["worst_region"]] == pytest.approx(max(expected.values()))
    assert opt.norm_diagnostics(include_history=False)["rdm_diagnostics"] == report
    report["region_errors"].clear()
    assert opt.get_rdm_diagnostics()["region_errors"]
    assert quiet.get_rdm_diagnostics() is None


@pytest.mark.parametrize("ell", [2, 3, 4])
@pytest.mark.parametrize("chi", [1, 2, 8])
def test_rdm_errors_for_2d_connected_regions_across_bond_caps(ell, chi):
    mapper = OneDMap(2, 3, mode="snake-row-major")
    _, site_map = mapper.build()
    lattice = ClusterLattice.square(*mapper.shape)
    regions = square_lattice_dmt_regions(*mapper.shape, mapper=mapper, region_size=ell)
    nsites = len(lattice.sites)
    assert regions and all(len(region) == ell for region in regions)
    assert any(region[-1] - region[0] + 1 > ell for region in regions)

    # A weighted graph state has a direct dense oracle from its edge phases.
    gates = [(qu.hadamard(), (site,)) for site in range(nsites)]
    dims = (2,) * nsites
    bits = np.indices(dims).reshape(nsites, -1)
    phase = np.zeros(2**nsites)
    for index, (first, last) in enumerate(lattice.edges):
        a, b = site_map[first], site_map[last]
        angle = 0.35 + 0.19 * index
        gates.append((np.diag([1, 1, 1, np.exp(1j * angle)]), (a, b)))
        phase += angle * bits[a] * bits[b]
    exact = np.exp(1j * phase) / np.sqrt(2**nsites)

    state = qtn.MPS_computational_state("0" * nsites, dtype="complex128")
    opt = MpsOptimizer(state, gates, chi=chi)
    opt.run(cutoff=0., rdm_diagnostics=True, rdm_regions=regions)
    approximate = opt.to_dense().reshape(-1)
    approximate /= np.linalg.norm(approximate)
    expected = {
        region: np.linalg.norm(
            qu.partial_trace(approximate, dims, region) - qu.partial_trace(exact, dims, region)
        )
        for region in regions
    }
    report = opt.get_rdm_diagnostics()
    assert report["region_errors"] == pytest.approx(expected, abs=1e-11)
    assert report["rms_local_rdm_error"] == pytest.approx(
        np.linalg.norm(list(expected.values())) / np.sqrt(len(regions)), abs=1e-11
    )
    assert report["max_local_rdm_error"] == pytest.approx(max(expected.values()), abs=1e-11)
    assert expected[report["worst_region"]] == pytest.approx(max(expected.values()), abs=1e-11)
    assert opt.p.max_bond() <= chi
    if chi == 8:
        assert report["max_local_rdm_error"] < 1e-11
    else:
        assert report["rms_local_rdm_error"] > 1e-5


def test_rdm_exact_reference_follows_the_selected_layout_gate_order():
    state = qtn.MPS_computational_state("00", dtype="complex128")
    opt = MpsOptimizer(state, [(qu.hadamard(), (0,)), (qu.pauli("Z"), (0,))], chi=2)
    plan = {"site_order": (1, 0), "site_map": {1: 0, 0: 1}, "replay_event_order": (1, 0)}
    with pytest.warns(DeprecationWarning, match="temporary reorder"):
        opt.run(layout=plan, layout_report=False, rdm_diagnostics=True, rdm_regions=[(0,)])
    assert opt.get_rdm_diagnostics()["max_local_rdm_error"] == pytest.approx(0., abs=1e-12)


def test_rdm_report_requires_opt_in_and_uses_auto_hq(monkeypatch, capsys):
    optimizers = []
    partial_trace = qtn.MatrixProductState.partial_trace_exact

    def read(state, where, **kwargs):
        optimizers.append(kwargs["optimize"])
        return partial_trace(state, where, **kwargs)

    monkeypatch.setattr(qtn.MatrixProductState, "partial_trace_exact", read)
    state = qtn.MPS_computational_state("000")
    opt = MpsOptimizer(state, [(qu.pauli("X").real, (2,))], chi=2, mode="svd")
    opt.run(rdm_regions=[(0, 2)])
    assert not optimizers
    assert "rdm_diagnostics" not in opt.norm_diagnostics(include_history=False)
    with pytest.raises(ValueError, match="requires rdm_regions"):
        opt.run(rdm_diagnostics=True)

    opt.run(rdm_diagnostics=True, rdm_regions=[(0, 2)], rdm_reference=state, progbar=True)
    assert optimizers == ["auto-hq", "auto-hq"]
    assert opt.get_rdm_diagnostics()["max_local_rdm_error"] == pytest.approx(0.)
    assert "~F=" in capsys.readouterr().out
    opt.run()
    assert opt.get_rdm_diagnostics() is None


@pytest.mark.parametrize("supply_reference", [True, False])
def test_rdm_report_remaps_compiled_schedule_regions(supply_reference):
    state = qtn.MPS_computational_state("100")
    schedule = SimpleNamespace(stream=[(qu.pauli("X").real, (0,))], site_order=(1, 2, 0))
    opt = MpsOptimizer(state, chi=2, mode="svd").set_gate_schedule(schedule)
    reference = qtn.MPS_computational_state("110") if supply_reference else None
    opt.run(rdm_diagnostics=True, rdm_regions=[(0, 1)], rdm_reference=reference)
    assert opt.get_rdm_diagnostics()["region_errors"] == pytest.approx({(0, 1): 0.})


def test_fit_summary_preserves_call_counts_and_overlapping_phase_totals():
    """A repeated FIT call and a nested phase must not inflate the totals."""
    records = [
        {
            "fit_index": 0, "site_count": 2, "elapsed_seconds": 4.0,
            "canonicalization_seconds": 2.0,
            "moving_canonicalization_seconds": 0.5,
        },
        {"fit_index": 0, "site_timings": [{}, {}], "elapsed_seconds": 3.0},
        {"fit_index": 1, "site_count": 3, "elapsed_seconds": 1.0},
    ]
    original = deepcopy(records)

    result = _summarize_fit_timing(iter(records))

    assert result["calls"] == 2
    assert result["sweeps"] == 3
    assert result["site_updates"] == 7
    assert result["elapsed_seconds"] == 8.0
    assert result["canonicalization_seconds"] == 2.0
    assert result["moving_canonicalization_seconds"] == 0.5
    assert result["svd_seconds"] == 0.0
    assert records == original
    assert all(value == 0 for value in _summarize_fit_timing([]).values())


@pytest.mark.parametrize("objective", ["compression", "replay"])
def test_layout_report_keeps_objective_specific_measurements(objective):
    """Replay shows the graph proxy, while compression shows operator loads."""
    plan = {
        "objective": objective,
        "input_stats": {"loss": 8.0},
        "stats": {
            "loss": 4.0, "static_loss": 2.0,
            "max_operator_cut_load": 3, "total_operator_cut_load": 5,
            "rank_bounded_cuts": 2,
            "replay": {"status": "ok", "peak_bond": 4,
                       "peak_log2_bond": 2, "profile": [{}, {}]},
        },
    }
    original = deepcopy(plan)

    report = MpsOptimizer._layout_report_text(plan)

    if objective == "compression":
        assert "score: 8 -> 4 (50.0% lower)" in report
        assert "operator cut load max/total: 3/5 | bounded cut probes: 2" in report
    else:
        assert "graph proxy score: 8 -> 2 (75.0% lower)" in report
        assert "replay peak bond/log2: 4/2 | profiled events: 2" in report
    assert plan == original
    assert MpsOptimizer._layout_report_text({}) is None


def test_layout_report_preserves_subclass_formatters():
    """Delegating a report must still use the subclass's formatting hooks."""
    class CustomReport(MpsOptimizer):
        @staticmethod
        def _format_layout_value(value):
            return f"[{value}]"

        @classmethod
        def _format_layout_reduction(cls, before, after):
            return "custom reduction"

    report = CustomReport._layout_report_text({"input_stats": {"loss": 1}})
    assert "score: custom reduction" in report
    assert "event span max/mean: [0]/[0.0] -> [0]/[0.0]" in report
