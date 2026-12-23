"""Offline analytical fit references and launch-free wall preparation."""

import json
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from pepsy.vmc import (
    AnalyticIsingVMC,
    AnalyticRegularization,
    AnalyticTDVPDriver,
    SamplingConfig,
    VMCSamples,
)
from pepsy.vmc._analytic_regularization import gauge_scale, select_shift, validation_scores

pytestmark = pytest.mark.vmc


def _problem():
    rng = np.random.default_rng(97)
    sites = {
        (0, 0): (1, 2, 1, 2, 2),
        (0, 1): (1, 1, 2, 3, 2),
        (0, 2): (1, 1, 3, 1, 2),
        (1, 0): (2, 1, 1, 1, 2),
    }
    tensors = {s: rng.normal(size=d) + 1j * rng.normal(size=d) for s, d in sites.items()}
    tensors[0, 0][:, :, :, 0] *= 32
    tensors[0, 1][:, :, 0] /= 32
    model = AnalyticIsingVMC(tensors, J=-0.7, h=0.2)
    return model, 1 - 2 * np.array(list(np.ndindex(2, 2, 2, 2)))


@pytest.mark.parametrize("sweeps", [0, 2])
@pytest.mark.parametrize("cutoff", [None, 0.0, 0.35])
def test_filtered_weighted_fit_matches_direct_svd_with_prior(sweeps, cutoff):
    m, x = _problem()
    original = m.parameters.copy()
    scale = gauge_scale(m, original, sweeps) if sweeps else np.ones_like(original.real)
    train = x[[0, 0, 1, 2, 3, 4, 6, 7, 9, 9, 12, 14, 15]]
    ratios, jac = m.evaluate(train)
    a, b = m.edges.T
    energy = m.J * (train[:, a] * train[:, b]).sum(1) - m.h * ratios.sum(1)
    weights = np.arange(1, len(train) + 1, dtype=float)
    w = weights / weights.sum()
    c = (jac - w @ jac) * np.sqrt(w)[:, None] / scale
    prior = np.arange(m.n_params) * (0.0001 - 0.0007j)
    rhs = -1j * np.sqrt(w) * (energy - w @ energy) - c @ (scale * prior)
    u, s, vh = np.linalg.svd(c, full_matrices=False)
    keep = s > max(cutoff or 0, 1e-10) * s[0]
    shift = 0.017
    correction = (s[keep] / (s[keep] ** 2 + shift)) * (u[:, keep].conj().T @ rhs)
    expected = prior + (vh[keep].conj().T @ correction) / scale
    policy = AnalyticRegularization(gauge_sweeps=sweeps, svd_rcond=cutoff)
    v, report = m.fit(
        train, weights=weights, prior_velocity=prior, diag_shift=shift, regularization=policy
    )
    np.testing.assert_allclose(v, expected, rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(m.parameters, original)
    assert report["solve_residual"] < 1e-9
    if cutoff is not None:
        assert report["spectrum"]["retained_rank"] == keep.sum()
        np.testing.assert_allclose(report["spectrum"]["singular_max"], s[0])
    if cutoff:
        assert report["spectrum"]["discarded_rhs_fraction"] > 0.01
        assert report["train_error"] > report["solve_residual"]


def test_diagonal_gauge_preserves_flip_ratios_with_holes_and_unequal_bonds():
    model, x = _problem()
    ratios, gradient = model.evaluate(x)
    original = model.parameters.copy()
    scale = gauge_scale(model, original, 3)
    assert np.ptp(scale) > 0.01
    np.testing.assert_array_equal(scale[::2], scale[1::2])
    model.parameters = scale * original
    for tensor in model.to_peps().values():
        np.testing.assert_allclose(np.linalg.norm(tensor), 1)
    new_ratios, new_gradient = model.evaluate(x)
    np.testing.assert_allclose(new_ratios, ratios, atol=1e-11)
    np.testing.assert_allclose(new_gradient * scale, gradient, atol=1e-11)


def test_noise_rule_uses_paired_chain_means_and_chooses_strongest_eligible_shift():
    residual = np.array([1, 3, -1, -3], complex)
    scores = validation_scores(residual, np.zeros(4), np.arange(4), 2)
    np.testing.assert_array_equal(scores, [1.0, 9.0])
    losses = [dict(shift=s, validation_error=e) for s, e in [(1, 3), (0.1, 1), (0.5, 1.1)]]
    scores = np.array([[9, 9], [1, 1], [0, 3]])
    assert select_shift(losses, scores, 1) == 2
    assert losses[2]["validation_mse_excess"] == 0.5
    assert losses[2]["validation_mse_excess_se"] == pytest.approx(1.5)
    assert select_shift(losses, scores, 0) == 1


def test_noise_selection_excludes_test_chains_and_requires_validation_axes():
    m, x = _problem()
    policy = AnalyticRegularization(validation_sigma=1, svd_rcond=1e-6)
    kw = dict(regularization=policy, diag_shift=(1e-3, 0.1, 1.0))
    with pytest.raises(ValueError, match="validation chains"):
        m.fit(x[:8], validation=x[8:12], **kw)
    validation = x[8:12].reshape(2, 2, 4)
    a, first = m.fit(x[:8], validation=validation, heldout=x[12:], **kw)
    b, second = m.fit(x[:8], validation=validation, heldout=x[:3], **kw)
    np.testing.assert_allclose(a, b, atol=1e-10)
    assert first["shift"] == second["shift"]
    assert all("validation_mse_excess_se" in s for s in first["candidates"])


def test_fixed_fit_preserves_chain_axes_for_samples_and_arrays():
    m, x = _problem()
    train = x[[0, 1, 2, 3, 4, 1, 6, 7]].reshape(4, 2, 4)
    validation, heldout = x[8:12].reshape(2, 2, 4), x[12:].reshape(2, 2, 4)
    options = dict(
        diag_shift=(0.001, 0.1, 1.0),
        regularization=AnalyticRegularization(validation_sigma=1.0),
    )
    expected, reference = m.fit(
        train.reshape(-1, 4), validation=validation, heldout=heldout.reshape(-1, 4), **options
    )
    velocity, report = m.fit(
        VMCSamples(train), validation=VMCSamples(validation), heldout=VMCSamples(heldout), **options
    )
    np.testing.assert_allclose(velocity, expected)
    assert report["candidates"] == reference["candidates"]
    assert report["training_samples"] == 8
    measured = m.measure_samples(train)
    assert report["energy_stderr_per_site"] == pytest.approx(measured.energy_stderr / 4)

    weights = np.arange(8).reshape(4, 2)
    weighted, stats = m.fit(train, weights=weights)
    flat, _ = m.fit(train.reshape(-1, 4), weights=weights.ravel())
    np.testing.assert_allclose(weighted, flat)
    assert "energy_stderr_per_site" not in stats
    with pytest.raises(ValueError, match="weights"):
        m.fit(train, weights=weights.T)
    for key in ("weights", "proposal_log_probs"):
        batch = VMCSamples(train, **{key: weights})
        with pytest.raises(ValueError, match="unweighted"):
            m.fit(batch)
        with pytest.raises(ValueError, match="unweighted"):
            m.fit(train, validation=batch)
        with pytest.raises(ValueError, match="unweighted"):
            m.fit(train, heldout=batch)
        with pytest.raises(ValueError, match="unweighted"):
            m.measure_samples(batch)


def test_radius_excludes_oversized_candidates_and_rejects_all_without_clipping():
    m, x = _problem()
    original = m.parameters.copy()
    v, _ = m.fit(x, diag_shift=0.001)
    damped, _ = m.fit(x, diag_shift=100.0)
    radius = 0.1 * (np.linalg.norm(v) + np.linalg.norm(damped)) / (2 * np.linalg.norm(original))
    policy = AnalyticRegularization(max_relative_update=radius)
    with pytest.raises(ValueError, match="step_size"):
        m.fit(x, regularization=policy)
    with pytest.raises(FloatingPointError, match="update radius"):
        m.fit(x, diag_shift=0.001, regularization=policy, step_size=0.1)
    got, report = m.fit(
        x, validation=x, diag_shift=[0.001, 100.0], regularization=policy, step_size=0.1
    )
    np.testing.assert_allclose(got, damped)
    assert report["relative_update"] < radius < report["rejected_shifts"][0]["relative_update"]
    np.testing.assert_array_equal(original, m.parameters)


def test_fixed_stage_uses_supplied_parameters_and_validates_checkpoint_policy(
    monkeypatch, tmp_path
):
    m, x = _problem()
    original = m.parameters.copy()
    p = original * np.linspace(1, 2, len(original))
    samples = VMCSamples(x.reshape(2, 8, 4))
    monkeypatch.setattr(m, "_sample", lambda *a, **kw: samples)
    policy = AnalyticRegularization(
        gauge_sweeps=1, svd_rcond=0.1, validation_sigma=1, max_relative_update=10
    )
    kw = dict(
        dt=0.02,
        sampling=SamplingConfig(2, n_chains=8, seed=2),
        validation_chains=2,
        heldout_chains=2,
        diag_shift=[0.1, 1.0],
    )
    driver = m.make_tdvp_driver(regularization=policy, **kw)
    v, stats, last = driver._stage(p, None, 1, None)
    scale = gauge_scale(m, p, 1)
    np.testing.assert_allclose(
        stats["relative_update"], 0.02 * np.linalg.norm(v * scale) / np.linalg.norm(p * scale)
    )
    np.testing.assert_array_equal(original, m.parameters)
    # Construct a checkpoint fixture without evolving or sampling a state.
    driver.steps, driver.time = 1, 0.02
    driver.initial, driver.previous_velocity = last, v
    path = tmp_path / "state.npz"
    driver.save_checkpoint(path)
    with pytest.raises(ValueError, match="settings"):
        m.make_tdvp_driver(**kw).load_checkpoint(path)
    m.make_tdvp_driver(regularization=policy, **kw).load_checkpoint(path)


def test_null_spectrum_and_invalid_controls():
    m = AnalyticIsingVMC({(0, 0): np.ones((1, 1, 1, 1, 2))})
    v, info = m.fit([[1]], regularization=AnalyticRegularization(svd_rcond=0.1))
    assert not v.any() and info["spectrum"]["retained_rank"] == 0
    assert info["spectrum"]["singular_min_kept"] is None
    for options in (
        dict(gauge_sweeps=-1),
        dict(validation_sigma=-0.1),
        dict(svd_rcond=1),
        dict(max_relative_update=np.nan),
        dict(max_relative_update=0),
    ):
        with pytest.raises(ValueError):
            AnalyticRegularization(**options)


def test_preflight_full_grid_and_legacy_wall_without_launch(tmp_path, monkeypatch, capsys):
    root = Path(__file__).parents[1] / "examples"
    example = run_path(str(root / "analytic_ising_wall.py"))
    assert len(example["wall"](4)) == 98
    for cls, method in ((AnalyticTDVPDriver, "step"), (AnalyticIsingVMC, "_sample")):
        monkeypatch.setattr(cls, method, lambda *a, **kw: pytest.fail("preflight started work"))
    out = tmp_path / "preview"
    monkeypatch.setattr(
        sys, "argv", ["wall", "@" + str(root / "analytic_ising_10x10.args"), "--out", str(out)]
    )
    example["main"]()
    info = json.loads(capsys.readouterr().out)
    assert info["dry_run"] and not out.exists()
    assert (info["sites"], info["edges"], info["n_params"]) == (100, 180, 36992)
    assert info["training_draws_per_stage"] == [2048, 4096]
    assert info["end_time"] == 1 and info["readout_samples"] == 4096
