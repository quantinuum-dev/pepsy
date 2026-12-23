"""Small independent numerical references for analytical spin PEPS tVMC."""

import json
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.vmc import (
    AdaptiveSamplingConfig,
    AnalyticIsingVMC,
    ContractionConfig,
    MCState,
    OperatorFactor,
    OperatorSum,
    ProductTerm,
    SamplingConfig,
    VMC,
    VMCBackendCapabilityError,
    VMCSamples,
)
from pepsy.vmc._analytic_boundary import Boundary, _qr_driver
from pepsy.vmc._analytic_parallel import partition_strings
from pepsy.vmc._analytic_sampling import chain_statistics

pytestmark = pytest.mark.vmc


def _strings(n):
    return 1 - 2 * np.array(list(np.ndindex(*(2,) * n)))


def _dense(model):
    return model.to_peps().to_dense(optimize="greedy").reshape(-1)


def _model(shape=(2, 2), bond=2, **opts):
    peps = qtn.PEPS.rand(*shape, bond_dim=bond, dtype="complex128", seed=37)
    return AnalyticIsingVMC(peps, J=-0.8, h=0.37, **opts)


def test_portable_backend_compiles_fields_and_observables_and_shares_state():
    direct = _model()
    sampling = SamplingConfig(n_samples=64, n_chains=8, seed=84)
    state = MCState(direct.to_peps(), sampling=sampling)
    terms = [ProductTerm(-0.37, (OperatorFactor(site, "x"),)) for site in direct.sites]
    for i, j in direct.edges:
        terms.append(
            ProductTerm(
                -0.8, (OperatorFactor(direct.sites[i], "Z"), OperatorFactor(direct.sites[j], "Z"))
            )
        )
    observable = OperatorSum((ProductTerm(0.3, (OperatorFactor((0, 1), "z"),)),), constant=0.25)
    vmc = VMC(
        OperatorSum(terms),
        state,
        backend="analytic",
        observables={"field": observable},
        contraction=ContractionConfig(method="boundary", chi=4),
    )
    batch = vmc.sample()
    assert batch.chain_shape == (8, 8)
    result = vmc.measure(samples=batch)
    np.testing.assert_allclose(result.local_values, direct.measure_samples(batch).local_values)
    np.testing.assert_allclose(
        result.observables["field"], 0.3 * batch.configs[..., 1].mean() + 0.25
    )
    driver = vmc.make_tdvp_driver(dt=0.02)
    assert driver.setup is vmc.native
    driver.step()
    direct.make_tdvp_driver(dt=0.02, sampling=sampling).step()
    np.testing.assert_allclose(vmc.to_peps().to_dense(), _dense(direct)[:, None])
    with pytest.raises(VMCBackendCapabilityError):
        vmc.run(1)
    with pytest.raises(VMCBackendCapabilityError):
        vmc.expect(OperatorSum((ProductTerm(1.0, (OperatorFactor((0, 1), "y"),)),)))
    with pytest.raises(ValueError, match="finite real"):
        VMC(OperatorSum(constant=1j), state, backend="analytic")
    with pytest.raises(ValueError, match="chi"):
        VMC(OperatorSum(), state, backend="analytic", contraction="exact", chi=2)


def test_portable_sampling_forwards_controls_and_measurement_reuses_draws(monkeypatch):
    model = _model()
    state = MCState(model.to_peps(), n_samples=16, n_chains=4)
    field = OperatorSum((ProductTerm(1, (OperatorFactor((0, 1), "z"),)),))
    vmc = VMC(field, state, backend="analytic", observables={"field": field})
    assert vmc.setup.backend == vmc.backend == "analytic"
    assert vmc.setup.problem is vmc.problem
    batch = VMCSamples(_strings(4)[[0, 2, 3, 5, 1, 1, 4, 8]].reshape(2, 4, 4))
    adaptive = AdaptiveSamplingConfig(target_ess=4, max_draws_per_chain=8)
    initial = batch.configs[0]
    calls = []

    def fixed(self, sampling, **options):
        calls.append(sampling)
        assert options["adaptive"] is adaptive
        assert options["initial"] is initial
        assert options["metropolis_mix"] == 0.25
        return batch

    monkeypatch.setattr(AnalyticIsingVMC, "sample", fixed)
    retained = vmc.sample(initial=initial, adaptive=adaptive, metropolis_mix=0.25)
    measurement = vmc.measure(samples=retained)
    expected = batch.configs[..., 1]
    np.testing.assert_allclose(measurement.local_values, expected)
    assert measurement.observables["field"] == expected.mean()
    assert vmc.expect(field, samples=retained).observables["expectation"] == expected.mean()
    direct = model.measure_samples(batch.configs, observables={"field": field})
    assert direct.observables == measurement.observables
    np.testing.assert_array_equal(direct.local_values, model.measure_samples(batch).local_values)
    for bad in ({"energy": field}, {"": field}):
        with pytest.raises(ValueError):
            vmc.measure(bad)
        with pytest.raises(ValueError):
            model.measure_samples(batch, bad)
    with pytest.raises(TypeError, match="mapping"):
        vmc.measure(field)
    assert calls == [state.sampling]


@pytest.mark.parametrize("owned", [False, True])
def test_fit_row_partition_preserves_draw_order_and_first_owner(owned):
    x = _strings(3)[[5, 2, 5, 0, 7, 3, 0, 2, 3]]
    owners = np.array([2, 0, 1, 2, 1, 2, 0, 1, 1]) if owned else None
    unique, inverse, counts = partition_strings(x[:4], x[4:7], x[7:], ranks=4, owners=owners)
    np.testing.assert_array_equal(unique[inverse], x)
    assert len(unique) == 5
    assert len(counts) == 4 and sum(counts) == len(unique)
    if owned:
        for i, rank in enumerate(np.repeat(np.arange(4), counts)):
            first = np.flatnonzero(inverse == i)[0]
            assert owners[first] == rank
        assert counts[-1] == 0
    else:
        assert counts == [2, 1, 1, 1]


@pytest.mark.parametrize("shape,bond", [((2, 3), 2), ((3, 2), 3), ((2, 2), 1)])
def test_flip_ratios_and_both_log_derivative_coordinates(shape, bond):
    model = _model(shape, bond)
    x = _strings(model.n_sites)
    psi = _dense(model)
    ratios, g = model.evaluate(x)
    flipped = np.arange(len(x))[:, None] ^ (1 << np.arange(model.n_sites)[::-1])
    np.testing.assert_allclose(ratios, psi[flipped] / psi[:, None], atol=1.0e-11)
    rng = np.random.default_rng(71)
    direction = rng.normal(size=model.n_params)
    original = model.parameters
    for phase in (1.0, 1j):
        h = 1.0e-6
        model.parameters = original + phase * h * direction
        plus = _dense(model)
        model.parameters = original - phase * h * direction
        minus = _dense(model)
        np.testing.assert_allclose(
            g @ (phase * direction), (plus - minus) / (2 * h * psi), rtol=1.0e-7, atol=2.0e-8
        )
    model.parameters = original
    np.testing.assert_array_equal(_dense(model), psi)


def test_mapping_with_holes_nonuniform_bonds_and_single_row():
    rng = np.random.default_rng(321)
    arrays = {
        (0, 0): rng.normal(size=(1, 1, 1, 2, 2)),
        (0, 1): rng.normal(size=(1, 1, 2, 3, 2)),
        (0, 2): rng.normal(size=(1, 1, 3, 1, 2)),
        (0, 4): rng.normal(size=(1, 1, 1, 1, 2)),
    }
    model = AnalyticIsingVMC(arrays)
    np.testing.assert_array_equal(model.edges, [[0, 1], [1, 2]])
    x = _strings(4)
    a, b, c, d = [v.squeeze() for v in arrays.values()]
    psi = np.einsum("ai,abj,bk,l->ijkl", a, b, c, d).ravel()
    ratios, _ = model.evaluate(x)
    np.testing.assert_allclose(ratios, psi[np.arange(16)[:, None] ^ [8, 4, 2, 1]] / psi[:, None])
    for k, t in model.to_peps().items():
        np.testing.assert_array_equal(t, arrays[k])
    with pytest.raises(ValueError, match="Mismatched"):
        AnalyticIsingVMC({**arrays, (0, 2): c[:2].reshape(1, 1, 2, 1, 2)})
    with pytest.raises(ValueError, match="Exterior"):
        AnalyticIsingVMC({(0, 0): arrays[0, 0]})


def test_weighted_fit_repeats_and_validation_are_independent_of_test_data():
    model = _model()
    x = _strings(4)
    train = x[[0, 1, 1, 3, 5, 8, 8, 8, 13]]
    weights = np.arange(1.0, 10.0)
    shifts = [0.0001, 0.01, 0.5]
    kw = dict(diag_shift=shifts, validation=x[6:12], weights=weights)
    v, stats = model.fit(train, heldout=x[12:], **kw)
    v2, stats2 = model.fit(train, heldout=x[:3], **kw)
    np.testing.assert_allclose(v, v2, atol=1.0e-10)
    assert stats["shift"] == stats2["shift"]
    assert stats["unique_train"] == 6 and stats["unseen_samples"] == 3
    assert stats["solve_residual"] < 1.0e-10
    assert stats["validation_error"] == min(r["validation_error"] for r in stats["candidates"])
    r, g = model.evaluate(train)
    energy = -0.8 * (train[:, [0, 0, 1, 2]] * train[:, [1, 2, 3, 3]]).sum(1) - 0.37 * r.sum(1)
    w = weights / weights.sum()
    design = (g - w @ g) * np.sqrt(w)[:, None]
    rhs = -1j * np.sqrt(w) * (energy - w @ energy)
    # Reference in parameter space, with all repeats present explicitly.
    system = design.conj().T @ design + stats["shift"] * np.eye(model.n_params)
    np.testing.assert_allclose(v, np.linalg.solve(system, design.conj().T @ rhs), atol=1.0e-9)
    repeated = np.repeat(train, weights.astype(int), axis=0)
    np.testing.assert_allclose(model.fit(repeated, diag_shift=stats["shift"])[0], v, atol=1.0e-10)
    prior = np.arange(model.n_params) * (0.03 + 0.1j)
    adjusted, report = model.fit(
        train, weights=weights, diag_shift=stats["shift"], prior_velocity=prior
    )
    expected = np.linalg.solve(system, design.conj().T @ rhs + stats["shift"] * prior)
    np.testing.assert_allclose(adjusted, expected, atol=1.0e-9)
    assert report["solve_residual"] < 1.0e-10


def test_rescaled_tensors_and_quimb_axis_permutation():
    p = qtn.PEPS.rand(3, 3, bond_dim=2, dtype="complex128", seed=4)
    x = _strings(9)[::80]
    r, g = AnalyticIsingVMC(p).evaluate(x)
    for t in p.tensors:
        t.transpose_(*reversed(t.inds))
        t.modify(data=t.data * 1.0e-40)
    m = AnalyticIsingVMC(p)
    ratios, gradients = m.evaluate(x)
    np.testing.assert_allclose(ratios, r, atol=1.0e-12)
    np.testing.assert_allclose(gradients * 1.0e-40, g, atol=1.0e-12)
    restored = m.to_peps()
    for site in m.sites:
        assert restored[site].inds == p[site].inds
        np.testing.assert_array_equal(restored[site].data, p[site].data)


def test_midpoint_matches_schrodinger_solution_and_keeps_input_private(monkeypatch):
    # At D=3 this four-spin state has full projective tangent rank. A complete
    # basis gives the same unregularized velocity at any strictly positive weights.
    model = _model(bond=3)
    psi = _dense(model)
    x = _strings(4)
    z = (x[:, [0, 0, 1, 2]] * x[:, [1, 2, 3, 3]]).sum(1)
    h = np.diag(-0.8 * z)
    for bit in [1, 2, 4, 8]:
        h[np.arange(16), np.arange(16) ^ bit] = -0.37
    e, u = np.linalg.eigh(h)
    dt = 0.001
    exact = u @ (np.exp(-1j * dt * e) * (u.conj().T @ psi))
    calls = []

    def sample(env, config, initial, mix, stage, **kwargs):
        calls.append(stage)
        return VMCSamples(x[:, None, :], acceptance_rate=1.0)

    monkeypatch.setattr(model, "_sample", sample)
    sampling = SamplingConfig(n_chains=1, n_samples=16)
    driver = model.make_tdvp_driver(dt=dt, sampling=sampling, diag_shift=1.0e-10)
    before = model.template.to_dense(optimize="greedy").ravel().copy()
    a, b = driver.step()
    final = _dense(model)
    assert calls == [0, 1] and driver.time == dt
    assert max(a["train_error"], b["train_error"]) < 1.0e-6
    fidelity = abs(np.vdot(exact, final) / np.linalg.norm(exact) / np.linalg.norm(final)) ** 2
    assert 1 - fidelity < 1.0e-10
    np.testing.assert_array_equal(before, model.template.to_dense(optimize="greedy").ravel())


def test_seeded_sampling_preserves_chains_and_chunk_independence():
    a = _model((3, 2), chi=3, cutoff=1.0e-8, chunk_size=1)
    b = _model((3, 2), chi=3, cutoff=1.0e-8, chunk_size=7)
    config = SamplingConfig(n_chains=7, n_samples=28, burn_in=2, thin=2, seed=122)
    result = a.sample(config)
    np.testing.assert_array_equal(b.sample(config).configs, result.configs)
    assert result.chain_shape == (4, 7)
    assert 0 < result.diagnostics["move_rate"] <= result.acceptance_rate <= 1.0
    m = a.measure_samples(result)
    spins = result.configs.reshape(-1, 6)
    r, _ = b.evaluate(spins)
    i, j = a.edges.T
    expected = (-0.8 * (spins[:, i] * spins[:, j]).sum(1) - 0.37 * r.sum(1)).reshape(4, 7)
    np.testing.assert_allclose(m.local_values, expected)
    np.testing.assert_allclose(m.energy_stderr, expected.real.mean(0).std(ddof=1) / np.sqrt(7))
    ess = min(28, 7 * expected.real.var(ddof=1) / expected.real.mean(0).var(ddof=1))
    np.testing.assert_allclose(m.effective_sample_size, ess)


@pytest.mark.parametrize("shape", [(3, 8), (8, 3), (4, 4)])
def test_boundary_qr_preserves_rank_deficient_inputs(shape):
    rng = np.random.default_rng(23)
    a = np.asfortranarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    a[:, 1] = a[:, 0]
    original = a.copy()
    q, r = _qr_driver()(a)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(min(shape)), atol=1e-14)
    np.testing.assert_allclose(q @ r, original, atol=1e-14)
    np.testing.assert_array_equal(np.tril(r, -1), 0)


def test_compressed_sampling_and_derivatives_match_numpy_qr(monkeypatch):
    model = _model((3, 3), chi=2, cutoff=1e-8)
    config = SamplingConfig(n_samples=32, n_chains=8, seed=89)
    batch = model.sample(config)
    ratios, g = model.evaluate(batch.configs[0])
    monkeypatch.setattr("pepsy.vmc._analytic_boundary._qr_driver", lambda: np.linalg.qr)
    baseline = model.sample(config)
    np.testing.assert_array_equal(batch.configs, baseline.configs)
    reference, gradients = model.evaluate(baseline.configs[0])
    np.testing.assert_allclose(ratios, reference, atol=1e-11)
    np.testing.assert_allclose(g, gradients, atol=1e-11)


def test_training_energy_diagnostics_preserve_chain_order_and_repeats():
    model = _model()
    config = SamplingConfig(n_samples=48, n_chains=8, seed=95)
    batch = model.sample(config)
    measurement = model.measure_samples(VMCSamples(batch.configs[:, :5]))
    driver = model.make_tdvp_driver(dt=0.01, sampling=config, validation_chains=1, heldout_chains=2)
    first, _ = driver.step()
    assert first["unique_train"] < 30
    np.testing.assert_allclose(first["energy_ess"], measurement.effective_sample_size)
    np.testing.assert_allclose(first["energy_stderr_per_site"], measurement.energy_stderr / 4)
    assert model.measure_samples(VMCSamples(batch.configs[:1])).effective_sample_size is None


@pytest.mark.parametrize("shape", [(1, 4), (3, 3), (4, 2)])
def test_batched_boundary_join_matches_independent_bilinear_contractions(shape):
    model = _model(shape, chi=3, cutoff=1e-6)
    x = _strings(model.n_sites)[::7][:17]
    with Boundary(model, model.parameters) as env:
        bits = env.bits(x)
        cut = (shape[0] // 2) * shape[1]
        reference = []
        for row in bits:
            top = env.boundary(False, row[:cut].tobytes())
            bottom = env.boundary(True, row[cut:].tobytes())
            state = np.ones((1, 1), complex)
            for a, b in zip(top, bottom, strict=True):
                state = np.einsum("ab,apc,bpd->cd", state, a, b)
            reference.append(state.item())
        np.testing.assert_allclose(env.amplitudes(bits), reference, rtol=1e-12, atol=1e-13)


def test_split_rhat_matches_rank_normalized_and_folded_reference():
    stats = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(62).integers(-3, 4, (13, 5))
    x[:, 1] *= 7
    split = np.vstack([x[:6].T, x[-6:].T])

    def reference(values):
        ranks = stats.rankdata(values, axis=None).reshape(values.shape)
        z = stats.norm.ppf((ranks - 0.375) / (values.size + 0.25))
        within = z.var(axis=1, ddof=1).mean()
        return np.sqrt(5 / 6 + z.mean(axis=1).var(ddof=1) / within)

    folded = reference(abs(split - np.median(split)))
    assert folded > reference(split)
    np.testing.assert_allclose(chain_statistics(x)["split_rhat"], folded)
    for frozen in (np.ones((7, 4)), np.tile([1, 1, -1, -1], (7, 1))):
        result = chain_statistics(frozen)
        assert result["split_rhat"] is None and result["ess"] is None
        json.dumps(result, allow_nan=False)
    assert chain_statistics(x[:3])["split_rhat"] is None


@pytest.mark.parametrize("stop_early", [False, True])
def test_adaptive_sampling_keeps_fixed_stream_and_burn_in(stop_early):
    model = _model(chunk_size=3)
    options = dict(n_chains=8, seed=65, burn_in=2, thin=2)
    policy = AdaptiveSamplingConfig(
        max_draws_per_chain=9,
        target_ess=1 if stop_early else 72,
        max_split_rhat=5.0 if stop_early else 1.0,
    )
    signs = np.array([-1, 1, -1, 1])
    batch = model.sample(SamplingConfig(2, **options), adaptive=policy, imbalance_signs=signs)
    length = 4 if stop_early else 9
    baseline = model.sample(SamplingConfig(length, **options), imbalance_signs=signs)
    assert batch.chain_shape == (length, 8)
    np.testing.assert_array_equal(batch.configs, baseline.configs)
    assert batch.acceptance_rate == baseline.acceptance_rate
    for key in ("move_rate", "mixing"):
        assert batch.diagnostics[key] == baseline.diagnostics[key]
    assert batch.diagnostics["sampling_rounds"] == (2 if stop_early else 4)
    assert batch.diagnostics["sampling_status"] == ("target_met" if stop_early else "limit_reached")
    metrics = batch.diagnostics["mixing"]
    assert metrics["imbalance"] == chain_statistics((batch.configs * signs).mean(-1))
    assert set(metrics) == {"imbalance", "magnetization", "wall_length"}


def test_adaptive_driver_uses_training_chains_only_and_reuses_each_row(tmp_path):
    model = _model(chi=1, chunk_size=3)
    config = SamplingConfig(2, n_chains=8, burn_in=1, thin=2, sampler_seed=57)
    policy = AdaptiveSamplingConfig(max_draws_per_chain=5, target_ess=25)
    kwargs = dict(dt=0.01, sampling=config, validation_chains=1, heldout_chains=2)
    driver = model.make_tdvp_driver(**kwargs, adaptive=policy)
    ref_model = _model(chi=1, chunk_size=3)
    fixed = SamplingConfig(5, n_chains=8, burn_in=1, thin=2, sampler_seed=57)
    ref = ref_model.sample(fixed)
    training = ref.configs[:, :5]
    v, _ = ref_model.fit(training.reshape(-1, model.n_sites))
    velocity, stage, last = driver._stage(model.parameters, None, 0, None)
    np.testing.assert_array_equal(last, ref.configs[-1])
    np.testing.assert_allclose(v, velocity, atol=1e-11)
    assert stage["mixing"]["magnetization"] == chain_statistics(training.mean(-1))
    assert stage["training_samples"] == 25
    assert stage["retained_rows"] == len(np.unique(ref.configs.reshape(-1, 4), axis=0))
    assert stage["retained_rows"] < ref.configs.shape[0] * ref.configs.shape[1]
    energy = ref_model.measure_samples(VMCSamples(training)).local_values
    assert stage["energy_split_rhat"] == chain_statistics(energy.real / 4)["split_rhat"]
    driver.step()
    driver.save_checkpoint(tmp_path / "adaptive.npz")
    with pytest.raises(ValueError, match="settings"):
        ref_model.make_tdvp_driver(**kwargs).load_checkpoint(tmp_path / "adaptive.npz")
    resumed = ref_model.make_tdvp_driver(**kwargs, adaptive=policy)
    resumed.load_checkpoint(tmp_path / "adaptive.npz")
    driver.step()
    resumed.step()
    np.testing.assert_array_equal(driver.initial, resumed.initial)
    np.testing.assert_array_equal(driver.setup.parameters, resumed.setup.parameters)


def test_unmet_strict_mixing_target_does_not_advance_or_fit(monkeypatch):
    # A product state concentrated on one string has perfect acceptance but no motion.
    model = AnalyticIsingVMC({(0, 0): np.array([1.0, 0.0]).reshape(1, 1, 1, 1, 2)})
    config = SamplingConfig(1, n_chains=3, seed=24)
    initial = np.ones((3, 1), np.int8)
    driver = model.make_tdvp_driver(
        dt=0.01,
        sampling=config,
        initial=initial,
        adaptive=AdaptiveSamplingConfig(
            max_draws_per_chain=4,
            max_split_rhat=1.1,
            require_convergence=True,
        ),
    )
    monkeypatch.setattr(model, "_fit", lambda *a, **kw: pytest.fail("Unexpected fit"))
    with pytest.raises(FloatingPointError, match="Mixing targets unmet"):
        driver.step()
    assert driver.steps == 0 and driver.time == 0.0
    np.testing.assert_array_equal(driver.initial, 1)


def test_adaptive_controls_reject_impossible_budgets():
    for options in (
        {},
        dict(target_ess=0),
        dict(target_ess=np.nan),
        dict(max_split_rhat=0.9),
    ):
        with pytest.raises(ValueError):
            AdaptiveSamplingConfig(max_draws_per_chain=8, **options)
    model = _model()
    policy = AdaptiveSamplingConfig(max_draws_per_chain=8, target_ess=20)
    with pytest.raises(ValueError, match="training sample count"):
        model.make_tdvp_driver(
            dt=0.01,
            sampling=SamplingConfig(4, n_chains=4),
            heldout_chains=2,
            adaptive=policy,
        )
    with pytest.raises(ValueError, match="initial draws"):
        model.sample(SamplingConfig(9, n_chains=4), adaptive=policy)
    with pytest.raises(ValueError, match="imbalance_signs"):
        model.sample(SamplingConfig(1, n_chains=2), imbalance_signs=[0, 1])


@pytest.mark.parametrize("seed", [73, None])
def test_checkpoint_replays_next_step_and_prior(tmp_path, seed):
    settings = dict(
        sampling=SamplingConfig(n_samples=48, n_chains=8, sampler_seed=seed),
        t0=0.1,
        dt=0.02,
        validation_chains=2,
        heldout_chains=2,
        diag_shift=[1e-4, 1e-2],
        previous_velocity_weight=0.7,
    )
    driver = _model().make_tdvp_driver(**settings)
    path = tmp_path / "step.npz"
    driver.step()
    driver.save_checkpoint(path)
    expected = driver.step()
    resumed = _model().make_tdvp_driver(**settings)
    resumed.load_checkpoint(path)
    actual = resumed.step()
    assert resumed.steps == driver.steps == 2 and resumed.time == driver.time
    np.testing.assert_array_equal(resumed.initial, driver.initial)
    np.testing.assert_array_equal(resumed.setup.parameters, driver.setup.parameters)
    np.testing.assert_array_equal(resumed.previous_velocity, driver.previous_velocity)
    assert [s["heldout_error"] for s in actual] == [s["heldout_error"] for s in expected]


def test_checkpoint_validates_before_restoring_and_replaces_atomically(tmp_path, monkeypatch):
    sampling = SamplingConfig(n_samples=12, n_chains=4, seed=23)
    path = tmp_path / "state.npz"
    model = _model()
    driver = model.make_tdvp_driver(dt=0.01, sampling=sampling)
    with pytest.raises(ValueError, match="completed"):
        driver.save_checkpoint(path)
    driver.step()
    driver.save_checkpoint(path)
    with np.load(path, allow_pickle=False) as data:
        state = dict(data)
    driver.step()
    before = model.parameters.copy()
    other = _model().make_tdvp_driver(dt=0.02, sampling=sampling)
    with pytest.raises(ValueError, match="settings"):
        other.load_checkpoint(path)
    other = _model().make_tdvp_driver(
        dt=0.01, sampling=SamplingConfig(n_samples=12, n_chains=4, seed=55)
    )
    with pytest.raises(ValueError, match="seed"):
        other.load_checkpoint(path)
    for key, invalid in (
        ("steps", 0),
        ("time", 0.2),
        ("endpoints", np.zeros_like(state["endpoints"])),
        ("parameters", np.full_like(before, np.nan)),
        ("previous_velocity", before[:-1]),
    ):
        np.savez(tmp_path / "bad.npz", **{**state, key: invalid})
        with pytest.raises(ValueError, match="checkpoint"):
            driver.load_checkpoint(tmp_path / "bad.npz")
        np.testing.assert_array_equal(before, model.parameters)
        assert driver.steps == 2

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        driver.save_checkpoint(path)
    driver.load_checkpoint(path)
    assert driver.steps == 1
    np.testing.assert_array_equal(model.parameters, state["parameters"])


def test_checkpoint_checks_symbolic_hamiltonian(tmp_path):
    def make(field):
        sampling = SamplingConfig(n_samples=24, n_chains=6, seed=4)
        state = MCState(_model().to_peps(), sampling=sampling)
        term = ProductTerm(field, (OperatorFactor((0, 1), "x"),))
        return VMC(OperatorSum((term,)), state, backend="analytic").make_tdvp_driver(dt=0.01)

    first = make(0.3)
    first.step()
    first.save_checkpoint(tmp_path / "stage.npz")
    second = make(0.3)
    second.load_checkpoint(tmp_path / "stage.npz")
    np.testing.assert_array_equal(first.setup.parameters, second.setup.parameters)
    with pytest.raises(ValueError, match="settings"):
        make(-0.3).load_checkpoint(tmp_path / "stage.npz")


def test_wall_example_resumes_into_new_folder_at_absolute_step(tmp_path, monkeypatch):
    example = run_path(str(Path(__file__).parents[1] / "examples" / "analytic_ising_wall.py"))
    # Exercise the CLI and output files without a wall-sized calculation.
    monkeypatch.setitem(example["run"].__globals__, "wall", lambda bond, **kw: _model().to_peps())

    def run(name, *opts):
        argv = [
            "wall",
            "--out",
            str(tmp_path / name),
            "--seeds",
            "42",
            "--bonds",
            "2",
            "--train",
            "8",
            "--reserve",
            "2",
            "--readout",
            "2",
            "--draws",
            "2",
            "--max-draws",
            "4",
            "--target-ess",
            "24",
            "--steps",
            "2",
            "--dt",
            "0.01",
            *opts,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        example["main"]()
        return tmp_path / name / "D2_s42"

    full = run("first", "--checkpoint-every", "1")
    snapshot = full / "step0001.npz"
    before = snapshot.read_bytes()
    resumed = run("second", "--resume", str(snapshot))
    assert snapshot.read_bytes() == before
    record = json.loads((resumed / "steps.jsonl").read_text())
    assert record["step"] == 2
    for stage in record["stages"]:
        assert stage["sampling_rounds"] == 2 and stage["draws_per_chain"] == 4
        assert "imbalance" in stage["mixing"]
    with np.load(full / "step0002.npz") as expected, np.load(resumed / "step0002.npz") as actual:
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_invalid_shift_does_not_hide_usable_candidate(monkeypatch):
    scipy = pytest.importorskip("scipy.linalg")
    model = _model()
    x = _strings(4)
    reference, reference_stats = model.fit(x, diag_shift=[0.01, 0.1], validation=x[:4])
    factor = scipy.cho_factor
    calls = []

    def reject_first(a):
        calls.append(1)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("singular")
        return factor(a)

    monkeypatch.setattr(scipy, "cho_factor", reject_first)
    v, stats = model.fit(x, diag_shift=[1e-12, 0.01, 0.1], validation=x[:4])
    assert stats["rejected_shifts"] == [{"shift": 1e-12, "reason": "factorization"}]
    assert stats["shift"] == reference_stats["shift"]
    np.testing.assert_allclose(v, reference)
    calls.clear()
    with pytest.raises(FloatingPointError, match="factorization"):
        model.fit(x, diag_shift=1e-12)


def test_shift_with_bad_solve_residual_is_excluded_before_selection(monkeypatch):
    scipy = pytest.importorskip("scipy.linalg")
    original = scipy.cho_solve
    calls = []

    def inaccurate_first(factor, rhs):
        calls.append(1)
        return np.zeros_like(rhs) if len(calls) == 1 else original(factor, rhs)

    monkeypatch.setattr(scipy, "cho_solve", inaccurate_first)
    driver = _model().make_tdvp_driver(
        dt=0.01,
        sampling=SamplingConfig(n_samples=32, n_chains=8, seed=62),
        validation_chains=2,
        diag_shift=[1e-5, 1e-3],
    )
    first, _ = driver.step()
    assert first["shift"] == 1e-3
    (rejected,) = first["rejected_shifts"]
    assert rejected["shift"] == 1e-5 and rejected["solve_residual"] == pytest.approx(1.0)


@pytest.mark.parametrize("guard", ["heldout", "energy"])
def test_stage_guards_preserve_last_completed_step(guard, monkeypatch):
    model = _model()
    d = model.make_tdvp_driver(
        dt=0.01,
        sampling=SamplingConfig(n_chains=8, n_samples=32, seed=51),
        heldout_chains=2,
        max_heldout_error=100,
        energy_window_per_site=(-100, 100),
    )
    d.step()
    saved = [x.copy() for x in (model.parameters, d.initial, d.previous_velocity)]
    solve = model._fit
    calls = []

    def spike(*args, **kwargs):
        v, stats = solve(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            stats["heldout_error" if guard == "heldout" else "energy"] = 1e5
        return v, stats

    monkeypatch.setattr(model, "_fit", spike)
    with pytest.raises(FloatingPointError, match="Stage 3"):
        d.step()
    assert d.steps == 1 and d.time == 0.01
    for actual, expected in zip(
        (model.parameters, d.initial, d.previous_velocity), saved, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


def test_truncated_sweep_preserves_fixed_cut_distribution():
    # Start independent walkers at the fixed-cut Born law. With chi=1 the
    # row conditionals alone are biased, so the global correction must fire.
    model = _model(chi=1, chunk_size=128)
    x = _strings(4)
    env = Boundary(model, model.parameters)
    p = abs(env.amplitudes(env.bits(x))) ** 2
    p /= p.sum()
    n = 8192
    start = x[np.random.default_rng(901).choice(16, n, p=p)]
    config = SamplingConfig(n_chains=n, n_samples=n, seed=51)
    out = model.sample(config, initial=start)
    ids = ((1 - out.configs[0]) // 2) @ [8, 4, 2, 1]
    empirical = np.bincount(ids, minlength=16) / n
    assert 0 < out.acceptance_rate < 0.99
    assert np.all(abs(empirical - p) < 6 * np.sqrt(p * (1 - p) / n) + 2 / n)


def test_midpoint_failure_does_not_publish_parameters_or_walkers(monkeypatch):
    model = _model()
    config = SamplingConfig(n_chains=8, n_samples=24, seed=62)
    d = model.make_tdvp_driver(dt=0.01, sampling=config, t0=1.0, heldout_chains=2)
    original = model.parameters.copy()
    solve = model._fit

    calls = []

    def fail(*args, **kwargs):
        calls.append(args[0])
        v, stats = solve(*args, **kwargs)
        if len(calls) == 2:
            stats["solve_residual"] = 1.0
        return v, stats

    monkeypatch.setattr(model, "_fit", fail)
    with pytest.raises(FloatingPointError, match="residual"):
        d.step()
    np.testing.assert_array_equal(model.parameters, original)
    assert d.time == 1.0 and d.steps == 0 and d.initial is None
    assert d.previous_velocity is None


def test_invalid_inputs_and_zero_rhs():
    m = AnalyticIsingVMC({(0, 0): np.ones((1, 1, 1, 1, 2))})
    x = _strings(1)
    v, report = m.fit(x)
    assert report["solve_residual"] == 0 and not v.any()
    for shift in [0, -1.0, np.nan, np.inf, []]:
        with pytest.raises(ValueError, match="diag_shift"):
            m.fit(x, diag_shift=shift)
    with pytest.raises(ValueError, match="validation"):
        m.fit(x, diag_shift=[0.01, 0.1])
    with pytest.raises(ValueError, match="validation"):
        m.fit(x, diag_shift=[0.01, 0.1], validation=x[:1])
    with pytest.raises(ValueError, match="weights"):
        m.fit(x, weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="prior_velocity"):
        m.fit(x, prior_velocity=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="spins"):
        m.evaluate([[0]])
    with pytest.raises(ValueError, match="chi"):
        _model(chi=0)
    with pytest.raises(ValueError, match="cutoff"):
        _model(cutoff=1.0e-4)
    with pytest.raises(ValueError, match="training"):
        m.make_tdvp_driver(dt=0.1, sampling=SamplingConfig(n_chains=2), heldout_chains=2)


def test_mixed_proposals_reduce_repeats_for_uniform_product_state():
    m = AnalyticIsingVMC({(0, 0): np.ones((1, 1, 1, 1, 2))})
    config = SamplingConfig(n_chains=64, n_samples=1024, chunk_size=64, seed=732)
    gibbs = m.sample(config, metropolis_mix=0.0)
    mixed = m.sample(config, metropolis_mix=0.5)
    assert abs(gibbs.diagnostics["move_rate"] - 0.5) < 0.05
    assert abs(mixed.diagnostics["move_rate"] - 0.75) < 0.05
    assert abs(mixed.configs.mean()) < 0.1


def test_failure_guards_for_controls():
    m = _model()
    config = SamplingConfig(n_chains=2, n_samples=4)
    for options in (
        dict(dt=-1.0),
        dict(dt=0.1, metropolis_mix=1.0),
        dict(dt=0.1, previous_velocity_weight=-1.0),
        dict(dt=0.1, energy_window_per_site=(1, 0)),
        dict(dt=0.1, max_heldout_error=1),
        dict(dt=0.1, heldout_chains=1, max_heldout_error=np.nan),
        dict(dt=np.nan),
    ):
        with pytest.raises(ValueError):
            m.make_tdvp_driver(sampling=config, **options)
    with pytest.raises(ValueError, match="initial"):
        m.sample(config, initial=np.ones((3, 4)))
    with pytest.raises(ValueError, match="device"):
        _model(device="gpu")
    with pytest.raises(ValueError, match="nonzero"):
        m.parameters[:] = 0
        m.sample(config)


@pytest.mark.slow
def test_four_spin_wall_through_time_six():
    """Separate timestep error from finite-sample error with exact Born weights."""
    example = run_path(str(Path(__file__).parents[1] / "examples" / "analytic_ising_wall.py"))
    tensors = example["wall"](4)
    small = {}
    for i, j in np.ndindex(2, 2):
        # Project exterior gate labels to the identity and undo their cosines.
        a = tensors[4 + i, 4 + j]
        small[i, j] = (
            a[: 4 if i else 1, : 1 if i else 4, : 4 if j else 1, : 1 if j else 4]
            / np.cos(0.05) ** 2
        )
    x = _strings(4)
    h = -np.diag((x[:, [0, 0, 1, 2]] * x[:, [1, 2, 3, 3]]).sum(1))
    for flip in (1, 2, 4, 8):
        h[np.arange(16), np.arange(16) ^ flip] = 1
    e, u = np.linalg.eigh(h)

    def dense(model):
        a, b, c, d = model.to_peps().values()
        psi = np.einsum(
            "abi,cbj,adk,cdl->ijkl", a[0, :, 0], b[0, :, :, 0], c[:, 0, 0], d[:, 0, :, 0]
        ).ravel()
        return psi / np.linalg.norm(psi)

    errors = []
    for dt in (0.05, 0.025):
        model = AnalyticIsingVMC(small, J=-1.0, h=-1.0)
        target = u @ (np.exp(-1j * 5.9 * e) * (u.conj().T @ dense(model)))
        for _ in range(round(5.9 / dt)):
            initial = model.parameters
            for fraction in (0.5, 1.0):
                v, _ = model.fit(x, weights=abs(dense(model)) ** 2, diag_shift=1.0e-9)
                model.parameters = initial + dt * fraction * v
        errors.append(1 - abs(np.vdot(target, dense(model))) ** 2)
    assert errors[1] < 1.5e-4
    assert 14 < errors[0] / errors[1] < 18


@pytest.mark.integration
@pytest.mark.parametrize(
    "adaptive", [None, AdaptiveSamplingConfig(max_draws_per_chain=6, target_ess=40)]
)
def test_cuda_matches_cpu_both_midpoint_stages(adaptive):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cpu, gpu = _model(), _model(device="cuda")
    kw = dict(
        dt=0.02,
        sampling=SamplingConfig(n_chains=12, n_samples=48, seed=6),
        adaptive=adaptive,
        previous_velocity_weight=0.9,
        diag_shift=[1.0e-4, 0.01],
        validation_chains=2,
        heldout_chains=2,
    )
    a, b = cpu.make_tdvp_driver(**kw), gpu.make_tdvp_driver(**kw)
    for one, two in zip(a.step(), b.step(), strict=True):
        assert one["shift"] == two["shift"]
        np.testing.assert_allclose(one["heldout_error"], two["heldout_error"], atol=1.0e-9)
    np.testing.assert_allclose(cpu.parameters, gpu.parameters, atol=1.0e-10)


@pytest.mark.integration
@pytest.mark.parametrize(
    "adaptive", [None, AdaptiveSamplingConfig(max_draws_per_chain=7, target_ess=24)]
)
def test_mpi_matches_serial(tmp_path, adaptive):
    mpi = pytest.importorskip("mpi4py.MPI")
    if mpi.COMM_WORLD.size == 1:
        pytest.skip("Launch under mpiexec with two or more ranks")
    serial, distributed = _model(), _model(comm=mpi.COMM_WORLD)
    sampling = SamplingConfig(n_chains=7, n_samples=35, seed=3)
    kw = dict(
        dt=0.01,
        sampling=sampling,
        adaptive=adaptive,
        validation_chains=1,
        heldout_chains=2,
        diag_shift=[0.001, 0.1],
        previous_velocity_weight=0.95,
    )
    a, b = serial.make_tdvp_driver(**kw), distributed.make_tdvp_driver(**kw)
    sa, sb = a.step(), b.step()
    for one, two in zip(sa, sb, strict=True):
        assert one["mixing"] == two["mixing"]
        assert one["sampling_rounds"] == two["sampling_rounds"] == (1 if adaptive is None else 2)
    np.testing.assert_array_equal(a.initial, b.initial)
    np.testing.assert_allclose(serial.parameters, distributed.parameters, atol=1.0e-10)
    path = tmp_path / "stage.npz"
    b.save_checkpoint(path)
    resumed = _model(comm=mpi.COMM_WORLD).make_tdvp_driver(**kw)
    resumed.load_checkpoint(path)
    b.step()
    resumed.step()
    np.testing.assert_array_equal(b.initial, resumed.initial)
    np.testing.assert_allclose(distributed.parameters, resumed.setup.parameters, atol=1e-12)
    with pytest.raises(RuntimeError, match="FileNotFoundError"):
        resumed.load_checkpoint(tmp_path / "absent.npz")
    x = _strings(4)[:1]
    np.testing.assert_allclose(distributed.fit(x)[0], serial.fit(x)[0])
    single = AnalyticIsingVMC({(0, 0): np.ones((1, 1, 1, 1, 2))}, comm=mpi.COMM_WORLD)
    np.testing.assert_allclose(single.fit(_strings(1))[0], 0.0)
    with pytest.raises(RuntimeError, match="nonzero amplitudes"):
        sparse = AnalyticIsingVMC(
            {(0, 0): np.array([1.0, 0.0]).reshape(1, 1, 1, 1, 2)}, comm=mpi.COMM_WORLD
        )
        sparse.sample(SamplingConfig(n_chains=2), initial=[[1], [-1]])
