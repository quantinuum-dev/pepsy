"""Short periodic TFIM pump–probe benchmark for sampled dense NetKet PEPS.

The sparse reference and full-vector PEPS measurements are bounded to 16
spins. The fitted handoff can be reused across timestep and sampling controls.
"""

import argparse
from functools import partial
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
import quimb.tensor as qtn
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp

from pepsy.vmc import (
    BornBridge,
    TDVPPhase,
    connected_two_time_correlation,
    prepare_transverse_peps_insertion,
    square_lattice_edges,
)


def exchange(t):
    """Exchange pulse with carrier frequency 0.8 and Gaussian width 5."""
    return 1. - .8 * np.cos(.8 * t) * np.exp(-t**2 / 50.)


def sparse_model(size):
    """Return periodic ZZ, sum X, and the normalized transverse probe."""
    n_sites = size**2
    rows = np.arange(2**n_sites, dtype=np.int32)
    bits = (rows[:, None] >> np.arange(n_sites - 1, -1, -1)) & 1
    spins = 1 - 2 * bits
    edges = square_lattice_edges(size, size, pbc=True)
    zz = diags(sum(spins[:, a] * spins[:, b] for a, b in edges), dtype=float).tocsr()
    x = csr_matrix((np.ones(n_sites * rows.size),
                    (np.tile(rows, n_sites), np.concatenate([rows ^ (1 << i) for i in range(n_sites)]))),
                   shape=zz.shape)
    return zz, x, x / (2 * np.sqrt(n_sites))


def orbit_basis(size):
    """Orthonormal columns for zero momentum and even spin-flip parity."""
    n_sites = size**2
    rows = np.arange(2**n_sites, dtype=np.int32)
    coordinates = list(product(range(size), repeat=2))
    shifts = np.arange(n_sites - 1, -1, -1)
    bits = (rows[:, None] >> shifts) & 1
    labels = rows.copy()
    for dx, dy in coordinates:
        translated = bits[:, [((i + dx) % size) * size + (j + dy) % size
                              for i, j in coordinates]] @ (1 << shifts)
        labels = np.minimum(labels, np.minimum(translated, rows.size - 1 - translated))
    _, sectors, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return csr_matrix((1. / np.sqrt(counts[sectors]), (rows, sectors)),
                      shape=(rows.size, counts.size))


def evolve(zz, x, vector, start, times, *, energy_shift=0.):
    """Return the sparse Schrödinger solution at requested times."""
    def rhs(t, y):
        return 1j * (exchange(t) * (zz @ y) + 1.2 * (x @ y) + energy_shift * y)

    solution = solve_ivp(rhs, (start, times[-1]), vector.astype(complex),
                         method="DOP853", t_eval=times, rtol=3e-13, atol=3e-15)
    if not solution.success:
        raise RuntimeError(solution.message)
    phases = np.exp(-1j * energy_shift * (np.asarray(times) - start))
    return solution.y.T * phases[:, None]


def sparse_handoff(zz, x, probe, size, t_probe):
    basis = orbit_basis(size)
    zz_sector, x_sector = basis.T @ zz @ basis, basis.T @ x @ basis
    pre_pump = -exchange(-25.) * zz_sector - 1.2 * x_sector
    energy, ground = eigsh(pre_pump, k=1, which="SA", tol=1e-13,
                          v0=np.ones(pre_pump.shape[0]))
    sector_state = evolve(zz_sector, x_sector, ground[:, 0], -25., [t_probe],
                          energy_shift=energy[0])[0]
    # Every computational-basis row has exactly one nonzero orbit coefficient.
    state = basis.data * sector_state[basis.indices]
    state /= np.linalg.norm(state)
    inserted = probe @ state
    inserted -= np.vdot(state, inserted) * state
    return state, inserted


def snake_seed(vector, size, bond, seed):
    """Embed a truncated MPS and seed the remaining square PEPS bonds."""
    order = [(i, j) for i in range(size)
             for j in (range(size) if i % 2 == 0 else range(size - 1, -1, -1))]
    snake = vector.reshape((2,) * len(order)).transpose([i * size + j for i, j in order])
    mps = qtn.MatrixProductState.from_dense(snake.ravel(), dims=2, max_bond=bond, cutoff=0.)
    peps = qtn.PEPS.rand(size, size, bond_dim=bond, dtype="complex128", seed=seed)
    for k, site in enumerate(order):
        tensor = peps[site]
        source = mps[k]
        axes = {peps.site_ind(*site): mps.site_ind(k)}
        for neighbor in (k - 1, k + 1):
            if 0 <= neighbor < len(order):
                axes[peps.bond(site, order[neighbor])] = mps.bond(k, neighbor)
        data = source.transpose(*(axes[ind] for ind in tensor.inds if ind in axes)).data
        sizes = iter(data.shape)
        block = tuple(slice(next(sizes)) if ind in axes else 0 for ind in tensor.inds)
        values = np.zeros_like(tensor.data)
        values[block] = data
        values += .01 * np.linalg.norm(data) * tensor.data / np.linalg.norm(tensor.data)
        tensor.modify(data=values)
    return peps


def fit_handoff(vector, size, bond, iterations, device, seed):
    """Fit a full square PEPS to one normalized sparse-reference branch."""
    import torch

    peps = snake_seed(vector, size, bond, seed)
    output = tuple(peps.site_inds)
    tree = peps.contraction_tree(optimize="greedy", output_inds=output)
    target = torch.as_tensor(vector, dtype=torch.complex128, device=device)
    params = [torch.nn.Parameter(torch.as_tensor(t.data, device=device).clone()) for t in peps]

    def amplitude():
        return tree.contract(params, backend="torch").reshape(-1)

    with torch.no_grad():
        start = amplitude()
        initial_infidelity = 1 - float(abs(torch.vdot(target, start) / start.norm())**2)
    optimizer = torch.optim.LBFGS(params, max_iter=iterations, history_size=20,
                                  tolerance_grad=1e-10, tolerance_change=1e-13,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        current = amplitude()
        loss = 1 - abs(torch.vdot(target, current) / current.norm())**2
        loss.backward()
        return loss

    if iterations:
        optimizer.step(closure)
    with torch.no_grad():
        current = amplitude()
        overlap = torch.vdot(target, current) / current.norm()
        params[0].mul_(overlap.conj() / (abs(overlap) * current.norm()))
    for tensor, param in zip(peps, params, strict=True):
        tensor.modify(data=param.detach().cpu().numpy().copy())
    return peps, initial_infidelity, 1 - float(abs(overlap)**2)


def emit(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def prepared_branches(args, background, inserted):
    """Load the saved handoff or fit the vectors needed for preparation."""
    from tfim_netket_tdvp import write_checkpoint

    settings = {"size": args.size, "bond": args.bond, "t_probe": args.t_probe}
    names = ("background",) if args.peps_insertion else ("background", "inserted")
    if args.handoff is not None and args.handoff.exists():
        with np.load(args.handoff, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            if metadata["settings"] != settings:
                raise ValueError("The handoff was prepared with different lattice, bond or probe time.")
            insertion = metadata.get("peps_insertion")
            if insertion is not None:
                names = ("background", "inserted")
                if "layouts" not in metadata:
                    raise ValueError("This native insertion handoff lacks tensor layouts. Regenerate it.")
            branches = []
            for name in names:
                if insertion is None:
                    if f"{name}_0_0" not in saved:
                        raise ValueError("This handoff contains only the background. Use --peps-insertion.")
                    arrays = [[saved[f"{name}_{i}_{j}"] for j in range(args.size)]
                              for i in range(args.size)]
                    peps = qtn.PEPS(arrays)
                else:
                    layout = metadata["layouts"][name]
                    tensors = [qtn.Tensor(saved[t["array"]], inds=t["inds"], tags=t["tags"])
                               for t in layout["tensors"]]
                    peps = qtn.PEPS.from_TN(qtn.TensorNetwork(tensors), **layout["peps"])
                peps.exponent = metadata.get("exponents", {}).get(name, 0.)
                branches.append(peps)
        emit("handoff_loaded", **{key: value for key, value in metadata.items() if key != "layouts"})
        return branches, insertion

    branches, reports, arrays = [], {}, {}
    targets = (background,) if args.peps_insertion else (background, inserted / np.linalg.norm(inserted))
    for number, (name, target) in enumerate(zip(names, targets, strict=True)):
        start = time.perf_counter()
        peps, initial, final = fit_handoff(target, args.size, args.bond, args.fit_iters,
                                            args.fit_device, args.fit_seed + number)
        branches.append(peps)
        reports[name] = {"initial_infidelity": initial, "fitted_infidelity": final}
        emit("handoff_fit", branch=name, seconds=time.perf_counter() - start, **reports[name])
        arrays.update({f"{name}_{i}_{j}": peps[i, j].data for i, j in peps.sites})
    if args.handoff is not None:
        args.handoff.parent.mkdir(parents=True, exist_ok=True)
        arrays["metadata"] = np.asarray(json.dumps({
            "settings": settings, "fit": reports,
            "fit_options": {"iterations": args.fit_iters, "seed": args.fit_seed, "device": args.fit_device},
        }))
        write_checkpoint(args.handoff, arrays)
    return branches, None


def save_native_handoff(path, peps, settings, insertion):
    """Store the phase-aligned branch and its insertion norm for reuse."""
    from tfim_netket_tdvp import write_checkpoint

    arrays, exponents, layouts = {}, {}, {}
    for name, state in zip(("background", "inserted"), peps, strict=True):
        tensors = []
        for index, tensor in enumerate(state):
            key = f"{name}_{index}"
            arrays[key] = np.asarray(tensor.data)
            tensors.append(dict(array=key, inds=list(tensor.inds), tags=list(tensor.tags)))
        peps_layout = {key: getattr(state, key) for key in (
            "Lx", "Ly", "site_tag_id", "x_tag_id", "y_tag_id", "site_ind_id",
        )}
        layouts[name] = dict(tensors=tensors, peps=peps_layout)
        exponents[name] = float(state.exponent)
    arrays["metadata"] = np.asarray(json.dumps({
        "settings": settings, "peps_insertion": insertion, "exponents": exponents, "layouts": layouts,
    }))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(path, arrays)


def sample_indices(configurations, n_sites):
    """Map NetKet ±1 configurations to the row-major physical basis."""
    rows = np.asarray(configurations)
    return ((1 - rows) // 2).astype(np.int64) @ (1 << np.arange(n_sites - 1, -1, -1))


def log_pairs(a_logs, b_logs, configurations):
    return np.column_stack((a_logs(configurations), b_logs(configurations)))


def transverse_probe_logs(log_amplitudes, configurations):
    """Evaluate the spin-flip probe directly on sampled configurations."""
    n_sites = configurations.shape[1]
    flips = 1 - 2 * np.eye(n_sites, dtype=configurations.dtype)
    logs = np.stack([log_amplitudes(configurations * flip) for flip in flips])
    magnitude, sign = logsumexp(logs.real, b=np.exp(1j * logs.imag), axis=0, return_sign=True)
    return magnitude - np.log(2 * np.sqrt(n_sites)) + 1j * np.angle(sign)


def sampled_bridge_correlation(reference, branch, insertion_norm):
    a_rows, a_logs, a_phase = reference
    b_rows, b_logs, b_phase = branch
    first, second = (log_pairs(a_logs, b_logs, rows) for rows in (a_rows, b_rows))
    bridge = BornBridge(first, second)
    mean = np.exp(transverse_probe_logs(a_logs, a_rows) - first[:, 0]).mean().real
    transition = bridge.matrix_element(*(transverse_probe_logs(b_logs, rows) for rows in (a_rows, b_rows)))
    return insertion_norm * a_phase.conjugate() * b_phase * (transition - mean * bridge.overlap)


def sampled_branch(peps, zz, x, args, name, seed):
    """Evolve one PEPS and diagnose the stage batches without extra stage draws."""
    import jax
    import netket as nk
    from pepsy.vmc import build_ising_vmc
    from tfim_netket_tdvp import normalized_peps_vector

    jax.config.update("jax_enable_x64", True)
    exact = args.contraction == "exact"
    n_sites = args.size**2
    time_calls, stage_batches = [], []
    setup = build_ising_vmc(
        peps, Lx=args.size, Ly=args.size, pbc=True, h=1.2, J=-exchange(args.t_probe),
        contraction=args.contraction, chi=None if exact else args.chi, cutoff=0.,
        parameter_mode="complex" if exact else "real-imag",
        n_samples=args.samples, n_chains=args.chains, n_discard_per_chain=args.discard,
        chunk_size=args.chunk_size, use_sr=False, seed=args.seed, sampler_seed=seed,
    )

    def hamiltonian(t):
        return nk.operator.IsingJax(setup.hilbert, setup.graph, h=1.2, J=-exchange(float(t)), dtype=float)

    def generator(t):
        state = setup.vstate
        time_calls.append(float(t))
        indices = sample_indices(state.samples, n_sites)
        stage_batches.append({"time": time_calls[-1], "rows": indices.size,
                              "unique": np.unique(indices).size,
                              "acceptance": float(state.sampler_state.acceptance)})
        return hamiltonian(t)

    def energy(vector, t):
        return float(np.vdot(vector, -exchange(t) * (zz @ vector) - 1.2 * (x @ vector)).real)

    def make_readout(sampler_seed):
        sampler = setup.sampler
        if args.measure_sweep_size is not None:
            sampler = sampler.replace(sweep_size=args.measure_sweep_size)
        return nk.vqs.MCState(
            sampler, setup.model, variables=setup.vstate.variables, n_samples=args.measure_samples,
            n_discard_per_chain=args.discard, chunk_size=args.chunk_size,
            seed=args.seed, sampler_seed=sampler_seed,
        )

    dynamics = setup.make_tdvp_driver(
        dt=args.dt, t0=args.t_probe, hamiltonian=generator, holomorphic=exact,
        integrator="midpoint", solver_space=args.solver_space,
        jacobian_storage=args.jacobian_storage, gauge_projection=args.gauge_projection,
        linear_solver=args.solver, diag_shift=args.diag_shift,
        solver_max_relative_residual=args.solve_tolerance,
    )
    previous, _ = normalized_peps_vector(setup.to_peps())
    phase = TDVPPhase(args.t_probe, energy(previous, args.t_probe))
    emit("branch_ready", branch=name, seed=seed, backend=jax.default_backend(), coordinates=sum(
        leaf.size for leaf in jax.tree.leaves(setup.vstate.parameters)))
    bridge_readout = None
    if args.sampled_bridge:
        readout = make_readout(seed + 10000)
        apply = jax.jit(setup.model.apply)

        def log_amplitudes(variables, rows):
            return np.concatenate([np.asarray(apply(variables, rows[i:i + args.chunk_size]))
                                   for i in range(0, len(rows), args.chunk_size)])

        chain_samples = np.asarray(readout.sample())
        old_rows = chain_samples.reshape(-1, n_sites)
        old_logs = partial(log_amplitudes, readout.variables)
        sampled_phase = TDVPPhase(args.t_probe, np.real(readout.expect(hamiltonian(args.t_probe)).mean))
    times, vectors = [], [previous]
    for index in range(args.steps):
        start = time.perf_counter()
        actual_time = dynamics.step()
        vector, _ = normalized_peps_vector(setup.to_peps())
        overlap = np.vdot(previous, vector)
        phase.advance(actual_time, overlap, energy(vector, actual_time))
        times.append(actual_time)
        vectors.append(phase.factor * vector)
        previous = vector
        sampled = {}
        if args.sampled_bridge:
            readout.variables = setup.vstate.variables
            chain_samples = np.asarray(readout.sample())
            rows = chain_samples.reshape(-1, n_sites)
            logs = partial(log_amplitudes, readout.variables)
            bridge = BornBridge(*(log_pairs(old_logs, logs, batch) for batch in (old_rows, rows)))
            sampled_energy = np.real(readout.expect(hamiltonian(actual_time)).mean)
            sampled_phase.advance(actual_time, bridge.overlap, sampled_energy)
            old_rows, old_logs = rows, logs
            sampled = {"sampled_phase_error": float(np.angle(sampled_phase.factor / phase.factor))}
            bridge_readout = (rows, logs, sampled_phase.factor)
        emit("step", branch=name, time=actual_time, seconds=time.perf_counter() - start,
             consecutive_overlap=abs(overlap), dynamical_phase=phase.dynamical_phase,
             stages=stage_batches[2 * index:2 * index + 2], **sampled)

    expected = args.t_probe + args.dt * np.arange(2 * args.steps) / 2
    np.testing.assert_allclose(time_calls, expected, atol=2e-13, rtol=0.)
    val_start = time.perf_counter()
    if not args.sampled_bridge:
        readout = make_readout(seed)
        readout.sampler_state = setup.vstate.sampler_state
        chain_samples = readout.sample()
    measured_indices = sample_indices(chain_samples, n_sites)
    emit("measurement_samples", branch=name, rows=measured_indices.size,
         unique=np.unique(measured_indices).size, seconds=time.perf_counter() - val_start,
         born_mass=float(np.sum(abs(previous[np.unique(measured_indices)])**2)),
         acceptance=float(readout.sampler_state.acceptance), sweep_size=readout.sampler.sweep_size)
    return np.asarray(times), vectors, measured_indices, bridge_readout


def encode(value):
    return [float(np.real(value)), float(np.imag(value))]


def final_readout(a, b, probe, norm, reference_samples, branch_samples, measured):
    """Estimate the correlation, a smaller readout, and chain uncertainty."""
    def estimate(ref, branch):
        return connected_two_time_correlation(a, b, probe, insertion_norm=norm,
                                              reference_samples=ref, branch_samples=branch)

    sampled = estimate(reference_samples, branch_samples)
    values = {"tvmc_sampled": encode(sampled), "measurement_error": abs(sampled - measured)}
    n_chains, chain_length = reference_samples.shape
    if n_chains > 1:
        rows = np.arange(n_chains)
        omitted = np.asarray([estimate(reference_samples[rows != i], branch_samples[rows != i])
                              for i in rows])
        scale = np.sqrt((n_chains - 1) / n_chains)
        values["chain_jackknife_standard_error"] = [
            scale * np.linalg.norm(part - part.mean()) for part in (omitted.real, omitted.imag)
        ]
    prefix = 4096 // n_chains
    if 0 < prefix < chain_length:
        subset = estimate(reference_samples[:, :prefix], branch_samples[:, :prefix])
        values["prefix_readout"] = {"samples_per_branch": n_chains * prefix,
                                    "tvmc_sampled": encode(subset),
                                    "measurement_error": abs(subset - measured)}
    return sampled, values


def compare_correlations(zz, x, probe, background, inserted, peps, args, *, insertion_norm=None):
    exact_norm = np.linalg.norm(inserted)
    norm = exact_norm if insertion_norm is None else insertion_norm
    times, reference_vectors, reference_samples, reference_bridge = sampled_branch(
        peps[0], zz, x, args, "background", args.seed)
    branch_times, branch_vectors, branch_samples, branch_bridge = sampled_branch(
        peps[1], zz, x, args, "inserted", args.seed + 1)
    np.testing.assert_allclose(times, branch_times, atol=1e-13, rtol=0.)
    exact_a = evolve(zz, x, background, args.t_probe, times)
    exact_b = evolve(zz, x, inserted / exact_norm, args.t_probe, times)
    fitted_a = evolve(zz, x, reference_vectors[0], args.t_probe, times)
    fitted_b = evolve(zz, x, branch_vectors[0], args.t_probe, times)
    if insertion_norm is None:
        uncompressed_b = [None] * len(times)
    else:
        start = reference_vectors[0]
        inserted_from_peps = probe @ start
        inserted_from_peps -= np.vdot(start, inserted_from_peps) * start
        norm_from_peps = np.linalg.norm(inserted_from_peps)
        uncompressed_b = evolve(zz, x, inserted_from_peps / norm_from_peps, args.t_probe, times)
    for a, b, ea, eb, fa, fb, ub, t in zip(reference_vectors[1:], branch_vectors[1:], exact_a,
                                          exact_b, fitted_a, fitted_b, uncompressed_b, times, strict=True):
        physical = connected_two_time_correlation(ea, eb, probe, insertion_norm=exact_norm)
        fitted = connected_two_time_correlation(fa, fb, probe, insertion_norm=norm)
        measured = connected_two_time_correlation(a, b, probe, insertion_norm=norm)
        values = dict(time=float(t), sparse_reference=encode(physical), sparse_from_fit=encode(fitted),
                      tvmc_full_vector=encode(measured), preparation_error=abs(fitted - physical),
                      propagation_error=abs(measured - fitted), total_error=abs(measured - physical),
                      background_propagation_infidelity=1 - abs(np.vdot(fa, a))**2,
                      inserted_propagation_infidelity=1 - abs(np.vdot(fb, b))**2)
        if ub is not None:
            uncompressed = connected_two_time_correlation(fa, ub, probe, insertion_norm=norm_from_peps)
            values.update(sparse_from_uncompressed_insertion=encode(uncompressed),
                          insertion_compression_error=abs(fitted - uncompressed),
                          background_preparation_error=abs(uncompressed - physical))
        if t == times[-1]:
            sampled, readout = final_readout(a, b, probe, norm, reference_samples, branch_samples, measured)
            values.update(readout, sampled_total_error=abs(sampled - physical))
            if reference_bridge is not None:
                bridge = sampled_bridge_correlation(reference_bridge, branch_bridge, norm)
                values.update(tvmc_sampled_bridge=encode(bridge), bridge_readout_error=abs(bridge - measured),
                              bridge_total_error=abs(bridge - physical))
        emit("correlation", **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(2, 4), default=4)
    parser.add_argument("--bond", type=int, default=3)
    parser.add_argument("--t-probe", type=float, default=-.90)
    parser.add_argument("--fit-iters", type=int, default=120)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fit-seed", type=int, default=43)
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--peps-insertion", action="store_true",
                        help="Fit the connected insertion directly from the background PEPS.")
    parser.add_argument("--insertion-fit-steps", type=int, default=400)
    parser.add_argument("--save-insertion", type=Path,
                        help="Save both PEPS and the native insertion norm as a reusable handoff.")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--dt", type=float, default=.02)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--measure-samples", type=int, default=4096)
    parser.add_argument("--sampled-bridge", action="store_true",
                        help="Compare sampled phase and probe estimates using only sampled amplitudes.")
    parser.add_argument("--measure-sweep-size", type=int)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--discard", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--contraction", choices=("exact", "boundary"), default="exact")
    parser.add_argument("--chi", type=int, default=9)
    parser.add_argument("--solver", choices=("cholesky", "cg"), default="cholesky")
    parser.add_argument("--solver-space", choices=("parameter", "sample"), default="parameter")
    parser.add_argument("--jacobian-storage", choices=("dense", "physical_slice"), default="dense")
    parser.add_argument("--gauge-projection", action="store_true")
    parser.add_argument("--diag-shift", type=float, default=1e-5)
    parser.add_argument("--solve-tolerance", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=45)
    args = parser.parse_args()
    if (args.bond < 1 or min(args.fit_iters, args.insertion_fit_steps) < 0 or not np.isfinite(args.t_probe)
            or not -25 < args.t_probe or not np.isfinite(args.dt) or args.dt <= 0 or args.steps < 1):
        parser.error("Use a positive bond, timestep and step count, nonnegative iterations and t-probe > -25.")
    if (min(args.samples, args.measure_samples, args.chains, args.chunk_size, args.chi) < 1
            or args.samples % args.chains or args.measure_samples % args.chains or args.discard < 0):
        parser.error("Use positive sample controls and sample counts that divide into chains.")
    if args.measure_sweep_size is not None and args.measure_sweep_size < 1:
        parser.error("measure-sweep-size must be positive.")
    if args.save_insertion is not None and (not args.peps_insertion or args.save_insertion.exists()
            or (args.handoff is not None and args.save_insertion.resolve() == args.handoff.resolve())):
        parser.error("Use --save-insertion with --peps-insertion and a new, separate path.")
    zz, x, probe = sparse_model(args.size)
    background, inserted = sparse_handoff(zz, x, probe, args.size, args.t_probe)
    emit("reference_ready", t_probe=args.t_probe, insertion_norm=float(np.linalg.norm(inserted)))
    peps, insertion = prepared_branches(args, background, inserted)
    if args.peps_insertion and insertion is None:
        import jax
        from pepsy.backends import backend_jax

        jax.config.update("jax_enable_x64", True)
        device = jax.devices("gpu" if args.fit_device == "cuda" else "cpu")[0]
        peps[0].apply_to_arrays(backend_jax(device=device))
        with jax.default_device(device):
            fit = prepare_transverse_peps_insertion(peps[0], bond_dim=args.bond,
                                                    fit_steps=args.insertion_fit_steps)
        peps.append(fit.state)
        insertion = dict(mean=fit.mean, insertion_norm=fit.insertion_norm,
                         infidelity=fit.infidelity, background_overlap=encode(fit.background_overlap))
        emit("peps_insertion", **insertion)
    if args.save_insertion is not None:
        settings = {"size": args.size, "bond": args.bond, "t_probe": args.t_probe}
        save_native_handoff(args.save_insertion, peps, settings, insertion)
    if not args.prepare_only:
        emit("sampling_config", size=args.size, bond=args.bond, dt=args.dt, steps=args.steps,
             samples=args.samples, measure_samples=args.measure_samples, chains=args.chains,
             measure_sweep_size=args.measure_sweep_size,
             discard=args.discard, chunk_size=args.chunk_size, seed=args.seed,
             contraction=args.contraction, chi=args.chi if args.contraction == "boundary" else None,
             solver=args.solver, solver_space=args.solver_space, jacobian_storage=args.jacobian_storage,
             gauge_projection=args.gauge_projection, sampled_bridge=args.sampled_bridge,
             diag_shift=args.diag_shift, solve_tolerance=args.solve_tolerance)
        norm = None if insertion is None else insertion["insertion_norm"]
        compare_correlations(zz, x, probe, background, inserted, peps, args, insertion_norm=norm)


if __name__ == "__main__":
    main()
