"""Analytical Ising PEPS tVMC with optional MPI sampling and CUDA fitting."""

from collections.abc import Mapping
from dataclasses import replace
from time import perf_counter

import numpy as np

from . import _analytic_checkpoint
from ._analytic_boundary import Boundary
from ._analytic_fit import parallel, solve
from ._analytic_regularization import validate_regularization
from ._analytic_sampling import chain_statistics, sample_chains, validate_controls
from .api import (
    OperatorSum,
    ProductTerm,
    SamplingConfig,
    VMCBackendCapabilityError,
    VMCMeasurement,
    _resolve_contraction_config,
)


def _neighbors(site):
    i, j = site
    return (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)


def _unpack(peps):
    """Use index names, since Quimb may store each site's axes differently."""
    sites = set(peps.sites)
    tensors = {}
    orders = {}
    for site in sites:
        tensor = peps[site]
        physical = peps.site_ind(site)
        bonds = [peps.bond(site, nb) if nb in sites else None for nb in _neighbors(site)]
        order = tuple(b for b in bonds if b is not None) + (physical,)
        if set(order) != set(tensor.inds) or len(order) != len(tensor.inds):
            raise ValueError("Expected an open nearest-neighbor dense PEPS")
        shape = tuple(1 if b is None else tensor.ind_size(b) for b in bonds)
        tensors[site] = tensor.transpose(*order).data.reshape(*shape, -1)
        orders[site] = order
    return tensors, orders


def _spins(x, n_sites):
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or x.shape[1] != n_sites or not np.all((x == 1) | (x == -1)):
        raise ValueError("Expected nonempty (samples, sites) spins with values +/-1")
    return x.astype(np.int8)


def _shifts(value, validation):
    a = np.atleast_1d(np.asarray(value, float))
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("diag_shift must contain finite positive values")
    if len(a) > 1 and validation < 2:
        raise ValueError("Multiple shifts require at least two separate validation draws")
    return a.tolist()


class AnalyticIsingVMC:
    """Dense spin-1/2 PEPS for H = J sum ZZ - h sum X, with row-major spins.

    Supply a NumPy Quimb PEPS or a coordinate mapping of tensors ordered
    (row-, row+, column-, column+, physical), with unit exterior legs.
    Missing sites are holes. All calculations use complex128. Pass an
    mpi4py communicator on every rank for distributed CPU contractions.
    """

    def __init__(
        self,
        peps,
        *,
        J=1.0,
        h=1.0,
        chi=None,
        cutoff=0.0,
        device="cpu",
        comm=None,
        cache_size=512,
        chunk_size=16,
    ):
        self.template = None
        if isinstance(peps, Mapping):
            arrays = peps
        else:
            self.template = getattr(peps, "tn", peps).copy()
            arrays, self.orders = _unpack(self.template)
        if not arrays or any(
            not isinstance(s, tuple)
            or len(s) != 2
            or any(not isinstance(i, (int, np.integer)) or i < 0 for i in s)
            for s in arrays
        ):
            raise ValueError("Expected nonnegative (row, column) site coordinates")
        self.sites = tuple(sorted(arrays))
        self.n_sites = len(self.sites)
        self.shape = tuple(int(max(axis)) + 1 for axis in zip(*self.sites))
        self.present = np.ravel_multi_index(tuple(zip(*self.sites)), self.shape)
        self.shapes = [None] * int(np.prod(self.shape))
        self.sizes = {}
        columns = {s: k for k, s in enumerate(self.sites)}
        edges = []
        parts = []
        for k, site in zip(self.present, self.sites, strict=True):
            a = arrays[site]
            if not isinstance(a, np.ndarray) or a.ndim != 5 or a.shape[-1] != 2 or not a.size:
                raise ValueError(
                    "Expected dense NumPy tensors with four virtual legs and two spins"
                )
            for axis, nb in enumerate(_neighbors(site)):
                if nb in arrays:
                    if axis in (1, 3):
                        edges.append((columns[site], columns[nb]))
                    elif a.shape[axis] != arrays[nb].shape[axis ^ 1]:
                        raise ValueError("Mismatched virtual bond dimensions")
                elif a.shape[axis] != 1:
                    raise ValueError("Exterior and hole legs must have dimension one")
            self.shapes[k] = a.shape
            self.sizes[k] = a.size // 2
            parts.append(a.reshape(-1))
        self.parameters = np.concatenate(parts).astype(complex)
        self.n_params = len(self.parameters)
        self.edges = np.asarray(edges, dtype=int).reshape(-1, 2)
        self.J, self.h = float(J), float(h)
        if not np.isfinite(self.parameters).all() or not np.isfinite([self.J, self.h]).all():
            raise ValueError("Expected finite tensors and couplings")
        if chi is not None and (type(chi) is not int or chi < 1):
            raise ValueError("chi must be a positive integer or None")
        if not 0 <= cutoff < 1 or (chi is None and cutoff):
            raise ValueError("cutoff must be in [0, 1) and requires a finite chi")
        if (
            type(cache_size) is not int
            or cache_size < 0
            or type(chunk_size) is not int
            or chunk_size < 1
        ):
            raise ValueError("Expected nonnegative cache_size and positive chunk_size")
        if not isinstance(device, str) or (
            device not in ("cpu", "cuda")
            and not (device.startswith("cuda:") and device[5:].isdigit())
        ):
            raise ValueError("device must be cpu, cuda or cuda:N")
        self.chi, self.cutoff = chi, cutoff
        self.device, self.comm = device, comm
        self.cache_size, self.chunk_size = cache_size, chunk_size
        self.rank, self.size = (0, 1) if comm is None else (comm.rank, comm.size)

    def to_peps(self):
        """Rebuild a private copy in the original Quimb axis order or mapping layout."""
        result = {} if self.template is None else self.template.copy()
        start = 0
        for site, k in zip(self.sites, self.present, strict=True):
            stop = start + 2 * self.sizes[k]
            a = self.parameters[start:stop].copy().reshape(self.shapes[k])
            if self.template is None:
                result[site] = a
            else:
                t = result[site]
                order = self.orders[site]
                shape = tuple(t.ind_size(i) for i in order)
                t.modify(data=a.reshape(shape).transpose(*(order.index(i) for i in t.inds)))
            start = stop
        return result

    def evaluate(self, spins):
        """Local flip ratios and full complex log derivatives for fixed spin strings."""
        x = _spins(spins, self.n_sites)
        with Boundary(self, self.parameters) as env:
            r, occupied = self._evaluate(env, x)
        g = np.zeros((len(x), self.n_params), complex)
        bit = np.repeat(x < 0, list(self.sizes.values()), axis=1)
        g[:, ::2] = occupied * ~bit
        g[:, 1::2] = occupied * bit
        return r, g

    def _evaluate(self, env, x):
        r = np.empty((len(x), self.n_sites), complex)
        g = np.empty((len(x), self.n_params // 2), complex)
        if env.retained:
            # Each unique string is assigned to a rank that sampled it.
            # Release other copies before redistributing parameter blocks.
            for i, config in enumerate(x):
                r[i], g[i] = env.retained.pop(config.tobytes())
            env.retained.clear()
            env.stats["retained_rows"] = len(x)
            return r, g
        for i in range(0, len(x), self.chunk_size):
            part = slice(i, i + self.chunk_size)
            r[part], g[part] = env.evaluate(x[part])
        return r, g

    def _sample(
        self,
        env,
        sampling,
        initial,
        mix,
        stage,
        *,
        train_chains=None,
        adaptive=None,
        imbalance_signs=None,
    ):
        if not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig")
        n = sampling.n_chains
        signs = validate_controls(
            adaptive, sampling, train_chains or n, imbalance_signs, self.n_sites
        )
        if initial is not None:
            initial = _spins(initial, self.n_sites)
            if len(initial) != n:
                raise ValueError("initial must contain one spin string per chain")
        if not 0 <= mix < 1:
            raise ValueError("metropolis_mix must be in [0, 1)")
        if sampling.proposal is not None:
            raise ValueError("Use metropolis_mix to configure the row proposal")
        seed = sampling.sampler_seed if sampling.sampler_seed is not None else sampling.seed
        if seed is None:
            seed = np.random.SeedSequence().entropy
            if self.comm is not None:
                seed = self.comm.bcast(seed, root=0)

        return sample_chains(
            self, env, sampling, initial, mix, stage, seed, train_chains, adaptive, signs
        )

    def sample(
        self, sampling, *, initial=None, metropolis_mix=0.5, adaptive=None, imbalance_signs=None
    ):
        """Sample independent chains, optionally extending them to meet mixing targets."""
        with Boundary(self, self.parameters) as env:
            return self._sample(
                env,
                sampling,
                initial,
                metropolis_mix,
                0,
                adaptive=adaptive,
                imbalance_signs=imbalance_signs,
            )

    def _energy(self, x, ratios):
        a, b = self.edges.T
        return self.J * (x[:, a] * x[:, b]).sum(1) - self.h * ratios.sum(1)

    def measure_samples(self, samples):
        """Compute local energies and a real-energy standard error over chain means."""
        return self._measure(samples, {})

    def _measure(self, samples, observables):
        if samples.weights is not None or samples.proposal_log_probs is not None:
            raise ValueError("measure_samples requires unweighted chain samples")
        shape = samples.configs.shape
        if len(shape) != 3:
            raise ValueError("Expected (draw, chain, site) samples")
        flat = _spins(samples.configs.reshape(-1, shape[-1]), self.n_sites)
        x, inv = np.unique(flat, axis=0, return_inverse=True)
        local = np.array_split(x, self.size)[self.rank]

        def measure():
            with Boundary(self, self.parameters) as env:
                energies = np.empty((len(local), 1 + len(observables)), complex)
                for i in range(0, len(local), self.chunk_size):
                    chunk = local[i : i + self.chunk_size]
                    ratios, _ = env.evaluate(chunk, derivatives=False)
                    batch = energies[i : i + len(chunk)]
                    batch[:, 0] = self._energy(chunk, ratios)
                    for j, evaluate in enumerate(observables.values(), 1):
                        batch[:, j] = evaluate(chunk, ratios)
                return energies

        energies = parallel(self.comm, measure)
        if self.comm is not None:
            energies = np.concatenate(self.comm.allgather(energies))
        values = energies[inv, 0].reshape(shape[:2])
        stats = chain_statistics(values.real)
        return VMCMeasurement(
            energy_mean=values.mean(),
            energy_variance=values.var(),
            energy_stderr=stats["stderr"],
            effective_sample_size=stats["ess"],
            diagnostics={"energy": stats},
            local_values=values,
            observables={name: energies[inv, j].mean() for j, name in enumerate(observables, 1)},
        )

    def _fit(
        self,
        env,
        train,
        validation,
        heldout,
        shifts,
        weights,
        owners=None,
        prior=None,
        train_chains=None,
        tolerance=None,
        parameters=None,
        regularization=None,
        validation_chains=0,
        step_size=None,
    ):
        start = perf_counter()
        all_spins = np.vstack((train, validation, heldout))
        x, first, inv = np.unique(all_spins, axis=0, return_inverse=True, return_index=True)
        inv = inv.ravel()
        if owners is None:
            shards = np.array_split(np.arange(len(x)), self.size)
        else:
            # Assign repeated strings to the first chain's rank. Its cached
            # prefixes and suffixes can be reused at this parameter stage.
            shards = [np.flatnonzero(owners[first] == r) for r in range(self.size)]
            order = np.concatenate(shards)
            x = x[order]
            inv = np.argsort(order)[inv]
        counts = np.bincount(inv[: len(train)], weights=weights, minlength=len(x))
        val, test = np.split(inv[len(train) :], [len(validation)])
        start_row = sum(map(len, shards[: self.rank]))
        local = x[start_row : start_row + len(shards[self.rank])]
        rows = parallel(self.comm, lambda: self._evaluate(env, local))
        stats = env.stats.copy()
        stats["cache_hits"] = env.boundary.cache_info().hits
        stats["cache_misses"] = env.boundary.cache_info().misses
        stats.setdefault("retained_rows", 0)
        if self.comm is not None:
            reports = self.comm.allgather(stats)
            stats = {k: (max if k.startswith("max") else sum)(r[k] for r in reports) for k in stats}

        def fit(energy, occupied):
            elapsed = perf_counter() - start + env.retention_seconds
            v, report = solve(
                self,
                x,
                occupied,
                energy,
                counts,
                val,
                test,
                shifts,
                prior,
                tolerance,
                parameters=parameters,
                policy=regularization,
                validation_chains=validation_chains,
                step_size=step_size,
            )
            if train_chains is not None:
                # Restore draw order and multiplicity after the shared contraction.
                values = energy[inv[: len(train)]].reshape(-1, train_chains)
                energy_stats = chain_statistics(values.real / self.n_sites)
                report.update(
                    energy_stderr_per_site=energy_stats["stderr"],
                    energy_ess=energy_stats["ess"],
                    energy_split_rhat=energy_stats["split_rhat"],
                    training_samples=len(train),
                )
            report.update(
                stats, contraction_seconds=elapsed, energy=complex(counts @ energy / counts.sum())
            )
            return v, report

        energies = self._energy(local, rows[0])
        if self.size == 1:
            return fit(energies, rows[1])
        energy = np.concatenate(self.comm.allgather(energies))
        if self.device == "cpu":
            return fit(energy, rows[1])
        # Send just occupied slices to the single GPU. Avoid pickling the
        # full derivative matrix or importing Torch on every CPU worker.
        width = self.n_params // 2
        occupied = parallel(
            self.comm, lambda: np.empty((len(x), width), complex) if self.rank == 0 else None
        )
        receive = (occupied, [len(shard) * width for shard in shards]) if self.rank == 0 else None
        self.comm.Gatherv(rows[1], receive, root=0)
        return parallel(self.comm, lambda: fit(energy, occupied), root=True)

    def fit(
        self,
        spins,
        *,
        diag_shift=1.0e-4,
        validation=None,
        heldout=None,
        weights=None,
        prior_velocity=None,
        regularization=None,
        step_size=None,
    ):
        """Fit a velocity without updating the PEPS. Optional weights apply to training only."""
        train = _spins(spins, self.n_sites)
        empty = train[:0]
        validation_chains = 0
        if validation is not None and np.ndim(validation) == 3:
            validation = np.asarray(validation)
            validation_chains = validation.shape[1]
            validation = validation.reshape(-1, validation.shape[-1])
        val = empty if validation is None else _spins(validation, self.n_sites)
        shifts = _shifts(diag_shift, len(val))
        validate_regularization(regularization, shifts, validation_chains, step_size)
        test = empty if heldout is None else _spins(heldout, self.n_sites)
        if prior_velocity is not None:
            prior_velocity = np.asarray(prior_velocity, complex)
            if (
                prior_velocity.shape != self.parameters.shape
                or not np.isfinite(prior_velocity).all()
            ):
                raise ValueError("prior_velocity must match the finite packed parameters")
        if weights is not None:
            weights = np.asarray(weights, float)
            if (
                weights.shape != (len(train),)
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
                or not 0 < weights.sum() < np.inf
            ):
                raise ValueError("Expected nonnegative finite weights with positive sum")
        with Boundary(self, self.parameters) as env:
            return self._fit(
                env,
                train,
                val,
                test,
                shifts,
                weights,
                prior=prior_velocity,
                parameters=self.parameters,
                regularization=regularization,
                validation_chains=validation_chains,
                step_size=step_size,
            )

    def make_tdvp_driver(self, *, dt, sampling, **options):
        """Build an AnalyticTDVPDriver sharing this setup's parameters."""
        return AnalyticTDVPDriver(self, dt=dt, sampling=sampling, **options)


def _compile_spin_terms(operator, sites):
    """Lower real Pauli X, Z and ZZ terms into existing single-flip estimators."""

    def real(value):
        scalar = complex(value)
        if scalar.imag or not np.isfinite(scalar):
            raise ValueError("Expected finite real Pauli coefficients")
        return scalar.real

    if not isinstance(operator, OperatorSum):
        raise TypeError("The analytic backend requires a symbolic OperatorSum")
    columns = {s: i for i, s in enumerate(sites)}
    x_field = np.zeros(len(sites))
    z_field = np.zeros(len(sites))
    bonds = []
    coupling = []
    for term in operator:
        if not isinstance(term, ProductTerm) or any(
            f.spin is not None or f.dagger is not None for f in term.factors
        ):
            raise VMCBackendCapabilityError("Expected Pauli X, Z or ZZ ProductTerm entries")
        if any(s not in columns for s in term.support):
            raise ValueError("Use PEPS coordinates in the analytic OperatorSum")
        names = tuple(f.name.lower() for f in term.factors)
        idx = tuple(columns[s] for s in term.support)
        coefficient = real(term.coefficient)
        if names == ("x",):
            x_field[idx[0]] += coefficient
        elif names == ("z",):
            z_field[idx[0]] += coefficient
        elif names == ("z", "z"):
            bonds.append(idx)
            coupling.append(coefficient)
        else:
            raise VMCBackendCapabilityError("Only Pauli X, Z and ZZ products are supported")
    constant = real(operator.constant)
    a, b = np.asarray(bonds, dtype=int).reshape(-1, 2).T
    zz = np.asarray(coupling)

    def evaluate(spins, ratios):
        return constant + ratios @ x_field + spins @ z_field + (spins[:, a] * spins[:, b]) @ zz

    return evaluate


class _AnalyticSetup(AnalyticIsingVMC):
    """Portable VMC adapter. Hamiltonian and readouts share the same flip ratios."""

    def __init__(self, problem, *, fermion, contraction, sampling, chi=None, cutoff=None, **opts):
        if fermion is not None or problem.symmetry is not None:
            raise VMCBackendCapabilityError("Analytic tVMC requires dense spins without symmetry")
        method, chi, cutoff, options = _resolve_contraction_config(contraction, chi, cutoff)
        if options or method not in (None, "boundary", "exact"):
            raise VMCBackendCapabilityError(
                "Expected exact or boundary contraction without options"
            )
        if (method == "exact" and chi is not None) or (method == "boundary" and chi is None):
            raise ValueError("Specify chi only for a boundary contraction")
        if "J" in opts or "h" in opts:
            raise ValueError("Specify the Hamiltonian through the supplied OperatorSum")
        super().__init__(problem.peps, chi=chi, cutoff=0.0 if cutoff is None else cutoff, **opts)
        if problem.site_order not in (None, self.sites):
            raise VMCBackendCapabilityError("Analytic tVMC uses row-major site order")
        self._hamiltonian = _compile_spin_terms(problem.hamiltonian, self.sites)
        self._symbolic_operator = problem.hamiltonian
        self.sampling = sampling
        self.observables = problem.observables

    def _energy(self, x, ratios):
        return self._hamiltonian(x, ratios)

    @property
    def native(self):
        return self

    def sample(self, sampling=None, **options):
        return super().sample(self.sampling if sampling is None else sampling, **options)

    def make_tdvp_driver(self, *, dt, sampling=None, **options):
        return super().make_tdvp_driver(
            dt=dt, sampling=self.sampling if sampling is None else sampling, **options
        )

    def measure(self, observables=None, *, sampling=None, samples=None, **options):
        if options:
            raise VMCBackendCapabilityError("Analytic measurement requires unweighted chains")
        if sampling is not None and samples is not None:
            raise ValueError("Choose sampling or supplied samples")
        operators = self.observables if observables is None else observables
        compiled = {name: _compile_spin_terms(op, self.sites) for name, op in operators.items()}
        return self._measure(self.sample(sampling) if samples is None else samples, compiled)

    def optimize(self, **kwargs):
        raise VMCBackendCapabilityError("Analytic tVMC supports real-time evolution only")

    def check_mc_convergence(self, **kwargs):
        raise VMCBackendCapabilityError("Use independent chain measurements with analytic tVMC")


class AnalyticTDVPDriver:
    """Advance two independently resampled stages and publish only a complete step."""

    def __init__(
        self,
        setup,
        *,
        dt,
        sampling,
        t0=0.0,
        initial=None,
        diag_shift=1.0e-4,
        validation_chains=0,
        heldout_chains=0,
        metropolis_mix=0.5,
        solver_max_relative_residual=1.0e-6,
        previous_velocity_weight=0.0,
        max_heldout_error=None,
        energy_window_per_site=None,
        adaptive=None,
        imbalance_signs=None,
        regularization=None,
    ):
        validation, heldout = validation_chains, heldout_chains
        tolerance = solver_max_relative_residual
        if not np.isfinite([dt, t0, tolerance]).all() or dt <= 0 or tolerance <= 0:
            raise ValueError("Expected finite time, positive dt and positive residual tolerance")
        if not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig")
        if any(type(n) is not int or n < 0 for n in (validation, heldout)) or (
            validation + heldout >= sampling.n_chains
        ):
            raise ValueError(
                "Reserve nonnegative chain counts and keep at least one training chain"
            )
        self.shifts = _shifts(diag_shift, validation * sampling.n_samples_per_chain)
        validate_regularization(regularization, self.shifts, validation, dt)
        self.regularization = regularization
        if not 0 <= metropolis_mix < 1:
            raise ValueError("metropolis_mix must be in [0, 1)")
        if not 0 <= previous_velocity_weight <= 1:
            raise ValueError("previous_velocity_weight must be in [0, 1]")
        if max_heldout_error is not None and (
            not np.isfinite(max_heldout_error)
            or max_heldout_error <= 0
            or heldout * sampling.n_samples_per_chain < 2
        ):
            raise ValueError("max_heldout_error requires a positive limit and two held-out draws")
        if energy_window_per_site is not None:
            window = np.asarray(energy_window_per_site, float)
            if window.shape != (2,) or not np.isfinite(window).all() or window[0] >= window[1]:
                raise ValueError("energy_window_per_site requires finite increasing bounds")
            energy_window_per_site = tuple(window)
        self.max_heldout_error = max_heldout_error
        self.energy_window_per_site = energy_window_per_site
        self.previous_velocity_weight = previous_velocity_weight
        self.previous_velocity = None
        self.setup, self.sampling, self.initial = setup, sampling, initial
        self.dt, self.t0, self.time, self.steps = float(dt), float(t0), float(t0), 0
        self.mix, self.tolerance = metropolis_mix, tolerance
        self.split = [sampling.n_chains - validation - heldout, sampling.n_chains - heldout]
        self.adaptive = adaptive
        self.imbalance_signs = validate_controls(
            adaptive, sampling, self.split[0], imbalance_signs, setup.n_sites
        )
        seed = sampling.sampler_seed if sampling.sampler_seed is not None else sampling.seed
        if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("Expected a nonnegative integer sampler seed")
        self._explicit_seed = seed is not None
        self._stream_seed = (
            int(seed)
            if self._explicit_seed
            else parallel(setup.comm, lambda: np.random.SeedSequence().entropy, root=True)
        )

    def save_checkpoint(self, path):
        """Collectively save an atomic NPZ snapshot after a completed step."""
        parallel(self.setup.comm, lambda: _analytic_checkpoint.save(self, path), root=True)

    def load_checkpoint(self, path):
        """Collectively restore into a compatible driver after validating the snapshot."""
        state = parallel(self.setup.comm, lambda: _analytic_checkpoint.load(self, path), root=True)
        self.steps, self.time, self._stream_seed, p, self.previous_velocity, self.initial = state
        self.setup.parameters = p

    def _stage(self, p, initial, index, previous):
        t = perf_counter()
        with Boundary(self.setup, p) as env:
            sampling = replace(self.sampling, sampler_seed=self._stream_seed)
            batch = self.setup._sample(
                env,
                sampling,
                initial,
                self.mix,
                index,
                train_chains=self.split[0],
                adaptive=self.adaptive,
                imbalance_signs=self.imbalance_signs,
            )
            sampling_seconds = perf_counter() - t - env.retention_seconds
            groups = [
                x.reshape(-1, self.setup.n_sites)
                for x in np.split(batch.configs, self.split, axis=1)
            ]
            owners = None
            if self.setup.size > 1:
                chain_ids = np.array_split(np.arange(self.sampling.n_chains), self.setup.size)
                ranks = np.repeat(np.arange(self.setup.size), list(map(len, chain_ids)))
                owners = np.concatenate(
                    [np.tile(r, len(batch.configs)) for r in np.split(ranks, self.split)]
                )
            prior = None
            if previous is not None and self.previous_velocity_weight:
                prior = previous * self.previous_velocity_weight
            v, report = self.setup._fit(
                env,
                *groups,
                self.shifts,
                None,
                owners,
                prior,
                self.split[0],
                self.tolerance,
                p,
                self.regularization,
                self.split[1] - self.split[0],
                self.dt if index % 2 else self.dt / 2,
            )
            if not report["solve_residual"] <= self.tolerance:
                raise FloatingPointError("TDVP solver residual exceeds tolerance")
            if (
                self.max_heldout_error is not None
                and not report["heldout_error"] <= self.max_heldout_error
            ):
                raise FloatingPointError(
                    f"Stage {index} held-out error {report['heldout_error']} exceeds {self.max_heldout_error}"
                )
            if self.energy_window_per_site is not None:
                lo, hi = self.energy_window_per_site
                energy = report["energy"].real / self.setup.n_sites
                if not lo <= energy <= hi:
                    raise FloatingPointError(
                        f"Stage {index} energy per site {energy} outside [{lo}, {hi}]"
                    )
            report.update(
                batch.diagnostics,
                acceptance_rate=batch.acceptance_rate,
                sampling_seconds=sampling_seconds,
                seconds=perf_counter() - t,
            )
            report["mean_spins"] = groups[0].mean(axis=0)
            a, b = self.setup.edges.T
            report["mean_zz"] = float((groups[0][:, a] * groups[0][:, b]).sum(1).mean())
            return v, report, batch.configs[-1].copy()

    def step(self):
        """Return the initial and midpoint diagnostics, preserving the old state on failure."""
        p = self.setup.parameters
        v, first, endpoints = self._stage(p, self.initial, 2 * self.steps, self.previous_velocity)
        v, second, endpoints = self._stage(p + 0.5 * self.dt * v, endpoints, 2 * self.steps + 1, v)
        result = p + self.dt * v
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite midpoint update")
        self.setup.parameters = result
        self.previous_velocity = v
        self.initial = endpoints
        self.time += self.dt
        self.steps += 1
        return first, second
