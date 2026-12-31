"""Fermi-Hubbard coherent regions following Bermejo and Cerezo, arXiv:2612.29058."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from numbers import Real

import numpy as np

from pepsy._internal.validation import normalize_integer, normalize_integer_tuple
from pepsy.backends import backend_infer
from pepsy.operators import ClusterLattice

from ._fermion_bath import parent_weights
from ._fermion_circuit import hopping_layers, native_gates, parameters
from ._fermion_packed import evolve_packed, packed_bytes, validate_packing
from ._fermion_sector import (
    density_readout,
    evolve_region,
    exchange_spins,
    restrict_circuit,
    sector_shape,
    validate_execution,
)
from ._fermion_spin_bath import density_cover, spin_bath_covariances
from ._model import _mapped_groups, _mapped_lattice
from ._regions import _region_positions, weighted_regions
from ._schedule import _read_steps


@dataclass(frozen=True)
class FermionicCoreResult:
    """Mode moments in site order, with up and down interleaved at each site."""

    sites: tuple
    occupations: np.ndarray
    joint_occupations: np.ndarray
    info: dict

    @property
    def covariance(self):
        """Connected occupations, including the exact Bernoulli diagonal."""
        return self.joint_occupations - np.outer(self.occupations, self.occupations)

    @property
    def spin_density(self):
        """Sitewise up minus down density, with no factor of one half."""
        return self.occupations[::2] - self.occupations[1::2]

    @property
    def double_occupancy(self):
        """Probability of simultaneous up and down occupation at each site."""
        return self.joint_occupations[::2, 1::2].diagonal()

    @property
    def holon_density(self):
        """Expectation of the empty-site projector."""
        return 1 - self.occupations[::2] - self.occupations[1::2] + self.double_occupancy

    @property
    def spin_correlations(self):
        """Joint spin densities including the on-site second moment."""
        difference = self.joint_occupations[::2] - self.joint_occupations[1::2]
        return difference[:, ::2] - difference[:, 1::2]

    @property
    def connected_spin_correlations(self):
        """Connected up-minus-down correlations, with on-site spin variances."""
        spin = self.spin_density
        return self.spin_correlations - np.outer(spin, spin)

    def compare(self, other: "FermionicCoreResult") -> dict[str, float]:
        """Compare two readouts in the same physical site order.

        max_error covers occupations, joint occupations, covariance, spin
        density and spin correlations. pair_rmse counts each distinct
        mode pair once, including the two spins on the same site.
        The caller chooses the circuit, time and reference accuracy.
        """
        if not isinstance(other, FermionicCoreResult):
            raise TypeError("Compare against another FermionicCoreResult.")
        if self.sites != other.sites:
            raise ValueError("Comparison requires the same sites in the same order.")
        # Parent and whole-chain results can otherwise silently broadcast.
        size = 2 * len(self.sites)
        for row in (self, other):
            if (
                not size
                or row.occupations.shape != (size,)
                or row.joint_occupations.shape != (size, size)
            ):
                raise ValueError("Expected two spin modes per site and a square joint matrix.")
        delta = self.joint_occupations - other.joint_occupations
        pairs = delta[np.triu_indices(size, k=1)]
        # np.max propagates a NaN in any channel. A Python max can ignore
        # a later NaN and accidentally pass a convergence check.
        peak = np.max(
            [
                np.max(np.abs(self.occupations - other.occupations)),
                np.max(np.abs(delta)),
                np.max(np.abs(self.covariance - other.covariance)),
                np.max(np.abs(self.spin_density - other.spin_density)),
                np.max(np.abs(self.spin_correlations - other.spin_correlations)),
            ]
        )
        rms = np.sqrt(np.mean(pairs**2))
        if not np.isfinite(peak) or not np.isfinite(rms):
            raise FloatingPointError("Nonfinite fermionic moment difference.")
        return {"max_error": float(peak), "pair_rmse": float(rms)}

    def diagnostics(self):
        """Check pair probabilities and covariance constraints without repairing them.

        Particle numbers and variances refer to the returned sites, in up,
        down order. A parent can exchange particles with its bath. The
        minimum covariance eigenvalue costs a dense eigendecomposition.
        """
        n = self.occupations
        joint = self.joint_occupations
        # Include all four outcomes (11, 10, 01, 00) for every mode pair.
        minimum = min(
            joint.min(),
            (n[:, None] - joint).min(),
            (n[None, :] - joint).min(),
            (1 - n[:, None] - n[None, :] + joint).min(),
        )
        covariance = self.covariance
        return {
            "particle_numbers": tuple(n[s::2].sum() for s in (0, 1)),
            "number_variances": tuple(covariance[s::2, s::2].sum() for s in (0, 1)),
            "min_pair_probability": float(minimum),
            "min_covariance_eigenvalue": float(np.linalg.eigvalsh(covariance)[0]),
        }

    def overlap_diagnostics(self):
        """Attribute the minimum covariance eigenvalue of a raw overlap estimate.

        The signed regional sum and Bernoulli diagonal contributions use
        the unit eigenvector min_covariance_direction in mode order. They
        sum to the reported eigenvalue. The split assumes normalized regional
        states and is sensitive to norm drift. The sign is arbitrary and a
        degenerate minimum can give different splits for different eigenvectors.

        covariance_rmse_lower_bound uses *all* covariance entries, including
        the diagonal. It bounds the error from below for any state with both
        spin populations fixed. joint_pair_rmse_lower_bound covers only
        distinct joint occupations for the same two spin counts. It is
        None if the counts cannot be recovered to within 1e-8.
        These dense checks cannot certify accuracy.
        """
        from ._fermion_covariance import overlap_diagnostics

        if self.info.get("estimator") != "overlap":
            raise ValueError("Diagnostics require a raw overlap readout.")
        return overlap_diagnostics(self.occupations, self.joint_occupations)

    def project_covariance(self, *, tol=1e-11, max_iterations=10000, preserve_doublons=False):
        """Return a separate constrained estimate for overlap or spin-bath moments.

        Keep valid means, enforce the Bernoulli diagonal, all pair bounds,
        positive semidefiniteness and fixed spin totals to tolerance. The
        constraints are necessary for a physical state but not sufficient.
        Set preserve_doublons=True to also hold each on-site joint occupation
        fixed. Incompatible constraints can prevent convergence. Fixed parents
        exchange particles with their exterior and are excluded.
        """
        from ._fermion_covariance import project_moments

        estimator = self.info.get("estimator")
        if estimator not in ("overlap", "spin-bath", "density-overlap", "density-spin-bath"):
            raise ValueError("Projection requires a full overlap readout or spin bath.")
        n, joint, changes = project_moments(
            self.occupations,
            self.joint_occupations,
            tol=tol,
            max_iterations=max_iterations,
            preserve_doublons=preserve_doublons,
        )
        info = dict(self.info, estimator=f"projected-{estimator}", projection=changes)
        return FermionicCoreResult(self.sites, n, joint, info)


def _occupation_pairs(initial, sites):
    if isinstance(initial, Mapping):
        if set(initial) != set(sites):
            raise ValueError("Occupation keys must match lattice.sites.")
        _region_positions(sites, {s: i for i, s in enumerate(sites)}, initial, "initial_state")
        initial = tuple(initial[i] for i in sites)
    pairs = tuple(
        normalize_integer_tuple(pair, name="occupation", allow_scalar=False) for pair in initial
    )
    if len(pairs) != len(sites) or any(len(pair) != 2 or not set(pair) <= {0, 1} for pair in pairs):
        raise ValueError("Provide one binary (n_up, n_down) pair per site.")
    return pairs


def _duration(dt, steps):
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt):
        raise ValueError("dt must be a finite real time increment.")
    steps = normalize_integer(steps, name="steps")
    if steps < 0:
        raise ValueError("steps must be nonnegative.")
    return float(dt), steps


class _HubbardCircuit:
    """Share the physical input and gate order across the two representations."""

    def __init__(self, initial_state, *, t, U, lattice, mapper, peierls_angle, formula):
        self._lattice, self._coordinates = _mapped_lattice(lattice, mapper, initial_state)
        self._initial = _occupation_pairs(initial_state, self.lattice.sites)
        self._formula = formula
        self._layers = hopping_layers(self.lattice, formula, t, peierls_angle)
        self._interaction = parameters(self.lattice, U, "U")
        self.info = {}

    @property
    def backend(self):
        """State representation, including Symmray for a grouped MPS."""
        return self.backend_info()["backend"]

    @property
    def array_backend(self):
        """Array library holding the sector ket or native charge blocks."""
        info = self.backend_info()
        return info.get("array_backend", info["backend"])

    @property
    def backend_dtype(self):
        """Complex arithmetic precision of the state."""
        return self.backend_info()["dtype"]

    @property
    def backend_device(self):
        """Device holding the state during evolution."""
        return self.backend_info()["device"]

    @property
    def lattice(self):
        """Physical sites in resolved readout order and original directed bonds."""
        return self._lattice

    @property
    def formula(self):
        """Logical gate ordering, shared with hubbard_gates."""
        return self._formula

    def _require_open_chain(self, method):
        sites = self.lattice.sites
        edges = {frozenset(e) for e in self.lattice.edges}
        if edges != {frozenset(e) for e in zip(sites, sites[1:])}:
            raise ValueError(f"{method} requires an open chain in site order.")

    def hubbard_gates(self, dt, *, steps=1, fermion=None, format="mps"):
        """Export the full circuit as native Symmray gates for MPS or PEPS.

        The default spinful Fermion uses U1U1. Pass the same Fermion used
        to construct the tensor network to select another Abelian symmetry
        or backend. Request all mirrored steps together to preserve order.
        """
        dt, steps = _duration(dt, steps)
        return native_gates(self, dt, steps, fermion, format)

    def run(
        self, dt, *, steps=1, return_info=False
    ) -> FermionicCoreResult | tuple[FermionicCoreResult, dict]:
        """Run a fresh digitized circuit and return its final occupation moments."""
        result = next(iter(self.run_trajectory(dt, steps=steps).values()))
        return (result, result.info) if return_info else result


class FermionicCoreSimulator(_HubbardCircuit):
    """Evolve overlapping Fermi-Hubbard regions in fixed spin-number sectors.

    Give one integer (n_up, n_down) pair per site in resolved lattice order
    or a mapping keyed by site. The default lattice is an open chain. Both
    spins are retained on every site. core_size counts sites. regions may
    supply a custom cover instead of maximal intervals or rectangles.

    t and peierls_angle are real scalars or arrays in edge order. The
    coefficient of c_i^dagger c_j is -t exp(i peierls_angle). U is a real
    scalar or a vector in resolved site order. Mappings and callables use
    physical edge or site labels as for Fermion. formula='symmetric' applies
    half hops in edge order, full interactions, then reversed half hops.
    'square' uses the open square swap-network order and 'mirrored' uses
    the alternating, spin-dependent chain schedule. 'first-order' applies
    full hops in edge order followed by the on-site interactions.

    Each run starts from the product state. Regions are propagated one at
    a time using NumPy on CPU (default) or CuPy on CUDA. Native storage
    defaults to complex128 and can use complex64. Scaled-fp16 and int12
    store real and imaginary parts with a shared float32 scale per block
    of 32 or 256 amplitudes, using complex64 arithmetic. Repack after each
    gate by default. With repack="spin", use larger work strips to round
    up to three times per step in a commuting spin order. Occupation moments are
    returned as NumPy float64 arrays. max_sector_size bounds the
    number of amplitudes in any one ket, excluding auxiliary storage.
    Native fermionic tensor-network gates are available via hubbard_gates.
    """

    def __init__(
        self,
        initial_state,
        *,
        core_size: int,
        t,
        U,
        lattice: ClusterLattice | None = None,
        mapper=None,
        regions=None,
        peierls_angle=0.0,
        formula="symmetric",
        max_sector_size=2**22,
        device="cpu",
        dtype="auto",
        storage="native",
        block_size=None,
        repack="gate",
    ):
        super().__init__(
            initial_state,
            t=t,
            U=U,
            lattice=lattice,
            mapper=mapper,
            peierls_angle=peierls_angle,
            formula=formula,
        )
        self._storage = storage
        if repack not in ("gate", "spin") or (storage == "native" and repack != "gate"):
            raise ValueError("repack must be 'gate' or, for packed storage, 'spin'.")
        self._repack = repack
        if storage == "native":
            if block_size is not None:
                raise ValueError("block_size requires scaled-fp16 or int12 storage.")
            self._block_size = None
        else:
            self._block_size = (
                256 if block_size is None else normalize_integer(block_size, name="block_size")
            )
            validate_packing(storage, self._block_size)
        if isinstance(dtype, str) and dtype == "auto":
            dtype = "complex128" if storage == "native" else "complex64"
        self._device, self._dtype = validate_execution(device, dtype)
        if storage != "native" and self._dtype != "complex64":
            raise ValueError("Packed storage requires complex64 arithmetic.")
        lattice = self.lattice
        self._core_size = normalize_integer(core_size, name="core_size")
        if not 1 <= self.core_size <= len(lattice.sites):
            raise ValueError("core_size must be between one and the number of sites.")
        self._cap = normalize_integer(max_sector_size, name="max_sector_size")
        if self._cap < 1:
            raise ValueError("max_sector_size must be positive.")
        regions = _mapped_groups(regions, lattice, self._coordinates, "Region")
        # Occupation states factorize and density covariances vanish across
        # disconnected components, even for disconnected intersections.
        self._weights = weighted_regions(
            lattice, self.core_size, regions, split_components=True, conditional=False
        )
        self._shapes = self._sector_shapes(self._weights)

    def _sector_shapes(self, regions):
        shapes = {
            region: sector_shape(tuple(self._initial[i] for i in region)) for region in regions
        }
        largest = max(map(prod, shapes.values()))
        if largest > self._cap:
            raise ValueError(
                f"Largest spin sector needs {largest} amplitudes, "
                f"exceeding max_sector_size={self._cap}."
            )
        return shapes

    @property
    def core_size(self):
        """Maximum sites per overlap region or parent before bath additions."""
        return self._core_size

    @property
    def region_weights(self):
        """Inclusion-exclusion counts keyed by physical sites."""
        return {tuple(self.lattice.sites[i] for i in r): w for r, w in self._weights.items()}

    @property
    def sector_shapes(self):
        """Numbers of up and down determinants by physical region."""
        return {tuple(self.lattice.sites[i] for i in r): s for r, s in self._shapes.items()}

    def _ket_bytes(self, shapes):
        if self._storage == "native":
            return np.dtype(self._dtype).itemsize * max(map(prod, shapes.values()))
        largest = 0
        for sites, shape in shapes.items():
            # The first singly occupied site sets the canonical row species.
            # Exchanging equal occupations leaves the determinant counts equal.
            initial = tuple(self._initial[i] for i in sites)
            if initial > tuple(pair[::-1] for pair in initial):
                shape = shape[::-1]
            largest = max(largest, packed_bytes(shape, self._storage, self._block_size))
        return largest

    @property
    def statevector_bytes(self):
        """Largest ket including scales, excluding scratch space and observables."""
        return self._ket_bytes(self._shapes)

    def backend_info(self):
        """Effective backend of the sector state."""
        if self._device == "cpu":
            info = backend_infer(np.empty(0, dtype=self._dtype))
        else:
            info = dict(backend="cupy", device=self._device, dtype=self._dtype)
        if self._storage != "native":
            info.update(storage=self._storage, block_size=self._block_size, repack=self._repack)
        return info

    def _evolve(self, circuit, reads, *, densities_only=False):
        mirrored = self.formula == "mirrored"
        if self._storage == "native":
            yield from evolve_region(
                circuit,
                reads,
                mirrored,
                device=self._device,
                dtype=self._dtype,
                readout=density_readout if densities_only else None,
            )
            return
        # Row blocking breaks transposition symmetry at finite precision.
        # Pick one spin orientation independent of the cover and traversal
        # order, including for standalone fixed-parent calculations.
        other = exchange_spins(circuit)
        swap = other < circuit
        args = (other if swap else circuit, reads, mirrored)
        opts = dict(storage=self._storage, block_size=self._block_size, repack=self._repack)
        if self._device == "cpu":
            evolution = evolve_packed(*args, **opts)
        else:
            from ._fermion_packed_cuda import evolve_cuda

            evolution = evolve_cuda(*args, device=self._device, **opts)
        for step, (n, joint) in evolution:
            if swap:
                order = np.arange(n.size) ^ 1
                n, joint = n[order], joint[np.ix_(order, order)]
            yield step, (n, joint)

    def _circuit(self, dt):
        layers = [
            [(i, j, (dt * a, dt * b), phi) for i, j, (a, b), phi in layer] for layer in self._layers
        ]
        return layers, dt * self._interaction

    def run_mps_bath(self, dt, *, chi, start=None, steps=1, read_steps=None):
        """Evolve a coherent interval between two entangled exterior blocks.

        Experimental three-block MPS control for an open chain. The center
        has core_size sites starting at position start (default centered).
        Apply each complete step in the full number sector, then compress
        the two exterior bonds to chi, retaining numerical ties. This uses
        full-sector workspace, subject to max_sector_size. There is no
        overlap reconstruction. Only native complex128 is supported.
        """
        from ._fermion_schmidt import SchmidtBath

        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        chi = normalize_integer(chi, name="chi")
        sites = self.lattice.sites
        outside = len(sites) - self.core_size
        start = outside // 2 if start is None else normalize_integer(start, name="start")
        widths = (start, outside - start)
        if chi < 1 or min(widths) < 0 or not outside:
            raise ValueError("Use positive chi and a valid core start with a nonempty exterior.")
        if self._storage != "native" or self._dtype != "complex128":
            raise ValueError("Schmidt baths require native complex128.")
        self._require_open_chain("Schmidt bath evolution")
        # The exterior Gram matrix can dwarf the sector for asymmetric
        # cuts. Restrict this control to the smaller half on either side.
        if 2 * max(widths) > len(sites):
            raise ValueError("Each exterior block may span at most half the chain.")
        shapes = self._sector_shapes([tuple(range(len(sites)))])
        bath = SchmidtBath(widths, chi)
        series = evolve_region(
            (self._initial, *self._circuit(dt)),
            reads,
            self.formula == "mirrored",
            device=self._device,
            dtype=self._dtype,
            after_step=bath,
        )
        rows = {}
        for step, (n, joint) in series:
            info = dict(
                estimator="schmidt-bath",
                step=step,
                time=step * dt,
                formula=self.formula,
                core_size=self.core_size,
                start=start,
                chi=chi,
                bath_widths=widths,
                history=tuple(bath.history),
                sector_bytes=self._ket_bytes(shapes),
                **self.backend_info(),
            )
            rows[step] = FermionicCoreResult(sites, n, joint, info)
        return rows

    def run_parent(
        self, dt, parent, *, steps=1, bath_order=0, max_regions=10000, return_info=False
    ) -> FermionicCoreResult | tuple[FermionicCoreResult, dict]:
        """Measure one parent with the direct observable expansion of Eqs. 8-11.

        Include up to bath_order sites beyond the supplied parent. Bound the
        number of candidate regions by max_regions and each propagated ket
        by max_sector_size. Full order collapses to one exact calculation.
        The output follows lattice order restricted to the parent sites.
        """
        dt, steps = _duration(dt, steps)
        order = normalize_integer(bath_order, name="bath_order")
        sites = self.lattice.sites
        index = {site: i for i, site in enumerate(sites)}
        (group,) = _mapped_groups((parent,), self.lattice, self._coordinates, "parent")
        support = _region_positions(sites, index, group, "parent")
        if not 1 <= len(support) <= self.core_size:
            raise ValueError("parent must include between one and core_size distinct sites.")
        weights = parent_weights(self.lattice, support, order, max_regions)
        shapes = self._sector_shapes(weights)
        layers, interaction = self._circuit(dt)
        n = 2 * len(support)
        occupation, joint = np.zeros(n), np.zeros((n, n))
        for region, weight in weights.items():
            modes = [2 * k + s for k, i in enumerate(region) if i in support for s in (0, 1)]
            circuit = restrict_circuit(self._initial, region, layers, interaction)
            _, (mean, pairs) = next(self._evolve(circuit, (steps,)))
            occupation += weight * mean[modes]
            joint += weight * pairs[np.ix_(modes, modes)]
        np.fill_diagonal(joint, occupation)
        info = dict(
            estimator="fixed-parent",
            step=steps,
            time=steps * dt,
            formula=self.formula,
            bath_order=order,
            regions=len(weights),
            statevector_bytes=self._ket_bytes(shapes),
            **self.backend_info(),
        )
        result = FermionicCoreResult(
            tuple(sites[i] for i in sorted(support)), occupation, joint, info
        )
        self.info = info.copy()
        return (result, info) if return_info else result

    def run_spin_bath(
        self, dt, *, bath_sites=1, density_width=None, steps=1, read_steps=None
    ) -> dict[int, FermionicCoreResult]:
        """Estimate open-chain connected moments with a mobile spin bath.

        Average the ordinary overlap and all extensions through bath_sites.
        For each extension, either spin can hop throughout the wider interval.
        Its partner moves only inside the core and supplies its chain-average
        filling outside. By default keep the overlap means. A larger
        density_width replaces them after bath averaging, preserving the
        bath doublons and off-site covariances. The raw result can violate
        number sum rules and pair bounds.

        Experimental. Requires native storage and the complete interval cover.
        The sector cap applies to each extended ket before any evolution.
        """
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        base, covariances, densities, details = spin_bath_covariances(
            self, dt, reads, bath_sites, density_width
        )
        results = {}
        for step, row in base.items():
            mean = row.occupations
            joint = covariances[step]
            joint += np.outer(mean, mean)
            np.fill_diagonal(joint, mean)
            info = dict(row.info, **details)
            info["distinct_circuits"] += details["distinct_bath_circuits"]
            results[step] = FermionicCoreResult(row.sites, mean, joint, info)
        return self._finish_trajectory(results, densities)

    def run_trajectory(
        self, dt, *, steps=1, read_steps=None, density_width=None
    ) -> dict[int, FermionicCoreResult]:
        """Read requested depths, including zero if given. Default to the final step.

        On a complete open chain, optionally use a wider interval cover for
        the one-body densities only. Keep on-site double occupancies and
        off-site covariances from the original core. The wider spin sectors
        must fit max_sector_size. Raw moments can violate probability bounds.
        """
        dt, steps = _duration(dt, steps)
        reads = _read_steps(read_steps, steps)
        results, densities = self._overlap(dt, reads, density_width)
        return self._finish_trajectory(results, densities)

    def _finish_trajectory(self, results, densities):
        if densities is not None:
            for step, row in results.items():
                mean = densities[step]
                joint = row.covariance + np.outer(mean, mean)
                np.fill_diagonal(joint, mean)
                # n_up n_down is a separately estimated observable. Replacing
                # its disconnected term would silently change the doublon.
                up = np.arange(0, len(mean), 2)
                joint[up, up + 1] = joint[up + 1, up] = row.double_occupancy
                info = dict(
                    row.info,
                    estimator="density-" + row.info["estimator"],
                    density_max_change=float(np.max(np.abs(mean - row.occupations))),
                )
                results[step] = FermionicCoreResult(row.sites, mean, joint, info)
        self.info = results[next(reversed(results))].info.copy()
        return results

    def _overlap(self, dt, reads, density_width):
        """Share identical circuits across the pair and one-body covers."""
        weights = {}
        details = {}
        ket_bytes = self.statevector_bytes
        if density_width is not None:
            weights = density_cover(self, density_width)
            shapes = self._sector_shapes(weights)
            ket_bytes = max(ket_bytes, self._ket_bytes(shapes))
            details.update(density_width=int(density_width), density_regions=len(weights))
        n = 2 * len(self.lattice.sites)
        moments = {s: (np.zeros(n), np.zeros((n, n))) for s in reads}
        densities = {s: np.zeros(n) for s in reads} if weights else None
        layers, interaction = self._circuit(dt)
        # Translated regions often share a circuit. Match the occupations,
        # directed phases and every gate in order, including mirrored spin
        # assignments. Only one ket is live even for a long uniform chain.
        placements = {}
        # Keep the ordinary cover's accumulation order even when a wider
        # density cover shares some of its circuits.
        for region in self._weights | weights:
            circuit = restrict_circuit(self._initial, region, layers, interaction)
            spins = (0, 1)
            if circuit not in placements:
                # A global spin exchange leaves U n_up n_down invariant.
                # Undo it on both readout axes via the destination indices.
                exchanged = exchange_spins(circuit)
                if exchanged in placements:
                    circuit, spins = exchanged, (1, 0)
            modes = [2 * i + spin for i in region for spin in spins]
            pair_targets, density_targets = placements.setdefault(circuit, ([], []))
            if region in self._weights:
                pair_targets.append((self._weights[region], modes, np.ix_(modes, modes)))
            if region in weights:
                density_targets.append((weights[region], modes))
        for circuit, (targets, density_targets) in placements.items():
            for s, (mean, joint) in self._evolve(circuit, reads, densities_only=not targets):
                for weight, modes in density_targets:
                    densities[s][modes] += weight * mean
                if not targets:
                    continue
                occupation, covariance = moments[s]
                connected = joint - np.outer(mean, mean)
                for weight, modes, pairs in targets:
                    occupation[modes] += weight * mean
                    covariance[pairs] += weight * connected
        results = {}
        for s, (occupation, joint) in moments.items():
            # Eqs. 16-21 reconstruct distinct pairs from the signed sum of
            # covariances. Impose n_p^2=n_p separately without clipping.
            joint += np.outer(occupation, occupation)
            np.fill_diagonal(joint, occupation)
            info = dict(
                estimator="overlap",
                core_size=self.core_size,
                step=s,
                time=s * dt,
                formula=self.formula,
                regions=len(self._weights),
                distinct_circuits=len(placements),
                statevector_bytes=ket_bytes,
                **details,
                **self.backend_info(),
            )
            results[s] = FermionicCoreResult(self.lattice.sites, occupation, joint, info)
        return results, densities
