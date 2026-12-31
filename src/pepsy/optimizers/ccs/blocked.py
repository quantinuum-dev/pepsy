"""Real-time annealing with disjoint spin blocks in one matrix product state."""

from collections import Counter
from copy import deepcopy
from numbers import Real

import numpy as np

from pepsy._internal.validation import normalize_integer
from pepsy.backends import to_float
from pepsy.operators import ClusterLattice

from ._blocked_gates import BlockHamiltonian, block_positions, weighted_order
from ._blocked_readout import measure_blocks
from ._evolution import last_active
from ._model import IsingSimulator, _mapped_groups
from ._planning import _budget, validate_controls
from ._reconstruction import CoreResult
from ._schedule import Schedule, _midpoint_fields, _read_steps


class BlockedMpsSimulator(IsingSimulator):
    """MPS-CCS using Pepsy's direct MpsOptimizer for star MPO compression.

    Each ordered block of k lattice labels is one 2**k dimensional site
    in the X basis. The first label is the most significant bit. Supply
    one Ising strength per lattice edge or a scalar. The initial state is
    'plus', 'ground' (imaginary-time preparation) or normalized product
    kets, a product MPS or a product PEPS in the physical Z basis. A
    OneDMap sets chain order for kets, block indices and readouts.
    The optional Symmray Z2 mode requires a named, even preparation.
    Grouping 'min-span' minimizes total MPO spans for the given blocks.
    'edges' retains individual input edges.
    block_order='weighted' first reorders whole blocks to reduce the
    sum of absolute coupling strengths times inter-block distances.

    The default 'star' compressor shares a hard chi across parity sectors.
    'quimb' runs generic direct compression and raises if a multiplet
    exceeds chi. diagnostics checks each star split. overlap_diagnostics
    requests the additional target contractions during preparation.
    adaptive_chi sets a soft rank. A split may use more rank to keep
    its relative squared loss below adaptive_tolerance, up to chi.

    Each run starts fresh. After a successful run, optimizer.p holds the
    resulting MPS. Readouts use double precision and lattice.sites order.
    """

    def __init__(
        self,
        initial_state="plus",
        *,
        lattice: ClusterLattice | None = None,
        mapper=None,
        blocks,
        hamiltonian,
        chi,
        cutoff=1e-7,
        grouping="min-span",
        block_order="input",
        adaptive_chi=None,
        adaptive_tolerance=1e-5,
        spin_flip_symmetry=False,
        compression="star",
        diagnostics=False,
        overlap_diagnostics=False,
        imaginary_steps=60,
        imaginary_dt=0.005,
        memory_budget="auto",
        to_backend=None,
    ):
        if hamiltonian is None:
            raise ValueError("Blocked MPS evolution requires a Hamiltonian.")
        super().__init__(initial_state, lattice, mapper, hamiltonian, to_backend)
        lattice = self.lattice
        blocks = _mapped_groups(blocks, lattice, self._coordinates, "blocks")
        self.blocks = tuple(tuple(group) for group in blocks)
        self._positions = block_positions(lattice, self.blocks)
        self.chi = normalize_integer(chi, name="chi")
        if self.chi < 1:
            raise ValueError("chi must be positive.")
        if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not 0 <= cutoff < 1:
            raise ValueError("cutoff must be a relative squared weight in [0, 1).")
        self.cutoff = float(cutoff)
        if block_order not in ("input", "weighted"):
            raise ValueError("block_order must be 'input' or 'weighted'.")
        self.block_order = block_order
        self._ordering = {}
        self._adaptive = None
        if adaptive_chi is not None:
            working = normalize_integer(adaptive_chi, name="adaptive_chi")
            if not 1 <= working <= self.chi or compression != "star":
                raise ValueError(
                    "adaptive_chi requires 1 <= adaptive_chi <= chi and star compression."
                )
            if (
                isinstance(adaptive_tolerance, bool)
                or not isinstance(adaptive_tolerance, Real)
                or not 0 < adaptive_tolerance < 1
                or adaptive_tolerance < cutoff
            ):
                raise ValueError("adaptive_tolerance must be in (0, 1) and at least cutoff.")
            self._adaptive = working, float(adaptive_tolerance)
        if grouping not in ("min-span", "edges"):
            raise ValueError("grouping must be 'min-span' or 'edges'.")
        self.grouping = grouping
        if not isinstance(spin_flip_symmetry, bool):
            raise TypeError("spin_flip_symmetry must be a boolean.")
        if spin_flip_symmetry and not isinstance(initial_state, str):
            raise ValueError("spin_flip_symmetry requires 'plus' or 'ground'.")
        self.spin_flip_symmetry = spin_flip_symmetry
        if compression not in ("star", "quimb"):
            raise ValueError("compression must be 'star' or 'quimb'.")
        if not isinstance(diagnostics, bool) or not isinstance(overlap_diagnostics, bool):
            raise TypeError("diagnostics and overlap_diagnostics must be booleans.")
        if compression == "quimb" and diagnostics:
            raise ValueError("Split diagnostics require compression='star'.")
        self.compression = compression
        self.diagnostics = diagnostics
        self.overlap_diagnostics = overlap_diagnostics
        self.imaginary_steps = normalize_integer(imaginary_steps, name="imaginary_steps")
        if self.imaginary_steps < 1:
            raise ValueError("imaginary_steps must be positive.")
        if (
            isinstance(imaginary_dt, bool)
            or not isinstance(imaginary_dt, Real)
            or not np.isfinite(imaginary_dt)
            or imaginary_dt <= 0
        ):
            raise ValueError("imaginary_dt must be finite and positive.")
        self.imaginary_dt = float(imaginary_dt)
        validate_controls("auto", memory_budget, False)
        self.memory_budget = memory_budget
        budget = _budget(self, self.backend_device)
        # Even one qudit needs dense d*d operators. Check the static XOR,
        # identity and parity tables before attempting an exponential allocation.
        self.table_bytes = sum(
            (8 + self._arrays.itemsize * 3 // 2) * (1 << (2 * len(block))) for block in self.blocks
        )
        if budget is not None and self.table_bytes > budget:
            raise MemoryError(
                f"Block tables alone require {self.table_bytes} bytes, "
                f"exceeding the memory_budget of {budget} bytes."
            )
        if block_order == "weighted":
            order, before, after = weighted_order(lattice, self.blocks, self._bonds)
            self.blocks = tuple(self.blocks[i] for i in order)
            self._positions = tuple(self._positions[i] for i in order)
            self._ordering = {
                "block_permutation": order,
                "input_weighted_span": before,
                "weighted_span": after,
            }
        self._model = BlockHamiltonian(
            lattice,
            self._positions,
            self._bonds,
            grouping,
            self._arrays,
            spin_flip_symmetry,
            cached=compression == "star",
        )
        self.optimizer = None
        self.info = {}

    @property
    def star_edges(self):
        """Lattice edge indices grouped in forward order, excluding internal bonds."""
        return self._model.star_edges

    def _new_optimizer(self):
        from ..mps import MpsOptimizer
        from ..mps._star import StarCompression

        state = self._model.initial_state(self._initial)
        opt = MpsOptimizer(state, chi=self.chi, mode="direct", inplace=True)
        opt._star_compression = StarCompression(
            state.L,
            self.spin_flip_symmetry,
            self.diagnostics,
            self.overlap_diagnostics,
            self.compression == "star",
            self._adaptive,
        )
        return opt

    def _install_preparation(self, opt, grid):
        if isinstance(self._initial, str) and self._initial == "ground":
            start = self._arrays.real(grid[0, 1:], "Schedule fields")
            gates = self._model.gates(*start, self.imaginary_dt, imaginary=True)
            opt.set_gates(gates)
            return self.imaginary_steps
        return 0

    def _measure(self, opt, step, evolved, time):
        z, zz, norm = measure_blocks(opt.p, self._model)
        info = {
            **self.backend_info(),
            "step": step,
            "time": time,
            "evolved_steps": evolved,
            "time_ns": time,
            "chi": self.chi,
            "cutoff": self.cutoff,
            "max_bond": opt.p.max_bond() or 1,
            "star_count": len(self.star_edges),
            "star_span": sum(len(star.sites) - 1 for star in self._model.stars),
            "block_order": self.block_order,
            **self._ordering,
            "spin_flip_symmetry": self.spin_flip_symmetry,
            "norm_squared": to_float(norm),
            **opt._star_compression.summary(),
        }
        return CoreResult({"mps": zz}, {}, None, "mps", z, info, self.lattice.sites)

    def to_mps_optimizer(self, gates=None, *, chi=None, mode="direct"):
        """Continue the last ket as a Z-basis qubit MPS with logical gate supports.

        The returned optimizer owns an independent state. It keeps the block
        order physically and maps logical sites to lattice.sites positions.
        No swaps or truncation occur during export. A supplied chi controls
        later compression, defaulting to at least the largest exported bond.
        """
        from ..mps import MpsOptimizer
        from ._blocked_readout import qubit_mps

        if self.optimizer is None:
            raise RuntimeError("Run the blocked simulation before exporting its state.")
        state, order = qubit_mps(self.optimizer.p, self._model)
        if chi is None:
            chi = max(self.chi, state.max_bond() or 1)
        return MpsOptimizer.from_ordered_mps(state, order, gates=gates, chi=chi, mode=mode)

    def reset(self):
        """Release the last optimizer and diagnostics. Subsequent runs start fresh."""
        self.optimizer = None
        self.info = {}
        return self

    def run(
        self,
        schedule,
        dt=None,
        *,
        time_grid=None,
        skip_diagonal_tail=False,
        svd_device="same",
        return_info=False,
    ) -> CoreResult | tuple[CoreResult, dict]:
        """Return the final CoreResult, or (result, info) with return_info=True."""
        trajectory = self.run_trajectory(
            schedule,
            dt,
            time_grid=time_grid,
            skip_diagonal_tail=skip_diagonal_tail,
            svd_device=svd_device,
        )
        result = next(iter(trajectory.values()))
        return (result, result.info) if return_info else result

    def run_trajectory(
        self,
        schedule,
        dt=None,
        *,
        time_grid=None,
        read_steps=None,
        skip_diagonal_tail=False,
        svd_device="same",
    ) -> dict[int, CoreResult]:
        """Read selected completed intervals, with zero immediately after preparation.

        With skip_diagonal_tail=True the retained state stops at the last
        nonzero transverse midpoint of the requested prefix. Later readouts
        reuse its longitudinal moments, which commute with exact ZZ gates.
        Use svd_device="cpu" for packed CPU splits with Torch star compression.
        """
        (trajectory,) = _trajectories(
            (self,),
            schedule,
            dt,
            time_grid,
            read_steps,
            skip_diagonal_tail,
            svd_device=svd_device,
            batched=svd_device != "same",
        )
        return trajectory

    @staticmethod
    def run_batch(
        simulators,
        schedule,
        dt=None,
        *,
        time_grid=None,
        skip_diagonal_tail=False,
        svd_device="same",
    ) -> list[CoreResult]:
        """Return one final result per independent Torch simulator in input order.

        Share a time grid, device, dtype and number of preparation steps.
        Each instance retains its own bonds, block order, ranks and MPS.
        By default compatible QR and SVD panels use batched Torch operations.
        With svd_device="cpu", pack each group for CPU SVD and return only
        the retained factors to the state device. QR stays on that device.
        """
        trajectories = _trajectories(
            tuple(simulators),
            schedule,
            dt,
            time_grid,
            None,
            skip_diagonal_tail,
            svd_device=svd_device,
            batched=True,
        )
        return [next(iter(rows.values())) for rows in trajectories]

    def _publish(self, opt, result):
        # User-supplied gates on the exposed optimizer use ordinary replay.
        opt._star_compression = None
        self.optimizer = opt
        self.info = deepcopy(result.info)


def _trajectories(
    sims, schedule, dt, time_grid, read_steps, skip_diagonal_tail, *, svd_device, batched
):
    """Use one preparation, time grid and publication policy for all replay paths."""
    if svd_device not in ("same", "cpu"):
        raise ValueError("svd_device must be 'same' or 'cpu'.")
    if not sims or not all(isinstance(s, BlockedMpsSimulator) for s in sims):
        raise ValueError("Supply a nonempty sequence of blocked simulators.")
    if len({id(s) for s in sims}) != len(sims):
        raise ValueError("Each simulator must be a distinct instance.")
    if not isinstance(skip_diagonal_tail, bool):
        raise TypeError("skip_diagonal_tail must be a boolean.")
    first = sims[0]
    if batched:
        from ..mps._star_batch import replay_stars

        if any(s.compression != "star" or s.backend != "torch" for s in sims):
            raise ValueError(
                "Batch replay and svd_device='cpu' require Torch and compression='star'."
            )
        if any(s._arrays.signature != first._arrays.signature for s in sims):
            raise ValueError("Batch replay requires the same device and dtype.")
    grid = Schedule(schedule, dt, time_grid)
    reads = _read_steps(read_steps, grid.count)
    fields = _midpoint_fields(grid, first._arrays, 0, reads[-1])
    last = last_active(fields) if skip_diagonal_tail else len(fields)
    opts = [s._new_optimizer() for s in sims]
    pairs = tuple(zip(sims, opts, strict=True))
    preparation = {s._install_preparation(opt, grid.rows) for s, opt in pairs}
    if len(preparation) != 1:
        raise ValueError("Batch replay requires equal counts of preparation steps.")
    cutoffs = [s.cutoff for s in sims]
    stats = Counter(instances=len(sims))

    def advance(imaginary):
        if batched:
            replay_stars(opts, cutoffs, stats, imaginary=imaginary, svd_device=svd_device)
        else:
            options = (
                dict(non_unitary=True, normalize_every=True)
                if imaginary
                else dict(stabilize_unitary=True)
            )
            opts[0].run(cutoff=first.cutoff, cutoff_mode="rsum2", progbar=False, **options)

    steps = preparation.pop()
    for _ in range(steps):
        advance(True)
        for opt in opts:
            # Imaginary time prepares a unit ket. Discard the removed physical scale.
            opt.p.exponent = 0.0
    for s, opt in pairs:
        if steps and s.overlap_diagnostics:
            opt._star_compression.preparation_overlap = opt.get_nonunitary_diagnostics()

    trajectories = [{} for _ in sims]
    evolved = 0
    for step in reads:
        while evolved < min(step, last):
            gamma, scale = fields[evolved]
            evolved += 1
            for s, opt in pairs:
                opt.set_gates(
                    s._model.gates(gamma, scale, grid.width(evolved), reverse=evolved % 2 == 1)
                )
            advance(False)
        for (s, opt), rows in zip(pairs, trajectories, strict=True):
            result = s._measure(opt, step, evolved, grid.time(step))
            if batched:
                result.info["batch"] = dict(stats, svd_device=svd_device)
            rows[step] = result

    # A failed readout must not publish a partial trajectory or a partial batch.
    for (s, opt), rows in zip(pairs, trajectories, strict=True):
        s._publish(opt, rows[reads[-1]])
    return trajectories
