"""Matrix-free Torch TDVP solve using explicit boundary contractions."""

from time import perf_counter

from ...boundary._tdvp_explicit import ColumnContractions, FrozenBoundary
from ..sweep._als_cg import CGFailure, solve_cg


def _gauge_probes(torch, arrays, lattice_shape, metric, rhs, rhs_norm):
    """Measure two normalized, physically null virtual-bond directions."""
    height, width = lattice_shape
    site = max(0, height // 2 - 1) * width + max(0, width // 2 - 1)
    metric_norms, force_overlaps = [], []
    bonds = ((width, site + 1, 3, 2), (height, site + width, 1, 0))
    for extent, neighbor, axis, other_axis in bonds:
        first = arrays[site]
        size = first.shape[axis]
        metric_norm = force_overlap = None
        if extent > 1 and size > 1:
            generator = torch.linspace(-1, 1, size, dtype=first.real.dtype, device=first.device)
            trial = [torch.zeros_like(array) for array in arrays]
            trial[site] = (first.movedim(axis, -1) * generator).movedim(-1, axis)
            second = arrays[neighbor]
            trial[neighbor] = (-second.movedim(other_axis, -1) * generator).movedim(-1, other_axis)
            direction = torch.cat([array.reshape(-1) for array in trial])
            norm = torch.linalg.vector_norm(direction)
            if float(norm) > 0:
                direction = direction / norm
                metric_norm = float(torch.vdot(direction, metric(direction)).real.clamp_min(0).sqrt())
                force_overlap = float(torch.abs(torch.vdot(direction, rhs)) / rhs_norm) if rhs_norm else 0.0
        metric_norms.append(metric_norm)
        force_overlaps.append(force_overlap)
    return tuple(metric_norms), tuple(force_overlaps)


def _sketch_preconditioner(torch, metric, rhs, shift, rank):
    """Build an SPD inverse preconditioner from a low-rank Nyström metric sketch."""
    generator = torch.Generator().manual_seed(456)
    test = torch.randn(rhs.numel(), rank, dtype=rhs.dtype, device="cpu", generator=generator)
    basis, _ = torch.linalg.qr(test.to(rhs.device), mode="reduced")
    response = torch.stack([metric(column) for column in basis.T], dim=1)
    gram = basis.mH @ response
    values, vectors = torch.linalg.eigh((gram + gram.mH) / 2)
    limits = torch.finfo(values.dtype)
    floor = (values[-1] * limits.eps).clamp_min(limits.tiny)
    factor = (response @ vectors) * values.clamp_min(floor).rsqrt()
    basis, singular, _ = torch.linalg.svd(factor, full_matrices=False)
    spectrum = singular.square()
    # Leave the orthogonal complement alone and damp the represented large
    # metric eigenvalues. Keep the action strictly positive at low precision.
    weights = ((spectrum[-1] + shift) / (spectrum + shift)).clamp_min(limits.eps ** 0.5) - 1
    adjoint = basis.mH.contiguous()
    basis = basis.contiguous()

    def apply(residual):
        return residual + basis @ (weights[:, None] * (adjoint @ residual))

    return apply


def make_velocity_solver(
    torch, unpack, lattice_shape, rank, ridge, tol, maxiter, *, profile=False, preconditioner_rank=0,
):
    @torch.no_grad()
    def solve(flat, operators, previous):
        def stamp():
            # CUDA work is asynchronous. Synchronization is confined to opt-in timing.
            if flat.is_cuda:
                torch.cuda.synchronize(flat.device)
            return perf_counter()

        stats = dict(cg_iterations=0, metric_matvecs=0, preconditioner_rank=0)
        start = stamp() if profile else 0.0
        arrays = unpack(flat)
        boundary = FrozenBoundary(arrays, lattice_shape, rank, torch)
        columns = ColumnContractions(boundary.cores, torch)
        if profile:
            force_start = stamp()
            stats["boundary_seconds"] = force_start - start
            stats["metric_seconds"] = 0.0
            stats["preconditioner_seconds"] = 0.0

        def pull(duals):
            return torch.cat([tensor.reshape(-1) for tensor in boundary.pull(duals)])

        def raw_metric(direction):
            return pull(columns.metric(boundary.push(unpack(direction))))

        def metric(direction):
            stats["metric_matvecs"] += 1
            if not profile:
                return raw_metric(direction)
            metric_start = stamp()
            result = raw_metric(direction)
            stats["metric_seconds"] += stamp() - metric_start
            return result

        energy, core_force = columns.force(operators)
        rhs = -1j * pull(core_force)
        if profile:
            stats["force_seconds"] = stamp() - force_start
        rhs_norm = torch.linalg.vector_norm(rhs)
        if not bool(torch.isfinite(rhs_norm)):
            raise RuntimeError("PEPS TDVP velocity solve produced a nonfinite force.")
        if profile:
            # Probe contractions are separate from the solve counts and timings.
            stats["gauge_metric_norms"], stats["gauge_force_overlaps"] = _gauge_probes(
                torch, arrays, lattice_shape, raw_metric, rhs, float(rhs_norm)
            )
        if not bool(rhs_norm):
            return torch.zeros_like(rhs), energy, rhs_norm, rhs_norm, rhs_norm, stats

        shift = ridge * (torch.linalg.vector_norm(metric(rhs)) / rhs_norm)
        precondition = None
        if preconditioner_rank and float(shift) > 0:
            setup_start = stamp() if profile else 0.0
            sketch_rank = min(preconditioner_rank, rhs.numel())
            try:
                precondition = _sketch_preconditioner(torch, metric, rhs, shift, sketch_rank)
                stats["preconditioner_rank"] = sketch_rank
            except torch.linalg.LinAlgError:
                pass
            if profile:
                stats["preconditioner_seconds"] = stamp() - setup_start

        # A unit diagonal keeps the actual shift fixed across preconditioners.
        # The sweep solver uses Frobenius products over RHS columns.
        def batched_metric(vectors):
            return metric(vectors[:, 0])[:, None]

        diagonal = torch.ones_like(rhs.real)

        def run_cg(apply_preconditioner):
            return solve_cg(
                batched_metric,
                diagonal,
                rhs[:, None],
                previous[:, None],
                rtol=tol,
                maxiter=maxiter,
                shift=float(shift),
                precondition=apply_preconditioner,
            )

        try:
            try:
                solution, report = run_cg(precondition)
            except CGFailure as exc:
                if precondition is None:
                    raise
                # Keep the original initial guess and shifted system. Counts
                # include any sketch work and failed preconditioned iterations.
                stats["preconditioner_rank"] = 0
                stats["cg_iterations"] += exc.report.get("cg_iterations", 0)
                solution, report = run_cg(None)
        except CGFailure as exc:
            residual = exc.report.get("relative_residual", float("nan"))
            iterations = exc.report.get("cg_iterations", 0)
            raise RuntimeError(
                f"PEPS TDVP velocity solve failed ({exc}) after {iterations} CG iterations, "
                f"with relative residual {residual:.3e}."
            ) from exc
        velocity = solution[:, 0]
        unshifted = torch.linalg.vector_norm(metric(velocity) - rhs) / rhs_norm
        stats["cg_iterations"] += report["cg_iterations"]
        return velocity, energy, shift, report["relative_residual"], unshifted, stats

    return solve
