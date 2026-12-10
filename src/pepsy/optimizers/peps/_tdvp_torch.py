"""Matrix-free Torch TDVP solve using explicit boundary contractions."""

from ...boundary._tdvp_explicit import ColumnContractions, FrozenBoundary
from ..sweep._als_cg import CGFailure, solve_cg


def make_velocity_solver(torch, unpack, lattice_shape, rank, ridge, tol, maxiter):
    @torch.no_grad()
    def solve(flat, operators, previous):
        boundary = FrozenBoundary(unpack(flat), lattice_shape, rank, torch)
        columns = ColumnContractions(boundary.cores, torch)

        def pull(duals):
            return torch.cat([tensor.reshape(-1) for tensor in boundary.pull(duals)])

        def metric(direction):
            return pull(columns.metric(boundary.push(unpack(direction))))

        energy, core_force = columns.force(operators)
        rhs = -1j * pull(core_force)
        rhs_norm = torch.linalg.vector_norm(rhs)
        if not bool(torch.isfinite(rhs_norm)):
            raise RuntimeError("PEPS TDVP velocity solve produced a nonfinite force.")
        if not bool(rhs_norm):
            return torch.zeros_like(rhs), energy, rhs_norm, rhs_norm, rhs_norm

        shift = ridge * (torch.linalg.vector_norm(metric(rhs)) / rhs_norm)

        # A unit preconditioner gives ordinary joint CG on the flat PEPS
        # coordinates. The sweep solver uses Frobenius products over RHS columns.
        def batched_metric(vectors):
            return metric(vectors[:, 0])[:, None]

        try:
            solution, report = solve_cg(
                batched_metric,
                torch.ones_like(rhs.real),
                rhs[:, None],
                previous[:, None],
                rtol=tol,
                maxiter=maxiter,
                shift=float(shift),
            )
        except CGFailure as exc:
            residual = exc.report.get("relative_residual", float("nan"))
            raise RuntimeError(
                f"PEPS TDVP velocity solve failed ({exc}) with relative residual {residual:.3e}."
            ) from exc
        velocity = solution[:, 0]
        unshifted = torch.linalg.vector_norm(metric(velocity) - rhs) / rhs_norm
        return velocity, energy, shift, report["relative_residual"], unshifted

    return solve
