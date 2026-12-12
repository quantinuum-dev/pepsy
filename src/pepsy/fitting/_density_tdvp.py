"""Joint fixed-rank MPS time evolution with patch RDM rate penalties."""

from functools import partial
from math import isfinite, prod, sqrt

import autoray as ar
import numpy as np
import quimb.tensor as qtn

from ..backends.convert import to_float
from ..optimizers.sweep._als_cg import CGFailure, solve_cg
from ._density_mpo import _site_array
from ._density_objective import _norm_and_densities, _overlap_and_densities, _square_norm


def _cores(state):
    return tuple(_site_array(state, site) for site in range(state.L))


def _mps(cores, template):
    arrays = (cores[0][0, 0],) if len(cores) == 1 else (
        cores[0][0], *cores[1:-1], cores[-1][:, 0],
    )
    state = qtn.MatrixProductState(arrays, shape="lrp", site_ind_id=template.site_ind_id,
                                   site_tag_id=template.site_tag_id)
    for site in range(state.L):
        state[site].modify(tags=template[site].tags)
    return state


def _left_matrix(core):
    left, right, dim = core.shape
    return ar.do("transpose", core, (0, 2, 1)).reshape(left * dim, right)


def _checked_normalize(core, norm_squared):
    norm_sq = to_float(norm_squared)
    if not isfinite(norm_sq) or norm_sq <= 0:
        raise ValueError("DensityFit TDVP requires a finite positive MPS norm.")
    core.modify(data=core.data / sqrt(norm_sq))


class _TangentSpace:
    """Mixed-canonical tangent basis with an identity Hilbert-space metric."""

    def __init__(self, state):
        self.state = state
        self.left = _cores(state.left_canonicalize())
        self.right = _cores(state.right_canonicalize())
        ranks = tuple(state.bond_size(i, i + 1) for i in range(state.L - 1))
        if (tuple(core.shape[1] for core in self.left[:-1]) != ranks
                or any(a.shape != b.shape for a, b in zip(self.left, self.right))):
            raise ValueError("DensityFit TDVP requires feasible open MPS bond dimensions.")
        # The Schmidt values are the singular values of the change-of-gauge
        # matrices. Zero padding admits arbitrary canonical completions, which
        # would make the projected velocity depend on the stored gauge.
        eps = np.finfo(ar.get_dtype_name(self.left[0])).eps
        for bond, overlap in enumerate(self._right_overlaps(self.left)[1:-1]):
            values = ar.do("linalg.svd", overlap, full_matrices=False)[1]
            if not to_float(values[-1] - eps * values.shape[0] * values[0]) > 0.:
                raise ValueError(
                    f"DensityFit TDVP requires full Schmidt rank on bond {bond}–{bond + 1}. "
                    "Remove redundant bond padding or supply an entangled seed."
                )
        # Each term has left and right isometric exteriors. The left null
        # space removes gauge directions, including phase at the final site.
        self.complements = tuple(
            ar.do("linalg.qr", _left_matrix(core), mode="complete")[0][:, core.shape[1]:]
            for core in self.left
        )
        self.shapes = tuple((q.shape[1], a.shape[1]) for q, a in zip(self.complements, self.left))
        self.size = sum(prod(shape) for shape in self.shapes)

    def variations(self, vector):
        coefficients = vector[:self.size] + 1j * vector[self.size:]
        offset = 0
        for shape, q, core in zip(self.shapes, self.complements, self.left):
            stop = offset + prod(shape)
            left, right, dim = core.shape
            if stop == offset:
                yield ar.do("zeros_like", core)
            else:
                data = q @ coefficients[offset:stop].reshape(shape)
                yield ar.do("transpose", data.reshape(left, dim, right), (0, 2, 1))
            offset = stop

    def ket(self, vector, *, base=0., scale=1.):
        """Encode base * psi + scale * J(vector) by single-insertion blocks."""
        cores = []
        for i, (left, right, variation) in enumerate(zip(self.left, self.right, self.variations(vector))):
            variation = scale * variation
            if self.state.L == 1:
                core = base * left + variation
            elif i == 0:
                core = ar.do("concatenate", (left, variation), axis=1)
            elif i == self.state.L - 1:
                core = ar.do("concatenate", (base * left + variation, right), axis=0)
            else:
                top = ar.do("concatenate", (left, variation), axis=1)
                bottom = ar.do("concatenate", (ar.do("zeros_like", left), right), axis=1)
                core = ar.do("concatenate", (top, bottom), axis=0)
            cores.append(core)
        return _mps(cores, self.state)

    def _right_overlaps(self, target):
        boundary = ar.do("ones_like", self.left[0][:1, :1, 0])
        right = [None] * len(target) + [boundary]
        for site in range(len(target) - 1, 0, -1):
            partial = ar.do("einsum", "kls,bl->kbs", target[site], right[site + 1])
            right[site] = ar.do("einsum", "abs,kbs->ak", self.right[site].conj(), partial)
        return right

    def project(self, target):
        """Apply the real tangent adjoint using two shared overlap sweeps."""
        target = _cores(target)
        right = self._right_overlaps(target)
        left = right[-1]
        parts = []
        for site, core in enumerate(target):
            partial = ar.do("einsum", "ak,kls->als", left, core)
            q = self.complements[site]
            if q.shape[1]:
                center = ar.do("einsum", "als,bl->abs", partial, right[site + 1])
                parts.append(q.conj().T @ _left_matrix(center))
            if site + 1 < len(target):
                left = ar.do("einsum", "abs,als->bl", self.left[site].conj(), partial)
        if not parts:
            return right[-1].real.reshape(-1)[:0]
        return _pack_real(parts)


def _pack_real(arrays):
    values = ar.do("concatenate", tuple(array.reshape(-1) for array in arrays))
    return ar.do("concatenate", (values.real, values.imag))


def _mixed_patches(ket, bra, patches, optimize):
    bra_tag = qtn.rand_uuid()
    overlap = ket.make_overlap(bra, layer_tags=(qtn.rand_uuid(), bra_tag))
    return _overlap_and_densities(overlap, bra, patches, optimize, bra_tag)[1]


class _PatchRates:
    def __init__(self, tangent, patches, optimize, convert):
        self.tangent = tangent
        self.patches = patches
        self.optimize = optimize
        self.scale = 1. / sqrt(len(patches))
        self.dimensions = tuple(tangent.state.phys_dim(i) for i in range(tangent.state.L))
        self.sizes = tuple(prod(self.dimensions[i] for i in patch) for patch in patches)
        self.convert = convert

    def target(self, hpsi):
        mixed = _mixed_patches(hpsi, self.tangent.state, self.patches, self.optimize)
        # The energy subtraction is a pure phase, which cancels from every RDM.
        return _pack_real(tuple(-1j * self.scale * (a - a.conj().T) for a in mixed))

    def apply(self, vector):
        mixed = _mixed_patches(self.tangent.ket(vector), self.tangent.state, self.patches, self.optimize)
        return _pack_real(tuple(self.scale * (a + a.conj().T) for a in mixed))

    def _operator(self, matrix, patch):
        state = self.tangent.state
        order = tuple(sorted(range(len(patch)), key=patch.__getitem__))
        dims = tuple(self.dimensions[i] for i in patch)
        if order != tuple(range(len(patch))):
            axes = (*order, *(i + len(patch) for i in order))
            matrix = ar.do("transpose", matrix.reshape(*dims, *dims), axes)
        operator = qtn.MatrixProductOperator.from_dense(
            matrix, dims=[dims[i] for i in order], sites=tuple(patch[i] for i in order),
            L=state.L, site_tag_id=state.site_tag_id, cutoff=0.,
        )
        for dim, identity in self.identities.items():
            missing = [i for i, d in enumerate(self.dimensions) if d == dim and i not in patch]
            if missing:
                operator.fill_empty_sites(mode=missing, fill_array=identity, inplace=True)
        return operator

    def adjoint(self, vector):
        length = vector.shape[0] // 2
        values = vector[:length] + 1j * vector[length:]
        result = None
        offset = 0
        for patch, dim in zip(self.patches, self.sizes):
            stop = offset + dim**2
            panel = values[offset:stop].reshape(dim, dim)
            offset = stop
            # In the real Frobenius pairing the two mixed layers give
            # J^* (panel + panel^dagger) |psi>, with panel acting on its patch.
            op = self._operator(self.scale * (panel + panel.conj().T), patch)
            projected = self.tangent.project(op.apply(self.tangent.state, compress=False))
            result = projected if result is None else result + projected
        return result

    def readout(self, vector):
        _, matrices = _norm_and_densities(self.tangent.ket(vector, base=1.), self.patches, self.optimize)
        return _pack_real(tuple(self.scale * a for a in matrices))

    def linear_maps(self, derivative, base):
        if derivative == "contraction":
            self.identities = {dim: self.convert(np.eye(dim)) for dim in set(self.dimensions)}
            return self.apply, self.adjoint
        zero = ar.do("zeros_like", base)
        if ar.infer_backend(zero) == "torch":
            import torch

            _, transpose = torch.func.vjp(self.readout, zero)
            return lambda u: torch.func.jvp(self.readout, (zero,), (u,))[1], lambda q: transpose(q)[0]
        import jax

        _, apply = jax.linearize(self.readout, zero)
        transpose = jax.linear_transpose(apply, zero)
        return apply, lambda q: transpose(q)[0]


def _solve_velocity(state, hamiltonian, patches, *, derivative, global_weight, density_weight,
                    optimize, convert, cg_rtol, cg_maxiter, return_info):
    tangent = _TangentSpace(state)
    hpsi = hamiltonian.apply(state, compress=False)
    # Phase fixing annihilates the parallel contribution E |psi>.
    base = tangent.project(-1j * hpsi)
    velocity = base
    iterations, relative_residual = 0, 0.
    initial_patch = patch_error = 0.
    if patches:
        rates = _PatchRates(tangent, patches, optimize, convert)
        apply, adjoint = rates.linear_maps(derivative, base)
        error = rates.target(hpsi) - apply(base)
        if return_info:
            initial_patch = to_float(ar.do("sum", error**2))
        if tangent.size:
            # A shared scale keeps the Krylov system independent of the
            # absolute scale used for the two loss coefficients.
            scale = max(global_weight, density_weight)
            ket_weight, patch_weight = global_weight / scale, density_weight / scale
            rhs = patch_weight * adjoint(error)
            norm = to_float(ar.do("linalg.norm", rhs))
            if not isfinite(norm):
                raise ValueError("DensityFit TDVP produced nonfinite patch-rate targets.")
            if norm:
                def action(columns):
                    v = columns[:, 0]
                    return (ket_weight * v + patch_weight * adjoint(apply(v)))[:, None]

                diagonal = ar.do("ones_like", rhs)
                try:
                    correction, report = solve_cg(
                        action, diagonal, rhs[:, None], ar.do("zeros_like", rhs[:, None]),
                        rtol=cg_rtol, maxiter=cg_maxiter, shift=0.,
                    )
                except CGFailure as exc:
                    raise ValueError(f"DensityFit TDVP joint solve failed: {exc}.") from exc
                velocity = base + correction[:, 0]
                iterations = report["cg_iterations"]
                relative_residual = report["relative_residual"]
        if return_info:
            patch_error = to_float(ar.do("sum", (error - apply(velocity - base))**2))
    info = None
    if return_info:
        energy = to_float(hpsi.overlap(state, optimize=optimize))
        force_sq = to_float(hpsi.overlap(hpsi, optimize=optimize)) - energy**2
        initial_ket = max(0., force_sq - to_float(ar.do("sum", base**2)))
        ket_error = initial_ket + to_float(ar.do("sum", (velocity - base)**2))
        info = dict(
            cg_iterations=iterations, relative_residual=relative_residual,
            initial_global_error=initial_ket, initial_density_error=initial_patch,
            global_error=ket_error, density_error=patch_error,
            initial_loss=global_weight * initial_ket + density_weight * initial_patch,
            loss=global_weight * ket_error + density_weight * patch_error,
        )
    return tangent, velocity, info


def _retract(state, ranks):
    """Round an ambient midpoint increment to the original rank profile."""
    state.right_canonicalize_()
    for site, rank in enumerate(ranks):
        state.left_compress_site(site, method="svd", max_bond=rank, cutoff=0.)
    # The left-to-right retraction leaves the norm on the last core.
    center = state[state.L - 1]
    _checked_normalize(center, _square_norm(center.data))
    return state


def _midpoint_step(state, hamiltonian, patches, dt, *, return_info, **options):
    _checked_normalize(state[0], state.overlap(state, optimize=options["optimize"]))
    ranks = tuple(state.bond_size(i, i + 1) for i in range(state.L - 1))
    solve = partial(_solve_velocity, hamiltonian=hamiltonian, patches=patches,
                    return_info=return_info, **options)
    initial, velocity, first = solve(state)
    midpoint = _retract(initial.ket(velocity, base=1., scale=dt / 2), ranks)
    middle, velocity, second = solve(midpoint)
    # Both kets are in the ambient Hilbert space, so the midpoint velocity
    # can be added to the original state across different canonical gauges.
    result = state.add_MPS(middle.ket(velocity, scale=dt))
    result = _retract(result, ranks)
    return result, (dict(initial_stage=first, midpoint_stage=second) if return_info else None)
