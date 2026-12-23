"""Dense spin PEPS amplitudes with a configuration-dependent boundary MPS.

Imported only by the JAX boundary path. The first two rows and the two sites
at either end of a boundary fit exactly when chi = D**2.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import quimb.tensor as qtn


def _adjoint(x):
    return x.conj().swapaxes(-1, -2)


@lru_cache(None)
def _basis(chi, gpu):
    """Differentiate the retained subspace in a horizontal gauge."""
    def eig(x):
        h = (x + _adjoint(x)) / 2
        if gpu:
            return jax.lax.linalg.eigh(
                h, symmetrize_input=False,
                implementation=jax.lax.linalg.EighImplementation.JACOBI,
            )
        return jax.lax.linalg.eigh(h, symmetrize_input=False)

    @jax.custom_jvp
    def basis(x):
        return eig(x)[0][:, -chi:]

    @basis.defjvp
    def derivative(primals, tangents):
        (x,), (dx,) = primals, tangents
        v, w = eig(x)
        keep, drop = v[:, -chi:], v[:, :-chi]
        # Internal rotations cancel against the next tensor in the MPS.
        # Regularize only the derivative across unresolved truncation gaps.
        gap = w[None, -chi:] - w[:-chi, None]
        floor = jnp.maximum(w[-1] * 1.e-14, 1.e-300)
        coupling = _adjoint(drop) @ ((dx + _adjoint(dx)) / 2) @ keep
        return keep, drop @ (coupling / jnp.maximum(gap, floor))

    return basis


def _absorb(prev, row):
    width, d = row.shape[:2]
    return jnp.einsum("jabu,judlr->jalbrd", prev, row).reshape(
        width, -1, prev.shape[2] * d, d
    )


def _compress(row, basis):
    """Sweep over the internal cuts using the right Gram environments."""
    width, bond, _, d = row.shape
    chi = d**2
    lhs = jnp.einsum("iu,ijv->uvj", row[0, 0], row[1]).reshape(chi, bond)
    rhs = jnp.einsum("iju,jv->iuv", row[-2], row[-1, :, 0, :]).reshape(bond, chi)

    def right(r, a):
        m = jnp.einsum("iju,jk->iku", a, r)
        s = jnp.einsum("iku,lku->il", m, a.conj())
        return s, s

    def left(carry, item):
        a, r = item
        m = jnp.einsum("ai,iju->auj", carry, a).reshape(bond, bond)
        q = basis((m @ r) @ _adjoint(m))
        return _adjoint(q) @ m, q.reshape(chi, d, chi).transpose(0, 2, 1)

    eye = jnp.eye(d, dtype=row.dtype)
    box = jnp.eye(chi, dtype=row.dtype).reshape(d, d, chi)
    a = jnp.zeros((width, chi, chi, d), row.dtype)
    a = a.at[0, 0, :d, :].set(eye).at[1, :d].set(box.transpose(0, 2, 1))
    a = a.at[-1, :d, 0, :].set(eye)
    if width == 4:
        return a.at[2, :, :d, :].set((lhs @ rhs).reshape(chi, d, d).transpose(0, 2, 1))
    a = a.at[-2, :, :d, :].set(box.transpose(2, 1, 0))
    if width > 5:
        _, suffix = jax.lax.scan(right, rhs @ _adjoint(rhs), row[3:-2], reverse=True)
        lhs, mid = jax.lax.scan(left, lhs, (row[2:-3], suffix))
        a = a.at[2:-3].set(mid)
    last = jnp.einsum("ai,iju,jb->abu", lhs, row[-3], rhs)
    return a.at[-3].set(last)


def half_boundary(slices):
    """Contract one already projected half from its outer edge to the center."""
    d = slices.shape[-1]
    basis = _basis(d**2, jax.default_backend() == "gpu")
    # Carry the common scale separately. Its derivative cancels exactly
    # between the rescaled contraction and the restored exponent.
    scales = jax.lax.stop_gradient(jnp.max(jnp.abs(slices), axis=(2, 3, 4, 5)))
    scales = jnp.where(scales > 0, scales, 1.)
    slices = slices / scales[..., None, None, None, None]
    boundary = _absorb(slices[0, :, 0].transpose(0, 2, 3, 1), slices[1])

    def step(prev, row):
        return _compress(_absorb(prev, row), basis), None

    if len(slices) > 2:
        boundary = jax.lax.scan(step, boundary, slices[2:])[0]
    return boundary, jnp.log10(scales).sum()


def join_boundaries(upper, lower):
    """Join two projected halves, preserving the complex amplitude phase."""
    u, eu = upper
    v, ev = lower

    def column(m, item):
        a, b = item
        return jnp.einsum("ij,iku,jlu->kl", m, a, b), None

    # Seeding with the first physical contraction gives the carry the same
    # sample-axis variation as the remaining columns under NetKet shard_map.
    start = u[0, 0] @ v[0, 0].T
    value = jax.lax.scan(column, start, (u[1:], v[1:]))[0][0, 0]
    return value, eu + ev


class _UnsupportedLayout(ValueError):
    """Only known layout limitations allow automatic dispatch back to Quimb."""


def _layout(ansatz, chi):
    """Map packed tensor coordinates to physical, inward and horizontal axes."""
    if ansatz.uses_flat_symmray is not None:
        raise _UnsupportedLayout("dm-jacobi requires dense spin PEPS tensors.")
    tn = qtn.unpack(ansatz.params, ansatz.skeleton)
    if not hasattr(tn, "Lx") or not hasattr(tn, "Ly"):
        raise _UnsupportedLayout("dm-jacobi requires a rectangular PEPS.")
    height, width = tn.Lx, tn.Ly
    sites = tuple(np.ndindex(height, width))
    site_index = {s: k for k, s in enumerate(ansatz.sites)}
    if (height < 4 or height % 2 or width < 4 or site_index.keys() != set(sites)
            or len(ansatz.orbital_sites) != len(sites)
            or set(ansatz.orbital_sites) != set(sites) or tn.num_tensors != len(sites)):
        raise _UnsupportedLayout("dm-jacobi requires a full rectangle with even height and both sides >= 4.")
    d = tn.max_bond()
    if chi != d**2:
        raise _UnsupportedLayout(f"dm-jacobi requires chi=D**2={d**2}, got {chi}.")
    positions = jax.tree.unflatten(ansatz.treedef, range(len(ansatz.leaves)))
    offsets = np.cumsum([0] + [leaf.size for leaf in ansatz.leaves])
    # The last entry is a constant zero for padded bonds, including the
    # unit-dimensional bonds of inactive sites in an embedded rectangle.
    indices = np.full((height, width, 2, d, d, d, d), offsets[-1], dtype=np.int32)
    for i, j in sites:
        site = i, j
        tensor = tn[site]
        (tid,) = tn.ind_map[tn.site_ind(site)]
        coord = positions[tid]
        coords = np.arange(offsets[coord], offsets[coord + 1]).reshape(tensor.shape)
        direction = 1 if i < height // 2 else -1
        neighbors = ((i - direction, j), (i + direction, j), (i, j - 1), (i, j + 1))
        axes = [tn.site_ind(site)]
        shape = [2]
        for neighbor in neighbors:
            if neighbor in site_index:
                bond = tn.bond(site, neighbor)
                axes.append(bond)
                shape.append(tn.ind_size(bond))
            else:
                shape.append(1)
        if set(axes) != set(tensor.inds) or tn.ind_size(axes[0]) != 2:
            raise _UnsupportedLayout("dm-jacobi requires open nearest-neighbor bonds and binary spins.")
        coords = coords.transpose([tensor.inds.index(ix) for ix in axes]).reshape(shape)
        indices[(i, j, *(slice(n) for n in shape))] = coords
    order = np.array([site_index[s] for s in sites]).reshape(height, width)
    return indices, order


def make_contractor(ansatz, chi, opts, *, automatic=False, param_dtype=None):
    """Map packed parameters to a per-string contraction, or decline automatic selection."""
    sequence = opts.get("sequence", ("xmin", "xmax"))
    if (set(opts) - {"method", "sequence"} or not isinstance(sequence, (list, tuple))
            or tuple(sequence) != ("xmin", "xmax")):
        if automatic:
            return None
        raise ValueError("dm-jacobi supports only sequence=('xmin', 'xmax') and no other options.")
    if not jax.config.x64_enabled:
        if automatic:
            return None
        raise ValueError("dm-jacobi requires JAX_ENABLE_X64=true.")
    if jax.default_backend() == "gpu" and not hasattr(
        getattr(jax.lax.linalg, "EighImplementation", None), "JACOBI"
    ):
        if automatic:
            return None
        raise RuntimeError("dm-jacobi requires explicit Jacobi eigensolver support on GPU.")
    if automatic:
        if ansatz.uses_flat_symmray is not None:
            return None
        dtype = (np.dtype(param_dtype) if param_dtype is not None else
                 np.result_type(*(x.dtype for x in ansatz.leaves)))
        if dtype not in (np.float64, np.complex128):
            return None
    try:
        indices, order = _layout(ansatz, chi)
    except _UnsupportedLayout:
        if automatic:
            return None
        raise
    height, width = order.shape
    rows = np.arange(height)[:, None]
    cols = np.arange(width)

    def prepare(params):
        vector = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(params)])
        if vector.dtype not in (jnp.float64, jnp.complex128):
            raise ValueError("dm-jacobi requires float64 or complex128 tensors.")
        return jnp.pad(vector, (0, 1))[indices]

    def evaluate(tensors, phys):
        slices = tensors[rows, cols, phys[order]]
        halves = jnp.stack((slices[:height // 2], slices[height // 2:][::-1]))
        boundaries, scales = jax.vmap(half_boundary)(halves)
        value, exponent = join_boundaries((boundaries[0], scales[0]), (boundaries[1], scales[1]))
        return value, exponent + ansatz.skeleton.exponent

    return prepare, evaluate
