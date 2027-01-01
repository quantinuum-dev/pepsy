"""Real Hermitian Majorana strings with Symmray parity-blocked coefficients."""

from copy import copy
from functools import cached_property

import numpy as np
from quimb.tensor import MatrixProductState

from .._internal.validation import normalize_integer_tuple
from ._symmetric_dmt import _panels, _suffixes, compress_symmetric

__all__ = ["MajoranaMPO"]


class MajoranaMPO:
    """An even density operator in a real, orthonormal Majorana basis.

    Start from physical Fock occupations as for ps_to_mpo. The real
    coefficient MPS uses Z2 for U1/Z2 gates or Z2Z2 for U1U1/Z2Z2 gates.
    Each entry of masks selects a subset of local Majoranas, in
    (up x, up y, down x, down y) order from the least significant bit.
    The global phase for k generators in chain order is i**(k//2).
    Only local gates and observables are expanded in Fock space.
    """

    def __init__(self, fermion, occupations):
        import symmray as sr

        self.fermion = fermion
        occupations = tuple(occupations)
        self.L = len(occupations)
        if self.L < 2:
            raise ValueError("MajoranaMPO requires at least two sites.")
        split = fermion.symmetry in {"U1U1", "Z2Z2"}
        self.symmetry = "Z2Z2" if split else "Z2"
        self._array = sr.Z2Z2Array if split else sr.Z2Array
        states = ((0, 0), (1, 0), (0, 1), (1, 1)) if fermion.spinful else (0, 1)
        # Symmray packs equal charges together, including |0> and |ud>
        # for spinful Z2. Keep the degeneracy offset within each sector.
        keys = [fermion.local_fock_state(s) for s in states]
        order = sorted(range(len(keys)), key=keys.__getitem__)
        self._d = d = len(states)

        def local(name):
            return fermion.dense_operator(name)[np.ix_(order, order)]

        self._parity = local("parity")
        generators = []
        for spin in ("_u", "_d") if fermion.spinful else ("",):
            c = local("annihilate" + spin)
            generators.extend((c + c.conj().T, 1j * (c.conj().T - c)))

        def charge(mask):
            if split:
                return ((mask >> 2).bit_count() % 2, (mask & 3).bit_count() % 2)
            return mask.bit_count() % 2

        self.masks = tuple(sorted(range(d * d), key=charge))
        self._labels = tuple(map(charge, self.masks))
        self._odd = np.array([m.bit_count() % 2 for m in self.masks])
        basis = []
        for mask in self.masks:
            op = np.eye(d) * (1j ** (mask.bit_count() // 2) / np.sqrt(d))
            for bit, gamma in enumerate(generators):
                if mask & (1 << bit):
                    op = op @ gamma
            basis.append(op)
        self._basis = np.stack(basis)

        arrays = []
        for i, occupation in enumerate(occupations):
            index = sorted(keys).index(fermion.local_fock_state(occupation, site=i))
            coeff = self._basis[:, index, index].real
            duals = ([True] if i else []) + ([False] if i < self.L - 1 else [])
            bonds = [(self._labels[0],)] * len(duals)
            arrays.append(
                self._array.from_dense(
                    coeff.reshape((1,) * len(bonds) + (d * d,)),
                    index_maps=bonds + [self._labels],
                    duals=duals + [False],
                    charge=self._labels[0],
                    invalid_sectors="raise",
                    tol=0.0,
                )
            )
        self.coefficients = MatrixProductState(arrays, shape="lrp")
        self._physical = arrays[0].indices[-1]
        self.compression_report = None

    @cached_property
    def _pair_basis(self):
        # The right odd factor carries the left site's Jordan-Wigner parity.
        # Combining two odd Hermitian factors needs one extra i.
        return np.stack(
            [
                (1j if p and q else 1) * np.kron(a @ self._parity if q else a, b)
                for a, p in zip(self._basis, self._odd)
                for b, q in zip(self._basis, self._odd)
            ]
        )

    def _local_matrix(self, operator, where):
        n = len(where)
        if n not in (1, 2) or len(set(where)) != n or any(not 0 <= i < self.L for i in where):
            raise ValueError("Specify one or two distinct chain positions.")
        if (
            not getattr(operator, "fermionic", False)
            or operator.backend != "numpy"
            or str(operator.symmetry) != self.fermion.symmetry
            or operator.charge != self.fermion.zero_charge
            or operator.ndim != 2 * n
            or any(
                index.dual != (i >= n) or index.chargemap != self.fermion.physical_sectors
                for i, index in enumerate(operator.indices)
            )
        ):
            raise TypeError("Expected a neutral NumPy Symmray operator in the same fermion space.")
        if n == 1:
            return operator.to_dense(), self._basis
        # Exchange both sites in graded order for a reversed edge. Reverse
        # the bra before converting the dual axes to ordinary matrix columns.
        axes = (1, 0, 2, 3) if where[0] > where[1] else (0, 1, 3, 2)
        data = operator.transpose(axes).to_dense().swapaxes(2, 3)
        return data.reshape(self._d**2, self._d**2), self._pair_basis

    def _transfer(self, matrix, n):
        return self._array.from_dense(
            matrix.reshape((len(self.masks),) * (2 * n)),
            index_maps=[self._labels] * (2 * n),
            duals=[False] * n + [True] * n,
            charge=self._labels[0],
            invalid_sectors="raise",
            tol=0.0,
        )

    @cached_property
    def _swap(self):
        # Coefficient arrays are Abelian. Supply the graded exchange once.
        m = len(self.masks)
        signs = 1 - 2 * np.outer(self._odd, self._odd)
        return self._transfer(np.einsum("ad,bc,ab->abcd", np.eye(m), np.eye(m), signs), 2)

    def trace(self):
        """Return the physical trace."""
        return _suffixes(self.coefficients)[0]

    def _restore_labels(self):
        # A QR or contraction can prune an entire physical charge. Restore
        # the full label map without allocating any missing zero blocks.
        for i in range(self.L):
            core = self.coefficients[i]
            axis = core.inds.index(self.coefficients.site_ind(i))
            indices = list(core.data.indices)
            if indices[axis].chargemap != self._physical.chargemap:
                indices[axis] = self._physical
                core.modify(
                    data=core.data.copy_with(indices=tuple(indices)), left_inds=core.left_inds
                )

    def expectation(self, operator, where):
        """Return Tr(rho O) for a matching neutral one- or two-site operator."""
        where = normalize_integer_tuple(where, name="where")
        matrix, basis = self._local_matrix(operator, where)
        (panel,) = _panels(self.coefficients, [tuple(sorted(where))])
        # Contraction can remove entirely empty physical sectors.
        panel = panel.copy_with(indices=(self._physical,) * len(where))
        weights = np.einsum("aij,ji->a", basis, matrix)
        return panel.to_dense().reshape(-1) @ weights

    def apply_gate_dmt(
        self, gate, where, *, max_bond, cutoff="auto", regions=None, truncation="paired"
    ):
        """Return a new MPO after exact graded conjugation and a DMT sweep.

        The default protects all one-site marginals. Pass sites or pairs
        explicitly, or use truncation="protected-svd" or "optimized" for
        larger regions.
        """
        where = normalize_integer_tuple(where, name="where")
        matrix, basis = self._local_matrix(gate, where)
        images = matrix @ basis @ matrix.conj().T
        transfer = np.einsum("aij,bji->ab", basis, images, optimize=True)
        if not np.isfinite(transfer).all() or np.max(np.abs(transfer.imag)) > 1e-12 * max(
            1.0, np.max(np.abs(transfer))
        ):
            raise FloatingPointError("Majorana conjugation must be finite and real.")
        action = self._transfer(transfer.real, len(where))
        target = self.coefficients.copy()
        if len(where) == 1:
            target.gate_(action, where, contract=True)
        else:
            lo, hi = sorted(where)
            # Route exactly. Truncating in the permuted geometry would
            # protect the wrong regions and change the post-gate target.
            route = range(hi - 1, lo, -1)
            for i in route:
                target.gate_split_(self._swap, (i, i + 1), method="qr", cutoff=0.0)
            target.gate_split_(action, (lo, lo + 1), method="qr", cutoff=0.0)
            for i in reversed(route):
                target.gate_split_(self._swap, (i, i + 1), method="qr", cutoff=0.0)
        if regions is None:
            regions = tuple((i,) for i in range(self.L))
        result = copy(self)
        result.coefficients, result.compression_report, _ = compress_symmetric(
            target,
            max_bond=max_bond,
            cutoff=cutoff,
            cutoff_mode="rel",
            variant="density",
            regions=regions,
            inplace=False,
            return_report=True,
            truncation=truncation,
            max_refinement_sweeps=0,
            region_selection="smallest",
            constraint_mode="strict",
            constraint_weight=100.0,
            check_regions=True,
            preservation_check="raise",
            measure_errors=False,
            protected_observables=(),
            density_norm_guard=False,
        )
        result._restore_labels()
        return result
