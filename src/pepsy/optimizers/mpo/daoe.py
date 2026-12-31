"""Scheduled Pauli-weight dissipation on ordinary open-chain qubit MPOs."""

import math

import autoray as ar

from ...operators.mpo_dmt import _extract_cores, _transfer_mpo_dmt
from .._daoe import DampingSchedule, _spectrum
from .dmt import _commit, _promote


class DampingPlan(DampingSchedule):
    """Reuse the counting MPO while the backend and effective strength match."""

    def __init__(
        self, opt, damping, every, diagnostics=False, max_norm_ratio=None, max_relative_change=None
    ):
        p = opt.p
        super().__init__(p.L, damping, every, diagnostics, max_norm_ratio, max_relative_change)
        if p.cyclic or opt._has_symmray_data(p):
            raise NotImplementedError("DAOE requires a dense open-boundary MPO")
        if opt.ind_id_k != p.upper_ind_id or opt.ind_id_b != p.lower_ind_id:
            raise ValueError("DAOE physical index IDs must match the MPO")
        if p.num_tensors != p.L or any(
            p.phys_dim(i, which=side) != 2 for i in range(p.L) for side in ("upper", "lower")
        ):
            raise ValueError("DAOE requires one qubit tensor per MPO site")

    def measure(self, opt, p, center=None, cores=None):
        if self.inspect:
            if cores is None:
                cores, _, _ = _extract_cores(p)
            return _spectrum(cores, log_scale=opt._network_exponent(p) * math.log(10.0))
        measurement = opt._canonical_norm_measurement(p, center=center)
        return opt._log_norm_value_from_measurement(measurement), None

    def protected(self, opt, step, candidate, workspace, *, absorb="auto", update="interval"):
        # Reuse the post-gate canonical state. The transfer visits the whole
        # chain, including all cut-crossing regions in physical storage order.
        # Cold preparation can canonicalize only the workspace. The input
        # tensors themselves need not have the same center for a manual call.
        before = self.measure(opt, candidate, workspace.center if step else None, workspace.cores)
        candidate, report, workspace = _transfer_mpo_dmt(
            candidate,
            workspace,
            0,
            self.transfers(candidate[0].data, before),
            absorb=absorb,
            update=update,
        )
        after = self.measure(opt, candidate, workspace.center, workspace.cores)
        event = self.record(step, before, after, protected=True, report=report)
        return candidate, workspace, event

    def unprotected(self, opt, step, cutoff, cutoff_mode):
        """Build the exact filtered target, then run one ordinary SVD sweep."""
        candidate = opt.p.copy()
        _promote(candidate)
        before = self.measure(opt, candidate)
        cores, layouts, _ = _extract_cores(candidate)
        for site, (a, w, layout) in enumerate(
            zip(cores, self.transfers(candidate[0].data, before), layouts)
        ):
            # Fuse the old and counter bonds. The output physical pair stays
            # in matrix units, including for locally real or traceless MPOs.
            data = ar.do("einsum", "abp,xyqp->axbyq", a, w)
            shape = (a.shape[0] * w.shape[0],) if site else ()
            if site + 1 < candidate.L:
                shape += (a.shape[1] * w.shape[1],)
            original, ordered = layout
            data = ar.do("reshape", data, shape + (2, 2))
            data = ar.do("transpose", data, tuple(ordered.index(ix) for ix in original))
            candidate[site].modify(data=data, left_inds=None)
        if candidate.L > 1:
            candidate.compress(
                form="left",
                max_bond=opt.chi,
                cutoff=cutoff,
                cutoff_mode=cutoff_mode,
                renorm=False,
            )
        for name in (
            "compression_report",
            "pepsy_first_degree",
            "pepsy_block_plan",
            "pepsy_pauli_mpo",
        ):
            if hasattr(candidate, name):
                setattr(candidate, name, None)
        after = self.measure(opt, candidate, center=candidate.L - 1)
        event = self.record(step, before, after, protected=False)
        _commit(opt, candidate)
        if step == 0:
            opt._daoe_reports = [event]
        else:
            opt._daoe_reports.append(event)
        return opt.p
