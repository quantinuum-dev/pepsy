"""Exact replay mode families shared by MPS execution and validation."""

CHARGE_EXACT_MODES = frozenset({"exact-charge", "exact-batch-charge"})
EXACT_MODES = frozenset({"exact", "exact-batch"}) | CHARGE_EXACT_MODES
