"""Compatibility module for the stateless density fitter."""

import sys

from ..optimizers.dmt import _fit

# Older examples and benchmarks import implementation hooks from this module.
sys.modules[__name__] = _fit
