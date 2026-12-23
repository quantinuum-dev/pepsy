# Package layout and imports

The package uses responsibility-based namespaces. Implementations live under
these namespaces, and the obsolete flat module paths were removed in 0.4.
Top-level convenience symbols such as `pepsy.SweepOptimizer` and `pepsy.rx`
still work, but new submodule imports should use the canonical layout.

## Pepsy and downstream packages

Pepsy is the independent tensor-network foundation. It owns general graph
and lattice planning, tensor-network construction and contraction, MPO/PEPO
cluster materialization, numerical compression, backend support, diagnostics,
and general tensor-network solvers and optimizers. Its implementations and
tests must work without Gaugy installed.

Gaugy is a downstream package. It owns sparse Pauli algebra and cluster
expansions, Pauli connected-log objectives, gauge/color ansaetze, and the
associated application-specific optimization workflows. Gaugy calls public
Pepsy APIs when it needs graph plans or tensor-network operations. A Pepsy
Pauli term input or PEPO basis is a tensor-network construction interface;
it does not import Gaugy's sparse Pauli engine.

The dependency is one-way: `gaugy -> pepsy`. Each algorithm lives in its
owning package; there is no joint source package, sibling-checkout import,
or reverse dependency. A graph plan reused by a Gaugy adapter is a public
Pepsy object, not shared implementation ownership. Integration tests that
import Gaugy belong in Gaugy's test suite. Pepsy checks its own public
workflows with downstream imports blocked.

## Namespace ownership

```text
pepsy.backends      backend selection, conversion, and linalg registration
pepsy.tensors       tensor-network maps, constructors, contraction helpers
pepsy.operators     gates, gate application, MPO/PEPO builders, Hamiltonians
pepsy.boundary      boundary-MPS states, sweeps, metrics
pepsy.solvers       gradient and finite-difference parameter solvers
pepsy.fitting       local tensor fitting routines
pepsy.interop       adapters for external circuit and tensor-network representations
pepsy.optimizers    high-level MPS, MPO, PEPS, sweep, and global optimizers
pepsy.sampling      MPS, vector, and PEPS samplers
pepsy.vmc           analytical Ising PEPS and optional Torch and NetKet/JAX VMC
pepsy.bp            belief propagation, loop expansions, and PNE methods
pepsy.experimental  lazy discovery facade for existing advanced domains
pepsy._internal     private formatting and utility helpers
```

## Import Rules

Use the clearer namespaces for submodule imports:

```python
from pepsy.boundary import BdyMPS, contract_boundary
from pepsy.optimizers import SweepOptimizer, MpsOptimizer, PepsOptimizer, SimpleUpdateGen
from pepsy.operators import rx, rzz, gate
from pepsy.tensors import (
    haar_random_state,
    ps_to_peps,
    ps_to_3dpeps,
    ps_to_mps,
    ps_to_ttn,
)

# Import advanced functionality from its owning namespace too.
import pepsy.bp as bp
from pepsy.tensors import SymMPS
from pepsy.vmc import TorchVMCDriver
```

When a leaf module is needed, import the new implementation path directly:

```python
from pepsy.optimizers.sweep.optimizer import SweepOptimizer
from pepsy.boundary.states import BdyMPS
from pepsy.operators.gates import rx, gate
```

Optimizer implementations are split into subpackages. Prefer public class
imports from `pepsy.optimizers`; use leaf paths such as
`pepsy.optimizers.mps.optimizer` only for implementation-level tests or
internal development.

Within implementations, import simple helpers from their owning modules:
`OneDMap` from `tensors.maps`, state constructors from `tensors.constructors`,
measurements and entropy from `tensors.observables`, `tn_norm` from
`tensors.contractions`, and backend configuration from `backends.config`.
Fitting, boundary sweeps, optimizers, and samplers also use these owning
modules directly. Internal consumers do not load `tensors.core` or invoke
its temporary global patch hooks.

`tensors.core` remains available to existing callers. Its contraction and
fidelity wrappers retain historical patch hooks for calls through that module.
For instrumentation of internal consumers, patch the owning module or the
consumer's imported name; a patch on the compatibility module is not a global
override. Prefer explicit `contraction_opt` or optimizer arguments where the
API supports them.

## Maintenance boundaries

1. Keep new packages green with public API tests.
2. Keep backend conversion and tensor validation under the new namespaces.
3. Keep the boundary subsystem together: states, sweeps, metrics.
4. Keep optimizer implementations under `pepsy.optimizers`.
5. Keep tensor implementations in maps, constructors, contractions, and
   observables; `pepsy.tensors.core` remains a compatibility aggregator.
6. Keep standard gate primitives separate from routing and tensor-network application.
7. Keep public namespace discovery lazy. `pepsy.experimental` provides
   additional discovery paths, not separate implementations. Optional
   dependencies do not determine stability; follow the [stability policy](../stability.md).

For changes to imports or ownership, run the public API and package-layout
checks. Include boundary and gate checks when those behaviors change:

```bash
pytest -q tests/test_public_api.py
pytest -q tests/test_package_layout.py
pytest -q tests/test_prepare_boundary_inputs.py
pytest -q tests/test_gate.py
```
