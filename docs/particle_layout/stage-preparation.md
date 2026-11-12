# Stage preparation

## Default compatibility fixes

Structured RHS construction now retains the original linear callback, preserving
identity and standard pickle for previously pickleable RHS objects. Drivers resolve
scoped linear accessors only inside an enabled resource session. Resolve accessors
inside that session; an accessor resolved before enabling resources remains the
original callback. Semilinear synthesis scopes its internal operator calls at
invocation. Explicit combined callbacks remain responsible for their own internals.

The disabled RHS/stage path bypasses the additional scope context manager. No
resource tensor operations, coefficient changes or extra equation evaluations are
introduced when management is disabled.

Real CompSPH implicit inputs also exposed a pre-existing `None - None` error in
integrated-field residual subtraction. Optional inactive integrated fields now
remain `None`, consistent with flattening and norms. Asymmetric activation raises
a field-specific layout error; changing the active vector layout within a solve
is unsupported. Ordinary active-field subtraction is unchanged.

## Simulator preparation seam

`modules/compressibleStage.py` owns the existing order of wall setup, stage-list
selection, support solve and pair-list validation. Both CompSPH and CRKSPH use it.
Without a resource session it runs where the old RHS preparation ran, including
the original support retry and compatible-energy replay behavior.

With `CompressibleSpatialResources`, `CompSPHSystem.preprocess` prepares the stage
before the equation callback. That callback consumes the result from this same
input exactly once. Support is recomputed for every numerical evaluation; it is
not cached by time or stage number. Wall support clamping and physical equations
remain downstream, in their original order. Aux remains `(adjacency, state)`.

For JFNK, residuals, FD probes and line-search trials clone particle scratch and
use independent PairWork, restoring the nonlinear input on scope exit, including
exceptions. A linearization pins its list independently for each stage path.
If support/position coverage requires a replacement list, preparation raises
`ResourceInvalidated` before evaluating physical equations. No GMRES basis is
continued after renewal. A later converged-stage materialization supplies the
aux/state used by the existing finalizer.

```python
import torch
from warpSPH.evaluation import CompressibleSpatialResources
from warpSPHIntegrators import get_scheme
from warpSPHIntegrators.solvers import JFNKSolver

# Eager list mode; implicit compatible-energy quadrature is not supported.
schemeConfig.compatibleEnergy = False
resources = CompressibleSpatialResources()
with torch.no_grad(), resources.session():
    result = get_scheme('Backward Euler (implicit)')(
        state.initializeNewState(), dt, stepFunction,
        solver=JFNKSolver(matvec='fd'), config=config, schemeConfig=schemeConfig)
```

On `ResourceInvalidated`, the caller must discard the complete numerical attempt,
renew coverage and retry from owned input. This adapter deliberately does not
advance time, automatically retry, infer acceptance or publish physical effects.
An optional `observe(request, prepared)` callback is diagnostic and reads
speculative evaluations, not accepted steps.

The adapter requires the integrator worktree's optional resource API. Imports are
lazy so ordinary frontend simulations still work against integrators 0.7.0.

## Explicit limits

This first adapter supports eager fixed-layout CompSPH/CRKSPH and FD-JFNK.
Implicit compatible-energy quadrature, non-summation CRK evolution and external
source transactions are rejected. Grid support solves/in-place graph lists are
rejected in the resource session. Exact-JVP preparation and implicit AD/frozen
support derivatives remain unqualified and fail explicitly. Explicit RK retains
its usual compatible-energy shared work and replay route.

Particle sorting, ID/layout epochs, ghost/boundary remapping, accepted adoption
in the frontend runner, canonical export, population changes and graph enablement
remain subsequent gates. The generic integrator's synthetic AD/history/adoption
checks do not establish those application capabilities.
