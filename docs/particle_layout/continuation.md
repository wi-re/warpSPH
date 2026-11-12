# Particle continuation adapters

## Contract and API

`MortonStepper` now admits the registered fixed-coefficient AB2–5, ABM2–5,
AM2–4 and BDF1–5 drivers, alongside its existing explicit RK, DIRK and coupled
tableaus. Multistep calls require `compatibleEnergy=False`. The periodic,
fluid-only, fixed-count, eager/native-RHS restrictions still apply. A complete
attempt, including every bootstrap stage, FD probe and renewed retry, keeps one
compute order. The caller's history is an input value and is never advanced by
a failed attempt.

`history=` accepts the library's `StepHistory` with no method-owned `context`.
Each entry's derivative is joined by its auxiliary state's UIDs; BDF state
snapshots are transformed independently and retain their own times. Contexts
used by variable-coefficient/NDF/other drivers are rejected because their
internal axes have not been audited. History capacity, membership, state/update
schemas, snapshot order and edge-field declarations are checked before sorting
or equations. A same-size foreign UID set is an error.

Returned state, errors, stages and history use the current call's input order.
`adopt_spatial_layout(result)` transforms accepted state, error and continuation
history into compute order. Retained result stages keep their evaluated order
and explicit UIDs. It still rejects numerical failure, quadrature and transition
payloads. Lists and pair fields retain their compute owner; a native historical
auxiliary tuple in another basis gets a real CSR/edge remap. Already matching
history uses read-only views without particle gathers or CSR rewriting. A real
layout transition allocates new row values, preserving old observations.

For direct multistep use, thread `accepted.history` into the next call:

```python
stepper = MortonStepper(get_scheme('ab3'))
result = stepper(state, dt, config=config, schemeConfig=scheme_config,
                 history=history)
# Error acceptance, hooks and output consume result first.
accepted = adopt_spatial_layout(result)
state, history = accepted.state, accepted.history
```

The generic integrator runtime can use its existing acceptance hook:

```python
from warpSPH.evaluation import MortonStepper, adopt_spatial_continuation
from warpSPHIntegrators import get_scheme
from warpSPHIntegrators.runtime import solve

stepper = MortonStepper(get_scheme('dormandPrince'))
run = solve(stepper.as_scheme(), state, t_end, native_rhs, dt=dt,
            config=config, schemeConfig=scheme_config,
            continuation=adopt_spatial_continuation)
```

`as_scheme()` preserves registered tableau/error/dense-output metadata and
requires the matching native RHS, keyword configuration and
`compatibleEnergy=False`. The runtime sees ordinary numerical state/derivatives;
its accepted `Continuation(state, history, prior_step)` is transformed together
after error control, events, dense samples and callbacks. Callback/result stages
are not rewritten. Numerical history and raw FSAL memory survive the runtime's
**in-memory** checkpoints, including its owned snapshots. This is distinct from
the frontend HDF5 state format.

## Raw derivatives and FSAL

Legacy SPH finalization replaces the last weighted `dudt` with a step-average
diagnostic rate. That is unsafe as a retained Adams derivative; for Adams it can
even overwrite an older weighted history term. The opt-in
`CompSPHSystem.retainStageDerivatives` flag prevents that replacement and follows
stage clones. The multistep adapter and runtime-scheme view set it privately.
The default input-order runner and ordinary direct tableau diagnostics retain
their previous behavior. Endpoint-only implicit finalization is normalized into
the same SPH last-stage carry/switch hooks, with compatible energy rejected when
there are no RK weights. No integration coefficients or SPH equation change.

Explicit FSAL `priorStep=` is an additional opt-in. Both `StageResult` and legacy
`(update, aux)` input forms are accepted; non-FSAL and implicit reuse are rejected.
Actual reuse requires a spatial endpoint stamp for the same method, time, exact
dt and configuration, fixed support, `NoneSwitch`, native thermal integration,
current CRK viscosity gradient, and unchanged endpoint particle/global fields.
Configuration tensors use identity/version/shape/dtype/device; the two admitted
Warp parameter structs are described by all their declared scalar fields.
Unknown mutable configuration disables reuse. Physical edits, changed controls,
dt changes (including terminal truncation by an ulp), support solves, viscosity
switches and compatible energy trigger a fresh first-stage evaluation.

The raw endpoint derivative is captured before finalization in separate metadata,
with its own UID owner. Reuse never mistakes a step-average diagnostic `dudt` for
the endpoint thermal derivative. Historical stage observations stay intact.
Supplying `history=` alone never enables reuse. No automatic FSAL reuse was added
to the frontend runner or CRK/Spheral comparisons.

## Frontend runner and persistence

Only the Morton route now threads multistep history after accepted adoption;
`ctx.scratch['stepHistory']` exposes its next continuation. An ordinary post-step
hook edit/replacement of particle state or numerical configuration restarts
history conservatively; an observation-only hook does not. Detection uses host
identity/version metadata without new device reads. Unsafe `.data` writes that
bypass tensor versioning are outside that mutation contract. Constant-coefficient
drivers retain their existing dt-change startup policy.

The current HDF5 state checkpoint contains particle state, not integrator history.
The Morton runner rejects multistep `resumeFrom` explicitly rather than silently
claiming uninterrupted history. Multistep history serialization and additional
method-owned contexts remain separate work. One-step UID state restarts remain
supported. Boundaries, ghosts, sources, topology changes, particle-valued
tolerances/preconditioners, graph execution and implicit differentiation still
need their own adapters/qualification.
