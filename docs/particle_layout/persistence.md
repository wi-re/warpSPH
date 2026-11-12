# Coverage renewal and UID persistence

## Coverage and the nonlinear solver

`MortonStepper` selects one compute order before the attempt loop. For implicit
steps, each attempt gets fresh copies of incoming physical fields and fresh
integrator/solver/stage scopes. The previous Newton iterate, residual, GMRES basis,
line-search state and pair work are never retry inputs.

An optional list builder is threaded through stage preparation and the existing
Owen, Monaghan, NumberDensity and NoScheme support dispatch. The native callback
is retained when this option is absent. The support equations, convergence tests
and physical supports are unchanged. With resources enabled, incoming geometry
is checked before support iteration, and the support solver's existing peak
checks use the same candidate builder. A list admitted for an evaluation remains
fixed; insufficient coverage raises before equation evaluation/materialization.

A proposal owns its stage path, UIDs, anchor positions, previous radii, required
supports, motion budget and evaluation purpose. It retains search evidence rather
than the failed numerical state. Each coupled stage has its own envelope. For
anchor positions a and current positions x, let delta be the largest particle
motion under the domain's minimum-image metric. Candidate radii satisfying

    R_i >= h_i + 2 delta

contain every required super-symmetric pair by the triangle inequality. Existing
radii preserve all previously covered evaluations. Renewal builds from the same
anchors with `1.25 * max(previous_radii, required_supports + 2 delta)`; 25% is
search headroom, not a physical support multiplier. Physical h is recomputed for
each residual/probe/trial. Candidate radius data is held separately from h.

Only `CoverageInvalidated` carrying such a proposal triggers automatic renewal.
An unrelated `ResourceInvalidated` still propagates. Invalid/non-finite probe
geometry cannot generate an envelope. Exhaustion raises `CoverageRetryExhausted`
with the last proposal and number of complete attempts. Failed attempts publish
no input cache/state and perform no runner hooks or output.

The default budget is two renewals, configured by `CaseSpec.coverageRetries`,
`--coverageRetries`, versioned `simulation.coverageRetries`, or direct
`MortonStepper(max_coverage_retries=...)`. Zero performs one attempt and reports
coverage loss. The accepted spatial context records `coverage_renewals`; runner
rows expose `coverageRenewals`. Adoption preserves that count and the list/anchors.
Retry time is inside the integrator-step timer. Layout adoption is separately
measured and also included in `stepTime_ms`.

This is complete-step restart, including earlier stages, rather than restarting
only the affected linearization. Differentiable implicit support/exact JVP,
preconditioners, custom RHS and persistent solver memory remain excluded.

## Trajectories and state files

`storeMode='trajectory'` now accepts the Morton option. Its version-1 UID schema:

- Stores an ascending, fixed `combinedUIDs` roster in int64, plus full-width UID
  subsets, provenance IDs and the original UID counter. Float data keeps the
  configured precision. The legacy input-order writer retains its prior format.
- Gives each frame a hard link from `frameUIDs/frame_...` to the roster, without
  duplicating that array. Membership/count changes are rejected before frame data
  is created; topology events need a later schema.
- Labels frame field groups as `particle` or `global`. Declared particle columns
  follow UID order; global vectors stay global even when their length equals N.
  Extra field axes/order cannot change after the header. Changes to static
  masses/materials/kinds/provenance require an explicitly declared frame column.
- Canonicalizes every requested stage independently, including updates, state,
  CSR rows/reference indices, anchors and edge values. Observation readers retain
  UID64, declared field axes and numeric stage order beyond stage 9.

Scalar extras are allowed; unlabelled arrays/nested extras and attempts to replace
layout metadata are rejected. Full state files also record the layout version,
scheme, domain, precision and UID counter. The general frame reader understands
these metadata arrays instead of interpreting them as user scalar sentinels.

Trajectory columns remain selected observations. They are not complete solver
continuation checkpoints; use `storeMode='states'` checkpoints for restart.

## Checkpoint continuation

`resumeFrom` in Morton mode accepts version-1 UID-layout state files. Before output
creation it checks the format, scheme, domain, precision, unique roster, sampled
static particle fields, positive supports, finite particle data and UID counter.
It restores all saved physical/history fields and time, then clears adjacency,
layout, grids, pair work and rerun state. The first resumed step sorts and builds
fresh resources. No pointer/version fingerprints or Krylov memory are restored.

The normal case configuration must still describe the same physical problem;
these checks do not compare every numerical parameter. Case-owned metadata still
uses `restoreCheckpoint`, with UID-aware hooks. External source/boundary inputs
remain unsupported. Old unmarked state files and trajectory files are not admitted
as Morton continuation checkpoints by this adapter. Legacy input-order resume
behavior is unchanged.
