# Native inverse-simulation validation — 10 November 2026

Separate practical follow-up to the qualified native AD port and timing audit.
Work in the existing isolated paired codex/native-meshless-solve-ad worktrees.
Frontend baseline 36b524dd, Core 0ad1b0b, boundaries 5ac7bf1. Preserve Focus,
unrelated checkouts, numerical defaults and sealed receipts. No merge/push.

| Phase | State | Scope / evidence required |
|---|---|---|
| I0 harness/reference | In progress | Read diffSPH inverse setup; audit actual differentiable public step, EOS, integration/search, boundary and media paths; register sources/controls. |
| I1 compressible gradients | Pending | Real CompSPH trajectories at useful sizes, independent directional derivatives for initial positions, mass and gamma; fixed-step/selected-branch semantics, fresh topology per evaluation. |
| I2 inverse tasks | Pending | Separate identifiable recovery tasks for positions, total-mass-constrained positive masses, gamma; joint task only after separate checks. Held-out times/observables, useful loss reduction, physical constraints and conservation. |
| I3 practical scaling | Pending | Particle/horizon ladder with real CSR search, forward/backward wall/GPU time, memory/checkpoint cost, repeatability and occupied-device caveats. |
| I4 fixed obstacle | Pending | Dam-break horizontal obstacle placement, fixed geometry/volume, stationary energy accounting; verify shape/pose gradient, genuine dissipated energy and an independent placement control. |
| I5 moving obstacle | Pending | Bounded floor motion after fixed placement qualifies; include actuator work/constraints and independent trajectory directions. |

User decision: fixed placement first, then motion. Do not score low kinetic
energy alone as dissipation; retain gravitational/internal/compressibility and
wall-work budgets. Do not let optimizers win via mass loss, particle overlap,
unphysical gamma or actuator energy extraction without accounting for it.

Run sources/probes start in /tmp. Retained research goes to the independent
native-backend research Git; evidence to explicit external experiment directories.
GPU work is sequential under /tmp/warpsph-gpu-coordination/gpu.lock; inspect
occupancy and leave peers alone. Real validation trajectories have progress,
video/visual inspection and viewer registration where long; tightly repeated
short optimization evaluations may omit individual videos, with this exception
stated and target/initial/final trajectories recorded. Keep timing separate from
media/registration overhead. Do not detach continuous geometry or use a toy RHS.

Progress and exact blockers/checkpoints belong in NATIVE_INVERSE_VALIDATION_HANDOFF.md.
