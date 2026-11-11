# Native frontend — start here

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).

## Baseline

Use local **main** in the canonical checkouts, then branch for new work.

| Repository | Checkout | Implementation checkpoint |
|---|---|---|
| Frontend | `/home/lu26029/dev/warpSPH` | `f3bbca40` (subsequent plan-only commits do not change implementation) |
| Core | `/home/lu26029/dev/warpSPHCore` | `02dfc28` |
| Boundaries | `/home/lu26029/dev/curvatureBoundaries` | `b87cd8e` |
| Integrators | `/home/lu26029/dev/warpSPHIntegrators` | `33df9b9` |
| Plotting | `/home/lu26029/dev/warpSPHPlotting` | `05caeb3` |
| Remote | `/home/lu26029/dev/warpSPHRemote` | `531547e` |

All checked-out active codex branch tips were already included in these integration
lines. Core main includes the precision work `c2b8aaf`. Historical dirty worktrees,
notebooks and parked experiments remain intact. No push or GPU queue is pending
from this consolidation. Inspect current status/processes before starting work.

## Next action

Implement [fast analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
Start with one existing analytic delta-SPH consumer: trace its actual geometry
backend and consumed channels, connect the qualified fast modern path, and
compare identical inputs before changing any wall closure. Complete each changed
operator's VJP and JVP before tuning or extending another consumer.

The runner admits analytic walls for deltaSPH, iisph, dfsph, dfsphPredictor and
dfsphShift. ACSPH and compressible consumers need integration. Local boundary
VJPs do not establish simulation AD: the I8 analytic aggregate rejects live pose
in reverse/JVP. Legacy raw-FP32 disk/box tables retain explicit accuracy limits.
Read the plan's acceptance criteria; no new default or stabilization is implied.

## Read when needed

- [ACSPH baseline and numerical caveats](ACSPH_PLAN.md).
- [Derivative scope and solve restrictions](NATIVE_MESHLESS_SOLVE_AD_PLAN.md).
- [Inverse-task blockers](NATIVE_INVERSE_VALIDATION_PLAN.md).
- [Compressible wall controls and bow-shock failure](COMPRESSIBLE_WALLS_PLAN.md).
- [Boundary library plan](../curvatureBoundaries/NATIVE_PORT_PLAN.md).

Read `CLAUDE.md` and applicable `AGENTS.md`. Python is
`/home/lu26029/miniconda3/envs/warp/bin/python`; CUDA needs execution outside the
narrow sandbox. Disposable probes start in `/tmp`; research/evidence belong in
`/home/lu26029/dev/warpSPHDevelopment/`, not maintained checkouts. Use progress,
watchdogs and VisPy/viewer output for substantial trajectories; GPU jobs serial,
performance measurements isolated. Preserve complete histories for restart tests.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md) preserve the pre-condensation documents at frontend `f3bbca40`.
Use current plans for instructions and frozen run manifests for exact reproduction.
