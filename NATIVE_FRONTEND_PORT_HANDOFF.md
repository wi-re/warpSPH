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
operator's VJP and JVP before tuning or extending another consumer. The first
[polygon delta-SPH slice](docs/native_analytic_boundary_ad_2026_11_11.md) is now
implemented. The [active-contact/body-load follow-up](docs/native_analytic_impact_ad_2026_11_11.md)
also repairs input-order moving-body restart. Direct FP32 differences remain
unresolved; common-input all-FP64 reference checks pass. Qualify existing
IISPH/DFSPH consumers and closures individually before ACSPH.

The [bounded CUDA edge-group change](docs/native_edge_group_performance_2026_11_11.md)
halves the measured FP64 square-case native step cost while preserving both
precision trajectories byte for byte. CPU retains its original schedule.
Remaining analytic cost and larger-workload capacity/scaling are still open.
The [cooperative quadrature iteration](docs/native_edge_quadrature_performance_2026_11_11.md)
adds a further 22% FP64 post-impact gain (30.19→23.47 ms), with FP32 throughput
unchanged and identical trajectory bytes. FP32 preparation/launch work and
larger-workload capacity are the next bounded performance targets.

The [FP32 preparation follow-up](docs/native_fp32_preparation_performance_2026_11_11.md) removes duplicate within-stage preparation,
reducing fully native FP32 post-impact cost 17.53→15.44 ms with exact complete
trajectory bytes and retained products/replay/restart. User target is now genuine
FP32 execution: no FP64 except isolated justified special arithmetic (FP64 or
dual-FP32). Existing mixed Scene/frontend arithmetic does not meet it. Qualify
channel/closure dtype changes, then geometry/topology/contact, before broader
consumer extensions; retain precision restrictions and unchanged error budgets.
The first [FP32 continuity closure](docs/native_fp32_continuity_2026_11_11.md)
passes strict FP32 primal/VJP/JVP and local references; the complete pipeline is
still mixed. Use the [controlled tank/moving-square metrics](docs/native_controlled_wall_metrics_2026_11_11.md)
as the primary precision comparisons; prior/current FP32 and matched FP64 agree
closely on balance, residual motion, density and loads, with half-dt controls.
User clarification: sensitive dam-break particlewise separation is diagnostic,
not an accuracy rejection gate. Retain it as a behavior/performance stress test;
no universal accuracy or separate continuity speedup is claimed.

The [FP32 wall-pressure closure](docs/native_fp32_pressure_2026_11_11.md)
now completes its local primal/VJP/JVP, clamp-tie and changed-input graph checks,
with 36 focused CUDA checks and installed no-Warp gates per precision. Controlled
tank/moving-square metrics remain close; the FP64 control stays byte-identical.
Pressure arithmetic removes its FP32-to-FP64 promotions, while mixed aggregate
inputs, remaining closures and geometry/contact still need conversion. The small
whole-step effect is not a general speedup claim.

The [FP32 production viscosity checkpoint](docs/native_fp32_viscosity_census_2026_11_11.md)
retains mirror/coverage closures and live coefficients; its complete-path census
provides the frozen baseline for the next operator.

The [FP32 box-distance and logical-mask follow-up](docs/native_fp32_box_distance_2026_11_11.md)
qualifies nonperiodic native polygon BoxRep distance/normals with live query,
pose and bounds, selected first-order VJP/JVP and changed-input local graph replay.
Box lowering/cache now preserve live bounds; `wall.near` stays boolean. Final gates
pass 68 CUDA / 64 installed CPU checks per precision (four CUDA-only skips).
Matched final tank/moving-square cost falls 11.659→10.594 / 12.167→10.583 ms;
physical metrics and unchanged FP64 frozen controls are retained. Two-step FP64
arithmetic calls fall 1,052→572 and measured add/multiply/FMA thread instructions
6.31M→4.87M. Total FP64-related tensor casts rise 412→436 due to tiny per-body
entry downcasts, while converted components fall 672,304→587,952. Complete FP32
remains open: typed body/kinematics/aggregate interfaces and precision-preserving
native sums/topology/search are next. CPU hidden-hypot promotion and subnormal
Jacobian failures are retained rejected controls. Full changing-bound aggregate
capture, higher-order AD and broader representations remain unqualified.

The [typed rigid-frame follow-up](docs/native_fp32_rigid_frame_2026_11_11.md)
keeps native nonperiodic box binding/kinematics in FP32 and shares the live stage
frame. It passes 75 CUDA / 70 installed CPU checks per precision, five CPU skips.
Two-step casts fall 436→296, FP64 arithmetic tensor calls 572→338 and measured
add/multiply/FMA thread instructions 4.87M→4.28M. Tank metrics are unchanged;
moving-square density/load differences remain small versus FP64 timestep controls.
Paired tank cost is unchanged; moving steps improve only about 1–2%. Contact and
topology retain explicit FP64 interfaces; attached contact rotation conversion is
qualified. Next remove aggregate-output/hydrostatic interface round trips, then
qualify remaining frontend/contact and precision-preserving native sums separately.

The runner admits analytic walls for deltaSPH, iisph, dfsph, dfsphPredictor and
dfsphShift. ACSPH and compressible consumers need integration. Short polygon delta-SPH checks repair the original I8 live-pose rejection; they
do not establish long-horizon simulation AD or physical inverse-design validity. Legacy raw-FP32 disk/box tables retain explicit accuracy limits.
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
