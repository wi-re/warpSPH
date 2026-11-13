# Native frontend — start here

Updated 13 November 2026. Index: [PLANS.md](PLANS.md).

## Baseline

The starting consolidation baseline is below. Active qualified work continues
on the canonical `codex/analytic-boundary-ad` branches; do not restart this task
from main over those changes. Fresh unrelated work starts from local main.
No main merge or push was requested.

| Repository | Checkout | Implementation checkpoint |
|---|---|---|
| Frontend | `/home/lu26029/dev/warpSPH` | `f3bbca40` (starting checkpoint; current changes are qualified below) |
| Core | `/home/lu26029/dev/warpSPHCore` | `02dfc28` |
| Boundaries | `/home/lu26029/dev/curvatureBoundaries` | `b87cd8e` |
| Integrators | `/home/lu26029/dev/warpSPHIntegrators` | `33df9b9` |
| Plotting | `/home/lu26029/dev/warpSPHPlotting` | `05caeb3` |
| Remote | `/home/lu26029/dev/warpSPHRemote` | `531547e` |

All checked-out active codex branch tips were already included in these integration
lines. Core main includes the precision work `c2b8aaf`. Historical dirty worktrees,
notebooks and parked experiments remain intact. No push or GPU queue is pending
from this consolidation. Inspect current status/processes before starting work.

## Current FluxBridge checkpoint and next action

Construction uses `fluxbridge.SceneBoundary` with explicit backend and the
previous polygon/table matrix, including mixed execution stacks. Exact layout/
checkpoint allowlists accept only the old provider and
`SceneBoundary.provider_type()`. Scene/Body, representations, poses and rigid
kinematics remain maintained and independent of solver schemes. The exact
boundary pin is `9a144db54f3cad35faefa5bfb20731d167517a3d`, descended from the
original `5a90e20517e8970e3a6b19ae04ea7411a512ece3`.

Qualified canonical evaluation: native/native 2D, one representation per body,
up to 64 stationary nondynamic bodies, nonperiodic, fixed local shape, explicit
support and C2/C4. Boxes qualify in their existing FP32/FP64 process policy.
Strict convex SurfaceRep single loops (4–64 vertices) qualify in FP64 execution,
including mixed box/surface groups. Source vertex dtype is preserved.

| Shared contract | Ported / retained |
|---|---|
| Density | Projection entries use canonical W; delta-SPH uses canonical completeness and retains continuity evolution. |
| Pressure | Canonical lambda/G/Cov and frame contractions in all five entries; scheme pressure laws/contact remain unchanged. |
| Viscosity | Canonical physical Laplacian/first-order products feed unchanged mirror closure, common-support normalization, coefficients, masks and reactions. Morris remains separate. |
| Extras | Canonical normalized cover/first moment in the eligible wall stage; W⁵ and Scene cone-area/extrema contact geometry remain explicit retained requests. |
| Lifecycle / AD | Owned first-order x/h/pose snapshots, geometry versions, exact per-loop capacity, combined budgets, per-body cache/rebuild, copies and complete history/body restart. |
| Capture | Warmed fixed-input components with owned per-query/body decisions and recovery; whole-step capture retains Scene and existing free-slip restrictions. |

All bodies must qualify together and preserve Scene/load order. A shape change
rebuilds only that local workspace. Copies/restart clear caches. Empty profile
requests omit all coefficient plans; pure consumers and disabled/zero/no shifting
skip W⁵, while Sun/Michel/implicit fallback preserve it. Eager `check_status()`
removes the unused successful pair count; recorded components still own status
and overflow-count snapshots. Isolated pre-narrowing Laplacian activity retains
coverage failures; ordinary arithmetic precision is unchanged.

**Current blocked FP32 geometry contract:** surface frame/topology/output storage
is FP64 while legacy edge arithmetic follows the FP32 process.
`SceneBoundary.execution_dtype` now reports it independently. Existing compact
FP32 polygons quantize geometry/topology together. FP64 selection from output
dtype would promote execution; selecting compact FP32 would replace topology.
FP32 surfaces and wider FP64 box queries under an FP32 process therefore retain
Scene explicitly. Conditioned triangles keep their existing specialized guard/
fallback. Concave/open/multiple loops, >64 vertices/bodies, live shape, other
representations, moving/dynamic and periodic/table scopes remain retained.

Next define and qualify a canonical native contract separating topology geometry/
queries from execution precision, preserving the current mixed policy, then
migrate FP32 surfaces through the same five-entry matrix. This is the gate to the
next shared frontend step. Do not remove conditioning, promote execution or
change topology implicitly. Projection motion remains rejected until its own
physical coupling is implemented; porous pressure coupling stays separate.

Latest CPU regression:104 passes/28 skips FP32,123/9 FP64 (132 total). CUDA:
108/23 FP32,128/3 FP64 (131 total). The matrix includes full particle/history/body
restart across all five entries, plus 3/64-body components and four static-motion
rejections. Surface FP32 entries verify retention; surface FP64 entries verify
canonical selection. Actual trajectory controls: CPU 4 passes/2 surface skips in
FP32,6 passes in FP64; CUDA 6 FP64 passes, including both new surface closures.
Surface edge/vertex conventions, units, masks, reactions, local products and
component replay/recovery pass in the qualified scope. All 60 original primal
sources stay byte-identical; Core remains clean eea63bdb. No installed-wheel,
whole-step graph, long-horizon inverse or throughput claim is added.

The original two-box zero-pressure FD miss was a max(P,0) branch tie on both
providers; common rounded positive-pressure fixtures retain the original
budgets. Failed screens remain. Surface scaling uses an exact binary scale for
FP32-stored vertices, rather than treating a rounded new shape as an exact
homothety. The initial surface prototype incorrectly inferred execution from
FP64 storage; it is rejected for FP32. Current receipts:
`reports/fluxbridge-convex-surfaces/`; earlier status/body-stack/static-group and
shared-contract reports remain. Core's prior 521.91s build and the earlier small
warm-overhead screen are historical separate measurements, not new speed claims.

Use the maintained [analytic boundary guide](docs/analytic-boundaries.md) for
current precision/AD contracts and [artifact locations](docs/development-artifacts.md)
for research receipts. Worklogs and dated qualification reports live externally.

The [launch phase/provider accounting](../warpSPHDevelopment/core/experiments/native-launch-phase-attribution/2026-11-12-r1/analysis/REPORT.md)
separates numerical work from the earlier benchmark helper: moving FP32 has 957
numerical launches (883 Torch, 74 custom), plus 59 Torch launches/13 host readbacks
for the helper's status check inside the old timing windows. Kernel/provider and
copy/rebuild tables are external. No numerical source or guard changed.

The [within-stage viscosity change](../warpSPHDevelopment/core/experiments/native-wall-stage-sharing/2026-11-12-r1/REPORT.md)
removes duplicate mirror closures from load booking: moving FP32 numerical
launches 957→883 and host readbacks 10→6; FP64 launches 1508→1226. Frozen
stages keep fresh loads. Isolated moving FP32 medians improve 4.4% at 960
particles and 10.2% at 61440; local products, replay/rebuild/restart and installed
no-Warp controls pass. See the [performance plan](PERFORMANCE_SCALING_PLAN.md)
for remaining contact/channel and preparation/contraction fusion work.

The [compiler screen](../warpSPHDevelopment/core/experiments/native-wall-torch-compile/2026-11-12-r1/REPORT.md)
fuses the fixed-shape load contraction (18→8 kernels/call) with CUDA graphs
disabled. Its small explicit JVP adapter passes dynamic products/restart, but
helper-only compilation makes the measured whole step slower (8.37→8.67 ms).
Keep defaults unchanged; next test larger connected tensor regions. Details,
large-screen failures and all compiler controls are external.

The [regional graph screen](../warpSPHDevelopment/core/experiments/native-wall-regional-graphs/2026-11-13-r1/REPORT.md)
qualifies fixed load and pressure/load regions with explicit first-order AD,
changed-input/rebuild/restart and graph recreation in both precisions. The larger
region submits 76 kernels through two graphs, retaining all 883 device nodes and
adding 20 copies per step. Load-only full-step timing is flat; pressure/load gains
are small and order-sensitive (~2% pooled at N960, ~0.7% at N61440 FP32). Keep the
adapter in research; combine larger fused tensor regions with fewer staging
boundaries. Geometry/coverage checks remain outside capture; guards are unchanged.

The [second Warp primal pass](../warpSPHDevelopment/core/experiments/warp-wall-load-poc/2026-11-13-r2/REPORT.md)
supports 2D/3D force and torque with vector-shaped inputs and configurable blocks.
Pressure is evaluated once per particle/body; single mode keeps one launch, tiled
mode uses two for larger inputs. Primal/metadata/stream checks pass unchanged
budgets. N61440 FP32 tiled helper ~98/97 µs in 2D/3D, with ~6 µs device work;
small single-mode helpers ~79/80 µs. Large single-block regressions remain visible.
This frozen Warp study is primal-only; maintained native AD/runtime integration
is described below. General 3D geometry integration remains pending. FP32 PTX has no FP64 arithmetic/FMA; report corrects the first
proof's unsupported fusion-option name. Defaults and geometry guards are intact.

The [equivalent native primal](../warpSPHDevelopment/core/experiments/native-wall-load-poc/2026-11-13-r1/REPORT.md)
now implements the same 2D/3D single/tiled loads with C++ metadata guards and fresh
owned outputs. Primal checks pass unchanged; FP32 N960 single ~9/10 µs and N61440
tiled ~13/13 µs (2D/3D), versus Warp ~79/82 and ~101/101 µs. GPU time is similar;
the Tensor binding removes most interop cost. Native-only launches pass with Warp
imports blocked; installed-without-Warp is untested. Keep this research primal
separate as historical primal evidence. The maintained
[native load integration](../warpSPHDevelopment/core/experiments/native-wall-load-ad/2026-11-13-r1/REPORT.md)
now adds explicit 2D/3D first-order products and selects native CUDA for eligible
ordinary delta-SPH load booking. Torch remains the parity implementation; no new
Warp contraction is maintained. Local products, replay/rebuild and short complete
restart pass in both precisions. Moving FP32 numerical launches fall 883→797 and
N960 isolated step cost 8.253→7.928 ms; coverage readbacks remain. See the
[API guide](docs/analytic-boundaries.md#fused-pressure-and-body-loads) for contracts
and the performance plan for retained controls and remaining limits.

The [shared planar frame integration](../warpSPHDevelopment/core/experiments/native-rigid-frame-fusion/2026-11-13-r1/REPORT.md)
follows the same measured Warp primal → native → complete first-order AD workflow
across aggregate/contact/drift/viscosity preparation. Explicit typed nonperiodic
CUDA Scene frames use a native bundle with Torch parity; default/CPU/periodic
owner paths remain. FP32 numerical launches 797→719, N960 7.951→7.556 ms; larger
case gain ~1.5%. Local products and complete short restart pass; component installed
CPU/CUDA launch/import checks remain separate from full-stack qualification.
The [selected-wall contact contraction](../warpSPHDevelopment/core/experiments/native-contact-fusion/2026-11-13-r1/REPORT.md)
now completes the same workflow with native 2D/3D primal/VJP/JVP and Torch parity.
The planar nonperiodic owner preserves geometry/coverage checks and the impulse
law; broader storage/periodicity paths retain their existing precision contracts.
FP32 numerical launches 719→685, final contact 147→113; N960/N61440 isolated steps
7.515→7.400 / 8.039→7.833 ms. All 101 operator and 87 integration checks per
precision pass, including complete restart. Installed frontend-component checks
with Warp blocked are separate from full-stack native-wheel qualification.
The [wall-continuity contraction](../warpSPHDevelopment/core/experiments/native-wall-continuity/2026-11-13-r1/REPORT.md)
now consumes the same live G/frame channels with native first-order products and
Torch parity. Three calls drop 39→3 launches; FP32 numerical work 685→649 and
N960/N61440 steps 7.426→7.369 / 7.977→7.849 ms. Matched all-FP64 controls,
replay/rebuild/complete restart and installed component checks pass. FP64 keeps
its guarded-normal formula; FP32 adds no wider/paired arithmetic.
The [complete mirror-viscosity stage](../warpSPHDevelopment/core/experiments/native-wall-viscosity-stage/2026-11-13-r1/REPORT.md)
now removes the surrounding scaling, initialization, accumulation, masking and
coverage-op storm, with live strided normals and complete native first-order
products. FP32 viscosity 90→26 launches (84→16 Torch); numerical step 649→585,
readbacks six→four. N960/N61440 FP32 steps 7.496→6.973 / 7.887→7.384 ms; matched
FP64 controls improve too. Fields/poses/loads match exactly in short controls;
183 operator +87 integration checks pass per precision. FP32 codegen has zero
FP64 operations/conversions across 11 variants. Keep installed component and full
native-wheel qualification separate. Audit drift producer scope/geometry packing
before more isolated contraction ports.

The earlier [precision scaling study](../warpSPHDevelopment/core/experiments/native-precision-scaling/2026-11-12-r1/REPORT.md)
found the coverage host boolean blocking whole-step capture. Coverage now reduces
on device and fixed-input replay defers its error check. Whole-step qualification
exposed later static-tank replay divergence and moving-body validation failures;
complete analytic free-slip step capture remains explicitly rejected. Trace state/
pose ownership and qualify every accepted replay before graph timing. Failed
controls are retained; no guard bypass or graph speedup is claimed. FP64 has
additional generic distance launches as well as higher device cost.

Implement [fast analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
Start with one existing analytic delta-SPH consumer: trace its actual geometry
backend and consumed channels, connect the qualified fast modern path, and
compare identical inputs before changing any wall closure. Complete each changed
operator's VJP and JVP before tuning or extending another consumer. The first
[polygon delta-SPH slice](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_boundary_ad_2026_11_11.md) is now
implemented. The [active-contact/body-load follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_impact_ad_2026_11_11.md)
also repairs input-order moving-body restart. Direct FP32 differences remain
unresolved; common-input all-FP64 reference checks pass. Qualify existing
IISPH/DFSPH consumers and closures individually before ACSPH.

The [bounded CUDA edge-group change](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_group_performance_2026_11_11.md)
halves the measured FP64 square-case native step cost while preserving both
precision trajectories byte for byte. CPU retains its original schedule.
Remaining analytic cost and larger-workload capacity/scaling are still open.
The [cooperative quadrature iteration](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_quadrature_performance_2026_11_11.md)
adds a further 22% FP64 post-impact gain (30.19→23.47 ms), with FP32 throughput
unchanged and identical trajectory bytes. FP32 preparation/launch work and
larger-workload capacity are the next bounded performance targets.

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic. Ordinary stable FP32 is
the default for fluid interactions and bookkeeping. Paired/high/low arithmetic
is an absolute exception requiring a demonstrated application-level need.
Adversarial cancellation/overflow documents limits or guard routing; it does not
decide precision feasibility or justify wider defaults. FP64 is a finite-precision
accuracy control, not a bitwise target. Judge equations, representative physical
errors/conservation, AD consistency and measured cost.

Current [density](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_density_2026_11_12.md),
[velocity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_velocity_2026_11_12.md) and
[pressure](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_pressure_2026_11_12.md) **2D FP32** row reductions
use ordinary balanced additions over disjoint blocks of eight. No high/low
arithmetic remains in those normal fluid reductions. Primal, VJP/JVP, independent
differences/transposes, selected graph replay, rebuild and complete restart pass:
693/716 production CUDA and 672/695 installed CPU checks in FP32/FP64, with
26/3 and 47/24 declared skips out of 719. Native execution, import freedom and
installation without Warp are separately checked. Normal physical/AD budgets and
runtime guards are unchanged. Existing exceptional nonfinite/overflow replay
remains a robustness contract; other dimensions remain an implementation gap
pending their own qualification, not evidence that FP32 is unsuitable.

The [load-bookkeeping follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_loads_2026_11_12.md)
uses ordinary FP32 multiply/subtract/reduce operations for all-FP32 inputs on
the qualified native polygon route. Wider live inputs promote the calculation;
other geometry routes retain their protected load precision. Force/torque signs,
pressure/viscous separation, stage timing and impulse exclusion are unchanged.
Independent load products, live dynamic-body trajectories and complete restart
pass. No paired or wider load accumulator was needed. The 1000-step prescribed
moving-square load difference from previous FP32 is 4.21e-9 RMS, versus a 2.99e-3
FP64 timestep effect. Whole-step ABBA changes remain within about ±0.5%.

The [aggregate path](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_aggregate_2026_11_11.md),
[live-bounds cache](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_live_bounds_cache_2026_11_11.md) and
[contact consumer](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_impulse_2026_11_11.md) qualify native
nonperiodic polygon-box FP32 binding, shared rigid frames, normals/distance and
consumed moments. Query/support, body pose/bounds and fields stay live; keyed
inputs retain ownership and versions. Preserve wall closures/stage timing and
body-load/contact policy. Raw-FP32 disk/box-table limits remain explicit;
periodic/explicit-surface/table routes retain their separate precision policies.
First-order/fixed-topology scope does not imply higher-order/torch.func support,
full changing-bound aggregate capture or long inverse validity.

Use hydrostatic residual motion, pressure/support and conservation, plus moving
square density, loads and near-wall velocity, against matched FP64/half-dt
controls. Current 1000-step controls retain guards and zero mass drift; the tank
still has a measured FP32 floor above its smaller timestep effect. Free-surface
particlewise separation remains diagnostic. CPU density/velocity/pressure costs
improve about 5–7%/6–7%/11–13% versus paired; no consistent whole-GPU-step gain.

The [typed fixed-topology follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_topology_2026_11_12.md)
selects ordinary FP32 topology only for native nonperiodic all-box polygon scenes
with FP32 frames. Direct adjacency callers share that scope guard. Other routes
retain their default FP64 topology; raw table restrictions are unchanged. Slots
and winding are discrete selected-branch values; continuous query/support,
pose/geometry and fields remain attached in downstream evaluation. Independent
box geometry, cache/rebuild, changed-input capture and complete trajectory AD/
restart checks pass. Both 1000-step controls reproduce the preceding particle
fields and loads; this is reproduction evidence, not an FP64 accuracy target.

The [typed row-parameter follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_row_parameters_2026_11_12.md)
removes double parameter fields from FP32 density/velocity device rows. Torch's
host scalar-list ingress narrows once per launch; no converted-value cache was
added. The same two-step fixture's **938,568 fluid-row conversion thread
instructions become zero**, removing 10 static parameter-narrowing sites. Tensor
precision casts, FP64-output ATen arithmetic and measured double arithmetic /
FP64 instruction-class counts remain zero over 2070 launches. All other kernel
families' conversion totals are unchanged. The generic conversion class includes
integer/float widths; its remaining 81,664,112 instructions are not an FP64 count.
The full 28-family native audit retains 10 wider data-conversion / 15 addition
sites only in existing guarded nonfinite/overflow replay; these are unexecuted
in the normal control. The declared normal device/tensor path is qualified;
other schemes/geometry, AD precision exceptions and host operations retain their
separate contracts. No paired bookkeeping or widened default was introduced.
CUDA 698/721 and installed no-Warp CPU 676/699 pass, with unchanged 26/3 and
48/25 skips out of 724. Independent products/differences, replay, rebuild and
complete restart pass. Four 1000-step physical controls reproduce previous
fields and loads, with retained guards and FP64/half-dt controls. Whole-step
changes remain small/mixed. Prior [source geometry](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_geometry_source_2026_11_12.md)
and [search](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_search_source_2026_11_12.md) receipts stay frozen.

The [grid-header split](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_grid_header_scope_2026_11_12.md)
separates integer keys and typed finite checks from the real grid descriptor.
Compiler dependencies across 107 frontend objects show **52→0** real-grid-header
users; those 52 now depend only on the lightweight helpers. Future real-grid
precision edits avoid that frontend invalidation. The one-time adoption still
cost 767.16 s for 52 owners; no full cold-build speedup is claimed. Core rebuilt
in 1.47/6.78 s CPU/CUDA. The long diffusion CUDA owner and cold/warm startup cost
remain separate build targets. No formula, closure, precision guard or derivative
restriction changed. CUDA 698/721 and installed no-Warp CPU 676/699 pass, with
unchanged declared skips; standalone and retained/chunk matrices also pass.
Four 1000-step controls reproduce previous fields/loads; full-step counters and
normal FP32 conversion results are unchanged. Wider replay/AD exceptions remain
explicit. Next qualify existing IISPH/DFSPH consumers individually, with general
build partition/startup work kept separate; missing ACSPH/compressible integration
still follows its paper/reference and closure controls.

The [pressure CUDA partition](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels and its matched 116→71 s owner cold-build gain (four jobs),
with increased CPU work and similar size. Current observed precision units take
70/71 s; broad diffusion-owner rebuilds still take 343–352 s. General cold builds,
cache/startup and capacity/scaling remain open. Next qualify existing consumers and isolate long-owner build work,
preserving Core fixes; reassess CPU pressure inlining separately. The small fixed
owner was rebuilt (observed CPU 4.51 s / CUDA 11.69 s with concurrent host builds);
other native sources/binaries remain unchanged. This is not a full cold-build
measurement or a solution to the broader build-time gap.
Earlier [preparation](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_continuity_2026_11_11.md),
[pressure](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_pressure_2026_11_11.md),
[viscosity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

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
