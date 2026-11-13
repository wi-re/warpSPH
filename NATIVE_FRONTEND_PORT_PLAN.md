# Native frontend — current plan

Updated 13 November 2026. Index: [PLANS.md](PLANS.md).
[Starting checkouts](NATIVE_FRONTEND_PORT_HANDOFF.md#baseline).

## Current state

The supported native operator/runtime port, native AD follow-up and local-main
integration are complete within their declared scopes. Kernel-launch freedom,
Warp-import freedom and installation without Warp are separately qualified;
none implies universal scheme, geometry, AD or distributed support.

| Area | Result / remaining limitation |
|---|---|
| FluxBridge frontend | Provider construction uses `fluxbridge.SceneBoundary` with explicit execution backend and the previous polygon/table matrix, including mixed stacks. Boundary dependency pinned to qualified W/Laplacian/extra-product extension `aaf5fb1b83aed247109216951118c1f692356a3e` (original construction baseline `5a90e205`). Exact layout/checkpoint allowlists retain legacy compatibility and reject arbitrary subclasses. The bridge still delegates to Scene evaluation. [Contract](docs/analytic-boundaries.md#evaluation-frontend-and-construction). |
| FluxBridge wall density | Eligible density for up to 64 static boxes uses the canonical polygon evaluator with owned first-order query/support products and Scene pose transforms. Shared status snapshots integrate with the solver acceptance checkpoint; component capture requires a warmed cache and a decision collector; whole steps retain Scene. The same workspace now serves shared pressure moments and mirror viscosity. [Contract](docs/analytic-boundaries.md#lean-wall-density-through-fluxbridge). |
| FluxBridge shared W moments | Canonical lam/G/Cov and first-order query/support/pose products feed all four projection entries and delta-SPH W consumers in the bounded box scope. Owned snapshots and actual fixed-shape trajectory products pass. Delta-SPH uses a combined canonical snapshot and explicitly retains only W⁵/contact geometry; qualified projection entries request no old aggregate. [Contract](docs/analytic-boundaries.md#shared-w-moments-through-fluxbridge). |
| FluxBridge shared mirror viscosity | Canonical physical Laplacian and first-order products feed all five entries, preserving common-support normalization, policies, loads and the pre-narrowing coverage guard. Projection entries bypass all old aggregates; delta-SPH removes its old viscosity profile. [Contract](docs/analytic-boundaries.md#shared-mirror-viscosity-through-fluxbridge). |
| FluxBridge cover / first moment | The qualified wall stage uses one extended snapshot with explicit normalized-cone units and first-order products. It requests only W⁵/contact geometry through FluxBridge; unused old W/cone/Laplacian plans are gone from this scope. Query-kind masks and cache keys match BoundaryToFluid. Rotating/moving scopes remain separate. [Contract](docs/analytic-boundaries.md#shared-cover-first-moment-and-selective-profiles). |
| Native runtime | Declared CPU/CUDA FP32/FP64 periodic, sampled-wall and modern polygon analytic consumers qualified, with restart/rebuild and selected actual graph replay. [Runtime scope](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_runtime_analytic_walls_2026_11_09.md). |
| Numerical derivatives | Supported Godunov/Inutsuka, fixed-CSR meshless and solve contracts integrated. [Limits](NATIVE_MESHLESS_SOLVE_AD_PLAN.md) remain, including full ACSPH spatial AD. |
| ACSPH | Native primal and restored source-count/history controls complete the original Lobovsky run and seven-case row; accuracy differences remain. [Baseline](ACSPH_PLAN.md). |
| Native matrix | Original survey: fluid 77/80 runnable cases complete; compressible 122/142, with 20 KH startup failures. Later targeted startup/endpoint repairs are separate evidence, not a rerun of every failed slot. |
| Open matrix issues | Legacy FP32 disk-table Couette remains unsupported. CRK Gresho/Inutsuka pressure-equilibrium historical differences partly follow changed presets; residual accuracy differences remain. |
| Reporting | Shared runner repair preserves full histories and endpoint bytes. Delta-plus sloshing 25.21→10.55 min (2.39×); CRK KH 44.34→44.38 s. Old meshless integrator timer scopes differ, so historical integrator-only ratios are not valid speed comparisons. |
| Fused body loads | Native CUDA ordinary delta-SPH load booking has first-order 2D/3D VJP/JVP and Torch parity. Local products/replay/rebuild/short complete restart pass; 3D geometry and longer flows remain separate. [API](docs/analytic-boundaries.md#fused-pressure-and-body-loads). |
| Shared frame/contact/continuity fusion | Measured Warp proofs retired after native first-order products and Torch parity. Frames span aggregate/contact/drift/viscosity preparation; contact and continuity preserve geometry/guards. FP32 numerical work 797→719→685→649→585 launches, including complete mirror bookkeeping/coverage. [Current measurements](PERFORMANCE_SCALING_PLAN.md#analytic-wall-precision-scaling); [contact API](docs/analytic-boundaries.md#fused-selected-wall-contact). |
| Analytic scaling | [Post-fusion sweep](../warpSPHDevelopment/core/experiments/native-postfusion-scaling/2026-11-13-r1/REPORT.md): moving FP32 host cost8.8→6.8 ms; crossover138–188k→96–138k particles. Historical timing scope reproduced separately. Saved fields/poses exact in44 pairs; four load-gate exceptions retained. Whole-step analytic replay remains restricted. |
| Consolidation | Canonical local mains include all committed active worktree tips. 227 focused checks pass / one CUDA-only skip; no new GPU qualification. |

## Next phase

Construction and the bounded eager wall-density W slice are implemented.
`computeWallDensity` selects the canonical native polygon operator for up to 64 static,
nonperiodic boxes with explicit support, preserving
`massDensity * analyticWallMass * sum(lam)`. First-order query/support/pose
products, mutable workspace ownership, failure propagation, rebuild and complete
restart are qualified; capture without a deferred status collector retains Scene.

First-step CPU attribution found shared legacy wall-viscosity Chebyshev-plan
construction dominating the cold spike; reversing the comparison order moves
the spike to legacy. The adapter's separate recurring workspace rebuild on
replacement zero-rate body tensors is repaired by separating motion eligibility
from local geometry ownership. Keep cold setup, warm order-balanced step timing
and actual density evaluation costs separate; no new speedup is claimed.

Migration now advances by shared contracts across schemes, as requested, rather
than following one scheme's internals. The maintained
[scheme matrix and lazy-initialization ledger](docs/analytic-boundaries.md#migration-matrix-and-dependency-retirement)
map density, pressure moments, mirror viscosity and the extra surface/shifting
profiles to every supported entry and to missing physical closures.

The density status buffer now reaches the accepted-step checkpoint through
owned per-evaluation `StepDecision` snapshots. Component capture uses only warmed
eligible cache hits with a collector and fixed input storage; otherwise it
retains Scene. Failure cannot be erased by the next workspace update. Decisions
retain workspace ownership and reject stale geometry/scope. Whole integrator
capture retains Scene pending rigid-state rebinding qualification; its existing
free-slip replay restriction remains. Tiny matched controls and complete restart
cover delta-SPH and all four projection entries together; delta-SPH's density
continues to come from its full bundle, while the projection entries select
the canonical density operator. These controls omit video deliberately.

The compact polygon W query/support Jacobian, VJP and JVP contract is now
qualified in the boundary library and integrated across shared projection and
delta-SPH W consumers together. All 60 original primal generated sources remain
byte-identical. Standalone library products and frontend component products pass
on CPU/CUDA FP32/FP64; tiny complete/restart and fixed-shape trajectory derivative
controls pass on CPU. Construction-only exact gates retain Scene evaluation.

Shared physical-Laplacian products and pre-narrowing coverage activity are now
qualified in the boundary library and consumed by all five supported analytic
entries. CPU matched complete/restart controls and fixed-shape trajectory
products pass in both precisions, as do CUDA component products/replay. Ordinary
mirror policies, common-support scaling, physical/artificial coefficients,
masking and reaction loads are preserved. Delta-SPH reuses its wall-stage
snapshot and disables the old viscosity-profile request. Projection entries
make no old aggregate request in the qualified static-box scope.

Cover and first-moment products now feed the bounded wall stage. The canonical
extended bundle explicitly requests normalized-cone units and makes one geometry
update for W/Laplacian/extras. An explicit retained-profile request prepares only
W⁵ and the existing contact geometry, avoiding old W/cone/viscosity plans. The
expanded tests caught and repaired the BoundaryToFluid query mask across every
shared adapter; cache keys now retain query-kind identity/version and solid
policy. First-order products, units, status ownership and the five-scheme
complete/restart controls pass on CPU/CUDA within their declared scopes.

Consumer-specific retained preparation is implemented. Geometry-only requests
skip all profile plans and empty contractions. Pure pressure/density/momentum,
surface/contact, viscosity and friction helpers use that request; the RHS omits
W⁵ for disabled/zero/no shifting. Sun/Michel and the implicit fallback preserve
explicit tensile requests. Superset cache reuse and missing-profile upgrades
retain ownership/version guards.

CPU suites: 110 passes / 7 CUDA skips per precision. CUDA component suites: 83
passes per precision. Full eager GPU matched/restart controls now cover all five
entries with both default and disabled shifting (10 cases per precision), and
the actual hydrostatic/normal fixed-shape GPU trajectory products pass (2 cases
per precision). Core build source hashes remain unchanged at `eea63bdb`;
521.91 s build time is separate from simulations. Whole-step graph restrictions
and installed-no-Warp qualification remain separate.

The shared eager status path now uses public `check_status()` instead of
requesting an unused pair count. Guards and error messages are unchanged;
collected status/overflow snapshots are unchanged. A four-step counting window
removes 5 successful readbacks per step for delta-SPH/DFSPH Shift and 3 for
IISPH/DFSPH/Predictor. These are host-read counts, not native kernel counts or
a throughput claim. CPU 114 passes / 7 skips per precision; CUDA guard/replay
and five-entry matched/restart matrix 23 passes per precision.

The tiny fixed-order GPU screen still shows cold initialization and extra warm
delta-SPH cost (roughly 15–25% here); it is not a throughput qualification or a
10× steady-state gap across schemes. Keep first-step initialization separate from
warm costs. Attribute shared postprocessing/status overhead before optimization;
no performance gain is claimed. Next widen the bounded body/geometry scope while
retaining W⁵, Morris, precision and graph guards and the dependency ledger.

The shared route now qualifies up to 64 stationary box bodies in Scene/load
order, with independently reusable local workspaces. A combined size preflight
bounds all base allocations, missing derivative companions and owned snapshots
before any workspace update. Every recorded body/query owns its status snapshot;
stack geometry/order/motion/pose-storage guards preserve component replay.
The strengthened CPU/CUDA complete restart matrix passes 22 checks per precision,
including all particle fields, solver histories and both bodies; final CPU
product/status checks pass 7 per precision. CUDA component/matrix checks pass
120 per precision and library products/size metadata 82. Actual two-body
hydrostatic/normal trajectory products pass with unchanged budgets and common
rounded positive-pressure inputs. The zero-pressure screen's centred-difference
miss is retained and attributed to the existing max(P,0) tie on both providers;
no production formula/tie derivative/tolerance changed. All 60 original primal
sources remain byte-identical; no new algorithm or performance gain is claimed.
See the [stack contract](docs/analytic-boundaries.md#static-polygon-box-body-groups)
and `reports/fluxbridge-body-stack/` for exact receipts and timing limitations.

The bounded descriptor-group extension now passes CPU 81/86 (5 CUDA skips)
and CUDA 86/86 per precision, including 3/64-body components, a contributing
third obstacle across all five entries, complete restart and four motion
rejections. Existing one/two-body controls run in that same suite.
Receipts: `reports/fluxbridge-static-group/`.

Next extend fixed polygon geometry across the five-entry matrix.
The four projection entries explicitly reject moving/dynamic bodies; preserving
those guards means their motion needs a separate physical integration. Migrate
prescribed motion only where already supported, then dynamics/live geometry and
periodicity within their qualified contracts.

User direction: integrate the current fast analytic geometry into complete
simulations, extend missing consumers including ACSPH, and build AD through the
same path. Assess compressible walls, including curved-wall bow shocks.

| Consumer | Starting point | Required work |
|---|---|---|
| delta-SPH | Existing analytic stage terms and native provider | Exact native polygon dispatch audited; live edge/contraction/contact products and short-step/restart checks implemented. Qualify remaining closures and horizons; preserve body loads. |
| IISPH / DFSPH variants | Existing analytic coupling; experimental static/fixed-support limits | Integrate consumed moments and pressure operators; preserve solve, rebuild, replay and restart semantics. |
| ACSPH | Runner rejects analytic walls | Establish paper/reference wall terms in pseudo-time stages, moments, surface/cone tests, transport and shifting; retain particle-wall controls. |
| Compressible / CRKSPH / MFM/MFV / other missing schemes | Runner rejects analytic walls | Inventory each scheme. Geometry integrals alone do not define density/support, EOS, momentum or energy/flux wall closures. |
| Analytic-wall AD | Fixed-topology polygon first-order products and short delta-SPH integration implemented; broader consumers/horizons remain | Complete query/support, body geometry/pose, contractions and contact/shift derivatives through actual scheme steps. |

Work in this order:

The [requested square-obstacle comparison](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/delta_square_boundary_comparison_2026_11_11.md)
now covers particle walls, older Warp polygons and current native polygons in
FP32/FP64, with common initial fields and separate VisPy/viewer behavior and
compute windows. FP64 analytic trajectories agree closely. FP32 particle controls
hit local density guards; source-count/band sensitivity remains. Native analytic
was not a small-case whole-step speedup. The bounded
[CUDA edge-group follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_group_performance_2026_11_11.md)
now halves FP64 post-impact native step cost (61.23→30.22 ms), with unchanged
channel summation order and byte-identical FP32/FP64 trajectories. Primal,
VJP/JVP and lifecycle controls are retained. Keep the existing CPU schedule
after the candidate's small regression. Remaining analytic cost and scaling
still need controls before broad speed claims or consumer extensions.
The [cooperative tensile-quadrature follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_quadrature_performance_2026_11_11.md)
further reduces matched FP64 post-impact cost from 30.19 to 23.47 ms while
retaining byte-identical primals/Jacobians and full trajectories. FP32 whole-step
cost is unchanged. Next attribute remaining FP32 preparation/host-launch work;
keep CPU scheduling, resource bounds, all product and lifecycle contracts.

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

The [active-contact/body-load delta-SPH follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_impact_ad_2026_11_11.md)
now covers prescribed/dynamic motion, nonzero force/torque, first-order products
and bitwise input/Morton restart. Default input-order native analytic checkpoints
now persist body/history/list memory instead of resetting moving bodies. Direct
FP32 trajectory differences remain unresolved; FP32 products pass independent
all-FP64 differences at identical rounded inputs with unchanged budgets.
Next qualify existing IISPH/DFSPH consumers and pressure/BC variants individually,
starting with the declared static/fixed-support IISPH contract. Preserve the
impulse law and its exclusion from booked pressure/viscous loads. General build
cost remains in the performance plan; reuse source-qualified correctness libraries.

1. Audit and integrate one existing primal consumer on identical inputs/settings.
   Reuse the qualified modern solid/polygon/round implementations for actual
   consumed outputs. Preserve wall closures and stage timing. Keep legacy FP32
   table restrictions explicit; no silent fallback.
2. Complete primal, VJP and JVP contracts per changed operator before tuning.
   Keep continuous geometry attached. Validate directional differences and
   transpose identities, then short real wall-coupled trajectories. Distinguish
   fixed-topology derivatives from branch changes; check changed-input graphs,
   rebuild, full restart and installed native execution without Warp.
3. Extend missing schemes individually, starting with ACSPH. Establish formulas
   from papers/reference code first. Hydrostatic and closed-domain checks precede
   wedge, dam-break and sloshing. Include matched all-FP64 numerical controls.
4. Follow [compressible wall qualification](COMPRESSIBLE_WALLS_PLAN.md): closed
   gas, planar reflection and piston work before curved bow shocks. Check each
   scheme's support/moments, EOS, pressure/flux and energy treatment.

The first bounded implementation is [polygon delta-SPH first-order AD](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_boundary_ad_2026_11_11.md).
It repairs the original fixed-topology/edge/contraction/contact pose blockers,
retains native primals and unchanged closures, and adds fresh-tape/support-aware
cache validity. Raw FP32 monomial AD is explicitly rejected after an independent
failed screen; stable FP32 and matched all-FP64 controls remain separate.
Other existing consumers, conditioned/round geometry, ACSPH and compressible
coupling are not qualified by this slice.

## Acceptance and measurement

Preserve arithmetic, stage timing, physical inputs, stopping criteria,
first-converged iteration, auxiliary histories, guards and restart behavior
unless a separately justified numerical change is being tested. No invented
filters/operators, relaxed tolerances or default promotion to pass a case.
Use [backend acceptance](docs/native_backend_acceptance.md) and explicit derivative
scope; a visually different long sensitive trajectory is not by itself a kernel
error, while endpoint completion is not an accuracy certificate.

Profile geometry/search, contraction, solver, diagnostics/reporting and output
separately. Use the repaired reporting baseline and matched whole-case timer
scopes. Separate exclusive performance measurements from correctness controls.
For short reproducible runs prefer pinned sources/configuration, derived-data
inputs, scalar traces, video and compact final fields. Complete checkpoints are
needed for restart, expensive continuations and failure windows; include histories.
Do not delete existing retained states as part of this policy.

## Evidence and history

Maintained API, precision and derivative contracts live in
[the operator guide](docs/native_frontend_operators.md) and
[analytic boundary guide](docs/analytic-boundaries.md). User direction: keep
worklogs, dated qualification reports and generated campaign output outside
`docs/`; use [external research/evidence](docs/development-artifacts.md).

| Evidence | Use |
|---|---|
| [Retained matrix bundle](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-matrix-and-followups/README.md) | Original matrix, bounded follow-ups, images/videos, selected Warp controls and frozen runtimes. |
| [Output-cost study](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-output-cost-subset-r1/SUMMARY.md) | 28 qualified timing pairs and targeted endpoints. CRK Sedov3D writes 23.15 GiB and takes 22.8% longer with export in one pair. |
| [Reporting qualification](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-reporting-polish-r1/SUMMARY.md) | Reporting implementation `4fe21526`, exact trajectory/field parity, cost attribution. |
| [Main consolidation](../warpSPHDevelopment/core/experiments/common-integration-baseline/2026-11-11-r1/README.md) | Branch ancestry, source refs and 227 focused checks; initial missing-Ninja setup failures retained. |

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior text is in Git at `f3bbca40`. Keep new results
in their owner report/evidence, updating this plan's current state rather than
appending a new chronological worklog.
