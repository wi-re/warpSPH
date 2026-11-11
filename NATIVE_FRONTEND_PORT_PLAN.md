# Native frontend — current plan

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).
[Starting checkouts](NATIVE_FRONTEND_PORT_HANDOFF.md#baseline).

## Current state

The supported native operator/runtime port, native AD follow-up and local-main
integration are complete within their declared scopes. Kernel-launch freedom,
Warp-import freedom and installation without Warp are separately qualified;
none implies universal scheme, geometry, AD or distributed support.

| Area | Result / remaining limitation |
|---|---|
| Native runtime | Declared CPU/CUDA FP32/FP64 periodic, sampled-wall and modern polygon analytic consumers qualified, with restart/rebuild and selected actual graph replay. [Runtime scope](docs/native_runtime_analytic_walls_2026_11_09.md). |
| Numerical derivatives | Supported Godunov/Inutsuka, fixed-CSR meshless and solve contracts integrated. [Limits](NATIVE_MESHLESS_SOLVE_AD_PLAN.md) remain, including full ACSPH spatial AD. |
| ACSPH | Native primal and restored source-count/history controls complete the original Lobovsky run and seven-case row; accuracy differences remain. [Baseline](ACSPH_PLAN.md). |
| Native matrix | Original survey: fluid 77/80 runnable cases complete; compressible 122/142, with 20 KH startup failures. Later targeted startup/endpoint repairs are separate evidence, not a rerun of every failed slot. |
| Open matrix issues | Legacy FP32 disk-table Couette remains unsupported. CRK Gresho/Inutsuka pressure-equilibrium historical differences partly follow changed presets; residual accuracy differences remain. |
| Reporting | Shared runner repair preserves full histories and endpoint bytes. Delta-plus sloshing 25.21→10.55 min (2.39×); CRK KH 44.34→44.38 s. Old meshless integrator timer scopes differ, so historical integrator-only ratios are not valid speed comparisons. |
| Consolidation | Canonical local mains include all committed active worktree tips. 227 focused checks pass / one CUDA-only skip; no new GPU qualification. |

## Next phase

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

The [requested square-obstacle comparison](docs/delta_square_boundary_comparison_2026_11_11.md)
now covers particle walls, older Warp polygons and current native polygons in
FP32/FP64, with common initial fields and separate VisPy/viewer behavior and
compute windows. FP64 analytic trajectories agree closely. FP32 particle controls
hit local density guards; source-count/band sensitivity remains. Native analytic
was not a small-case whole-step speedup. The bounded
[CUDA edge-group follow-up](docs/native_edge_group_performance_2026_11_11.md)
now halves FP64 post-impact native step cost (61.23→30.22 ms), with unchanged
channel summation order and byte-identical FP32/FP64 trajectories. Primal,
VJP/JVP and lifecycle controls are retained. Keep the existing CPU schedule
after the candidate's small regression. Remaining analytic cost and scaling
still need controls before broad speed claims or consumer extensions.
The [cooperative tensile-quadrature follow-up](docs/native_edge_quadrature_performance_2026_11_11.md)
further reduces matched FP64 post-impact cost from 30.19 to 23.47 ms while
retaining byte-identical primals/Jacobians and full trajectories. FP32 whole-step
cost is unchanged. Next attribute remaining FP32 preparation/host-launch work;
keep CPU scheduling, resource bounds, all product and lifecycle contracts.

The [FP32 preparation follow-up](docs/native_fp32_preparation_performance_2026_11_11.md) removes duplicate within-stage preparation,
reducing fully native FP32 post-impact cost 17.53→15.44 ms with exact complete
trajectory bytes and retained products/replay/restart. User target is now genuine
FP32 execution: no FP64 except isolated justified special arithmetic (FP64 or
dual-FP32). Existing mixed Scene/frontend arithmetic does not meet it. Qualify
channel/closure dtype changes, then geometry/topology/contact, before broader
consumer extensions; retain precision restrictions and unchanged error budgets.
The first [FP32 continuity closure](docs/native_fp32_continuity_2026_11_11.md)
passes strict FP32 primal/VJP/JVP and local references; the complete pipeline is
still mixed. User clarification: use hydrostatic balance/residual motion and
moving-body controls as primary precision metrics. The 12.93% terminal velocity
separation in the sensitive dam break stays a stress-test diagnostic, not an
accuracy gate; no separate continuity throughput gain is claimed. The
[controlled tank/moving-square study](docs/native_controlled_wall_metrics_2026_11_11.md)
now retains matched prior/current FP32, FP64 and half-dt controls: hydrostatic
balance, residual motion, density and body-load time series agree closely.
Continue FP32 dtype propagation against these physical metrics and local AD gates;
spatial/long-horizon qualification and other consumers remain open.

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

The [active-contact/body-load delta-SPH follow-up](docs/native_analytic_impact_ad_2026_11_11.md)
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

The first bounded implementation is [polygon delta-SPH first-order AD](docs/native_analytic_boundary_ad_2026_11_11.md).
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

| Evidence | Use |
|---|---|
| [Retained matrix bundle](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-matrix-and-followups/README.md) | Original matrix, bounded follow-ups, images/videos, selected Warp controls and frozen runtimes. |
| [Output-cost study](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-output-cost-subset-r1/SUMMARY.md) | 28 qualified timing pairs and targeted endpoints. CRK Sedov3D writes 23.15 GiB and takes 22.8% longer with export in one pair. |
| [Reporting qualification](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-reporting-polish-r1/SUMMARY.md) | Reporting implementation `4fe21526`, exact trajectory/field parity, cost attribution. |
| [Main consolidation](../warpSPHDevelopment/core/experiments/common-integration-baseline/2026-11-11-r1/README.md) | Branch ancestry, source refs and 227 focused checks; initial missing-Ninja setup failures retained. |

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior text is in Git at `f3bbca40`. Keep new results
in their owner report/evidence, updating this plan's current state rather than
appending a new chronological worklog.
