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

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic.
User clarification, 12 November 2026: ordinary numerically stable FP32 is the
default. Paired/high-low arithmetic is an absolute exception requiring a
demonstrated need in a specific operation or exceptional regime; it is not a
blanket policy for fluid reductions or bookkeeping. FP64 is an independent
accuracy reference, not a bitwise target. Constructed cancellation/overflow
cases document limits and guard handling; neither they nor their FP64 analogues
establish workload feasibility or justify wider defaults. Judge representative
physical errors, conservation, AD consistency and cost. Reassess density, velocity diffusion
and pressure individually, preserving physical/derivative budgets, precision
guards and frozen evidence. The [ordinary 2D FP32 density reduction](docs/native_ordinary_density_2026_11_12.md)
now uses balanced additions over disjoint blocks of eight, with no high/low
arithmetic on ordinary scalar rows. Existing overflow replay remains. Production
CUDA passes 681/702 FP32/FP64 checks; installed CPU without Warp passes 662/683,
with declared skips out of 707. Independent products, replay and full restart
pass. Tank/moving controls retain guards and physical accuracy. The artificial
exact-residual requirement is retired and retained only in evidence; it is not
a feasibility criterion. Normal physical/AD budgets are unchanged. CPU density cost improves about 5–7%; no general GPU-step
gain is implied. [Velocity diffusion](docs/native_ordinary_velocity_2026_11_12.md) now also uses
ordinary FP32: 475/493 CUDA and 460/478 installed CPU passes, with declared skips
out of 495. Normal physical/AD/lifecycle controls pass, CPU operator cost falls
6–7%, and matched GPU step cost is unchanged. Artificial exact-residual cases
are not feasibility gates; guard replay remains tested. Pressure alone still
needs its separate ordinary-FP32 qualification. No paired load bookkeeping was
implemented. The
[current aggregate/hydrostatic and cache-ownership checkpoint](docs/native_fp32_aggregate_2026_11_11.md)
qualifies native nonperiodic polygon-box FP32 binding, shared rigid frames,
distance/normals and aggregate outputs. Query/support, body pose/bounds and field
controls stay live. Selected first-order primal/VJP/JVP, replay, rebuild and
complete restart gates pass: 81 CUDA / 76 installed CPU checks per precision,
five CPU skips. Higher-order/torch.func, full changing-bound aggregate capture,
broader geometry and consumers remain open. Raw-FP32 disk/box-table restrictions
are unchanged; explicit-surface/periodic/table and FP64 routes retain their policy.

Use hydrostatic balance/residual motion and moving-square density/load metrics
with matched all-FP64 and half-dt controls. Sensitive free-surface particlewise
separation stays diagnostic. Current aggregate conversion preserves those metrics;
small paired tank/moving gains are about 1–2%, not universal scaling. Casts now
fall 296→178 (converted components 495,648→134,672); actual FP64-output arithmetic
calls 268→218, counted double add/multiply/FMA thread instructions 4.28M→4.08M.
The old profiler double-input predicate includes scalar metadata; the corrected
census and its distinct hardware units are explained in the report. Native fluid
sums/topology/search account for 84.5% of remaining counted double arithmetic.
Complete FP32 remains open: normal-pressure projection, topology/contact, loads
and remaining frontend work retain explicit precision contracts. Preserve Core
precision fixes; do not cast accumulators blindly or relax guards/budgets.

Identity caches now retain keyed inputs, preventing reused tensor IDs from
causing false hits; failed ownership/profile and direct FP32 normal-pressure
difference controls are retained. Normal-pressure FP32 products pass independent
all-FP64 differences at identical rounded inputs; direct FP32 differences remain
unqualified. The [live body-bounds cache repair](docs/native_live_bounds_cache_2026_11_11.md)
now tracks box bound versions/ownership, refreshes AD tapes and local replay,
and rebuilds actual candidates correctly. It passes 90 CUDA / 83 installed CPU
checks per precision (seven CPU skips), with identical static controls and GPU
counts; no speed gain is claimed. The [FP32 no-penetration consumer](docs/native_fp32_impulse_2026_11_11.md)
now retains the impulse/pinned/load policy with 100 CUDA / 92 installed CPU
checks per precision, eight CPU skips, active prescribed/dynamic box products
and complete input/Morton restarts. Casts fall 178→176, actual FP64-output ATen
arithmetic 218→64 (remaining load bookkeeping), and counted double arithmetic
4.08M→3.65M. Controlled metrics remain close; paired final tank/moving medians
improve about 3%/5%, with explicit sample ranges. Native sums/topology/search now
account for 94.6% of counted double arithmetic. The earlier [density](docs/native_paired_density_integration_2026_11_12.md) and
[velocity](docs/native_paired_velocity_2026_11_12.md) rollouts qualified paired FP32
in their 2D owners; the density policy is now superseded above. Velocity integration passes 469/485 CUDA and 454/470
installed CPU checks in FP32/FP64, with declared skips, independent products,
replay and complete restart. Production trajectories match the research oracles;
the retained tank transient differs from the old path by only 8.5e-22 in velocity.
Counted double math falls 3.65M→3.02M→2.39M; casts and launches are unchanged.
Ordinary CSR velocity primal/VJP/JVP kernels count zero double arithmetic.
Whole GPU steps have no general speedup; one-core density/velocity operators cost
about 4–6%/6–7% more. Exceptional FP64 and other-dimension policies remain explicit.
The maintained [fluid-pressure reduction](docs/native_paired_pressure_2026_11_12.md) now
passes 674/694 CUDA and 655/675 installed CPU checks in FP32/FP64, with declared
skips. Pressure primal/VJP/JVP count zero ordinary double arithmetic; all three
reductions take the fixture total to 1.75M (52% below 3.65M). Tensor casts and
launches remain unchanged. Pressure CPU cost is +17–20%, with no general GPU-step
speedup. Four production trajectories match frozen research controls; tank FP32
has two retained transient velocity differences ≤9.1e-13 from the preceding owner.
The [two-precision pressure CUDA partition](docs/native_pressure_build_partition_2026_11_12.md)
now retains all 54 row kernels and bitwise products/physical controls. Matched
owner cold build falls 116.2→71.3 s with four jobs (1.63×), at about 20% more CPU
work and similar library size; ordinary incremental rebuild takes 73.8 s. CPU
code/cache behavior and the same 700-check scopes remain. This is not a whole-frontend
cold-build or runtime speedup claim. Next qualify ordinary FP32 pressure, then loads/topology/search. Broader build/capacity measurements remain open; preserve
guards, live controls and fixes. The rebuilt density CUDA owner still costs
351.7 s, separate from the pressure partition gain.
Earlier [preparation](docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](docs/native_fp32_continuity_2026_11_11.md),
[pressure](docs/native_fp32_pressure_2026_11_11.md),
[viscosity](docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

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
