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
| delta-SPH | Existing analytic stage terms and native provider | Connect/audit fast geometry dispatch; preserve pressure, viscosity, shifting, contact and body loads. |
| IISPH / DFSPH variants | Existing analytic coupling; experimental static/fixed-support limits | Integrate consumed moments and pressure operators; preserve solve, rebuild, replay and restart semantics. |
| ACSPH | Runner rejects analytic walls | Establish paper/reference wall terms in pseudo-time stages, moments, surface/cone tests, transport and shifting; retain particle-wall controls. |
| Compressible / CRKSPH / MFM/MFV / other missing schemes | Runner rejects analytic walls | Inventory each scheme. Geometry integrals alone do not define density/support, EOS, momentum or energy/flux wall closures. |
| Analytic-wall AD | Selected local derivatives exist; I8 live-pose aggregate fails reverse/JVP | Complete query/support, body geometry/pose, contractions and contact/shift derivatives through actual scheme steps. |

Work in this order:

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
