# Plans — current index

Keep one row per plan. Update **Last worked** when its code/plan/results change;
update **Last surveyed** when reviewing it. Record user decisions in the owner
plan and this index. The Focus line belongs to the user. Detailed results belong
in owner reports/evidence, not repeated chronological additions here.

**Focus:** ACSPH (user, 2026-10-27), following the merge of the current
incompressible-solver checkpoint into `main`. Reconcile the current ACSPH
baseline and open numerical/performance work before choosing the next change.
Work happens on branch `dev`, merged back into `main` periodically.

User follow-up (2026-10-27): keep digging into ACSPH's remaining exact-IC
Lobovsky differences; compare operators and RK stages before longer runs.

Repository maintenance: retire campaign dashboards and worklogs, keep raw evidence
outside source repositories, and consolidate tests around supported behavior.
The first cleanup batch covers the frontend, Core, Integrators, Boundaries and Cases
(user, 12 November 2026).

## Plans

Practical = a current limitation; ambitious = new capability. Status describes
the retained evidence, not blanket qualification. Follow owner-plan limits.

| Plan | State | Kind | Next step / limitation | Last worked | Last surveyed |
|---|---|---|---|---|---|
| [Native inverse-simulation validation](NATIVE_INVERSE_VALIDATION_PLAN.md) | Local AD qualified; long/physical limits open | practical | Square forward Warp/native FP64 parity retained; FP32 sensitivity and particle-band failures remain. Short polygon products do not qualify long objectives. I7/I9 blockers persist; no optimizer queued. | 2026-11-11 | 2026-11-11 |
| [Native meshless and solve AD](NATIVE_MESHLESS_SOLVE_AD_PLAN.md) | Integrated; supported scope qualified | ambitious | Fixed-CSR meshless and declared solve AD supported; full ACSPH spatial, projected/chunked meshless and automatic timestep AD remain extensions. | 2026-11-11 | 2026-11-11 |
| [Native frontend operator port](NATIVE_FRONTEND_PORT_PLAN.md) | Qualified normal FP32 box path; shared grid build scope isolated | practical | Typed geometry/search/parameters remove tensor casts, 314880 double arithmetic and 938568 fluid-row conversion instructions. Guarded replay/AD exceptions stay explicit. Real-grid frontend dependencies 52→0. CUDA 698/721 and no-Warp CPU 676/699 pass with declared skips; four physical controls reproduce fields/loads. Next existing IISPH/DFSPH consumers individually. | 2026-11-12 | 2026-11-11 |
| [Student project data overview](results/student_project_data_2026-11-03/index.html) | Complete | practical | Curated project visuals and portable PNG/PDF bundles retained, including the completed nx256 triple-point image. | 2026-11-03 | 2026-11-11 |
| [Solver output gallery](results/solver_gallery_2026-11-03/index.html) | Collected; follow-up complete | practical | Curated solver imagery and provenance retained. Cylinder-wake capture ends around t36; t60 was not completed. | 2026-11-03 | 2026-11-11 |
| [Operator and full-step performance/scaling](PERFORMANCE_SCALING_PLAN.md) | Real-grid frontend invalidation removed; long cold owners remain | practical | Compiler records show 52→0 frontend real-grid dependents across 107 objects. One-time adoption 767.16 s; Core 6.78 s. Full cold/startup and diffusion owner partition remain open. Normal controlled FP32 device path has zero measured double arithmetic/tensor precision/fluid-row conversions; whole-step gains small/mixed. | 2026-11-12 | 2026-11-11 |
| [Isambard 128³ four-GPU turbulence test](ISAMBARD_TURBULENCE_PLAN.md) | Stopped by user | practical | Four-GPU 128³/t10 job cancelled for runtime cost. Checkpoints retained; no continuation queued. | 2026-11-03 | 2026-11-11 |
| [Coordinated 0.7.1 GitHub checkpoint](RELEASE_0_7_1_PLAN.md) | Published; deployment files checked | practical | Versioned runtime/bundles and local compiler/graph/restart gates retained. Physical site qualification remains separate. | 2026-11-03 | 2026-11-11 |
| [Particle layout, identity and changing counts](PARTICLE_LAYOUT_PLAN.md) | Fixed-count native support qualified | practical | UID/history/export, Morton ordering and owned-row integration qualified. Changing populations/inlets/outlets remain separate. | 2026-11-03 | 2026-11-11 |
| [Whole-row neighbour chunks and multi-GPU execution](CHUNKED_NEIGHBORS_MULTI_GPU_PLAN.md) | Local integration qualified | ambitious | Core/main and frontend include paired ownership/layout integration and local Gloo/NCCL checks. Native distributed execution and site scaling remain separate. | 2026-11-03 | 2026-11-11 |
| [Driven compressible turbulence and multiphysics](docs/roadmap/driven_compressible_turbulence.md) | Stage A qualification; later stages planned | ambitious | Stationary/ensemble statistics unqualified. 32³–128³ t4 controls complete; 164³ stops at allocation headroom, no t40 continuation. Infrastructure tracked separately. | 2026-10-31 | 2026-11-11 |
| [RICHTMYER_MESHKOV_PLAN.md](RICHTMYER_MESHKOV_PLAN.md) | Frozen by user | ambitious | Qualitative breakup accepted for current scope despite cold/dense mass-loss discrepancy. No further runs or tuning unless reopened. | 2026-10-21 | 2026-11-11 |
| [WALL_CONTACT_PLAN.md](WALL_CONTACT_PLAN.md) | Historical contact work; delta sticking parked | practical | Later ACSPH D3/D5 controls removed the earlier sloshing blow-up; use current ACSPH source-restored baseline. Contact/circulation limits remain owner-plan questions. | 2026-10-13 | 2026-11-11 |
| [ACSPH_PLAN.md](ACSPH_PLAN.md) | Restored-source row complete; accuracy differences open | practical | Original Lobovsky and all seven FP32 endpoints complete. TGV pressure and wedge residual-motion caveats remain. Retain particle-wall control for analytic integration. | 2026-11-11 | 2026-11-11 |
| [ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md) | Native primal integrated; analytic/AD work next | practical | Preserve arithmetic, convergence, histories and restart while integrating analytic walls. Captured-solve speed is not full-case throughput. | 2026-11-11 | 2026-11-11 |
| [SCHEME_CLEANUP_PLAN.md](SCHEME_CLEANUP_PLAN.md) | Four projection entries retained; boundary work deferred | practical | Legacy drivers retired with migration errors. IISPH TGV instability and pressure-boundary/load/moving-wall limits remain explicit; no default promotion. | 2026-10-27 | 2026-11-11 |
| [OPEN_PROBLEMS.md](OPEN_PROBLEMS.md) | Open | practical | Issue inventory owns remaining numerical defects and deferred investigations. Do not infer current status from the former duplicated plan-index worklogs. | 2026-10-27 | 2026-11-11 |
| [COMPRESSIBLE_WALLS_PLAN.md](COMPRESSIBLE_WALLS_PLAN.md) | Particle walls exist; analytic integration next | ambitious | Planar reflection/piston controls precede curved bow shock. Curved stagnation failure remains; establish scheme-specific support/EOS/flux/energy closures. | 2026-11-11 | 2026-11-11 |
| [PST_ALE_PLAN.md](PST_ALE_PLAN.md) | Parked by user | ambitious | Michel PST stage A qualified. ALE/Riemann/Parshikov/Vila stages remain on hold pending ACSPH validation. | 2026-09-06 | 2026-11-11 |
| [COMPRESSIBLE_SPH_PLAN.md](COMPRESSIBLE_SPH_PLAN.md) | Integrated tracks; numerical work remains | ambitious | Dissipation, meshless migration and PESPH work retained. Shock/shear accuracy, remaining Godunov cases and guarded PESPH policies stay explicit. | 2026-10-23 | 2026-11-11 |
| [PESPH_PLAN.md](PESPH_PLAN.md) | Integrated; guarded numerical scope | ambitious | E/A support, energy and selected timestepper checks retained. Cold positivity/CFL, thermal transport, cost and automatic AD/split lifecycle limits remain. | 2026-10-23 | 2026-11-11 |
| [COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md](COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md) | Waiting on decisions | ambitious | Scoping only; open questions 2 and 3 need decisions before implementation. | 2026-09-04 | 2026-11-11 |
| [CASE_PAGES_PLAN.md](../warpSPHCases/CASE_PAGES_PLAN.md) (in the `warpSPHCases` repo) | First paper suite in progress | ambitious | Case-study drafts/acoustic pilot retained. Per-material EOS is scoped; species mixing/chemistry separate. Owner repo holds next study decisions. | 2026-10-19 | 2026-11-11 |
| [examples/weaklyCompressible/MIGRATION_PLAN.md](examples/weaklyCompressible/MIGRATION_PLAN.md) | Housekeeping open | practical (low) | Notebook slots 01–12 complete; 13-open-flow remains. | 2026-09-04 | 2026-11-11 |

## Finished plans


- [SMALL_PROBLEM_PERFORMANCE.md](docs/historic_plans/SMALL_PROBLEM_PERFORMANCE.md) — retired 2026-10-11 (user): performance is a standing practice now (CLAUDE.md, "Running simulations" item 5), not a plan. Marrone 3.1 702 → 109 s bitwise (multi-lane kernels, whole-step CUDA graph, pipelined outputs); leftovers are [OPEN_PROBLEMS.md](OPEN_PROBLEMS.md) §33.
- [MDBC_CONTACT_LINE_PLAN.md](docs/historic_plans/MDBC_CONTACT_LINE_PLAN.md) · [CEILING_STICKING_PLAN.md](docs/historic_plans/CEILING_STICKING_PLAN.md) · [FREESLIP_DAMBREAK_FINDINGS.md](docs/historic_plans/FREESLIP_DAMBREAK_FINDINGS.md) — consolidated into [WALL_CONTACT_PLAN.md](WALL_CONTACT_PLAN.md) 2026-10-11; kept for their toy tables, forensics and per-variant numbers.
- [AV_PLAN.md](docs/historic_plans/AV_PLAN.md) · [CRKSPH_LIMITER_PLAN.md](docs/historic_plans/CRKSPH_LIMITER_PLAN.md) · [GODUNOV_SPH_PLAN.md](docs/historic_plans/GODUNOV_SPH_PLAN.md) — consolidated into [COMPRESSIBLE_SPH_PLAN.md](COMPRESSIBLE_SPH_PLAN.md) 2026-10-11; kept for their evidence and build logs (dissipation stack, bake-off, CRK limiter / Gresho findings, Godunov L1-L3). Open items moved to the new plan.
- [ANALYTIC_BOUNDARIES_PLAN.md](docs/historic_plans/ANALYTIC_BOUNDARIES_PLAN.md) + [PORT_SURVEY](docs/historic_plans/ANALYTIC_BOUNDARIES_PORT_SURVEY.md) — exact kernel integrals over analytic walls (δ⁺, omniIncompressible, divergenceFree, iisph / dfsphReference) and the channel-flow group in warpSPH; the boundaries repo's solvers retired (tag `oracle-solvers-2026-10-11`, repo 0.1.5). Closed 2026-10-11; leftovers in `OPEN_PROBLEMS.md` §32; evidence `docs/analytic_boundaries/`.
- [SUPPORT_SOLVER_PLAN.md](docs/historic_plans/SUPPORT_SOLVER_PLAN.md) — compressible adaptive support solve: Owen's psi_H table fixed (default), new AV reference M0g, Newton / per-side pressure / clamp-everywhere measured and kept opt-in; clamp stays wall-only (user). Evidence (figure, tables, frames): [docs/support_solver/](docs/support_solver/README.md). Done 2026-10-06.
- [phase6.md](docs/historic_plans/phase6.md) + [phase6_shock_capturing_log.md](docs/historic_plans/phase6_shock_capturing_log.md) —
  C&D 2010 + R&H 2012 wired into Monaghan, Sod 1D/2D/3D + Gresho validated. Done 2026-09-19.
- [examples/sloshingTank/PLAN.md](examples/sloshingTank/PLAN.md) — SPHERIC TC10 port; done.
- [examples/compressible/01-sod/BACKPROP_PLAN.md](examples/compressible/01-sod/BACKPROP_PLAN.md) — done 2026-08-12.
- `docs/historic_plans/` — BOUNDARY_DENSITY, CLEANUP, DELTASPH_VALIDATION, DFSPH_FINDINGS,
  DFSPH_IMPROVEMENT, DFSPH_TODO, INCOMPRESSIBLE_SOLVER, LATTICE_DENSITY, WAVE_EQUATION,
  WCSPH_DEFAULT_CLOSEOUT, WCSPH_SHIFTING. Closed; what survived them is in `OPEN_PROBLEMS.md`.


## Current user decisions

- Remove forced FP64 construction at its source; caching conversions only hides
  the FP64 path and is not a solution. No conversion cache is authorized by
  this optimization. Preserve live controls and explicit wider precision.

- Ordinary numerically stable FP32 is the default for fluid interactions and
  bookkeeping. Paired arithmetic is an absolute exception, justified per
  operation/regime. Use FP64 as an accuracy reference, not a bitwise target.
  Deliberately infeasible cancellation/overflow inputs document limits or guard
  handling; they do not decide FP32 feasibility or justify wider defaults.
  Use representative physical accuracy, conservation, AD consistency and cost.

- Compare delta-SPH square-obstacle dam-break behavior and computational cost
  using the new analytic boundaries, particle walls and previous boundaries.
- Address the measured native-boundary runtime gap as a priority; native
  execution alone is insufficient when the complete path remains slower.
- Optimize FP32 first; explain its small whole-step cost gap to FP64 before
  further FP64-focused tuning. FP32 execution should have no FP64 operations,
  except isolated justified special operations using FP64 or dual-FP32 arithmetic.
- Prefer hydrostatic-tank and moving-obstacle/domain metrics for precision
  assessment; free-surface particlewise divergence is highly perturbation-sensitive
  and stays a stress-test diagnostic, not the accuracy gate.
- Report full-step FP64 conversion and operation totals alongside each scoped
  reduction; separate tensor calls from native internal arithmetic/hardware FLOPs.
- Commit the qualified local checkpoint and keep iterating on analytic
  boundaries; no push requested.
- Full build time is a general concern; retain build timings and investigate
  compilation scope, incremental rebuilds and cache behavior separately from
  steady-state simulation throughput.
- Continue from canonical local mains; create new work branches from that common
  basis. Core precision work is already included. Preserve old dirty worktrees,
  unrelated notebooks, frozen oracles and parked experiments; no push requested.
- Next implement fast analytic-boundary integration across schemes and complete
  AD for that path, including missing ACSPH consumers and compressible walls.
  Planar reflection/piston controls precede curved-wall bow shocks.
- Establish model changes against papers and applicable reference code. For
  ACSPH, match actual external dynGPUSPH, keeping agreed deviations explicit;
  do not invent a force/filter/operator to improve an image.
- ACSPH screening is FP32; full category FP64 follows individual and combined
  acceptance at equal tolerances. Tightening to −8 is a separate experiment.
  Include all-FP64 controls in numerical sensitivity comparisons.
- Keep first flags, numerical failures and acceptance limits visible. No generic
  smaller-step recovery or tolerance/guard relaxation to obtain a pass.
- Inverse physical design requires energy/work accounting and constrained
  controls; fixed placement precedes motion. Long-gradient failures remain
  blockers despite matching products or exact checkpoint replay.
- Short reproducible measurements may retain derived inputs, diagnostics, video
  and compact fields. Preserve full histories for restart/expensive continuation
  and failure windows. Existing retained campaigns are not deleted by this policy.
- Condense active plans/handoffs to baseline, limits and next actions. Update
  current sections in place; put detailed results in reports/evidence. The full
  earlier decision log remains available and is not revoked by condensation.

## History

[Hash-verified pre-condensation plans and decision log](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md)
are also available in frontend Git at `f3bbca40`. The duplicate turbulence row
and obsolete survey notes were consolidated here; historical evidence and
unrelated owner plans are unchanged. Runtime/run rules remain in [CLAUDE.md](CLAUDE.md).
