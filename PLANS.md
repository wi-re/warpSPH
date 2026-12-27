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
| [Smoothed particle magnetohydrodynamics](SPMHD_PLAN.md) | CUDA benchmarks integrated | ambitious | [14 families and 137 presets](SPMHD_PLAN.md#cuda-benchmark-integration-27-december-2026) on local dev. Planar Brio–Wu remains a strict trajectory miss. | 2026-12-27 | 2026-12-27 |
| [Forget your memory](DENSITY_MEMORY_PLAN.md) | Shear dataset and first fit complete | ambitious | One-frame Δv fit 99.01%; verified particle-frame equivariance. Cross-frame skill varies by launch. | 2026-12-14 | 2026-12-14 |
| [Reference dataset for verification and training](REFERENCE_DATASET_PLAN.md) | 1D acoustic and Sod samples verified | ambitious | Review generator run settings before regenerating. Extend the two exact setups to a cross-scheme refinement matrix. | 2026-12-18 | 2026-12-18 |
| [DualSPHysics reference scheme](DUALSPHYSICS_PLAN.md) | In progress | practical | DDT gradients verified on CPU and CUDA. Contact impulse and stage, density fit, inactive-wall mass and accepted wall state remain open. | 2026-12-19 | 2026-12-14 |
| [Frontend cleanup and maintenance](MAINTENANCE_PLAN.md) | Core 0.8.1 published | practical | All dependency Actions jobs passed. Verified Core on Python 3.10 and the installed stack on 3.11 and 3.13. Stage 7 deferred. | 2026-12-20 | 2026-12-20 |
| [Native inverse-simulation validation](NATIVE_INVERSE_VALIDATION_PLAN.md) | Local AD qualified; long/physical limits open | practical | Square forward Warp/native FP64 parity retained; FP32 sensitivity and particle-band failures remain. Short polygon products do not qualify long objectives. I7/I9 blockers persist; no optimizer queued. | 2026-11-11 | 2026-12-03 |
| [Native meshless and solve AD](NATIVE_MESHLESS_SOLVE_AD_PLAN.md) | Integrated; supported scope qualified | ambitious | Fixed-CSR meshless and declared solve AD supported; full ACSPH spatial, projected/chunked meshless and automatic timestep AD remain extensions. | 2026-11-11 | 2026-11-11 |
| [Native frontend operator port](NATIVE_FRONTEND_PORT_PLAN.md) | Shared contracts qualified for one or two stationary boxes; motion next | practical | All-five-entry controls/restart and FP64 surface products/replay pass. FP32 surfaces/wider box queries retain Scene: frame/output dtype differs from execution. Next separate topology/query and execution precision in the boundary API; conditioning and physical guards remain. | 2026-11-13 | 2026-11-13 |
| [Student project data overview](results/student_project_data_2026-11-03/index.html) | Complete | practical | Curated project visuals and portable PNG/PDF bundles retained, including the completed nx256 triple-point image. | 2026-11-03 | 2026-11-11 |
| [Solver output gallery](results/solver_gallery_2026-11-03/index.html) | Gallery and internal meeting deck available | practical | The [research directions deck](reports/research-directions/warpSPH-research-directions.pptx) covers body loads, Darcy coupling and ML experiments on wake data. Six minutes of prepared remarks precede the separate discussion slide. The original gallery wake capture ends around t36. | 2026-12-13 | 2026-11-11 |
| [Operator and full-step performance/scaling](PERFORMANCE_SCALING_PLAN.md) | Post-fusion scaling complete; drift producer audit next | practical | Moving FP32 host cost8.8→6.8 ms; crossover138–188k→96–138k particles. N245760 FP32/FP64 steps17.719→15.299 /92.481→89.116 ms. Saved fields/poses exact in44 pairs; four hydrostatic load-gate configurations retained, tolerances unchanged. Whole-step replay remains restricted. | 2026-11-13 | 2026-11-13 |
| [Isambard 128³ four-GPU turbulence test](ISAMBARD_TURBULENCE_PLAN.md) | Stopped by user | practical | Four-GPU 128³/t10 job cancelled for runtime cost. Checkpoints retained, local reference relocated to the frontend worktree archive, and no continuation queued. | 2026-12-18 | 2026-11-11 |
| [Coordinated 0.7.1 GitHub checkpoint](RELEASE_0_7_1_PLAN.md) | Published; deployment files checked | practical | Versioned runtime/bundles and local compiler/graph/restart gates retained. Physical site qualification remains separate. | 2026-11-03 | 2026-11-11 |
| [Particle layout, identity and changing counts](PARTICLE_LAYOUT_PLAN.md) | Fixed-count native support qualified | practical | UID/history/export, Morton ordering and owned-row integration qualified. Changing populations/inlets/outlets remain separate. | 2026-11-03 | 2026-11-11 |
| [Whole-row neighbour chunks and multi-GPU execution](CHUNKED_NEIGHBORS_MULTI_GPU_PLAN.md) | Local integration qualified | ambitious | Core/main and frontend include paired ownership/layout integration and local Gloo/NCCL checks. Historical scratch evidence relocated to the frontend worktree archive. Native distributed execution and site scaling remain separate. | 2026-12-18 | 2026-11-11 |
| [Driven compressible turbulence and multiphysics](DRIVEN_TURBULENCE_PLAN.md) | Stage A physical checks | ambitious | Driven analysis, opt-in CRK profile and work optimizations integrated on local dev. Test evolving thermal feedback from pair-work partition. | 2026-12-27 | 2026-12-27 |
| [RICHTMYER_MESHKOV_PLAN.md](RICHTMYER_MESHKOV_PLAN.md) | Frozen by user | ambitious | Qualitative breakup accepted for current scope despite cold/dense mass-loss discrepancy. No further runs or tuning unless reopened. | 2026-10-21 | 2026-11-11 |
| [WALL_CONTACT_PLAN.md](WALL_CONTACT_PLAN.md) | Historical contact work; delta sticking parked | practical | Later ACSPH D3/D5 controls removed the earlier sloshing blow-up; use current ACSPH source-restored baseline. Contact/circulation limits remain owner-plan questions. | 2026-10-13 | 2026-11-11 |
| [ACSPH_PLAN.md](ACSPH_PLAN.md) | Restored-source row complete; accuracy differences open | practical | Original Lobovsky and all seven FP32 endpoints complete. TGV pressure and wedge residual-motion caveats remain. Retain particle-wall control for analytic integration. | 2026-11-11 | 2026-12-03 |
| [ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md) | Native primal integrated; analytic/AD work next | practical | Preserve arithmetic, convergence, histories and restart while integrating analytic walls. Captured-solve speed is not full-case throughput. | 2026-11-11 | 2026-12-03 |
| [SCHEME_CLEANUP_PLAN.md](SCHEME_CLEANUP_PLAN.md) | Four projection entries retained; boundary work deferred | practical | [Exposed projection classification](SCHEME_CLEANUP_PLAN.md#open-research-on-exposed-projection-flows) is open research. IISPH TGV instability and pressure-boundary, load and moving-wall limits remain. | 2026-12-18 | 2026-12-03 |
| [OPEN_PROBLEMS.md](OPEN_PROBLEMS.md) | Open | practical | Issue inventory owns remaining numerical defects and deferred investigations. Do not infer current status from the former duplicated plan-index worklogs. | 2026-10-27 | 2026-12-03 |
| [COMPRESSIBLE_WALLS_PLAN.md](COMPRESSIBLE_WALLS_PLAN.md) | Opt-in 1D and 2D compressible walls | ambitious | [Seven paired CRK demos](docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair). Obstacle crossings and CUDA FP32 torque open. Gas-only error in Track E. | 2026-12-27 | 2026-12-27 |
| [PST_ALE_PLAN.md](PST_ALE_PLAN.md) | Parked by user | ambitious | Michel PST stage A qualified. ALE/Riemann/Parshikov/Vila stages remain on hold pending ACSPH validation. | 2026-09-06 | 2026-11-11 |
| [COMPRESSIBLE_SPH_PLAN.md](COMPRESSIBLE_SPH_PLAN.md) | Current matrix and historical bake-off protocols distinguished | ambitious | Periodic Sod separates meshless face imbalance from the energy deficit. Shock/shear accuracy, Godunov and PESPH remain open. | 2026-12-26 | 2026-12-26 |
| [PESPH_PLAN.md](PESPH_PLAN.md) | Integrated; guarded numerical scope | ambitious | E/A support, energy and selected timestepper checks retained. Cold positivity/CFL, thermal transport, cost and automatic AD/split lifecycle limits remain. | 2026-10-23 | 2026-12-03 |
| [COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md](COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md) | Waiting on decisions | ambitious | Scoping only; open questions 2 and 3 need decisions before implementation. | 2026-09-04 | 2026-11-11 |
| [CASE_PAGES_PLAN.md](../warpSPHCases/CASE_PAGES_PLAN.md) (in the `warpSPHCases` repo) | First paper suite in progress | ambitious | Sloshing-tank benchmark transfer and archived Sensor 1 replay verified. Reconcile five missing registry mappings and refresh the validation inventory. Acoustic pilot retained. Per-material EOS is scoped; species mixing/chemistry separate. | 2026-12-18 | 2026-12-03 |
| [Analytic walls](../curvatureBoundaries/PLAN.md) (in the `curvatureBoundaries` repo) | Step 15 containment open | practical | Registered the [periodic cylinder array](../warpSPHCases/reproductions/sangani1982/specialized/stokes-array/README.md) with sampled and analytic walls. Freestream wake containment remains open. | 2026-12-15 | 2026-12-03 |
| [examples/weaklyCompressible/MIGRATION_PLAN.md](examples/weaklyCompressible/MIGRATION_PLAN.md) | Housekeeping open | practical (low) | Notebook slots 01–12 complete; 13-open-flow remains. | 2026-09-04 | 2026-11-11 |

## Finished plans

Completed owner plans and their run histories are preserved in the
[external documentation archive](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/README.md)
and in frontend Git at `c031b2d4`. Current owner plans and `OPEN_PROBLEMS.md`
retain active limitations. The example migration/backpropagation plans remain
with their examples.

## Current user decisions

- On 27 December 2026 the user requested publishing the integrated compressible
  walls through dev and main in warpSPH, warpSPHCore and curvatureBoundaries,
  with patch version increments and front-page feature summaries.

- On 27 December 2026, the user approved completing the [SPMHD integration checks](SPMHD_PLAN.md#cuda-benchmark-integration-27-december-2026) and merging the CUDA benchmark feature into local dev.

- On 27 December 2026, the user approved [merging the reviewed turbulence changes into local dev](DRIVEN_TURBULENCE_PLAN.md). The common CRK configuration remains opt-in.

- On 26 December 2026, the user requested [syncing local dev with main](DRIVEN_TURBULENCE_PLAN.md) before integrating the turbulence changes.

- On 26 December 2026, the user requested [thermal attribution and a merge-readiness review](DRIVEN_TURBULENCE_PLAN.md), including rule adherence, style, case use and duplicate implementations.
- On 26 December 2026, the user approved the [matched 128² refinement](DRIVEN_TURBULENCE_PLAN.md) with separate momentum and velocity diagnostics.
- On 26 December 2026, the user scoped [remaining performance work](DRIVEN_TURBULENCE_PLAN.md) to compatible energy, then a return to turbulence physics.

- On 26 December 2026, the user requested [matched FP32 and FP64 Gresho measurements](DRIVEN_TURBULENCE_PLAN.md) to distinguish arithmetic costs from memory costs.

- On 26 December 2026, the user approved the [Gresho pressure and 512² refinement checks](DRIVEN_TURBULENCE_PLAN.md) before changing the solver.

- On 26 December 2026, the user requested [further Gresho refinement](DRIVEN_TURBULENCE_PLAN.md) to check for a fortuitously accurate coarse state before drawing convergence conclusions.

- On 26 December 2026, the user requested [matched Gresho initial conditions](DRIVEN_TURBULENCE_PLAN.md) and error comparisons relative to physical accuracy. Agreement between two large failures carries little weight.

- On 26 December 2026, the user prioritized working physics in the [driven CRKSPH comparison](DRIVEN_TURBULENCE_PLAN.md). Match Spheral parameters per case when useful for reference tests. Keep those controls distinct from the general setup.

- On 26 December 2026, the user requested a separate plotting-library branch to investigate and reduce startup cost.

- On 26 December 2026, the user requested continued SPMHD investigation and an explanation of startup cost.

- On 26 December 2026, the user directed investigation of the five SPMHD reference differences before runner performance.

- On 26 December 2026, the user requested normal runner integration, magnetic visualization and removal of duplicate execution machinery in the experimental SPMHD worktree.

- On 26 December 2026, the user directed work through the SPMHD plan, starting with the pinned Phantom 3D waves.

- On 26 December 2026, the user clarified that SPMHD success means matching existing implementations at each case’s published or specified settings. A universal parameter set is optional and new scheme development is out of scope.

- On 26 December 2026, the user agreed to keep native Warp arithmetic and prioritize physical accuracy and convergence, retaining strict vortex comparisons as diagnostics.

- On 25 December 2026, the user prioritized [cross-case physical tests](DRIVEN_TURBULENCE_PLAN.md) and a Spheral initial-noise control. Individual chaotic trajectory agreement is not a qualification gate.

- On 25 December 2026, the user requested one [CRKSPH default for new problems](DRIVEN_TURBULENCE_PLAN.md) without case-specific hyperparameter tuning. Physical inputs and required physics modules such as MHD may vary.

- On 25 December 2026, the user approved the [driven turbulence support comparison](DRIVEN_TURBULENCE_PLAN.md) and asked which Spheral CRKSPH choices apply across cases.

- On 25 December 2026, the user requested all four [Spheral checks](DRIVEN_TURBULENCE_PLAN.md) in order. Compare pressure, artificial viscosity and compatible thermal work, then run short identically forced trajectories.

- On 25 December 2026, the user prioritized matching established modern SPH schemes for [driven turbulence](DRIVEN_TURBULENCE_PLAN.md). After the literature survey the user preferred Spheral for direct comparisons. Keep SPH-EXA as published context and defer its 3D benchmark.

- On 25 December 2026, the user agreed to retain the strict vortex comparison as a diagnostic, establish reference sensitivity for late times and investigate high GPU activity counts.

- On 25 December 2026, the user directed the SPMHD rewrite to reuse existing base implementations throughout, then repeat the measurements.

- On 25 December 2026, the user rejected the CPU MHD implementations and directed a fresh Warp GPU implementation with the existing module, scheme and state split. Prior solver results do not qualify it.

- On 25 December 2026, the user directed multidimensional MHD verification in the separate experimental worktree, aiming for a broad benchmark set and a common configurable solver before a later merge.

- On 25 December 2026, the user directed continuous SPMHD verification with intermediate comparisons and subagents for larger extensions.

- On 25 December 2026, the user requested an executable-to-implementation SPMHD benchmark comparison using the pinned NDSPMHD plan.

- On 24 December 2026, the user approved the [512² driven turbulence startup comparison](DRIVEN_TURBULENCE_PLAN.md) for seed 5678 at CFL 0.15 through t=4.

- On 23 December 2026, the user approved the [driven turbulence resolution comparison](DRIVEN_TURBULENCE_PLAN.md) in a separate worktree, with both forcing bands and three seeds through t=10.

- On 23 December 2026, the user requested a complete single-method SPMHD reproduction and comparison with published results before combining schemes.

- On 22 December 2026, the user directed the SPMHD work to use Sol subagents for the main implementation and derivations.

- On 22 December 2026, the user authorized continued investigation on separate experimental worktrees without review after each step.

- On 22 December 2026, the user requested a separate worktree for a literature-first SPH magnetohydrodynamics investigation, implementation, validation and examples.

- 26 December 2026. Test the fitted CRK volume in the 2D reflected wall force, reaction and work. Keep the pressure solve and sampled defaults.
- 26 December 2026. Set 2D polygon obstacles as the compressible wall merge criterion. Defer 3D.

- 26 December 2026. Use a separate linked warpSPHCore worktree for meshless wall geometry changes.
- 26 December 2026. Implement reflected walls for CompSPH, Monaghan and PESPH, followed by Godunov SPH, MFM and MFV in order.

- 26 December 2026. Exercise the reflected CRK walls in additional applications including cylinder compression before assessing their limits.

- 26 December 2026. Investigate the wake sensitivity to curvature. A triangular wedge is a possible comparison.

- 25 December 2026. Keep reflected CRK wall terms continuous through physical contact. Defer any stabilizing shift.

- 25 December 2026. Keep analytic wall work on conventional CRKSPH. The existing fluid errors are comparison data. Park alternative gas formulations.

- 25 December 2026. Prefer one gas treatment throughout. Avoid switching pressure or other gas laws based on wall proximity.

- 25 December 2026. Follow the discrete pressure derivation for analytic walls. Leave the interior force and contact model unchanged.

- 23 December 2026. Try reflected CRKSPH in two dimensions using the existing analytic geometries. Keep the retired boundary code out of this work.

- 22 December 2026. Extend reflected 1D CRK walls to the registered piston push and withdrawal. Keep sampled defaults and solve the existing pressure law in the wall frame.

- 22 December 2026. Test reflection of real gas neighbours for missing support, volume and fit terms at flat 1D CRK walls. Keep analytic faces, existing pressure and work laws and sampled defaults.

- 22 December 2026. In separate worktrees or on dedicated experimental branches, review each step and continue clear in-scope follow-ups without waiting for routine confirmation. Keep explicit approval requirements.

- 21 December 2026. Run a controlled live 1D CRK wall experiment on the separate branches, starting with the stationary box and then shock reflection.

- 21 December 2026. Pursue the 1D analytic continuation of local gas into missing CRK support, including adaptive smoothing lengths.

- 21 December 2026. Investigate weak-form wall coupling for δ-SPH and CRKSPH. Compare several approaches with exact conservation and measured equilibrium error.

- 21 December 2026. Preserve the interior CRK pressure law for analytic walls. Target constant-pressure equilibrium and measure affine errors. Fluid volume and discretization changes are outside boundary treatment.

- On 21 December 2026, the user requested separate branches for analytic
  CRKSPH walls, documented derivations and modeling, and 1D boundaries
  first where feasible. Keep Godunov for later. Leave MFM and MFV out of
  this pass.

- On 20 December 2026, the user chose a Core-only 0.8.1 PyPI patch and GitHub fixes for the release workflow failures.

- On 20 December 2026, the user requested a GitHub checkpoint for Core, Integrators, Plotting and then warpSPH, followed by a coordinated version bump, synchronized requirements, wheel publication where eligible and a second GitHub push.

- On 20 December 2026, the user authorized the engineering follow-ups and final pre-push review on local `main`. Stage 7 and publication remain deferred.

- On 19 December 2026, the user requested a targeted repair of warpSPH's gradients for the DualSPHysics density-diffusion modes.

- On 19 December 2026, the user approved Stage 6 of the frontend cleanup on local `main`. Defer the proposed deeper Stage 7 changes and review the accumulated work before pushing.

- On 18 December 2026, the user directed continuation with Stage 5 of the frontend cleanup on local `main`.

- On 18 December 2026, the user authorized Stage 4 of the frontend cleanup on local `main`. Use sloshing-tank benchmark for SPHERIC Test Case 10 in prose and review transfers and removals individually.

- On 18 December 2026, the user authorized Stage 3 of the frontend cleanup on local `main`.

- On 18 December 2026, the user authorized Stage 2 of the frontend cleanup on local `main`.

- On 18 December 2026, the user approved worktree, branch, stash and storage cleanup on local `main` before Stage 2 of the frontend cleanup.

- On 18 December 2026, the user directed merging `dev` into local `main` and continuing the [frontend cleanup](MAINTENANCE_PLAN.md) on local `main`.

- On 18 December 2026 the user deferred ownership of former Core benchmarks and diagnostics to the frontend cleanup.

- On 18 December 2026, the user authorized Stage 1 of the frontend cleanup following the audit. Review each stage before starting the next and keep plan and policy commits separate from implementation.

- On 18 December 2026, the user agreed to complete the SPHERIC TC10 migration and identified `scripts/` size as the main concern, with `src/` secondary. Keep reusable forcing and its input interface in warpSPH, the protocol and comparisons in warpSPHCases, and full-resolution raw data and video in external evidence.

- **2026-12-14 — one-frame fit.** Test whether the particle model can fit one SPH transition and examine a rotationally equivariant local frame. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-14 — shear-layer dataset.** Generate and use a periodic SPH double shear layer for the dynamics study. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-14 — SPH scope.** Keep the simulation target and learned rollout on SPH particles throughout. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-14 — raw particles.** Show the particle distribution directly when judging collapse and the effect of explicit shifting. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-14 — vortex structure.** Make the survival and breakdown of the counter-rotating cells visible in the forecast comparison. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-14 — visual report.** Show the training data and example forecast trajectories as videos and replace long tables in the reader with scientific plots. See [the study plan](DENSITY_MEMORY_PLAN.md).

- **2026-12-13 — campaign launch.** Start the twelve-hour Sun δ⁺-SPH and Quartz learning campaign with the resolution-matched viscosity controls.
- **2026-12-13 — viscosity floor.** For the shifted δ⁺-SPH reference, lower prescribed ν until its equivalent artificial coefficient reaches 0.01. Derive the floor for each resolution from its smoothing length and sound speed. See [the study plan](DENSITY_MEMORY_PLAN.md).
- **2026-12-13 — research direction.** Plan roughly twelve hours for density/history, particle shifting, attention neighbourhoods and resolution transfer across Taylor–Green and random decaying flow. Use Sol for architecture investigations and Astra for review. See [the study plan](DENSITY_MEMORY_PLAN.md).
- **2026-12-13 — workshop abstract:** target ERCOFTAC ML4Fluids 2027 in its fixed one-page style, with a figure and references. Rene Winchenbach is the confirmed author; a possible second author is undecided.
- **2026-12-13 — architecture direction:** use one requested horizon per call and learn spatial correlations with larger, multilayer attention on raw particle fields.
- **2026-12-13 — density-state comparison:** measure the effect of observed density, an evolved density-rate head and optional history. Document model size and architecture.
- **2026-12-13 — shifting follow-up:** test explicit delta shifting during forecast feedback and compare training with and without unrolling. See [the study plan](DENSITY_MEMORY_PLAN.md).
- **2026-12-13 — resolution follow-up:** measure forecast stride versus history length at 128² or 256², including equal-endpoint compositions and total error over 1024 steps. See [the study plan](DENSITY_MEMORY_PLAN.md).
- **2026-12-13 — user direction:** investigate short density memory and long-horizon forgetting in integrated-density WCSPH with Quartz for a one-page abstract. See [the study plan](DENSITY_MEMORY_PLAN.md).
- **2026-12-03 — user direction:** define a reference dataset with solver verification cases and varied learning data. Partition training by physics and numerical approach. Use the teaser work as pilot evidence and keep the first internal overview Git-ignored. See [the dataset plan](REFERENCE_DATASET_PLAN.md).
- **2026-12-03 — dataset sequencing:** establish consistency across eligible compressible schemes without solid walls. Expand literature-backed 2D cases before 3D, qualify driven turbulence separately, and add bow shocks after the relevant wall and flow boundary gates. See [the dataset plan](REFERENCE_DATASET_PLAN.md).

- 14 December 2026: free-surface cases require surface detection. Retain cylinder support for flow past an obstacle. Preserve older work on its branches for review before merging.

- 13 December 2026: the internal solver presentation has a seven-minute limit. Discussion follows separately.

- On 3 December 2026 the user requested restoring the query-density factor for the optional symmetric pressure equation across sampled, analytic and fused ACSPH evaluations.
- On 14 December 2026 the user agreed to retain drift-based continuity for base midpoint integration. Sampled free-slip continuity uses material wall motion and artificial viscosity uses half support.
- On 15 December 2026 the user requested sampled and analytic walls for the periodic cylinder array.

- On 13 December 2026 the user clarified that numerical implementation correctness is judged against the discrete equation throughout its supported domain. Scene comparisons measure physical outcomes.
- On 12 December 2026 the user requested a modular, equation-for-equation DualSPHysics scheme and independent physical and published benchmark comparisons.

- 2 December 2026: the standalone device-time port keeps RHS replay and eager sampled-body finalization. The boundary branch owns sampled-body whole-step replay.

- 18 November 2026 maintenance planning covers the frontend, Core, Integrators, Cases, Plotting and Remote. Boundaries is maintained separately during its ongoing redesign.

- 29 November 2026: analytic boundary search status, retries and pose acceptance belong to the shared runner. Schemes own operation selection, coefficients and stage weighting.
- 29 November 2026: analytic walls are parked. Integrals, forces, wall laws and closures return only after body transforms, adjacency and the interaction pipeline work across geometries and cases; rigid-body integration stays in warpSPH (curvatureBoundaries PLAN.md).

- 29 November 2026: use the frontend's rigid-body pose, integration and load accumulation as the basis for the boundary element builder.

- 29 November 2026: sampled walls stay in the particle operation. Non-particle discretizations and their particle-to-element searches live in the boundary library, grouped by discretization with Core adjacency conventions.

- Apply the measured Warp primal → optimize → native → native JVP/VJP → retire
  active Warp workflow to the other launch-heavy simulation regions, one complete
  operator at a time, retaining readable parity and frozen controls.

- Port the native pressure/load VJP and JVP passes and retain Torch for parity.
  Drop the active Warp prototype; preserve its frozen research evidence.

- Attribute launches to complete simulation-step phases and actual custom
  C++/CUDA versus Torch/library implementations. Separate benchmark validation,
  memory copies/readbacks and neighbour rebuilds from numerical kernel work.

- Compare FP32/FP64 over particle counts and separate launch/host overhead from
  GPU work. Report actual graph capture/replay support; eager fallback is not
  graph performance. Keep profiling separate from timing windows.

- Keep only maintained reference and usage documentation in `docs/`. Worklogs,
  dated run reports and generated evidence belong outside the repo or in ignored
  local folders. Do not generate campaign reports into `docs/`.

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
- Build a small primal-only Warp pressure/load proof before native/AD engineering;
  the second pass must support 3D and improve indexing and reduction structure.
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
- Port FluxBridge by shared evaluation contracts across the schemes, with a
  ledger of remaining lazy initializations and their retirement conditions;
  do not pursue one scheme's internals ahead of the common migration matrix.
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
