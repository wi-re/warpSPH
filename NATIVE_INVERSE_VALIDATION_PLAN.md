# Native inverse-simulation validation — 10 November 2026

## Analytic-wall AD follow-up — 11 November 2026

User requests complete AD through the fast analytic-boundary simulation path.
Follow the integration order in
[NATIVE_FRONTEND_PORT_PLAN.md](NATIVE_FRONTEND_PORT_PLAN.md#next-phase-fast-analytic-boundaries-across-schemes-and-ad--11-november-2026).
I8's live-pose aggregate rejection is a concrete implementation target: qualify
query/support and geometry/pose VJP and JVP through actual wall-coupled steps,
with independent differences and checkpoint/replay controls. Existing local
operator derivatives do not establish this capability. The previous I7/I8
physical optimization limits and I9 long-horizon sensitivity limits remain;
this authorization does not qualify those objectives or start an optimizer.

Separate practical follow-up to the qualified native AD port and timing audit.
Originally developed in the isolated paired codex/native-meshless-solve-ad worktrees; after the authorized local merge, continue in the main checkouts.
Frontend baseline 36b524dd, Core 0ad1b0b, boundaries 5ac7bf1. Preserve Focus,
unrelated checkouts, numerical defaults and sealed receipts. Local merge is authorized; no push.

| Phase | State | Scope / evidence required |
|---|---|---|
| Local-main integration, 10 November | Complete | User-authorized Core fast-forward and frontend merge preserving independent ACSPH main/Focus; 514pass/11skip scoped integration checks with explicit fresh/inherited binary provenance. Historical no-merge/pending entries superseded; scientific scope/blockers unchanged. See docs/native_ad_local_merge_2026_11_10.md. |
| I11 Quartz solver-in-loop design | Assessment complete; proposed experiments only | User priority: trainability, physical behavior and resolution transfer; no speedup target. Operator-constrained limiting is proposed as the main physics candidate. Pressure finite-iteration learning remains a candidate; root-initializer gradient is zero. Pin local uncommitted Quartz sources before integration. |
| I10 chaotic sensitivity literature | Assessment complete; no new derivative qualification | Primary turbulence/shadowing papers support a conditioning hypothesis, not proof of physical chaos or an AD defect. Distinguish transient IC design from stationary response to gamma/geometry. See literature note; I9 gate and I7/I8 blockers remain. |
| I9 long-horizon many-control adjoint | Pilot/capacity qualified; long optimization blocked | 144-control16384/H8192 bitwise-replayed adjoint426s/9.55GB extra Torch. Both long products pass, both independent differences fail~100%; no optimizer started. Common-state local checks pass; half-dt objective-.01169% versus velocity6.270%. Report/checkpoint records scope and next conditioning/branch diagnostics. |
| I0 harness/reference | Qualified | Read diffSPH inverse setup; audit actual differentiable public step, EOS, integration/search, boundary and media paths; register sources/controls. |
| I1 compressible gradients | Qualified bounded scope | Real CompSPH trajectories at useful sizes, independent directional derivatives for initial positions, mass and gamma; fixed-step/selected-branch semantics, fresh topology per evaluation. |
| I2 inverse tasks | Qualified constrained scope | Separate identifiable recovery tasks for positions, total-mass-constrained positive masses, gamma; joint task only after separate checks. Held-out times/observables, useful loss reduction, physical constraints and conservation. |
| I3 practical scaling | Qualified bounded ladder | Particle/horizon ladder with real CSR search, forward/backward wall/GPU time, memory/checkpoint cost, repeatability and occupied-device caveats. |
| I4 fixed obstacle | AD/checkpoint qualified; physical optimization blocked | Dam-break horizontal obstacle placement, fixed geometry/volume, stationary energy accounting; verify shape/pose gradient, genuine dissipated energy and an independent placement control. |
| I5 moving obstacle | Work feasibility qualified; full optimization blocked | Bounded floor motion after fixed placement qualifies; include actuator work/constraints and independent trajectory directions. |
| I7 obstacle forward/reverse optimization | Qualified bounded setup/recovery/capacity; full-contact optimization blocked | Matched coarse FP64 recovery and held-out flow; FP32 early fit; capacity 8100 fluid/24228 total, H1200; both fine BFGS modes stall, GN hits pose resolution. Local actions pass; three long-column criteria and native forward robustness remain unqualified. Read obstacle report and sealed receipt. |
| I8 downstream square baffle | Forward setup/controls qualified; design and analytic AD blocked | Exact .2 m square and fixed tank, delayed interaction; 900/3600 fluid to .60 s, half-dt/no-baffle controls and 1024 decoded frames. D_nu changes5.25% versus final velocity39.2% under half dt. Actual native analytic aggregate rejects live pose in reverse/JVP; large numerical energy/work terms and resolution-dependent artificial viscosity prevent a physical design claim. |
| I6 gamma forward/reverse comparison | Qualified bounded scope; GPU times are co-run observations | Matched actual CompSPH trajectories, one-parameter streaming JVP versus reverse discrete adjoint; same loss/optimizer, >70updates, gradient agreement, time/memory and held-out convergence. |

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

Checkpoint: actual public CompSPH + package RK2, native search and force paths.
CPU/CUDA FP32/FP64 source import-free and launch-free gates pass (8 tests per
selection: frontend trajectory/contact 2, Core Verlet 6). Fresh isolated normal
installation with no Warp passes all four device/precision selections. Core
2054c77 repairs forward-dual handling only at discrete search/control boundaries;
continuous geometry remains live. No compiled arithmetic or model changed.

At N=1600, H=50, gamma recovery 1.95 -> 1.66790295 (truth5/3), normalized loss
.131609 -> 3.03736e-6, held-out H=100 error4.25965e-6 (CPU FP32).
CUDA FP32 mass-basis task loss5.04130e-5 ->2.86727e-6, heldout3.08986e-6.
CUDA FP32 tracked-position task loss.00485614 ->2.89645e-6, heldout4.63224e-7.
These are separate constrained synthetic inverse tasks, not unconstrained joint
per-particle identification. Velocity/density-only position attempt did not
identify displacements and is retained as a failed control. Masses stay positive
and total mass fixed; positions bounded by.15dx without crossing.

The exact-rest compression-only viscosity has a kink: selected native derivative
is the declared compression-side slope, twice the symmetric difference. Preserve
that convention. Smooth ordinary-regime FP64 directional checks converge; N1600
H16 CPU best relative errors1.26e-6 positions/1.38e-7 masses/1.92e-7 gamma.
Do not infer a unique smooth derivative at compression contacts. Representative
Vispy/viewer trajectories are separate from timing; original r1 video layout was
superseded by inspected equal-height r2 panels, never overwritten.

Second checkpoint: rigid pose/history graph breaks repaired, independent CPU/CUDA
FP32/FP64 products pass, original values bitwise preserved. Fresh no-Warp install
r4 passes48 tests (12 per selection), all1496 tracked Core/frontend package
files match installed bytes. Long gamma N1600H400 recovers1.66659093 with heldout
H800 loss7.96099e-8. Initial/target/final videos/viewer runs complete. Practical
16/64-step particle ladder through12800 qualified with occupied-device caveat.
See docs/native_inverse_validation_2026_11_10.md for exact costs and scope.
Dam-break placement fine FD and VJP/JVP pass, but mechanical budget closure is
unqualified; physical dissipation/motion claims await controls. No model defaults
changed. Fixed placement remains before motion.


Final bounded qualification checkpoint: changed-input pose CUDA graphs pass;
installed matrix52passes/4CPU graph skips,1496package files byte-identical.
Actual boundary/work contexts also pass distinct import/launch/no-Warp-install
products gates (CPU64/CUDA32). The800-step900-fluid backward now fits2.814GB
additional Torch memory with exact-state chunk replay; no production solver or
C++ arithmetic changed. Modeled viscous placement score improves8.82%, then
backtracking stalls; an invalid higher-score density-collapse trial is rejected
by every-step guards. Independent grid disproves a global optimum claim.
Halfdt/finer/no-obstacle energy controls and work-accounted fixed/moving replays
leave a concrete energy/stability blocker for physical maximum-dissipation design.
Full moving optimization remains open after that dependency. User decision still
fixed placement before motion. See public report for equations, numbers and scope.

Receipt closeout: research `55cb1a76`;7447 retained files,
682926175bytes, independently verified manifest SHA-256
`daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee`. Location and replay sources are in the report and
handoff. All workers complete; no merge/push. I4/I5 physical blockers remain
explicit, with qualified AD/checkpoint/work scope preserved.

I6 entry: extend the existing gamma task without changing primal arithmetic. A JVP is the forward tangent action, rather than a second reverse adjoint algorithm. Compare equivalent derivatives and identical optimizer settings before interpreting any convergence difference. Repeated optimization/FD evaluations omit individual videos; representative target/initial/final media remain required. New evidence has a separate run directory; old sealed receipts remain read-only.


I6 final closeout: four CUDA FP32/FP64 matched Adam optimizations finish200updates;
paired initial/target tensors are exact, curves agree within rounding, best losses
1.09826e-9 /2.42283e-14. CPU/CUDA independent products and field differences,
physical endpoint/video checks, memory/horizon ladder and scalar-GN feasibility
are qualified. CPU JVP is faster; CUDA repeated timings retain an active peer and
have no idle-hardware claim. FP64 GN meets1e-14 after5accepted updates; FP32 GN
stalls around1e-9 and is explicitly not called converged. New report records
256-file independently verified receipt, source/runtime and limitations.
Library code/defaults/tolerances and Focus unchanged. I4/I5 physical blocker and
fixed-placement-before-motion order remain; no merge/push or old finalizer rerun.

I7 entry (10 November2026): user requests the analogous obstacle task with scaling. Start with a known stationary horizontal pose recovery, allowing optimizer/gradient and memory scaling validation without claiming the unresolved modeled dissipation score is a physical design optimum. Compare identical objectives/updates and independent differences; carry exact checkpoint/search state and retain energy/stability diagnostics. Motion remains after fixed placement.

I7 second checkpoint: CPU/CUDA FP32/FP64 products and exact17-field checkpoint replay pass. Independent FP64 residual differences converge (CPU best5.15e-9; CUDA8.05e-8). CUDA FP32 nx60H800 loss-gradient error8.14e-6, weighted1.81e-7. FP64 JVP recovery reaches strict1e-16 target at x=-.32000000001761125 (loss8.45e-21). Reverse and capacity runs remain active. Long-window initial gradient points away from truth despite product agreement; retain that attempt and add an early-time recovery control.

I7 third checkpoint: matched FP64 optimizations both meet1e-16 loss target after11 derivative evaluations/10accepted updates; maximum paired pose difference6.66e-16m, loss difference4.57e-19, initial/target tensor arrays exact. JVP/reverse loop totals238.14/597.16s, including trials and excluding case/target setup/final best verification. Researcha22d156; FP32 long-window/early controls, larger scaling, repeated timings and media remain active.

I7 fourth checkpoint: both nx60H800 FP32 modes stop after6derivative evaluations/5accepted updates at x=-.33319026231765747,loss.0036149676889181137,down57.04% from.008414240553975105 but farther from truth. Status is line_search_stall, not recovery/convergence. Nearby representable pose trials jump to worse loss; smaller theta steps produce the same rounded pose/loss. JVP/reverse loops331.18/673.22s. Scale ladder has acquired the GPU lock; early-time and longer-horizon controls remain pending. Direct reverse is separately queued to distinguish checkpoint costs.

I7 fifth checkpoint: both FP32 early nx60H80 runs meet1e-12 observation target after14derivative evaluations, same x=-.3200484812259674 (~48.48um error), loops60.73/125.15s JVP/reverse. Held-out800step media remains pending. Repeated nx60H800 medians27.879/84.449s JVP/checkpoint reverse; ranges27.868–28.618/84.211–84.511s, extra allocations~.084/2.786GB. At2025fluid/H1200 products agree1.31e-6 but theta gradient~-667100 is ill-conditioned/unqualified for useful optimization. At3600fluid/13778total/H1600, target itself hits rho_min=.4858349 at step1230,t=.2069756654; stop long ladder before8100/H2400. Probe shorter fine horizons, tangent growth/fine FP64 differences and native/Warp recorded primal controls; no numerical settings/tolerances changed.

I7 sixth checkpoint: shorter t=.1346 capacity works at3600fluid/H800 and8100fluid/24228total/H1200. Products2.39e-6/1.03e-6; JVP/reverse extra memory.190/6.440GB and.342/13.637GB, times28.20/83.11s and43.18/128.79s. Useful fine refinement is queued from the coarse early estimate, gated by independent local timestep audits. Direct FP64 nx40H200 benchmark medians18.118s JVP/46.581s reverse, extra.085/12.580GB; JVP advantage persists without checkpointing. Fixed nx60H1200 target guard fails at step1141,t=.3839987549,rho=.4959541;H1600 not run. Long FP64 nx60H800 products pass, independent loss difference1.66e-6 passes, full column best9.45e-6 misses5e-6 criterion; fourth-order control pending. nx90H1200 full F64 column~1e10 is unresolved by tested differences; local normalized actions at saved growth states are being audited before attributing cause.

## I7 final bounded closeout — 10 November 2026

The runnable launcher/driver, matched native reverse/JVP optimizer and full-column scalar GN are implemented and qualified in the report's supported scope. Coarse FP64 pose recovery/heldout succeeds; FP32 early fitting and fine capacity are demonstrated. Fine/contact recovery is not qualified: both BFGS modes stall at the same wrong pose, and GN stops after neighbouring FP32 trials worsen and smaller steps become identical. Iteration caps are not the cause. Full-column independent criteria remain unmet in three long controls; thresholds unchanged. Local saved-state actions pass around 1e-10. Native/Warp identical-input forward controls amplify tiny early differences and have different guard outcomes; the responsible primal terms are not isolated. The mixed-search StateBundle dtype error is an additional unqualified configuration, not a physics result.

All 17 videos/4153 frames decode; sampled frames and optimizer endpoints are checked. Matched benchmarks and capacity extend to 8100 fluid/24228 total, H1200 at the earlier physical window. Long 3600/H1600 and 900/H1200 targets hit density guards; later extensions were not run. Physical energy/dissipation design and motion remain blocked. No package physics/default/tolerance changes, merge or push. See docs/native_obstacle_ad_2026_11_10.md for exact cases, conditions, sources and next action near common step 552→558. This closeout supersedes earlier active/pending I7 entries.

Receipt: 677 payload files /1,479,337,855 bytes, manifest 8f31cec8f189799cbbb0e75d6ea9716fc571e4ce1225e5363c8c44287113bb67, independently rehashed and sealed read-only. Research ac450434; Core 2054c77/frontend package b7664d42 unchanged. All own queues/monitor finished; do not rerun sealed writers. Preserve Focus and prior qualified closeouts.

## I8 entry — downstream square baffle, 10 November 2026

The user corrects the intended setup: the circular, early-contact I7 inverse example is not the desired useful case. Build a floor-mounted square farther downstream, with substantial free propagation before impact. Preserve I7 receipts and bounds as historical evidence. Begin with actual public delta-SPH/mDBC geometry and forward runs/media, inspect corners, floor junction and interaction timing, then differentiate and optimize only a qualified flow/objective. Fixed placement precedes motion. User confirms integrated dissipation as the primary objective, expecting less chaotic sensitivity than full-field matching, and requests analytic boundaries to avoid global-grid sampling of wall placement. This expectation requires measurement. Keep existing energy-closure and long-contact derivative blockers explicit; do not widen guards or change numerical defaults to make this pass.

I8 first checkpoint: exact analytic square/tank forward driver and passive RHS/finalization energy instrumentation implemented in the research repository. Initial geometry side .2 m, x=.25 m, upstream face .65 m beyond initial fluid front. Native analytic geometry AD currently raises explicit unsupported errors; qualify the actual forward route before selecting the necessary boundary-product repair. No derivatives are detached.

I8 second checkpoint: corrected r4 setup preserves exact 900/3600 fluid counts, tank/column coordinates and off-grid poses in CPU FP32/FP64; all initial physical fields match between posed setups and between matched GPU baseline/half-dt/no-baffle controls. Native CUDA FP32 forward baseline1783steps and half-dt/finer3566steps all complete to .6000611569. First support .2732752, one-dx contact .2880832. All four final videos fully decode1024frames; no saved tank escape, exact mass, positive every-step floor/baffle gaps. Source/failed startup controls and fresh boundary-library hashes retained externally.

I8 bounded closeout: integrated modeled viscosity changes5.25% under half dt, versus39.2% final-velocity relative L2; finer change−18.57% is confounded by alpha*h viscosity scaling. Baseline D_nu=.03316375, density term=.16074820, pressure/continuity work+.14253587, finalization−.00806570, net energy removed=.05937594. Full RHS/finalization audit residual is small; this does not make the separate viscous score net physical dissipation. Native analytic query geometry is explicitly unsupported: actual CPU64 reverse/JVP preflight both fail FixedIndex.evaluate, with further edge/wall/contact guards found. No geometry detachment, substitute FD optimizer or analytic-adjoint qualification claim. Required next actions are the native analytic products and a fixed-physical-viscosity/qualified energy-work objective. See docs/native_baffle_ad_2026_11_10.md. All own runs finished, production sources/defaults/tolerances and old sealed receipts unchanged; no merge/push.

## I9 entry — long-horizon many-control adjoint, 10 November 2026

User rejects another small baffle proof of concept and requests more particles, a much longer run and enough complexity that an adjoint is practically required. Inspect actual supported solve paths before selecting the physical task. Prefer many independent space/time controls with a scalar integral outcome; compare full-gradient reverse work against directional and full-basis JVP cost. Distinguish checkpointed trajectory reverse from implicit residual transpose solves. Preserve I8 unsupported analytic geometry and energy-objective blockers; do not silently bypass them. Implement and qualify rather than stop at a proposal.

I9 first qualified increment: implemented exact-replay manual segment adjoint and fixed-spectrum phase design in the external research repository. Small CPU/CUDA FP32/FP64 gates pass: full unrolling, uninterrupted field parity, two weighted directions and independent scalar differences. Long 144-control validation and 16,384-particle/8192-step recorded scaling are running; no long-gradient or optimization claim yet. Fresh handoff records source, arguments, metrics and active jobs.

I9 second checkpoint: 144-control4096/H512FP64 independent derivatives pass;16384/H8192 recorded forward passes saved-field/conservation checks. Long adjoint and independent gate remain active; unexpectedly large tangent requires investigation before optimizer use. See docs/native_long_adjoint_2026_11_10.md.

I9 third checkpoint:16384/H8192 complete bitwise checkpoint adjoint in425.57s/9.55GB extra live Torch, versus158.34s per JVP;144basis cost6.33h is extrapolated. Long gradient norm248.84 requires the active independent signed/difference gate before optimization. Do not call this physical/gradient qualification.

I9 concrete long-gradient blocker: cuda32-n128-h8192-audit-r5 exits1. Seed171 VJP/JVP−4.04980/−4.04962 versus FD+.003840/+.012517/−.016823 at eps.01/.003/.001; seed391+37.98570/+37.98569 versus+.008047/+.025101/+.028975. Both weighted products pass, both independent scalar criteria fail around100% relative, unchanged5% criterion. Queue refuses to start optimizer. Native defect/conditioning/branch cause not yet isolated; common-state diagnostics and physical controls remain active.

## I9 bounded closeout — supersedes all pending I9 entries

Implementation and qualification continued through144controls,16384particles /
8192steps, a full bitwise-replayed adjoint and independently failed long gradients.
Small CPU/CUDA32/64 andFP64pilot remain qualified. All scientific/media/analysis
jobs joined; no optimization update, tolerance widening or production source
change. Halfdt and disabled-dissipation controls support a robust modeled scalar
value but not its long derivative. Local common-state checks point toward
composition conditioning/rounding/selection sensitivity, without isolating a
native owner. See docs/native_long_adjoint_2026_11_10.md and the rewritten fresh
handoff for exact cases, costs, scope and next steps. Research8441068; new snapshot
204files/1229351567bytes,manifest546966126995c94f8d47f9f660437592af4d8d21a32f7b657394f395c0eb7d6d.
All9videos/1725frames decoded; finalr8fields reproduce prior records bitwise.
Focus/old sealed receipts/production settings preserved; no merge/push.

## I10 entry — chaotic sensitivity literature, 10 November 2026

User asks whether established grid-turbulence arguments explain the observed long-run gradients. Review primary papers and distinguish finite-trajectory derivatives, statistical response, numerical/branch sensitivity and AD correctness. Preserve all I9 qualification limits; this increment makes no new simulation or production change.

I10 closeout: primary papers read, including Blonigan/Gomez/Wang2014, chaotic LES2017, Chandramoorthy et al.2019, NILSAS, Metz et al. and List et al. Existing I9 amplification is consistent with chaotic/numerical trajectory sensitivity, without proving physical chaos. Ordinary reverse/JVP/checkpoint/per-step implicit AD cannot remove the long Jacobian products. Statistical shadowing is a different derivative question with unverified assumptions for our transient cases. Concrete next paths and gamma/initial-condition distinctions are in docs/native_chaotic_sensitivity_2026_11_10.md. No tests/runs/source changes; old evidence untouched.

## I11 entry — Quartz solver-in-the-loop design, 10 November 2026

User requests interesting next setups, suggesting pressure warm starts and neural shock detection/limiting. Compare existing local APIs and training semantics; this is a design assessment, with no training or production changes in this increment. Quartz has unrelated uncommitted graph/surrogate work; inspect it read-only.

I11 closeout: read local Quartz/quartz_nn and native pressure/meshless seams; proposed a measured pressure warm-start experiment followed by a bounded learned-limiter physics experiment. No user selection, integration, training, new tests or production changes. Scope, dependencies, exact-gradient caveat and baselines are in docs/native_quartz_solver_loop_design_2026_11_10.md. Quartz main checkout untouched; new graph/Sod work is uncommitted and must be pinned explicitly for a future run.

I11 user steering (supersedes acceleration-first ordering): particle-network training and resolution dependence are the immediate scientific questions. Do not require fair-compute speedup now. Proposed next design emphasizes coefficients of known conservative operators, explicit physical-versus-support scale semantics, quadrature/normalization, physical-time rollout losses and held-out resolutions. This is a proposal, not a user selection or a claim that nondimensionalization guarantees resolution independence. No training or production changes.

Local-main merge closeout: user authorization supersedes earlier no-merge restrictions. Continue from main checkouts and the local integration report; no push, scientific scope expansion or new neural training.
