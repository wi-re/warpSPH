# Native inverse validation — fresh-session handoff

## Local-main integration — 10 November 2026

User authorized local merges. Core2054c77 is integrated into main, with plan
closeout02dfc282; frontend mergebfd56a39 combines ACSPH maina271a5bf and AD1f97bd4e.
This entry supersedes historical no-merge/no-authorization and worktree-only
status below. Current continuation roots: /home/lu26029/dev/warpSPH and
/home/lu26029/dev/warpSPHCore. No push. Focus and all independent ACSPH source
changes are preserved; boundaries/research/Quartz and old sealed archives unchanged.
CPU/CUDA FP32/FP64 intended-owner checks (fresh CPU/Core CUDA; pinned previously
qualified frontend CUDA binary with merged-main Python): 514pass/11skip;
see [merge closeout](docs/native_ad_local_merge_2026_11_10.md) for exact selections,
setup/unsupported-backend attempts and source/library provenance. No broader
AD scope or resolution/chaotic-gradient/physical-design qualification is inferred.
No neural training started. Earlier qualified results and blockers remain below.


Latest bounded closeout: 10 November 2026, I9 larger many-control adjoint.
Capacity and bounded derivatives are qualified; useful long-run gradients are
blocked by independent checks. All own jobs are joined. No optimizer update was
started. Read PLANS.md, NATIVE_INVERSE_VALIDATION_PLAN.md and
[the report](docs/native_long_adjoint_2026_11_10.md). Preserve Focus (ACSPH).

## I11 Quartz design assessment — 10 November 2026

Read [the proposed experiments](docs/native_quartz_solver_loop_design_2026_11_10.md).
User asked what would be interesting next, suggesting pressure warm starts and
neural shock/limiter detection. Initial recommendation was warm start first. User subsequently clarified that
trainability and resolution dependence take precedence over performance: no
speedup target now. Current proposal emphasizes learned coefficients of known
operators and cross-resolution physical validation, with limiting the main
physics candidate and pressure initialization still an alternative. These are proposed,
not selected or implemented. No training/test/simulation or production change.
Quartz read-only HEAD785c57c has substantial unrelated uncommitted graph/Sod-surrogate
work; preserve it and pin actual sources before integration. Its existing Sod task
is autonomous, not a native solver correction. Pressure warm-start gradients must
come through finite iterations: the unique converged-root gradient wrt initializer
is zero. Production clamped Jacobi differs from the qualified Dirichlet root adapter.
Native meshless has a factor seam but no existing learned-factor callback. Preserve
conservation and explicit admissibility limits; no automatic positivity/entropy claim.
See note for architectures, losses, scales, held-out cases and full overhead baselines.
Focus and original implementation/qualification gates unchanged; no merge/push.

## I10 literature checkpoint — 10 November 2026

Read [the primary-source literature assessment](docs/native_chaotic_sensitivity_2026_11_10.md).
Closest classical match: Blonigan/Gomez/Wang2014 arXiv1401.4163; especially relevant
follow-up Chandramoorthy et al.2019 arXiv1902.11112, including shadowing limitations.
Conventional JVP and reverse share unstable trajectory products; checkpointing and
per-step implicit solves do not cure them. Stable statistical values need not have
useful pathwise gradients. I9 is consistent with this mechanism, but not a physical
chaos proof or an all-owner correctness certificate. Long FDs do not converge.
No new simulation/test/production change, no merged/pushed commit or archive edit.

Next task choice: finite transient IC/obstacle design needs an explicitly resolved
or ensemble objective and energy/work validation; a stationary statistical adjoint
needs sustained stationarity and persistent parameters (gamma/geometry/viscosity),
then independent statistical-response checks. LSS/NILSAS/S3 are research candidates
with unverified assumptions here. Do not substitute them for the I9 initial-phase
derivative. Keep the earlier conditioning/branch diagnostics below and I7/I8
blockers; no tolerance widening, detached-checkpoint repair or convergence claim.

## I9 final checkpoint — supersedes its earlier pending entries

User requested substantially more particles/steps and enough controls to require
a practical adjoint. Research task: periodic native CompSPH interacting-vortex
phase design, 144 half-plane modes at fixed modal amplitudes/zero momentum /
normalized initial K=.125 per mass. Actual public RHS/package RK2, B7, NoScheme,
expanded compatible energy, gamma5/3,u0=3.6,dt=.04/nx. Scalar score is time-mean
gas entropy increment; no wall, forcing or heat bath. This is the finite-algorithm
checkpointed discrete adjoint, mathematically backprop, not a large implicit
pressure root. All accepted Tensor fields reconnect; discrete CSR metadata is
cloned and every chunk must replay bitwise. No new generic Core checkpoint API.

Worktrees: frontend /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH;
Core /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore;
both codex/native-meshless-solve-ad. Core2054c77 / frontend packageb7664d42 unchanged;
boundaries5ac7bf1,integrators33df9b94,Remote531547ed unchanged. No boundaries worktree
needed. Research /home/lu26029/dev/warpSPHDevelopment/core/research/native-backend,
codex/native-inverse-validation-20261110, source closure8441068. No merge/push.

Qualified: CPU/CUDA32/64 N1024/H64/24controls direct-gradient parity, uninterrupted
Tensor parity, two weighted directions and independent scalar differences; GPU64
N4096/H512/144controls best FD4.48e-7/2.31e-6 and products~1e-14. CPU64 complete
24-column JVP306.363s versus one adjoint23.784s, gradientrelative7.32e-15.
Large CUDA32 N16384/H8192/T2.56: forward39.768s,oneJVP158.335s,fulladjoint425.572s;
9.55166GB additional peak live Torch,129checkpoints,128bitwise chunk replays.
This is capacity;144sequentialJVPs~6.33h is extrapolated, not a measured sweep.
Active peers observed, no idle-GPU claim. Allocation is not total process VRAM.

Concrete blocker: cuda32-n128-h8192-audit-r5 child exits1. Seed171 VJP/JVP
-4.049799/-4.049623 versus FD+.003840,+.012517,-.016823; seed391+37.985703/
+37.985691 versus+.008047,+.025101,+.028975 at eps.01/.003/.001. Products pass;
independent errors~100% fail unchanged5% criterion. Queue returns normally after
stopping at failure; NEVER call that a passing scientific check. Failure-analysis-r2
records driver1/orchestrator0 and supersedes r1's ambiguous status label. No
optimizer directory, accepted step, convergence result or best design exists.

Diagnostics: velocity tangent RMS .03176->2144.78 (67536x), position tangent RMS534
in unit box. Prefix FD is already rounding-sensitive by step128; eps1e-5 worsens
initial IC column error to.298 (versus.00316 at.001). Common FP32-rounded states
at1024/4096/8192 have random/propagated fresh-search one-step checks in both
precisions: best FD .00192–.03527FP32; random2.04e-5–5.98e-5 and propagated
1.38e-9–3.70e-8FP64. Products pass. Evidence points toward composition conditioning
plus rounding/branch sensitivity; no individual native defect/physical chaos
proof. This is not all-owner or historical-CSR replay certification.

Forward/statistic controls at same T: baselineJ=.1811302304; halfdt/H16384
J=.1811090559 (-.01169%) versus terminalvelocity6.270% relativeL2 difference.
Dissipation-disabledJ=-.0005377427 (.2969% baseline magnitude, numerical residual).
Uninterrupted and segmented five stored fields are bitwise equal at all184frames;
objective grouping differs2.98e-8. Thus stable aggregate VALUES do not qualify
the long GRADIENT. No continuum/fixed-physical-viscosity convergence claim.

Final owners: native-long-adjoint-r8.py (scientific functions AST-identical to
r3benchmark/r5audit); conditioning-r1.py; local-r1.py; final-analysis-r1.py;
media-QA-r2.py; failure-analysis-r2.py; provenance-r1.py. R8 fixes exported copied
solver context and explicit scalar settings, with final states bitwise matching
prior r3/r7 records. Viewer scalar-record inspector still shows only type summary;
full executed scalar settings are in entry/summary. R6 ablation dataclass-copy
smoke failed before simulation; r7copy.copy repairs it. Only own waiting control/
local queues were replaced, no running solver/peer stopped. Old sources remain.

Evidence root core/experiments/native-long-adjoint-20261110. Final-r8 viewer IDs:
baselinee83036d7549c4f4582fed216934403da; nodiss827bcaf8fc3748be92813679f07103a7;
halfdt23ca577333f745d797095d4d42a23324; uninterruptedb74150c05cef4f11906bed7378bf7217.
All9videos/1725frames fully decode; representative frames/plots inspected. Final
saved fields finite,exact mass,energy drift<2.41e-8. Guards at segment endpoints,
not every unsaved state. Repeated numerical loops omit individual media;
representative controls register and record. All own queues/workers joined.

Checkpoint-r1 is a new snapshot, not a sealed port archive:204payloadfiles /
1229351567bytes,manifest546966126995c94f8d47f9f660437592af4d8d21a32f7b657394f395c0eb7d6d,
independently rehashed. Listed files/source copies preserved; do not overwrite or
rerun its writer. Old sealed receipts/finalizers untouched. No fresh native build
or install; four pinned library bytes verified,20run origins checked. Separate
launch/import/installed-no-Warp owner gates remain inherited. Core layout guard
passes,frontend/Core src diffs empty and Focus byte-exact.

Next actions: isolate first amplification/rounding and selection changes using
common states and complete validated CSR schedules; establish usable precision /
horizon before long optimization. Do not bypass the failed gate with clipping,
detached geometry or a finite-difference optimizer. Fix two continuum translation
phase gauges before claiming identifiable physical designs. Large implicit
pressure adjoints separately need nullspace/restriction and transpose-solver
qualification; the current small Dirichlet adapter is insufficient. Preserve I8
analytic geometry and physical-objective limits below; full ACSPH/dynGPUSPH
wrapper porting remains outside scope.

## I8 current checkpoint — supersedes its earlier active entries

Read docs/native_baffle_ad_2026_11_10.md and the research README first. Canonical launcher/driver native-baffle-run-r4.py / native-baffle-forward-r4.py; final audit native-baffle-analysis-r2.py. Research source closure 1afeb13 (subsequent documentation-only/provenance updates may follow). Forward code uses unchanged Core2054c77, frontend packageb7664d42, boundaries5ac7bf1. No boundaries worktree/source edit was needed yet.

Physical tank[-1,1]x[-.5,.5], cell-centred .5-square column, exact floor-mounted .2-square baffle at x=.25. Nominal initial dry gap .65. Analytic tank and baffle have no wall/ghost particles; off-grid .249/.251 poses preserve initial fluid fields in both precisions. Do not reuse r2/r3 failed fixed-geometry harnesses (immutable ParticleSet replacement, stale clipping, metadata access). R4 repairs only research setup/runtime copies and asserts counts. Earlier grid-aligned r1 trajectory is exploratory, not part of the fixed-geometry matrix.

Evidence root: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-baffle-ad-20261110. Final fixed-*-t06-r4 runs: 900fluid/H1783 baseline, 900/H3566 half dt, 3600/H3566 finer, 900/H1783 no baffle; same t=.6000611569. All complete. Baseline support/contact .2732752/.2880832; fixed1cm .3153434. Every-step rho/speed guards and positive floor/baffle gaps; all1024 decoded saved frames finite, mass exact and inside tank. This is bounded forward evidence, not physical validation or a full every-step tank-containment proof. Videos/viewer IDs and inspected flow plots retained under analysis-r2.

D_nu baseline .03316375 vs no baffle .00593292; half dt+.0524716 relative versus finalvelocity L2+.391950. Integrated statistic is promising, but pose-gradient conditioning has NOT been checked. Finer D_nu−18.57% retains alpha=.01 and changes support-dependent effective viscosity. Use the supported physical-nu parameter in a separately declared matched-viscosity case before interpreting resolution convergence. Density term .16074820 and pressure/continuity work+.14253587 are large; finalization ΔE−.00806570. Full RHS/finalization accounting residual small (~7.32e-5 baseline) does NOT qualify net physical dissipation or a unique defect cause. Split actual pressure/continuity/surface/wall work on common stages next; do not optimize numerical work.

Actual CPU64 native AnalyticBoundary.aggregate with live body pose fails in BOTH reverse and JVP: native.fixed.FixedIndex.evaluate / Native fixed topology derivatives are not implemented. Exact tracebacks in ad-preflight-cpu64-r1/result.json. Additional guards: native.edge._fixed_channels, native.wall.evaluate_wall, native.contact.evaluate. Do not detach continuous geometry to bypass them. Necessary order: discrete topology/control primals only; live edge query/support and rigid-pose products; fused wall contractions; distance/normal/contact and shifting products; actual timestep and integrated-D qualification CPU/CUDA32/64 with independent differences/products and separate import/launch/installed-no-Warp gates. Create a new boundaries worktree from5ac7bf1 if implementation reaches it. No analytic-baffle optimizer has been run or qualified. Full ACSPH/dynGPUSPH production porting remains outside.

All new CUDA runs sequential under gpu.lock; peers left alone. Warm recorded single-sample times include media/guards/viewer and are not performance rankings:63.96/72.41/70.59/30.30s for baseline/half/finer/no-baffle. No new AD-memory claim. Fresh unchanged-boundaries CUDA libraries copied/checksummed under libraries-cuda-r1; Core/frontend pinned libraries unchanged. Ninja/CUDA temporary overlays used for fresh boundary builds; exact build environment in command JSON. Native runs observe Warp not imported, distinct from launch rejection or real installed-without-Warp gates. Old receipts and finalizers untouched. All own queues/scientific/analysis jobs joined. Preserve Focus; no merge/push.

## Earlier I7 workspaces and source closure

Frontend: /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH
Core: /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore
Both codex/native-meshless-solve-ad. Core 2054c77 and frontend package b7664d42
remain unchanged in I6/I7; later frontend commits are documentation only.
Research: /home/lu26029/dev/warpSPHDevelopment/core/research/native-backend,
codex/native-inverse-validation-20261110, closure ac4504343a1f4f057559bf475972528b08e30d6d.
Integrators 33df9b94, boundaries 5ac7bf1, Remote 531547ed unchanged/clean. No boundaries
worktree needed. No merge/push. Preserve unrelated original checkouts/commits.

## I7 qualified scope and limitations

Actual public delta-SPH/mDBC+package symplecticEuler, two fresh RHS, fixed dt,
sampled free-slip circle radius .12 on floor. One horizontal nominal center pose;
fixed rest/ghost stencil, continuous geometry live, selected discrete branches.
No continuum shape, implicit-root, continuous-contact or physical dissipation claim.

FP64 400 fluid/H200: both BFGS modes recover -.32 from -.33 after 11 derivative
evaluations/10 accepted updates, loss~8.45e-21, held-out H300~1.06e-19. Curves agree
to rounding. JVP/reverse loop 238.14 / 597.16 s.
FP32 900/H80: both reach observation goal at 48.49 um pose error, 14 evaluations;
held-out H800 loss .001668, so long prediction is not established.
FP32 900/H800: both stall after 6 evaluations at-.3331902623, loss .003615.
FP32 8100/H1200, t=.1346: warm start from coarse early estimate, both BFGS
modes stall after 5 evaluations at-.3196128011, loss .0005771; pose error worsens.
JVP/reverse loops 496.37 / 924.37 s. JVP GN accepts 1 update then hits representable
pose resolution after worse neighbours; 2 evaluations, 138.72 s, loss .00118477,
strict 1e-12 target NOT met. The 100-iteration cap not reached. Do not claim recovery.
FP32 target is rounded -.3199999928474426; use it for pose/ULP errors.

CPU/CUDA 32 / 64 weighted products and 17-field checkpoint parity pass in selected
cases. Direct replay preserves all continuous fields, body poses and immutable
Verlet metadata; independent clones prevent alias recompute errors. Native JVP
streams under no_grad without reverse history. CUDA graph support here is absent;
unchanged owner changed-pose/operator graph evidence remains separate.
Independent smaller FP64 differences pass. 900/H800 scalar loss differences pass,
but full-column best 9.45e-6 (two-point)/1.065e-5 (fourth-order) miss the 5e-6 criterion.
2025/H1200 full FP64 column grows~1e10; tested differences do not resolve it.
Three full-trajectory control criteria remain failed, checker exits nonzero.
Do not widen criteria, add xfails or call the whole matrix passed.
Saved fresh-search local actions at steps 740 / 920 / 1060 pass independent normalized
differences 7.03e-11 / 3.07e-10 / 2.61e-10; this does not validate the entire column.

## Practical scale and concrete blockers

Repeated CUDA 32 900/H800 medians 27.879 s JVP/84.449 s checkpoint 20 reverse;
extra Torch .084 / 2.786 GB. Direct CUDA 64 400/H200 medians 18.118 / 46.581 s,
extra .085 / 12.580 GB, so checkpoint overhead is not the sole difference.
8100 fluid/24228 total, H1200 shorter-window capacity 43.18 / 128.79 s,
extra .342 / 13.637 GB, product 1.03e-6. Memory is incremental Torch, not total GPU.
Timing includes validation host syncs; setup/media excluded. Peer activity sampled;
no exclusive-GPU certificate. All own GPU jobs sequential under shared lock.

Native 3600/H1600 target fails rho guard at 1230, t=.2069756654, rho=.4858349.
Native 900/H1200 target fails at 1141, t=.3839987549, rho=.4959541. Long 8100/H2400
and 900/H1600 extensions were NOT run. Full Warp 3600/H1600 completes guards,
but has rho_min .6747/max speed 15.38 and no physical validity/energy certificate.
Fourteen initial Tensor fields/dt are exact native/Warp. Tiny early differences
amplify: first common max velocity difference>1e-3 at 558, t=.0938963; position
jump by 576. Both show fast/ejected front particles. Do not treat late Warp as oracle
or assert a specific native defect without common-input equations.
Mixed native-search/Warp-operator control raises int64/int32 StateBundle error;
unqualified interface configuration, not repaired. Full Warp uses its own supported
search/int32 route and fresh retained cache. Failed logs preserved.

Next required work: resolve/restrict mixed-search adapter; common-input native/Warp
and independent FP64 analysis around preceding step 552→558, with matched topology,
pressure/continuity/mDBC/fallback/surface/contact selections and work terms.
Then qualify forward robustness and energy closure under dt/resolution controls
before physical maximum-dissipation placement or motion. Do not modify production
models merely to make AD pass. Existing I4/I5 energy blocker persists.

## Reproduction and evidence

Canonical experiments/native_obstacle_ad_20261110/native-obstacle-run-r2.py owns GPU
lock, logs, argv/source/occupancy and external output guard; driver r11 forces native
backend and reports rounded target. Explicit native library flags/archive fallback
permit replay without disposable caches. Exact old numbers use recorded argv/SHA
and frozen versions. Use --theta=<value> for negative scientific notation.
Analysis r5/qualification r3/mediaQA r3/primalQA r2/provenance r2 are final tools.
Launcher and backend-variable-absent CPU smokes pass. No new native C++ build or
reinstall claimed. Distinct launch/import/installed-no-Warp owner gates are inherited
unchanged-source evidence; all native study profiles observe Warp not imported.

Raw root: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-obstacle-ad-20261110
New read-only receipt: qualification-r1 there; 677 payload files, 1,479,337,855 bytes,
manifest SHA256 8f31cec8f189799cbbb0e75d6ea9716fc571e4ce1225e5363c8c44287113bb67.
Independent rehash checks every payload/no extras. All 43 summary checks, three failed
controls, six exact input pairs, local audits, 17 videos/4153 frames, viewer IDs, raw states,
source/cache/runtime provenance, plots and startup failures retained. Final figures
under runs/analysis-final-r2. All own queues, solvers and monitor joined; no jobs pending.
Do NOT modify receipt or rerun writer r2/verifier r1. Originals retained.

## Earlier completed increments, preserved

I0–I3/I6 remain qualified in docs/native_inverse_validation_2026_11_10.md and
docs/native_gamma_jvp_comparison_2026_11_10.md. Gamma 1600 fluid/H400 matched 200
Adam updates agree; scalar GN64 recovers in 5 updates; FP32 hits local rounding plateau.
No implicit/continuous adjoint claim. I4 exact-state checkpoint/pose AD and I5
constant-translation work feasibility qualified; full physical dissipation/motion
optimization remains blocked. Full ACSPH/dynGPUSPH wrapper ports remain outside.

Older receipts stay read-only:
native-gamma-jvp-comparison-20261110/qualification-r1, 256 files/145959176 bytes,
SHA 245467058c4b23d7cbff75b55e264bb195448f1fcb5dd11a11de86452dfbdb7f.
native-inverse-validation-20261110/qualification-r1, 7447 files/682926175 bytes,
SHA daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee.
Original native AD receipt remains frontend-native-meshless-solve-ad-20261109/
qualification-r1. Never rerun their finalizers or alter their source/evidence.
