# Native inverse validation — fresh-session handoff

Latest active checkpoint: 10 November 2026, I9 long many-control adjoint. Read docs/native_long_adjoint_2026_11_10.md.
Previous bounded checkpoint: I8 downstream analytic square baffle.
Forward setup is qualified in the scope below; design/analytic-AD requirements remain open.
Prior bounded closeout: I7 circular obstacle task. Read PLANS.md,
NATIVE_INVERSE_VALIDATION_PLAN.md and docs/native_obstacle_ad_2026_11_10.md.
I8 user correction supersedes the circular geometry for new work; I7 evidence remains preserved. Preserve the user's Focus (ACSPH).


## I9 active — many-control long-horizon trajectory adjoint

User rejects another small geometry inverse proof and requests a substantially longer/larger useful adjoint task. Registered before investigation. Research owner experiments/native_long_adjoint_20261110/native-long-adjoint-r3.py (r1/r2 retained); research3486602/4c66d99, Core2054c77/frontend packageb7664d42 unchanged. Fixed-spectrum periodic CompSPH decay: 144 independent half-plane Fourier phases, fixed modal amplitudes, analytically divergence-free/zero-mean initial velocity, exactly normalized kinetic energy .125 per unit mass. No boundary geometry or actuator work. Real public native CompSPH and package RK2; NoScheme supports and expanded compatible energy. Time-mean dimensionless ideal-gas entropy increment is a modeled dissipation statistic, not a certified continuum viscosity objective. Fixed spectrum prevents adding energy or selecting shorter initial wavelengths.

Manual segment reverse is the exact finite-algorithm discrete trajectory adjoint (mathematically backprop), with all accepted continuous Tensor restart fields and immutable cloned native CSR metadata. Continuous geometry remains live within/reconnecting segments. Segment caches are rebuilt identically in primal/replay. Every replayed Tensor must be bitwise equal before its VJP is accepted. Root/pressure adjoints are not claimed; existing small Dirichlet IISPH residual does not justify a large closed pressure problem.

First gate: CPU/CUDA FP32/FP64,1024particles/24phases/H64,4chunks. Gradients agree with full unrolling and uninterrupted fields are bitwise equal. Two random weighted JVP/reverse identities per selection and independent differences pass the PREDECLARED 1e-3FP64/5e-2FP32 relative scalar criteria; FP32 differences resolve only percent accuracy and must not be presented as high-accuracy columns. CPU64/CUDA64 best FD errors below1.4e-5/2.6e-6. Initial 4096/H512 CUDA32 representative viewer/Vispy video complete; mediaQA not yet closed.

External evidence root core/experiments/native-long-adjoint-20261110. Active scale queue /tmp/long-adjoint-scale-queue-r1.py (session85475): CUDA64 4096/H512/144controls long derivative gate; only if passing, recorded CUDA32 16384/H8192 then primal/JVP/adjoint benchmark. Shared gpu.lock held sequentially; active peer observed (47–54%util at queue entry), no idle-GPU speed claim. CPU checks sessions30860/72934 complete; pilotGPU39944 complete. Tight repeated derivatives/optimization/timing omit individual media; representative long trajectories register and record separately. Do not rerun old sealed writers. Latest scope pending long gradients/physical statistics/optimization. Preserve Focus; no merge/push.

I9 second checkpoint: 4096/H512/144phase FP64 weighted products and independent differences pass;16384/H8192CUDA32 forward and184decoded video frames qualified for finite/conservation scope (max saved energy drift1.86e-8). Long primal39.77s/JVP158.34s co-run observation. Its large tangent magnitude remains a concern. Active benchmark85475 is reversing128chunks; followup98651 waits for the same lock and MUST independently audit the saved long gradient before basis/12update optimization/halfdt media. Controls96372 waits to record uninterrupted and no-dissipation primals. Entry/source/function parity and constraints receipts retained externally; researchc66b3c5. CPU/pilot/mediaQA jobs joined. Detailed task, objective, first checks and limits in the new public report. Per-segment guards are not every-step field certification.

I9 third checkpoint: large benchmark complete (session85475joined): primal39.7677s,oneJVP158.3352s,adjoint425.5720s,9.55166GB extra live Torch,129checkpoints/bitwise replay. Full-gradient norm248.84; NOT yet a usable optimization gradient. Signed independent audit98651 is active and remains a strict prerequisite for its12update optimizer. Conditioning61385 waits underlock to compare identical step prefixes and save common-state restarts; controls71470 waits for smoke-qualified r7 uninterrupted/no-dissipation videos. Own waiting controls96372 was terminated before acquiring lock after its scalar-record dataclass-copy smoke failed; no scientific job/peer was stopped. R7 uses copy.copy for the host value record, smoke passes; original failed smoke/source retained. CPU64full24column basis96873 active. Research8f1b0f0. Maintain these queued sources frozen; do not infer long-gradient validity from smooth forward/conservation.

I9 fourth checkpoint: strict long audit98651completed/exit1; NO optimizer/best/halfdt-followup jobs started. Failure-analysis-r1 parses both exact directional cases from retained logs. Seed171 reverse/JVP−4.04980/−4.04962 versus FD+.003840,+.012517,−.016823; seed391+37.98570/+37.98569 versus+.008047,+.025101,+.028975, eps.01/.003/.001. Weighted identities pass; independent FD criterion5% fails~100%. A useful long gradient is concretely blocked; not a convergence/update-budget claim. Prefix conditioning61385 is now active;71470uninterrupted/no-dissipation and43618baselinehalfdt wait for GPU. Common-state local checks89975explicitly await conditioning summary outside GPUlock, then acquire it. Earlier own waiting local44643terminated beforeGPUlock only to add this dependency; no solver/peer stopped. CPU64basis96873joined:24columns306.3626s versus adjoint23.7843s,12.88x,gradientrelative7.32e-15. Research07028cb plus failure-analysis source pending retention. Continue diagnostic/physical gates, then record exact supported scope; do not run optimization around this failed gate.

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
