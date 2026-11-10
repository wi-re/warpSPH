I6 checkpoint3: BOTH CUDA32 matched Adam runs finished200updates. Exact equality of all18initial tensor fields, target velocity, best and last terminal velocity arrays across methods. Maximum gamma discrepancy anywhere in their histories4.768e-7. Reverse/JVP both bestgamma1.6666667461395264, bestloss1.0982583731333762e-9, heldout800loss1.4573969586706426e-8; lastgamma1.6666643619537354,lastloss2.390677655839113e-9. First70bestloss4.3257721e-8reverse/4.4311751e-8JVP. Reverse cumulative evaluated1697.44s/JVP893.46s are CONTENDED and not a speed ratio: a temporary quiet window ended and active peer2857929 returned. Source/target bytes match. CUDA64 sampled products passed max2.14e-15 relative; FD best errors up to3.05e-7. GPU64benchmark/thenJVP200/thenreverse200 and50/800horizon benches still pending/active in primary session90350. Supplement31967 WAITs same GPU lock: rebench400bothprec, GPU scalarGNbothprec,6Vispy/viewer videos(initial/target plus4best). Occupancy10289 still active; stop its own monitor only AFTER both queues and all GPU work complete. Researchc8d473c freezes supplement, qualifier-r1, conservation and renderer; analyzer-r2 still selects first duplicate benchmark block, so create r3 to prefer newest block before final figures! Qualifier currently expects4completed main optimizations. Public comparison report must be rewritten at final closeout to remove stale in-progress paragraphs. Core2054 unchanged; frontenddcf03869 docs only. All physical dam-break blockers unchanged.

I6 checkpoint2: CPU benchmark complete (400steps1600particles) FP32 reverse24.2875s/JVP14.9114s; FP64 reverse26.7367s/JVP19.2223s, tight ranges. CPU64 full field JVP differences converge below9.2e-7 at epsilon1e-7. Scalar GN from residual JVP: CPU64 five accepted updates, gamma1.6666666666636623,loss4.80e-23,heldout8.08e-23,total147s; CPU32 stalls after5accepted atgamma1.6666661500930786,loss1.84e-9,heldout1.69e-8 (strict1e-14 NOT met). FP32 ULP grid shows roughness/zero only exact target; JVP/VJP agree2.92e-11absolute at near-optimum points. Researchbffd1db retains all scripts, including analyzer-r2. State sensitivity and interim GN/compute/ULP PNG/PDF inspected or retained in external study. New targetdirect5/3 versus older bounded-truth FP32 one-ULP shift is documented; compare70vs200 within new runs. CUDA32reverse is~170/200; other three200updates still queued, no final comparison claim yet. CPUqueue complete; profile/GN/ULP auxiliary CPU jobs complete. GPUqueue session90350 and occupancy10289 remain active. Need finish all, check same initial/target tensors across modes, render final representative Vispy/viewer trajectories, analyze with /tmp/native-gamma-jvp-analyze-r2.py to NEWdir, retain/verify provenance/evidence, update report/phase/index/handoff and commit. No code/model changes.

I6 derivative checkpoint: CPU32 H50/CUDA32 H400 identical JVP/reverse primal velocities, relative gradient max7.40e-7. CPU64 H400 products3.11e-15 and independent FD max best3.06e-7. Four200-update CUDA optimizations queued sequentially (32reverse,32JVP,64JVP,64reverse), plus CPU and horizon benchmarks; none should be claimed complete until summary.json exists. Parent sessions90350GPU/78120CPU, occupancy10289; all own jobs. GPU lock /tmp/warpsph-gpu-coordination/gpu.lock. /tmp/native-gamma-jvp-queue-{cuda,cpu}-r1.log and external study logs stream progress. GPU peer activity strongly contaminates timing; record ranges, do not rank based on first median. Research99cae7c; frozen script /tmp/native-gamma-jvp-r1.py. Public new comparison report records setup. Analysis/profile/occupancy scripts started in /tmp, must retain/commit them and finalize media/evidence after completion. Physical dam-break blocker unchanged.

I6 ACTIVE follow-up (10 November): user requests gamma JVP versus reverse discrete-adjoint compute/memory/convergence, beyond70updates. Keep the existing physical dam-break blocker. Sources start under /tmp; evidence will be a new native-gamma-jvp-comparison study. No numerical/library changes intended.

# Native inverse validation — fresh-session handoff

10 November2026. This practical follow-up is distinct from the completed native
port/timing audit. Read NATIVE_INVERSE_VALIDATION_PLAN.md, PLANS.md and
[public report](docs/native_inverse_validation_2026_11_10.md). Focus is unchanged.
No merge/push. All work is in the paired isolated codex/native-meshless-solve-ad
worktrees: frontend /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH;
Core /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore.
Baseline front36b524dd/Core0ad1b0b; new Core2054c77, frontend8fadfa83 plus the
current graph-test/report closeout. Boundaries5ac7bf1 untouched; no new worktree
there was necessary. Preserve unrelated main changes and all sealed receipts.

I0–I3 are qualified in the report's constrained scope. I4 has qualified selected
AD products and exact-state reverse checkpoint replay, plus a real bounded
placement experiment. I5 has constant-translation actuator-work feasibility.
**Physical maximum-dissipation placement/motion is blocked:** energy residuals
remain9% at halfdt/5.8% finer before contact bookkeeping, numerical invalid
placements exist, and an independent grid beats the stalled gradient point.
Do not call it a physical optimum, optimize artifacts, widen tolerances, detach
geometry or change production wall/pressure defaults to make it pass.

Qualified maintained repairs:
- Core2054c77: native radius/Verlet consumes primal-only discrete search/control
  snapshots in both AD modes. Live physical geometry survives. Core6-case
  Verlet tests and actual CompSPH trajectory/contact2-case tests pass distinct
  source import/launch gates for CPU/CUDA32/64.
- Front8fadfa83: rigid transforms stack live scalar tensors; pose integration
  assigns tensors to preserve leaves/history. Four shape/precision regressions
  pass CPU/CUDA, both old implementations fail isolated controls;10-step old/new
  primals bitwise on both devices. Two added changed-input CUDA graph tests
  replay forward/VJP/JVP in32/64 under source import/launch and installed guards.
- Fresh normal no-Warp installation /tmp/native-inverse-installed-r4/environment.
  Final matrix52passes+4expected CPU graph skips. All970frontend+526Core tracked
  package files match installed bytes. Existing native .so caches reused with
  pinned hashes (Python-only changes; no new C++ build claim). Failed installer
  attempts missing overlays/ninja retained. Core layout checker passed.

CompSPH actual public RHS/packageRK2: N1600 gamma1.95->1.66659093 at400steps,
heldout800steps loss7.96e-8. Separate16-coefficient positive fixed-total-mass and
tracked-position tasks reduce train/heldout errors. Velocity/density-only
position inversion failed identifiability and remains a failed control. Fixed
prescribed dt,NoScheme supports,fresh native CSR lifecycle,expanded pair storage,
known specific energy fixed when gamma varies. Exact-rest compression viscosity
is nonsmooth; selected slope twice symmetric difference is intentional. Smooth
FP64 H50 independent derivatives converge; gammaH400 matches2.89e-8. Recorded
mass/energy/momentum/positivity/order checks pass; raw block index order was an
incorrect crossing diagnostic, corrected using initial spatial order/cyclic gaps.
Costs at N1600/6400/12800,H16/64 measured with one CPU thread and occupied GPU.
No performance campaign or numerical-default change.

Dam sources /tmp/native-inverse-dam-checkpoint-r10.py and strict-r13 preserve
all17 accepted tensor fields bitwise. Carry detached immutable Verlet metadata
across chunks as well as live continuous state/pose; otherwise summation order
changes. Reverse chunks20 reduce additional peak Torch allocation to2.814GB
for900fluid/5782total,H800 (8.63s forward/77.15s backward). Direct reverse OOM
(84.28GiB process,58.60GiB Torch allocated). JVP streams directly, not through
reentrant checkpoint. Failed r7 repeated-recompute stall with aliased outputs was stopped (only own
CPU process; independent output tensors resolved it); r9 rebuilt-search drift is retained; r10 fixes both. Selected
FP64 H200 gradients match fine differences1.36e-8; long FP32 weighted dot1.06e-5.

Placement r10 moves x-.32->-.3125, modeled score.01514468->.01648078 (+8.82%).
A higher trial-.311250001 transiently reaches rho.490542 at t.261496, missed by
coarse progress but rejected by every-step strict-r13 guards. Strict resumed
line search stalls;5-point grid finds larger modeled values with bad budgets.
This is not a convergence/global/physical design result. Every-step guard is a
research harness constraint, not a production behavior change.

Motion-work-r12 and developed-r15 attribute pressure/viscous reference-volume
parts and noPen impulse numerator/count shares. W=U_body dot fluid reaction;
relative viscous dissipation=W_visc minus fluid viscous kinetic power. At U.03,
CPU/CUDA64 short differences/JVPs validate work and viscous products. Developed
parts match production force calls, roundoff when parts added; active contact
shares checked. No-Warp real boundary-context gates r16 cover source import,
source launch and normal installation on CPU64/CUDA32 (3steps+products).
Fixed/moving900fluidH800 videos at x-.3125: W0/-.006349; energy loss.003498/.016399;
viscous.010105/.010121; contact.011148/.004296; remaining defect-.073066/-.061213.
A lower terminal energy is not pure dissipation. Constant body kinetic energy
cancels on this time window; startup, arbitrary acceleration/torque/free bodies
and a full motion optimization remain unsupported. Sampled rest stencil/ghost
construction is frozen; this is not a continuum shape derivative. Investigate
boundary pressure/continuity, surface switches, contact/stencil geometry and
energy closure before the requested physical design or neural solver loops.

All GPU work sequential flock /tmp/warpsph-gpu-coordination/gpu.lock; peer979363
~5GB remained untouched, low observed activity. No idle-hardware certificate.
Representative initial/target/final/control videos use Vispy and viewer adapter;
23videos decoded, sampled frames inspected. Repeated short inverse/FD trials
intentionally omit per-evaluation media, as declared before the campaign.
Research commit `55cb1a769bb0bcf2c3e930377f2282eb6712d596` on
`codex/native-inverse-validation-20261110` retains101 exact sources plus manifest
and README. Qualified maintained frontend code/tests are3f487ab2; Core2054c77.
Final receipt (independently rehashed):
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-inverse-validation-20261110/qualification-r1`
7447files /682926175bytes, manifest SHA-256
`daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee`.
It includes passed and failed controls, exact wheel/package sources, logs,
arguments, source/library provenance, states, videos, decoded audit frames and
curated PNG/PDF figures. Existing sealed .so copies were hash-verified and are
referenced read-only; originals and old archives were not modified or removed.
No scientific run or GPU queue remains active. Both maintained worktrees and
the research branch are clean after the receipt documentation commit.

Resume at the concrete physical dependency: isolate discrete pressure/continuity
and boundary/surface/contact work at frozen developed states, then qualify a
stable energy-consistent dam-break base under dt/spacing controls. Preserve the
current selected-branch AD proof and every-step guards. Only after fixed physical
placement qualifies should full bounded motion optimization add actuator work,
displacement/force budgets and general driven-body dependencies. Current constant
translation is feasibility, not that completed task. ACSPH production behavior,
full wrappers, numerical defaults and the old sealed AD receipts remain untouched.
