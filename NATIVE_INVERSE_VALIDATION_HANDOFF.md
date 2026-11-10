# Native inverse validation — fresh-session handoff

Active follow-up I7 (10November2026): delta-SPH fixed-obstacle JVP/reverse optimization and particle/horizon scaling. Register under existing inverse plan; controlled pose recovery first, physical maximum dissipation remains blocked by the budget defect. New evidence only; no old receipt/finalizer changes.

I7 current qualified increment: all CPU/CUDA FP32/FP64 products pass and all17 checkpoint fields are exact. Independent FP64 field differences converge. Both CUDA FP64 nx40H200 pose optimizations meet strict1e-16 target after11 derivative evaluations/10accepted updates: x=-.32000000001761125 JVP / x=-.3200000000176118 reverse, loss8.45e-21. Paired pose difference<=6.66e-16m; all initial/target arrays exact. JVP/reverse optimization-loop totals238.14/597.16s including trials, excluding initial case/target and final best verification. Canonical driver r7 supports exact --theta, explicit --core-library/--frontend-library (archive fallback) and --fd-eps. CPU archived-library smoke passes. Scientific r2/r3 runs remain frozen unchanged.

I7 latest results: early FP32 nx60H80 both methods meet1e-12 loss target after14evaluations at identical rounded x=-.3200484812259674 (48.48um error); JVP/reverse60.73/125.15s. Full FP32 nx60H800 both stall at same wrong x/loss, not recovered. Repeated full FP32 derivative medians27.879/84.449s JVP/checkpoint reverse, extra~.084/2.786GB. nx60H400 product1.19e-6, JVP14.325s/.08356GB, reverse41.991s/2.3756GB. nx90H1200 (2025fluid/9475total) product1.31e-6, JVP42.049s/.13390GB, reverse124.335s/5.221GB, but huge theta gradient~-667100 needs conditioning/independent qualification. nx120H1600 target fails unchanged density guard at step1230,t=.2069756654,rho=.4858349; long8100/H2400 was NOT run. No useful/full-scale gradient claim from products alone.

Completed queues: optimization29101 all4; scale1650 exits1 at target guard; early62730 all2; CPU4656, initialCUDA11278 and archived-library22985 all0. Remaining queued/running under shared lock: repeated benchmark46103 (summaries done, join); long FP64 nx60H800 check83250; direct small FP64 benchmark5785; fixed-n60H1200/H1600 horizon55320 (stop on guard); representative media38387; growth trace32/64 nx90H1200 and independent fine64 differences40858; shorter fine nx120H800/nx180H1200 capacity85151; native/Warp guarded primal recording50621 (fresh per-run Warp cache). Old control queue26901 was canceled only while blocked with no child, replaced before any GPU work; superseded-r1 JSON records reason. Occupancy monitor16549 exits after own queues finish. Trace CPU smoke73643 passed. Source research1c99416; canonical ordinary driver r7, growth r8, recording r5, primal-control r2. All sources frozen in experiments/native_obstacle_ad_20261110; evidence root core/experiments/native-obstacle-ad-20261110. Inspect summaries/logs and live processes before restarting anything. No package/default/model changes. Pending: finish controls, media full decode/visual QA, final provenance, analysis and new immutable receipt, then update index/phase/handoff. Never rerun old receipt writers.

I7 live update supersedes queue statuses above (source85108b9): completed benchmark46103, long-check83250, direct5785, horizon55320, traces40858, short-fine85151; join tool sessions as needed. Short-fine capacity8100fluid/24228total,H1200,t=.1346 fits.342GB JVP/13.637GB reverse,43.18/128.79s,product1.03e-6.3600fluid/H800 uses.190/6.440GB,28.20/83.11s,product2.39e-6. Direct small F64 repeated JVP18.118s/.085GB,reverse46.581s/12.580GB. Fixed900H1200 target fails at step1141,t=.38399875,rho=.495954;H1600 skipped. Long F64900H800 loss FD passes1.66e-6, full-column FD best9.45e-6 misses declared5e-6; do NOT relabel pass. Fourth-order independent control session15132 preserves threshold. Trace2025H1200 F64 column norm1.01e10 and no converged tested FD window; normalize and audit local actions before diagnosing AD versus conditioning. Saved growth states available (steps740/920/1060F64). Local audit session10591; fine-refine session77858 waits for its5e-6 gates, then both modes at8100/H1200 initialized from coarse early theta=-.002424003090709448. No large refinement claim yet.

Media38387 exited2 after first2videos because argparse treated a tiny negative scientific-notation theta as an option. Fixed with --theta=<value>; resumed remaining videos session4279, new outputnames r6; first2r5 media retained. Use media QA r2 (not r1). Native/Warp primal-control session50621 (fresh retained WARP_CACHE_PATH), coarse guarded record11110. Old control26901 was canceled only while waiting with no child; no peer stopped. Occupancy monitor16549 remains until own queues finish. CPU trace smoke73643 passed. Remaining work: finish local audit/fourth FD/reference controls/refinement; record fine refinement if successful; run media full decode/visual QA, final grouped analysis r2 plus trace interpretation, provenance r2, qualifier r2 (preserve unresolved field control), NEW receipt writer/verifier r1 once all own processes finish. Receipt writers are prepared but not run. Do not rerun older sealed writers.

Latest completed closeout:10November2026. Read PLANS.md,NATIVE_INVERSE_VALIDATION_PLAN.md,
[practical report](docs/native_inverse_validation_2026_11_10.md) and the new
[gamma comparison](docs/native_gamma_jvp_comparison_2026_11_10.md). Preserve Focus.

## Workspaces and qualified scope

Frontend /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH;
Core /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore,
both codex/native-meshless-solve-ad. Core2054c77 and frontendb7664d42 package source
remain unchanged in I6; subsequent frontend commits are documentation only.
Research /home/lu26029/dev/warpSPHDevelopment/core/research/native-backend,
branch codex/native-inverse-validation-20261110,final6c76b04. Integrators33df9b94,
boundaries5ac7bf1,remote531547ed unchanged; no boundaries worktree needed.
No merge/push. Keep unrelated original-main commits and edits out of this work.

I0–I3 and I6 are qualified in their reports' bounded scopes. Native port and
original AD/timing closeouts remain completed, separate work. I4 selected AD and
exact-state checkpointing are qualified; I5 constant-translation actuator-work
feasibility is qualified. Physical maximum-dissipation optimization remains blocked.

## I6 completed gamma comparison

Actual CompSPH/packageRK2,B7,NoScheme,expanded pairs,1600particles,400steps,
dt.000075,fixed initial specific energy and direct rounded gamma5/3 truth.
Same bounded gamma(theta),same200Adam updates (.08x100,.02x50,.005x50).
All18initial tensor fields and target velocities are exact across modes.
Both FP32 methods select gamma1.6666667461395264,loss1.09825837e-9,
heldout800loss1.45739696e-8; finalgamma1.6666643619537354,loss2.39067766e-9.
Both FP64 methods select gamma1.666666734151749 (JVP one double ULP higher),
loss2.422834e-14,heldout4.094137e-14; finalgamma1.6666642089024557,
loss3.21358744e-11. Best is among200pre-update evaluations; final is separate.
No material convergence difference. First70 losses4.33e-8/4.43e-8 FP32 and
3.446624e-8 FP64; going longer helps but reduced lr also contributes equally.

12sampled products plus20shared-theta audits pass; independent FP64 scalar/field
checks and conserved-quantity tangent identities pass. CPU one-thread full
reverse/JVP medians24.2875/14.9114s FP32,26.7367/19.2223s FP64. Repeated co-run
CUDA4.7840/5.2672s FP32,6.5495/6.1353s FP64. Active peer observed; no idle-device
ranking. Independent training elapsed-time ratio is confounded by changing load.
Additional Torch allocation335.689/3.148MB FP32,623.851/5.330MB FP64; JVP stays
3.148MB at50/400/800steps while reverse grows42.819/335.689/670.397MB.

Full residual-column JVP scalarGN (different optimizer) reaches FP64 strict1e-14
loss after5accepted updates/6JVPs, gamma1.6666666666636623,train4.8e-23,
heldout8.1e-23;147s CPU/53s co-runCUDA. FP32 CPU/CUDA line searches stall after5
accepted updates near1e-9,strict target NOT met. Local ULP grid and matching
JVP/VJP explain numerical roughness; no tolerance/default/AD-owner changes.
New target direct5/3 differs one FP32 ULP from older bounded-truth70update study;
compare first70vs200 within the new runs. No implicit/continuous adjoint claim.

Six Vispy/viewer videos fully decode2406frames; initial/mid/final samples inspected,
best velocities match optimizer bitwise, positive rho/u and cyclic order(winding1)
pass. Independent peak energy drift6.713e-7,momentum9.744e-8. Repeated short
optimization/FD evaluations intentionally omit individual videos. All own queues
and occupancy monitor exited0; no GPU jobs remain. GPU lock used sequentially;
other sessions were neither stopped nor messaged. All source/library hashes match.
Distinct import/launch/installed-no-Warp gates are inherited unchanged-owner
qualification; do not claim a fresh C++ build or rerun old sealed finalizers.

I6 receipt:
/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-gamma-jvp-comparison-20261110/qualification-r1
256payload files,145959176bytes,independently rehashed manifest SHA-256
245467058c4b23d7cbff75b55e264bb195448f1fcb5dd11a11de86452dfbdb7f.
Sources,argv,raw timings,controls,states,media,viewerIDs,source/library hashes and
PNG/PDFs included. Originals retained. Do NOT modify receipt or rerun its writer.
Final analysis script is native-gamma-jvp-analysis-final.py; qualifier-r2,
media-qa-r1,timing-context-r1 and provenance-r1 are in the research source folder.
If a future idle-GPU timing is requested, create a NEWrun and inspect occupancy;
do not stop peers, rewrite current results or begin a broad tuning campaign.

## Physical blocker and next development action

I4/I5 fixed-before-motion decision persists. Dam-break900fluid/5782total,H800
reverse fits2.814GB additional Torch via exact-state chunk20 checkpoint replay;
carry all17continuous accepted fields AND immutable discrete Verlet metadata.
Direct uncheckpointed reverse OOMed. Selected FP64 pose differences/JVP products,
changed-input pose CUDA graphs and work attribution are qualified. Placement
prototype x-.32->-.3125 improves modeled viscous score8.82%,then strict line search
stalls. Invalid density-collapse trials and an independent grid are retained;
there is no physical/global maximum-dissipation design claim.

Energy residuals before contact bookkeeping remain about9% at halfdt/5.8% finer;
fixed/moving developed work controls leave large defects. Isolate pressure/
continuity,boundary/surface/contact/stencil work and qualify a stable energy-
consistent base under dt/resolution controls before physical placement or motion.
Constant translation includes actuator work; arbitrary acceleration/torque/free
bodies and full motion optimization remain unsupported. Do not optimize low
kinetic energy alone. Preserve every-step research guards and production behavior.

Earlier inverse receipt remains read-only:
/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-inverse-validation-20261110/qualification-r1
7447files,682926175bytes,manifest daa4cd01fe09acd94921790db99242b7d3dd4b6b03c568d3bcbe5ae7d21228ee.
See original report for separate constrained mass/tracked-position tasks,failed
identifiability control,no-Warp installation52passes/4CPUgraphskips and23videos.
Full ACSPH/dynGPUSPH native wrapper porting,production dual-time behavior changes
and neural solver-loop studies remain outside this current qualification.
