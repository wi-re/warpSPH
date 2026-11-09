# Native meshless and solve AD — fresh-session handoff

Index: [PLANS.md](PLANS.md). Plan: [NATIVE_MESHLESS_SOLVE_AD_PLAN.md](NATIVE_MESHLESS_SOLVE_AD_PLAN.md).

9 November 2026: new post-port follow-up, not an extension of incomplete N0–N3.
Frontend worktree: /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH
Core worktree: /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore
Both branches: codex/native-meshless-solve-ad. Baselines 23de8c7c / c2b8aaf.
Boundaries baseline 5ac7bf1; no boundaries worktree or changes needed yet.
Original frontend is dirty with an unresolved unrelated conflict; leave it intact.

NEXT A1: reproduce exact four CPU FP32 Inutsuka linear-volume solver 1/4 order 1/2
reference-position VJP failures; isolate native and Warp errors using independent
identical-rounded-input equations. Then implement and qualify meshless and solve AD.
Do not widen tolerances, xfail, modify sealed receipts/finalizers, reopen unchanged
CompSPH owners, merge/push, or launch performance research. Keep Focus unchanged.
Record exact commands, failures, supported scope, provenance and next action here
after each qualified increment. Use GPU lock and inspect occupancy.


## A1 in progress — current work

Read the A1 working checkpoint in the plan. Implementation is present but not yet
committed/closed. CPU32 final focused owner library passes 575/27 skip with one
precision-subprocess exclusion; final FP64/runtime/CUDA/overhead gates remain.
Native library hash b09013a575a9a8128b172543f87fe7d3c607f36e0d0dcb0879a74521ac594917.
Core remains source-clean and unchanged. Broad baseline found 19 volume-profile
failures plus TRRS negative-width and HLLC negative-pressure failures; all remain
recorded in /tmp/native-ad-a1-* logs. Independent regressions detect both old
local pullbacks. Exact checked branch certificates preserve literal decisions;
do not restore the rejected margin guard. HLLC floor offset/velocity-frame fix
changes formerly invalid floor primals only; ordinary bitwise control pending.

Drivers /tmp/native-ad-entry.py and identical /tmp/native_ad_entry.py explicitly
select paired source paths, native library paths/hashes and Warp CPU device.
NATIVE_AD_SOURCE switches to /tmp/native-ad-baseline-snapshot/src (exact git
archive 23de8c7c), NATIVE_AD_FRONT_CACHE switches focused/full caches.
Fresh focused build: /tmp/native-ad-a1-build.py. Full build rejects Warp imports:
/tmp/native-ad-full-build.py; full cache needs final dependency rebuild.
Never test while a dependent library is still being rebuilt: match logged hash.
Native Core library /tmp/native-fp32-range-cache-cpu-r1 has qualified unchanged
source provenance; log hash 147d4576d330d6771f70bdc8f74166c804eaeeefb913449dc00d5edd13351e5d.

GPU queue /tmp/native-ad-gpu-queue.py is already waiting on the shared lock and
will build /tmp/native-ad-a1-cache-gpu-r1 then run both precisions sequentially.
Its log /tmp/native-ad-gpu-queue.log must be checked before any other GPU work.
No peer processes/messages. Rejected process-pattern interruption was avoided by
interrupting only our own test session handle; r3 owner log is an interrupted
preflight, not qualification. Current source device is explicitly CPU for CPU
runs, including implicit-device legacy Riemann tests.

Git's nbstripout clean filter reports five baseline notebooks as dirty despite
byte identity to HEAD. Use git -c filter.nbstripout.clean=cat for accurate status;
do not stage or rewrite those notebooks. The ordinary primal old-cpu32.pt capture
was invalid (old driver module ignored source selector); use old-cpu32-r2.pt.
New-cpu32.pt has the repaired-source capture. /tmp/native-ad-primal.py captures
576 tensors per precision (144 profiles × two backends × two outputs).


## Latest CPU closeout — supersedes earlier working paragraphs

A1 CPU increment is qualified: complete-library owners FP32 579/27 skip and
FP64 594/12 skip, zero failures. One redundant precision-subprocess test is
excluded; both full precisions run explicitly. Final native library:
/tmp/native-ad-a1-full-cache-cpu-r1/warpsph_frontend_stable_cpu/warpsph_frontend_stable_cpu.so
SHA256 468b8bb32ec13b5b9c2878ab04da53a5aae8ad791e95551e930328afdf8afd8f.
Core committed 45fb9e8: Warp scalar-only AD parameter records captured by value.
This resolves the full-suite FP64 composed Godunov failure, which read outside a
one-row inactive acceleration after parameters changed. The new independent Core
map and actual frontend delayed-parameter regressions detect the old bridge.
No Core native C++ input changed. CPU launch/import/installed gates each pass
four tests per precision. Final installed prefix /tmp/native-ad-a1-installed-r2;
all package and native-input sources match maintained code. Source consistency
JSON and final gate logs use final/r3 names; older r1/r2 attempts are not closeout.

Read docs/native_inutsuka_pullback_repair_2026_11_09.md for exact original four
node IDs, broad 19-profile baseline failures, independent equations, additional
inherited signed-width/HLLC-floor defects, branch semantics and overhead.
Raw evidence pending/retained at the new a1-cpu-r1 receipt (no old finalizers).
1,152 ordinary primals are bitwise equal; 270 frozen controls preserve literal
primals/categories and tested singular/cutoff gradients. CPU VJP/JVP overhead
17%/21%; saved tensor bytes unchanged; no tuning campaign.

NEXT: inspect /tmp/native-ad-gpu-queue.log before any GPU work. The single queue
is waiting on the shared lock and will compile and test both precisions. Do not
stop peer processes or send messages. After owner checks, add CUDA Core scalar
capture, independent floor/consumer checks, final full-library/source consistency,
separate source launch/import/installed-no-Warp gates and changed-input graph
controls. A1 must not be labelled fully qualified until those gates pass.
A2 may progress on CPU while the external CUDA gate waits, after this qualified
CPU increment, using separate evidence and caches. Audit actual public MFM/MFV
execution first; then geometry/reconstruction/flux/rates/temporal AD, then solve
residual/transpose actions, convergence/nullspace/history and ACSPH reuse.
No merge or push. Original main checkouts/Focus/boundaries remain unchanged.

## Active working checkpoint — supersedes prior NEXT text

Original checkouts/main refs remain excluded. Worktrees are the managed paired
`native-meshless-solve-ad` / `native-meshless-solve-ad-core` paths above. Branches
remain `codex/native-meshless-solve-ad`, frontend e971849e and Core 45fb9e8 before
these uncommitted refinements. Do not merge/push. Use nbstripout clean=cat.

A1 CPU refinement: preserve literal primal, certify wide local branches, now
accumulate FP32 Inutsuka cotangents in double, coalesce actual Tensor-identity
aliases before final rounding (native gradient_cast.h). Capture alias labels in
forward, not reconstructed saved-Tensor Python identities. Warp query Gaussian
width shadow is hoisted outside the neighbor loop. Wide scalar parameters use
identical FP32-rounded gamma/dt/shock. Independent cubic/acoustic rarefaction
regressions added; all 11 independent Inutsuka CPU tests pass.

New CUDA evidence: `/tmp/native-ad-a1-accum-cuda-float32-r2.*`: 314 pass/9 skip;
float64-r2: 323 pass. Includes changed-input capture and independent rarefaction
width products. Focused GPU library accum-cache-gpu-r1 SHA256
9c14a9184ef97decc695316814d5e02d11027f4f584c422e9d30ba884ed19358.
The earlier r1 CUDA test preflight had a wrong cwd and ran no tests; not evidence.

Two other inherited CUDA FP32 Godunov failures were proven on original baseline:
HOCT4 position bar and viscosity JVP/VJP consistency. Independent 1D equations
expose first inaccurate differentials: viscosity q*f''+2*f' cancels singular
terms; Hessian B subtracts nearly equal 1/r terms. Paired Core native/Warp now
use 6q(1-q) for 1D viscosity mixed support derivative and a factored equivalent
regularized 1D FP32 Hessian B. Singular/near-origin convention is retained.
CPU changed owners + independent equations: FP32 544 pass/27 skip, FP64 559
pass/12 skip, zero failures (`native-ad-a1-kernel-cpu-*-r1`). Frozen A1 source:
/tmp/native-ad-a1-kernel-source-r1. GPU queue **currently active**:
/tmp/native-ad-a1-kernel-gpu-queue-r1.log (session 21176). It owns/waits on the
shared GPU lock; do not start parallel GPU work. It finished Inutsuka both
precisions and is building/testing Godunov both precisions. Latest full gates,
current-source provenance, overhead and new receipt still required before A1
final qualification/commit. Initial a1-cpu-r1 receipt remains immutable.

A2 implementation is CPU-active after qualified A1 CPU increment. Actual native
moments, gradients, selected-extrema limiter and full material-aware pair flux
have VJP/JVP in Core. Literal primal passes retained. Bounded traces do not grow
with neighborhood size. Geometry includes continuous x/h/domain/volume/inverse/
condition dependencies; membership, extrema, floors, fallback/retry choices are
frozen selected branches. Supported smooth kernels: Wendland2/4/6, Cubic,
Quintic, B7. Initial public scope: full-rank single-population CSR, closure none;
projected/distributed/chunked geometry and automatic timestep AD remain explicit
forward-only. Native scalar math dispatch allows reuse of the same Riemann,
reconstruction and conserved-flux algebra, including material gamma/device dt.

Core CPU tests: 72 pass in `/tmp/native-ad-a2-flux-cpu-r2.*` (both precisions,
1D/2D/3D, MFM/MFV, orders1/2; independent Torch and numerical products,
conservation, geometry/limiter lifetimes). Independent Torch interfacePairs trusts
CSR membership; test CSR must be radius-valid. Overwide CSR changed only Torch
limiter membership in initial 3D controls; native re-admits by radius. Correct
fixture has actual frozen membership, no tolerance edits.

Frontend permits native rates in that scope and composes existing pointwise
Torch EOS products/diagnostics. New test_nativeMeshlessAD.py runs actual
prepareStage and package-owned advance for two-step Hancock/SSPRK/KDK, both
MFM/MFV, material coefficients and device timestep. CPU FP32 first fixture10
passed; FP64 fixture refinement (distinct sound speeds avoids max-wave ties in
central differences) is running `/tmp/native-ad-a2-frontend-cpu64-r2.*`. Re-run
final FP32 after that fixture edit. Frozen ties need selected-branch products,
not central differences crossing branches.

Complete fresh Core CPU library now built at
/tmp/native-ad-a2-full-cache-cpu-r2/warpsph_native_stable_cpu/warpsph_native_stable_cpu.so;
source hash manifest /tmp/native-ad-a2-full-cpu-sources-r2.json. Complete-library
owner checks, import/launch/real installed gates, graph where supported, baseline
primal comparisons, runtime/memory, docs and commits remain for A2. Earlier
geometry-only source import and launch rejection each passed39 tests; they do
not qualify new limiter/flux/frontend scope. Focused product cache is currently
/tmp/native-ad-a2-cache-cpu-r1, full sources in paired Core worktree. Do not
silently substitute old complete Core (it has no meshless_products).

A3/A4 have not begun. Next after A2 qualification: inspect linalg/operator/
nullspace and frontend real projection solve; generic residual/JVP/VJP/transpose
foundation with convergence contracts; then coupled/trajectory/history cases and
ACSPH dualTime feasibility. No production ACSPH or boundaries changes made.

## Latest checkpoint — qualified CPU refinement; full CUDA build active

This section supersedes the previous active checkpoint. No merge/push or main
checkout edits. Branch HEADs are still frontend e971849e / Core45fb9e8; new work
is not yet committed. Focus line unchanged. Original boundaries remains clean
5ac7bf1; integrators dependency is clean33df9b9. No boundaries worktree needed.

A1 focused CUDA is now passing both precisions:
- Inutsuka314 pass/9 skip FP32 and323 pass FP64 in
  /tmp/native-ad-a1-accum-cuda-{float32,float64}-r2.*.
- Godunov incl new independent/exact-contact regressions: see
  /tmp/native-ad-a1-gsph-wide-cuda-{float32,float64}-r2.*; queue r2 reports both0.
  Source snapshot /tmp/native-ad-a1-gsph-wide-source-r2, cache
  /tmp/native-ad-a1-gsph-wide-cache-gpu-r2 (Godunov-only library).

Remaining viscosity diagnosis is resolved. Exact rounded CUDA pair1<->3 density
reconstructions hit FP32 clamp endpoints although the double equation lies
inside. Strict certificates correctly rejected wide replay, retaining inaccurate
conditioned traces; JVP/VJP compilers also reconstructed different rounded
contacts. New bounded convention allows ONLY scoped reconstruction clamps to
resolve an exact FP32 contact by the wider equation if within4*eps32 relative to
its endpoint. Other limiter/floor/solver/cutoff decisions must match. Genuine
exact contacts keep the original right-operand tie. Literal primal is untouched.
Guard records in nt_inutsuka_guard.h default to strict; Inutsuka does not opt in.
New captured-input regression fails both pre-repair pullbacks (2fail/2 exact-tie
controls pass). Details/logs: /tmp/native-ad-a1-gsph-cuda-diagnostic-r1.log and
...rounded-case-r1.pt, /tmp/native-ad-a1-contacts-before-cpu32-r1.*.
The all-kernel weighted test removes the exact translation null direction and
uses double dot reductions, with original tolerances. Its prior FP32 reduction
failed even rounded independent gradients. No native value was tuned to Warp.

Native Float32 Godunov/Inutsuka work cotangents are double, true Function-input
identity aliases combined before final Float32 cast. Alias labels are captured
at forward. Source helpers: frontend native/csrc/gradient_cast.h. Godunov only
1D HOCT4/viscosity local traces widen; remaining paths retain literal local AD.
Native optional kernel_derivatives regularization parameter preserves FP32 eps
in wide traces. Core stable mixed/Hessian evaluations are now AD-only private
helpers used by gradient.py/kernelJVP.py; public hessian.py/gradH.py forward
function bodies were verified text-identical to Core45fb9e8. This private-helper
refactor occurred after the full GPU snapshot; current CPU owner tests qualify
it. Frozen GPU AD equations are identical, but run current-source GPU checks
before final closeout if needed.

A1 final current complete CPU owners pass589/27skip FP32,604/12skip FP64,
1 redundant precision subprocess excluded. Logs/XML:
/tmp/native-ad-a1-final-current-owners-cpu-{float32,float64}-r2.*.
Core library /tmp/native-ad-current-full-cache-cpu-r1/warpsph_native_stable_cpu/*.so
SHA4c6996884c88a37c9eb39bdb4857db5a480d4f8ea6c281290b5f311c94e70660.
Frontend /tmp/native-ad-a1-final-full-cache-cpu-r2/warpsph_frontend_stable_cpu/*.so
SHA0a12e9bd1d7d74799e5dd79b2fcfa3f27b2aff8bd6b50bedac61e6c249faae62.
Native manifest /tmp/native-ad-a1-final-full-cpu-sources-r2.json. Core manifest
is /tmp/native-ad-current-full-cpu-sources-r1.json. Core now differs ONLY in the
subsequent MFM fallback AD header described below; it is not a frontend native
dependency (verified Ninja deps in native-ad-a2-fallback-frontend-dependency-r1.json).
All120 Godunov ordinary primal tensors per CPU precision are bitwise baseline
identical (240 total), see native-ad-a1-gsph-primal-cpu-r1.log. Initial Inutsuka
1152 CPU primals and270 branch controls remain separate earlier evidence.

Current distinct CPU gates: /tmp/native-ad-current-cpu-gates-r1.log reports0 for
imports/launches/installed in both precisions. Each executes19 tests: new native
independent Inutsuka/Godunov cases plus all10 actual frontend material/time and
2-step temporal cases. Real installed prefix:
/tmp/native-ad-a1-a2-installed-cpu-r2/environment; fresh wheels, normal offline
resolver/pip-check, Warp absent, all loaded package modules verified under prefix.
Installed JIT extensions freshly built from installed sources at that prefix's
../extensions-cpu-r1, SHAs Core811a1306... / frontendbd455bf5... in gate logs.
Installer r1 failed a missing build-backend overlay preflight; r2 uses
PYTHONPATH=/tmp/warpsph-build-tools for wheel building only. Installed execution
uses python-I, no source PYTHONPATH. Root installer script only installs; actual
installed JIT build is in /tmp/native-ad-current-owner-gate.py.
All these gates precede the new MFM-only fallback derivative fix; requalify that
component/source package for expanded A2. Existing a1-cpu-r1 receipt is immutable.
New receipts, updated report, bounded final timing and commits still needed.

A2 initial complete CPU scope qualified77 tests incl existing consumers, source
import rejection77, launch rejection36 FP32/40 FP64. Frontend mixed native/Warp
CPU consumers113pass/3skip (native-ad-a2-frontend-owners-cpu32-r3); explicit
native actual temporal10 each precision, FP64 numerical products. Hide CUDA
for CPU legacy fixtures (some choose CUDA whenever visible). Mixed reference
consumers require WARPSPHCORE_BACKEND=warp; import-free uses native.

A2 expanded maintained tests now133pass/4 CUDA-graph skips using the focused
product library (native-ad-a2-expanded-cpu-r2.*). Covers all six smooth kernels,
active face fallback, active MFV mass cap, retry-off/frame/centering/cap controls,
active robust retry and pressure floors. The forced fallback exposed a missing
1/h in primitive radial-g derivative: gp[0] must use f.d2/(h*r), not f.d2/r.
Fixed only mfm/native/csrc_mfm/nt_mfm_ad_math.h. Prior complete library4c fails
four independent forced-fallback derivatives; r1 XML preserves this evidence.
The retry fixture now has distinct rho/P (avoids true equal-wave-speed ties) and
velocity4*(x-.7), with assertion that retry=True differs from False. New focused
CPU product library SHA6fd44e7956c864d75e67f3128cb37aeb82b2767752ae6da2c5b64330f90702e2.
Fresh complete Core CPU rebuild for expanded scope is RUNNING session15395:
/tmp/native-ad-a2-full-build-cpu-r3.log, cache /tmp/native-ad-a2-full-cache-cpu-r3,
manifest /tmp/native-ad-a2-full-cpu-sources-r3.json. After it finishes, run full
expanded owners with NATIVE_AD_A2_FULL=1 and NATIVE_AD_A2_CORE_CACHE set to r3.
Native cpp/python primal is unchanged. Source/launch/installed expanded gates
and new source consistency must use repaired header/library. Don't call4c final
for the expanded fallback scope. GPU full snapshot below contains the old
fallback header; its initial scope checks are valid, expanded fallback requires
rebuilding products in a new/requalified cache after that queue releases lock.

Four new Core graph tests are test_fixed_rank_prepared_geometry_and_rates_changed_input_graph:
all native moments/gradients/limiter/flux plus Torch inverse, full continuous
geometry, fixed-rank precondition checked with public build outside capture;
changed positions/h/rho replay, VJP/JVP. Public geometry builder still performs
host rank checks and is not fully capturable; the prepared qualified chain is.
No claim yet that graph tests pass CUDA.

CPU bounded MFM/MFV timings (N27,D3,Float32,full geometry+order2 rates):
MFM primal.428ms / VJP3.683ms / JVP2.772ms;
MFV .440/3.887/2.833ms; saved unique tensor bytes13327 each.
Logs/JSON /tmp/native-ad-a2-timing-cpu32-r1.*; these predate the fallback fix but
benchmark ordinary full-rank flow, unaffected by that missing factor. Need final
CUDA memory/runtime and updated A1 temporary-buffer/cast overhead. Not a tuning
campaign. Trace capacity3072 means Float32 trace64520 bytes / Float64101384,
plus local fields; report actual device allocation where practical.

**One GPU worker is ACTIVE (session39642)**, holds shared lock:
/tmp/native-ad-a1-a2-full-gpu-queue-r1.log and ...full-build-gpu-r1.log.
Frozen source /tmp/native-ad-a1-a2-full-source-gpu-r1;
cache /tmp/native-ad-a1-a2-full-cache-gpu-r1. Core compiled in768.9s; frontend
still compiling (ptxas rates/heating etc can take minutes). Don't stop peers or
start concurrent GPU jobs. It builds full Core+frontend with Warp import blocked,
then A1 complete owners and scalar snapshot CPU/CUDA tests, Core81 initial
meshless tests incl graphs with Warp imports rejected, frontend116 consumers
both precisions and native frontend imports10 each. Stops on failure. Current
source differs from this snapshot by the AD-only public-forward-preserving
private helper refactor and the MFM fallback derivative fix / expanded tests.
Do not overwrite this snapshot, its cache/libraries or evidence. Need final
launch/import/installed GPU gates, primal bitwise checks, source provenance and
new receipt after fixes. Reference peer PID979363 is untouched. No status messages.

A3/A4 still not begun: after A2 qualification inspect existing linalg/operators/
nullspaces, frontend pressure solves and dualTime.py; implement generic residual
JVP/VJP/transposes with converged-root vs finite-iteration contracts and validated
adjoint solves, then composition/history/ACSPH feasibility. No production ACSPH,
boundaries or performance defaults changed. Continue implementation, not inventory.

A1 refined CPU receipt verified at a1-cpu-r2 (75 files,78,068,033 bytes).
Core shared AD-only kernel-partial increment committed504e56c; layout check
passes. Frontend A1 refinement is being committed separately from MFM source
edits. Updated report: docs/native_godunov_meshless_ad_refinement_2026_11_09.md.
Fresh complete Core CPU r3 finished43.7s; rerun expanded133+4skip with that
library and update expanded source/install gates. MFM fallback changes are still
uncommitted and are not in the already-active frozen GPU source.

## Expanded CPU increment and solve implementation checkpoint

Core MFM increment committed b2aef22, frontend MFM committing separately.
Final complete CPU library r4 (/tmp/native-ad-a2-full-cache-cpu-r4) after
CUDA stream/parentheses fix:135pass4skip, source manifest
/tmp/native-ad-a2-full-cpu-sources-r4.json. Installed r3 source had identical
CPU numerical math;135pass4skip. Expanded source imports135pass4skip;
Warp launch rejection65FP32/69FP64. Front consumers113pass3skip perprecision.
288 primal tensors bitwise baseline: /tmp/native-ad-a2-primal-{before,after}-r1.pt.
Comparison used contiguous byte views (first probe errored on noncontiguous
view; no numerical mismatch). Verified external immutable receipt a2-cpu-r1,
56 files. Source archive restricts to meshless; no A3 qualification implied.

GPU first full run: A1 owners/scalar capture bothprecision passed; CoreMFM
57failed24pass, traced to ProductGpuLauncher defaultstream, repaired currentstream
+DeviceGuard. Earlier frozen source also lacks fallback1/h repair. CUDA graph
failures not qualified. Preserve /tmp/native-ad-full-gpu-a2-core-r1.*.
Sandboxed r2 worker stopped via its own session94763: no GPU access inside
sandbox, driver healthy outside. NO hardware blocker. Active r3 worker session15037:
/tmp/native-ad-a2-full-gpu-queue-r3.log, ...full-build-gpu-r3.log;
/tmp/native-ad-a2-full-source-gpu-r3, ...full-cache-gpu-r3. Uses sharedGPUlock,
Core fresh build, unchanged full frontend libraryaafec... fromr1, current
Python helpers and expanded tests. Do not start simultaneousGPUwork. Peer untouched.

A3 current uncommitted Core linalg/adjoint.py + test_adjoint.py:6CPU tests pass
/tmp/native-ad-a3-core-cpu-r2.* (bothdtypes, actual transpose, independent analytic
Jacobian/directional differences, controlled unroll, alias/warmstart/control
lifetimes, primal/budget/adjoint failure rejection and root tolerance sensitivity).
Frontend modules/iisph/adjoint.py is separate opt-in fluid/fixedCSR/Dirichlet
unclamped residual solve, not production Jacobi. Current independent dense
fixture had an exact periodic half-box contact; remove that nonsmooth point
from its smooth directional test. VJP/JVP and three-step composed gradients
already agree at identical branch, numerical direction must be rechecked.
No solve CPU increment committed or fully qualified yet. A4 integration stillpending.

## Solve CPU increment and CUDA qualification follow-up

Core8c65553 committed residual/solve foundation (9CPU pass,1capture skip).
Frontend actual native IISPH Dirichlet residual API, tests and ACSPH integration
path are committing in this increment. Bothprecision native root independent
dense/directional/VJP/JVP and three composed pressure-step VJP/JVP pass.
Actual BDF helper feasibility now checks VJP/JVP bothprecisions with spatial
stand-in, all histories, positionOrigin/Low, previousStep, dt/gauge dependencies.
No production ACSPH or projection changes. Detailed scope in
docs/native_meshless_solve_ad_2026_11_09.md and
docs/native_acsph_ad_integration_path_2026_11_09.md.

Final source CPU gates /tmp/native-ad-a3-{imports,launches}-cpu-*-r3.*:
31pass1CUDAcapture skip; installed /tmp/native-ad-a3-installed-cpu-*-r2.* same.
Prefix /tmp/native-ad-a3-installed-cpu-r3/environment; fresh JIT
extensions-cpu-r1 underneath, Core05c373... /frontend2766f8... .
Normal resolver, pip check, python-I noWarp and origins checked. Immutable
external receipt a3-cpu-r1 verified102files. Includes exact installed sources
and source/tests. New native scalar-gamma capture helper edit is AFTER receipt.
A1 final CPU benchmark VJP/JVP overhead30%/28%, saved1850bytes unchanged.
A3 tiny pressure timings FP32 3.116/7.262/10.501ms primal/VJP/JVP;
FP64 3.184/6.989/10.214ms; saved974/1706bytes including backward graphs.

GPU r3 current Core built1aa2afef5a4a28277348edb6330eb597fb3ae3e23171f9bb207baa7a348ae354,
frontend sameaafec497... fromr1. Active worker session15037, retains sharedlock.
Its core test invocation code4 (missing copied pytest project config), NOT
product failure. Output filenames still expanded-gpu-*-r2 despite source/cache
r3; logs print exact actual libraryhashes. Frontfloat32:6failed110passed.
Four actual material/time weighted products differ (MFM/MFV with/without
materials); separate diagnosis needed. Legacy fused Warp stream test assumed
Warp backend under globalnative; now explicitWarpowner. Native scalar gamma
new_tensor attemptedCPU->GPU copy duringcapture; changedto new_full, samevalue
andprimal arithmetic, native changed-input graph regression added (CPUskip).
Do not widen tolerances. These frontend fixes notyetGPUqualified/committed.

Queued final gates worker session16215 /tmp/native-ad-final-gpu-gates-r1.log
(source31+capture, launch, expandedCorelaunch, BDF, bitwiseA1primal, installedGPU
execution using verified matching CUDA binaries and normal noWarp prefix).
Queued per-input diagnostic/currentCore139 selection session3606,
/tmp/native-ad-a2-current-gpu-diagnostic-r1.log. Both use sharedlock, no peer
messages/process stops. It saves /tmp/native-ad-a2-actual-cuda-rounded-r1.pt.
Inspect GPUworker status before any next GPU task. Current frontend source
fixes can be picked up by queued gate child processes; frozen r3 owner tests
retain earlier sources. After diagnosis, requalify changed source/installed
package and record exact supported scope; CUDA/graph/timing closeout outstanding.
