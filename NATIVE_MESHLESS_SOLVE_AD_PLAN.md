# Native meshless and solve AD follow-up

Index: [PLANS.md](PLANS.md). Started 9 November 2026.
Handoff: [NATIVE_MESHLESS_SOLVE_AD_HANDOFF.md](NATIVE_MESHLESS_SOLVE_AD_HANDOFF.md).

This is new capability work after the completed N0–N3/M4 native port.
The latest merged closeout supersedes historical NEXT/deferred instructions.
User authorizes isolated branches, implementation and qualification in this order.
No performance campaign, production ACSPH behavior change, merge or push.

| Phase | State | Gate / next action |
|---|---|---|
| A0 isolated baseline | Complete | Frontend 23de8c7c, Core c2b8aaf, boundaries 5ac7bf1 verified. New paired codex/native-meshless-solve-ad branches. Boundaries unchanged. |
| A1 Godunov/Inutsuka | **Refined CPU qualified; focused CUDA passes; full gates active** | Reproduce four CPU FP32 linear-volume position VJP failures (solvers 1/4, orders 1/2); isolate inaccurate differential against independent equations at identical rounded inputs. Preserve primal, thresholds, tolerances. |
| A2 actual meshless AD | **Expanded CPU qualified; repaired CUDA gates active** | Audit public MFM/MFV route; dependency-ordered native VJP/JVP, smooth periodic fixed topology first, separate MFM/MFV qualifications. |
| A3 solve-level adjoints | **CPU qualified; CUDA active** | Real supported residual/JVP/transpose actions, converged-root and finite-iteration contracts, nullspace/gauge, primal/adjoint residual gates and independent derivatives. |
| A4 composition / ACSPH foundation | **CPU composition/BDF feasibility qualified; CUDA active** | Composed steps/short trajectories; concrete DualTimeProblem integration path and isolated feasibility if practical, production behavior unchanged. |

## Qualification contract

CPU/CUDA FP32/FP64, weighted JVP/VJP, independent derivatives, aliases,
branch controls, changed-input graphs where supported. Distinguish launch-free,
import-free and real installed-without-Warp gates. Use fresh extension caches,
record source/library provenance and bounded runtime/memory overhead.
GPU work sequential under /tmp/warpsph-gpu-coordination/gpu.lock; inspect occupancy,
never stop peer processes or send peer messages. Preserve sealed archives.
Frozen membership and branch choices retain continuous geometry derivatives;
limiter/fallback/floor/positivity/retry/timestep semantics must be explicit.
Implicit adjoints require converged forward and transpose solves, including all
parameter/history/boundary dependencies; finite iteration AD is distinct.

## Baseline preservation

N0–N3, periodic-distance/range repairs and CompSPH stabilization are complete.
FP32 forward arithmetic/settings/defaults/tolerances remain unchanged. Unchanged
owners reuse existing qualified evidence. Original main checkout edits are excluded.

## Checkpoints

2026-11-09 A0: verified refs and created requested managed paired worktrees.
No investigation preceded registration. NEXT: exact A1 baseline reproduction.

### A1 working checkpoint — 9 November

Full volume profile expansion reproduces 19 failures (125 pass), beyond the four
routine inherited nodes. Pair (query 3, reference 5), reference y-position:
native FP32 11.3020582, Warp FP32 11.3021851, independent linear-volume/PVRS
11.3020145 at identical rounded inputs. Aggregate: 1.6217234 / 1.6218529 /
1.6216776. Stage derivatives around +637, -511 and -137 cancel; final neighbor
reduction cancels further. Both local pullbacks lose bits; Warp is less accurate.

Native and Warp now use double local differentials only for finite ordinary
pairs with matching literal/wide branch certificates. Primal arithmetic is kept
verbatim. A rejected margin variant wrongly restored inaccurate replay at exact
zero-gradient ties; final guard compares actual selected branches. Float trace
keeps 3072 nodes; wide trace has a checked 1024-node bound. Signed finite Gaussian
width algebra is retained. Singular/range or branch-disagreeing cases replay old AD.

Broader owners expose two more exact baseline failures: TRRS negative Gaussian
width and HLLC negative pressure. The latter also has a NaN primal: flooring
pressure creates unresolved wave offsets. A bounded floor/collapsed-offset path
keeps analytic wave offsets and works in the left velocity frame. Ordinary HLLC
arithmetic remains literal. Independent native floor/gauge coefficient VJPs pass
FP32/FP64; new Warp independent floor regression passes CPU FP32.

Final focused CPU library SHA256:
b09013a575a9a8128b172543f87fe7d3c607f36e0d0dcb0879a74521ac594917.
CPU FP32 owners plus independent products/Riemann consumers: 575 pass / 27 skip /
one excluded precision-subprocess test (native-ad-a1-paired-cpu32-r4).
Earlier FP64 owners: 550 pass / 12 skip before the last bounded floor refinement;
requalify final FP64. New independent tests fail old native and Warp cancellation
identities; old Warp also fails both aggregate order comparisons (four failures,
two passes). No tolerance or xfail changes.

Evidence/probes are /tmp/native-ad-* pending final retention. Fresh focused CPU
cache /tmp/native-ad-a1-cache-cpu-r1; full fresh cache
/tmp/native-ad-a1-full-cache-cpu-r1 built with Warp imports rejected, but needs
normal dependency rebuild after final source refinements. Core unchanged; exact
qualified Core library is loaded with hash in every test log. GPU queue
/tmp/native-ad-gpu-queue.py is waiting on the shared GPU lock. Do not launch a
second GPU worker. Source tests require explicit Warp CPU selection.

NEXT: final FP64, ordinary bitwise primal comparison, branch/fallback controls,
source launch/import and installed-no-Warp owner gates, complete-library final
provenance, bounded runtime/memory overhead, then CUDA and commit A1. A2/A3 have
not begun. No main edits, merges, pushes or sealed finalizers.

### A1 qualified CPU increment — 9 November

Final complete-library owners: FP32 579 pass/27 skip, FP64 594 pass/12 skip;
one redundant precision subprocess excluded. Independent new regressions fail
both old pullbacks; final ordinary primal comparison is 1,152 bitwise tensors.
270 frozen controls preserve primals/categories and tested literal fallbacks.
Core 45fb9e8 repairs live mutable scalar structs in delayed Warp tapes, with an
independent composed-map regression passing both CPU precisions and failing c2b8aaf.
Final source launch/import/real installed-no-Warp gates pass four checks each
per precision. Fresh normal resolver/pip check and all 1,490 packaged source
files/463 native input hashes pass. Local CPU VJP/JVP overhead 17%/21%, saved
tensor storage unchanged. [Full diagnosis and scope](docs/native_inutsuka_pullback_repair_2026_11_09.md).

Evidence: frontend-native-meshless-solve-ad-20261109/a1-cpu-r1. No prior sealed
receipt/finalizer changed. CUDA remains queued on the shared GPU lock. A2/A3
remain unqualified. NEXT: finish A1 CUDA gates, then actual public meshless AD;
independent CPU implementation may proceed while the external GPU gate waits,
preserving the sequential capability order and separate phase evidence.

### A2 execution audit — 9 November

The runner uses ConservedLagrangian stage lifecycle -> prepareStage -> native
MeshlessWarp.build -> frontend StepContext.rates -> frontend computeRates ->
Core PreparedLauncher -> actual native moments/gradients/limiter/material-aware
flux passes. The historical exact-delta adapter is not the production RHS.
Pointwise ideal-gas Torch AD exists; geometry/rates controllers and prepared
native passes explicitly reject AD. Frozen topology must retain reference
positions, supports, domain bounds, moments/inverse, number volume and condition
beta dependencies. Initial implementation: closure=none, single-population CSR,
smooth periodic full-rank geometry; moments and gradients first. Chunked/distributed
and projected closure remain explicit until their own adjoint contracts qualify.
Native primal passes are preserved. A1 GPU worker is still externally queued.

### Current refinement checkpoint — 9 November

Inutsuka CUDA owners now pass314 FP32/323 FP64 including independent cubic
rarefaction width and graphs. Shared 1D viscosity/Hessian cancellations repaired
in native and Warp after independent differential diagnosis; CPU owners544/559
pass, CUDA Godunov queue active. Initial sealed a1-cpu-r1 receipt unchanged.
A2 actual moments/gradients/limiter/material flux native products implemented.
Core CPU72 pass with independent equations, numerical derivatives and conservation
for MFM/MFV separately. Actual frontend prepareStage + two-step package-owned
Hancock/SSPRK/KDK products are under qualification. Full-rank closure-none scope;
automatic timestep, projected closure and distributed/chunked AD still explicit.
See the latest handoff checkpoint for current caches, exact logs, source snapshots
and remaining gates. No claim of A1/A2 full qualification; A3/A4 pending.

### Refined CPU qualification and meshless expansion

A1 complete current CPU owners589/604 pass (FP32/FP64), separate source import,
source launch and real installed-no-Warp gates19 each per precision. Focused
CUDA Inutsuka and Godunov owners pass both precisions; full-library CUDA is
building/testing under the shared lock. New bounded reconstruction contact
convention and stable weighted reductions are documented in
[the refinement report](docs/native_godunov_meshless_ad_refinement_2026_11_09.md).
The new verified a1-cpu-r2 receipt does not alter earlier sealed evidence.
A2 expanded CPU products133 pass, four graph checks pending CUDA. A missing1/h
in the fallback radial derivative was repaired; expanded complete-library and
installation gates must use the repaired Core. A3/A4 remain pending. See the
latest handoff for active workers and exact source/cache provenance.

### Expanded meshless CPU increment

Core b2aef22 implements actual moments/gradients/limiter/flux native products.
Final CPU135 pass/4 graph skips; source imports135/4skip, launch rejection65/69,
real installed-no-Warp135/4skip. Front consumers113/3skip eachprecision. All288
sampled primal tensors bitwise baseline. Verified receipt a2-cpu-r1. CUDA
default-stream defect repaired; fresh r3 GPU worker is active under lock.
A1 full CUDA owners and scalar snapshot pass bothprecisions. Sandboxed r2
driver failure was access isolation, not a hardware blocker. A3 residual/implicit
foundation and actual IISPH residual solve are now in implementation.
See docs/native_meshless_solve_ad_2026_11_09.md and the latest handoff.

### Solve CPU increment

Core8c65553: reusable residual products, explicit transposes and independently
verified implicit/tangent/adjoint solves; finite-iteration rule remains distinct.
CPU9pass1CUDA-capture skip; actual native IISPH Dirichlet solve and three
composed steps pass bothprecisions. Distinct import/launch/installed-no-Warp
gates31pass1skip eachprecision; fresh normal offline installation and native
source JIT. Verified immutable receipt a3-cpu-r1. Actual BDF helper coupled
feasibility VJP/JVP passes bothprecisions; concrete ACSPH path documented.
CUDA qualification continues: current Core owner harness rerun and remaining
meshless per-input differential diagnosis; no tolerance changes or GPU claims.
