# Operator, full-step and multi-GPU performance evaluation

Index: [PLANS.md](PLANS.md).

User decision, 3 November 2026: after the C++ native backend is integrated,
implement a reproducible benchmark suite for operators and complete simulation
steps, strong/weak scaling, and synchronization overhead relative to useful work.
User clarification: **CPU and single-GPU performance are the first priority**.
Distributed scaling follows only after those baselines are understood.
The user subsequently requested implementation and publication of the scripts
now, for comparison on an RTX 3090. The initial Warp suite is in
[benchmarks/performance](benchmarks/performance/README.md), with source-tree
workers in the core repository. Input/Morton storage and compute flags are
explicit sweep axes. Short local CPU/CUDA qualification is authorized; the stopped
Isambard run stays stopped. Native frontend conversion has a separate handoff;
distributed scaling follows single-device qualification.

**3 November checkpoint:** the native core is now integrated. Local few-chunk
qualification confirms that 1/2/4 substantial chunks have much less overhead
than the benchmark's deliberately small 8M-edge chunks. The longer scalar
MFV128 control measured roughly 3-7% overhead; its current cooperative defaults
still cost about 35%. Native frontend operator conversion is the next priority;
further Warp batching/lane tuning is deferred. The user requested a committed
[native frontend handoff](NATIVE_FRONTEND_PORT_PLAN.md) for a later session,
without starting that session now. CPU and single-GPU qualification remain the
first gate; index-width tuning and distributed scaling follow.

## Analytic-wall precision scaling

The [post-fusion scaling follow-up](../warpSPHDevelopment/core/experiments/native-postfusion-scaling/2026-11-13-r1/REPORT.md)
compares frozen pre-audit sources with `c7a9301f` using identical rounded inputs,
corrected numerical timings and separate historical guarded timings. Moving-square
FP32 host submission is about **8.8→6.8 ms**; GPU-work/host-cost crossover shifts
from **138–188k to 96–138k particles**. Tank FP32 submission is **9.7→8.4 ms**;
both cross within **131–166k**, so a distinct tank breakpoint shift is unresolved.
Moving FP64 crosses **540–960→240–540 particles**; tank FP64
**2048–4608→512–2048**. These are approximate/mixed transition bands, not exact
CPU-cycle accounting. Independent GPU activity overlaps host submission; activity
above half the wall duration alone is not the crossover criterion.

Matched numerical moving-square steps at N960: FP32 **9.044→6.906 ms**, FP64
**16.045→12.903 ms**; at N245760: FP32 **17.719→15.299 ms**, FP64
**92.481→89.116 ms**. The published pre-audit protocol included a 59-kernel/
13-readback benchmark observer; its separate reproduction tracks endpoint times
within about 2%. No old timing is adjusted by subtracting launch counts. The
campaign has 104 primary timing workers and 56 bool-read timing workers; all GPU
jobs are serial, warmed and watchdog-bounded. Raw output and failed setup/
instrumentation controls remain external; no substantial trajectory was run.

Saved particle fields and prescribed poses are bitwise identical in 44 paired
configurations, with finite/density/speed guards and zero mass drift. Four
hydrostatic configurations fail the unchanged near-zero-component gate:
FP32 pressure force/torque differences up to 1.49e-7, FP64 2.22e-16. Preserve
these as failures, not evidence for wider/paired bookkeeping or a reason to
relax tolerances. These performance controls do not qualify dynamic-body/load
accuracy. Whole-step analytic replay remains restricted. Runtime sources and
numerical laws are unchanged by this campaign.

The [phase/implementation attribution](../warpSPHDevelopment/core/experiments/native-launch-phase-attribution/2026-11-12-r1/analysis/REPORT.md)
now reconciles every launch in reused/rebuilt-list controls. Moving-square FP32
numerical step: 957 launches = 7 custom Core + 10 custom frontend + 57 custom
boundaries + 883 Torch. Wall aggregates, loads, final contact and drift continuity
reevaluation contain 626 of those Torch launches. Separate numerical work includes
71 device copies and 10 host readbacks; state cloning accounts for 48 device copies.

Correction to the preceding timing protocol: the benchmark helper's per-step
`step_status` query adds 59 Torch launches and 13 host readbacks inside its timing
windows. It accounts for the difference between 957 numerical and 1016 previously
reported launches. The ordinary input-order runner does not request this same check
at that location. Earlier sealed measurements stay intact; a clarification and
full per-phase/provider tables are external. No revised latency is inferred by
subtracting launch counts. Profile annotations preserve all checked outputs.

The [bounded local sweep](../warpSPHDevelopment/core/experiments/native-precision-scaling/2026-11-12-r1/REPORT.md)
completes 28 fresh-process timing cells at five resolutions, with separate GPU
profiles and reversed precision order at the smallest/largest counts. FP32 stays
near 9–10 ms through tens of thousands of particles. Moving square: 960 particles
9.31/16.87 ms FP32/FP64; 245760 particles 18.47/94.92 ms. Tank at 131072 particles:
11.55/59.10 ms. The roughly 5.1× large-case ratio is complete-path cost, not a
scalar-throughput ratio: small moving FP64 launches 1567 kernels/step versus
1016 FP32, with 512 of the 551 extra launches in generic scene distance.

At that checkpoint, complete free-slip step capture was rejected in both cases/
precisions by the surface-normal coverage host boolean. The later full mirror
stage removes that host-op storm; whole-step replay remains explicitly restricted
for the separately observed correctness failures described below.
No guard bypass or eager fallback is reported as graph performance. Existing
component replay qualification remains separate. All short timing windows pass
finite/density/speed checks with zero mass drift; numerical sources and guards
are unchanged. Reports, raw samples/traces, frozen inputs, source/binary hashes
and plots remain external; these short batches do not qualify long trajectories.

The [within-stage viscosity sharing](../warpSPHDevelopment/core/experiments/native-wall-stage-sharing/2026-11-12-r1/REPORT.md)
now removes repeated mirror closures from body-load booking. Moving-square FP32
numerical launches fall **957→883** (813 Torch, 70 custom), with host readbacks
**10→6**; FP64 falls **1508→1226**. Tank FP32/FP64 falls 922→882 / 1183→1037.
Load booking consumes fresh attached per-body contributions from the same RHS;
frozen diffusion and the moment closure retain their separate stage evaluation.
Tensor support derivatives in the FP64 helper are repaired without changing the
fixed-host-support path. No native compilation unit changes.

Isolated ABBA medians, with helper validation outside timing: moving square at
960 particles FP32 **8.83→8.43 ms**, FP64 **16.07→14.32 ms**; at 61440 particles
FP32 **9.58→8.60 ms**, FP64 **38.79→36.68 ms**. All checked physical fields,
poses and loads reproduce baseline values exactly in reused/rebuilt controls.
CUDA contracts pass 292/301 in FP32 (nine declared skips), 301/301 in FP64;
a fresh installed wheel without Warp passes 65 checks per precision. These tiny
fixtures qualify local products/replay/rebuild/restart, not long-flow accuracy.
The unrelated older lifecycle tests' missing Warp helper is reproduced on the
frozen baseline; its evidence and the qualification exclusions remain external.

Further launch reduction requires consumer-specific fusion/channel selection:
wall aggregates still use 210 launches, final contact 162 and drift continuity
132 in the moving FP32 step. Contact needs only the near-wall scalar and signed
distance/selected wall velocity, but currently evaluates the full wall bundle.
Fuse rigid/query preparation and small contractions, and prune contact outputs,
with complete live-control VJP/JVP contracts per change. Pressure/load sharing is
another bounded opportunity; pressure-consistent loads need their distinct law.
CUDA graphs amortize host submission but do not eliminate the device kernels;
keep that work separate from actual fusion and from native build latency.

The [13 November compiler screen](../warpSPHDevelopment/core/experiments/native-wall-torch-compile/2026-11-12-r1/REPORT.md)
confirms fixed-shape wall-load fusion with `torch.compile(fullgraph=True,
dynamic=False)` and compiler CUDA graphs disabled: 18→8 kernels per call;
960-particle FP32/FP64 helper medians about 74→55 µs, first compiled primal
calls 1.51/1.56 s. Changed values/storage reuse the compiled shapes. Direct
compiled forward AD rejects dual tensors on installed Torch 2.13; an explicit
JVP graph traced before forward AD and compiled separately passes independent
products/differences and short dynamic-body products/complete restart in both
precisions. This adapter remains a research prototype.

The small helper alone does not improve the complete step: FP32 numerical
launches 883→863, but pooled warm medians 8.37→8.67 ms across ABBA and reversed
order controls. Native launches/readbacks are unchanged; the compiler introduces
16 Triton launches in place of 36 ATen launches. Retain the failed 61440-particle
algebraic screens without changing budgets: the FP32 mass-direction error is
comparable in eager and compiled arithmetic; the enlarged FP64 transpose screen
also exceeds its tight budget. These are not evidence for wider FP32 arithmetic.
Runtime defaults remain unchanged. Next compile larger connected particle/body
tensor blocks (pressure/load algebra and mirror-velocity preparation), so fusion
can amortize compiler dispatch. Keep actual geometry/neighbour kernels and host
coverage checks outside each pure tensor region. Core `compileGlue` already
provides opt-in compilation but its broad eager fallback is not proof of compiled
AD support; require explicit route counters and complete products per region.

The [13 November regional graph screen](../warpSPHDevelopment/core/experiments/native-wall-regional-graphs/2026-11-13-r1/REPORT.md)
qualifies fixed load and pressure/load tensor regions with explicit primal/VJP/JVP,
staged live inputs, owned outputs, stream ordering and shape/stride recapture.
Independent differences/transposes, changed controls, forced rebuild and complete
restart (also recreated graph owners) pass in FP32/FP64. A failed contiguous
packing control is retained; preserve original layouts rather than widening FP32.
Load-only N960 helper medians improve about 74→42–44 µs including copies, but
pooled whole-step cost is flat (8.272→8.281 ms). The larger pressure/load region
submits 76 device kernels through two graphs per step: individual kernel APIs
883→807, while device nodes remain 883 and device copies rise 67→87. Pooled
N960 FP32 cost is 8.300→8.131 ms, with order-sensitive groups (+0.33%/-1.82%);
N61440 FP32 8.629→8.566 ms and N960 FP64 14.254→14.139 ms. Native launches,
precision and six numerical host readbacks are unchanged. Keep defaults intact;
combine larger connected tensor fusion/graphs and reduce staging boundaries.
These are short local numerical controls, not a long-flow qualification.

The [second Warp primal pass](../warpSPHDevelopment/core/experiments/warp-wall-load-poc/2026-11-13-r2/REPORT.md)
supports 2D force/scalar torque and 3D force/vector torque, vector-shaped inputs,
explicit block sizes and stride-derived indexing. Pressure is evaluated once per
particle/body for all load components. Single mode has one launch; tiled mode
spreads particles across blocks and explicitly reduces partials in a second launch.
56 dimensional/precision/input cases plus 14 metadata/block/stream controls pass
the existing primal budgets. Generated FP32 PTX has no FP64 arithmetic or FMA;
this also corrects the first proof's unsupported fusion-option name (see report).
Matched FP32 helper times: N960 single ~79/80 µs in 2D/3D; N61440 tiled ~98/97 µs
versus eager ~230/206 µs. Large 2D FP32 device work falls 165→5.9 µs versus the
first proof. Large single mode regresses and remains an explicit control; tiled
mode uses 5.6/11.3 KiB of FP32 partials in 2D/3D. Wrapping dominates tiled helper
time. This remains external, primal-only work; no native, AD, full-step or 3D
geometry qualification/default change. Maintained native integration is below.

The [wrapper ablation](../warpSPHDevelopment/core/experiments/warp-wall-load-wrapper-audit/2026-11-13-r1/REPORT.md)
finds guards cost ~7–9 µs/call and fixed shape/schedule/dtype metadata specialization
saves another ~2–6 µs, retaining fresh views/current controls/owned outputs.
Remaining fixed-path time is ~68 µs single or ~83 µs tiled: fresh Tensor/Warp views
~30–34 µs, stream lookup ~5 µs, allocation ~3.5 µs, and fresh argument packing plus
launch ~25/37 µs in separate instrumented observations. Prewrapped borrowed-output
launch floors ~13/20 µs are measurement controls, not a replacement API. Dimension
and precision already specialize outside the hot path. Most cost is interop and
dispatch, not runtime behavior choices; quantify native Tensor binding next.

The [equivalent native primal comparison](../warpSPHDevelopment/core/experiments/native-wall-load-poc/2026-11-13-r1/REPORT.md)
implements the same guarded 2D/3D single/tiled operator through the stable Tensor
ABI. 56 primal cases +14 controls pass unchanged budgets; native FP32 PTX has no
FP64 arithmetic/FMA. Matched FP32 N960 single helper ~8.9/10.0 µs versus Warp
~79/82 µs; N61440 tiled ~13.3/13.1 µs versus Warp ~101/101 µs and Torch ~240/215 µs
(2D/3D). Tiled device time ~4.6/5.1 µs versus Warp ~5.8/6.3 µs, confirming most
helper cost difference is outside GPU execution. Large FP64 native tiled ~21/33 µs;
large single-block regressions remain explicit. Native-only execution with Warp
imports blocked passes; installation without Warp is untested. Isolated two-unit
build ~2.9 s, not a full frontend build. That study is primal-only; maintained AD/runtime qualification follows below.

The [native load integration](../warpSPHDevelopment/core/experiments/native-wall-load-ad/2026-11-13-r1/REPORT.md)
now provides explicit first-order VJP/JVP in 2D/3D and retains Torch parity, with
no maintained Warp prototype. Eligible ordinary-pressure CUDA delta-SPH load
booking uses the native operator; distinct pressure laws/mixed storage keep their
existing paths. Local differences/transposes, all live input slots, replay,
rebuild and complete short restart pass in both precisions. FP32's ten generated
kernel variants contain 2,005 static typed-FP32 instructions and zero FP64
operations/conversions (instruction census, not FLOPs).

Moving-square FP32 load booking falls 96→10 launches/step (four native, six Torch),
complete numerical work 883→797; six numerical readbacks and 67 device copies
remain. Rebuild adds the same 38 launches. Isolated ABBA medians: N960 FP32
8.253→7.928 ms, N61440 FP32 8.680→8.361 ms, N960 FP64 14.394→13.932 ms.
Particle fields/prescribed poses reproduce exactly; load differences satisfy
unchanged budgets. These are repeated tiny windows, not long-flow qualification.
A slow first reverse reduction is retained externally; using per-row contributions
removes repeated local differentiation. Native launch/import freedom passes with
Warp blocked. Ordinary CPU manifest adoption passes; fresh installed-without-Warp
CUDA qualification and a new full cold frontend build remain separate.

The [shared rigid-frame integration](../warpSPHDevelopment/core/experiments/native-rigid-frame-fusion/2026-11-13-r1/REPORT.md)
completes the same measured Warp primal → optimization sweep → native → native
VJP/JVP process. It replaces 106 frame launches/step with 28 including live-parameter
packing (four native, 24 Torch), retaining Torch parity and retiring the Warp proof.
Complete FP32 numerical work falls 797→719 (Core 7/frontend 14/boundaries 57/Torch
641); forced rebuild 835→757, with readbacks/copies unchanged. Wall aggregates
210→180, final contact 162→147, drift continuity 132→111 and viscosity 102→90.

Isolated ABBA moving-square medians: N960 FP32 7.951→7.556 ms, N61440 FP32
8.168→8.043 ms, N960 FP64 14.019→13.843 ms. Sampled fields, prescribed poses and
loads reproduce bitwise. Native primal calls ~9–12 µs versus Warp ~72–77 µs;
large FP64 VJP GPU work falls 212→27 µs after measured deterministic reduction
tiling. Operator/owner products, replay and complete short real restart pass.
Actual SASS and five auxiliary FP32 PTX variants contain zero FP64 operations or
conversions (689 static typed-FP32 instructions, not dynamic FLOPs). Fresh installed
boundary-component CPU/CUDA checks pass with Warp blocked; full-stack installation
is separate. The new two-unit family cold build took 11.44 s, not a full rebuild.

The [selected-wall contact integration](../warpSPHDevelopment/core/experiments/native-contact-fusion/2026-11-13-r1/REPORT.md)
completes a second measured Warp primal → optimization → native primal/VJP/JVP
cycle. The selected body's velocity at the contact point and existing mDBC
normal impulse become one native launch. Geometry, near/coverage checks, pinned
wall policy, stage timing and exclusion from booked body loads stay unchanged.
Standalone products support 2D/3D; the current geometry owner remains planar.

FP32 numerical work falls **719→685** (Core 7/frontend 15/boundaries 57/Torch
606), forced rebuild **757→723**, final contact **147→113**. Copies/readbacks
are unchanged. Isolated ABBA medians: N960 FP32 **7.515→7.400 ms**, N61440 FP32
**8.039→7.833 ms**, N960 FP64 **13.977→13.796 ms**. Sampled fields, poses and
loads reproduce bitwise. Native 2D primal calls ~11–15 µs versus Torch ~137–190 µs;
large FP32 VJP GPU work ~10 µs versus ~9.65 ms for the gather-based Torch reference.
These component timings do not establish full-trajectory AD performance.

All 101 operator checks and 87 real integration checks per precision pass,
including independent differences/transpose products, changed-input replay,
rebuild and complete restart. Ten executed FP32 variants contain zero FP64
operations/conversions (1775 static typed-FP32 PTX instructions, not FLOPs).
Fresh installed frontend component CPU/CUDA checks pass with Warp imports blocked;
source-wheel/fragment qualification is separate from a full native wheel rebuild.
The isolated two-unit cold build took 3.60 s; general build cost remains open.
Retired Warp proofs, early-guard sweep losers and reverse reduction-order failures
are retained externally. Guards and tolerances are unchanged.

The [wall-continuity integration](../warpSPHDevelopment/core/experiments/native-wall-continuity/2026-11-13-r1/REPORT.md)
completes the same measured Warp primal → optimization → native primal/VJP/JVP
cycle. Three continuity calls drop from 39 Torch launches to three native ones.
FP32 numerical work falls **685→649** (Core 7/frontend 18/boundaries 57/Torch
567), forced rebuild **723→687**, RHS continuity **34→10** and drift reevaluation
**111→99**. Copies/readbacks and all geometry/coverage work stay unchanged.

Isolated ABBA medians: N960 FP32 **7.426→7.369 ms**, N61440 FP32 **7.977→7.849 ms**;
N960 FP64 **13.784→13.662 ms**, N61440 FP64 **36.325→36.268 ms**. Latency gains
are modest; the large FP64 difference is within timing noise. Fields, prescribed
poses and loads reproduce bitwise in all four cells. Native 2D FP32 public primal
~8–9 µs, VJP ~105–109 µs and JVP ~28–30 µs; launches including primal are 1/2/2.
The pure Torch parity helper's dynamic pinned-mask work is separate from the
frozen original owner used for complete-step comparisons.

All 93 operator checks and 87 actual integration checks per precision pass,
including independent differences/transposes, changed-input replay, rebuild and
complete restart. Six FP32 variants contain zero FP64 operations/conversions
(868 static typed-FP32 PTX instructions, not FLOPs); all FP32 sums are ordinary.
FP64 retains the original guarded-normal formula. Fresh installed frontend
component CPU/CUDA checks pass with Warp imports blocked; full native-wheel
rebuild remains separate. The new two-unit cold build took 3.28 s.

The continuity result is a small gain for another native operator; prioritize
producer/consumer scope before further isolated contraction ports. The drift
phase still takes 99 launches: 84 Torch (28 fills, 19 concatenation/copy, 20
arithmetic/trigonometric, 14 comparison/clamp/masking, two reductions and one
index generation) plus 15 native. Native work is one fluid divergence, one rigid
frame, two topology, six edge-pipeline and four wall-contraction launches, plus
the new continuity launch. The general wall evaluator constructs covariance,
coverage, Laplacian, tensile and hydrostatic-pressure channels although this
consumer reads only G and rigid velocity. Audit subsequent same-stage consumers
before pruning or reusing anything; preserve query/support/pose ownership.

The [complete mirror-viscosity stage](../warpSPHDevelopment/core/experiments/native-wall-viscosity-stage/2026-11-13-r1/REPORT.md)
now fuses the local closure, raw-Laplacian scaling, accumulation, masks and
coverage status, consuming live strided normals without stacking or zero buffers.
The exact previous owner is the baseline, with geometry and stage timing fixed.
Moving FP32 velocity diffusion falls **90→26 launches**: Torch **84→16**, frontend
2→6, boundaries unchanged at four. Remaining Torch work is eight geometry-packing
calls, six fills and two additions. Of ten native launches, two are fluid diffusion,
four box distance, and four fused stage/coverage. Whole numerical work falls
**649→585** (499 Torch + 86 native); forced rebuild **687→623**. Reused-list host
readbacks fall six→four, with 67 device copies unchanged. Instrumented counts
exclude the unchanged 59-launch/13-readback benchmark observer.

Isolated ABBA whole-step medians at N960/N61440: FP32 **7.496→6.973 /
7.887→7.384 ms**; FP64 **13.754→12.969 / 36.221→35.625 ms**. Fields, prescribed
poses and loads are bitwise identical in all four short controls. Both precisions
pass 183 operator and 87 integration checks, including directional differences,
transpose products, changed-input replay, rebuild and complete restart. The
standalone algebra covers 2D/3D; geometry qualification remains planar. All 11
FP32 native variants contain zero FP64 instructions/conversions (1848 typed-FP32
PTX instructions). Warp primal/block screening is retained externally; native
primal/VJP/JVP and Torch parity are maintained. Installed source-wheel component
checks with Warp imports blocked remain distinct from full native-wheel adoption.

Coverage is computed within the local stage and device-reduced to one status
per evaluation. Eager evaluation reads one scalar, rather than one per free-slip
body. Fixed-input capture defers the same rejection through existing step decisions
and passes changed-coverage replay. Whole-step qualification exposed independent
failures: moving bodies fail first-replay validation; static tank capture proceeds
but later replay diverges. Failed probes are frozen externally. Complete analytic
free-slip step capture remains explicitly rejected until these replay/state issues
are resolved; no graph speedup or silent fallback is claimed. The next graph task
is to trace changing state/body ownership and require every accepted replay to
match eager, before any graph timing. Do not bypass this restriction.

Continue the measured workflow for remaining contact/channel and preparation
regions, one complete operator at a time. Keep current controls live and guards,
closure/stage semantics, precision limits and frozen failures unchanged.

Next audit drift producer/channel selection and remaining geometry packing before
another contraction port. Qualify whole-step analytic replay independently of
fixed-input component capture. Retain live controls and explicit precision/error
restrictions; keep build cost separate from warm runtime.

## Native build cost

The [matched square-obstacle study](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/delta_square_boundary_comparison_2026_11_11.md)
finds a native polygon FP64 eager-step cost gap: 60.30 versus 44.38 ms/step on
common post-impact fields with the same fluid backend. FP32 medians are 25.80
versus 26.80; particle walls cost less on this small workload. Separate two-step
profiles show 112 native edge launches (85.38 ms kernel total) versus 28 older
Warp fused edge/group launches (33.08 ms). Target native group fusion/preparation
while preserving primal/VJP/JVP and numerical restrictions. The bounded
[term-parallel CUDA follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_group_performance_2026_11_11.md)
reduces fresh post-impact medians from 25.03 to 21.53 ms in FP32 and 61.23 to
30.22 ms in FP64; older Warp measures 26.82/43.95 ms. Both complete square
trajectories remain byte-identical to the previous native results. Retain the
existing CPU schedule after the candidate's 3–4% one-thread regression.
Remaining analytic cost, pair-term scratch capacity and broader scaling need
separate controls. No whole-step advantage over particle walls or universal
speed claim follows. Full raw samples, quartiles, profiles, failures and pinned
settings are retained in the paired evidence.

The user requested committing this checkpoint and continuing analytic-boundary
iteration. Frontend `3951e3f6` and boundaries `c12bab6` retain it locally, without
a push. The [cooperative quadrature follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_quadrature_performance_2026_11_11.md)
targets the measured high-degree tensile cost. Independent CUDA nodes retain the
original serial addition order and bounded shared storage; larger quadratures
keep the serial route. Matched FP64 post-impact steps fall 30.19→23.47 ms;
FP32 is unchanged at 21.26→21.25 ms. Local primals/Jacobians and both complete
square trajectories remain byte-identical, with products/replay/restart retained.
CPU scheduling and formulas are unchanged. FP32 preparation/host-launch cost,
pair-term capacity and larger workloads remain next performance gates.

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic. Ordinary stable FP32 is
the default for fluid interactions and bookkeeping. Paired/high/low arithmetic
is an absolute exception requiring a demonstrated application-level need.
Adversarial cancellation/overflow documents limits or guard routing; it does not
decide precision feasibility or justify wider defaults. FP64 is a finite-precision
accuracy control, not a bitwise target. Judge equations, representative physical
errors/conservation, AD consistency and measured cost.

Current [density](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_density_2026_11_12.md),
[velocity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_velocity_2026_11_12.md) and
[pressure](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_pressure_2026_11_12.md) **2D FP32** row reductions
use ordinary balanced additions over disjoint blocks of eight. No high/low
arithmetic remains in those normal fluid reductions. Primal, VJP/JVP, independent
differences/transposes, selected graph replay, rebuild and complete restart pass:
693/716 production CUDA and 672/695 installed CPU checks in FP32/FP64, with
26/3 and 47/24 declared skips out of 719. Native execution, import freedom and
installation without Warp are separately checked. Normal physical/AD budgets and
runtime guards are unchanged. Existing exceptional nonfinite/overflow replay
remains a robustness contract; other dimensions remain an implementation gap
pending their own qualification, not evidence that FP32 is unsuitable.

The [load-bookkeeping follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_loads_2026_11_12.md)
uses ordinary FP32 multiply/subtract/reduce operations for all-FP32 inputs on
the qualified native polygon route. Wider live inputs promote the calculation;
other geometry routes retain their protected load precision. Force/torque signs,
pressure/viscous separation, stage timing and impulse exclusion are unchanged.
Independent load products, live dynamic-body trajectories and complete restart
pass. No paired or wider load accumulator was needed. The 1000-step prescribed
moving-square load difference from previous FP32 is 4.21e-9 RMS, versus a 2.99e-3
FP64 timestep effect. Whole-step ABBA changes remain within about ±0.5%.

The [aggregate path](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_aggregate_2026_11_11.md),
[live-bounds cache](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_live_bounds_cache_2026_11_11.md) and
[contact consumer](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_impulse_2026_11_11.md) qualify native
nonperiodic polygon-box FP32 binding, shared rigid frames, normals/distance and
consumed moments. Query/support, body pose/bounds and fields stay live; keyed
inputs retain ownership and versions. Preserve wall closures/stage timing and
body-load/contact policy. Raw-FP32 disk/box-table limits remain explicit;
periodic/explicit-surface/table routes retain their separate precision policies.
First-order/fixed-topology scope does not imply higher-order/torch.func support,
full changing-bound aggregate capture or long inverse validity.

Use hydrostatic residual motion, pressure/support and conservation, plus moving
square density, loads and near-wall velocity, against matched FP64/half-dt
controls. Current 1000-step controls retain guards and zero mass drift; the tank
still has a measured FP32 floor above its smaller timestep effect. Free-surface
particlewise separation remains diagnostic. CPU density/velocity/pressure costs
improve about 5–7%/6–7%/11–13% versus paired; no consistent whole-GPU-step gain.

The [typed fixed-topology follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_topology_2026_11_12.md)
selects ordinary FP32 topology only for native nonperiodic all-box polygon scenes
with FP32 frames. Direct adjacency callers share that scope guard. Other routes
retain their default FP64 topology; raw table restrictions are unchanged. Slots
and winding are discrete selected-branch values; continuous query/support,
pose/geometry and fields remain attached in downstream evaluation. Independent
box geometry, cache/rebuild, changed-input capture and complete trajectory AD/
restart checks pass. Both 1000-step controls reproduce the preceding particle
fields and loads; this is reproduction evidence, not an FP64 accuracy target.

The [typed row-parameter follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_row_parameters_2026_11_12.md)
removes double parameter fields from FP32 density/velocity device rows. Torch's
host scalar-list ingress narrows once per launch; no converted-value cache was
added. The same two-step fixture's **938,568 fluid-row conversion thread
instructions become zero**, removing 10 static parameter-narrowing sites. Tensor
precision casts, FP64-output ATen arithmetic and measured double arithmetic /
FP64 instruction-class counts remain zero over 2070 launches. All other kernel
families' conversion totals are unchanged. The generic conversion class includes
integer/float widths; its remaining 81,664,112 instructions are not an FP64 count.
The full 28-family native audit retains 10 wider data-conversion / 15 addition
sites only in existing guarded nonfinite/overflow replay; these are unexecuted
in the normal control. The declared normal device/tensor path is qualified;
other schemes/geometry, AD precision exceptions and host operations retain their
separate contracts. No paired bookkeeping or widened default was introduced.
CUDA 698/721 and installed no-Warp CPU 676/699 pass, with unchanged 26/3 and
48/25 skips out of 724. Independent products/differences, replay, rebuild and
complete restart pass. Four 1000-step physical controls reproduce previous
fields and loads, with retained guards and FP64/half-dt controls. Whole-step
changes remain small/mixed. Prior [source geometry](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_geometry_source_2026_11_12.md)
and [search](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_search_source_2026_11_12.md) receipts stay frozen.

The [grid-header split](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_grid_header_scope_2026_11_12.md)
separates integer keys and typed finite checks from the real grid descriptor.
Compiler dependencies across 107 frontend objects show **52→0** real-grid-header
users; those 52 now depend only on the lightweight helpers. Future real-grid
precision edits avoid that frontend invalidation. The one-time adoption still
cost 767.16 s for 52 owners; no full cold-build speedup is claimed. Core rebuilt
in 1.47/6.78 s CPU/CUDA. The long diffusion CUDA owner and cold/warm startup cost
remain separate build targets. No formula, closure, precision guard or derivative
restriction changed. CUDA 698/721 and installed no-Warp CPU 676/699 pass, with
unchanged declared skips; standalone and retained/chunk matrices also pass.
Four 1000-step controls reproduce previous fields/loads; full-step counters and
normal FP32 conversion results are unchanged. Wider replay/AD exceptions remain
explicit. Next qualify existing IISPH/DFSPH consumers individually, with general
build partition/startup work kept separate; missing ACSPH/compressible integration
still follows its paper/reference and closure controls.

The [pressure CUDA partition](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels and its matched 116→71 s owner cold-build gain (four jobs),
with increased CPU work and similar size. Current observed precision units take
70/71 s; broad diffusion-owner rebuilds still take 343–352 s. General cold builds,
cache/startup and capacity/scaling remain open. Next qualify existing consumers and isolate long-owner build work,
preserving Core fixes; reassess CPU pressure inlining separately. The small fixed
owner was rebuilt (observed CPU 4.51 s / CUDA 11.69 s with concurrent host builds);
other native sources/binaries remain unchanged. This is not a full cold-build
measurement or a solution to the broader build-time gap.
Earlier [preparation](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_continuity_2026_11_11.md),
[pressure](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_pressure_2026_11_11.md),
[viscosity](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

User decision, 11 November 2026: full build time is a general performance
concern. Track it alongside runtime cost. The analytic-boundary AD qualification
observed a broad cold CUDA build still compiling after 1756.77 seconds, including
unrelated compressible operator families. It was stopped deliberately after the
Core library completed; this is a lower bound for that full build, not a complete
build-time benchmark. A focused delta-SPH library retains identical source and
compiler flags for numerical qualification. Detailed logs and per-translation-unit
timings belong in the paired analytic-boundary evidence, not this plan.

Next audit cold JIT, incremental rebuild, warm cache hit and installed/prebuilt
startup separately. Inventory all-family discovery versus actual consumer
dependencies; inspect template instantiation, shared-header invalidation, source
digest/cache identity, host compiler versus CUDA/ptxas cost, and memory-limited
build parallelism. Preserve arithmetic, optimization/precision contracts and
dispatch behavior. Compare isolated builds before claiming an improvement;
overlapping compiler tasks and summed object durations are not elapsed build time.
Qualify any later lazy-family or prebuilt-library change against the same operator,
installation, import and restart gates.

The [active-contact follow-up](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_impact_ad_2026_11_11.md) adds
three isolated warm CPU startup controls: imports plus loading Core/frontend and
four boundary libraries took 0.753–0.792 s; library-load portions were
0.0580–0.0613 s, with Ninja dry runs reporting no work. These are already-built
source/JIT caches, not installed prebuilt binaries or cold builds. This separates
the observed slow compilation from cache-hit startup; no loading-policy change
or cold-build speedup is claimed. A private wheel-refresh recipe also preserved
217 identical native files' timestamps after verifying bytes, avoiding unnecessary
recompilation during qualification; this is not an adopted pip/build-system change.

The edge-group wheel gate provides another concrete invalidation control:
switching back to installed source paths rebuilt all 61 CPU frontend translation
units plus the link, with the Ninja invocation ending at 75.75 s. FP64 installed
qualification took 122.35 s including this and other startup/tests; the following
FP32 gate took 16.15 s. Different precision/test work prevents treating that ratio
as a clean build speedup. Preserve the Ninja recipe/log with the edge-group
evidence; investigate content identity versus absolute source/header paths before
adopting a cache/prebuilt policy. No general build-system fix was made here.

## Questions the suite must answer

1. How much does the same work cost on one workstation GPU and one GH200 GPU?
2. How do workstation and Grace CPUs perform with one thread, matched thread
   counts, and each machine's supported parallel capacity?
3. Which operators are limited by arithmetic, device-memory traffic, irregular
   access, allocation, host dispatch, communication, or exposed synchronization?
4. How much of an accepted simulation step is useful device work, and how much
   is coordination, validation, transfers, imbalance and observation/output?
5. After single-device performance is understood, how do one, two and four GPUs
   change cost, and where do strong/weak scaling and replication limit efficiency?

The FP32 and memory-bandwidth differences between GPU families are hypotheses
about likely limits, not predictions of application speed. Record the exact GPU
variant, measured bandwidth, achieved traffic/throughput and arithmetic policy.
Separate ordinary FP32 work from TF32/tensor-core paths and FP64 accumulations.
A one-GPU GH200 baseline is essential: workstation-to-four-GPU timing alone
cannot distinguish hardware differences from distributed overhead.

## First gate: CPU and single-GPU performance

This phase comes before distributed scaling and does not wait for a distributed
C++ port. Begin once the relevant native CPU and single-GPU paths pass numerical
qualification. Keep single-device results usable independently of the later
multi-GPU suite. The initial report must explain the observed hardware comparison
operator by operator before treating a slower FP32 result as expected.

For genuinely bandwidth-saturated FP32 kernels, reduced peak FP32 arithmetic
alone does not explain halved application throughput. The expected direction
must be assessed from sustained bandwidth and measured bytes per operation.
Conversely, memory-related stalls may reflect latency/dependencies and insufficient
concurrency rather than saturation of aggregate memory bandwidth. Establish which
case applies instead of labeling every low-arithmetic-intensity kernel bandwidth
bound. A roofline-style lower bound uses measured work/traffic and effective
compute/bandwidth ceilings; whole-step host waits remain separately measured.

**GPU hardware controls and placement:** benchmark one workstation GPU against
one GH200 GPU, each with device-resident inputs/outputs and a working set larger
than the relevant cache. Measure sustainable streaming read/write/copy bandwidth,
then indexed gathers/scatters and neighbor traversal representative of our actual
layouts, degree distribution, vector widths and reuse. Record logical requested
bytes and profiler-measured DRAM bytes separately to expose wasted transactions,
reloads and cache effects. Check GPU clocks/power/throttling, architecture flags,
register pressure, occupancy, cache behavior and FP32/FP64/TF32 instruction mix.
Measure whether production particle/pair buffers reside in GPU HBM; identify any
host-mapped, managed-memory, migration or spill traffic explicitly.

The GH200 GPU's HBM3/HBM3e and Grace CPU's LPDDR5X are distinct memory tiers.
CPU bandwidth and GPU bandwidth require separate controls. CPU/GPU coherence or
addressability does not make host-memory access an HBM-bandwidth operation.
See [NVIDIA Grace tuning guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/).

**CPU matrix:** compare scalar/single-thread and matched thread counts first,
then thread-scaling through each CPU's available cores. Record physical-core/SMT
policy, affinity, NUMA placement/first touch, compiler/vectorization target and
sustainable memory bandwidth. Use the same neighbor sets, fields, precision,
operator output and allocation policy. Benchmark direct native C++ work and its
Python/Torch adapter separately. Distinguish CPU operator execution from CPU
control of a GPU workload; both can influence the observed GH200 step time.

**Measurement levels:** device/CPU operator execution; completed public-call
cost; full RHS; complete accepted step with retained neighbors; explicit neighbor
rebuild step; and ordinary evolution with measured renewal frequency. On GPU,
report device-event durations together with completed wall time and host gaps.
Compare standalone allocation/reuse, native/Torch and the Warp reference where
supported. Do not mix JIT/setup with steady-state timing or infer kernel speed
from the duration of a long adaptive trajectory.

For each large FP32 operator, report time, measured DRAM GB/s, fraction of the
machine's measured sustainable bandwidth, effective edges/s, traffic per edge
and the evidence for its limiting resource. Include FP64 as a diagnostic axis,
with identical numerical semantics and explicit accumulation precision. A result
near half the workstation's throughput despite higher available HBM bandwidth
requires a recorded explanation (traffic, latency, compute, host cost or another
measured limit) before moving on to multi-GPU tuning. Report unresolved cases
plainly rather than forcing an arithmetic-peak explanation.

## Integration gate and existing tools

Start implementation after the relevant native backend paths are integrated and
numerically qualified. Inventory actual backend dispatch for every measured
operation. Native/Torch, standalone native, Warp and any mixed route must be
labeled separately; unsupported distributed/native combinations are explicit
skips, not silently measured Warp fallbacks. Core primal integration alone does
not establish native CRK compatible-work or distributed full-step support.

Reuse the existing core `scripts/benchmarks/bench_backends.py`, its native CMake
bridge/analyzer, and operator inventory in the development archive. Reuse
frontend `benchmarks/common`, `benchmarks/particle_layout/bench_cuda.py` and the
existing memory/step profilers where their measurement contracts fit. Existing
native reports already distinguish completed public-call cost from standalone
allocation/reuse and exclude independent numerical verification from operators.
Extend that machinery into one versioned experiment manifest and result format.

Proposed frontend entry points under `benchmarks/scaling/` are `plan.py`,
`run.py` and `analyze.py`, with adapters to the core benchmarks and Slurm. These
are planned interfaces, not implemented commands. Plan generation should work
without a GPU. One manifest specifies fixture, backend, placement, policies,
repetitions, timing mode and resource/time limits; outputs retain raw samples,
JSON/CSV summaries, traces and source/build provenance.

## Workload matrix

| Layer | Timed work |
|---|---|
| Hardware controls | Device-memory bandwidth, bounded host/device copies, peer copies, collective latency/bandwidth across the actual message-size range |
| Neighborhood | Index/key generation, sorting, counts, scan, allocation, collection, filtering, support renewal, layout adoption and UID gathers |
| Operators | Density/interpolation/differential operators; CRK volume, moments, corrections, small matrix solves, pressure/viscosity and compatible-energy work; source terms and reductions |
| RHS and integrator | Complete native RHS, each stage, state updates/history, adaptive-support preparation and accepted-state finalization |
| Runner | Accepted step including timestep selection and mandatory distributed checks; diagnostics, checkpoints and visualization measured as additional modes |

Use uniform and evolved nonuniform particle distributions, at least 2D and 3D,
small launch-bound cases through large memory/edge-bound cases. Begin with FP32
CRKSPH/B7/n_h4 and the saved 128³ turbulence states. Extend to representative
CompSPH, weakly compressible and projection/implicit routes as supported. For
iterative/implicit routes report iterations, residuals and RHS/JVP counts so
changed convergence work cannot masquerade as faster kernels.

Hold particle state, UID set/order, support, physical neighbor sets, precision,
solver/integrator, forcing clock and timestep policy fixed within a comparison.
Pin actual physical and Verlet edge counts, degree distribution and padding;
particle count alone does not describe work. Include input/Morton order,
retained-list/filter-only steps, explicit full rebuilds and ordinary renewal
frequency. Chunk size, row caps, lanes/block size, index widths and allocation
reuse are declared axes, with comparable defaults before any per-device tuning.

Use saved initial and evolved states (including the retained Isambard states)
for bounded replay windows. Setup, state restoration and correctness checks are
outside a pure-step timing window; ordinary accepted evolution is also measured
separately so history/list reuse is represented honestly. Do not time different
flow ages or permit warmup to evolve the compared starts differently.

## Scaling contract

**Strong scaling:** keep the complete global problem and numerical work fixed;
measure one, two and four GPUs on the same GH200 node. Include both an ordinary
single-process/one-GPU baseline and the one-rank distributed route to expose the
process-group/framework entry cost. Use identical global snapshots and report
any change in per-step work or solver iteration counts.

**Weak scaling:** keep owned particles, physical neighbor degree and pair work
per GPU approximately constant while increasing ranks. Prefer deterministic tiled
fixtures with global volume proportional to GPU count, fixed particle spacing,
support and timestep. Refining a fixed box changes the CFL timestep and cannot
serve as the only weak-scaling experiment. If the ordinary case CLI only supports
cubic counts, use a dedicated fixture builder or report actual N/rank deviations.
For evolving cases also control local forcing/physical scales explicitly.

The current replicated-state design stores global particle fields per rank.
Therefore constant owned rows do not imply constant total storage or traffic per
GPU. Report owned rows/edges alongside replicated particles/bytes and actual
payload/control bytes. This should reveal the architecture's weak-scaling limits
rather than hiding them in an N/GPU label.

For elapsed time T and p GPUs report:

- Strong speedup S = T(1,N) / T(p,N), efficiency S/p.
- Weak efficiency = T(1,N1) / T(p,p*N1), with actual work counts alongside it.
- Particles/s, directed physical and candidate edges/s, RHS/s, accepted steps/s,
  time per simulated unit, memory/GPU and GPU-hours per unit work.
- Per-rank min/median/max work, elapsed time, payload and memory; slowest-rank
  and whole-step makespan are primary distributed timing results.

A missing one-GPU capacity point is a capacity limitation, not an extrapolated
strong-scaling baseline. Begin with one node; inter-node strong/weak scaling is
a subsequent separately qualified matrix with explicit topology and fabric data.

## Timing and synchronization attribution

Measure both completed wall time and device execution. Warm compilation/import,
context creation and clock ramp separately; retain cold-start costs as their own
records. Batch small operations and synchronize at measurement-window boundaries,
not after every operator in the throughput run. All ranks participate, with
per-rank elapsed durations and a coordinated whole-window makespan. Device event
clocks from different GPUs must not be compared as a common absolute timeline.

Use a separate instrumented pass with ranges for operators, integrator stages,
renewal, field exchange, control handshakes, checks and I/O. Collect:

- Device kernels/memcpy and GPU idle gaps; per-stream dependencies and launch gaps.
- Host launch/dispatch, allocation/free and Python/Torch/C++ wrapper costs.
- Explicit/implicit host waits: device/stream/event synchronization, scalar reads,
  `.cpu()`/NumPy transfers, hashing/serialization and polling for completed work.
- Collective and peer-transfer sizes, call counts, latency, bandwidth and actual
  overlap with computation; fixed control handshakes separately from payloads.
- Rank arrival skew and imbalance, including waits induced by a slower peer.
- Required algorithmic reductions versus optional diagnostics or validation.

Do not subtract summed kernel durations from wall time and call the remainder
synchronization. Kernels, communication, CPU work and waits can overlap. Report
critical-path exposed communication/waits and overlap separately, using a
CPU/GPU-correlated timeline; also retain cumulative busy/wait durations with their
non-additive meaning explicit. A blocked CPU thread can coexist with busy GPUs.

Use Nsight Systems for representative multi-rank timelines and Nsight Compute
for selected isolated operators, where supported. Quantify profiler/instrumentation
perturbation against ordinary runs. Use measured DRAM traffic and operation mix
for bandwidth/arithmetic analysis; label estimated traffic and FLOPs separately.
Synchronization can expose launch latency or imbalance as well as transport cost.

Benchmark production checks at their actual cadence. Independently qualify each
fixture before timing and check it afterward. Separately label measurements of
supported lighter-check policies or isolated validation cost; do not silently
remove required correctness/ordering checks or alter failure semantics to improve
results. Keep diagnostics/output off for compute-only runs, then add them back
at matched physical cadence to quantify their actual contribution.

## Experiment control and reports

Record source/dirty hashes, native compiler/toolkit/architecture flags, container
and package versions, GPU variant/UUID/memory, power/clock/throttling observations,
CPU type/thread count/affinity, rank/device/NUMA mapping, peer connectivity and
transport selection. Preserve precision, TF32/fast-math and accumulator defaults.
Run source-pinned matching builds for sm_90 and the workstation GPU; verify actual
backend/kernel dispatch rather than inferring it from a requested label.

Use bounded short runs, serial repetitions and repeated samples with distributions
(median/spread and sufficient independent repetitions for uncertainty estimates).
Keep desktop/other-job contention visible. Predeclare the sample/window and
resource budgets; calibrate short windows first rather than launching another
multi-hour trajectory. Numerical validation and working-set readiness precede
large allocations. The benchmark must report failed/skipped/capacity-limited
points and retain logs without retrying changed physics automatically.

Reports must include scaling/efficiency curves; operator versus full-step cost;
rebuild versus retained-list cost; per-rank imbalance; achieved bandwidth and
communication traffic; and timelines/fractions for exposed coordination. The
result should identify the limiting term and its work/GPU dependence, not merely
rank backend wall times. Preserve plain-machine-readable results and standalone
figures with exact experiment provenance.

## Implementation checkpoint — 3 November 2026

The initial suite is implemented for the existing Warp backend and documented in
[benchmarks/performance/README.md](benchmarks/performance/README.md). It includes
fresh-process precision/thread isolation, memory controls, all 17 existing core
operator/matrix stages, build/query/rebuild search phases, production accepted
steps and a separate instrumented RHS path. Input/Morton storage, CSR/chunked
topology, lanes, execution and convergence-check flags are explicit, recorded
choices. Numerical/finite-state checks, raw samples, capacity skips, timeouts,
source digests and CSV/Markdown/JSON comparisons are included. Profiling is a
separate pass; core hooks are disabled during the base timing.

Current limitations are explicit: the single-device driven Morton/source adapter
requires chunked lists; MFM/MFV Morton is unqualified; per-call RHS instrumentation
requires input/eager execution. Restart fixtures, actual DRAM-counter analysis,
C++ harness integration and distributed scaling remain subsequent work. The
stopped Isambard run's configuration and run manifest confirm Morton/eager with
CUDA graphs disabled. No remote run has been resumed.

## Execution sequence

1. Initial Warp manifest/timing schema and CPU/CUDA smoke controls are implemented.
   Extend the same reporting contract to qualified native CPU and single-GPU paths
   when the separate C++ backend is integrated.
2. Measure CPU memory/thread-scaling and GPU streaming/indexed-access controls;
   compare matched operator/RHS/accepted-step fixtures on workstation and GH200.
3. Profile the single-device cases and publish achieved bandwidth, traffic,
   device versus host time, and explanations for material FP32 performance gaps.
   This is the first performance gate; distributed work does not replace it.
4. Once the relevant distributed native paths are qualified, measure one-rank
   framework overhead and transport/host-copy/control baselines.
5. Run bounded one/two/four-GPU strong and weak scaling, including rebuild and
   evolved-state windows, and validate all endpoints/work counts.
6. Account for exposed synchronization, communication, imbalance and observation
   costs without double counting overlap; publish raw data and bottleneck findings
   before selecting tuning changes or authorizing longer/multi-node experiments.

The stopped 0.7.1 run is motivation and retained evidence, not a controlled scaling
benchmark: the local run used different runtime/build, chunk sizes and observation
policies. Keep its partial diagnostics/checkpoints available for fixture selection.
