# Native frontend port — active plan

## Common local-main baseline — 11 November 2026

User requests consolidating current work before branching for analytic-boundary
integration. All checked-out active codex branch tips are already ancestors of
the current integration checkpoints. **Core main `02dfc28` already contains the
precision work `c2b8aaf`.** Earlier handoff wording overstated its separation.
Frontend main is fast-forwarded to this checkpoint (implementation `af2b91d1`),
boundaries main to `b87cd8e`, and Remote main to `531547e`. Integrators and
Plotting are already on current main. New feature work should branch from these
local mains, using the canonical `/home/lu26029/dev/` checkouts.

Focused checks: **227 passed, one CUDA-only skip**: frontend 158/1, Core periodic
2, boundary native Scene/import/disk guard 3, Remote Python 60 and TypeScript 4.
Core periodic checks include FP32/FP64; fresh CPU native build succeeds. Initial
native setup lacked Ninja on PATH; reruns pass with the installed tool available.
Core layout guard and documentation whitespace checks pass. This is consolidation
of existing qualified sources, not a new GPU or full-matrix qualification.
[Audit and logs](../warpSPHDevelopment/core/experiments/common-integration-baseline/2026-11-11-r1/README.md).

Historical dirty worktrees remain intact: native-frontend test/report leftovers,
PESPH exploratory output/scripts and unrelated notebooks are not imported. Parked
experimental branches remain parked. No worktree removal or push. Continue the
analytic-boundary plan below from the common local-main baseline.

## Next phase: fast analytic boundaries across schemes and AD — 11 November 2026

User decision: commit the current multi-repository state, then integrate the
current fast analytic geometry into complete simulations, extend missing scheme
support (including ACSPH), and build AD for the same execution path. Assess
compressible solid walls, including bow shocks. This section supersedes earlier
blanket deferrals of analytic ACSPH/frontend AD; it does not qualify them.
The [checkpoint](NATIVE_FRONTEND_PORT_HANDOFF.md#coordinated-source-checkpoint--11-november-2026)
records committed source revisions. All inspected checkouts were clean.
No new simulation, numerical change or merge is part of this checkpoint.

### Starting support and gaps

| Consumer | Current evidence | Work next |
|---|---|---|
| Boundary geometry library | Modern solid/polygon/round primals and selected local VJPs are qualified in the boundary native plan. Legacy raw-FP32 disk/box tables retain explicit accuracy restrictions. | Select the fast modern implementation for the outputs actually consumed; measure complete stage cost. Standalone geometry support does not imply scheme support. |
| delta-SPH | Admitted by `runner.ANALYTIC_WALL_SCHEMES`; existing analytic stage terms and native provider qualification. | Connect/audit current fast provider; preserve pressure, viscosity, shifting, contact and body-load behavior. |
| IISPH / DFSPH / predictor / shift variants | Admitted by the runner; retain its experimental static, fixed-support qualification limits. | Cover moments and pressure operators as well as final forces, graph/rebuild/restart behavior. |
| ACSPH | Not admitted by the runner for analytic walls; current qualified runs use particle walls. | Derive the wall contributions from the existing method/reference: pseudo-time pressure/velocity stages, moments, surface/cone tests, transport and shift. Keep particle-wall controls. |
| Compressible SPH, CRKSPH, MFM/MFV and other schemes | Not admitted by the runner for analytic walls. Existing compressible particle-wall controls are tracked separately. | Inventory each actual scheme and its wall closure. Integrals alone do not supply EOS-consistent density, momentum and energy/flux boundary conditions. |
| End-to-end analytic-wall AD | Selected local boundary derivatives exist; inverse-validation I8 reports native aggregate rejection of live pose in reverse/JVP. | Carry live particle/query, support and body pose/geometry inputs through the selected aggregate and scheme; qualify both VJP and JVP. Do not detach controls to make a run pass. |

### Work order and acceptance

1. **Integrate the fast primal provider with existing consumers.** Audit consumed
   channels and geometry dispatch, then compare against the current provider at
   identical states/settings. Preserve stage timing and wall closures. Check
   changed-query/body replay, rebuild and complete restart. Profile geometry,
   search, contraction, scheme solve and reporting separately; use the new shared
   reporting baseline. Keep unsupported legacy precision routes explicit.
2. **Complete each changed operator's AD before performance tuning.** Add its
   reverse and forward actions through geometry, pose, support and fluid fields;
   check independent directional differences, transpose identities and short real
   trajectories on CPU/CUDA FP32/FP64. Distinguish fixed-topology derivatives from
   contact/search branch changes. Qualify replay/checkpoint behavior and installed
   native execution without Warp. Local VJPs alone do not complete this phase.
3. **Extend scheme support one scheme at a time, starting with ACSPH.** Establish
   paper/reference wall formulas before implementation; qualify primal and AD
   together. Hydrostatic and closed-domain controls precede wedge/dam-break and
   sloshing. Include full FP64 controls in numerical comparisons. Preserve the
   current source-matched particle-wall baseline and its unresolved accuracy notes.
4. **Assess and integrate compressible walls.** Follow
   [COMPRESSIBLE_WALLS_PLAN.md](COMPRESSIBLE_WALLS_PLAN.md): uniform closed gas,
   planar shock reflection and piston work first, then curved-wall bow shock.
   Verify each scheme's support/moment, EOS, pressure/flux and energy treatment
   against its paper and applicable reference code. Measure penetration, normal
   momentum, positivity, energy/work, shock location and convergence as well as
   cost. The documented curved-wall stagnation failure is a comparison target,
   not permission to invent a stabilizing force or filter.

Retain research code and evidence externally with pinned sources. Use serial GPU
jobs, progress, watchdogs and VisPy/viewer output for substantial trajectories;
separate exclusive timing windows from correctness checks. No new model defaults
or tolerance changes are approved merely by this integration plan.

## Complete: shared reporting polish — 11 November 2026

Implementation `4fe21526`; [qualification report](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-reporting-polish-r1/SUMMARY.md).
The shared Warp/native runner formats collected host scalars without allocator
queries or cache flushes. Redraw throttling starts after completion. Frame-GC
thresholds are preserved using one nested aggregate-counter snapshot. The final
report separates timed integration from other wall work, shows CUDA Torch peaks
once, and counts the first timed step when no initial diagnostic row exists.

Full native FP32 delta-plus sloshing reaches 7 s / 70,000 steps in **10.55 min**
versus **25.21 min** originally (**2.39x faster**). Progress takes **0.818 s**
versus 1158.87 s in the old instrumented control; integration takes 427.01 s,
diagnostics 163.94 s, other work 41.32 s. The old instrumented run took 30.17 min;
redraw cadence and instrumentation affect totals. Peak Torch allocated/reserved
memory remains exactly **169.63 / 208.00 MiB**. CRKSPH sharp KH completes 2.5 s in
44.38 versus 44.34 s, unchanged within timing noise, with progress enabled.

All **70,001** sloshing and **10,205** KH non-timing history rows match exactly.
Both cases' initial/final fields match byte-for-byte by dtype, shape and raw
bytes. Native guards record zero Warp launches; original sources remain intact,
and the candidate differs only in the three declared reporting modules. All
81 runner/reporting tests pass, with one CUDA-only pipelined fixture skipped in
the sandbox. First test setup hit the read-only Warp cache; the successful run
uses `/tmp` and both logs remain retained. Core repository layout check passes.

All qualification jobs are closed. Reuse this reporting baseline for subsequent
performance comparisons; numerical settings and diagnostic coverage are unchanged.

## Complete: delta-plus sloshing overhead profile — 11 November 2026

[Profile and allocator scaling proof](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-delta-sloshing-profile-r1/SUMMARY.md).
The full frozen 7 s / 70,000-step FP32 particle-wall run completed with export
and rendering off. All 70,001 non-timing diagnostic rows and initial/final fields
match the parent exactly; source hashes are unchanged and Warp attempts zero.
All profiling jobs and the serial microprobe are closed.

The profiled run takes 30.17 min versus the parent's 25.21 min; instrumentation
and timing-dependent redraw scheduling prevent treating these as identical
benchmarks. Attribution: progress reporting 1158.87 s (64.0%), integrator wall
envelope 438.31 s (24.2%; CUDA events 435.02 s), diagnostics 168.15 s (9.3%).
All other setup/hooks/guards take about 45 s together. The late progress cost
exceeds 100 ms/step while integration stays near 6–7 ms. GC timing overlaps
these categories and must not be added as separate work.

**Frontend reporting cause:** `_describeStep` queries both CUDA allocated and
reserved memory every redraw. Each query flattens/sorts the complete PyTorch
allocator statistics, including retained entries for retired graph pools.
Delta-plus recaptures its RHS after Verlet-list changes. In an isolated probe,
deleting 6000 graphs leaves 72,123 statistics keys and zero allocated tensor
bytes; one scalar memory query rises from 0.040 to 36.68 ms. Cache flushing is
only 0.0027 ms there, so the earlier cache-flush suspicion is not the main cause.
The progress throttle timestamps before formatting; expensive redraws approach
its interval and increasingly defeat the throttle.

**Follow-up completed:** the shared reporting repair and full qualification are
recorded above; no numerical model was changed.

## Complete: targeted export-cost and headless endpoint checks — 11 November 2026

**Approved scope reduction:** finish the active pair, then close the broad
export-cost sweep. Retain one CRKSPH 3D Sedov export-on/off pair as the large-output
check. Run sharp/smooth KH once headlessly for CRKSPH/MFV/constant-AV Monaghan,
plus the repaired particle-wall delta-plus sloshing endpoint once headlessly.
Other broad-sweep slots are cancelled, not failed. The cold analytic DFSPH pair
stays excluded; its previously queued repeat is cancelled because other matched
DFSPH pairs suffice. Numerical sources/settings stay frozen and GPU jobs serial.

**Complete:** all ten [targeted controls](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-output-cost-subset-r1/targeted-followup/README.md)
finished in 35.4 min, with zero Warp launch attempts and unchanged frozen source
hashes. All report rebuilds pass. The combined [results summary](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-output-cost-subset-r1/SUMMARY.md)
contains 28 qualified timing pairs and seven headless endpoints. Controllers are
closed; no further simulations are queued.

All six sharp/smooth KH cases reach 2.5 s with finite/positive states and no
velocity alarms. Delta-plus particle-wall sloshing reaches 7 s / 70,000 steps in
25.21 min, with no guard firing. Its peak speed is 7.36 m/s and density extrema
are 0.795–1.369 times rest density; pressure and density accuracy still require
review. Summed integrator time is 7.27 min. The other 17.94 min includes setup,
hooks, diagnostics and frontend work despite export/rendering being disabled.
The completed profile above attributes that remainder to reporting and diagnostics.
Compact fields, histories and report inputs remain (about 2.19 GiB total study
payload); checked successful full-state control exports were discarded.

The large-output CRKSPH Sedov3D check writes23.148 GiB and takes129.330 s with
export versus105.290 s without: **24.041 s /22.8% overhead** in this single pair.
Both arms take845 steps and their initial/final field fingerprints match exactly.
The successful full exports were container-checked/counted then discarded. This
is the high-volume exception to the small fluid-case overhead; no further broad
export-cost cases are queued. `targeted-followup/paired-results.json` retains it.

The initial broad sweep closed after65 arm/case slots (55completed,10unsupported);
115 remaining original slots are cancelled by approved scope reduction. Its
original180-slot manifests/results are preserved. A method-label catalog schema
error prevented compressible report generation; corrected derived manifest copies
use unchanged row presets. Both reports now pass, recorded in
`report-metadata-repair.json`; no numerical input or original manifest was changed.

Implementation commit `6c321bb2`: both Marrone MLS paths now receive physical
projection pressure without rebinding state fields. DFSPH sums its pressure stages;
VD+PS excludes its density shifting multiplier. 77 focused regressions pass;
four independent constant-pressure native CUDA oracles return exactly 9/7/2/2
with zero Warp attempts and unchanged density-pressure storage. The native fixture
uses the fresh-search probe route; the optional-quantity unit fixture also checks
the cached-search contract. Earlier traces remain unqualified, not relabelled.
The first preflight setup used an unsupported CaseSpec argument and advanced no
steps; that failed setup log is preserved separately from the passing r2 oracle.

User requests correcting Marrone's physical-pressure observation and a headless
rerun retaining only inputs/provenance and derived-data inputs. The narrowed
selection is fluid delta-plus/DFSPH/ACSPH and compressible CRKSPH/MFV/Monaghan
with constant AV, across their existing matrix cases. Use fresh paired export-on
and export-off controls on the same frozen sources/settings, without rendering.
Preserve original recorded evidence; do not change pressure solves or presets.
Only new disposable export-control states may be discarded after their derived
data and write-volume receipts are verified; retain necessary scalar traces.
No rendering/video occurs in either arm. Delta-plus retains the previous per-RHS
graph route while whole-step replay stays disabled in both arms; other execution
settings are unchanged. This avoids counting a different graph mode as export cost.
The export timings measure ordinary application writes, not fsync/durable storage
latency. Current-source compact initial/final particle fields remain for offline
analysis; successful full HDF5/private checkpoints are intentionally discarded.

Early full Marrone checks: ACSPH particle-wall and DFSPH analytic headless final
fields are bit-for-bit equal to the original recorded native runs. ACSPH paired
time excluding preparation is41.872 s export-on /41.725 s export-off, writing
0.608 GiB; single-pair noise precludes a precise small-overhead claim. The first
DFSPH analytic export-off run compiled three native boundary CUDA libraries:
121.031/86.584 s off/on is a startup confound, not an export advantage. Integrator
totals64.304/64.177 s and final field bits match. That raw pair remains excluded via
`timing-qualification.json`. Waiting analysis controller PID4094031 was cancelled
by the approved scope reduction before any repeat ran. Completed analysis is in
`SUMMARY.md`, `paired-results-qualified.json` and `headless-qualification.json`.
Frozen numerical sources are unchanged.

## Retained matrix bundle — 11 November 2026

The full native matrix, bounded follow-ups, corrected reports and selected older
Warp controls are collected in the [retained bundle](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-matrix-and-followups/README.md).
Its run index links results, videos, complete states and source records. All six
original campaign/report folders are preserved; their `.tmp` paths are compatibility
symlinks. File hashes and copied-reference comparisons are recorded in the bundle.
`CLEANUP.md` identifies retained data and exact duplicate older controls; it does
not authorize deleting whole older campaigns. No unrelated run or oracle was removed.

### Output cost and future retention

The retained payload is 424 GiB, including 386 GiB of uncompressed HDF5 states;
3D Sedov alone contributes 204 GiB in the main matrix. A 7.31 GiB Inutsuka
checkpoint contains only about 20 MiB of primary particle state; neighbour indices
in the main adjacency and two stage auxiliaries dominate. The writer synchronously
copies tensors to CPU and writes HDF5 outside the integrator timer. Periodic writes
affect loop timing; whole-run timing also includes initial/final export and encoding.
Existing matched MFV whole-run controls: native headless 19.971 s versus recorded
28.465 s; Warp 29.956 s versus 40.329 s. These output penalties combine plotting,
video and checkpoints; checkpoint-only overhead has not been isolated.

User questions the value of full periodic checkpoints for short reproducible runs.
Proposed future matrix policy: pinned runtime/sources, resolved configuration,
prepared initial fields, diagnostics, videos and compact final fields; opt into
full checkpoints for restart qualification, expensive continuations or failure
windows. Preserve all required histories when a full restart is retained. Separate
solver benchmarks from output-inclusive measurements. No existing states deleted.

## Matrix follow-up — 11 November 2026 (bounded investigation complete)

Original campaign is closed: fluid77 completed/80 runnable; compressible122
completed/142 runnable, with all20 KH failures in initial diagnostic imports.
The original frozen numerical sources and saved states remain unchanged.

Startup repairs: Michel characteristic-velocity wrapper no longer imports Warp
kernel declarations on native Core. Full-resolution delta-plus sloshing advances
five recorded accepted steps with zero Warp launches. Shared unchanged Gresho/KH
helpers no longer import benchmark reports; both KH Monaghan variants advance
five recorded steps. These are startup fixtures, not endpoint reruns. Couette's
undefined Warp alias now dispatches to the native disk API, which retains its
explicit FP32 legacy-table accuracy rejection. No casts/geometry alternatives
or accuracy guards are changed; full FP32 Couette stays unsupported on this route.

**MFV timing correction:** the earlier historical integrator-ratio slowdown is
withdrawn. Geometry/primitive refresh moved inside current conserved-step
finalization; the old timestep cached geometry outside the integrator timer.
October Warp Sedov loop29.705s versus current headless Warp29.857s, despite the
integrator median rising1.606→9.786ms. Matched full-case current native versus
Warp: headless19.877/29.857s (1.50x native advantage); recorded25.802/37.595s
(1.46x). Headless median integrators6.001/9.786ms. Three-repeat early-state probes:
MFV2.394/4.297ms; MFM4.128/7.723ms. Flux/neighbor traversal dominate GPU time,
and native flux is faster in this prefix. No kernels were tuned. Historical
meshless timer ratios are unranked, rather than reported as native regressions.

Current-source full accuracy controls: CRK Gresho velocityL1 Warp0.0329944,
native0.0330514 (0.173% apart); Inutsuka pressure-equilibrium max pressure error
Warp0.0573149/native0.0577326 (0.729%). Effective presets differ from October:
CRK monotonePairVelocity off→on; Inutsuka cubicVolume on→off. Separate native
restoration controls give0.0222089 and0.0439849, versus old Warp0.0226233 and
0.0370259. These flags explain much, not all, of the historical accuracy shift.
Remaining cubic-volume discrepancy stays explicit; no default is reverted or
promoted. Initial fields and effective-setting differences are retained.

Validation:69 harness checks,3 CUDA characteristic-velocity independent-oracle
checks,1 native disk-dispatch guard test and11 benchmark protocol checks pass.
Recorded startup fixtures, four full accuracy controls, two older-setting
controls and three full MFV output controls complete. All viewing copies decode;
complete states/guard results and unchanged numerical function bodies are
verified. Headless timing controls intentionally omit video. Probe setup failures
are retained separately and excluded from numerical results. No new full matrix,
FP64 campaign, model, tolerance change or generic recovery was run.

Evidence: `.tmp/native-matrix-followup-2026-11-11-r2/SUMMARY.md` (Sun prefix in
follow-upr1); corrected final images in `.tmp/native-matrix-comparison-2026-11-11-r2/`.
Next: full endpoint reruns of startup-repaired rows within a declared allocation;
review common preset changes separately from native accuracy. Preserve the six
unmatched Marrone physical-pressure scores until their observation path is fixed.

## Overnight native primal matrix — 11 November 2026 (running; comparison snapshot)

At 08:02 GMT, saved-result comparison covers all 105 fluid slots and the first
126 compressible slots. Fluid: 77 completed / 80 runnable; IISPH TGV stops at
4.50455/5s (the old Warp run also failed); Sun delta-plus sampled-wall sloshing
and delta-SPH Couette have native setup NameErrors (`scalar_t`, `warpdisk`).
Compressible: 118 completed, eight unsupported, 24 pending at this snapshot.
The controller continues the remaining 3D Sedov/KH queue within its original
10-active-hour limit. No new simulation was launched for the comparison.

The images compare retained Warp fluid controls (21–27 October) and consolidated
compressible results (24 October). Projection integrator medians improve
1.69–1.83x; compressible SPH method medians mostly improve 1.7–2.5x, while MFV
is slower in six valid pairs (1.15–3.70x native cost). These are descriptive
integrator comparisons with different trajectories/source versions, not repeated
isolated benchmarks. Old compressible wall costs were headless; new wall costs
include recording/checkpoints and must not be compared as like-for-like speedup.

**Pressure observation defect:** six Marrone DFSPH/predictor/VD+PS quality cells
are unranked. The current case MLS probes read stored density pressure while the
old harness supplied physical pressure. VD+PS density pressure is its auxiliary
shifting multiplier. The apparent 70–75x trace-error rise is not a physical
pressure comparison. Common pressure-slope/mean diagnostics use physical pressure;
sloshing has its own physical-pressure observer. Correct the Marrone observation
path before a future pressure qualification; do not inject changes into this
running frozen campaign. Full traces cannot be recovered from sparse states.

Gresho's completed runs lost final metrics because the frozen bundle omitted
`benchmarks`, imported transitively by `av_report`. Ten metrics were recovered
offline from saved fields/history with the unchanged analytic recipe. CRKSPH
Gresho velocity L1 rises 0.02262→0.03305 (~46%); Inutsuka pressure-equilibrium
error rises 0.03703→0.05773 (~56%). Several Sedov 2D errors decrease; four old
invalid endpoints are now positive/finite. These changes are not attributed to
the backend alone. Keep the benchmark import dependency explicit for remaining
KH diagnostics and future source bundles. ACSPH completes all seven supported
cases; old Warp ACSPH uses a different configuration and is excluded from ratios.

Comparison products: `.tmp/native-matrix-comparison-2026-11-11-r1/` contains the
native/previous/paired images, PDFs, table, initial-tensor differences and concise
README. Six pressure scores are excluded, original records retained, per-repo
commits taken from the authoritative freeze manifest rather than inherited parent
Git probes. This report uses CPU-only postprocessing; numerical sources unchanged.

User requests the full fluid and compressible matrices on the merged native
backend, for accuracy and observed compute cost without GPU contention. Use
all existing method presets, full declared resolutions/endpoints and native
host/core/frontend/search execution. Preserve supported boundary variants and
explicit unsupported cells. ACSPH uses the restored source-count/history
configuration most recently qualified across the fluid row. Other presets keep
the existing matrix choices; compare this as a capability survey, not identical
physics or equal-compute benchmarking. FP32 is the normal screening precision;
retain the compressible matrix's declared FP64 Noh/Kidder columns.

Run GPU cases serially with progress, pause-aware watchdogs, viewer registration,
VisPy video, accuracy/invariant histories and complete accepted-state outputs.
Retain numerical/runtime failures without tuned retries. Report setup/warmup,
integrator timing and evolution/output cost separately where available. Do not
claim universal usability from the native AD integration tests.

The declared queue has 255 cells: 80 runnable fluid and 142 runnable compressible
cases, with 33 unsupported cells retained. Full endpoints remain unchanged.
Run root: `.tmp/native-full-matrix-overnight-2026-11-11-r2/`. A ten-hour active
budget and one-hour per-cell ceiling bound the overnight run; remaining cells
stay pending. The source-matched CUDA build is complete. Sources are frozen,
every Warp launch path is rejected, and videos are decoded after each case.
Complete state checkpoints replace dense particle-only trajectory output.

All 68 focused harness tests pass. All 80 supported fluid configurations validate
through their direct CaseSpec runner; all 142 supported compressible
configurations prepare. Explicit sampler imports repair native setup without
changing calculations. The separate CPU three-step recording fixture passes
with viewer registration, complete final checkpoint and zero Warp launches.

The initial r1 attempt completed ten full linear-wave controls and the full
particle-wall deltaSPH hydrostatic case (t=4). Eight projection hydrostatic
slots failed during setup, before advancing, because the independent boundary
backend selector was omitted. The maintained launchers now select the entire
native stack before imports. A full-resolution, three-step CUDA hydrostatic
preflight passes with native boundaries and zero Warp launches. These short
fixtures verify the pipeline, not endpoint accuracy. R1 evidence is retained;
r2 starts every cell fresh with unchanged numerical settings and CUDA binaries.

Profile videos use independent axis scales and exact bounds: VisPy's
zero-margin fallback previously hid small-amplitude waves. Recording includes
the exact final state before encoding. Neither repair changes physics.

Storage cleanup found an inactive 9 October GIZMO pre-attempt with 830 GiB of
stdout/stderr. The two logs were retired after saving diagnostic excerpts;
its small results/restarts were kept. Available space is now about 832 GiB.
The user also explicitly ends the obsolete FP64 session (PID 979363). Future
FP64 comparisons must start fresh. Frozen references and saved states remain.
Cleanup record: `.tmp/storage-cleanup-2026-11-10-r1/`.


## Current checkpoint — locally merged (9 November 2026)

Current checkpoint (9 November): M4 CompSPH stabilization is qualified and integrated into local frontend, Core and boundaries mains. Source owner suites, full builds, three distinct runtime evidence gates, frozen branch controls and bitwise primals pass. The immutable r2 receipt is finalized. Godunov/Inutsuka AD remains deferred with later meshless work after merging; no performance branch was started.

User priority (9 November): repair and qualify the three CompSPH CUDA FP32 AD failures first, including the Warp reference pullbacks where needed. Preserve primal arithmetic, numerical defaults and tolerances. Godunov/Inutsuka AD repairs are deferred with later meshless work after merging; retain their four known CPU FP32 failures explicitly without making them a prerequisite for this CompSPH checkpoint. M1 periodic integration and M3 bounded range repairs remain qualified. No cross-session status messages are needed.

Index: [PLANS.md](PLANS.md). Updated 9 November 2026.
Fresh-session instructions: [NATIVE_FRONTEND_PORT_HANDOFF.md](NATIVE_FRONTEND_PORT_HANDOFF.md).

## Active objective — complete native simulation execution

User-approved order (8 November): return to the original general native port,
then make Warp optional for native runs, then add meshless AD and solve-level
adjoints. The completed operator AD checkpoint closes the agreed differentiable
operator scope; it does **not** complete the whole simulation port or establish
universal AD support. ACSPH is now reopened by the user (9 November): integrate the qualified local
Warp implementation, qualify native primal execution, then tune performance
before returning to scheme ablations. See ACSPH_REFACTOR_PLAN.md.

The target is complete supported non-ACSPH simulations with native numerical and
search kernels plus Torch orchestration, followed by a native installation that
can execute without importing or installing Warp. Keep Warp available as the
optional reference backend. Preserve equations, methods, public results,
integrator semantics, neighbor/particle identities and existing defaults.

| Phase | State | Deliverable / completion gate |
| --- | --- | --- |
| Operator primal and AD contracts | Complete in inherited scope | Foundations 13/13; first-order products through all seven projection maps. Zero required missing AD rows; four ACSPH rows deferred. Existing unsupported/Torch/partial contracts remain explicit. |
| N0: whole-run dependency and execution audit | **Complete — bounded baseline and first repair** | Inventory supported solver/configuration routes and their setup, initialization, search/rebuild, boundary, accepted-step, diagnostic/output, graph and restart paths. Classify actual Warp kernels separately from host imports/types/decorators. Establish a small guarded whole-run baseline and fix its first bounded blocker. |
| N1: native computation through complete runs | **Qualified representative launch matrix including analytic polygon provider; broader configuration closure remains explicit** | Close one supported route at a time with native frontend/core/search selection. Reject unexpected Warp launches throughout the run, including warmup, rebuild and restart; check accepted state, physics/invariants and relevant eager/graph/chunk behavior. Expand across SPH and meshless solver families and existing supported boundary modes. |
| N2: optional Warp runtime | **Qualified declared source matrix — periodic 2D/3D, sampled/modern analytic walls, grid/rebuild, checkpoint and whole-step graph; inherited CUDA FP32 Monaghan standard-restart limitation retained** | Native imports and complete runs reject Warp imports; explicit Warp reference remains usable. See the grid/lifecycle report for bounded coverage and known controls. |
| N3: installation and final stack qualification | **Qualified declared source/native-JIT matrix CPU/CUDA FP32/FP64; inherited CUDA FP32 Monaghan checkpoint xfail retained** | Real isolated wheel installs without Warp, normal resolver/pip check, installed origins/CLI, complete representative runs, rebuild/checkpoints/graphs/final output and bitwise mixed Scene parity. |
| M0: merge-readiness CompSPH AD | **Five CPU failures repaired; CUDA FP32 gate open** | Fresh full CPU FP32 863 pass/52 skip; FP64 899 pass/16 skip. CUDA force/heating FP32 541 pass/26 skip/3 inherited failures, exactly reproduced by pre-repair libraries; FP64 568 pass/2 skip. Core 40 AD and 6 standalone checks pass. Installed without Warp CPU 8 / CUDA 6 owner checks per precision. 5,400 primal tensors bitwise unchanged. [Repair and remaining blocker](docs/native_compsph_ad_stabilization_2026_11_09.md). |
| M1: periodic-distance integration | **Qualified declared CPU/CUDA geometry and runtime matrix** | Core `e16abb4`, frontend `2737857`, preserved source worktree. Warp CUDA 49 passes per precision; standalone native 10 passes; launch rejection 4 runs per precision; source import rejection 26; cold/final installed FP32 49 pass/one skip/strict inherited checkpoint xfail and FP64 50 pass/one skip. Three exact inherited CompSPH CUDA discrepancies retained; four broader Inutsuka CPU comparisons also reproduce before integration. [Integration and evidence](docs/native_periodic_integration_2026_11_09.md). No main merge. |
| M2: native FP32 stability screen | **Screen complete; production determinant repair qualified** | 488 native files and 20 generator/support inputs screened. Core `e52b1b7` repairs 2D FP32 renormalization determinant cancellation using FP32 FMA; CPU 3 pass/1 skip and CUDA 4 pass include AD and changed-matrix graphs; old-library regression fails. The screen confirmed quotient AD, acoustic Riemann and native spectrum range issues; their bounded repairs are qualified in M3. Unused small-pinv and legacy-edge issues lower priority. [Findings and scope](docs/native_fp32_stability_screen_2026_11_09.md). Bounded native helper repairs are qualified in M3; remaining general conditioning, Torch fallback and manual derivative ranges stay explicit. |
| M3: finite-range FP32 repairs | **Bounded repair qualified; CompSPH follow-up in M4** | Shared quotient AD, normalized acoustic weighting and large finite native spectrum scaling implemented. Maintained scalar Core/frontend C++/CUDA 12/2 pass; Core existing CPU 44 pass/one skip, CUDA 45 pass plus four new public cases per device. GPU Godunov/Inutsuka/dissipation 99 pass per precision; CPU four exact inherited Inutsuka failures retained. CompSPH profiles CPU 180 each; CUDA 177/180 with three exact inherited FP32 failures. Final installed no-Warp CPU 49 each, CUDA 49/50 with prior skips/strict checkpoint xfail. [Repair and limits](docs/native_fp32_range_repairs_2026_11_09.md). |
| M4: CompSPH CUDA FP32 pullback repair | **Qualified and integrated into local mains** | Final 592-case owner matrix: CPU 547/567 and CUDA 566/586 FP32/64 passes, no failures; explicit skips. Origin margin, frozen singular controls and 2,160 bitwise primal tensors qualified. Fresh full builds, separate source launch/import gates and installed-without-Warp owner/runtime matrices pass. Frontend source 0b71c03b, Core c2b8aaf and boundaries 5ac7bf1 merged locally. [Repair/scope](docs/native_compsph_pullback_repair_2026_11_09.md); immutable r2 receipt finalized/SHA-verified. Godunov/Inutsuka AD remains deferred. |
| Meshless AD | Later, separate capability work | Geometry/closure → reconstruction/fluxes → rates → accepted-step differentiation, initially on fixed neighbor topology. Use independent/Torch references and operator-sized closeouts. |
| Linear solve AD | Later, separate capability work | Prefer a differentiable solve boundary for converged solves, using transpose actions/solves and operator-parameter products; retain inference workspaces internally. Fixed-iteration differentiation is a distinct replay/unrolling contract. |
| ACSPH primal execution | **Implemented; dam-break qualification failed** | Local controls integrated on main. Native C++/CUDA and Warp-free host preserve native control fields/histories; exact CSR tuning gives 92–95 ms versus Warp 120–121 ms on a fixed full-resolution input. Old native-host row complete. Native CUDA dot/length contraction repair is verified; fresh repaired Marrone runs still differ and strict comparisons fail. Neighbor membership is identical, but order amplifies near-zero normal/cohesion sensitivity. Prior timings precede this repair. See ACSPH_REFACTOR_PLAN.md; AD and scheme ablations remain later work. |

### Start with a bounded, useful increment

Start from the existing periodic delta/delta+/plain-DFSPH native-neighborhood
controls. They reject Warp launches **inside the RHS only**, not throughout
initialization, diagnostics, output and restart. Select one short stable periodic
case as the first whole-run gate, audit every phase and add launch rejection
before setup. Then repair the first actual blocker and close that route; do not
spend the new session solely enumerating imports or rerunning all old owners.

Grow coverage by dependency: stable periodic SPH baseline; sampled/analytic
boundaries and incompressible projection; compressible/corrected/adaptive-support
SPH; Godunov/PESPH and MFM/MFV consumers, reusing existing accepted-step fixtures.
Choose the next route from the observed dependency map, rather than assuming
that an operator row certifies its entire family. Track supported and unsupported
configurations explicitly. The known divergent default IISPH relaxation stress
is a shared numerical limitation, not a reason to change solver tolerances or a
passing native qualification. Long historical scene matrices are not the first
iteration gate.

### Acceptance and evidence

* Keep kernel-launch freedom, Warp-import freedom and no-Warp installation as
  three distinct claims. A blocked import must fail clearly; do not satisfy it
  with a fake Warp module or silent fallback. A quiet timestep does not qualify
  setup, boundaries, plots or restart.
* For N1, guard all used launch mechanisms (including recorded commands and
  capture-time launches). Account for graph replay whose launches were captured
  earlier. Use native-dispatch observations as well as absence of Warp launches.
* Keep targeted CPU/CUDA FP32/FP64 checks for changed routes, frozen/rebuilt lists,
  supported CSR/owned chunks, graphs and restart. Reuse unchanged qualified
  operator evidence; collect tests before selecting a bounded routine. Broaden
  testing only for changed shared dependencies or explicit release gates.
* Preserve focused operator tolerances (global FP32 4e-5 / FP64 5e-10 unless a
  previously documented narrow qualification applies). Full trajectories follow
  [the existing acceptance policy](docs/native_backend_acceptance.md): compare
  matched physical inputs, clocks, invariants and case metrics; do not demand
  bitwise long trajectories or conceal unexplained material differences.
* Keep accepted-step semantics, non-default streams, stored state/history and
  checkpoint ownership intact. Record wall time and ms/step using uninstrumented
  controls; audit/profiler overhead is not performance evidence.
* Every checkpoint updates this phase table, PLANS.md and the handoff in the same
  session, names **NEXT**, and retains commands, exact selections, failures,
  source/library hashes and a fresh immutable evidence receipt.

### Boundaries on this stage

Do not add meshless derivatives, workspace-recursion adjoints, higher/general
functional/vmap or shared row-chunk/solver AD as incidental cleanup. For future
solve-level AD, define convergence/error, transpose, boundary/nullspace/gauge and
parameter-gradient contracts first; a converged-system adjoint is not the
derivative of an arbitrarily truncated solver. Do not switch numerical/backend
defaults, merge/publish/deploy, resume remote runs or launch distributed scaling
as part of this continuation. Preserve the user-selected worktree and unrelated
main-checkout changes. Detailed formulation/stability research remains separate.

The operator capability matrix remains 95 logical rows with 0 required native AD
gaps and 4 deferred gaps. This count describes operators and is **not** a whole-
stack completion metric. Inherited alpha CSR/grid, meshless/manual implicit-pair,
workspace/diagnostic and other documented derivative limits remain in force.


## Whole-run checkpoint — 8 November 2026

N0 is qualified; N1 has a maintained representative baseline. The periodic delta,
delta+ and DFSPH guards now enclose initialization, diagnostics, step/capture,
output and chunk checkpoint/resume, rejecting `wp.launch`, `launch_tiled`,
recorded `Launch.launch`, `capture_launch` and Warp capture entry. The bounded
chunk configurations agree bitwise with flat state and resumed state; the CUDA
delta+ requested-graph controller agrees bitwise with eager execution; actual
whole-step capture is established only by the stronger N1 fixture below.

The first actual kernel escape was sampled-wall deltaSPH free-surface normal
setup: `renorm -> pinv.wrapper -> pinv2x2_warpBackend`. The facade ignored the
native numerical selector. A four-line paired-core repair routes it to the
existing native inverse, preserving the inherited neighbor gate, cutoff,
signed eigenvalues and derivative contracts. No numerical C++/CUDA source,
operator tolerance, integrator or physical default changed. Three strided,
low-count/singular/dimension dispatch controls pass in each context.

New whole-run tests observe native compiled dispatch and search, finite state,
positive fluid density, a bounded short-run energy budget, and the final HDF5
clock across Monaghan, CRKSPH, CompSPH, GSPH, InutsukaGSPH, PESPH, MFM/MFV and
sampled-wall deltaSPH/IISPH/DFSPH/predictor/shifting. Meshless search belongs to
its stage geometry; wall/ghost density positivity is not a fluid invariant.
CPU32 and CPU64 each pass 19 checks with one CUDA-graph skip; CUDA32 and CUDA64
each pass 20. Tiny repeated fixtures omit video explicitly and stream progress.
No long-flow accuracy or throughput claim; unrelated GPU work causes contention.
Original launch failure and fixture failures remain in the immutable receipt:
`native-frontend-whole-run-20261108-r1` (source/library pins, commands/wrappers,
exact selections via maintained parametrization, raw logs and patches).

The periodic audit completed through initial shuffling, accepted stages,
diagnostics and output; sampled-wall setup exposed the actual remaining kernel.
Host Warp initialization/streams/types/decorators are still present. A separate
fresh native-host import blocker stops in `warpSPHCore.util.support`; this is
import evidence, not a failed kernel-freedom check. No no-Warp installed claim.

**N1 expansion:** 100 passes / 4 CUDA-only skips / 20 strict analytic-provider
expected failures across four contexts. Native MFM/MFV chunk restart and actual
CUDA capture/replay/rebuild/recapture qualify; the earlier requested-graph
controller check did not by itself prove capture. See the current
[whole-run report](docs/native_whole_run_2026_11_08.md).

**BLOCKER / NEXT:** the external `warpSPHBoundaries` provider has no non-Warp
execution backend: box-table generation and subsequent analytic wall operators
are Warp kernels. Coordinate that dependency port before closing N1. N2 native
imports and N3 installation without Warp remain unfinished, distinct gates;
`util.support` is the first observed fresh native-host import failure. ACSPH/
dynGPUSPH and derivative deferrals remain.

## Completed operator checkpoint and historical decisions

The dated entries below retain prior evidence. Their old NEXT instructions are
superseded by the active N0–N3 sequence above.

## Active operator checkpoint — projection sampled gravity complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection contact-pressure diagonal | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection sampled gravity | Complete | Frontend23c1e28.172 checks/context: CPU64 168+4 skips, CPU32 162+10; CUDA64 172, CUDA32 166+6. |
| Reverse and native JVP | Complete | Exact kind-0 query/kind-1 solid gates, independent gradient and solid-contact periodic displacements, global owned contact/gravity fields and grouped gradient contractions qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed geometry/contact/gravity cases; independent equations, public sampled boundary acceleration, four captures/precision and sampled-wall IISPH stages pass. |
| Matrix and selection | Complete |61 routine /172 owner /172 exhaustive collected only;95 logical rows,4 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Artificial compressibility: dynGPUSPH operators | **NEXT** | Close dynGPUSPH operators, shifting, JST switch and residual in dependency order. |

Immutable evidence: `native-frontend-sampled-gravity-ad-20261108-r1`.
The known solid pressure extension is minus the sum of reference rest volume,
dot(queryGravity,minimum_image(referencePosition-queryContact)) and the kernel
gradient at queryPosition-referencePosition. The two periodic displacements carry
independent winding and bound derivatives. Query contact/gravity fields use
i+rowStart; volumes and reference geometry stay global. Query kind0 and reference
kind1 are literal gates, operation direction is ignored, and no self/radius skip
is added.

All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, thirteen individual masks/directions, singular supports/volumes/
contact/gravity fields, excluded NaN queries and no-solid all-NaN inputs,
geometry/vector aliases, live duplicate solid edges, CSR codecs/strides/
determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, independent periodic windings and supplied/implicit grids pass.
Three standalone/separate and three shared-population contact/gravity kinematic
compositions pass actual reverse/forward gradcheck in every dimension. Public
sampled boundary-pressure acceleration uses its inherited Gather support.

All seven projection maps now have ordinary first-order reverse and native JVP
within the inherited scope. Their legacy forward-only check now requires finite,
nonzero aggregate position gradients. Two public-oracle fixture failures remain
archived: an incorrect KernelMean oracle for the Gather wrapper, then a missing
required kernel constructor argument. No numerical operator failure or tolerance
exception; global4e-5 FP32/5e-10 FP64 unchanged.

Three accepted sampled-wall contact-Shepard IISPH A/B steps/context observe
nonzero sampled-gravity dispatch and agree in final fields. Existing tank contour
geometry is supplied only for contact lookup; explicit particles representation
retains sampled wall quadrature. The runner's generic provider warning does not
change this test's representation. Tiny loops stream progress and omit video.
Four production binaries and sources retained; previous contact-diagonal
binaries and core source unchanged. No model default, higher/general functional/
vmap, shared row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |5.582/1.923 |159.98/152.66 |
| cpu float32 |2.009/1.897 |160.66/150.21 |
| cuda float64 |23.739/0.099 |11.63/10.04 |
| cuda float32 |0.629/0.081 |8.69/6.49 |

Cold controls and tiny samples prevent throughput improvement claims. Compare
only matched sampled-wall contact-Shepard controls; the previous analytic-wall
fixture used different quadrature. Continue the authorized queue.

## Active operator checkpoint — projection contact-pressure diagonal complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection pressure diagonal | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection contact-pressure diagonal | Complete | Frontend7d03bd7.228 checks/context: CPU64 224+4 skips, CPU32 218+10; CUDA64 228, CUDA32 222+6. |
| Reverse and native JVP | Complete | Independent gradient/contact periodic displacements, literal scalar interpolation and positive-denominator gates qualify with global owned field roles. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and contact-Shepard IISPH stages pass. |
| Matrix and selection | Complete |69 routine /228 owner /228 exhaustive collected only;95 logical rows,5 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection sampled gravity | **NEXT** | Close sampled gravity, then the four artificial-compressibility rows in order. |

Immutable evidence: `native-frontend-contact-diagonal-ad-20261108-r1`.
The pair term multiplies reference volume, query-volume contact interpolation
and dot(kernelGradient,referenceWallGradient); the self term subtracts query
interpolation times dot(totalGradient,queryWallGradient). Kind-0 query/reference
and strict denominator>0 gates precede floating arithmetic; NaN/nonpositive
denominators exclude their terms. Query fields use i+rowStart and reference
indices remain global. Literal scalar kernel shapes, floor-norm derivatives,
support wrappers, saved scalar quotients and grouped gradient contractions
preserve the reference equations and first-order arithmetic.

All15 laws, six supports,15 ignored directions, arbitrary kinds,90 admitted
gradient/contact origin/near-origin/cutoff controls, separate/alias populations,
unused masses/densities, fifteen individual masks/directions, singular supports/
volumes/vector fields/denominators, excluded NaN queries and all-NaN fields behind
inactive denominator gates, mixed positive/excluded denominators, geometry/vector
field aliases, live duplicate fluid edges, CSR codecs/strides/determinism/
topology, global tails/owned offsets/range-overflow guard, normalization,
independent periodic windings and supplied/implicit grids pass. Global4e-5
FP32/5e-10 FP64 unchanged, no final tolerance exception. The initial CUDA32 viscosity near-origin
contact-position mismatch was traced to floating-point fusion in the dynamic scalar tape. A power
grouping prototype did not resolve it. A literal scalar reverse now matches
Warp bit-for-bit for unit and1e16/1e20/1e24 amplified probe seeds, including
the composed normalized scalar kernel. Fresh R3 caches and full requalification retain
the failed trial; the routine selection pins both gradient/contact viscosity
near-origin and adhesion cutoff regressions.

The initial contact-Shepard integration fixture lacked its required contour
provider and stopped during setup. The corrected existing analytic-wall fixture
provides that geometry; three accepted A/B steps/context observe nonzero contact
diagonal dispatch and agree in final fields. Analytic-wall IISPH remains an
experimental method; this gate qualifies backend dispatch and agreement. Failed
setup, both numerical trials, isolated probes and strengthened field/gate cases remain
archived. Tiny loops stream progress and omit video. Four compiled libraries and
sources retained; previous pressure-diagonal binaries and core source unchanged.
No model default, higher/general functional/vmap, shared row-chunk or solver-AD
claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |9.071/0.840 |15.85/14.07 |
| cpu float32 |6.400/0.807 |18.30/15.93 |
| cuda float64 |0.717/0.091 |12.14/9.59 |
| cuda float32 |24.522/0.085 |12.47/9.81 |

An initial CPU64 control measured about33% overhead; subsequent controls are
lower on both precisions and vary across repeats. The unchanged Wendland production formula and
this variation prevent attributing the difference to the viscosity AD repair.
Raw timings are retained. Cold controls and tiny samples prevent
throughput improvement claims. Compare
only matched analytic-wall contact-Shepard runs; the preceding sampled-wall
fixture used a different closure. Continue the authorized queue.

## Active operator checkpoint — projection pressure diagonal complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection pressure acceleration | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection pressure diagonal | Complete | Frontend4a612fc.173 checks/context: CPU64 169+4 skips, CPU32 163+10; CUDA64 173, CUDA32 167+6. |
| Reverse and native JVP | Complete | Reconstructed row reduction, global self-volume/ratio/total-gradient nonlinear expression, saved scalar quotient and exact fluid gates qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |57 routine /173 owner /173 exhaustive collected only;95 logical rows,6 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection contact pressure diagonal | **NEXT** | Close contact diagonal, sampled gravity and artificial compressibility in order. |

Immutable evidence: `native-frontend-pressure-diagonal-ad-20261108-r1`.
Reverse first reconstructs the primal sum of reference-volume-weighted squared
gradients, then differentiates the final expression with global self volume,
density ratio and total gradient before a second pair pass. JVP carries primal
and tangent reductions with explicit activity. The Warp reference already applies
the nonlinear factor outside the reduction; it remains unchanged.

All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, thirteen individual masks/directions, singular supports/volumes/global
fields, excluded NaN queries, isolated nonfinite reduction with only gradient
direction, gradient/query-position alias, live duplicate fluid edges, CSR codecs/
strides/determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, periodic bounds and supplied/implicit grids pass. Global4e-5
FP32/5e-10 FP64 unchanged, no tolerance exception or failed numerical case.

Three accepted IISPH A/B steps/context observe nonzero diagonal dispatch and
agree in final fields. Tiny loops stream progress and omit video. Four compiled
libraries and sources retained; previous pressure-acceleration binaries and core
source are unchanged. No model default, higher/general functional/vmap, shared
row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |5.070/1.699 |93.02/83.13 |
| cpu float32 |1.764/1.679 |79.96/84.64 |
| cuda float64 |23.353/0.088 |8.19/6.68 |
| cuda float32 |0.428/0.086 |4.91/3.53 |

Cold controls and tiny samples prevent throughput improvement claims; retained
native stage costs remain comparable to the preceding all-native fixture.
Continue the authorized queue.

## Active operator checkpoint — projection pressure acceleration complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection density rate | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection pressure acceleration | Complete | Frontendcf9d956.179 checks/context: CPU64 175+4 skips, CPU32 169+10; CUDA64 179, CUDA32 173+6. |
| Reverse and native JVP | Complete | Pair saved-scalar quotient and grouped query vector quotient retain literal density-ratio poles, global fields and exact fluid gates. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and nonzero pressure-force IISPH stages pass. |
| Matrix and selection | Complete |59 routine /179 owner /179 exhaustive collected only;95 logical rows,7 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection pressure diagonal | **NEXT** | Close pressure diagonal, contact diagonal, sampled gravity and artificial compressibility in order. |

Immutable evidence: `native-frontend-pressure-acceleration-ad-20261108-r1`.
All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, sixteen individual masks/directions, singular supports/volumes/global
pressure fields, excluded NaN queries, isolated inactive-force nonfinite fields,
vector field/query-position aliases, live duplicate fluid edges, CSR codecs/
strides/determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, periodic bounds and supplied/implicit grids pass. Final query
vector division groups its denominator pullback as dot(numerator,bar)/(den*den),
including underflow poles and zero adjoints; pair scalar division retains the
saved quotient. No tolerance exception: global4e-5 FP32/5e-10 FP64 unchanged.

The initial native JVP omitted the quotient's activity marker; fixed in fresh
R2 caches and requalified. The first integration fixture had identically zero
pressure and failed its nonzero-force assertion. The final fixture scales the
fluid cloud to0.85 about its centroid and exercises nonzero pressure force in
three accepted A/B steps/context, with matching final fields. This high-velocity
dispatch stress is not physical-method validation. Original failures, exact
receipt filters and strengthened isolated-field reruns remain archived. Tiny
loops stream progress and omit video. Four compiled libraries and sources are
retained; previous density-rate binaries and core source are unchanged. No model
default, higher/general functional/vmap, shared row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |1.782/1.718 |74.26/90.37 |
| cpu float32 |1.691/1.689 |68.95/88.69 |
| cuda float64 |23.579/0.110 |9.14/6.84 |
| cuda float32 |0.454/0.078 |5.91/3.83 |

Measured CPU overhead is retained as a limitation. Cold CUDA controls, differing
pressure iteration paths from the preceding zero-pressure fixture and the tiny
sample prevent throughput improvement claims. Continue the authorized queue.

## Active operator checkpoint — projection density rate complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection gradient sums | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection density rate | Complete | Frontendd32e2e3.176 checks/context: CPU64 172+4 skips, CPU32 166+10; CUDA64 176, CUDA32 170+6. |
| Reverse and native JVP | Complete | Exact kind-0 query/reference gates, global velocity differences, wall dot, ignored operation direction and nonfinite active-direction semantics qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall-gradient cases; independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |62 routine /176 owner /176 exhaustive collected only;95 logical rows,8 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection pressure acceleration | **NEXT** | Close normalized pressure/density-ratio force and global wall channels, then diagonals, sampled gravity and artificial compressibility. |

Immutable evidence: `native-frontend-density-rate-ad-20261108-r1`.
All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
kernel origin/near-origin/cutoff controls, separate/alias populations, unused
masses/densities, thirteen individual inputs/directions, singular supports/
volumes/velocities/walls, excluded NaN query rows, isolated wall directions with
nonfinite velocity, velocity/reference-geometry and wall/query-position aliases,
live duplicate fluid edges, sparse CSR widths/strides/determinism/topology,
global tails/owned offsets/range-overflow guard, normalization, periodic bounds
and actual supplied/implicit grids pass. Pair custom gradients group Hessian and
support contractions; the row dot retains literal zero/nonfinite products and
omits absent tangent dependencies. Three standalone/separate and three composed/
alias numerical gradchecks per device qualify all dimensions.

Global4e-5 FP32 /5e-10 FP64 unchanged, with no tolerance exception or failed
operator numerical case. One copied mixed-product guard supplied a scalar-shaped
position tangent; corrected fixture rerun passes, with original failure retained
and audited out of the exact disjoint owner union. Fresh caches preceded new
translation units; earlier total-gradient libraries remain identical. Four
compiled libraries and sources archived. No core source, numerical-model default,
higher/general functional/vmap, shared row-chunk or solver-AD scope changed.

Three accepted IISPH dam-break A/B steps/context observe continuity dispatch and
agree in final states. Tiny loops stream progress and omit video. Wall seconds
Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |4.702/1.699 |59.67/81.21 |
| CPU32 |1.687/1.708 |59.93/83.11 |
| CUDA64 |23.372/.074 |8.04/6.38 |
| CUDA32 |.447/.080 |5.40/3.50 |

CPU stage overhead versus Warp is about36-39%, a measured limitation retained in
the evidence. Native stage time remains around the preceding all-native IISPH
checkpoints'81-85ms range; the isolated Warp continuity control is faster. Cold
CUDA controls and the tiny sample prevent throughput improvement claims.
Continue the authorized dependency queue.

## Active operator checkpoint — total gradient sum complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection wall gradient | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection total gradient sum | Complete | Frontend426484d.162 checks/context: CPU64 158+4 skips, CPU32 152+10; CUDA64 162, CUDA32 156+6. |
| Reverse and native JVP | Complete | Exactly kind-0 fluid samples plus globally indexed wallGradient[i+rowStart], unfiltered query rows and ignored operation direction qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall-gradient cases. Independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |56 routine /162 owner /162 exhaustive collected only;95 logical rows,9 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection density rate | **NEXT** | Close continuity with global velocity/wall fields, then pressure acceleration/diagonals, sampled gravity and artificial compressibility. |

Immutable evidence: `native-frontend-gradient-sum-ad-20261108-r1`.
All15 laws, six supports,15 ignored direction settings, arbitrary reference/query
kinds,45 admitted origin/near-origin/cutoff controls, separate/alias populations,
unused masses/densities, twelve individual input masks/directions, singular
supports/volumes, live duplicate fluid edges, sparse CSR widths/strides/
determinism/topology, oversized global volume/wall fields, owned global offsets,
row-range overflow guard, periodic bounds, normalization and actual supplied/
implicit grids pass. The field addition preserves zero/NaN/Inf primal values
without introducing absent tangent dependencies. A wall field aliased to query
positions and actual composition with the qualified wall-gradient operator pass
ordinary reverse and native classic JVP. Three standalone/separate and three
composed/alias numerical gradchecks per device qualify all dimensions.

Global4e-5 FP32 /5e-10 FP64 unchanged; no tolerance exception, failed numerical
case or build failure. Fresh caches preceded new translation units; earlier
wall-gradient libraries remain identical. Four compiled libraries and exact
disjoint receipts archived. No core source, numerical-model default, higher/
general functional/vmap, shared row-chunk or solver-AD scope changed.

Three accepted IISPH dam-break A/B steps/context observe total-gradient dispatch
and agree in final states. Tiny loops stream progress and omit video. Wall
seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |5.084/1.698 |77.91/84.67 |
| CPU32 |1.810/1.741 |86.15/84.15 |
| CUDA64 |23.558/.080 |6.85/5.30 |
| CUDA32 |.428/.090 |4.66/3.35 |

CPU64 shows about9% tiny-stage overhead; CPU32 is about2% lower. Cold control
compilation/initialization biases CUDA and wall-time comparisons; no throughput
improvement claim. Continue the authorized dependency queue.

## Active operator checkpoint — projection wall gradient complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through pressure forces and incompressible moments | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection wall-gradient sum | Complete | Frontend2195d45.154 checks/context: CPU64 150+4 skips, CPU32 144+10; CUDA64 154, CUDA32 148+6. |
| Reverse and native JVP | Complete | Exactly kind-1 reference samples, all query kinds, ignored operation direction/rowStart semantics, literal custom gradient products and global rest-volume fields qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, four CSR/grid captures/precision and three accepted IISPH A/B steps/context. |
| Matrix and selection | Complete |50 routine /154 owner /154 exhaustive collected only;95 logical rows,10 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection total gradient sum | **NEXT** | Close the fluid sum plus global wall-gradient field, then other projection operators and artificial compressibility. |

Immutable evidence: `native-frontend-wall-gradient-ad-20261108-r1`.
All15 laws, six supports,15 ignored operation-direction choices, arbitrary
nonwall kinds, all query kinds,45 kernel origin/near-origin/cutoff cases,
separate/alias populations, unused masses/densities, eleven individual input
masks/directions, singular support/volume fields, live duplicate wall edges,
sparse CSR widths/strides/determinism/topology, oversized global-volume tails,
owned query geometry, periodic bounds, calibrated normalization and actual
supplied/implicit grid traversal pass. Self/outside candidates remain admitted;
raw kernel-gradient wrappers implement their support gates. The pullback groups
one matrix-vector product and one support dot per raw gradient, preserving
reference rounding and singular categories. Global4e-5 FP32 /5e-10 FP64
unchanged; no numerical tolerance exception.

Initial CPU64/CUDA64 production controls omitted the declared rowStart extra and
failed before comparison. Corrected harness-only reruns pass; failed receipts
and exact disjoint final owner unions are archived. No operator numerical case
failed. Fresh caches preceded new translation units; earlier wall-moment
libraries remain identical. Four compiled libraries and source hashes archived.
No core source or numerical-model default changed. First-order ordinary reverse
and classic native JVP only; no higher/general functional/vmap, shared row-chunk
or solver-AD claim.

Production IISPH dam-break A/Bs observe actual wall-gradient dispatch through
three accepted steps and agree in final states. Tiny loops stream progress and
omit video. Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |1.791/1.706 |78.23/83.33 |
| CPU32 |1.730/1.703 |79.63/82.21 |
| CUDA64 |3.123/.103 |6.82/5.11 |
| CUDA32 |.405/.092 |4.56/3.11 |

CPU tiny-stage overhead is about3-7%. Cold control compilation/initialization
biases CUDA and wall-time comparisons; no throughput improvement claim.
Continue the authorized dependency queue.

## Active operator checkpoint — wall moment complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through pressure forces and alpha | Complete in inherited scope | Earlier evidence retained; alpha's explicit grid restriction remains. Core4be1b3c unchanged. |
| Wall position moment | Complete | Frontend773c58c.169 checks/context: CPU64 165+4 skips, CPU32 159+10; CUDA64 169, CUDA32 163+6. |
| Reverse and native JVP | Complete | Literal volume/density arithmetic, corrected kernel values, minimum-image displacement, cell-group reductions and true supplied/implicit grids qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, public Adami wall-pressure reverse/JVP, four CUDA captures/precision and three accepted bounded AC steps/context. |
| Matrix and selection | Complete |50 routine /169 owner /169 exhaustive collected only;95 logical rows,11 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection wall-gradient sum | **NEXT** | Close per-operator primal/scalar and weighted reverse/native JVP, then remaining projection operators and artificial compressibility. |

Immutable evidence: `native-frontend-wall-moment-ad-20261108-r1`.
All15 kernels, six supports,15 masks,45 kernel boundaries, separate/alias
populations, apparent and explicit volumes, optional CRK, thirteen single-input
masks/directions, zero/NaN mass/density/support, self/empty/outside candidates,
sparse CSR widths/strides/duplicates/determinism/topology, owned query values,
periodic bounds, calibrated normalization and supplied/implicit grids pass.
`(m/rho)*rho` remains literal; finite cancellation is not simplified across its
singular derivatives. Renormalization, gradA/gradB, grad-h and query volume remain
unused, matching Warp. The public Adami composition includes already-qualified
common core gathers, plus the new wall moment. No higher/general functional/vmap,
shared row-chunk or solver-AD claim. Global4e-5 FP32 /5e-10 FP64 unchanged, no
numerical tolerance exception. No numerical-model default or core source changed.

The first generated CPU/CUDA sources retained an obsolete fragment and failed to
compile. The prototype and logs are preserved; the corrected source was built
in fresh R2 caches before numerical qualification. Earlier alpha libraries remain
identical. Four compiled libraries and exact disjoint receipt unions are archived.
The obsolete inherited wall forward-only assertion now verifies a finite native
position gradient; alpha's explicit grid guard remains tested.

Three-step AC hydrostatic-column A/Bs use four fixed pseudo-iterations each,
observe production wall-moment dispatch and agree in final states. CUDA graphs
are enabled on GPU. This bounded consumer fixture makes no pseudo-time convergence
or numerical-model adoption claim. Progress is streamed; tiny A/Bs omit video.
Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |5.985/4.068 |970.62/1016.00 |
| CPU32 initial |4.371/4.134 |596.92/1031.09 |
| CPU32 performance-only repeat |4.218/4.057 |966.94/1008.89 |
| CUDA64 |.898/.150 |28.50/31.57 |
| CUDA32 |.856/.114 |19.24/18.58 |

The initial CPU32 control varied from294 to900ms across its final two steps;
its single tiny repeat is retained separately, without replacing the original
or adding duplicate owner IDs. CPU64/warm-repeat CPU32 show about4-5% overhead,
CUDA64 about11% overhead and CUDA32 about3% lower time. Cold starts, small sample
and CPU variability prevent throughput improvement claims. Continue the
authorized dependency queue.

## Active operator checkpoint — alpha moments complete in CSR scope, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting and pressure forces | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Incompressible alpha moment | Complete in inherited CSR/owned scope | Frontend9aa0661.149 owner checks/context: CPU64 147+2 skips, CPU32 141+8; CUDA64 149, CUDA32 143+6. |
| Reverse and native JVP | Complete in CSR scope | Two-pass reverse of the row-squared gradient sum; static reaction zero-adjoint replay preserved, discarded static tangent omitted. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, two CSR CUDA captures/precision, three accepted opt-in Band DFSPH A/B steps/context. |
| Matrix and selection | Complete |46 routine /149 owner /149 exhaustive collected only;95 logical rows,12 frontend missing AD rows, zero partial AD rows; core zero partial. Native alpha primal remains partial for its explicit grid restriction. |
| Incompressible wall moment | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then projection and artificial compressibility. |

Immutable evidence: `native-frontend-alpha-ad-20261108-r1`.
All15 laws, six supports,15 direction masks,45 kernel origin/near-origin/cutoff
interactions, separate/alias areas and masses, corrected and uncorrected gradients,
renormalization, static-fluid reaction predicates, zero/NaN masses/areas, empty/
excluded rows, individual inputs/directions, sparse CSR widths/strides/duplicates/
determinism/topology, owned corrected rows, periodic bounds and normalization pass.
Densities, correction volumes, grad-h and the legacy includeBoundaryReaction flag
remain unused, matching Warp. The static reaction arithmetic is still evaluated,
including its zero-adjoint nonfinite paths. Native ordinary JVP follows only the
selected map. Two scalar-output determinism fixtures initially used vector seeds;
correct seeds rerun successfully, with original failures retained. No numerical
failure or tolerance exception; global4e-5 FP32 /5e-10 FP64 unchanged.

Explicit native CSR/owned-row scope is retained. Warp's grid path squares each
cell's sum before accumulating; substituting a global square would change the
formula. Supplied compact grids and implicit search remain rejected. Native
primal stays partial in the inventory; reverse/JVP qualify the supported CSR
scope. No grid-policy expansion, shared row-chunk AD, higher/general functional/
vmap or solver-AD claim. No numerical-model default or core source changed.

The tiny production fixture selects the existing experimental Band DFSPH option
and observes actual alpha dispatch through three accepted steps. Final states
agree; this is dispatch/parity evidence, not model adoption. Progress is streamed,
video omitted. Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |4.314/1.778 |112.60/111.49 |
| CPU32 |3.757/1.774 |115.09/113.37 |
| CUDA64 |24.142/.105 |9.11/7.17 |
| CUDA32 |.469/.073 |6.91/4.35 |

Cold compilation/setup and first control steps bias wall/short-stage comparisons;
no throughput improvement claim. Fresh caches preceded each C++ revision;
the small row tape and pair trace are bounded independently of neighbor count.
Four compiled libraries, original prototype and exact disjoint receipt unions are
archived. GPU64 additionally passed18 inherited Cartesian primal checks, retained
raw and audited out of the149-case owner manifest to avoid repeating unchanged
wall coverage. Earlier surface-pressure libraries remain identical. Continue the
authorized dependency queue.

## Active operator checkpoint — surface-aware pressure complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting and per-side pressure | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Surface-aware pressure | Complete | Frontend76567f8.202 owner checks/context: CPU64 198+4 skips, CPU32 192+10; CUDA64 202, CUDA32 196+6. |
| Reverse and native JVP | Complete | All six pressure schemes, query-only Antuono gate, broadcast pressures, corrected/renormalized gradients, double row sum and final vector/density quotient qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, four CUDA captures/precision, two accepted delta-SPH A/Bs/context. |
| Matrix and selection | Complete |52 routine /202 owner /202 exhaustive collected only;95 logical rows,13 frontend missing AD rows, zero partial; core zero partial. |
| Incompressible alpha moments | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then wall moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-surface-pressure-ad-20261108-r1`.
All15 laws, six supports,15 directional predicates,45 kernel origin/near-origin/
cutoff interactions, optional volume/correction paths, aliases, query mask policy,
singular factors and final divisions, individual active inputs/directions, sparse
CSR widths/strides/duplicates/determinism/topology, supplied/implicit grids, owned
query corrections/fields, periodic bounds and calibrated normalization pass.
Inherited self and outside candidates remain admitted; gradient wrappers supply
their own support gates. Query-excluded rows still execute the final division.
Grad-h and query volume are unused, matching Warp. The final density pullback
contracts one vector dot divided by rho squared. Global4e-5 FP32 /5e-10 FP64
budgets remain unchanged, with no independent tolerance exceptions or failed
numerical receipts. Fresh caches preceded new translation units; earlier
per-side pressure libraries remain identical. Four compiled libraries archived.

Production delta-SPH pressure-gradient renormalization off/on A/Bs each take three
accepted steps and agree in final states. Tiny loops stream progress and omit video.
Last-two-step means in ms, Warp/native, renormalization off then on:

| Context | Off | On | Wall seconds off/on, Warp/native |
| --- | --- | --- | --- |
| CPU64 |408.32/412.84 |407.85/423.87 |8.045/2.734;2.676/2.750 |
| CPU32 |414.28/406.72 |406.98/418.34 |2.824/2.676;2.678/2.712 |
| CUDA64 |18.92/20.84 |18.69/20.34 |28.524/.181;.124/.147 |
| CUDA32 |10.51/10.86 |10.32/10.75 |2.654/.111;.102/.106 |

CUDA tiny-stage overhead is roughly8-10% FP64 and3-4% FP32. CPU comparisons
range from about2% faster to4% slower. Cold compilation dominates first-control
wall costs; no throughput improvement claim. Ordinary first-order reverse and
classic native JVP only; no higher/general functional/vmap, shared row-chunk or
solver-AD claim. No numerical-model default or core source changed. Continue the
authorized dependency queue.

## Active operator checkpoint — per-side pressure complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Per-side pressure / conjugate work | Complete | Frontend1baccad.174 owner checks/context: CPU64 170+4 skips, CPU32 164+10; CUDA64 174, CUDA32 168+6. |
| Reverse and native JVP | Complete | Six actual FP64 reverse/forward gradchecks/device; independent Wendland equations, scalar/weighted products, sixteen single-input masks/directions and conservation pass. |
| Warp work-factor repair | Complete | Original reverse lost the query pressure/density/Omega work-factor gradient. Isolated seeds and finite differences prove the defect. Multiply separately returned factor and reduction in the caller; primal arithmetic unchanged. |
| Consumers and capture | Complete | Omega off/on production Monaghan Sod, three accepted steps each/context, final states agree. Four CUDA primal/reverse/JVP captures/precision. |
| Matrix and selection | Complete |49 routine /174 owner /174 exhaustive collected only;95 logical rows,14 frontend missing AD rows, zero partial; core zero partial. |
| Surface-aware pressure | **NEXT** | Close all six pressure schemes and corrected gradients, then incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-per-side-pressure-ad-20261108-r1`.
All15 kernels, six support wrappers,15 direction masks, separate/alias populations,
singular factors, skipped/empty/self rows, periodic bounds, calibrated normalization,
CSR widths/strides/duplicates/determinism/topology, supplied/implicit grids and global
owned-row self identity qualify. Native work reduces the unscaled dot products before
multiplying the once-evaluated query factor. Global4e-5 FP32 /5e-10 FP64 budgets remain
unchanged. First-order products only; no general functional/vmap, higher, shared
row-chunk or solver-AD claim. No numerical-model default changed.

Original18 reverse mismatches and the isolated0/1/3/10-neighbor acceleration/work
finite-difference probe are retained. The initial CPU stage fixture selected Owen
support, whose unrelated LUT requests CUDA in a CPU-only build; its failed receipt is
retained. The final fixture explicitly selects the existing Monaghan support option.
Tiny A/Bs stream progress and omit video. Four compiled libraries and source hashes
are archived; earlier implicit-pair libraries remain identical.

Last-two-step means in ms, Warp/native, Omega off then on:

| Context | Omega off | Omega on | Wall seconds off/on, Warp/native |
| --- | --- | --- | --- |
| CPU64 |95.99/106.96 |116.92/122.37 |.428/.386; .406/.426 |
| CPU32 |94.98/108.44 |109.96/120.88 |.443/.393; .389/.423 |
| CUDA64 |10.82/6.28 |5.92/5.65 |24.902/.089; .029/.033 |
| CUDA32 |9.24/4.19 |4.72/4.20 |1.082/.078; .025/.023 |

CPU stage overhead is roughly5-14% in this tiny fixture. CUDA first-control wall
costs include cold compilation. No throughput improvement claim. Continue the
authorized dependency queue.

## Active operator checkpoint — implicit pair scope audit complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through velocity/raw/sampling shift | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Manual implicit edge values | Complete in inherited scope | Frontendfb158e3;75 bounded checks/context. CPU73+2 capture skips/CUDA75 in both precisions. |
| Public AD scope | Corrected | Warp allocates detached Torch outputs with no bridge. Native reverse/forward guards remain explicit. AD cells now unsupported for both backends, not newly implemented. |
| Primal fix and consumers | Complete | Raw Quartic/Quintic origin Hessian cancellation now matches Warp.15 laws, origin/near-origin/cutoff, actual manual Hessian matvec, strided/duplicate/empty arrays and two primal captures/precision pass. |
| Matrix and selection | Complete |75 routine /75 owner /75 exhaustive collected only;95 logical rows,15 frontend missing AD rows, zero partial; core zero partial. This drop is a scope correction. |
| Per-side pressure force / conjugate work | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then surface-aware pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-implicit-pair-scope-20261108-r1`.
The public helper's K/J/H are manually evaluated derivative tensors, not a
registered derivative of its returned Torch values. Four geometry/support/bound
roles verify detached Warp outputs and explicit native guards for reverse and
classic forward mode. No new AD, gradcheck or solver-AD claim is made.

The primal correction uses the already-qualified raw spline/custom
kernel-gradient Hessian primitive, preserving inherited epsilon regularization
and cancellation rather than substituting a smooth-origin jet. Initial two
origin failures are retained. The actual production matvec excludes self pairs
and agrees with the qualified core operator in2D/3D. No numerical model default,
simulation or throughput claim changed. Fresh caches and affected-object
invalidation preceded C++ edits; earlier sampled-shift libraries remain identical.
Continue the authorized dependency queue.

## Active operator checkpoint — sampling delta shift complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through characteristic velocity and raw shift | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Sampling delta shift | Complete | Frontendca6d851. FP64 CPU172+6 skips/GPU176+2; FP32 routine CPU162+10 skips/GPU164+8. |
| Reverse and native JVP | Complete | Spacing-derived W0, FP32 scalar ABI, volume/renormalization and unused reverse replay qualify. Six actual gradchecks/device; four CUDA captures/precision. |
| Consumers | Complete | Public single-iteration Michel reverse/JVP and three accepted production finalizations/context pass. No solver AD claim. |
| Matrix and selection | Complete |172 routine /178 owner /178 exhaustive collected only;95 logical rows,16 frontend missing AD rows, zero partial; core zero partial. |
| Implicit-shifting pair terms | **NEXT** | Audit the inherited public AD scope first: its hand-launched Warp path allocates detached edge outputs. Then continue pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-sample-shift-ad-20261108-r1`.
The native primal avoids a new tensor c_max readback. Both actual weight choices
retain the unused apparent-volume/density/controller reverse expressions.
Sampling directly evaluates W0's shape outside support, including Poly6.
CPU cohesion explicitly materializes a multiply before subtracting; the
near-zero spacing denominator exposed an otherwise-amplified FMA difference.
The private tape groups the reference custom gradient's matrix-vector and
support-dot pullbacks. A shared-template pragma and alias-buffer experiment
were discarded; a templated method resolves the CUDA nested-lambda failure.

Ordinary sampling fixtures use particle volumes of order1/N; masses inherited
from a force fixture put W0 at its pole. Original high-gain and failed numerical
fixtures are preserved. CPU FP32 shared3D position reductions and two pinned
high-gain controls use an independent90-digit equation and counted unsigned-path
absolute bounds. All other components retain4e-5 FP32 /5e-10 FP64. No global
tolerance relaxation or hidden failure deletion. Exact disjoint qualification
unions, source variants and four compiled libraries are archived.

Three-step wall seconds (Warp/native): CPU64 5.832/2.667, CPU32 2.706/2.730,
CUDA64 23.571/.136 and CUDA32 .517/.082. Last-two-step means in ms:
CPU64 384.14/388.94, CPU32 411.25/391.14, CUDA64 16.86/20.01 and CUDA32 10.37/10.94.
The tiny CUDA sample shows roughly19% FP64 and5% FP32 overhead; cold starts,
CPU variability and diagnostic dispatch observation remain in raw evidence.
No throughput improvement claim. Tiny A/Bs stream progress and omit video.

Native classic JVP extends inherited first-order Warp reverse. No general
functional/vmap, higher-product or shared row-chunk AD claim. Continue the
user-authorized queue until a real blocker.

## Active operator checkpoint — raw delta shift complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Michel characteristic velocity | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Raw delta shift | Complete | Frontendb3fffbe. FP64 CPU142+4 CUDA skips/GPU146; FP32 routine CPU130+10 skips/GPU134+6 FP64 skips. |
| Reverse and native JVP | Complete | All15 kernel laws, six supports,15 directions and singular boundary/tensile arithmetic preserve inherited behavior. Six actual gradchecks/device; four CUDA captures/precision. Public surface restriction/lambda gate/cap composition passes. |
| Build provenance | Complete | Fresh caches; corrected registration-name mismatch before numerical execution. Source-hash-identical completed CUDA object reused, binding rebuilt. Earlier qualified libraries unchanged. |
| Matrix and selection | Complete |140 routine /146 owner /146 exhaustive collected only;95 logical rows,17 frontend missing AD rows, zero partial; core zero partial. |
| Sampling delta shift | **NEXT** | Port its spacing-derived W0, volume weighting, renormalization and unused reverse arithmetic before implicit pair terms, pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-raw-shift-ad-20261108-r1`.
The initial33 binding failures did not execute numerical products; all originals
remain retained. Final qualifications use exact disjoint unions, unchanged
FP32/FP64 tolerance budgets and no unrelated core sweep. Kernel values retain
their taped clamp/quotient path; gradients retain their custom regularized
Hessian. Separate corrected-value and corrected-gradient evaluations are kept.

No production computeDeltaShiftRawWarp consumer was found beyond exports/tests.
This checkpoint claims operator and public restriction/cap composition evidence,
not a simulation badge, solver AD or throughput improvement. Native classic JVP
extends first-order Warp reverse; no functional/vmap, higher-product or shared
row-chunk AD claim. Continue the authorized queue until a real blocker.

## Active operator checkpoint — characteristic velocity complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface guards | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Michel characteristic velocity | Complete | Frontendfcb0547. FP64 CPU78+4 CUDA skips/GPU82; FP32 routine CPU73+7 skips/GPU77+3 FP64 skips. |
| Reverse and native JVP | Complete | Strict first positive winner; admitted loser zero-adjoint replay and saved quotient preserve singular categories. Three actual gradchecks/device; four CUDA captures/precision. Owned rows, grids, frozen omissions and public Michel velocity composition qualify. |
| Accepted stages | Complete | Three Michel-shifting dam-break finalizations/context, nonzero U_char and strict physical-state parity. Full shifting/solver AD remains outside this checkpoint. |
| Matrix and selection | Complete |80 routine /82 owner /82 exhaustive collected only;95 logical rows,18 frontend missing AD rows, zero partial; core zero partial. |
| Raw delta shift | **NEXT** | Port primal/scalar and weighted reverse/native JVP before sampling and implicit pair terms, then pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-shifting-velocity-ad-20261108-r1`.
Fresh caches preceded isolated C++ additions; shared headers and earlier library
hashes remain unchanged. Six calibration fixtures initially omitted required n_h;
corrected results replace only those failed IDs in the exact disjoint union.
All originals and stage timing variants remain retained. No tolerance relaxation.

Final A/B wall seconds (Warp/native): CPU64 2.868/2.672, CPU32 2.793/.302,
CUDA64 3.399/.250 and CUDA32 3.076/.113. Last-two-step means in ms:
CPU64 410.10/397.32, CPU32 121.89/29.42, CUDA64 18.56/18.46 and CUDA32 11.15/10.31.
Cold setup and substantial CPU variability (earlier native FP32 ~395ms) prevent
a throughput improvement claim. Tiny three-step A/Bs stream progress and omit
video; diagnostic dispatch observations are included in timing.

First-order Warp reverse is inherited; native classic JVP is an extension. No
functional/vmap, higher-product or shared row-chunk AD claim. The user authorized
continuing until a real blocker; continue raw shifting.

## Active operator checkpoint — surface normalization guards complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through cone/raw Maronne counts | Complete | Earlier numerical evidence retained; core4be1b3c unchanged. |
| Surface host normalization guards | Complete | Frontend2c91c87; all six hosts reject zero/NaN/Inf coefficients as Warp.30 focused cases pass per CPU/CUDA FP32/FP64 context. Valid primal, scalar/weighted reverse and native JVP remain equivalent. |
| Build and matrix | Complete | Python-only correction; all qualified C++ libraries byte-identical.95 logical rows;19 frontend missing AD rows, zero partial; core zero partial. |
| Shifting characteristic velocity | **NEXT** | Port the strict selected winner, inherited zero-adjoint search replay and native JVP before raw/sample shifting, then pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-surface-normalization-guards-20261108-r1`.
Real singular viscosity calibration rejects at the host; valid injected1.37
controls preserve existing numerical behavior. No new gradcheck, capture,
simulation, higher-order or functional claim. Prior owner qualification remains
authoritative. The user authorized continuing until a real blocker.

## Active operator checkpoint — cone/raw Maronne counts complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface dilation and maximum follow-up | Complete | Earlier evidence retained; core remains4be1b3c. |
| Cone and raw Maronne count primal / reverse / JVP | Complete | Frontend9ef089f. FP64 CPU189+4 CUDA skips/GPU193; FP32 routine CPU143+6 skips/GPU147+2 FP64 skips. |
| Discrete and inherited singular contracts | Complete | Finite VJP and selected JVP are zero; Warp unused direction, kernel and apparent-volume replay retains NaN categories. Frozen branch candidates, real/zero-winding bounds, optional corrections, aliases and global owned identity qualify. |
| Validation and consumers | Complete | Two actual gradchecks/device, four CUDA capture patterns/precision, normalized-cover/cone composition and three accepted raw-Maronne dam-break steps per device/precision. Public Maronne boolean threshold remains nondifferentiable. |
| Matrix and footprint | Complete |149 routine /193 owner /193 exhaustive collected only;193/149 exact unique qualification unions.95 logical rows;19 frontend AD gaps missing, zero partial; core zero partial. |
| Surface calibration guards, then shifting | **NEXT** | Check older surface adapters against shared finite-positive normalization validation, then resume shifting, pressure, incompressible moments, projection and artificial compressibility. |

Evidence: `native-frontend-surface-counts-ad-20261108-r1`. No model default,
three-dimensional tangent formula, derivative budget or higher-order scope changed.
Native classic JVP is the zero selected map, including nonfinite directions; Warp
has no registration. Raw count reverse retains the reference's zero-adjoint
singular arithmetic. Unsupported viscosity lattice calibration produces a zero
coefficient and is rejected by both public hosts. A separate injected valid
constant exercises its unused normalized-kernel replay; actual viscosity lattice
calibration is not claimed. Actual Wendland calibration passes.

Fresh caches preceded C++ edits. Dependency-only preprocessing and hashes prove
seven dependency-empty but already-qualified CUDA objects do not include the
changed surface header; fresh r2 caches reuse them. An overly broad r1 prebuild
was stopped only in its owned subtree. All diagnostics, source variants, failed
fixtures and hash-traced passing subsets are retained without duplicate IDs.

Dispatch-observed warm CPU steps measured340.56ms native versus324.41ms Warp in
FP64, and360.51ms versus327.67ms in FP32 (roughly5-10% overhead in this tiny sample).
CUDA measured13.85ms versus15.01ms and9.18ms versus10.10ms respectively. Cold first
steps and setup remain in the raw receipts. Tiny three-step A/Bs omit video and
stream progress; no throughput improvement or simulation AD claim.

**19 grouped frontend AD gaps remain:19 missing, zero partial; core zero partial.**
The user authorized continuing until a real blocker; continue the queued work.

## Active operator checkpoint — maximum-support follow-up complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface dilation | Complete | Existing operator-specific owner, capture and accepted-stage evidence retained. |
| Shared and manual maximum supports | Complete | Frontend1f29268, core4be1b3c. Warp NaN-aware values, CPU/CUDA signed-zero behavior and taped maximum routing retained; explicit >= direction selection remains distinct. |
| Frontend qualification | Complete |100 cases in every tier. FP64 CPU98+2 CUDA skips/GPU100; FP32 CPU96+4 skips/GPU98+2 FP64 skips.15 affected entrypoints,21 Sum/dilation controls, two actual gradchecks/device and two capture branch switches. |
| Core qualification | Complete |69 bounded cases/context. FP64 CPU/CUDA69; FP32 CPU/CUDA67+2 FP64 skips. Eleven affected owners, two actual gradchecks/device and12 explicit product reverse comparisons. |
| Cache provenance | Complete | Copied Ninja entries with zero header dependencies left old CUDA objects. Failed r1 evidence retained; fresh r2 caches forced26 old target objects to rebuild. Earlier16 dilation libraries unchanged. No source/tolerance change used to repair cache failures. |
| Cone and raw Maronne counts | **NEXT** | Qualify primal, inherited reverse replay and native zero JVP. Public Maronne boolean threshold remains nondifferentiable, then proceed to shifting. |

Immutable evidence: `native-maximum-support-ad-20261108-r1`. Four actual FP64
reverse/forward gradchecks/device across the two repositories. Public Warp explicit
wrappers reject PartialSymmetric; supported Gather compositions independently
reconstruct its maximum value and explicit direction selector for density,
interpolation, gradient and Laplacian product reverses. Polynomial directions
include its independent query-support basis normalization. Numeric comparison
budgets remain FP32 4e-5 / FP64 5e-10. No broader higher-order, solver AD or new
performance claim. Existing accepted-stage evidence covers unchanged regular
states; no additional solver trajectory run for this branch follow-up.

**21 grouped frontend AD gaps remain:21 missing, zero partial; core zero partial.**
Continue cone/Maronne, shifting, pressure, incompressible moments, projection and
artificial compressibility. The user authorized continuing until a real blocker.

## Active operator checkpoint — surface dilation complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Barecasco, periodic and Sum-volume follow-ups | Complete | Earlier operator-specific evidence retained; core remainsff72d93. |
| Surface mask dilation / repeated public sum | Complete | Implementation25e5ac1. FP64 CPU111+6 CUDA skips/GPU117; FP32 routine CPU91+8 skips/GPU94+5 FP64 skips. Nine actual FP64 reverse/forward gradchecks/device; six FP64 capture patterns. |
| Frozen geometry / execution | Complete | All15 kernels, six supports,15 directions, ignored/paired corrections, selected field JVP, singular reverse replay, per-cell groups, fixed/implicit grid omissions, sparse mixed widths, deterministic transpose and direct owned rows qualify. |
| Shared maximum-support correction | Complete for Sum/dilation | Warp NaN-aware maximum, backend signed-zero values and reverse tie routing are retained.21 directed cases/device/precision exercise both consumers; prior regular branches are unchanged. |
| Accepted expanded-mask consumer | Complete | Three accepted Sun-delta dam-break steps with two expansion passes per detection on both devices/precisions; nontrivial dispatch at every accepted RHS. Tiny A/B fixtures omit video. |
| Existing maximum-support callers | **NEXT audit** | Check other separately implemented maxima against the verified Warp contract, then close cone/Maronne counts before shifting. |

Evidence `native-frontend-surface-dilate-ad-20261108-r1`. Selection **99 routine /
117 owner /123 exhaustive collected only**. Each final unique union combines the
unchanged r2 regular campaign and21 distinct r3 maximum controls, exactly matching
the filtered manifests with no repeated IDs. Both source variants, library hashes,
wrappers, installed reference hash and failed probes are retained. No broad core or
completed Sum campaign was repeated. Fresh caches preceded C++ edits; no mapped
library was replaced.

Dilation is the linear sum of mask values over W_CRK>0, including self. The public
wrapper repeats that map without thresholding. Reverse preserves zero-adjoint
kernel and unused-volume replay; native classic forward differentiates only the
selected field sum. Shared literal helper extraction is also checked through Sum
at singular inputs. Maximum support keeps a lone non-NaN operand and preserves
Warp CPU/GPU signed-zero behavior; reverse ties/both-NaN route to reference.
Native reverse is detached first order. JVP reverse/nested forward, generic
functional/vmap, shared row-chunk AD/capture and simulation AD remain unclaimed.

Timing diagnostics include dispatch observation. Last two CPU steps measured about
362ms native versus341-343ms Warp, roughly6% overhead in this tiny sample. CUDA64
measured19.66ms versus20.52ms. Cold setup and the initial zero diagnostic row are
separated in the retained canonical timing summary; two-step observations support
no performance-improvement claim. No optimization or tolerance relaxation.

**21 grouped frontend AD gaps remain:21 missing, zero partial; core zero partial.**
Continue the maximum-support audit, then cone/Maronne, shifting, pressure,
incompressible moments, projection and artificial compressibility.

## Active operator checkpoint — shared sum-volume replay complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Barecasco and periodic branch correction | Complete | Prior operator-specific evidence retained; core remainsff72d93. |
| Sum unused apparent-volume reverse | Complete | Implementation38a53ce. FP64 CPU29+1 CUDA skip/GPU30; FP32 CPU27+3 skips/GPU28+2 FP64 skips. Two actual FP64 derivative checks/device and singular primal/reverse CUDA capture pass. |
| Surface dilation | **NEXT / active** | Use the qualified zero-adjoint volume replay with frozen kernel admission, mask transpose/JVP and supplied cell candidate pools. Then cone/Maronne counts. |

Evidence `native-frontend-sum-volume-replay-20261108-r1`. Selection **24 routine /
30 owner /30 exhaustive collected only**. Each numerical selection matches its
owner manifest exactly with no repeated IDs. The30 cases include the new directed
replay owner and directly affected existing alias, tangent-reverse and eight
unread-state controls; broad completed campaigns were not repeated.

Warp computes unused apparentVolume=mj/rhoj before the discrete kernel gate. With
no explicit volume, its zero-adjoint division replay can poison physical mass or
density bars at zero density,0/0, NaN/Inf mass or NaN density. Native now preserves
that replay through reference-owned CSC rows, including duplicates and aliases.
Either explicit volume side omits the division; excluded/empty pairs never execute
it. The selected native forward remains the admitted field-direction sum. Primal
gates, ordinary finite derivatives, tolerances and existing higher-order scope
are unchanged. Fresh r1 CPU/GPU caches were isolated before C++ edits. Earlier
kernel/field/capture and accepted color-field evidence remain authoritative.

**22 grouped frontend AD gaps remain:22 missing, zero partial; core zero partial.**
Continue the grid-aware dilation adapter, then cone/Maronne, shifting and pressure.

## Active operator — surface dilation, 8 November 2026

Close the repeated linear neighbor-mask sum: frozen W_CRK admission, mask
transpose/JVP, unused scalar-kernel and apparent-volume reverse replay, supplied
cell pools/groups and lifecycle/capture contracts. Before reusing sum helpers,
audit whether Warp retains unused mass/density division adjoints when no explicit
reference volumes are supplied; the directed probe confirms missing native mass/density NaN adjoints for zero reference density or NaN mass without explicit volumes. Repair and qualify this shared replay before the dilation adapter. Keep this narrow
follow-up with dilation rather than repeating completed owner campaigns. Fresh
r1 CPU/GPU caches are isolated before C++ edits. The completed checkpoint follows.

## Active operator checkpoint — Barecasco normal and periodic correction complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through nearest-surface inheritance | Complete | Earlier operator-specific evidence retained. |
| Two-pass Barecasco normal / count | Complete | Implementation7a4aab1. FP64 CPU155+6 CUDA skips/GPU161; FP32 routine CPU91+10 skips/GPU94+7 skips. Nine native reverse/forward gradchecks plus two repaired Warp reverse gradchecks/device; six captures. |
| Reference identity-self repair | Complete | Finite identity self-direction adjoints are exactly zero in Warp/native. Original Warp3D reverse failed its own gradcheck; repaired result agrees with JVP/finite differences.96 frozen original primal comparisons are bitwise. |
| Shared periodic branch correction | Complete | Frontend49d1e6f / coreff72d93. Skip absent zero-winding bounds dependencies in22 frontend and five core headers.85 focused frontend and nine core checks pass on each device/precision; true multiple-wrap controls retained. |
| Accepted Barecasco consumer | Complete | Three accepted Sun-delta dam-break steps on both devices/precisions observe normal/count dispatch at every RHS evaluation. Tiny A/B fixtures omit video; no simulation AD claim. |
| Surface mask dilation | **NEXT** | Close the linear repeated neighbor-mask sum, frozen kernel/CRK gate, mask transpose/JVP and singular zero-adjoint replay; then cone/Maronne counts. |

Barecasco evidence: `native-frontend-barecasco-normal-ad-20261107-r1`.
Selection **101 routine /161 owner /173 exhaustive collected only**; final unique
unions exactly match their manifests. GPU64 uses159 passing owner cases plus two
distinct repaired-Warp checks, with the original failing receipt retained. Warp
CUDA atomic repeatability uses the existing5e-10 FP64 parity budget; numerical
Jacobian criteria and global tolerances are unchanged.

Barecasco preserves per-cell first-pass reduction, all15 kernel laws, six support
policies, corrected/uncorrected and renormalized/raw products, inclusive kernel
gates, clamped acos and PartialSymmetric maximum support. Reverse replays both
unused corrected-gradient passes, so their NaNs can affect geometry/corrections.
Native classic forward differentiates selected directions/normalization and gives
the discrete count tangent zero. Native reverse is detached first order; general
higher/functional, shared chunk AD/capture and simulation AD remain unclaimed.

Follow-up evidence: `native-periodic-branch-ad-20261108-r1`. An unwrapped minimum-
image branch reads no box bounds in Warp. Zero times a NaN cotangent or bound
direction must not manufacture that dependency. Directed failures were retained;
all28 frontend entrypoints and three shared core callers now pass bounded reverse,
classic-forward and multiple-wrap controls in FP32/FP64 on CPU/CUDA. Earlier owner
campaigns remain authoritative for unchanged operator arithmetic. Fresh isolated
r2 caches were created before the complete correction; no mapped library was
replaced. CPU tests use the CPU-only cache. Core layout checks and matrix checks pass.

**22 grouped frontend AD gaps remain:22 missing, zero partial; core zero partial.**
Continue dilation, cone/Maronne, shifting, pressure, incompressible moments,
projection and artificial compressibility in that dependency order.

## Active operator checkpoint — nearest-surface inheritance complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH, selector and surface raw cover | Complete | Prior evidence retained; core remains062b009. |
| Nearest-surface normal / distance | Complete | Frontend5c6b898. FP64 CPU132+6 CUDA skips/GPU138; FP32 routine plus two directed composition controls CPU76+9 skips/GPU79+6 skips. Nine gradchecks/device and six captures pass. |
| Winners / masks / execution | Complete | First ties, surface override, finite sentinel, self/support/kind gates, NaN zero-adjoint search replay, aliases/defaults, sparse strides, fixed/implicit grids and omissions, direct global rows and lifecycle guards qualify. |
| Michel consumer / accepted finalization | Complete | Decay/projection composition and three accepted Michel-shifting dam-break finalizations pass on both devices/precisions; every finalization dispatches and actual neighboring-surface inheritance is required. |
| Two-pass Barecasco normal | **NEXT** | Close normalized first-pass products and classify the count output before the remaining discrete detector/coverage/dilation contracts. |

Evidence `native-frontend-surface-nearest-ad-20261107-r1`. Selection **83 routine /
138 owner /144 exhaustive collected only**. FP64 unique unions match owner
exactly. FP32 ran the routine plus two distinct dim2 composition controls/device
(one comparison and one FP64-only gradcheck skip),85 unique cases/device with no
repeated IDs. These extras are explicitly listed in the archive. CPU AD uses the
isolated CPU-only r2 cache; accepted CPU finalizations use GPU-enabled r2 for LUTs.

Reverse matches Warp's zero-adjoint replay of eligible argmin candidates: even a
NaN losing candidate can contaminate geometry. Native classic forward differentiates
the frozen winning distance and gathered/own/fallback normal instead. Own surface
normals precede kind filtering; strict first minimum below1e30 wins; no neighbor
returns the finite1e30 sentinel and query normal. All ordinary tolerances are
unchanged. Nine actual numerical checks/device include decay/projection composition.

The accepted simulation uses ColorField detection with LambdaGrad normals, which
supply the lambda required by Michel projection. The observer wraps accepted-step
finalization, where shifting actually executes, and verifies genuine neighboring
surface inheritance. Earlier invalid normal-source and RHS-only observer fixtures
are retained raw. Tiny A/B fixtures omit video. Shared chunk AD/capture, general
higher/functional and simulation AD remain unclaimed.

**23 grouped frontend AD gaps remain:23 missing, zero partial; core zero partial.**
Continue two-pass Barecasco normals, then remaining surface decisions and dilation.

## Active operator checkpoint — surface cover complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH and pseudoinverse selector | Complete | Prior evidence retained; core remains062b009. |
| Barecasco raw geometric cover | Complete | Frontend28c4d30. FP64 CPU131+6 CUDA skips/GPU137; FP32 routine CPU74+8 skips/GPU77+5 FP64 skips. Nine actual gradchecks/device and six captures pass. |
| Geometry / execution / normal composition | Complete | Inclusive support/kind/self gates, unused corrections/calibration, grouped reverse rounding, stable forward floor, aliases, sparse strides, supplied/implicit grid omissions, direct global rows, lifecycle guards and normalized/zero-cover reverse qualify. |
| Accepted analytic-wall consumer | Complete | Three actual delta-SPH dam-break steps pass on CPU/CUDA in both precisions; every accepted step observes cover dispatch. |
| Nearest-surface inherited normal and distance | **NEXT** | Close strict first-winner distance/gather products, masks/sentinels and fixed grids. Then two-pass Barecasco normals and discrete detector/dilation classification. |

Evidence `native-frontend-surface-cover-ad-20261107-r1`. Selection **82 routine /
137 owner /143 exhaustive collected only**. Final per-device/precision unions
match filtered manifests exactly without repeats. CPU AD uses the isolated r3
CPU cache; CPU stages use GPU-enabled r3 for initialization LUTs. Both library
sets, reference sources, failures and runtime wrappers are retained.

Native reverse retains Warp vector/scalar division ordering and CPU product
rounding, including tiny radial cancellation and its amplification at a zero-cover
normalization floor. Native classic forward uses the stable selected normalization
Jacobian, avoiding FP32 underflow from squaring the1e-30 floor. At pathological
radial tiny-distance seeds it is checked against an independent projection/floor
oracle, rather than the floating reverse transpose; Warp has no registered JVP.
Independent reverse equations qualify2D/3D, while1D sign-map reverse keeps inherited
floating residuals. Strict native/Warp comparisons keep ordinary tolerances.

All kernel-law tests use an explicit finite ignored normalization because four
reference host calibration evaluators cannot call their Warp laws; a real Wendland
calibration check also passes. Full normalized composition, fixed-grid candidate
omissions, 1/2/4-owned-row primal and actual analytic-wall stages pass. Tiny A/B
fixtures omit video. Shared chunk AD/capture, general higher/functional and
simulation AD remain unclaimed.

**24 grouped frontend AD gaps remain:24 missing, zero partial; core zero partial.**
Other surface operators retain their existing states until individually qualified.

## Active operator checkpoint — pseudoinverse selector complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH neighbor passes | Complete | Prior operator evidence retained. |
| Shared pseudoinverse tensor selector | Complete | Core062b009, frontendcda8301: native tensor primals follow OPERATORS; inline helpers follow BACKEND. Hybrid M/V and native-only matrix/values keywords retained. |
| Primal / reverse / JVP / higher | Complete | FP64 native CPU19/GPU21; FP32 routine CPU12+3 skips/GPU14+3 skips. Four actual reverse/forward gradchecks and gradgradchecks/device retain the shared Torch rule. No compiled AD claim. |
| Compatibility / execution / accepted stages | Complete | Warp routine15/17 plus distinct keyword case/device; native-only three controls/device. Current-stream/capture and no-host-sync pass. Three corrected PESPH steps pass on CPU/CUDA in both precisions with observed compiled dispatch. |
| Surface measures / normals | **NEXT** | Qualify differentiable measures and normals; classify discrete detection, coverage and dilation before surface-aware consumers. |

Evidence `native-frontend-pinv-dispatch-20261107-r1` pins both repositories,
source/library hashes, isolated wrappers, exact filtered manifests and all raw
failures. Owner/exhaustive manifests coincide (CPU19/GPU21); all cases ran under
owner, with no separate exhaustive repeat. Warp/native-only control contexts are
reported separately. Frontend accepted-stage checks use MonotoneLimited corrected
reconstruction and require compiled inverse calls in every accepted step. They
qualify primal dispatch only; tiny A/B fixtures omit video.

Tensor dtype follows native float32/64 input; Warp primal retains process dtype.
Active reverse/JVP and supported higher derivatives retain the shared Torch
selected-spectral rule, including nonzero discarded eigenvalues. This selector
repair changes execution wiring, not matrix AD capability states. No tolerances
were changed. Superseded fixtures and stage invocations with an ignored precision
environment variable are retained; final stage receipts use warpSPHCore_PRECISION.

**25 grouped frontend AD gaps remain:25 missing, zero partial; core zero partial.**
Continue surfaces, shifting, pressure, incompressible moments, projection and AC.

## Active operator checkpoint — PESPH force/work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through PESPH pressure sums | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| PESPH conservative force / thermal work | Complete | FP64 CPU187+6 CUDA skips/GPU193; FP32 routine CPU46+8 skips/GPU49+5 FP64 skips. Nine actual gradchecks/device and six captures pass. |
| Geometry / coefficients / conservation | Complete | Reference custom Hessian/support products, grouped vector pullbacks, scalar quotient trace, kernel boundaries, singular/zero replay, conservation derivatives and exact bulk-frame invariance qualify. |
| Grids / closure / trajectories | Complete | Supplied/implicit candidate pools, both authoritative pressure closures, global self IDs, 1/2/4-owned-row primal and three accepted entropy Sod steps pass. Two affected sum controls/device pass. |
| PESPH shared pseudoinverse selector | **NEXT** | The frontend re-exports core linalg; core linalg/pinv.py still selects using BACKEND only. Route the existing qualified native dense API under OPERATORS=native before surfaces. |

Implementation **bf99fd4**, evidence `native-frontend-pesph-force-ad-20261107-r1`.
Selection **54 routine /193 owner /193 exhaustive-manifest** cases. Owner and
exhaustive manifests coincide for these bounded axes: all193 ran under owner;
no separate exhaustive run or additional coverage is claimed. Final per-device
unions exactly match manifests without repeats. CPU AD uses the isolated CPU-only
r3 cache; accepted CPU stages use GPU-enabled r3 for initialization LUTs. Both
library sets, reference shape provenance and sources are hashed.

Vector reverse preserves reference dot/matrix-vector ordering; a small private
coefficient trace preserves saved-quotient division. Primal gradients and custom
products retain reference near-origin spline residuals and rounded support terms.
All75 boundary pairs pass, including coincident/near-origin singular replay.
Ordinary tolerances remain unchanged, with no exceptions. Earlier build, fixture
and rounding failures are retained as raw evidence.

Both pressure-energy and pressure-entropy closures, adaptive and nonadaptive,
include the qualified pressure-sum pass. Conservation derivatives, exact boosts,
fixed-grid omissions and three actual accepted Sod steps pass. The tiny numerical
A/B fixtures omit video. Eager owned rows qualify primal only; shared chunk
AD/capture, general higher/functional and simulation AD remain unclaimed. The
private legacy pesph_rows entry remains a primal interface.

**25 grouped frontend rows still have incomplete native AD:25 missing, zero
partial.** Both PESPH neighbor passes are closed in qualified first-order scope.
The older shared pseudoinverse-dispatch queue item remains real: reconstruction
imports frontend linalg, which re-exports core linalg/pinv.py, and that module
currently ignores OPERATORS=native when BACKEND=warp. Close this selector next,
retaining its existing Torch AD/higher contract, then continue surfaces.

## Active operator checkpoint — PESPH pressure sums complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through Godunov/Inutsuka | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| PESPH pressure sums | Complete | FP64 CPU159+6 CUDA skips/GPU165; FP32 routine CPU37+8 skips/GPU40+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Support derivatives / scalar arithmetic | Complete | All five outputs, kernel laws/boundaries, signed/singular replay and symmetric-wrapper overflow qualify. Private quotient and accumulator ordering reproduce the near-origin viscosity bar with unchanged tolerances. |
| Closure / grids / trajectories | Complete | Both authoritative weight/pressure variants, fixed/implicit candidate pools, 1/2/4-owned-row primal and three accepted pressure-entropy Sod steps pass. |
| PESPH conservative force / thermal work | **NEXT** | Close reverse/JVP and audit supplied-grid ownership; pressure-sum evidence is retained. |

Implementation **36a5388**, evidence `native-frontend-pesph-sums-ad-20261107-r1`.
Selection **45 routine /165 owner /165 exhaustive-manifest** cases. For these
bounded axes owner and exhaustive manifests coincide: all165 cases were run
under owner. There was no separate exhaustive run or additional coverage.
Final per-device unions exactly match their manifests without repeated cases.
CPU AD uses the CPU-only r5 cache; accepted CPU stages use the GPU-enabled r5
wrapper for initialization LUTs. Both library sets and sources are hashed.

The support derivative is differentiated as written, including clamp/pow paths.
Warp's saved-quotient division pullback and its normalization/output-accumulator
order matter at the viscosity pole. A private trace preserves them, leaving
qualified shared pair AD unchanged. Near-origin, zero-adjoint and isolated-output
checks pass in both precisions/devices. Symmetric support modes retain observable
h+h and W+W overflow. No tolerance change or numerical exception was introduced.
Earlier build failures, partial runs and exact shape provenance are retained.

Pressure-sum native reverse is detached first-order; classic forward is a native
extension. Both thermodynamic closures and actual accepted Sod stages qualify;
the tiny three-step A/B fixtures omit video. Owned rows qualify primal only.
No general higher/functional, shared chunk AD/capture or simulation AD claim.
Conservative force/work remains native forward-only and is the next operator.

**26 grouped frontend rows still have incomplete native AD:25 missing, one
partial.** The combined PESPH source row remains partial until force/work closes.

## Active operator checkpoint — Inutsuka force/work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through Inutsuka Gaussian density | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Inutsuka reconstructed force / thermal work | Complete | FP64 CPU168+6 CUDA skips/GPU174; FP32 routine CPU50+8 skips/GPU53+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Volume / interface / reconstruction | Complete | Linear/cubic moments, derivative-sign fallback, clamp, three state limiters, six solvers, shock branches, singular/zero replay, aliases and global self identity qualify. |
| Grid / composition / trajectories | Complete | Fixed/implicit reference candidates and tail omissions qualify; public CSR restriction removed. Density/gradient and first-pass acceleration feedback, three accepted Inutsuka Sod steps and owned-row primal controls pass. |
| PESPH | **NEXT** | Close pressure-entropy field and force/work products one operator at a time. |

Implementation **a6518b8**, evidence `native-frontend-inutsuka-force-ad-20261107-r1`.
Selection **58 routine /174 owner /321 exhaustive**; exhaustive collected only.
Each final selection exactly equals its manifest, with no repeated cases. Two
affected Gaussian/GSPH AD controls per device pass separately. The three-step
numerical A/B fixtures omit video. Full owner wall times: CPU11.551s/GPU60.929s;
these include setup/reference compilation and are not solver performance claims.

One CPU FP32 canonical 3D nonalias query-position reduction is conditioned:
native -4.7674866, Warp -4.7681351, matched frozen-input FP64 -4.7676298658631.
It appears with CSR/ignored kernels and fixed/implicit grids. The maintained
oracle isolates every pair and requires the unchanged 4e-5 local VJP contract,
then reconstructs both full bars within gamma_n sum(abs(pair bars)). Its final
budget sums the original local budgets and accumulation bounds, and must stay
below5% of the affected bar. All other comparisons retain ordinary tolerances.
No global tolerance or numerical algorithm changed. Failed comparisons,
fixture corrections, matching probes, input snapshot and caches are retained.

Native detached first-order reverse and classic-forward products qualify.
Public order-two PairRatio rejection and shared chunk AD/capture restrictions
remain inherited. No general higher/functional or simulation AD claim. The
private legacy primal entry is not an AD interface. Supplied/implicit grids
preserve the reference candidate pool rather than widening Gaussian-tail reach.

**26 grouped frontend rows still have incomplete native AD:26 missing, zero
partial.** Godunov/Inutsuka is closed in its qualified first-order scope;
continue PESPH, then surfaces, shifting, pressure and the later dependency order.

## Active operator checkpoint — Inutsuka Gaussian density complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH direct work | Complete | Prior archives retained; core unchanged at 1ee8d54. |
| Inutsuka Gaussian density and gradient | Complete | FP64 CPU120+6 CUDA skips/GPU126; FP32 routine CPU46+8 skips/GPU49+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Gaussian policies and composition | Complete | Default/provided widths, strict cutoffs, singular replay, fixed/implicit grid candidates, public width feedback and reverse through reference Inutsuka force qualify. Three actual Inutsuka Sod steps and two affected GSPH checks/device pass. |
| Inutsuka reconstructed force / thermal work | **NEXT** | Close native reverse and JVP and review the remaining explicit-CSR primal restriction. |

Implementation **5cd0924**, evidence `native-frontend-gaussian-density-ad-20261107-r2`.
Selection **54 routine /126 owner /132 exhaustive**; exhaustive collected only.
Each final owner/routine run equals its manifest, with no repeated cases. Earlier
fixture failures and the matching singular contraction probe remain separate raw
evidence. Archive r1 is an incomplete packaging attempt (wrong source filename),
retained unchanged; r2 is the complete receipt. No numerical rerun was needed.

The Gaussian helper supports detached first-order reverse and native classic
forward. Fixed supplied/implicit grids preserve the reference candidate pool:
particles beyond physical support may contribute, while Gaussian tails outside
the candidate pool remain omitted. Native code does not widen the search.
No general higher/functional, shared chunk AD/capture or simulation AD claim.
Ordinary tolerances are unchanged. The Inutsuka source-file capability row is
partial because its reconstructed force/work still requires native AD.

**27 grouped frontend rows still have incomplete native AD:26 missing, one
partial.** Continue Inutsuka force/work, then PESPH and the later dependency order.

## Active operator checkpoint — CompSPH direct work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH standalone heating | Complete | Prior archives retained; core unchanged at 1ee8d54. |
| CompSPH direct compatible returned work rate | Complete | FP64 CPU277+6 CUDA skips/GPU283; FP32 routine CPU75+9 skips/GPU79+5 FP64 skips. Twelve actual gradchecks/device and six captures pass. |
| Storage / partition / pressure roles | Complete | Caller-owned overwrite/add semantics and ancillary AD boundary, entropy branches, zero/signed factors, singular replay, row offsets, ignored kind masks and synthesized-Pi pressure roles qualify. |
| Composition / trajectories | Complete | Public replay-rate feedback, three actual Sod steps, 1/2/4-owned-row two-step trajectories and two affected force/heating AD samples/device pass. |
| Godunov / Inutsuka Gaussian density | **NEXT** | Close the density helper before Inutsuka reconstructed force/work. Simplified GSPH is already qualified. |

Implementation **8cc1f32**, evidence `native-frontend-comp-work-ad-20261107-r1`.
Selection **84 routine /283 owner /286 exhaustive**; exhaustive collected only.
Successful unions exactly match the manifests with no repeated successful cases.
The GPU64 source artifacts contain284 executions:283 unique passes and one failed
observer attempt. That observer incorrectly required dispatch at zero-weight
midpoint stages; both backends skipped the same stages. The original JUnit is
retained. A derived, class-selected JUnit copies its275 passing AD-file results,
with source hash and transformation/provenance; it is not a new execution and
does not turn the failed observer into a pass. Corrected integration-only checks
and subsequently added overwrite captures have separate receipts.

The returned rate supports detached first-order reverse and native classic
forward. Nonreducing rate is zero; pair-buffer writes retain the inherited
ancillary AD boundary, matching Warp/CRK. Six captures check reduced rates and
actual ancillary overwrites. Query pressure always enters force, reference
force pressure follows the explicit-Pi flag, and entropy partition always reads
both pressure tensors. All fifteen Pi laws, six solvers, corrected geometry,
zero/signed factors and both reduced/unreduced singular reverse categories pass.
Ordinary tolerances are unchanged.

Production AD/material/graph routing guards remain unchanged. Owned trajectories
use the production eager explicit-pressure route; shared row-chunk AD/capture,
general higher/functional products and simulation AD are not claimed. The
private legacy `_launch` compatibility path remains forward-only. FP32 routines
include one inherited legacy control that constructs FP64 tensors; it runs in a
fresh GPU process, with other heavy GPU checks serialized.

**27 grouped frontend rows still have incomplete native AD:27 missing, zero
partial.** CompSPH consumers are closed in their qualified first-order scope;
continue Inutsuka, then PESPH and the later dependency order.

## Active operator checkpoint — CompSPH standalone heating complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH force/predictor | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| CompSPH standalone raw heating | Complete | FP64 CPU310+3 CUDA skips/GPU313; FP32 routine CPU77+7 skips/GPU79+5 FP64 skips. Twelve actual gradchecks/device and three captures pass. |
| Configured supports / pressure ownership | Complete | All six supports, fifteen Pi laws and six Riemann solvers qualify. Per-reference-lane query-pressure reverse preserves empty-lane singular replay; eight explicit CUDA lane/snapshot checks pass. |
| Composition / affected consumers | Complete | Public state adapter, pressure feedback, Gather predictor equality, three substituted-predictor Sod stages and owned-row primals pass. Four force AD samples/device pass. |
| CompSPH direct compatible work | **NEXT** | Close direct recomputed work products, keeping mutable work accumulation and final reduction contracts explicit. |

Implementation **a87146f**, evidence `native-frontend-comp-heating-ad-20261107-r1`.
Selection **84 routine /313 owner /341 exhaustive**; exhaustive collected only.
Final successful unions exactly match the manifests, with no repeated cases.
Exploratory r1/r2 selections, extra Riemann probes and failed singular checks are
retained separately and are not counted as final selection results.

Query pressure is evaluated outside each reference lane's neighbor loop. CPU
uses one lane; CUDA inherits the original operator's default32 or explicit
process override. Native pair traces accumulate pressure bars by the same
contiguous slices, then reverse every lane aggregate, including empty lanes.
The forward snapshot freezes this policy through backward and capture. A row-only
prototype passed CPU but missed CUDA NaNs from empty-lane zero adjoints. Both
prototypes, independent minimal Warp probes and final source/library hashes are
archived. Smooth formulas and ordinary tolerances are unchanged.

Mandatory energies and reference CRK remain unread. Finite reference Omega has
zero products, but its unused pressure expression retains singular reverse
categories. Supplied CSR adjacency is inherited. Twelve actual FP64 numerical
checks include Scatter aliases. Three accepted Sod stages explicitly substitute
standalone Gather heating for the combined force predictor; the standard scheme
uses the combined predictor. Native reverse is detached first-order, and classic
forward is a selected-map extension. General higher/functional products, shared
row-chunk AD/capture, direct-work AD and simulation AD are not inferred.

**28 grouped frontend rows still have incomplete native AD:28 missing, zero
partial.** Continue CompSPH direct compatible work next.

## Active operator checkpoint — CompSPH force/predictor complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through conjugate heating | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| CompSPH force / gather predictor | Complete | FP64 unique CPU293+6 CUDA skips/GPU299; FP32 routine CPU75+8 skips/GPU78+5 FP64 skips. Twelve actual gradchecks/device and six retained/unretained captures pass. |
| Physical / singular contracts | Complete | Mean force and gather predictor, both Pi density corrections, unused volume fallback and mandatory unused energies preserve reference behavior. Fifteen laws, six singular Riemann solvers, all kernels/supports and correction roles qualify. |
| Composition / affected consumers | Complete | Public force/predictor feedback, three accepted Sod stages, direct-work replay and owned-chunk primal controls pass. |
| CompSPH standalone raw heating | **NEXT** | Close its configured-support gradient, reverse and JVP; direct compatible work follows. |

Implementation **f11e43c**, evidence `native-frontend-comp-force-ad-20261107-r1`.
Selection **83 routine /299 owner /315 exhaustive**; exhaustive collected only.
Successful run unions exactly match the final manifests. FP64 actually executes
311 cases/device including12 repeated strengthened singular checks. FP32 CPU
executes91 cases including8 repeats; GPU executes83 unique cases.

One cancelling FP32 Adhesion reference-support VJP needs an independent90-digit
arithmetic interval, checked against the signed FP64 result and a dropped-gradient
negative control. Global ordinary tolerances are unchanged. The archive retains
the frozen failing fixture and probes. CUDA Trace4096 allocations exhausted
memory in concurrent probes and a mixed-precision process; serial isolated
Adhesion and remaining routine pass. Run heavy GPU checks serially and keep
that conditioned test in a fresh process. No unrelated GPU process was stopped.

Supplied CSR adjacency is inherited; no implicit-grid route is claimed. Energies
and reference CRK are validated/saved but unread. Retained unwritten pair slots
and unretained scratch remain uninitialized primal with zero derivative products.
Native reverse is detached first-order, and classic-forward differentiates the
selected map. General higher/functional products, shared row-chunk AD/capture,
standalone raw-heating/direct-work AD and simulation AD are not inferred.

**29 grouped frontend rows still have incomplete native AD:29 missing, zero
partial.** Continue remaining CompSPH consumers one operator at a time.

## Active operator checkpoint — conjugate viscous heating complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through artificial viscosity | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Conjugate viscous heating | Complete | FP64 CPU 368 + 6 CUDA skips / GPU 374; FP32 routine CPU 84 + 8 skips / GPU 87 + 5 FP64-only skips. Twelve actual gradchecks/device and six captures qualify. |
| Reference factors / unused fields | Complete | One reconstructed and one raw velocity factor; literal raw square and overwrite replay preserved. Validated energy inputs have zero products even when NaN. Overflowing unused square retains finite selected primal and velocity-only reverse/JVP. |
| Public composition / affected rates | Complete | Heating/sound-speed/energy feedback, three accepted heating-isolated Sod stages, two-particle conjugate-energy oracle and twelve FP32 CUDA viscosity/conductivity AD alias controls pass. |
| Compressible SPH acceleration / heating | **NEXT** | Continue the remaining CompSPH consumers and compatible-work paths one operator at a time. |

Implementation **fedd4c0**, evidence `native-frontend-heating-ad-20261107-r1`.
Selection **92 routine / 374 owner / 419 exhaustive**: exhaustive collected only.
The exact unions of main, overflow and accepted-stage runs equal the maintained
owner/routine manifests. Routine keeps all 24 Monaghan/zero-factor and five
kernel-boundary regressions. All fifteen Pi laws, five velocity policies, seven
limiters, Balsara factors, six Riemann solvers and reconstructed states qualify
through the heating consumer.

Native reverse preserves the overwritten raw square and unused inverse-distance
arithmetic. The reconstructed overflow fixture checks velocity-only products;
geometry derivatives at its extreme scales are not claimed finite. Independent
raw/linear equations, sparse/strided deterministic products, all kernels/supports,
masks/calibration, aliases, lifecycle guards and empty populations qualify.
The first build caught a scalar/displacement name collision; the failed build
and all probes remain in the immutable archive. No numerical formula or tolerance
changed. General higher/functional products, shared row-chunk AD/capture and
simulation AD are not inferred.

**30 grouped frontend rows still have incomplete native AD: 30 missing, zero
partial.** General dissipation is closed in its qualified first-order scope;
CompSPH, remaining Godunov/PESPH, surface, shifting and projection work remains.

## Active operator checkpoint — artificial-viscosity acceleration complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through conductivity | Complete | Prior archives retained; core unchanged at 1ee8d54. |
| Artificial-viscosity acceleration | Complete | FP64 owner CPU 365 + 6 CUDA skips / GPU 371; ten extra CPU optional-field checks also pass. FP32 routine CPU 81 + 8 skips / GPU 84 + 5 FP64-only skips. Twelve actual gradchecks/device and six captures qualify. |
| Reconstruction / physical branches | Complete | Fifteen Pi laws, five velocity policies, seven limiters, Balsara factors, reconstructed Riemann states, singular/Monaghan replay and selected-map JVP qualify through acceleration. |
| Public composition / shared checks | Complete | Velocity-feedback AD, three accepted viscosity-isolated Sod stages and affected conductivity routines pass. No simulation AD claim. |
| Conjugate viscous heating | **NEXT** | Close the heating products, preserving reconstructed and raw velocity factors. |

Implementation **b8595f2**, evidence `native-frontend-dissipation-viscosity-ad-20261107-r1`.
Selection **89 routine / 371 owner / 416 exhaustive**: exhaustive collected only.
FP64 CPU actually executes 381 cases (375 passes, six skips), comprising the
371-case owner manifest plus ten extra optional-field branch checks. CUDA main
and final additional runs cover exactly the 371-case owner manifest. Routine
keeps all 24 Monaghan/zero-factor and five kernel-boundary regressions.

The pair trace reuses corrected geometry and shared Pi/reconstruction algebra.
Volume/Pi and the normal velocity are shared scalars across vector components,
retaining the reference contraction and singular reverse categories. The unused
supplied-volume fallback and overwritten Monaghan arithmetic replay zero
adjoints; the inactive selected-map forward product remains finite zero where
reference reverse is poisoned. Raw/linear dense equations, optional inputs,
all kernels/supports, masks/calibration, aliases, sparse/strided deterministic
traversal, topology/float guards and empty populations qualify. Three additional
actual reconstructed-state gradchecks bring the total to twelve/device.

Affected conductivity routine numerics pass FP64 CPU111+3 CUDA skips and FP32
GPU112+3 FP64-only skips. Legacy shared dissipation and reconstructed-Pi primal
controls are included in the owner selection. General functional/higher products,
shared row-chunk AD/capture and heating/simulation AD are not inferred.

**31 grouped frontend rows still have incomplete native AD: 31 missing, zero
partial.** Conjugate heating is next, followed by the remaining compressible,
surface and projection families.

## Active operator checkpoint — thermal conductivity complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through delta viscosity | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Thermal conductivity | Complete | FP64 CPU 315 + 6 CUDA skips / GPU 321; FP32 routine CPU 109 + 6 skips / GPU 112 + 3 FP64-only skips. Nine actual gradchecks/device, all fifteen thermal laws, six Riemann solvers and six captures qualify. |
| Public composition / accepted stages | Complete | Explicit energy-feedback reverse/JVP and three accepted conductivity-isolated Sod stages. Disabled conductivity retains its inherited detached zero return. |
| Shared/dependent checks | Complete | Reconstructed Pi 35 primals/device; delta density routine CPU 52 + 3 CUDA skips (FP64), viscosity routine GPU 72 + 5 FP64 skips, and restored mass-metadata guards pass. |
| Dissipation velocity diffusion | **NEXT** | Close artificial-viscosity acceleration, then conjugate heating. |

Implementation **6009626**, evidence `native-frontend-conductivity-ad-20261107-r2`.
Selection **115 routine / 321 owner / 361 exhaustive**: exhaustive collected only.
CPU owner numerics and the accepted-stage test are separate runs; their exact
union equals the owner manifest. Routine keeps all 48 branch/zero-factor and ten
kernel-boundary checks. Existing delta selections add one metadata case each:
density 55/207/207; viscosity 77/178/208. Historical archives remain unchanged.

The native trace preserves query-energy gating by explicit query pressure,
the unused mass/density fallback even with supplied volumes, and the unused
auxiliary mu's zero-adjoint reverse replay. Native selected-map JVP remains
finite/nonzero where the unused fallback poisons reverse. At finite positive
zero-jump Riemann states, star-pressure Jacobians cancel before the tiny thermal
denominator magnifies roundoff. Other states retain full reverse replay; all six
singular solver controls qualify. A broader Jacobian collapse was rejected after
changing an Inf/NaN category. Ordinary tolerances remain unchanged, and all
failed prototypes/builds are retained. No higher/functional, shared row-chunk
AD/capture, or simulation AD claim is inferred.

**32 grouped frontend rows still have incomplete native AD: 32 missing, zero
partial.** Artificial viscosity and conjugate heating are next, followed by the
remaining compressible/surface/projection families.

## Active operator checkpoint — delta viscosity diffusion complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through delta density | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Delta viscosity / velocity diffusion | Complete | FP64 CPU 171 + 6 CUDA skips / GPU 177; FP32 routine CPU 68 + 8 skips / GPU 71 + 5 FP64-only skips. Nine actual gradchecks/device, all physical branches, kernel/support policies and six captures qualify. |
| Public composition / accepted stages | Complete | Fluid-only configured wrapper and explicit velocity feedback AD; three accepted dam-break stages isolate viscosity. No wall-closure or simulation AD claim. |
| Shared/dependent checks | Complete | Density routine CPU 51 + 3 skips (FP64) / GPU 50 + 4 FP64-only skips; 18 pressure primals/device pass. |
| Conductivity | **NEXT** | Close conductivity pair products, then diffusion and dissipation within the dissipation family. |

Implementation **1a5ba94**, evidence `native-frontend-delta-viscosity-ad-20261107-r1`.
Selection **76 routine / 177 owner / 207 exhaustive**: exhaustive collected only.
The main GPU run contains 176 cases; a final ignored-parameter control adds one.
Their exact union equals the maintained 177-case owner manifest. Routine retains
all 22 clamp/zero-factor and ten kernel-boundary cases. No broad core or previous
owner campaigns were repeated.

Shared vector division contracts the numerator before its denominator pullback,
preserving the reference infinity instead of a spurious NaN at zero mean density.
Morris uses a shared scalar before vector multiplication. The overwritten
ordinary term remains in the reverse trace: its zero adjoints can poison the
reference reverse, while native selected-map forward products remain finite.
Dense equations plus the independent 90-digit 1D positive-path oracle validate
conditioned FP32 geometry; other components/fixtures retain ordinary tolerances.
The density oracle was factored for reuse without changing its equations. All
failed runs and targeted probes remain in the immutable archive. Higher/
functional and shared row-chunk AD/capture are not claimed.

**33 grouped frontend rows still have incomplete native AD: 33 missing, zero
partial.** Conductivity and the remaining dissipation/compressible/surface/
projection families remain open.

## Active operator checkpoint — delta density diffusion complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through Read–Hayfield | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Delta density / scalar diffusion | Complete | FP64 CPU 200 + 6 CUDA skips / GPU 206; FP32 routine CPU 47 + 7 skips / GPU 50 + 4 FP64-only skips. Eight flux schemes, all kernels/supports/corrections, eleven actual gradchecks/device and six captures qualify. |
| Public compositions / accepted stages | Complete | Corrected core gradients with supplied L feed scalar and scaled-density AD; three accepted dam-break stages isolate density diffusion. No simulation AD claim. |
| Shared delta validation | Complete | Thirty viscosity/pressure primal controls per device pass; their paths remain unchanged by the density-only polynomial fix. |
| Delta viscosity diffusion | **NEXT** | Close velocity diffusion, including inviscid/viscous, approach and Morris branches, before dissipation. |

Implementation **443d359**, evidence `native-frontend-delta-density-ad-20261107-r1`.
Selection **54 routine / 206 owner / 206 exhaustive**: owner covers all current
cases; no separate exhaustive repeat. Shared pair flux algebra and native local
Jacobian projection cover the inherited detached reverse and classic-forward
extension. CSR/grid traversal preserves zero factors and singular reverse
categories without adding a self/support continue.

The density consumer evaluates explicit reference Wendland first/second
polynomials: generic radial-jet subtraction lost FP32 digits that the 1/r flux
amplified. Two closed-form small-distance primal cases reject the original
library. Independent dense equations honor the declared regularized gradient
Hessian; 90-digit signed VJPs and component-wise positive-path gamma bounds
validate conditioned 1D FP32 Wendland/Poly6 geometry. Other components/fixtures
retain ordinary smooth tolerances. Failed checks, per-pair probes and the old
library rejection are retained. No higher/functional or shared row-chunk AD/
capture scope is claimed.

**34 grouped frontend rows still have incomplete native AD: 34 missing, zero
partial.** Delta viscosity and the other queued families remain open.

## Active operator checkpoint — Read–Hayfield entropy complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations, boundaries, reconstruction, Godunov and signal/max operators | Complete | Earlier qualification retained; core unchanged at 1ee8d54. |
| Read–Hayfield entropy dissipation | Complete | FP64 CPU 128 + 6 CUDA skips / GPU 134; FP32 routine CPU 47 + 6 skips / GPU 50 + 3 FP64-only skips. Six actual gradchecks/device and captures, independent equations, all kernel/support policies, zero-factor and early-continue contracts, density floors and singular categories pass. |
| Read switch composition / accepted stages | Complete | Scalar/weighted reverse and classic JVP through target, relaxation and entropy; three accepted Sod stages isolate the entropy dispatcher. Simulation AD is not claimed. |
| Shared gradient extraction | Complete | Godunov boundary/singular/capture controls CPU 47 + 6 skips / GPU 53. |
| Delta density diffusion | **NEXT** | Close density-diffusion pair products, then delta viscosity, before the dissipation family. |

Implementation **fef88a9**, evidence `native-frontend-rhentropy-ad-20261107-r2`.
Selection **53 routine / 134 owner / 134 exhaustive**: owner already covers all
current cases; no separate exhaustive repeat. Entropy JVP projects its bounded
pair-local native trace onto directed inputs. A CPU scalar-forward prototype
returned zero and changed behavior under diagnostics; its cause is not claimed,
the prototype was rejected, and raw probes are retained. Final actual forward
gradchecks and individual-input controls pass on both devices. Initial CPU-only
simulation setup and observer-wiring failures are retained. Archive r1 is
preserved; r2 corrects missing evidence backend metadata without numerical reruns.

**35 grouped frontend rows still have incomplete native AD: 35 missing, zero
partial.** The shared Read maximum/entropy row is complete within detached
first-order reverse plus native classic-forward extension. Wadsley direct Warp
and native diagnostics remain explicitly primal only; they are already classified
unsupported and do not require an invented AD port. No higher/functional or
shared row-chunk AD/capture scope is claimed.

## Active operator checkpoint — Read–Hayfield maximum complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Monaghan signal speed | Complete | Earlier qualification retained; core remains 1ee8d54. |
| Read–Hayfield maximum signal speed | Complete | Native first-order reverse/JVP. FP64 CPU 75 + 6 CUDA skips / GPU 81; FP32 routine CPU 34 + 6 skips / GPU 37 + 3 FP64 skips. Six actual gradchecks/device, all support/kernel inputs, strict first-found and differentiable fallback, cell-group NaN policy, six captures and accepted Read-Sod stages pass. |
| Shared/dependent checks | Complete | Monaghan signal routine CPU 33 + 3 skips / FP32 GPU 33 + 3 skips; 15 grid/capture checks pass after exposing cell groups. |
| Read–Hayfield entropy dissipation | **NEXT** | Close entropy pair reverse/JVP, then full Read–Hayfield target/relaxation/dissipation AD composition. |
| Remaining shock/switch operators | Queued | Continue individual supported contracts. |

Implementation **590bed6**, evidence `native-frontend-rhvmax-ad-20261107-r1`.
Selection **40 routine / 81 owner / 81 exhaustive**: the owner already covers
every current case because each test has at most two axes; no separate exhaustive
repeat was run. Routine retains all 12 first-found/fallback policy cases.
A first cell-local NaN can suppress later candidates in that cell without
replacing an earlier global finite winner: native traversal preserves those
cell groups. Ordinary reverse retains zero-adjoint replay and reference NaN/Inf
categories; native JVP remains a first-order extension. The independent 90-digit
alias bound is shared with signal speed without changing its default equations.
The initial failed alias gradcheck is retained: separate leaves shared storage,
so numerical perturbations changed an unused argument. Test inputs now clone
storage while the public call deliberately retains the intended query/reference
aliases. No higher/functional or shared row-chunk AD/capture claim.

**36 grouped frontend rows still have incomplete native AD: 35 missing and one
partial.** The exact Read–Hayfield source row is deliberately partial because it
contains the completed maximum and the still-forward-only entropy operator.
Accepted stages are primal evidence; full switch AD is not yet claimed.

## Active operator checkpoint — shock signal speed complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations, boundaries, reconstruction and Godunov consumer | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Monaghan shock signal-speed maximum | Complete | Native first-order reverse/JVP. FP64 CPU 81 + 6 CUDA skips / GPU 87; FP32 routine CPU 30 + 6 skips / GPU 33 + 3 FP64 skips. Six gradchecks/device, strict first-winner and zero-adjoint replay, independent equations, Cullen composition, six captures and accepted Cullen-Sod stages pass. |
| Focused selection / dependent captures | Complete | 36 routine / 87 owner / 93 opt-in exhaustive collected. Fifteen directly related grid/capture checks pass; exhaustive campaign not executed. |
| Read–Hayfield maximum signal speed | **NEXT** | Close its distinct first-found/empty-row policy, scalar/weighted reverse and native JVP before entropy dissipation. |
| Remaining shock capturing / later families | Queued | One supported operator at a time. |

Implementation **12e650b**, evidence `native-frontend-vsig-ad-20261107-r1`.
Eligible argmax losers retain the reference's zero-adjoint NaN replay; support-
rejected infinite geometry contributes zero. Native JVP differentiates the
selected piecewise value and remains finite for the losing-NaN control. A
90-digit independent 1D alias VJP and positive path gamma(32) bounds validate
FP32 cancellation; general smooth tolerances remain strict. Fixed grid
construction is performed without AD before capture: the retained pure-Torch
probe reproduces stale default-stream accumulators from an unrelated retained
constructor graph. No shared runtime workaround was introduced. Ordinary reverse
remains detached; no general higher/functional or shared row-chunk AD/capture
claim. Cullen composition is an AD toy; accepted stages are primal evidence.
**36 wider frontend rows still miss native AD.**

## Active operator checkpoint — Godunov consumer complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations, Liu, MDBC, correction moment and mean limiter | Complete | Earlier evidence retained; core unchanged at 1ee8d54. |
| Simplified Godunov force / thermal work | Complete | Native first-order reverse/JVP. FP64 CPU 259 + 6 CUDA skips / GPU 265; FP32 routine CPU 57 + 6 skips / GPU 60 + 3 FP64 skips. Six actual gradchecks/device, all six star solvers, all state/ratio limiters, six CSR/grid captures and accepted Sod stages pass. |
| Shared reconstruction / Riemann star-state helpers | Qualified through Godunov | No fictitious helper tensor APIs. Meshless/material-face flux retains its existing explicit Warp/native forward-only contract and prior primal qualification; no AD extension or new rejection is introduced there. |
| Signal-speed shock operator | **NEXT** | Close `computeVsigWarp` primal, first reverse and native JVP, including winner/tie rules and dependent switch composition. |
| Remaining shock capturing and later families | Queued | One supported operator at a time. Gaussian/Inutsuka force remains a later separate Godunov owner. |

Implementation **cfa54ff**, evidence `native-frontend-gsph-ad-20261107-r1`.
Focused selection: **63 routine / 265 owner / 337 exhaustive collected**;
exhaustive campaign was not executed. The owner count includes all kernel ×
contact and solver × wave-branch pairs plus directly affected legacy primals,
not a repeated core campaign. Preserve Warp's near-origin spline gradient value
where normal/work derivatives amplify cancellation. Zero derivative buffers
outside support; explicitly match viscosity-origin and adhesion-cutoff NaN/Inf
categories without changing smooth tolerances. The native CSR/grid restriction
is removed for this simplified force consumer. Ordinary reverse remains detached;
classic-forward is an extension; shared row-chunk AD/capture and general higher
or functional transforms remain unsupported. Simulation badges cover accepted
primal stages, not simulation AD. **37 wider frontend rows still miss native AD.**

## Active operator checkpoint — mean pair limiter complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations, Liu, MDBC and correction moment M | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Mean pair limiter diagnostic | Complete | Native first-order reverse/JVP extensions. FP64 CPU 117 + 3 CUDA skips / GPU 120; FP32 routine CPU 26 + 5 skips / GPU 28 + 3 FP64 skips. Six actual gradchecks/device, taped Warp helper control, independent equations, public gradient/Balsara composition and three captures pass. |
| Focused mean-limiter selection | Complete | 31 routine / 120 owner / 176 opt-in exhaustive collected; exhaustive campaign not executed. |
| Remaining shared reconstruction / Riemann | **NEXT** | Qualify pair-state/velocity and star-state helper products through maintained consumers; do not infer consumer AD from helper evidence. |
| Shock capturing and later families | Queued | Continue individual operators in the dependency order below. |

Implementation **2361c9b**, immutable evidence
`native-frontend-reconstruction-phi-ad-20261107-r1`. Public Warp diagnostic
remains primal-only: a separate tape around its actual pair kernel supplies the
helper reverse control. Native deterministic reductions, sparse/duplicate/empty
and strided inputs, topology/version guards, periodic bounds and legacy implicit
CSR/hashmap preparation qualify. Corrected gradients retain shared Torch
spectral AD; Raw's zero dependency is shared Torch. No higher-product, general
functional-transform, row-chunk AD/capture or downstream consumer AD claim.
**38 wider frontend rows still miss native AD.**

## Active operator checkpoint — reconstruction moment complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations, Liu and MDBC | Complete | Existing evidence retained; core unchanged at 1ee8d54. |
| Focused test selection | Complete | Reconstruction moment selects 26 routine / 59 owner / 65 opt-in exhaustive cases. |
| Reconstruction correction moment M | Complete | Reuses negative native covariance. FP64 CPU 56 + 3 CUDA skips / GPU 59; FP32 routine CPU 24 + 2 skips / GPU 26. Six owner gradchecks/device, scalar/weighted parity, corrected velocity/state-gradient composition and three captures pass. |
| Reconstruction mean pair limiter | **NEXT** | Close native diagnostic VJP/JVP as extensions to the unwrapped Warp diagnostic; qualify the shared limiter helpers before downstream consumers. |
| Remaining reconstruction, Riemann, shock capturing | Queued | Close individual supported contracts before advancing. |

Evidence `native-frontend-reconstruction-matrix-ad-20261107-r1` retains exact
selections, source pins and reproduction commands. No new numerical kernel or
core change was needed. Corrected-gradient composition retains the shared Torch
selected spectral-inverse AD route, which is explicit rather than called native.
**39 wider frontend rows still miss native AD at that checkpoint.** The broad shock family remains
open; only the exact correction-moment row is qualified by this checkpoint.

## Active operator checkpoint — MDBC complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations | Complete, 13/13 | Existing qualification retained; core remains 1ee8d54. |
| Test selection | Complete | Sum routine 53; Liu 43; MDBC 41. Owner and exhaustive counts documented; broad sweeps opt-in. |
| Liu | Complete | FP64 CPU 77 + 3 CUDA-only skips / GPU 80; latest FP32 routine CPU 41 + 2 skips / GPU 43. |
| MDBC | Complete, inherited first-order scope | FP64 CPU 75 + 3 CUDA-only skips / GPU 78; FP32 routine CPU 39 + 2 skips / GPU 41. All kernels, independent reflection, six actual gradchecks/device, public impulse reverse, aliases/empty/metadata and three captures qualify. |
| Shared reconstruction | **NEXT** | Close pair/state/gradient reconstruction before Riemann and shock capturing; one operator at a time. |
| Later families | Queued | Preserve the dependency order below. |

MDBC implementation **10b63c5**, evidence `native-frontend-mdbc-ad-20261107-r1`.
Native reverse preserves the reference's nonfinite zero-adjoint replay at
pathological inactive gates. Its native JVP extension differentiates that
inactive piecewise map as zero; Warp has no JVP registration. Exact clamp ties
retain the input derivative, NaN kernel weights are excluded, and absent unused
densities are handled safely. Ordinary reverse/products retain inherited
first-order limits; shared row-chunk AD and general functional transforms remain
unsupported. Public post-step impulse is a composition test, not simulation AD.
**40 wider frontend rows still miss native AD; zero core partial rows.**
No exhaustive numerical sweep was run and no earlier archive was overwritten.

Earlier operator checkpoints below are chronological evidence, not the active
NEXT pointer.

## Active operator checkpoint — Liu complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations | Complete, 13/13 | Prior qualification retained; core unchanged at 1ee8d54. |
| Test selection | Complete | Maintained routine/owner/opt-in exhaustive selections; initial sum validation 53/53 GPU. |
| Liu | Complete, inherited first-order scope | FP64 focused owner: CPU 77 passes + 3 CUDA skips, GPU 80 passes; FP32 routine CPU 34 + 2 skips, GPU 36 passes. Native primal/reverse/JVP, six owner actual gradchecks/device, scalar/weighted parity, conditioned public solve, borrowed grids and three captures qualify. |
| MDBC | **NEXT** | Close native no-penetration reverse/JVP and dependent boundary composition. |
| Shared reconstruction and later dependency order | Queued | Continue one supported operator at a time. |

Liu implementation **6890829**, evidence `native-frontend-liu-ad-20261107-r1`.
Its native JVP is an extension; Warp has none. Both retain inherited first-order
limits; row-chunk AD and general functional transforms remain unsupported.
The near-origin factored Wendland derivative is repaired locally. Singular
viscosity residual checks retain independently expanded arithmetic bounds and
90-digit primal values; no smooth tolerance or nonfinite matching was weakened.
An initially rank-deficient solve probe and all failed checks remain archived.
The wider frontend now has **41 rows missing native AD**; zero core partial rows.

## Active test selection checkpoint — 7 November 2026

[Focused workflow and commands](docs/native_test_selection.md): sum 53 routine /
472 owner / 1,333 exhaustive; polynomial 39 / 91 / 179 collected per process.
GPU FP64 routine validation **53/53 passes**, 21.695 s. No large numerical
suite rerun; previous evidence retained. **NEXT: Liu, then MDBC.**

# Native frontend operators: session handoff

**Fresh-session entry:** read [the concise handoff](NATIVE_FRONTEND_PORT_HANDOFF.md).
**FIRST reduce repeated test scope** (user, 7 November 2026): more than 26,000
tests per checkpoint is excessive. Establish focused routine/owner selections
and opt-in exhaustive sweeps before starting Liu/MDBC. Existing Foundations
qualification remains complete; no numerical rerun is needed for this handoff.

## Progress tracker

Updated 7 November 2026. **User completion rule: finish one operator's primal,
backward/VJP and JVP contracts and their tests before moving to another
operator or optimization. A primal-only conversion is INCOMPLETE.**

Match the existing reference contracts, including supported higher derivatives
and execution modes. Record inherited unsupported behavior separately from
restrictions introduced by the port. A new native rejection is a missing port
path; a note or rejection test does not satisfy derivative completion.

### Foundations — complete

User reporting rule: at the end of **each operator step**, send this phase's
substep table with results and **NEXT** clearly marked. Update the capability
matrix at the same checkpoint. Backward/VJP is one reverse capability; retain
scalar-backward and weighted-cotangent checks in its details.

| Substep | State | Update / remaining work |
| --- | --- | --- |
| Core density | **COMPLETE — step 1** | Ordinary products plus compiled reverse-over-explicit-JVP for all kernels; scalar/weighted reverse, mass/direction couplings, sparse determinism, aliases and graph capture qualify. Accepted Inutsuka controls pass. |
| Core interpolation | **COMPLETE — step 2** | Compiled explicit-product reverse over geometry, fields, derived/supplied volumes and directions, including native CRK geometry extensions. Field-only bound/CRK reverse preserved. Gradchecks, scalar/weighted products, sparse determinism, aliases, capture and PESPH controls pass. |
| Core gradient | **COMPLETE — step 3** | Full explicit-product reverse over geometry, fields, weights, CRK/renormalization and directions; native packed/grad-h/coefficient-only paths qualify. Smooth gradchecks, 90-digit/roundoff-aware boundary checks, capture and Inutsuka controls pass. |
| Core divergence | **COMPLETE — step 4** | Full explicit-product reverse over geometry, vector/packed fields, weights, corrections and directions; both contractions, consistency, grad-h and coefficient-only extensions qualify. Direct zero-density reverse, gradchecks, boundary controls, capture and Monaghan checks pass. |
| Core curl | **COMPLETE — step 5** | Full explicit-product reverse over geometry, fields, weights, corrections and directions; native 1D/3D/packed/short-field/grad-h/coefficient-only paths qualify. Actual gradchecks, 90-digit boundary checks, capture and Balsara Gresho controls pass. |
| Core Laplacian | **COMPLETE — step 6** | All four estimators have full explicit-product reverse through geometry, fields, weights, corrections and directions; packed/positive/grad-h/coefficient-only extensions qualify. Actual gradchecks, high-precision boundary checks, capture and accepted wave controls pass. |
| Core covariance | **COMPLETE — step 7** | Full explicit-product reverse and ordinary classic-tangent reverse qualify; corrected matrix paths, counts, unused-input zeros, deterministic sparse products, capture and dam-break controls pass. |
| Density position-HVP block | **COMPLETE — step 8** | All 15 kernels; mass/vector higher AD, batched VJP/JVP seeds, aliases, frozen geometry, deterministic ordinary reverse and capture. Gradcheck/gradgradcheck, toy and accepted automatic-shifting primal controls pass. |
| CRK volume preparation | **COMPLETE — step 9** | All 15 kernels, ordinary backward/VJP and JVP, supplied-volume explicit JVP and its reverse, sparse deterministic products, capture and accepted CRKSPH controls. |
| CRK moment preparation | **COMPLETE — step 10** | All six tensors/counts, all kernels, ordinary reverse/native duals, explicit-product reverse and full-rank factor reverse qualify. Six moment captures and accepted CRKSPH controls pass. Full factor capture inherits the directly tested shared Torch pseudoinverse limitation. |
| CRK density preparation | **COMPLETE — step 11** | All-kernel value-only reverse and native forward extension, volume/coefficient fallbacks, full preparation-chain products, sparse/owned rows and three captures qualify. Accepted legacy CRKSPH controls pass. |
| Polynomial moments / RHS | **COMPLETE — step 12** | All kernels/supports, ordinary reverse, explicit/classic tangent reverse, volume/field/sector policies and full-rank solve coupling qualify. Eighteen assembly captures pass; full-fit capture inherits the shared constructor/Torch limits. |
| General sum | **COMPLETE — step 13, just finished** | Deterministic field reverse, native classic dual/tangent reverse and source gate replay qualify. Dtype/packed extensions, sparse/empty/inference paths, six captures and accepted color-field dam-break stages pass. |

Foundations progress: **13 of 13 substeps fully complete**: all twelve native core SPH/HVP/preparation owners and general sum are closed. **NEXT planned family: MDBC**, followed by shared reconstruction, stabilization, compressible operators, free-surface operators and projection methods. Each later family is still executed one operator at a time.

| Operator to close | Primal | Backward / VJP | JVP | Overall |
| --- | --- | --- | --- | --- |
| Core density | Qualified, all kernels and accepted Inutsuka stages | Qualified, ordinary reverse and explicit-JVP reverse; deterministic CSR/CSC | Qualified, classic dual and complete explicit product reverse | **COMPLETE within the full reference contract** |
| Core interpolation | Qualified, all kernels, packed fields, CRK/volumes and accepted PESPH stages | Qualified, ordinary reverse and explicit-product reverse; deterministic CSR/CSC | Qualified, classic dual, field-only bound/CRK reverse and full geometry/correction products | **COMPLETE within the full reference contract** |
| Core gradient | Qualified, all kernels, packed fields, corrections and accepted Inutsuka stages | Qualified, ordinary and explicit-product reverse; deterministic CSR/CSC | Qualified, classic dual and full explicit products; field-only and coefficient-only contracts retained | **COMPLETE within the full reference contract** |
| Core divergence | Qualified, all kernels, packed contractions/consistency and accepted Monaghan stages | Qualified, ordinary and explicit-product reverse; deterministic CSR/CSC | Qualified, classic dual and full explicit products, both contractions and consistency | **COMPLETE within the full reference contract** |
| Core curl | Qualified, all kernels, reference packed layouts and accepted Balsara Gresho stages | Qualified, ordinary and explicit-product reverse; deterministic CSR/CSC | Qualified, classic dual and full explicit products, including native dimensional/packed/short-field extensions | **COMPLETE within the full reference contract** |
| Core Laplacian | Qualified, all kernels/four estimators, corrections/packed fields and accepted wave stages | Qualified, ordinary and explicit-product reverse; deterministic CSR/CSC | Qualified, classic dual and full explicit products; packed/positive/correction extensions retained | **COMPLETE within the full reference contract** |
| Core covariance | Qualified, all kernels, corrected matrix/counts and accepted dam-break stages | Qualified, ordinary and compiled explicit-product reverse; deterministic CSR/CSC | Qualified, ordinary classic-tangent reverse and full explicit products; corrected native extensions/counts retained | **COMPLETE within the full reference contract** |
| Density position-HVP block | Qualified, all kernels and accepted automatic-shifting steps | Qualified, native ordinary reverse; full reference mass/vector higher and batched products | Qualified, classic dual and batched seeds; frozen geometry metadata | **COMPLETE within the fixed-geometry block contract** |
| Owen fused lookup/update/clamp | Qualified | Qualified, all seven tensor inputs | Qualified; higher-order composition qualified | **COMPLETE — CPU/CUDA; HIP compile-only** |
| Owen support moments: ordinary/material/tabulated | Qualified | Qualified, native first-order VJP | Qualified, native first-order JVP | **COMPLETE within inherited first-order contract** |
| Grad-h omega | Qualified | Qualified, native first-order VJP | Qualified, native first-order JVP | **COMPLETE within inherited first-order contract** |
| CRK force / direct compatible work | Qualified, including normalization calibration | Qualified, native first-order VJP | Qualified, native first-order JVP | **COMPLETE within inherited first-order contract** |
| Expanded compatible-energy partition | Qualified, all six schemes | Qualified, native first-order VJP | Qualified, native first-order JVP | **COMPLETE within inherited first-order contract** |
| Retained-work reduction | Qualified, ordinary and entropy-weighted | Qualified; higher derivatives retained | Qualified; higher-order composition retained | **COMPLETE, including supported higher derivatives** |
| CRK coefficient solve | Qualified, including Schur/identity fallback | Qualified, native VJP; higher derivatives retained | Qualified, native JVP; higher-order composition retained | **COMPLETE, including supported higher derivatives** |
| CRK material-density ratios | Qualified, both policies and complete two-material steps | Qualified, native first-order backward/VJP | Qualified, native first-order JVP | **COMPLETE within inherited first-order contract** |
| CRK volume preparation | Qualified, all kernels and accepted CRKSPH steps | Qualified, deterministic ordinary reverse plus the explicit JVP's reverse | Qualified, supplied-volume API and native classic duals | **COMPLETE within the full reference contract** |
| CRK moment preparation | Qualified, all six tensors/counts, kernels and accepted CRKSPH steps | Qualified, ordinary and explicit-product reverse; active full-rank factor composition | Qualified, explicit geometry/volume directions and native classic dual extension | **COMPLETE within the full reference contract; full factor capture inherits shared Torch pinv limitation** |
| CRK density preparation | Qualified, all kernels and accepted legacy CRKSPH steps | Qualified, deterministic value-only reverse and complete preparation coupling | Qualified, native first-order forward extension; Warp has no JVP API | **COMPLETE within the full reference contract** |
| Polynomial moments / RHS | Qualified, all kernels/supports, unit/calibrated weights and reconstruction policies | Qualified, deterministic ordinary and explicit/classic tangent reverse; eager full-rank solve coupling | Qualified, explicit geometry/field directions and native ordinary dual extension | **COMPLETE within the full reference contract; shared full-fit capture limitations retained** |
| General sum | Qualified, corrected positive-kernel admission, field layouts and accepted color-field dam-break stages | Qualified, deterministic field transpose and reference zero-seeded singular replay | Qualified, native classic dual extension and its first reverse; Warp has no JVP rule | **COMPLETE within the full reference contract** |

The [colored frontend/core capability matrix](docs/operator_capabilities/index.html)
now inventories all 183 Warp launch definitions in 95 grouped rows, with 602
helper/adjoint definitions listed separately. **40 rows still have missing native
AD paths.** Shared Torch paths, bounded support and unchecked reference paths
are explicit. The frontend port remains incomplete; the 100-definition frontend
count measures primal coverage, not completed operator contracts. All twelve native core SPH/HVP/preparation rows, including polynomial moments/RHS, are fully closed. **0 native core partial rows remain. General sum, Liu and MDBC are complete; shared reconstruction is NEXT.**

**Recommended dependency order — 6 November 2026:** the user authorized
reordering the initial queue to reduce revisiting shared components. Finish
each individual operator before advancing within or between these stages.
PESPH is listed once. Riemann covers shared local star-state/flux solvers;
Godunov covers reconstructed pair-force and energy assembly.

| Order | Family | What the work entails | State |
| --- | --- | --- | --- |
| 1 | Core partials | Resolve native/reference gaps in the eight core SPH/HVP rows, three CRK preparation rows and polynomial moments/RHS. Audit kernel/input coverage, geometry, corrections, determinism, topology, transforms and higher products; preserve genuinely inherited unsupported contracts explicitly. Shared fixes and qualification precede dependent frontend ports. | **COMPLETE — all twelve core operator/preparation rows closed** |
| 2 | Sum | Close general neighbor/field summation products, shapes, empty rows and shared-input reductions. | **COMPLETE — general neighbor sum and supported product reverse closed** |
| 3 | Liu / MDBC | Close Liu boundary interpolation/moment products, then the dependent MDBC boundary operators. | **COMPLETE — inherited first-order reverse and native JVP extensions qualified** |
| 4 | Reconstruction / limiters | Close shared gradients/Jacobians, pair-state and pair-velocity reconstruction, limiters and their diagnostic products before dissipation/Godunov consumers. | Queued |
| 5 | Riemann | Qualify shared star-state/flux solvers, input products, floors and wave branches. Inlined helpers are exercised through maintained public consumers; helper tests do not establish full consumer AD. | Queued |
| 6 | Shock capturing | Close signal-speed, shock sensor, switch terms/update and Read–Hayfield products, including branch/tie behavior. Acceleration supplied to switch updates remains an explicit input. | Queued |
| 7 | Delta diffusion | Close density/viscosity diffusion products and pointwise assembly/mask contracts. Keep the diffusion families adjacent. | Queued |
| 8 | Dissipation | Close conductivity, diffusion and dissipation products and their stage composition using qualified reconstruction, Riemann and shock-switch components. | Queued |
| 9 | CompSPH | Acceleration, standalone heating and direct returned-work rate plus completed compatible-energy partition. Ancillary storage and production fallback boundaries remain explicit. | **Complete in qualified first-order scope** |
| 10 | Godunov | GSPH and Inutsuka Gaussian density plus reconstructed force/work are complete in qualified first-order scope; inherited chunk boundaries remain explicit. | **Complete** |
| 11 | PESPH | Pressure sums, force/work and shared pseudoinverse dispatch complete in their qualified scopes. | Complete |
| 12 | Surfaces | Raw cover and nearest-surface inheritance complete. Two-pass Barecasco normal NEXT, then discrete detector/coverage/dilation contracts. | In progress |
| 13 | Shifting | Close shift velocities, implicit/raw shift products and their surface/reconstruction/limiter composition. Shared linear algebra is owned by the earlier core work. | Queued |
| 14 | Pressure | Close per-side and surface-aware pressure force products using qualified surface and boundary components. | Queued |
| 15 | Incompressible moments | Close alpha/wall moments and their wall-pressure composition before composed pressure-projection qualification. | Queued |
| 16 | Pressure projection | Close pressure acceleration, diagonals, density rates, gradient sums, wall gradients and sampled gravity within each reference contract; qualify their incompressible solver compositions using the preceding moments/boundary work. | Queued |
| 17 | Artificial compressibility | Close AC operators/shifting/switches/residuals and stage composition using qualified pressure, diffusion, surfaces and boundaries. | Queued |

Dependency rationale from current source: dissipation imports reconstruction,
Riemann helpers and shock-switch routines; CompSPH imports dissipation;
Godunov imports reconstruction and Riemann helpers; MDBC imports Liu;
shifting consumes surface detection; artificial compressibility consumes
pressure, delta diffusion, surfaces and MDBC. Incompressible moments and wall
closure are qualified before the composed projection stage. These relations
justify moving shared components ahead of their consumers. The compressible
and free-surface/projection branches have no strict order between them; the
chosen sequence keeps each branch together for easier qualification.

Every existing matrix gap has an owner, including MDBC, reconstruction and
artificial compressibility. An unexpected required dependency is closed as
part of the current operator and credited to its owner; it is not deferred.
A partial label is removed only after the missing reference-supported behavior
and its numerical tests are closed; renaming the scope does not close it.
Update the matrix and this tracker after each operator, with separate
gradcheck, toy and simulation evidence. Later composition checks exercise the
new consumer without reopening already-qualified component contracts unless
new evidence exposes a gap.

| Status | Item | What the work entails | Result / remaining gate |
| --- | --- | --- | --- |
| Previously completed | Owen fused operator derivative closure | Native first-order VJP/JVP; moments, supports, table knots/values, bounds and tensor target; explicit analytic higher-order/legacy batched rules and Torch shared-input reductions. | **Complete locally:** CPU 112 passed / 3 expected skips; CUDA 115 passed; four full CRK graph/recovery checks; gradcheck/gradgradcheck, Hessians/third derivatives, streams/capture and recurrence parity. HIP gfx942 compiles. |
| Previously completed | Owen support-moment derivative closure | Shared native pair VJP/JVP for positions, supports, domain bounds, material mass/density weights and quadratic-gradient coefficients, with per-forward discrete topology. | CPU 202 passed / 6 expected skips; CUDA 208 passed. FP64 moment suite: CPU 67 passed / 2 skips, CUDA 69 passed. Full weighted/unweighted three-iteration Owen solve VJP parity and JVP adjoint checks pass. Higher derivatives remain an inherited unsupported reference contract. |
| Previously completed | Grad-h omega derivative closure | Native VJP/JVP for positions, supports, reference masses, query density and periodic bounds; preserve max-support ties and each support convention. | Full Monaghan Newton solve VJP parity and JVP adjoint checks pass. Omega checkpoint suites: CPU 256 passed / 8 skips, CUDA 264 passed; FP64 support suites: CPU 121 passed / 4 skips, CUDA 125 passed. Shared moment max-tie and unused-field zero-gradient gaps are also closed. |
| Previously completed | CRK force, direct work and expanded energy closure | Native VJP/JVP for force, direct compatible rate, all six expanded partitions and retained-work reduction; retain the reducer's higher derivatives. | **Complete within each reference contract.** Combined FP32: CPU 449 passed / 11 skips, CUDA 460 passed. FP64: CPU 314 passed / 7 skips, CUDA 321 passed. Shared-work/restart/routing: 20 passed per device; four full graph/recovery controls pass. |
| Previously completed | CRK coefficient solve closure | Remove the native gradient bypass; align Schur/identity limiters; close the native small inverse, VJP/JVP and supported higher derivatives. | **Complete:** affected suites pass in FP32 and FP64, each CPU 250 passed / 12 device skips, CUDA 262 passed; coefficient-to-force VJP/JVP composition and four full graph/recovery controls pass. Shared core product-rule controls: 12 passed per device. |
| Previously completed | CRK material-density ratios | Close both policies, all used geometry/field products, fixed/search topology, transforms, streams and simulation controls. | **Complete within inherited first-order contract:** FP32 affected suites CPU 314 passed / 6 skips, CUDA 306 passed; FP64 CPU 300 passed / 6 skips, CUDA 306 passed. Both-policy native reverse/forward gradcheck and two-material simulation controls pass. |
| Previously completed | [Operator/backend capability matrix](docs/operator_capabilities/index.html) | Group frontend and core operations by category; separate Warp, C++ CPU and CUDA primal, backward/VJP and JVP support and their gradcheck/toy/simulation evidence. | **Delivered:** 95 rows, 183 launch definitions and 602 helpers/adjoints. Clickable per-cell sources, tested scope and receipts; CSV/JSON exports. Fresh inventory campaign: 3,612 passes; generator checks: 8 passes. No derivative cell inherits primal simulation evidence. |
| Previously completed | Core density derivative closure | Close all kernel families, deterministic reverse, direct/native search, grid input, calibration, lower C++ adjoints and derivative/execution contracts. | **Complete:** focused native CPU 40 passes / CUDA 41; reference parity 212 passes for each CPU/GPU and FP32/FP64 selection. Affected core CPU 1,286 passes / CUDA 1,287 (20 expected skips each); standalone CPU 771 / CUDA 757 plus 5/7 CTests. Four accepted Inutsuka Sod controls pass; only primal simulation qualification. |
| Previously completed | Core interpolation derivative closure | Close all kernels, plain/volume/CRK products, packed fields, deterministic reverse, search/grid/calibration, standalone C++ adjoints and execution contracts. | **Complete:** 78 CPU / 79 CUDA focused checks; 263 parity checks per CPU/GPU FP32/FP64 selection. Field/wrapper integration CPU 3,184 / CUDA 3,185; affected core CPU 1,364 / CUDA 1,420; standalone CPU 786 / CUDA 772 plus 5/7 CTests. Four accepted PESPH controls pass; simulation qualification is primal only. |
| Previously completed | Core gradient derivative closure | Close all kernels, corrected and packed fields, regularized geometry products, deterministic reverse, standalone adjoints and execution contracts. | **Complete:** broad core CPU 4,544 / CUDA 4,547 passes; 296 parity checks per CPU/GPU FP32/FP64 selection; standalone CPU 801 / CUDA 787 plus 5/7 CTests. Four accepted Inutsuka controls pass; simulation qualification is primal only. Shared interpolation query-volume boundary also qualified. |
| Previously completed | Core divergence derivative closure | Close kernels, both packed contractions, consistency, all corrected coefficient products, deterministic reverse and execution contracts. | **Complete:** broad core CPU 4,629 / CUDA 4,633 passes; 334 parity checks per CPU/GPU FP32/FP64 selection; standalone CPU 816 / CUDA 802 plus 5/7 CTests. Four accepted Monaghan primal controls pass. Direct consistency formula preserves zero-reference-density products. |
| Previously completed | Core curl derivative closure | Close dimensional/packed layouts, all corrected products, singular arithmetic and cancellation ordering, deterministic reverse and execution contracts. | **Complete:** broad core CPU 4,701 / CUDA 4,706 passes; 494 parity checks per CPU/GPU FP32/FP64 selection; standalone CPU 831 / CUDA 817 plus 5/7 CTests. Four accepted Monaghan/Balsara Gresho controls count nonzero 2D curl. Simulation qualification is primal only. |
| Previously completed | Core Laplacian derivative closure | Close four estimators, packed/corrected fields, positive filtering, singular/clamped arithmetic, deterministic reverse and execution contracts. | **Complete:** broad CPU 8,094 / CUDA 8,100 passes; 2,111 parity checks per CPU/GPU FP32/FP64 selection; standalone CPU 891 / CUDA 877 plus 5/7 CTests. Four accepted wave controls pass. Warp positive-filter reverse repaired; simulation qualification is primal only. |
| Previously completed | Core covariance derivative closure | Close all kernels, corrected matrices/counts, deterministic reverse, geometry/correction products and execution contracts. | **Complete:** broad CPU 8,158 / CUDA 8,165 passes; 906 parity checks per device/precision; 2,004 shared boundary checks per selection; standalone CPU 906 / CUDA 892 plus 5/7 CTests. Four accepted dam-break controls pass; simulation qualifies primal only. |
| Just completed | Covariance reverse-over-JVP and shared classic-forward reverse | Close explicit/corrected covariance reverse, ordinary tangent reverse for all seven SPH owners, positive-field primal masks and efficient-zero cotangents. | **Complete:** broad CPU 12,141 / GPU 12,200 passes; combined parity FP32 16,466 / FP64 16,796 per device; eight accepted primal controls per device/precision pass. 91 covariance and 479 shared classic actual FP64 gradchecks per device; four covariance, nineteen classic and eight positive composition capture cases pass. CRK moments NEXT. |
| Previously completed | Laplacian reverse-over-explicit-JVP | Close all four estimators, complete geometry/field/weight/correction/direction reverse, packed/positive/grad-h paths and execution contracts. | **Complete:** broad CPU 11,473 / GPU 11,501 passes; combined parity FP32 23,844 / FP64 24,370 per device; seven accepted primal controls pass. 437 actual native FP64 gradchecks and 255 Warp gradchecks per device. Raw/corrected singular boundaries, 90-digit coefficient oracle, deterministic sparse reverse, aliases, eight capture cases and feedback qualify. Covariance NEXT. |
| Previously completed | Curl reverse-over-explicit-JVP | Close full cross-product reverse, corrected geometry/field/weight/direction paths and complete dimensional/packed extensions. | **Complete:** broad CPU 9,857 / GPU 9,877 passes; combined parity FP32 12,108 / FP64 12,379 per device; six accepted primal controls pass. 213 actual native FP64 gradchecks and 75 Warp gradchecks per device. Scalar/weighted products, unusual/short fields, sparse determinism, aliases, capture and 90-digit/roundoff-aware singular controls qualify. Laplacian NEXT. |
| Previously completed | Divergence reverse-over-explicit-JVP | Close full kernel/correction/vector/weight products, both packed contractions, consistency and native extensions. | **Complete:** broad CPU 9,482 / GPU 9,498 passes; combined parity FP32 10,269 / FP64 10,465 per device; five accepted primal controls pass. 115 actual native FP64 gradchecks and 75 Warp gradchecks per device. Zero-density consistency, scalar/weighted reverse, sparse determinism, capture and 90-digit/roundoff-aware singular controls qualify. Curl NEXT. |
| Previously completed | Gradient reverse-over-explicit-JVP | Close full kernel/correction/field/weight products, native packed/grad-h/coefficient-only paths and supported execution contracts. | **Complete:** broad CPU 8,778 / GPU 8,792 passes; combined parity FP32 7,255 / FP64 7,376 per device; four accepted simulation controls pass. Smooth G and 90-digit/expanded-path roundoff checks are distinct; nonfinite matching remains strict. Divergence NEXT; four reopened SPH operators remain. |
| Previously completed | Interpolation reverse-over-explicit-JVP | Close raw and supplied-volume products, all direction roles, field-only bound/CRK semantics and native CRK geometry extensions. | **Complete:** broad CPU 8,445 / GPU 8,457 passes; interpolation+density+volume parity FP32 4,619 / FP64 4,665 per device; all three accepted simulation controls pass. Gradient NEXT; five reopened SPH operators remain. |
| Previously completed | Density reverse-over-explicit-JVP | Finish the missing reference-supported reverse of the full density JVP, including mass and direction roles. | **Complete:** broad CPU 8,339 / GPU 8,349 passes; density+volume parity FP32 1,946 / FP64 1,962 per device; all density and CRK simulation controls pass. Interpolation NEXT; six reopened SPH operators remain. |
| Previously completed | CRK volume full reference closure | Finish ordinary products and the supplied-volume explicit JVP with its own reverse, then qualify execution and simulations. | **Complete:** CPU 8,298 / GPU 8,307 broad passes; parity FP32 606 / FP64 607 per device; all four accepted CRKSPH controls pass. Seven earlier SPH steps reopened after a direct scope audit; density NEXT. |
| Previously completed | Density position-HVP block closure | Complete frozen-geometry mass/vector higher AD, batched seeds, aliases, sparse/strided storage and execution contracts. | **Complete:** broad CPU 8,223 / CUDA 8,231 passes; parity FP32 1,605 / FP64 1,620 per device (15 FP64-only skips in FP32). Two manual-shifter consumer checks per device and four accepted automatic-shifting controls pass. Ordinary products stay compiled; higher/batched products compose fixed native Hessians with Torch. |
| Previously completed | CRK moment preparation closure | Close all six outputs/counts, all-kernel ordinary products, explicit-product reverse, factor composition and execution contracts. | **Complete:** broad CPU 12,313 / GPU 12,381 passes; FP32 parity 972 per device, FP64 moments 1,017 per device plus 18 CPU legacy CRK checks. 124 native and 45 Warp actual FP64 gradchecks per device. Six moment captures, 12 high-precision cancellation fixtures and nine accepted primal controls per device/precision pass. Full factor capture inherits the directly tested shared Torch pseudoinverse failure; eager factor reverse passes. **CRK density NEXT.** |
| Previously completed | CRK consistency-density closure | Close all-kernel ratio reverse, native forward products, volume/coefficient roles, complete preparation coupling and execution contracts. | **Complete:** broad CPU 12,415 / GPU 12,486 passes; final owner CPU 121 / GPU 124 checks include full preparation and owned-row controls. Parity FP32 535 / FP64 550 per device; 61 native and 15 Warp actual FP64 gradchecks per device; three captures and ten accepted primal controls per device/precision pass. **Polynomial moments/RHS NEXT.** |
| Previously completed | Polynomial moments/RHS closure | Close assembly geometry, weights, fields, stencil policies, product reverse and complete solve coupling. | **Complete:** broad CPU 12,597 / GPU 12,686 passes; final owner CPU 180 / GPU 198 passes. Parity FP32 2,128 / FP64 2,188 per device, plus legacy grid controls; 90 native and 60 Warp actual FP64 gradchecks per device. Eighteen leaf captures pass. **General sum NEXT.** |
| Just worked on | General neighbor-sum closure | Close corrected admission, typed field reduction, ordinary reverse, native dual extension and execution/lifecycle contracts. | **Complete:** final FP64 owner CPU 154 / GPU 160; FP32 CPU 153 / GPU 159. Parity FP32 1,127 / FP64 1,172 per device; 137 native and 45 Warp actual FP64 gradchecks/device. Six captures and 36 frontend/utility checks/device/precision pass, including eleven accepted primal controls. **Foundations 13/13; Liu/MDBC NEXT.** |
| Next — required | Core partials, then the dependency order above | Audit and close one core operator’s full reference-supported primal/backward/VJP/JVP and execution contract at a time before its frontend consumers. | **Liu / MDBC NEXT**, then Liu/MDBC → reconstruction → Riemann → shock capturing → delta diffusion → dissipation → CompSPH → Godunov → PESPH → surfaces → shifting → pressure → incompressible moments → pressure projection → artificial compressibility. The 42 missing-native-AD rows remain open until qualified. |
| Queued after derivative closure | Owen support reductions | Measure and combine min/max, convergence and peak-support updates while preserving grid limits, coverage checks and retry behavior. | Global reductions/control still use Torch/Python. This optimization follows operator contract closure. |
| Complete | PESPH pseudoinverse dispatch | Native tensor selector repaired at core062b009; shared Torch AD/higher contract retained. | Observed compiled dispatch inside corrected accepted PESPH steps; archive native-frontend-pinv-dispatch-20261107-r1. |
| To do — queued | Remaining fluid scene matrix | Finish original-resolution native/reference cases and check physics, boundaries, ordering, restart and actual dispatch. | Sun delta+ and plain DFSPH supported rows are complete; other fluid rows remain open. These primal scene checks do not qualify AD. |
| Deferred | Hardware, distributed coverage and index tuning | Qualify additional device/distributed combinations and tune index widths as separate measured work. | HIP is compile-only. Derivative completion belongs to each operator's required work above. |
| Previously done — primal | Fused Owen lookup/update/clamp | Shared CPU/CUDA/HIP pointwise code retains FP64 lookup/cast order and caches table columns. | GPU integrator/layout cuts: 11.8% / 13.3% / 1.5% at 4K / 64K / 256K; CPU within variation. Historical primal implementation: `844be8b`; local AD closure qualified on 6 November below. |
| Previously completed checks — primal only | Owen validation and profiling | Separate support/search colors and check fields, clocks, dispatch, streams, graph replay, rebuilds and restart. | 16 matched pairs, 106 focused CUDA checks and four graph/recovery checks pass; FP64 CPU and HIP compilation pass. Subsequent moment/omega increments now qualify first-order full Owen and Monaghan support solves; CRK force/work derivative closure now passes below. |
| Partial — operator contracts open | Frontend numerical port | Close each converted family's full reference-supported operator contract, including derivatives, tests and package/build coverage. | All 100 audited definitions have native primal routes. **The frontend operator port is incomplete.** |
| Previously completed checks — primal only | Native neighborhood lifecycle | CSR/chunk search, validity/filtering, fixed grids, graph snapshots and restart producer metadata. | GPU CSR builds improve 2.28–2.34×; steady steps improve about 0–4% GPU and 6–10% CPU. CPU rebuild regression up to 1.7% retained. Derivative/topology semantics need explicit operator contracts. |
| Previously completed checks — primal only | Compressible and selected fluid validation | Supported physical endpoints and reference controls with conservation and sensitivity findings retained. | 142 compressible plus 13 NonlocalThermal cells complete; eight Sun delta+ and 13 plain DFSPH supported cases complete on both backends. **No end-to-end AD qualification.** |
| Previously done — measurement | Size/performance baseline | Profile 16 method/policy selections at 4K, 64K and 256K with ordinary controls and exclusive attribution. | All 48 cells complete; performance evidence remains valid within its primal scope. |
| Previously completed checks | Addressing and graph ownership | Wide supplied-CSR addresses, flattened fields/work, caller streams, output ownership and continuation. | Supported CPU/CUDA primal high-address and graph/restart checks pass. These checks do not establish derivative parity. |

An operator can move to **complete** only when its capability row and applicable
derivative/integration tests pass. The operators listed as complete above now
meet that gate. The requested frontend/core matrix is delivered. Remaining work
is operator-by-operator native AD closure using the visible gaps in that matrix.
The support-reduction optimization stays queued.
Earlier performance and scene results remain evidence for their measured scope.

## General neighbor-sum closure — 7 November 2026

Frontend implementation checkpoint: **`f2ca31b`**; core remains **`1ee8d54`**.
The sum admits a source field when the corrected kernel value is positive;
it does not weight that field by the kernel. The native owner closes typed
primal reduction, deterministic owned field backward/VJP, classic dual products
and their first reverse. Ordinary finite geometry/correction derivatives of
the discrete gate are zero. A separate zero-seeded replay preserves reference
singular adjoints without contaminating the field transpose. All kernels,
dimensions, supports, directions, calibration, CRK A/B, raw gate boundaries and
zero/negative supports qualify. Native packed/dtype extensions use independent
equations where the reference zero-value bridge fails to construct that type.

Final owner **FP64 CPU 154 / GPU 160**, **FP32 CPU 153 / GPU 159** passes.
Parity **FP32 1,127 / FP64 1,172 per device**. **137 actual native FP64
gradchecks/device** include 45 field maps, 45 complete-state maps, 45
field-direction reverse maps, one physical/field alias and one complete-state
product reverse. Warp has **45 actual field reverse gradchecks/device**.
Scalar and weighted reverse are separately checked. Sparse codecs, deterministic
repeats, strides, mutation guards, empty shapes, inference primal execution,
sole unused-state gradients, efficient-zero seeds and native search qualify.
The native no-AD path bypasses autograd lifetime tokens to retain inference
support. Shared owned-row execution remains eager/no-AD.

**Six CUDA capture/replay cases pass**, including native tangent reverse.
**36 frontend/utility checks per device/precision** pass: 25 utility cases and
eleven accepted simulation controls. The new color-field dam-break control
observes positive sum calls in every accepted stage and compares isolated Warp
and native final fields. Simulation evidence is primal only; no trajectories,
performance or timing claim. Warp ordinary reverse is detached and has no
JVPSpec; native dual/product reverse is an explicitly qualified extension.
No generic functional/vmap, nested-forward or general higher-order claim.

Archive: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-frontend-sum-ad-20261107-r1`. All exact commands, source/library hashes, individual
outcomes, raw failures and dependency records are retained. Core source is
unchanged; its prior broad qualification is not counted again as new sum work.

**Foundations: 13/13 complete; 0 native core partial rows; 42 frontend rows
still missing native AD. NEXT planned family: Liu first, then MDBC.**

## Polynomial moments/RHS closure — 7 November 2026

Core checkpoint: **`1ee8d54`**. Native assembly now closes all 15 kernels,
six support schemes, query-normalized monomials, moments/counts and RHS fields.
Owned ordinary reverse, explicit-product reverse and native classic-tangent
reverse cover geometry, both supports, derived/supplied weights, source/center
fields, periodic bounds and supplied directions. Volume priority, unit weights,
calibration, categorical masks, raw XY-sector policy and zero/negative support
extrapolation match the reference. The public fit follows the operator selector.

Broad regression: **CPU 12,597 / GPU 12,686 passes**. Final owner:
**CPU 180 / GPU 198 passes**. Parity **FP32 2,128 / FP64 2,188 per device**,
plus the prior compact-grid/alias/count regression in each device/precision.
**90 actual native FP64 gradchecks/device** comprise 60 ordinary/explicit maps,
24 classic-tangent reverse maps, four full-rank solve/tangent maps and two prior
geometry/volume/bounds maps. Warp has 60 actual reverse gradchecks/device.
Scalar and weighted reverse are separately checked. Singular viscosity values
also use 90-digit independent equations and positive expanded roundoff bounds;
nonfinite categories remain strict. Sparse ownership, deterministic repeats,
strides, mutation guards, empty shapes, high order, feedback and owned rows pass.

**18 assembly capture/replay cases pass**, including explicit and classic
product reverse. The identical shared full-fit constructor fails host-constant
copying with both direct Warp and native assembly; direct Torch pseudoinverse
capture also fails. Eager full-rank solve/tangent reverse qualifies. No native
capture guard was added. Ordinary Warp assembly has no automatic JVPSpec;
its separate explicit helpers have first reverse. Assembly first-order and
shared high-level geometry-dual/3D-sector exclusions remain explicit. No general
functional/vmap, nested-forward or row-chunk AD claim is made.

There is no current frontend simulation consumer for this owner: its matrix
evidence is **G/T**, without S. Ten accepted frontend controls per device and
precision pass as regression checks. No trajectories, simulation AD or timings.

Archive: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-polyfit-ad-20261107-r1`. Sources/libraries, dependency graphs, exact commands,
individual outcomes and failed controls are retained. Repeated broad/focused
runs do not inflate the unique gradcheck count.

**NEXT: general sum. Foundations: 12/13 complete; 0 native core partial rows.**

## CRK consistency-density closure — 7 November 2026

Core checkpoint: **`8c1eddc`**. The consistency ratio now has all-15-kernel
ordinary reverse and native first-order forward products through positions,
reference supports, masses, volumes and query A/B. Its value-only pullback
avoids unused force-gradient paths and preserves the reference quotient seed
order. Forced Scatter and ignored calibration/filter flags match Warp.
Reference/query/absent volumes and missing/paired coefficients qualify.
Unused zero/NaN states retain zero dependencies. Native A/B-only and absent
unused-array extensions are checked independently where the generic Warp state
bridge rejects absent arrays before its kernel.

Broad regression: **CPU 12,415 / GPU 12,486 passes**. Focused final owner:
**CPU 121 / GPU 124 passes**, including preparation-chain and owned-row checks.
Parity: **FP32 535 / FP64 550 per device**. **61 native actual FP64 gradchecks**
include reverse plus native forward AD: 45 all-kernel/dimension maps, one alias
and 15 active full-rank volume/moments/coefficient/density chains. Warp has
15 actual ratio reverse gradchecks and scalar/weighted full-chain parity.
Twelve viscosity one-edge fixtures independently check the exact mass/volume
ratio and 90-digit scalar bars; expanded path bounds address cancellation and
nonfinite categories remain strict. Three density primal/reverse/native-dual
capture cases pass. Eager owned rows include unequal populations. Ten accepted
frontend controls pass per device/precision; simulation evidence is primal only.

Warp has no ordinary density JVPSpec or explicit density-JVP helper. Its reverse
is detached; native preserves the existing first-order forward extension.
The shared factor pseudoinverse capture limit remains as documented below;
supplied-coefficient density capture passes. No supported path is deferred.
No general functional/vmap, row-chunk AD, simulation-AD or timing claim.

Archive: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-crk-density-ad-20261107-r1`.
Pinned sources/libraries, dependency graphs, exact commands, individual test
outcomes and failed controls are retained. Broad and later focused owner runs
are separate; duplicated test runs do not inflate per-owner gradcheck counts.

**NEXT: polynomial moments/RHS**, then general sum. Foundations: **11/13
complete; one native core partial row remains.**

## CRK moment preparation closure — 7 November 2026

Core checkpoint: **`0f4ddbb`**. All six moment/spatial-derivative tensors and
admitted-edge counts qualify across all 15 kernels. Ordinary backward/VJP,
all six support modes, native classic-forward extension, explicit Scatter
geometry/volume/direction products and their supported first reverse are
complete. Full-rank factor-pipeline reverse now retains `create_graph=True`.
Reference/query/absent-volume roles, calibration, ignored fields, efficient-zero
cotangents, sparse deterministic ownership, topology guards, aliases, native
search, empty populations, feedback and eager row chunks qualify.

Broad native regression: **CPU 12,313 / GPU 12,381 passes**. Moment parity:
**FP32 972 / FP64 1,017 per device**, plus 18 legacy CPU FP64 CRK checks.
**124 native and 45 Warp actual FP64 gradchecks per device** qualify ordinary,
explicit, pure-volume, active full-rank factor, alias and fallback maps.
Scalar-loss and weighted cotangents are checked separately. Twelve ordinary/
explicit 90-digit value fixtures per device/precision validate viscosity
cancellation against expanded-path bounds; nonfinite categories stay strict.
Warp CUDA atomic reverse permits 1e-12 gradcheck reentrancy noise only; actual
finite-difference accuracy and exact native deterministic checks are unchanged.

**Execution scope is explicit:** six nondefault-stream moment capture/replay
cases pass, covering ordinary and explicit-product reverse in 1D–3D.
**Full factor capture fails in the shared Torch pseudoinverse in this runtime**;
primitive and complete native fixed-CSR probes reproduce that inherited limit.
No native capture guard was introduced. Eager factor reverse passes. Ordinary
Warp moments have no classic-dual JVPSpec; the supported explicit helper's
first reverse is implemented. Frozen explicit bounds and higher-order limits
match the reference. Nine accepted frontend controls pass on each device and
precision; simulation qualification is primal only. No timings or trajectories.

Archive: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-crk-moments-ad-20261107-r1`.
The immutable receipt retains source/library hashes, compiler dependencies,
per-test outcomes, exact reproduction commands and failed/superseded probes.

At this earlier checkpoint density was next (Foundations 10/13); the active
table and matrix now include density closure.

## Covariance and shared classic-tangent reverse closure — 7 November 2026

Core checkpoint: **`5d18fd7`**. Covariance now has a compiled first reverse of its
complete explicit JVP through geometry/support, mass/density or supplied volume,
CRK/renormalization and supplied directions. Ordinary counts stay discrete.
Volume-only public dispatch and zero/absent/NaN unused inputs qualify.

**The earlier first-order-only description of ordinary classic-forward tangents
was wrong.** Warp supports their first reverse. Native now closes that path for
all seven SPH owners (ten estimator variants), with plain/corrected geometry,
field-only bound/correction couplings, sparse deterministic reductions, aliases,
topology guards and efficient-zero cotangent materialization. Warp's ordinary
packed bridge and zero-valued direction elision are identified separately;
native packed and zero-direction extensions have actual finite differences.
Nonzero native bound/omega-direction extensions retain their individually
qualified first-order boundary; those are not presented as reference-supported
ordinary tangent reverse.

Positive field products with complete primal fields retain the **original primal mask**, including packed
zero tails. Warp's public field-only helper instead re-filters its direction,
so an independently filtered ordinary Warp equation qualifies this native
extension. Calls without primal fields retain the existing tangent-as-primal
relaunch semantics; the primal-mask derivative requires primal fields.
Four estimators, eight boundary separations, scalar-loss and weighted
reverse pass. Naive still ignores CRK/R while consuming omega; unused eager Warp
correction expressions can generate singular NaNs and are omitted from the
consumed-equation oracle. Finite coefficient cancellation uses the existing
positive expanded-path bound; NaN/Inf comparisons remain exact. Weighted FP32
viscosity cases also exposed and fixed the shared Laplacian quotient pullback's
seed evaluation order. The complete Laplacian suites were rerun.

**Qualification:** broad CPU 12,141 / GPU 12,200 passes; combined parity FP32 16,466 / FP64 16,796 per device; eight accepted primal controls per device/precision pass. **91 actual native covariance FP64 product-reverse
gradchecks per device** and **479 shared ordinary-tangent reverse gradchecks**
pass. The positive paths include 48 ordinary-map and 88 forward-composition
checks within that shared total. Public Warp covariance contributes 30 actual
FP64 gradchecks; 45 more validate a test-only corrected Warp matrix oracle,
without claiming a corrected public Warp helper. Strict raw/corrected boundary
categories, expanded gamma(256) path bounds with absolute subnormal-denominator
rounding and **21 separate 90-digit Spiky/viscosity fixtures** qualify.

Four covariance, nineteen ordinary-tangent and eight positive-field composition
nondefault-stream **capture/replay cases** pass, alongside prior core capture
checks. Full geometry products freeze bounds and reject a second forward as in
Warp; supported field-only forward composition is retained. Ordinary primal
reverse stays detached. CRK volume's ordinary reference launch has no JVPSpec;
its supplied-volume explicit JVP reverse remains qualified. No general
functional/batched, row-chunk AD, simulation-AD or performance claim is added.

Archive: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-covariance-explicit-reverse-ad-20261107-r1`. Receipt, per-test evidence, source/runtime hashes, compiler
dependency records, reproduction sources and failed/superseded probes are
retained. This earlier checkpoint closed covariance (Foundations 9/13);
the current table and matrix also include the moment closure below.

## Laplacian explicit-product reverse closure — 7 November 2026

Core checkpoint: **`e04d766`**. All four Laplacian estimators now have a compiled,
deterministic first reverse of their complete explicit JVP. Geometry/support,
fields, mass/densities or supplied volumes, corrections and supplied directions
qualify. Native packed, positive-filter, grad-h, corrected-estimator and
coefficient-only extensions remain supported; narrower Warp geometry-helper
scope is identified separately. Field-only relaunches retain bounds/correction
reverse, including empty tangent bundles. Geometry products freeze bounds and
retain state-aware zero dependencies for unused density directions.
The shared API audit also fixes omitted field directions: each missing direction
is independently zero, including self clouds and unequal particle counts.
Correction-only products now reach the public geometry launcher. **260 shared
checks per device/precision** cover those fixes, absent primal fields, supported
field-only forward composition and native bounds/ignored-Naive extensions;
existing public Warp value/geometry JVP tests also pass.

**Qualification:** broad CPU 11,473 / GPU 11,501 passes; combined parity FP32 23,844 / FP64 24,370 per device; seven accepted primal controls pass. **437 actual native FP64 product-reverse
gradchecks per device** cover all 15 kernels x four estimators x six corrections
(360), packed/positive 2D/3D maps (16), coefficient-only maps (60) and aliases (1).
Warp contributes **255 actual FP64 gradchecks** over its 17 supported estimator/
correction configurations; these skip FP32. Independent scalar-loss and weighted
reverse, all dimensions/schemes, four sparse codecs, strided data, deterministic
repeats, topology lifetime, native no-Warp search, empty populations, aliases,
three-step feedback and **eight capture/replay cases** pass.

Naive's reverse differentiates literal third-derivative kernel formulas to
obtain fourth-order paths. The near-origin slope fallback and unseeded clipped
singular replay preserve reference arithmetic. Other estimators retain the
qualified Hessian/support-gradient chain. The geometry distance chain explicitly
keeps `safe_sqrt(dot(x,x))`, including intermediate overflow; scalar and vector/
matrix quotient adjoints retain their respective evaluation. Raw and corrected
Brookshaw boundaries qualify at self, tiny/clamped/epsilon/near-origin, cutoff,
outside and interior separations. Finite ill-conditioned correction coefficient and near-cancelling Dot
position-direction bars use
expanded positive-path `gamma(256)` bounds and a separate **90-digit corrected-estimator
coefficient oracle** for all ten coefficient inputs/directions in each backend. Smooth gradchecks and NaN/Inf matching
remain strict. A separate **90-digit 1D–3D Dot direction Jacobian**
checks query/reference direction bars in 24 scalar/weighted fixtures per
device/precision at clamp, epsilon, near and interior separations. The full geometry explicit first reverse is detached, and second-forward
rejection matches Warp. Field-only products retain supported ordinary forward
composition, including native bounds/ignored-Naive extensions. No supported path is deferred.

The owner-specific Laplacian machinery is isolated from other force-product
translation units. Sequential field/correction and kernel traces reuse one
buffer, resolving the alternate compiler's stack limit without changing arithmetic. Earlier closed owners and seven accepted primal controls
are requalified. Simulation qualifies primal only; no timing claim. Four
affected GPU units pass alternate-toolchain compilation. Exact commands,
source/runtime/library hashes, dependency snapshots and receipts:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-laplacian-explicit-reverse-ad-20261107-r1/receipt.json`.

**NEXT: core covariance explicit-JVP reverse**, then remaining CRK/polynomial
preparation. Foundations: **8/13 fully complete; 4 native core partial rows remain.**

## Curl explicit-product reverse closure — 7 November 2026

Core checkpoint: **`f906ff4`**. Curl is fully closed again. Its compiled explicit-
JVP reverse differentiates geometry/support, fields, mass/density or supplied
volumes, CRK A/B/gradA/gradB, renormalization and supplied directions. Native
extensions preserve 1D zero curl, nonzero 3D vector/packed maps, established 2D
flattened packing, 3D short and unused field components, grad-h primary states
and coefficient-only products. The direct Warp geometry helper's scope is 2D;
native dimensional/packed extensions qualify independently. The dedicated 2D product and separate compiled native scalar-gradient products
in 3D preserve the established cancellation and reverse-reduction order. The shared kernel
pullback's existing gradient and divergence owners are requalified too. Bounded
pair traces and owned CSR/CSC rows retain deterministic reverse without floating
atomics.

**Qualification:** broad CPU 9,857 / GPU 9,877 passes; combined parity FP32 12,108 / FP64 12,379 per device; six accepted primal controls pass. **213 actual native FP64 product-reverse
gradchecks per device** cover every kernel under six corrections in both
nontrivial dimensions, 30 coefficient-only maps, two packed maps and aliases.
Warp contributes **75 actual FP64 2D geometry-product reverse gradchecks** under
its five corrections, skipped in FP32. Independent scalar-loss and weighted
checks cover every dimension, scheme and correction, unusual/short fields,
inactive packed components and three-step feedback. Sparse/duplicate/empty rows,
four codecs, strided data, exact deterministic repeats, no-Warp native search,
aliases, topology lifetime, empty populations and nondefault-stream capture/replay
pass.

Field-only relaunches retain bound/correction reverse across all dimensions,
including packed fields and empty tangent bundles. Geometry products freeze
bounds and preserve unused state-aware zero dependencies. The explicit first
reverse is detached and second forward rejection matches Warp. No general
functional/batched transform or row-chunk AD claim; no supported path is deferred.

The singular Hessian replay and normalized-vector custom adjoints remain matched.
Finite ill-conditioned B/gradB bars use expanded-path `gamma(256)` roundoff bounds.
A new **90-digit 2D curl coefficient oracle** checks native and Warp separately;
strict nonparallel 3D boundary reverse also matches Warp gradient composition.
Exact-zero cross-sum identities are checked separately in both backends using
`gamma(256)` bounds from individual scalar-gradient-axis Jacobian magnitudes.
Smooth gradchecks and all NaN/Inf category checks remain strict. All three affected
GPU units pass alternate-toolchain compile checks. The inherited field object's
empty Ninja record remains explicit, covered by a fresh compiler dependency
snapshot and object hash; other active records are valid.

Accepted Balsara Gresho curl, Monaghan divergence, Inutsuka gradient/density,
PESPH interpolation and two-material CRKSPH volume controls pass in both precisions
on both devices. Simulation qualifies primal only; no timing claim. Exact commands,
source/runtime/library hashes and receipts: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-curl-explicit-reverse-ad-20261107-r1/receipt.json`.

**NEXT: core Laplacian explicit-JVP reverse**, then covariance and remaining
CRK/polynomial preparation. Foundations: **7/13 fully complete; 5 native core
partial rows remain.**

## Divergence explicit-product reverse closure — 7 November 2026

Core checkpoint: **`20e6937`**. Divergence is fully closed again. Its compiled
explicit-JVP reverse differentiates geometry/support, vector or packed fields,
mass/density or supplied volumes, CRK A/B/gradA/gradB, renormalization and
supplied directions. Native extensions retain both contractions, consistency,
grad-h primary states, 1D scalars and coefficient-only products. The kernel
pullback is shared with gradient; both owners are requalified. Physical-row
CSR/CSC ownership preserves deterministic reductions without floating atomics.

Direct consistency weights avoid an unused reference-density division in the
reverse trace. The new regression checks finite reverse at zero reference
density both with supplied volumes (an independent density role) and without
volumes (direct mass/query-density weights). No supported path is deferred.

Field-only products retain bound/correction reverse, including packed fields,
either contraction, consistency and empty correction-tangent bundles. Geometry
products freeze bounds and retain unused state-aware zero dependencies. The
first reverse is detached and second forward remains unsupported, as verified
against Warp. No general functional/batched transform or row-chunk AD claim.

**Qualification:** broad CPU 9,482 / GPU 9,498 passes; combined parity FP32 10,269 / FP64 10,465 per device; five accepted primal controls pass. Native checks include **115 actual FP64
full-product reverse gradchecks per device**: all 15 kernels under six correction
configurations, eight packed 2D/3D contraction/consistency maps, 15 coefficient-
only maps, aliases and a 1D scalar map. Warp contributes **75 actual FP64**
gradchecks under its five supported geometry-correction configurations; these
skip FP32. Scalar-loss and weighted independent equations, sparse/duplicate/
empty rows, four codecs, strided data, exact deterministic repeats, no-Warp
native search, topology lifetime, empty populations, nondefault-stream capture/
replay and three-step product-feedback toys pass.

Boundary checks retain the shared Hessian replay and normalized-vector adjoint
conventions. Finite ill-conditioned B/gradB coefficient bars use expanded-path
`gamma(256)` allowances, with both backends separately checked against a
**90-digit oracle**. Smooth gradchecks and NaN/Inf categories remain strict.
Both affected GPU units pass the alternate-toolchain compile check. The inherited
field object's empty Ninja dependency record is explicitly covered by a fresh
compiler dependency snapshot and object hash; other active records are valid.

Earlier density, interpolation, gradient and CRK volume owners are requalified.
Accepted Monaghan divergence, Inutsuka gradient/density, PESPH interpolation and
two-material CRKSPH volume controls pass in both precisions on both devices.
Simulation qualifies primal only; no timing claim. Exact commands, source/runtime/
library hashes, final receipts and ancillary probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-divergence-explicit-reverse-ad-20261107-r1/receipt.json`.

**NEXT: core curl explicit-JVP reverse**, then Laplacian, covariance and remaining
CRK/polynomial preparation. Foundations: **6/13 fully complete; 6 native core
partial rows remain.**

## Gradient explicit-product reverse closure — 7 November 2026

Core checkpoint: **`91e65eb`**. Gradient is fully closed again. Its compiled
explicit-JVP reverse covers geometry/support, scalar or packed fields,
mass/density or supplied volumes, CRK A/B/gradA/gradB, renormalization and all
supplied directions. Native reference-grad-h weights, packed 2D/3D fields,
coefficient-only products and shared-role aliases qualify too. Bounded traces
within each pair differentiate coefficient/correction algebra and the explicit
Hessian/support-gradient product; owned CSR/CSC rows retain deterministic
reductions without floating atomics.

Pure field-only products retain ordinary bound/correction reverse. Geometry
products freeze bounds and preserve unread state dependencies. Empty correction-
tangent bundles retain the field-only route, and supplied density directions
retain zero gradients when an unused density primal is absent. Shared
interpolation regressions close those cases too. Coefficient-only products
continue to avoid an unneeded overflowing Hessian and retain their first reverse.

Near the origin the reference reverse replays the Hessian pre-overwrite
diagonal and retains its input dependency through the in-place assignment;
its normalized-vector custom adjoint also applies. Those conventions are
matched separately from smooth finite differences. Kernel-gradient
normalization order is preserved for corrected coefficient products.

**Finite cancellation check:** B/gradB bars can subtract contributions around
`1e13` to leave results around `1e-3`. Their boundary comparisons use expanded
positive path sums with a conservative `gamma(256)` roundoff allowance. Native
and Warp bars are separately checked against a **90-digit oracle**. This is
finite roundoff qualification, not bitwise identity: smooth gradchecks and
NaN/Inf category matching remain strict. Every supported derivative path is
implemented; none is deferred or rejected to obtain completion.

**Qualification:** broad CPU **8,778** / GPU **8,792** passes; combined gradient,
interpolation, density and CRK volume parity per device **FP32 7,255 passes /
121 FP64-only skips**, **FP64 7,376 passes**. Native explicit-product checks
include **108 actual FP64 gradcheck cases per device**; Warp contributes **75**
for its five correction configurations. Independent scalar-loss/weighted tests
cover all dimensions, four schemes and arbitrary field axes. Sparse/duplicate/
empty rows and populations, four codecs, strided views, exact deterministic
repeats, native no-Warp search, aliases, topology lifetime, nondefault-stream
capture/replay and three-step product-feedback toys pass.

Accepted Inutsuka gradient/density, PESPH interpolation and two-material CRKSPH
volume controls pass in both precisions on both devices; simulation qualifies
primal only. No timing claim. The affected GPU unit compiles with the alternate
toolchain, without a hardware-execution claim. The inherited field object's
empty Ninja header record remains explicit and is covered by a fresh compiler
dependency snapshot plus object hash; all other active records are valid.

Exact commands, source/runtime/library hashes, final receipts and ancillary
probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-gradient-explicit-reverse-ad-20261107-r1/receipt.json`. Ordinary reverse/classic dual boundaries and
the explicit reverse's detached output remain as documented; no second forward,
general functional/batched transform or row-chunk AD is claimed.

**NEXT: core divergence explicit-JVP reverse**, then curl, Laplacian and
covariance before CRK moments/density and polynomial moments/RHS.
Foundations: **5/13 fully complete; 7 native core partial rows remain.**

## Interpolation explicit-product reverse closure — 7 November 2026

Core checkpoint: **`76ac882`**. Interpolation is fully closed again, including
its separate explicit JVP's first reverse. Compiled owned CSR/CSC rows track
geometry/support, fields, derived or supplied volumes and every active direction.
The native CRK geometry/coefficient extension is closed too. Packed fields use
bounded blocks, preserving arbitrary trailing axes and deterministic ownership.

Two reference routes have deliberately different contracts. A pure field-only
JVP relaunches ordinary interpolation and retains bounds and CRK reverse. The
geometry launcher freezes bounds, omits query-density metadata and retains an
unread query-mass zero gradient. Supplied volumes leave reference mass/density
state dependencies present with zero bars. Sole-input and ignored-forward
metadata tests verify these distinctions. Query-field fallback and shared-state
aliases qualify too.

Actual native FP64 gradchecks cover all 15 kernels with/without volumes and CRK.
Thirty actual Warp FP64 checks cover its raw geometry product. The public Warp
interface has no interpolation CRK geometry product; that native extension is
checked against independent Torch equations and supported raw Warp products
composed with Torch CRK polynomials. A packed-reference adapter explicitly
flattens fields before the raw helper and restores the output axes, retaining
its gradient shape chain. Scalar-loss and weighted-cotangent checks are separate. The first FP64 GPU run
exposed 12 tiny-separation viscosity support-bar mismatches. Matching the taped
field-direction/primal-field pullback order preserves the required FMA operands;
all viscosity boundaries and the complete final selections then pass.

**Qualification:** broad CPU **8,445** / GPU **8,457** passes; interpolation,
density and CRK volume parity per device **FP32 4,619 passes / 46 FP64-only skips**,
**FP64 4,665 passes**. Eight boundary separations, max-support ties, six supports,
all directions and dimensions 1–3 qualify. Four CSR codecs, sparse/duplicate/empty
rows and populations, strided views, exact repeated determinism, no-Warp search,
aliases, topology lifetime and nondefault-stream capture/replay pass. Three-step
product-feedback toys check reverse composition. Accepted PESPH interpolation,
Inutsuka density and two-material CRKSPH volume controls pass in both precisions
on both devices; simulation qualifies primal only. No timing claim.

Density and volume are requalified after sharing the value-product kernel.
All three affected GPU units compile with the alternate toolchain; no hardware
execution claim. The existing field unit's empty Ninja dependency record is
covered explicitly by a fresh compiler dependency snapshot and object hash;
all other active records are nonempty and valid. Exact commands, runtime,
source/library hashes, passing receipts and ancillary probes are retained at
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-interpolate-explicit-reverse-ad-20261107-r1/receipt.json`.

Ordinary reverse and classic dual products retain their existing first-order
boundaries. The explicit product supports a first reverse, whose output remains
detached; no second forward registration, functional/batched or row-chunk AD is
claimed. These inherited boundaries are distinct from the completed new reverse.

**NEXT: core gradient reverse-over-explicit-JVP**, then divergence, curl,
Laplacian and covariance before CRK moments/density and polynomial moments/RHS.
Foundations: **4/13 fully complete; 8 native core partial rows remain.**

## Density explicit-JVP reverse closure — 7 November 2026

Core checkpoint: **`eaf9c8c`**. Density is fully closed again: the previously
qualified ordinary map now has a separate compiled reverse for its explicit
JVP, `sum(dm_j * W_ij + m_j * dW_ij)`. It differentiates positions, supports,
reference masses and all five position/support/mass direction roles. All 15
kernels, dimensions 1–3, six support modes and operation directions qualify.
The explicit launcher freezes bounds and omits state-density metadata; its
unread query mass retains a zero gradient, exactly matching Warp. Ordinary
bounds remain differentiable and ordinary ignored-density metadata retains
its established zero gradients. No supported path is dropped.

Native owned CSR/CSC kernels provide deterministic reverse-over-JVP. Independent
Torch equations and actual FP64 native/Warp gradchecks cover scalar-loss and
weighted reverse, mass/direction cross terms and aliases. Sparse/duplicate/empty
rows and populations, four codecs, strided views, no-Warp search, topology
lifetime and GPU current-stream capture/replay pass. Shared support/value reverse
helpers preserve the separately taped singular arithmetic and custom gradient
Hessian. CRK volume is fully requalified after sharing those helpers.

**Qualification:** broad CPU **8,339** / GPU **8,349** passes; combined density
and volume reference parity per device **FP32 1,946 passes / 16 FP64-only skips**,
**FP64 1,962 passes**. Fifteen actual Warp FP64 explicit-product gradchecks
qualify the new G badge; FP32 oracle cases do not. Accepted Inutsuka density and
two-material CRKSPH volume controls pass in all four device/precision selections.
Simulation qualifies primal only; no timing claim. A focused final CPU owner/API
selection also passes. Both changed GPU units compile with the alternate
toolchain, without a hardware-execution claim.

Ordinary reverse remains detached, and the reverse of the explicit product is
first-order too. The explicit reference has no second forward registration;
an inactive-dual probe also reaches a Torch internal assertion inside Warp.
The temporary inactive-dual acceptance experiment was removed. These inherited
unsupported paths are separate from the now-qualified reverse-over-JVP.

Immutable receipt, exact commands, source/runtime/library hashes and ancillary
probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-density-explicit-reverse-ad-20261106-r1/receipt.json`. The inherited field cache unit retains an
empty Ninja dependency record despite its prior full rebuild; a fresh compiler
dependency snapshot and object hash are explicit, rather than claiming that
cache record is complete. All other active records are nonempty and valid.

**NEXT: core interpolation reverse-over-explicit-JVP**, then the remaining five
reopened SPH operators before CRK moments/density and polynomial moments/RHS.
Foundations: **3/13 fully complete; 9 native core partial rows remain.**

## CRK volume closure and core AD scope correction — 6 November 2026

Core checkpoint: **`9a0095b`**. CRK volume now completes all reference-supported
paths: ordinary primal and backward/VJP, plus the explicit Gather geometry JVP
and its own reverse through positions, supports, direction tensors and supplied
apparent volumes. Native additionally supports ordinary classic dual JVP.
All 15 kernels, dimensions 1–3, six support schemes, operation directions,
calibration and native search/grid rebuilding qualify. Unread state masses and
densities retain zero gradients. The explicit API freezes domain bounds,
matching its reference launcher; its ordinary counterpart tracks them.

The explicit JVP uses the caller's supplied volumes. Query masks bypass these
values, including Inf/NaN. Native owned CSR/CSC kernels provide deterministic
ordinary and explicit-product reverse. Sparse duplicate/empty/strided storage,
four codecs, aliases, topology lifetime and current-stream capture/replay pass.
Literal support/power reverse arithmetic preserves singular viscosity
cancellation; Gaussian reciprocal-adjoint overflow retains reference NaNs.
Those boundary checks are separate from finite-difference differentiability.

**Qualification:** broad CPU **8,298** / GPU **8,307** passes; reference parity
per device **FP32 606 passes / 1 FP64-only skip**, **FP64 607 passes**. Actual
FP64 gradcheck covers ordinary reverse/forward and reverse-over-explicit-JVP
for all kernels, including direction/supplied-volume inputs. Dedicated Warp
FP64 checks cover both APIs. Three accepted two-material CRKSPH Sod steps
exercise nonzero volume preparation inside every integration evaluation;
isolated Warp controls match native in all four device/precision selections.
Simulation qualifies primal only. No timing claim is made.

**Correction to prior completion status:** a direct seven-owner audit proved
that Warp supports reverse-over-explicit-JVP for density, interpolation,
gradient, divergence, curl, Laplacian and covariance, while native rejects it.
Their existing first-order results remain qualified, but those seven steps are
**REOPENED**, and their native JVP cells are partial. Ordinary taped reverse
being detached does not imply the separate explicit JVP is not differentiable.
This is required port work, not an inherited limitation or deferred feature.
**NEXT: core density**, then the other six reopened operators in their original
order. Position-HVP retains its independently qualified fixed-geometry higher
AD. CRK moments/density and polynomial moments/RHS follow the reopened set.

Immutable evidence, exact commands, source/runtime/library hashes, the direct
scope audit and ancillary superseded probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-crk-volume-ad-20261106-r1/receipt.json`.
Final GPU qualification uses a fresh cache with the inherited field object's
missing dependency record repaired. The dependency audit records every active object; the freshly rebuilt field
unit still has an empty Ninja dependency record, so its independent compiler
dependency snapshot and object hash are retained explicitly. Both changed GPU sources compile with the
alternate toolchain; no hardware execution claim is made for that toolchain.

## Density position-HVP block closure — 6 November 2026

Core checkpoint: **`a301a0f`**. All 15 kernels, six support enums, operation
directions and dimensions 1–3 qualify the explicit position block. It excludes
equal global IDs, even for separate populations; omitted reference vectors are
zero, including self populations. Reference mass and supplied vectors support
backward/VJP, classic JVP, higher derivatives and batched seeds. Geometry,
supports and bounds remain fixed constants. Their requires-grad and forward-dual
metadata is accepted and ignored, matching Warp rather than rejected.

Ordinary first-order products use compiled owned CSR/CSC kernels. Higher
products and legacy batched VJPs/forward-Jacobian seeds compose fixed native
pair Hessians with Torch, matching the reference helper's design. No Warp launch
or CPU transfer enters the native path. Actual FP64 reverse/forward gradcheck
and gradgradcheck cover all kernels; nonlinear third derivatives, vectorized
Hessians and mixed forward/reverse products pass. General torch.func transforms
and direct vmap remain reference unsupported. This helper's geometric Hessians
are fixed; it does not provide general density double backward. The compiled
CPU/GPU implementation uses the existing Torch extension; no framework-free
standalone HVP entry point exists.

Canonical Hessians preserve raw spline cancellation and singular nonfinites.
KernelMeanSymmetric retains the reference helper's maximum-support Hessian;
SuperSymmetric averages. Nine separations cover origin/clamp/cutoff and one-sided
support behavior, using reference arithmetic checks at singular points.
Sparse prefixes/gaps, duplicate edges, empty rows/populations, floating and
integer strides, four ID/offset codecs, self aliases and translation nullspace
pass. Shared CSC construction now normalizes strided integer views while cache
tokens still track original borrowed arrays. Eager row chunks preserve global
self IDs and discard frozen metadata; their shared AD/capture limits remain
inherited. GPU stream capture/replay covers ordinary, higher, batched and dual
products after mass/vector/geometry data changes.

Broad core: **CPU 8,223 / CUDA 8,231 passes**. Reference parity per device:
**FP32 1,605 passes / 15 FP64-only skips; FP64 1,620 passes**. The dedicated
FP64 reference tests alone qualify Warp gradcheck badges. Two maintained manual
Warp-shifter Hessian/symmetry controls pass on each device. Three accepted TGV
steps use the maintained automatic implicit shifter as its documented drop-in
replacement, exact-Hessian GMRES capped at four iterations, and small deterministic
jitter. Nonzero block calls occur in every shifting solve; isolated direct Warp
controls match native in all four device/precision selections. Simulation
qualifies primal only. No timing claim is made.

Immutable receipt, exact commands, source/runtime/library hashes and ancillary
failed/superseded probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-density-position-block-ad-20261106-r1/receipt.json`.
Native matrix derivative **G/T**, primal **T/S**. **NEXT: CRK volume preparation
— Foundations step 9.**

## Core covariance closure — 6 November 2026

Core checkpoint: **`10c0d8b`**. All 15 kernels, six support enums and operation
directions close matrix primal, backward/VJP and JVP in 1D–3D, plain/corrected.
Products include positions/supports, periodic bounds, mass/reference density or
supplied volumes, query CRK A/B/spatial gradients and query renormalization.
The public wrapper retains zero grad-h AD dependencies even when unused omegas
are the sole differentiable inputs (state, tuple and tensor bundles). Query
volume is the fallback reference volume when no separate reference volume
is supplied. Fields, query density, grad-h and coefficient-scheme flags are unread.

Counted outputs test corrected kernel-value positivity; integer counts remain
nondifferentiable and ignore renormalization. Negative/zero A, counts with reverse
and dual products, and count changes during graph replay are checked. The raw and
corrected primals now share the canonical clamped vector gradient. Boundary
qualification retains spline cancellation and singular viscosity arithmetic.
Shared mixed-partial scalar products round separately before addition to match
Warp; the four previously closed force owners receive **2,004 additional
boundary checks per device/precision selection**. Singular points carry reference
arithmetic tests rather than smooth-gradcheck claims.

Torch reverse owns deterministic CSR query/CSC reference rows, including plain
covariance. Sparse/duplicate/empty topology, strided tensors, aliases, sole unused
roles, native search/grid rebuilding, calibration, topology mutation and graph
capture/replay pass. Classic duals carry bound directions; the explicit API has
no bound-tangent argument. Higher/functional/batched/row-chunk limits remain
inherited first-order scope. Warp public covariance JVP retains its narrower
correction/query-volume interface; corrected geometry parity composes its supported
scalar Gradient JVP with the covariance outer-product identity. Standalone retains
its uncorrected scatter-adjoint ABI, without correction/JVP entry points.

Broad core: **CPU 8,158 / CUDA 8,165 passes**. Covariance reference parity:
**906 checks per CPU/GPU FP32/FP64 selection**. Standalone: **CPU 906 /
CUDA 892 passes**, 40 expected skips each, plus **5/7 CTests**. Three
accepted eager Sun2017 delta-SPH dam-break steps match isolated direct Warp
covariance control in all four selections, with nonzero calls in each accepted
step. The fixture uses the existing legacy runner and disables graph/pipeline
outputs. Simulation qualifies primal only; three-step feedback qualifies toy AD.
The periodic TGV probe made no covariance calls and does not qualify this row.
No timing claim is made.

Immutable receipt, exact commands, source/runtime/library hashes and ancillary
failed/superseded probes: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-covariance-ad-20261106-r1/receipt.json`.
Native matrix derivative **G/T**, primal **T/S**. **NEXT: density position-HVP
block — Foundations step 8.**

## Core Laplacian closure — 6 November 2026

Core checkpoint: **`b37d463`**. All 15 kernels, four estimators, six support enums,
operation directions and four coefficient schemes close primal, backward/VJP and
JVP. Products cover positions/supports, periodic bounds, both fields, mass/density
or supplied volumes, query CRK spatial coefficients, both omega roles and query
renormalization. Naive ignores CRK/renormalization. Query volumes provide the
reference fallback only when a separate reference volume is absent.

Arbitrary nonempty query/reference field axes preserve their public flattened
contract when their widths match. Dot requires width divisible by D. The positive
filter writes only the first D components; remaining lanes and their products are
zero. Static spatial loops fix a reproduced Warp reverse bug in that filter,
confirmed with finite differences across dimensions, packed fields and estimators.
The obsolete Dot warning was removed: its existing projection helper passes the
current scalar/vector/packed reverse checks.

Numerical boundary checks retain near-origin raw spline cancellation, canonical
vector-gradient singularities, one-sided-support zero initialization, separate
Dot contribution loops and Naive's clamped analytic-JVP direction. Naive taped
reverse keeps quotient/power overflow separate from its analytic JVP. Singular
points carry reference-arithmetic tests rather than smooth-gradcheck claims.

Field/coefficient-only directions hold the force kernel fixed, avoiding a
singular Hessian read. Twelve shared regressions cover gradient, divergence,
curl and Laplacian. Torch reverse owns CSR query/CSC reference rows without floating atomics. Sparse,
duplicate and empty topology, aliases, strided tensors, sole ignored/omega roles,
native search/grid rebuilding, calibration, topology lifetime and current-stream
graph replay pass. Higher/functional/batched/row-chunk limits remain inherited
first-order scope. Classic duals carry omega/bound directions; the explicit API
has no omega-tangent argument. Warp's explicit JVP retains its narrower scope.
Standalone keeps its uncorrected scalar/vector/matrix scatter-adjoint ABI and all
kernels/estimators, without a correction/JVP interface.

Final broad core: **CPU 8,094 / CUDA 8,100 passes** (kernel primitive and corrected
remaining-operator suites included). Reference parity: **2,111 passes for each
CPU/GPU FP32/FP64 selection**. Standalone: **CPU 891 / CUDA 877 passes**, 40 expected
skips each, plus **5/7 CTests**. Three accepted wave-equation steps match an isolated
direct Warp-Laplacian control in all four selections. The fixture uses the legacy
runner, disables damping and normalizes legacy fields to the selected precision.
Simulation qualifies primal only; three-step feedback qualifies toy AD. No timing
claim is made.

Immutable receipt, exact reproduction commands, runtime/source/library hashes and
ancillary failed/superseded controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-laplacian-ad-20261106-r1/receipt.json`.
The final runtime wrapper is `/tmp/warpsph-laplacian-python-r5.sh`; its GPU
cache has verified header dependency records, and the loaded library hash matches
the receipt. Earlier stale-cache probes are retained but do not qualify the row.
Native matrix derivative **G/T**, primal **T/S**. **NEXT: core covariance —
Foundations step 7.**

## Core curl closure — 6 November 2026

Core checkpoint: **`16bb38b`**. Curl closes all 15 kernels, six support
enums, directions and four schemes in FP32/FP64 and 1D–3D. Native products
include geometry/bounds, fields, mass/density or explicit volumes, query CRK
A/B/gradA/gradB, both omega roles and renormalization. Query-volume fallback
and unread zero roles are preserved.

Defined packed layouts retain the reference's flattened behavior: in 3D three
groups of `floor(field_elements / 3)` are crossed and any remainder stays zero,
including scalar/short zero fields. The 2D output drops the final field axis,
and its historical loop fills `floor(output_elements / 2) + 1` components from
two adjacent groups. Remaining output components stay zero. Native bounded
blocks preserve that convention. Layouts whose reference loop would read past
the supplied field are rejected before launch, rather than reading out of bounds.

The 1D primal/JVP are zero, while taped reverse preserves inherited singular
geometry nonfinites, including viscosity self-pairs. Raw cross products now
multiply each gradient component before subtraction, preserving singular cutoff
NaN/Inf behavior. Reverse follows Warp's 3D assignment order, explicitly rounded device products
and CPU scalar contribution rounding, so tiny-pair Hessians and singular weights cannot amplify
artificial cancellation residuals. Shared force Hessians and max-support tie
conventions remain unchanged.

Torch reverse is deterministic CSR/CSC with no floating atomics. Sparse/duplicate/
empty topology, aliases, noncontiguous inputs, sole omega dependencies, native
search/grid rebuilding, calibration, topology lifetime, first-order guards and
current-stream graph replay pass. Standalone C++ retains its uncorrected
scalar/vector/matrix scatter-adjoint ABI with all kernels; no correction/JVP API.
Warp explicit geometry curl JVP retains its 2D-vector, non-grad-h scope. Native
classic dual/explicit extensions cover defined 1D/3D/packed products; 3D boundary
checks also compose supported scalar Warp-gradient JVPs. Higher/functional/
batched/row-chunk limits remain inherited first-order reference scope.

Final broad core: **CPU 4,701 passed / 90 skips; CUDA 4,706 passed / 88 skips**.
Reference parity: **494 passed for each CPU/GPU FP32/FP64 selection**. All-kernel
reverse/forward gradcheck, independent full coefficient equations, explicit JVP
and three-step feedback AD pass. Standalone: **CPU 831 / CUDA 817 passed**, 40
expected skips each, plus **5/7 CTests**. Three accepted Monaghan/Balsara Gresho
steps count nonzero 2D curl in the limiter and match an isolated direct Warp-curl
control on each device/precision. These four simulation controls qualify primal
only; feedback is toy AD. No timing claim is made.

Immutable receipt, exact reproduction commands, runtime/source/library hashes,
failed/superseded numerical and fixture controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-curl-ad-20261106-r1/receipt.json`.
Native matrix derivative **G/T**, primal **T/S**. **NEXT: core Laplacian —
Foundations step 6.**

## Core divergence closure — 6 November 2026

Core checkpoint: **`93fbe73`**. Divergence closes all 15 kernels, six
support enums, directions, four schemes, both contraction axes and consistency
in FP32/FP64 and 1D–3D. Arbitrary nonempty packed field axes preserve the
uncontracted output shape through bounded compiled blocks. Products cover
geometry/bounds, fields, mass/density or supplied volumes, query CRK
A/B/gradA/gradB, both omega roles and renormalization.

Consistency without supplied volumes uses `mass_j / density_i` directly,
matching the reference even when unused reference density is zero. Explicit
volumes use `volume_j * density_j / density_i`; symmetric weighting remains
unchanged. Reverse/JVP controls cover these zero-density roles. Query-volume
fallback/unread roles and sole-trainable query/reference omega are checked.

Torch reverse is deterministic CSR/CSC with no floating atomics. Aliases,
noncontiguous tensors/search, sparse/duplicate/empty CSR, native search/grid
rebuilding, calibration, topology lifetime, first-order guards and current-stream
capture/replay are qualified. Framework-free C++ retains its uncorrected
scalar/vector/matrix scatter adjoint ABI and now covers all kernels. It exposes
no correction or JVP API. Shared custom regularized gradient-Hessian and boundary
conventions are retained. Native dual/explicit products cover packed contractions
and consistency; Warp explicit geometry JVP retains its inherited ordinary-vector,
non-consistent, non-grad-h scope. Reverse remains detached and first-order;
functional/batched transforms and row-chunk AD remain inherited unsupported paths.

Final broad core: **CPU 4,629 passed / 90 skips; CUDA 4,633 passed / 88 skips**.
Reference parity: **334 passed for each CPU/GPU FP32/FP64 selection**. Actual
all-kernel reverse/forward gradcheck, independent complete coefficient equations,
explicit JVP and three-step feedback AD pass. Standalone: **CPU 816 / CUDA 802
passed**, 40 expected skips each, plus **5/7 CTests**. Three accepted Monaghan
Sod steps count divergence inside each actual step and match an isolated direct
Warp-divergence control on each device/precision. These four simulation controls
qualify primal only; feedback products qualify toy AD. No timing claim is made.

Immutable receipt, exact reproduction commands, runtime/source/library hashes and
failed/superseded fixture controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-divergence-ad-20261106-r1/receipt.json`.
Native matrix derivative **G/T**, primal **T/S**. **NEXT: core curl — Foundations
step 5.**

## Core gradient closure — 6 November 2026

Core checkpoint: **`5e87def`**. Native gradient closes primal, backward/VJP
and JVP for all 15 kernels, six support enums, directions and four gradient
schemes in FP32/FP64 and 1D–3D. Plain/volume weights, query CRK
A/B/gradA/gradB, reference omega, renormalization, geometry/bounds and arbitrary
nonempty packed fields carry complete first-order products. Unread roles retain
zero products. Sole-trainable reference omega now requests CSC ownership.

Torch reverse is deterministic CSR/CSC; noncontiguous inputs, aliases, sparse
and empty topology, native search/grid rebuilding, calibration, topology lifetime
and fixed-CSR capture/replay are checked. Framework-free C++ scalar/vector/matrix
adjoints cover all kernels through the existing scatter API; that ABI exposes
no correction or JVP entry point. Native classic dual and explicit JVP paths
retain their documented API roles. Higher-order and functional-transform limits
are inherited first-order reference contracts, rather than newly introduced
restrictions.

The shared force primitive preserves Warp's custom regularized gradient Hessian,
self/tiny/cutoff behavior, singular nonfinites and reverse/JVP max-support tie
conventions. B8 raw GPU cancellation requires the first positive product's FMA
ordering; direct reference boundary controls protect it. Shared primitives also
serve other operators, whose rows remain partial until individually qualified.
Query-volume fallback and unread-volume handling now preserve unequal-population
reference behavior for both gradient and interpolation, including reverse and
native JVP controls against the supported reference-volume role.

Final broad core suite: **CPU 4,544 passed / 90 skips; CUDA 4,547 passed / 88
skips**. Reference parity: **296 passed for each CPU/GPU FP32/FP64 selection**.
All-kernel reverse/forward gradcheck, independent equations, weighted VJP/JVP
identities, corrected explicit JVP and three-step feedback AD pass. Standalone:
**CPU 801 / CUDA 787 passed**, 40 expected skips each, plus **5/7 CTests**.
Frontend affected selection: **CPU 53 passed / 2 skips; CUDA 55 passed**;
separate FP64 gradient accepted-step controls pass once per device. Three
accepted Inutsuka Sod steps qualify primal simulation use only; feedback AD
is toy evidence. No timing claim is made.

Immutable receipt, exact reproduction commands, runtime/source/library hashes
and intermediate controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-gradient-ad-20261106-r2/receipt.json`.
The earlier r1 archive attempt is incomplete and retained; r2 is authoritative.
Matrix: native derivative **G/T**, primal **T/S**. **NEXT: core divergence —
Foundations step 4.**

## Core interpolation closure — 6 November 2026

Core checkpoint: **`67a7c62`**. Interpolation now has native primal,
backward/VJP and JVP coverage for all 15 kernels, six support enums and every
operation direction in FP32/FP64 and 1D–3D. Plain mass/density weights,
explicit reference volumes (including the query-volume fallback), query CRK
$A,B$, positions, supports, fields and periodic bounds differentiate.
Arbitrary nonempty packed field axes are flattened into bounded native launch
blocks and restored. Unused particle/correction roles retain zero products;
query/reference and shared field/volume aliases accumulate their physical roles.
The fast uncorrected primal is retained.

Torch reverse uses deterministic query CSR/reference CSC ownership without
floating atomics or per-edge Jacobians. Noncontiguous inputs and native
search, supplied Warp-grid rebuilding, sparse prefixes/gaps/duplicates, empty
rows/populations, integer widths, topology lifetime, normalization calibration
and changed-input fixed-CSR CUDA capture/replay are qualified. Raw registered
and framework-free C++ interpolation adjoints now accept all 15 kernels and
use the shared Warp-compatible value pullback. The standalone ABI retains its
declared uncorrected scalar/vector/matrix interface and scatter/accumulation
policy; it exposes no JVP/correction API. Matrix C++/CUDA JVP cells describe
compiled native products orchestrated through Torch.

Products match Warp's first-order scope: taped reverse is detached even with
`create_graph=True`; functional transforms and row-chunk AD remain inherited
unsupported paths. Native also supports classic forward duals, periodic-bound
products and explicit CRK-coefficient JVPs. Warp's public explicit JVP has its
own support/CRK/unused-role restrictions. Singular values, rounded-origin
reverse derivatives and separate reverse/JVP maximum-support ties are retained.
Gradcheck uses differentiable fixtures; direct parity checks boundaries.

Focused native checks: **78 CPU / 79 CUDA**. Final reference parity:
**263 passes in each CPU/GPU FP32/FP64 selection**, covering all kernels in
plain/CRK 1D–3D scalar fixtures plus dedicated packed-field controls. Native
all-kernel reverse/forward gradcheck also rotates packed widths, supports and
dimensions. Independent equations, scalar-backward, weighted VJP and three-step
interpolation-feedback AD pass. Field/corrected/wrapper integration:
**CPU 3,184 / CUDA 3,185 passes** (70/68 expected skips). Affected core
regressions: **CPU 1,364 / CUDA 1,420 passes**, 20 skips each; CUDA includes
packed-dispatch regression checks. Standalone: **CPU 786 / CUDA 772 passes**,
40 skips each, plus **5 CPU / 7 CUDA CTests**. Changed GPU units compile under
the alternate compiler gate. Frontend compatibility: **CPU 52 passes / 2
skips, CUDA 54 passes**. Three accepted pressure-entropy PESPH Sod steps with
NonlocalThermal/ThermalEnergy count interpolation inside each step and match
an isolated Warp-interpolation control on CPU/GPU in both precisions. These
are **primal simulation checks**; the feedback products are toy AD evidence.

Immutable receipt, source/library hashes, exact reproduction commands and raw
intermediate/superseded controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-interpolate-ad-20261106-r1/receipt.json`.
The matrix row now has G/T derivative and T/S primal qualification for native
CPU/CUDA. **NEXT: core gradient — Foundations step 3.**

## Core density closure — 6 November 2026

Core checkpoint: **`3c5856e`**. Density now has native first-order backward/VJP
and JVP coverage for all 15 kernels, all six support enums and every operation
direction in FP32/FP64 and 1D–3D. Used positions, supports, reference masses and
periodic bounds differentiate; unused particle masses/densities retain zero
products. Query/reference aliases and noncontiguous floating inputs are checked.
The Torch-facing reverse uses deterministic query CSR/reference CSC ownership,
without floating atomics or per-edge Jacobians. Sparse prefixes/gaps, duplicate
edges, empty rows/populations, independent integer widths, topology lifetime,
native auto-search and Warp-grid rebuilding are qualified. Direct density
normalization calibration is preserved. Primal, reverse and JVP capture/replay
uses changed inputs on the caller's stream.

The lower registered and framework-free C++ adjoints now use the same
Warp-compatible value pullback and accept the previously rejected four kernel
families. Their existing scatter/accumulation API is preserved; deterministic
CSR/CSC ownership describes the Torch-facing bridge. Framework-free CPU/CUDA
regressions and CTest gates pass. The changed GPU units compile for gfx942.

Reference probes confirm detached first-order reverse with `create_graph=True`,
unsupported functional/legacy batched transforms and inherited row-chunk AD
limits. Native retains these reference bounds, and adds classic forward duals.
The reference's viscosity self singularity, adhesion outer-cutoff reverse NaNs,
rounded origin-clamp derivatives and different reverse/JVP maximum-support tie
conventions are reproduced rather than silently smoothed. Gradcheck/adjoint
identities use differentiable inputs; independent Warp parity checks the edge
conventions separately.

Evidence: **40 CPU / 41 CUDA** focused native passes (CPU deselects its one CUDA
capture test); **212 parity passes in each of four CPU/GPU FP32/FP64 selections**.
All-kernel reverse/forward gradcheck, independent equations and three-step
feedback AD pass. Affected core regression selection: **CPU 1,286 / CUDA 1,287
passes, 20 expected skips each**. Standalone: **CPU 771 / CUDA 757 passes,
40 skips each**, with **5 CPU / 7 CUDA CTests**. Frontend compatibility selection:
**CPU 51 passes / 2 device skips, CUDA 53 passes**. The real Inutsuka Sod case
counts density calls within three accepted steps and matches an isolated
Warp-density control on CPU/GPU in both precisions. Those are **primal simulation
checks**; the density-feedback AD check is a toy problem.

Raw results, failed intermediate controls, runtime and library/source hashes,
reference probes and reproduction records are retained at
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-core-density-ad-20261106-r1/receipt.json`.
The matrix now presents **one backward/VJP column**, preserving both validation
views in cell details. A merged validation color requires both views; primal
simulation evidence remains separate. Nine matrix-generator checks pass.
**NEXT: core interpolation**, before advancing to another Foundations substep.

## Frontend/core capability matrix — 6 November 2026

Open the [colored matrix](docs/operator_capabilities/index.html),
[Markdown table](docs/operator_capabilities/README.md),
[CSV](docs/operator_capabilities/matrix.csv) or
[complete source/evidence data](docs/operator_capabilities/matrix.json).
Categories include core SPH, CRK, adaptive support, diffusion, pressure,
boundaries, reconstruction, linear algebra, search/topology and PESPH.

Current numerical source pins: frontend `6917176` (density implementation
`dc0ff42` plus native auto-search closure), core `5d18fd7` (Covariance explicit-product and shared classic-tangent reverse closure, following Laplacian `e04d766`, curl `f906ff4`, divergence `20e6937`, gradient `91e65eb`, interpolation `76ac882` and density `eaf9c8c`, following CRK volume `9a0095b` and position-HVP `a301a0f` and covariance `10c0d8b`, Laplacian `b37d463`, curl `16bb38b`, divergence `93fbe73`, gradient `5e87def`, interpolation `67a7c62` and density `3c5856e`). Implementation and
the maintained matrix generator live in
`/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH`, paired with
`/tmp/warpsph-native-frontend-core`, on `codex/native-frontend-operators`.
The main checkout receives a documentation snapshot only.

Each backend has primal, **backward/VJP** and JVP cells. Backward/VJP shares
one reverse implementation; its details retain scalar and weighted checks.
**Blue G** means actual gradcheck, **amber T** means toy/oracle/finite-difference
checks and **green S** means accepted simulation steps. Badges retain all tiers;
colors are per backend/mode, and primal simulation checks do not qualify AD.
Weighted autograd VJP does
not imply universal `torch.func.vjp` support. Click cells for exact tested scope,
higher-order limits, selectors, outcomes and source routes. Red is missing
native port work; gray distinguishes unsupported reference behavior,
discrete/not-applicable AD and declared-but-unchecked paths. Shared Torch
rules and partial input/kernel/policy coverage have explicit labels.

The AST inventory covers frontend **100 kernels / 184 helpers** and core
**83 kernels / 418 helpers or custom adjoints**. Nested/factory and serial/tiled
launch variants are enumerated under their operator row. All 785 decorated
source definitions have hashes. New unmapped kernels fail generation rather
than disappearing from the table. The maintained generator and compact
reviewed qualification/evidence files are committed; documentation generation
does not import numerical packages or depend on external run directories.

Fresh evidence: frontend CPU **540 passed / 3 skips**, CUDA **543 passed**;
core CPU **1,153 passed / 21 skips / 1 deselected**, CUDA **1,155 passed / 20 skips**;
Warp gradcheck canaries **18 passed** and JVP/reference-role checks **177 passed**;
PESPH baseline CPU/CUDA **8 each**, Warp FP64 CPU **10 passed**. These are
qualification checks, not performance timings. Eight generator checks guard
backend/mode/precision separation, source ownership, evidence selectors and
source-change detection. Generated artifact consistency and browser filtering,
cell details and helper inventory checks pass. Raw campaign receipts remain at
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/operator-capability-matrix-20261106-r1/receipt.json`.

The 43 red native AD rows are remaining port work. A passing primal suite or a
passing unsupported-path rejection test does not close them. Existing partial
core contracts and shared Torch rules remain visible rather than being counted
as unrestricted compiled derivative support.

## CRK material-density derivative closure — 6 November 2026

Both `sameMaterial` and `massReplacement` now have native first-order backward,
weighted VJP and joint JVP products. Products cover query/reference positions,
scatter supports, reference masses/volumes, cross-material query masses,
periodic bounds and query A/B coefficients. Unused particle/correction fields
retain zero gradients. Native CPU and GPU share the ratio/pair equations;
reverse products use ordinary atomic accumulation or ordered traversal in
deterministic mode. Scratch storage does not scale with the number of edges.

The reference reverse products are detached even with `create_graph=True`;
functional JVP/VJP and legacy batched reverse calls fail in the probe. Native
matches its first-order reverse contract, adds a JVP and modern batching, and
rejects unsupported higher products explicitly. Supplied CSR, independently
wide index/offset types, unused prefixes, empty rows/populations, zero
denominators, aliased/noncontiguous inputs and per-linearization auto-search
are qualified. A supplied Warp grid is rebuilt in original population order. Auto-search
explicitly selects the native core even in a mixed-backend process; the
regression forbids Warp launches through primal, reverse and JVP search calls.
Caller-stream capture/replay covers primal, VJP and JVP with changed inputs.

Reverse and forward `gradcheck` pass for both policies in 1D–3D. Existing sharp
contact and full factor-pipeline finite-difference checks pass. Three accepted
steps of the real two-material Sod case match the reference for both policies
on CPU/GPU in FP32/FP64, with native density dispatch counted. These are primal
simulation checks; simulation gradients are not claimed. The two-gas initial
state now uses the positions' dtype for its density/pressure constants, fixing
an FP64 bootstrap mismatch in the existing case without changing FP32 values.

Affected FP32 selection: **CPU 314 passed / 6 device skips; CUDA 306 passed**
(the CPU selection additionally runs 14 existing material-density physics
checks). FP64: **CPU 300 passed / 6 skips; CUDA 306 passed**. The new density
suite contains 50 CPU passes / 2 device skips and 52 CUDA passes. The changed
CRK units compile for gfx942. No performance claim is added. Source/library
hashes, exact commands, reference capability probe, runtime and intermediate
failures are retained under
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-crk-density-ad-20261106-r2/receipt.json`.

The CRK material-density gap is closed. Other frontend families still have
primal-only adapters; the requested cross-repository capability matrix makes
those remaining paths explicit before choosing another operator.

## CRK coefficient derivative closure — 6 November 2026

The frontend `computeCRKTerms` selector now uses its native coefficient solve
for inference and AD. The old `requires_grad` bypass into the shared Torch
primal is removed. Native first-order VJP/JVP cover all six moment fields in
1D–3D; explicit analytic product rules retain the reference's higher derivatives.
The small general pseudoinverse and reusable product rules live in core. They
retain nonsymmetric matrix perturbations, repeated singular values and the
reference's selected-rank convention without differentiating singular vectors.
Rank and limiter switches retain the reference's discrete branch semantics.

The audit also found that the old native and Warp inference kernels omitted
the shared Torch reference's scale-relative Schur limiter. Both now return the
identity correction for degenerate augmented systems and nonfinite Schur
complements, consistently with AD. Neighbor/determinant fallback rows produce
zero products without reading inactive NaN fields into the coefficient algebra.

Modern and legacy batching, empty batches/populations, shared/noncontiguous
inputs, classic/functional forward AD, Hessians and third derivatives pass.
A regression forbids Torch coefficient/pinv primals and Warp launches during
native AD. Native coefficient-to-force VJP parity and joint-JVP adjoint checks
pass in all three dimensions. Current-stream graph capture/replay includes
primal, reverse, forward and second-order products, including changed inputs.

Affected coefficient/CRK force/energy/real-state suites: **CPU 250 passed / 12
device skips; CUDA 262 passed**, independently in FP32 and FP64 bootstraps.
The focused coefficient suite has 57 CPU passes / 1 device skip and 58 CUDA
passes. Core's promoted general product rules have 12 passes per device.
Four full CRK eager/graph/list-exhaustion recovery controls pass. The changed
CRK module compiles for gfx942; runtime coverage remains unchanged. No new
performance claim is made. Source/library hashes, commands, runtime, passing
results and failed intermediate controls are retained in
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-crk-terms-ad-20261106-r1/receipt.json`.

**Next required operator: CRK material-density ratios.** Its native adapter
still rejects gradients. Close both policies' reference-supported derivative
and execution contracts before continuing the remaining-family audit. The
core's separate factor/JVP APIs retain their existing shared Torch coefficient
composition; this increment closes the frontend coefficient operator.

## CRK force and compatible-energy derivative closure — 6 November 2026

Force, raw heating, direct compatible rate, expanded energy partition and
retained-work reduction now close their individual derivative contracts. Force
products cover both populations' positions/supports, periodic bounds, masses,
densities, volumes, CRK coefficients, velocities/Jacobians, optional sound speeds,
viscosity switches, pressures and query renormalization matrices. Direct work
also covers global half/final velocities, dt and material-gamma lookup. Expanded
partition products cover all six energy schemes, retained pair accelerations,
energies, dt and gamma. Masks, supplied CSR address widths, unused capacity,
empty rows/populations, aliasing and noncontiguous inputs retain their contracts.

**Force, direct work and expanded partition are first-order operators:** their
Warp VJPs are detached even with `create_graph=True`, and their specs have no
registered JVP. Native provides first-order VJP and JVP, modern batching and
explicit higher-order errors. This is inherited scope, not deferred native AD.
The direct work buffer's ancillary in-place writes are outside the returned-rate
autograd graph in both backends. Differentiation routing continues to use the
expanded work path, which is now qualified too. Row-chunk AD and legacy batched
force/partition products remain inherited unsupported modes. Public force keeps
its supplied-adjacency requirement.

**The retained-work reducer retains higher derivatives.** Its ordinary and
entropy-weighted reference paths use Torch for AD. Native first-order VJP/JVP
run in the shared CPU/GPU implementation; higher-order and legacy batched
products differentiate explicit analytic product rules, without replaying the
reference primal. Gradcheck, gradgradcheck, Hessian products, third derivatives,
functional/classic JVP, jacrev/jacfwd and batched products pass. Higher products
honor live CSR offsets, including unused prefixes, reordered rows and shared
edge storage. Both force → half-velocity → direct-rate and force → partition →
retained-work → rate derivative compositions match the reference.

The numerical pair equations remain shared between primal and product paths.
The core now owns the bounded pair-local AD arithmetic and Warp-compatible
kernel Jacobian. Compatibility distinguishes the automatic clamp derivative of
kernel values from the custom gradient Hessian, including sub-ulp separations,
spline cancellation/evaluation order, periodic wrap cuts and coincident pairs.
The native-only normalization rejection is removed; positive-divergence remains
irrelevant to these reference force equations. Gaussian normalization still
inherits the shared lattice-helper failure; Gaussian without calibration passes.
Ordinary reverse accumulation uses core atomics; deterministic mode uses ordered
traversal. The GPU compiler stack-limit failure was repaired by reducing the
conservative local trace workspace; all changed CRK/expanded-work units compile
for gfx942. No new runtime-device qualification or AD performance claim is made.

Final affected FP32 suites: **CPU 449 passed / 11 device skips; CUDA 460 passed**.
FP64 suites: **CPU 314 passed / 7 device skips; CUDA 321 passed**. Twenty
shared-work/restart/differentiation-routing controls pass on each device; four
full CRK eager/graph/list-exhaustion recovery controls pass. Capture tests now
finalize prior Warp allocations before capture and suspend cyclic GC during the
test, avoiding unrelated Warp device finalizers in Torch capture. New caller-
stream tests explicitly order their default-stream input producers. Failed
controls are retained with the final passing results.

Numerical core: `8799573`; frontend base: `3b4126d`. Exact final source/library
hashes, commands, runtime, XML and failure history are retained under
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/native-crk-ad-20261106-r1/`.
No other frontend family or full-simulation AD matrix is promoted by this
operator qualification. The next task is the remaining-family capability audit.

## Fused Owen derivative closure — 6 November 2026

The local lookup/update/clamp operator is complete for its reference-supported
CPU/CUDA contracts. First-order row VJP/JVP calculations run in the shared native
CPU/CUDA/HIP implementation. Table-knot/value accumulation and shared bound/target
reductions use Torch. Higher derivatives and legacy autograd batched products use
explicit differentiable analytic product rules; modern `torch.func` batching
slices batches before native calls. These are derivative rules, not a replay of
the Torch primal. Search indices remain discrete. All seven floating inputs
retain gradients, including table casts and a tensor target. AD table columns
bypass the inference cache, preventing retained graphs and stale dual tangents.

CPU: 112 passed / 3 expected device skips. CUDA: all 115 focused Owen/controller/
support tests pass. This includes gradcheck, gradgradcheck, classic and functional
forward/reverse composition, mixed FP32/FP64, finite differences, adjoint identity,
Hessians/third derivatives, noncontiguous/empty inputs, deterministic reductions,
exceptional arithmetic, knot ties, clamp-boundary conventions, saved-tensor
mutation checks, repeated table backward and three-update derivative recurrence.
Native product dispatch is asserted. CUDA derivative caller-stream capture/replay
passes with Warp launches forbidden. Four full CRK eager/graph/list-recovery
checks also pass after the shared primal refactor. All three adaptive-support
units compile for HIP gfx942; AMD runtime remains unqualified.

The primal refactor also preserves Torch propagation of NaN clamp bounds and
removes the old native-only scalar-target rejection: zero, negative and nonfinite
scalar targets follow the reference arithmetic. No
new speed claim or timing measurement accompanies this AD change; the earlier
clean-device timings below remain pinned to their original implementation.
CUDA functional checks ran alongside an unrelated ACSPH simulation.
Evidence and exact source/library hashes:
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/native-owen-ad-20261106-r2/`.
Reproduce with `tests/test_nativeOwenAD.py`, `tests/test_nativeOwenController.py`,
`tests/test_nativeSupportOperators.py`, then the graph/recovery selections in
`tests/test_crkGraph.py`, using the recorded host warp environment.

**Continuation:** support-moment first-order closure now passes below, including
the full Owen grid solve. The distinct omega contract is now closed too. CRK force/work has since closed above; continue with operator capability audit before another optimization.

## Owen support-moment derivative closure — 6 November 2026

Both ordinary moments and the material-weighted/tabulated variants now have
native first-order VJP and JVP paths. Continuous inputs are query/reference
positions and supports, periodic domain bounds, cross-material masses/densities
and the selected quadratic-gradient coefficients. Search, material IDs, table
segment selection and masks remain discrete. Explicit CSR and borrowed-grid
storage are saved with each linearization; automatically built CSR is resolved
inside the autograd boundary, so classic and functional JVP do not send wrapped
tensors into raw search kernels. Batched automatic searches retain each slice's
own CSR. Supplied topology mutation is detected before backward.

The first-order contract is established from the reference itself: Warp VJPs
return detached tensors even with `create_graph=True`, and its moment spec has
no registered JVP. Native adds JVP, modern `jacrev`/`jacfwd`/`vmap`, and explicit
higher-order errors. It does not claim higher derivatives. Legacy batched
autograd and row-chunk AD remain inherited unsupported modes. This differs from
the fused pointwise controller, whose reference-supported higher derivatives
were implemented in the preceding increment.

The native products reuse core radial values/derivatives and shared CSR/grid
traversal. The reference's custom near-origin gradient Hessian and safe-norm
adjoint are preserved. In particular, a self-only gradient moment in 2D/3D
retains the reference's singular-root NaN support gradients and stopped position
gradients, including unused-output behavior. No smoothing or numerical repair
is introduced. Ordinary VJP accumulation uses the core atomics; Torch's
deterministic mode selects ordered native traversal. JVP is row-owned. AD calls
cache the two primal sums; inference retains its existing two-output traversal.

Validation: affected FP32 suites have **202 CPU passes / 6 expected skips** and
**208 CUDA passes**. The final FP64 moment suite has **67 CPU passes / 2 skips**
and **69 CUDA passes**, including numerical reverse/forward gradcheck. Tests cover
all kernel families, all six support modes, masks, calibration, weighted/table
VJP and JVP, both polynomial absolute-value signs, independent Wendland equations,
finite differences and adjoint identities. Noncontiguous fields, both ID/offset
widths, duplicate/prefixed CSR, empty populations/rows, topology mutation,
deterministic reductions, fixed and automatically built topology, and caller
stream/graph replay pass. Graph checks assert actual native VJP/JVP dispatch
and forbid Warp launches. Full three-iteration Owen grid solves pass first-order
VJP parity against Warp and native JVP adjoint checks, weighted and unweighted.
The four existing full CRK eager/graph/recovery controls pass as well.

Evidence, commands, runtime and exact source/library hashes are retained under
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/native-owen-moments-ad-20261106-r1/`.
No new timing claim accompanies this AD change; functional CUDA validation ran
alongside the existing unrelated simulation.

**Continuation:** the separate omega operator is now closed below. Its tests
also repair the moment max-support tie branch and retain the reference wrapper
zero gradients for unused inputs. CRK force/work remains next.

## Grad-h omega derivative closure — 6 November 2026

Omega now has native first-order VJP/JVP for query/reference positions and
supports, reference mass, query density and periodic domain bounds. It reuses
the qualified CSR/grid traversal, per-forward discrete topology and deterministic
accumulation policy. Native pair products differentiate dW/dh with core radial
values and derivatives. KernelMeanSymmetric omega uses maximum pair support;
only SuperSymmetric averages the two dW/dh evaluations, matching the reference.

Exact support ties revealed that Warp's max adjoint chooses the right argument.
The native omega and ordinary moment max branches now preserve that convention,
with explicit regression checks. Unused particle/correction fields retain the
reference wrapper's zero gradients and tangents, including calls where only
unused inputs require gradients. Those zero links use empty Torch sums, never
input values, so they cannot introduce `0*NaN` contamination or copy unused data.
Physical first-order products remain native. The reference omega VJP is verified
to return detached tensors with `create_graph=True`; it has no registered JVP.
Native adds first-order JVP and modern batched transforms. Higher derivatives,
legacy batched autograd and row-chunk AD retain their inherited limits.

The affected FP32 suites pass **256 CPU checks / 8 expected device skips** and
**264 CUDA checks**. Final FP64 moment/omega suites pass **121 CPU checks / 4
skips** and **125 CUDA checks**, including numerical forward/reverse gradcheck.
Tests cover all kernels, dimensions and support modes, masking, calibration,
exact max ties, independent Wendland equations, finite differences, adjoint
identities, empty rows/populations, both address widths, noncontiguous fields,
mutation guards, deterministic accumulation, automatic topology and modern
batching. Native-only caller-stream graph replay passes for CSR and borrowed
grids. The real two-iteration Monaghan Newton solve, including summation density
and omega, passes VJP parity against the Warp omega control and a native JVP
adjoint check. The weighted/unweighted full Owen solve checks and all four CRK
eager/graph/recovery controls also pass at this checkpoint.

Evidence, runtime, exact sources/libraries and commands:
`$WARPSPH_DEVELOPMENT_ROOT/core/experiments/native-omega-ad-20261106-r1/`.
These are functional checks; no new timing claim is made.

**Next: CRK force/work.** Its native derivative paths are still missing. Finish
that operator's existing reference-supported paths and tests before advancing
to another operator or optimization.

## Operator completion decision — 6 November 2026

The user requires finishing and testing each operator's existing primal and
derivative contracts before proceeding. Earlier primal-only completion and
blanket AD deferral labels are superseded. Preserve inherited reference limits;
implement and test new native gaps. Backward/VJP, JVP and supported higher-order
checks belong to the operator's completion gate, with CPU/CUDA precision,
applicable graph/chunk/stream behavior and a meaningful integration check.
No numerical implementation or AD support is changed by this tracking correction.

## Owen controller continuation — 5 November 2026

The next pointwise increment now fuses ordinary lattice/shell Owen lookup,
relaxation and support clamping in one module-owned CPU/CUDA/HIP operation.
Native support moments feed it directly. The reference lookup remains available
through the Warp frontend selection; custom/Hermite and verbose controllers
retain their existing Torch composition. Backend defaults are unchanged.

The binary search preserves right-biased ties and endpoint clamping. Lookup
arithmetic is FP64, rounded through the moment dtype and then support dtype.
Cached FP64 columns track public table identity and mutation versions; inference
tables are not cached. Global min/max, convergence freezing, peak-support
coverage, grid-outgrown flags and retry/history policy remain in Python.
At this historical checkpoint native reverse/JVP requests rejected explicitly;
the 6 November derivative closure above supersedes that local restriction.

Focused FP32 CUDA qualification passes 106 cases, covering the new controller,
support operators, clamps, CRK energy/work and checkpoint continuation. The
selected FP64 CPU suite passes with expected device/reference skips. The new
oracle also exercises all FP32/FP64 moment/support dtype combinations, ties,
out-of-range and nonfinite moments, empty arrays and table mutation. Caller
stream/graph replay and complete multi-iteration CRK steps pass. The existing
peak-coverage regression now intercepts the shared controller update hook, so
its grow-then-shrink/renewal invariant also exercises native routing. All three
adaptive-support GPU units compile for HIP gfx942; this is compile-only coverage.

Matched 4,096-particle CRK controls (two repetitions, 10 warmup + 40 accepted
steps, fixed native moments/forces/search) show +0.07% median step change with
one CPU thread and -0.39% with four threads. The one-thread paired changes range
from -0.57% to +0.72%; no CPU speedup is established. An unrelated GPU simulation
was active during these CPU calls. Initial states/order/clocks match; final
fields pass the existing 3e-6 / 3e-7 bounds. No tolerance changed.

The clean-GPU comparison is complete: three ordinary repetitions per size,
10 warmup + 40 measured accepted steps per call, alternating reference/native
order. Both sides select native moments, forces and neighborhoods; only the
pointwise controller changes. The numerical implementation is frontend
`844be8b`, paired numerical core `77dd7a9`; core plot checkpoint `d1a44e8` adds
separate `Adaptive support` and `Neighbor search` categories. CPU calls used
the same numerical sources before the checkpoint; source patches and exact
libraries are retained independently. Existing profile results are preserved.

| Particles | Reference controller [ms] | Fused controller [ms] | Step-time reduction |
| --- | ---: | ---: | ---: |
| 4,096 | 2.857 | 2.518 | 11.8% |
| 65,536 | 3.084 | 2.674 | 13.3% |
| 262,144 | 8.028 | 7.909 | 1.5% |

Values are medians of three ordinary integrator/layout step medians, not total
runner wall time. Paired reductions span 9.5–14.5%, 6.4–14.9%, and 1.5–2.2%
respectively; keep the raw variation rather than treating these as precise
cross-workload speedups. No concurrent CPU benchmark campaign ran during GPU
timing; each GPU call waited for an empty compute-process list before launch.

All 16 native/reference pairs pass unchanged 3e-6 / 3e-7 field bounds, exact
initial states, particle order and accepted clocks. All six ordinary/profile
initial and final state comparisons are bit-identical. Natural list rebuilds
at measured step IDs 32 (64K) and 16/33/49 (256K) match on both controllers.
They produce 81/83 support calls rather than the steady-window assumption of
80; actual existing dispatch counts match, and the fused update runs once per
support moment call. No Warp launches occur in either profile. The initial
fixed-count validator failure is a corrected analysis assumption, with raw
runs unchanged. Per-step samples and separate rebuild classifications are kept.

The four existing full CRK eager/graph and out-of-list recovery checks also
pass after timing, including bit-identical graph/eager fields. Support-region
Torch/Python elapsed costs fall from 0.822/0.685/0.441 to
0.421/0.382/0.208 ms at the three sizes. These separately instrumented stream
intervals include submission gaps and are not kernel-active time. Global
reductions and continuation policy still use Torch/Python; fusion of those
reductions remains a later measured increment.

Fresh evidence is under external `core/experiments/native-owen-controller-20261105-r1/`;
reproduction sources are in the research repository under
`experiments/frontend-operators/owen-controller-20261105/`. Read
`analysis-final.json`, `profile-and-rebuild-checks.json`, `checkpoint-receipt.json`
and the protocol for results, exact sources/libraries and scope. No full
trajectory collection was added by this timing campaign.

Status, 5 November 2026: implemented on `codex/native-frontend-operators` from
frontend `00061ed` / core `2f9fc64`. All 100 audited kernel definitions now have
native primal routes. See [the coverage and qualification ledger](docs/native_frontend_operators.md)
for current contracts, source pins, measurements and retained failures.

The subsequent [native neighborhood integration](docs/native_neighborhood_2026_11_05.md)
adds explicit per-call core search dispatch, bounded native chunk collection,
capturable native fixed-grid keys and search-producer checkpoint metadata.
Periodic delta/delta+/DFSPH lifecycle controls pass on CPU/CUDA with no Warp RHS
launches. Existing search defaults are preserved; the default IISPH relaxation
stress remains an explicit shared-numerics limit. Matched CSR/1/2/4-chunk
performance is complete: native GPU CSR builds are 2.28–2.34× faster, while
steady CUDA step gains are modest (0–4% CSR); CPU CSR steps improve 6–10%
with up to a 1.7% rebuild regression retained. In-place graph snapshot ownership
is repaired. These neighborhood-only ratios fix native numerical operators on
both sides and do not replace the earlier whole-backend comparisons.

Next-session benchmark handoff: [the retained 4K/64K/256K scheme matrix and
resume notes](docs/native_scheme_size_profile_2026_11_05.md#resume-here-in-the-next-session).
All 48 size/method cells are recorded with figures, commands and source/library
receipts. CRK's blue bar includes the still-Torch Owen support controller;
separate it from neighbor search before optimizing that chain. No further runs
are pending from this session.

Current checkpoint: [documented primal routes are a merge candidate](docs/native_frontend_merge_candidate_2026_11_05.md).
The two implementation defects found in the compressible screen are repaired
(`229e7b0`, `869c615`); all 30 screened native scenes now complete. No blanket
native-AD or fully-native-whole-solver qualification is implied.

The subsequent numerical continuation completes all 142 supported compressible
matrix cells and the separate 13-cell NonlocalThermal entropy row. All affected
PESPH rows use the final `8c878ac` / core `ec98cc0` numerical pair; unchanged
operator rows retain their qualified pins. Matched CPU/CUDA CSR/1/2/4-chunk
performance is complete, with one-core meshless regressions retained. Shared
entropy defects and the excluded unstable IISPH timing window stay explicit.
The full fluid scene matrix remains incomplete. The chronological checkpoints
below describe earlier evidence, not the current compressible coverage count.

The 5 November fluid continuation completes the full Sun delta+ row: eight
supported original-resolution cases on native-both and fresh all-Warp, with
seven unsupported slots retained. All 16 calls pass completion, finite-state,
mass and actual-dispatch checks. See [the full row and measured-reference
scores](docs/delta_plus_fluid_matrix_2026_11_05.md). The user accepted this native
row on 5 November: keep the implementation. Sloshing has a lower experimental
pressure-trace error and visually reduced late oscillations. Attribution of
remaining backend differences is retained as non-blocking NS-10; no universal
accuracy claim follows. The wider fluid matrix is still incomplete.

The subsequent [plain DFSPH row](docs/dfsph_fluid_matrix_2026_11_05.md), using
`df_np_cd` and excluding VD+PS, completes all 13 supported CUDA cells on both
backends (26 fresh calls); the two Couette slots remain unsupported. Finite-state,
mass, order, timestep and actual-dispatch checks pass without tolerance changes.
Impact-derived differences remain explicit. Analytic hydrostatics has 1,777 native
versus 60 Warp CD-budget steps despite a lower native rest-state score; NS-11/12
retain budget and impact attribution separately. Other fluid rows remain incomplete.

The [DFSPH iteration investigation](docs/dfsph_iteration_investigation_2026_11_05.md)
identifies a shared source-sign warm-start amplifier and truncated-solve feedback,
with no general native iteration increase. Common-input pairs have identical
iteration counts; full t=4 unchanged-tolerance ceiling controls remove all caps
and align mean work (75.22925 / 75.22825). Production solver settings stay unchanged;
rejected warm-start shortcuts and further formulation work remain in NS-11.

The completed eight-hour compressible numerical investigation is recorded in
[the concise compressible continuation](docs/compressible_soundness_2026_11_05.md).
Numerical sensitivity and shared formulation research remain recorded separately in
[the numerical sensitivity follow-up](docs/numerical_sensitivity_followup.md).
They do not replace native qualification or waive unexplained native failures.
Historical ACSPH trajectories are contextual evidence, not a main parity target.

Current acceptance follows [the native triage criteria](docs/native_backend_acceptance.md):
fix execution failures first, investigate material discrepancies for implementation
bugs second, then assess merge readiness. Historical particle-field gates remain
diagnostics, not exact-match release requirements. Small derived-metric drift and
detailed numerical stability remain a separate follow-up.

Latest main-track increments: CRK reverse-radius repair `61969fb`, current-stage
launch/recovery test repairs `ef9d46f`, bounded fixed-grid/Liu graph repair
`1fdf3a7`, and Liu mass-derivative rejection `baec36d`. The expanded audit passes
724 CPU cases (18 skipped) and 742 CUDA cases. These checks and the fresh wave
controls do not complete the full fluid/compressible scene matrix. The ledger
records the remaining scene/harness and graph-route qualification work.

Subsequent increments repair inner-RHS graph ownership of wall-load outputs
(`e95c1b8`, `096d306`), including legacy reconstruction and caller streams.
Six unchanged nx96 TaylorCouette 500-step controls pass; native-both and fresh
all-Warp also complete the original 125,000-step t=25 row. The long endpoint
field gate remains failed despite sub-percent aggregate differences; it is
recorded separately from the repaired runtime corruption. The 48-run isolated
characteristic-speed campaign verifies exact outputs and reports CPU -0.39%
to +0.27%, CUDA -0.34% to +0.88% measured wall-cost changes. Full matrix
completion is still outstanding. Wide supplied-CSR
addressing is qualified with actual CPU/CUDA high references and offsets,
including vector/tensor flattening and bounded mapped storage (`4391090`,
paired core `7ae2692`). Search keeps its existing limits. Bootstrap precision
and dynamic-dimension repairs are `dd57b79` / paired core `e14cc90`.

The next two analytic hydrostatic rows also complete their original t=4 calls
on native-both and fresh all-Warp. Their endpoint gates remain failed and
projection cap counts are retained. Identical-state step controls isolate a
near-zero source warm-start sign amplifier and a density-source amplification;
independent row oracles and causal controls are documented as NS-06 on the
separate sensitivity track. No production method, tolerance or lane-policy
change was made to force these controls to agree. Continue the remaining
fluid/compressible rows from the primary ledger; the full matrix is incomplete.

A subsequent 26.8-minute fresh CUDA compressible screen completes all 30 Warp
controls and 28 native controls. Twelve comparable endpoint gates pass and
sixteen fail; native 1D Sod PESPH-E/A initialization fails its support constraint.
See [the short results table](docs/native_compressible_screen_2026_11_04.md)
for actual metric differences and remaining main-track failures. No solver,
iteration-budget or numerical-tolerance change was made during this screen.

The remainder preserves the original 3 November implementation handoff. Its
starting checkpoints and requested gates describe the baseline, not current
completion or a blanket fully native solver qualification.

## Objective and starting point

Port remaining frontend Warp numerical operations to native C++ CPU and
CUDA/HIP GPU implementations, following the integrated core's architecture and
measurement setup. Reuse existing native core operations before adding new
ones. Preserve numerical methods, public results, integrator semantics and
particle/neighbor identities. Begin with CPU and one GPU; distributed scaling
and index-width performance tuning follow numerical qualification.

Start from current main in a fresh `codex/native-frontend-operators` frontend
worktree. Create a paired core worktree only where shared infrastructure changes
are necessary. Do not resume the old `/tmp/warpsph-native-071` source pair:
its source pins predate the native-core merge and current performance fixes.
The permanent native-backend worktree is also not the current main baseline.

Checkpoint source pins before this handoff commit:

| Repository | Commit |
| --- | --- |
| Frontend source/gallery checkpoint | `f3c8bb9` |
| Core | `2f9fc64` |
| Integrators | `33df9b9` |
| Plotting | `05caeb3` |
| Remote | `f2dbd2f` |
| Local benchmark research | `9458e44` |

Core already has standard operators, CRK preparation, polynomial sums,
meshless primals/closure, owned-row traversal and native search. The frontend
remains mixed. `WARPSPHCORE_OPERATORS=native` selects core operators; it does
not establish that frontend force/work, diffusion or reconstruction is native.
Read current code and the newer owned-row reports: the earlier native 0.7.1
integration report's rejection of chunked native operators was superseded.

## Implementation structure

Follow the module-owned pattern in
`../warpSPHCore/src/warpSPHCore/crk/native`: Python adapters `nt_<operation>.py`,
`native/sources.json`, and `csrc_<operation>/` translation units. Put shared
pair physics in templated headers, using the core's query/reference, field,
kernel, neighborhood and execution abstractions. CPU and GPU traversal should
consume the same interaction/accumulator definitions. Keep Torch binding and
validation separate from numerical interaction code.

Relevant reusable core infrastructure:

- `src/warpSPHCore/native/csrc/execution/` for traversal, field access,
  CSR views, CPU/GPU execution and cooperative reductions.
- `src/warpSPHCore/native/_row_dispatch.py` for launch records and explicit
  query/reference/chunk/row-start roles, including owned-row output exchange.
- `src/warpSPHCore/native/_sources.py` for manifest discovery and source
  digests; discovery explicitly supports frontend `modules/crk/native`.
- `src/warpSPHCore/native/_build.py` and `_loader.py` for the existing
  build/loading conventions, include paths, streams and HIP source preparation.
- Core CMake, packaging manifests and native tests for portable CPU builds,
  CUDA/HIP separation and installed/prebuilt versus development builds.

Inventory decorators and their reachable helpers, not only `wp_*.py` filenames.
The present static inventory finds 100 `@wp.kernel` definitions in 65 frontend
files, including factories; many important kernels live in `accel.py`,
`work.py`, `flux.py` and similar modules. Classify reachable production kernels,
tests/helpers, already-native calls and genuinely backend-specific interfaces.

Use explicit backend selection. Partial mixed execution is valid during the
port but must be reported as mixed with actual dispatch counts. An unsupported
explicit native request must not silently run Warp. Preserve existing AD/JVP
contracts or report unsupported derivatives explicitly; primal parity alone
does not qualify differentiable simulations. Do not change the default backend
as an incidental part of a kernel conversion.

## Ordered work packages

1. Establish module build/dispatch scaffolding and an operator coverage table.
   Port a complete CRK acceleration/work family first, sharing pair physics
   between the force and compatible-work sweeps. Start with
   `modules/crk/{accel,work,terms,partition,materialDensity}.py` and the
   corresponding `modules/compSPH` work storage/reduction paths. Preserve
   entropy partition, half-velocity estimates, retained pair work, material
   options, wall/control variants and stage energy budgets.
2. Port deltaSPH density diffusion, velocity dissipation and pressure force:
   `modules/deltaSPH/{wp_densityDelta,wp_viscosityDelta,updates}.py`,
   `modules/pressure`, and their shared dissipation/reconstruction helpers.
   Retain masks, pressure signs, correction choices and boundary contributions.
3. Route MFM/MFV geometry and rates through existing native core APIs wherever
   equivalent. Port frontend-specific material-aware flux, limiter, primitive
   updates and timestep/retry policies in `modules/meshless` and
   `modules/reconstruction`. Core flux alone does not cover the frontend's
   material/device-timestep variants. Preserve conservation, mass caps, closure
   tolerances and retry behavior.
4. Port adaptive-support and shifting families, then remaining EOS, shock,
   dissipation, projection, surface-detection and boundary/ghost kernels in
   measured cost order. Include kernels in sampling/evaluation and inline
   factories in the coverage audit. Preserve support-change-triggered neighbor
   rebuilds and ghost-to-boundary relations.
5. Close complete solver routes, build/package coverage and the remaining
   supported execution/derivative contracts. Record unported APIs explicitly.
   Commit each coherent qualified family instead of one monolithic port.

The first session should deliver the inventory/scaffolding and a qualified
CRK force/work conversion with operator and complete-step measurements, then
continue through the ordered families as time allows.

## Particle ordering, integration and addressing

Keep RHS results in input particle order. Preserve the established continuation
and accepted-step finalization protocol for topology/permutation updates. A
trial evaluation, RK stage or implicit/JFNK perturbation must not mutate the
accepted state's layout behind the integrator. Test repeated RHS evaluation,
rejected steps, topology adoption, UID export order and checkpoint/restart.

Separate GPU ownership from storage capacity. Multi-GPU owned ranges and their
exchange dependencies remain necessary even if native buffers no longer need
Warp's signed-int32 array-extent splits. The current planner packs storage
chunks first and assigns them to owners afterward; simply increasing its
budget can leave owners empty. Ownership-first partitioning is separate work.

Native execution can remove Warp-specific extent limits, but audit every
layer: Python validators, counts/prefix scans, CSR views, retained pair
buffers, flattened vector indexing, pointer arithmetic, launch dimensions and
grid-stride loops. Use wide counts/offset arithmetic where required. Particle
IDs and edge offsets are different widths; int32 IDs may remain appropriate
with int64 edge offsets. Available memory and other API limits still apply.
Do not claim large-neighborhood support from a dtype declaration alone.

Preserve the existing bounded/owned-row route while qualifying a full native
wide-offset CSR route. The present CRK128 one-chunk restriction is the shared
policy's conservative three-scalar-per-edge guard, not proof that native
hardware cannot store that list. Removing unnecessary guards and comparing
wide CSR against 32-bit chunks are follow-up gates; index-width tuning must
not delay the numerical port or silently narrow native arithmetic.

## Correctness gates

For each family, compare native outputs with the existing Warp reference and
independent small analytical/Torch oracles where available. Cover applicable
dimensions, FP32/FP64, empty/masked rows, distinct/equal populations, supports,
materials and boundary cases. Check exact particle/index relationships and
finite outputs; use existing numerical tolerances without relaxing them to
pass a conversion. Different reductions need tolerance-based physics checks.

Exercise CPU and CUDA, full CSR and 1/2/4 owned storage chunks, input/Morton
order where supported, retained-list/rebuild cases, non-default streams and
the relevant graph/AD contract. Keep expensive Cartesian coverage selective.
Test dependent force/work and complete accepted trajectories, conservation,
retries and restarts rather than only isolated pair formulas. Keep known
projection precision failures recorded instead of reclassifying them as passes.

Compile HIP using the core's supported toolchain path. Without an AMD device,
report compile-only coverage; it is not ROCm runtime qualification. Keep any
unsupported graph, distributed or derivative combinations explicit.

## Reuse the measurement setup

Read `../warpSPHCore/docs/regression/native_frontend_stages_2026_11_03.md`
and the newer core merge/owned-row reports. The measured CRK acceleration/work
and delta diffusion/pressure stages dominate the remaining mixed simulation.
Use maintained core tools:

- `scripts/benchmarks/bench_backends.py` and `native/`: standalone work versus
  completed Torch/public-call cost, allocation/reuse and CPU/GPU measurements.
- `bench_simulations.py --stage-profile`, `stage_timing.py` and
  `plot_simulation_stages.py`: exclusive frontend stage/engine costs plus
  matched uninstrumented controls. Do not sum nested inclusive ranges.
- `bench_chunking.py`: identical fixed neighbor lists, exact per-row ID checks,
  CSR/1/2/4 chunks and existing numerical output validation.
- Frontend `benchmarks/performance/{run,steps,analyze}.py`: complete accepted
  steps, separate RHS/profile runs and recorded compute flags/source pins.

Measure CPU first (one thread, matched threads, then native thread scaling),
then one GPU. Record affinity and actual native threading; Torch's thread
count does not guarantee a native kernel's parallelism. Exclude compilation
and setup, warm relevant rebuild paths, retain raw repetitions and distinguish
ordinary steps, rebuild steps and cold-start effects. CUDA event intervals
include host gaps; kernel-active time needs separate profiling. Run GPU timing
sequentially without concurrent CPU benchmark campaigns.

The newest few-chunk study uses Warp 1.19 via
`PYTHONPATH=/tmp/warpsph-bench-warp119` in the existing `warp` Python environment,
FP32, input order/eager, Torch threads4 and affinity `0,1,4,5`. Earlier core
stage results used other pinned settings, including Warp 1.17; establish fresh
matched baselines rather than combine their absolute timings. Compare the same
physical EOS/support/Verlet choices across resolutions; in particular pin
delta's sound speed rather than let requested timestep change the physics.

The few-chunk result changes priorities: MFV128 scalar full-step overhead was
about 3-7% in the longer control; current topology-selected cooperative defaults
still cost about 35%. Fixed-list scalar gradient/CRK factors at 128 cubed were
within 3% of CSR with 1/2/4 chunks. Large native workloads need their own launch
policy measurements; do not transfer Warp's 32-lane small-chunk default.
Operator batching and further Warp lane tuning are deferred for now.

Retain source/compiler/runtime pins, build flags, precision, physical fixture,
actual degree/chunk layouts, raw wall/event samples and actual backend dispatch.
Use the existing UID-ordered saved-state comparisons. Label mixed execution,
instrumentation overhead and unsupported combinations. Report regressions too;
native implementation alone does not establish a speedup.

## Evidence and checkpoint discipline

Existing evidence under `/home/lu26029/dev/warpSPHDevelopment/core/experiments/`:
`native-frontend-stages-20261103`, `native-core-merge-20261103`, and
`chunking/20261103-few-chunks`. Reproduction sources for the last study are in
the local research Git repository at
`core/research/native-backend/experiments/chunking/few-chunks`, commit `9458e44`.
Read the per-study provenance; raw run directories are not source checkouts.

Use `/tmp` for disposable probes, the research Git repository for retained
campaign scripts, and fresh external evidence directories for timings/logs/
traces/binaries. Ordinary builds and tests must not depend on these artifacts.
Follow the core's `AGENTS.md`, including its staged-layout check before core
commits. Preserve the Warp reference and commit qualified source/tests/docs in
small steps with an updated coverage ledger and reproduction commands.

This handoff authorizes no new remote run: the Isambard turbulence run stays
stopped. No deployment, backend-default change or index-width tuning is needed
to begin the operator port.

## Boundary dependency continuation — 9 November 2026

The isolated curvatureBoundaries branch now qualifies modern standalone primals, retained CPU/CUDA formulations, local density/material/field/original-control VJPs and separate installed no-Warp gates (latest retained implementation5ffcfeb, experiment/indexe441123). This does not yet qualify the frontend analytic provider or legacy Scene/Core import freedom. Re-audit actual whole-run dispatch with WARPSPHBOUNDARIES_BACKEND=native. Its existing box route calls a FP64-only legacy table factory; prefer an explicit direct-polygon box route, preserving the table default/guards. The previous20analytic expected failures are historical baseline evidence until rerun. No new whole-run pass is claimed here. N2/N3 remain pending.

N2 import audit has started independently of N1 kernel claims: a fresh WARPSPHCORE_BACKEND=native process rejecting Warp imports first failed in frontend utils/support.py because its host helpers imported the legacy Warp-bearing core util.support module. The frontend now imports the same existing support_common function objects directly; no numerical routine was rewritten. Continue the blocked-import probe to the next actual dependency. This is not yet runner import freedom or no-Warp whole-stack installation.

## N2 bounded runtime import increment — 9 November 2026

Fresh native FP32/FP64 processes now reject all Warp imports while bootstrapping,
loading the preserved public/configuration namespace and importing the runner.
See docs/native_runtime_imports_2026_11_09.md for exact scope:2 import/API gates,
4 bootstrap checks, core descriptor check (9d5d051), native FP32/64 EOS12pass/6skip each,
Warp reference plus import16pass/6skip; complete native CPU launch gate23pass/1skip.
This is not full no-Warp execution or installation. The actual import-rejected
Gresho run first stops at adaptiveSupport/wp_omega.py during Monaghan selection.
N1 analytic direct-polygon boxes pass5 complete runs per CPU precision plus
same-surface component gates; final CUDA matrix is still compiling. Its first
actual blocker was legacy FP32 box-table construction, bypassed only by explicit
polygon provider mode; legacy table default/guards are preserved. Do not label
the historical analytic xfails as a current failure after these CPU repairs.

N2 execution-owner continuation: support moment/omega and lattice reference
kernels are separated from native declarations; focused source/AD qualification
is running. Actual no-Warp Gresho selection now first stops at dissipation
conductivity. Those host wrappers also require the core tensor argument cache;
separate its optional Warp view-conversion imports, preserving tensor storage
and values, then split the existing dissipation owners. This is the next bounded
repair within N2, not a new numerical feature or AD restriction.

## N1 polygon provider and N2 complete native-runtime increment — 9 November 2026

Analytic polygon boxes now pass all5solver complete-run gates in CPU/CUDA32/64,
with unconditional Warp-launch and legacy-table rejection, same-surface components,
actual CUDA geometry/query replay and warm-cache pose/layout restart checks.
Default table selection, Body.reps, settings and tolerances remain preserved.
This closes the bounded actual provider blocker; legacy Scene import freedom is
still separate. The previous20analytic xfails are historical evidence.

Native-only Monaghan Gresho now completes3steps and final H5 in both CPU/CUDA
precisions, with bitwise final-state/energy parity against the established native
computation on Warp host types. Source operator owners are split from reference
declarations; preserved support and dissipation AD contracts are requalified.
Core0f3406c supplies pure argument caches, exact host constants and public native
Verlet dispatch. See docs/native_runtime_execution_2026_11_09.md and its archive.
Next expand native-only supported routes and qualify CUDA runtime/graph owners,
then perform N3 installed-stack qualification without Warp. Native-only analytic
Scene integration and broader scheme owners remain pending. Existing standalone
boundary no-Warp installation is not this frontend stack gate.


## N2 periodic solver-family expansion — 9 November 2026

Monaghan, CompSPH, CRKSPH, PESPH, GSPH, InutsukaGSPH, MFM and MFV now
complete the unchanged three-step periodic Gresho fixture in CPU/CUDA FP32/FP64
with every Warp import rejected before bootstrap. All32 native-runtime/control
pairs across CPU/CUDA preserve final physical/identity tensors, accepted time and
energy trajectory bitwise; final H5 output is checked in every run. The control
uses native computation on Warp host types; these are not Warp-kernel performance
comparisons. The maintained import suite has20 positive CPU gates. Native owner
metadata is independent of optional reference declarations. Core257c2d0 exports
the existing pure scalar argument helper. No C++ equations, defaults or tolerances
changed. See docs/native_runtime_solver_families_2026_11_09.md for regression
results, retained controls and costs.

Next actual runtime blocker: weakly-compressible initialization imports every
system via a wildcard, reaching the deferred ACSPH system and eager optional
shifting declarations on non-ACSPH routes. Keep ACSPH deferred; narrow shared
host ownership and then audit sampled/modern analytic walls, grid/rebuild,
checkpoint/restart, 3D and graph execution before N3 installation. Legacy full
channel tables remain non-blocking. N1 launch freedom, N2 import freedom and
N3 installation without Warp remain distinct gates.


## N2 sampled-wall runtime increment — 9 November 2026

DeltaSPH, IISPH, DFSPH, DFSPH Predictor and DFSPH Shift now complete the
unchanged tiny sampled-wall dam-break fixture on CPU/CUDA FP32/FP64, with every
Warp import rejected from bootstrap through final H5. All20 runtime/control pairs
preserve final physical fields, identities, accepted time and kinetic trajectory
bitwise. This includes default delta surface detection and post-step shifting;
no numerical option was disabled. Source owner metadata and optional stream
interop are separated. The initial projection mass factor exposed native host
calibration using FP64 radial device arithmetic instead of the reference Python
scalar arithmetic. C2/C4/C6 host factors now match exactly in1D–3D/bothprecisions;
C++ equations and normalization settings are unchanged (pairedcored288663).

Existing owner/AD contracts:1269passed/46skipped FP64;502passed/13skipped FP32.
The stale surface forward-only assertion was reproduced on untoucheda01bf33 and
removed; dedicated AD contracts remain.22 moved reference owners/110 definitions
are AST-identical. Maintained sampled-wall run gates10positive; corehost7positive.
See docs/native_runtime_sampled_walls_2026_11_09.md and its immutable archive.

NEXT N2: modern analytic Scene imports still pull in legacy Warp declarations;
separate pure scene/geometry/group metadata and optional reference kernels, then
qualify actual polygon provider runs without imports. Continue3D, grid/rebuild,
checkpoint/restart and graph ownership before N3installed-stack qualification.
Legacy full-channel tables remain deferred/non-blocking. No ACSPH, meshless AD
or solve-level adjoint expansion.


## N2 modern analytic-provider runtime increment — 9 November 2026

All5 supported analytic delta/IISPH/DFSPH schemes complete bootstrap→3accepted
steps→diagnostics→finalH5 without Warp imports in CPU/CUDA32/64. All20 runtime
pairs match native computation on Warp host types bitwise. Boundary Scene/group
metadata and optional reference kernels are separated; default table policy and
13 reference kernel bodies are preserved. Independent periodic mixed box and
conditioned-triangle components, m1/explicit m2, contact/copy and actual mutable
CUDA replay pass bothprecisions. Native-only analytic detector uses the same raw
host angle scalar. No C++ numerical/default/tolerance change. Boundary component
reference checks56/7skipFP64 and21/4skipFP32, CPUimport2pass andCUDA2pairs.
See docs/native_runtime_analytic_walls_2026_11_09.md and the paired boundary report.

NEXT within N2: qualify3D and native-runtime grid/rebuild, checkpoint/restart and
whole-step graph paths. Component graphs, prior N1launch gates and N3installation
remain distinct. All ACSPH/dynGPUSPH and later meshless/solve AD remain deferred;
legacy full-channel tables remain non-blocking.


## N2 grid and lifecycle closure — 9 November 2026

The declared source-runtime matrix now covers complete 2D/3D periodic runs,
sampled and modern polygon analytic walls, fixed-support grids, changing grid
replay, whole-step graph recapture and checkpoint continuation without Warp
imports. Installation without Warp remains the separate N3 gate.

The first 3D PESPH startup blocker was the missing pure public compact-grid
builder. Its existing Torch geometry, sorting, collision buckets and descriptor
layout are preserved. Only the two key/hash launches select the existing native
C++ fixed_grid_keys operator. Pure grid helpers and fixed/graphed builders are
exported in the native namespace. Every descriptor field matches the Warp
reference exactly in dimensions 1/2/3, six support modes, hash lengths 1/7/4096,
empty roles and fixed layouts, in both precisions on CPU/CUDA. CUDA replay
changes positions and clones outputs before comparing a fresh eager rebuild.

Named native cases now import their selected owner. The 53-name builtin catalog
matches the full reference registry (52 modules), retains custom overrides and
keeps CLI help free of unrelated kernel owners. The reference Morton declaration
is optional; its kernel AST is unchanged. Native boundary/layout admission no
longer imports deferred ACSPH classes. Already-loaded ACSPH classes retain their
existing admission. Checkpoint identities admit the native scalar records with
the same keys/fields/values and strict undeclared-field rejection.

| Gate | CPU FP32 / FP64 | CUDA FP32 / FP64 |
| --- | --- | --- |
| Complete runtime base matrix | 34 passes + 2 skips each | 35 passes + 1 skip each |
| Supplemental support-grid / SPH checkpoint / body-pose checks | 15 passes each | 14 passes + 1 strict xfail / 15 passes |
| Exact dynamic/fixed grid layout | 2 precision tests, three runtime/operator combinations each | Both precisions, three combinations, actual changed-grid graph replay |
| Affected layout/continuation/reference contracts | 96 passes + 1 skip each | Source-runtime CUDA lifecycle checks above |
| Selected-case catalog | 2 passes | Same host metadata |

All eight periodic schemes run in 3D. Managed MFM/MFV checkpoint continuation
covers dimensions 2/3 and closure off/project with its bitwise contract. The
whole-step graph gate observes capture, replay and rebuild recapture, then exact
eager state equality. All complete-run fixtures check actual C++ dispatch,
accepted state/time, positive fluid density/support, energy bounds and final H5.

One standard Monaghan CUDA FP32 restart has an inherited alpha0s-history
limitation: 1/144 entries differs by 0.0009118517627939582. It reproduces exactly
on untouched frontend c161379 using the identical qualified native library and
Warp host runtime. The new regression is a strict expected failure only in that
configuration; CUDA FP64 and both CPU precisions pass. No tolerance was widened.
Standard PESPH restart intentionally refreshes finite-tolerance derived fields;
its existing policy is retained. The explicit liquid fixture startup dt matches
its maximum, so restart does not repeat a different startup step.

No C++ source, solver formula, numerical default or existing tolerance changed.
The source proof preserves the Morton kernel AST. Qualified unchanged libraries
were reused; a redundant frozen-path rebuild was stopped, then the affected
cache objects restored before final qualification. Library hashes are retained.
Fresh reference caches were used. Cold tiny loops stream progress, omit video
and retain wall/step timings in logs; these are correctness gates, not accepted
throughput measurements. Earlier matched 2D/3D boundary benchmarks remain the
performance evidence. Failed exploratory controls are preserved in the archive.

Next: remove unconditional Warp dependencies and qualify actual wheel installs
in isolated CPU/CUDA environments without Warp. Legacy full-channel tables,
ACSPH/dynGPUSPH, meshless AD and solve-level adjoints remain deferred.


## N3 installed CPU increment — 9 November 2026

CPU installation without Warp is qualified in FP32/FP64: 49 passes and two
expected skips each, including complete 2D/3D periodic, sampled/modern analytic
walls, fixed-support grid, managed and standard checkpoints, body-pose restore,
final H5 and real installed CLI help. Both source/native-JIT wheels and their
native libraries are built fresh under isolated installed paths. The ordinary
offline pip resolver and pip check pass with 102 explicitly resolved shared
dependencies, no system site-packages/editables/source PYTHONPATH and no Warp
package. Import origins resolve inside the venv; actual C++ dispatch is observed.
CUDA installation is still compiling separately; this CPU gate does not certify it.

Warp and warpSPHPlotting move to the frontend warp extra; core Warp moves to its
existing warp extra. Native extras supply Ninja. Backend and numerical defaults
are unchanged. The maintained validation path builds all four wheels and shares
only explicitly resolved dependency distribution files, installing stack wheels
with the normal resolver and verifying their product bytes. The initial attempt
passed the first18 simulations then exposed a missing test-only meshless fixture;
its failed logs are retained. The repaired bundle passes the complete matrix on
the same fresh native libraries. This is a source/native-JIT installation gate,
requiring a compiler/toolkit on first use, not a current prebuilt-wheel claim.
See docs/native_installation.md. Evidence frontend-native-installed-cpu-20261109-r1.
Next finish the independent CUDA no-Warp installation matrix and close N3 with
its explicit inherited limitations. Legacy tables/ACSPH/later AD remain deferred.

Installed mixed Scene components also pass CPU FP32/FP64: periodic boxes and
conditioned triangles, m1/explicit m2, contact/copy and preserved raw BoxRep m2
restriction. Every output matches the qualified source snapshots bitwise. The
maintained installation validator now includes this component probe. Evidence:
/tmp/native-stack-installed-scene-cpu-r1 (to be retained with the final N3 archive).
CUDA installation remains in its separate fresh build gate.


## N3 installed stack closure — 9 November 2026

The declared N0–N3 native frontend matrix is qualified on CPU/CUDA FP32/FP64.
Kernel-launch freedom, source import freedom and real installation without Warp
have distinct evidence. The installed complete-run matrix has 49 passes and two
expected skips on both CPU precisions; CUDA FP32 has 49 passes, one skip and one
strict inherited checkpoint xfail; CUDA FP64 has 50 passes and one skip.
Installed mixed box/conditioned-triangle Scene components match the qualified
source outputs bitwise in both precisions, including actual changed-query/body
CUDA graph replay. Legacy full-channel tables remain non-blocking/deferred.

| Evidence gate | Qualification |
| --- | --- |
| N0 audit/repair | Complete bounded initialization-to-final-output audit and native inverse/grid repairs. |
| N1 kernel-launch freedom | Whole-run launch rejection on the declared supported source matrix, including native search/rebuild and modern analytic provider. |
| N2 import freedom | Fresh-process rejection of every Warp import, complete 2D/3D periodic runs, sampled/modern analytic walls, grid/layout/restart and whole-step graphs. |
| N3 installation without Warp | Real four-wheel installs in two isolated environments, ordinary resolver and pip check, physical Warp absence, installed origins/CLI and complete CPU/CUDA execution. |

These are source/native-JIT wheels, with fresh CPU and CUDA extension caches.
They require a compiler/Ninja and matching toolkit on first native use; this is
not a claim that current prebuilt binary wheels were rebuilt or qualified.
Python 3.13.14, Torch 2.13.0+cu130, NumPy 2.5.2, stack 0.7.1 and boundaries0.1.5 were
used. CUDA targets sm120 on RTX PRO 6000 Blackwell. CPU builds target this host;
ROCm, ARM64 and other architectures require separate qualification. Backend/precision/numerical
settings remain explicit and unchanged. Warp and its plotting integration are
optional reference extras; native extras supply Ninja. The base native dependency
graph does not require Warp. The default runtime remains Warp.

The offline environments share only 102 explicitly resolved dependency
distributions via symlinks. They do not enable system site-
packages, editable stack installs or source PYTHONPATH. Stack modules are real
wheel installs with origins inside each venv. The ordinary pip resolver and
pip check pass. No import blocker substitutes for checking physical Warp absence;
source import-rejection probes remain independent evidence. All installed product
source bytes are checked against their wheel payloads, and real C++ dispatch is
observed during simulations. The installed console entry also passes.

The runtime matrix covers all eight periodic schemes in 2D/3D; five sampled and
five modern polygon analytic wall routes; native fixed-support grids; actual
whole-step graph replay and recapture after rebuild; MFM/MFV managed checkpoints
in 2D/3D with closure off/project; standard SPH checkpoints; and analytic body-pose
restore. Accepted state/time, positive fluid density/support, physical invariants
and final H5 output are checked. Managed meshless continuation and graph/eager
comparisons preserve their bitwise contracts. Independent installed mixed Scene
components exercise periodic boxes/conditioned triangles, m1/explicit m2,
contact/copy and mutable CUDA replay. All component outputs match the source
snapshots exactly. The raw BoxRep m2 restriction remains unchanged.

One inherited CUDA FP32 Monaghan standard-checkpoint alpha0 history discrepancy
remains a strict expected failure restricted to the exact recorded field/index/error: 1/144 entries differs by 0.0009118517627939582.
The complete exact baseline profile includes both alpha0s and alphas at index 141
and seven entropyRates entries (maximum difference 8.947710739448667e-05). Every
other tensor passes its unchanged tolerance before the exact negative-control
profile is accepted. It reproduces at untouched frontend c161379 on the reference
host runtime and qualified native library. CPU both precisions and CUDA FP64 pass. Standard PESPH
restart retains its documented finite-tolerance refresh; no tolerance was
widened. Earlier five FP32 CompSPH AD baseline failures remain recorded in the
solver-family report; these complete-run gates do not assert universal AD.
Legacy raw-FP32 table guards, unsupported legacy representations, optional
visualization and unselected case combinations retain their existing scope.
All ACSPH/dynGPUSPH, meshless AD and solve-level adjoints stay deferred.

The initial installed attempts omitted a test-only meshless helper after the
first 18 complete cases. Failed logs are retained; corrected bundles pass the
full matrix using the same freshly built installed libraries. No product code
or numerical policy was changed for that harness repair. Source/native-JIT
libraries were actually built under the installed paths; retries verify the
unchanged wheel payload. Compile time is separate from simulation wall/step
costs. Tiny runs stream progress, omit video and retain costs in logs. They are
correctness checks. Initial cold attempts, including fresh compilation and the
first 18 cases, took 219.154s CPU and 3691.736s CUDA before the omitted-helper
failure. This substantial source/JIT startup cost is separate from steady-run
performance; current prebuilt binary wheels are not certified here. Existing
matched 2D/3D native-versus-Warp boundary benchmarks
remain the performance evidence. No new throughput speedup is claimed. The slowest FP64
CUDA meshless projected-resume controls remain consistent with source: MFV
11.174s source versus 11.178s installed, MFM 10.795s versus 10.904s. Their roughly
5s/step cost is retained; installation does not repair that existing cost.

Provenance: source wheels were staged from frontend26a2966, core05f3228 plus
optional-dependency metadata and the inherited core pinv dispatch patch, and
boundaries227482d; integrator source snapshot is retained with the wheel provenance.
The subsequent product commits are frontend1dba832 and coref10be53. The inherited
core pinv patch/test and unrelated frontend entry edits are preserved. Exact
wheel payloads, source stages, patches and library hashes are retained; HEAD
alone is not a substitute for this source snapshot. Later documentation-only
boundary commits do not change the wheel product sources.

Evidence: frontend-native-installed-cpu-20261109-r1 and
frontend-native-installed-stack-20261109-r1. The declared N0–N3 sequence is closed;
wider configurations and remaining research/AD work remain separate projects.

## Merge-readiness priority — 2026-11-09

User requests investigating the five inherited FP32 CompSPH AD failures before integration, then bringing the current native checkpoint to a mergeable state and integrating current repositories before a separate performance branch. CPU performance is secondary; permeability coupling remains deferred. Preserve the qualified N0–N3 gates, existing numerical contracts and tolerances. First compare native/Warp products with independent equations at identical rounded inputs; baseline reproduction alone is not a diagnosis.


## CompSPH stabilization checkpoint — 2026-11-09

The original five CPU FP32 failures are repaired without changing primal values,
local scalar Jacobians, defaults or tolerances. CPU force reverse uses host-only
wide cotangent accumulation; FP32 inferred-volume heating differentiates the
cancelled mass-based expression, preserving explicit-volume and singular replay.
Full CPU force/heating/work/operator suites pass (863/899 FP32/FP64); CUDA owner
suites have 541 passes/3 inherited failures in FP32 and 568 passes in FP64.
Pre-repair CUDA libraries reproduce all three exact discrepancies. Core AD 40,
standalone 6 and real installed-no-Warp owner checks pass. 5,400 old/new primal
tensors match bitwise. Core repair commit `348fcbf`. See the
[stabilization report](docs/native_compsph_ad_stabilization_2026_11_09.md).

The raw DeltaSPH-viscosity force fixture has disjoint strict acceptance intervals
for Warp and the independent FP64 equation; native-only changes cannot satisfy
both. Keep this concrete reference-accuracy blocker visible. Do not suppress
failures, enlarge tolerances or promote rejected CUDA arithmetic experiments.

The user identified additional uncommitted stable periodic-distance work from
`/home/lu26029/.codex/worktrees/stable-periodic-distance/warpSPHCore` for integration.
Integrate it before final merge qualification. Its source was inspected and frozen read-only; it remains
unmodified and unmerged. The native branch already has an earlier distance
repair, so reconcile rather than overwrite. The source branch explicitly leaves
native CUDA, evolving consumers and frontend copies unqualified.

**NEXT:** M1 — combine that geometry repair with the current repositories, retain
separate AD/geometry attribution, qualify search preparation/cutoff membership,
periodic direct/prepared geometry, seam/AD/rebuild/checkpoint/short trajectories,
and recheck the three CUDA products. Keep complete-run launch freedom, source
import freedom and real installed-without-Warp execution separate. No final merge
or performance branch until the combined checkpoint passes its stated gates.
Permeability coupling, ACSPH/dynGPUSPH wrappers, meshless/solve AD remain deferred.

Evidence receipt: `frontend-compsph-ad-stabilization-20261109-r1`.


## Native FP32 source screen — 2026-11-09

User requested a quick source-wide pass for similar FP32 problems. Screened 488
Core/frontend/boundaries native files plus generated-arithmetic support. A
production 2D renormalization inverse loses determinant bits at ordinary unit
scale for anisotropic retained directions. Core `e52b1b7` repairs that subtraction
using two FP32 FMAs, preserving rank/neighbor/cutoff/eigenvalue/FP64 contracts.
The old library fails the new inverse regression; repaired CPU 3 pass/1 skip and
CUDA 4 pass include positive/indefinite matrices, VJP/JVP and changed-matrix 2D
graph replay. Sampled inverse error falls from 7.4e-4 to below 1e-7 without FP64
execution or tolerance changes. Conditioned-system residuals still have their
FP32 storage/error limits.

[Screen report](docs/native_fp32_stability_screen_2026_11_09.md) records confirmed
shared quotient-AD and acoustic-Riemann intermediate-range failures, unscaled
general symmetric spectrum risks, and lower-priority unused/legacy helpers.
These are bounded reproductions, not new complete simulation failures. Do not
rewrite literal-reference traces or all reductions globally. Existing three
CUDA FP32 CompSPH discrepancies remain open. Modern boundary protected arithmetic
was reviewed separately from deferred legacy monomial/table channels.

**NEXT remains M1:** integrate periodic geometry and current repositories, include
this determinant repair, qualify combined periodic/rebuild/trajectory/AD behavior
and the separate launch/import/installed-no-Warp gates before final merge.
The screen is complete; its confirmed quotient/Riemann/spectrum follow-up queue
remains explicit. No merge, performance run or simulation was performed.
Evidence: `frontend-native-fp32-screen-20261109-r1`; finalizer runs once.


### M1 CPU qualification — 2026-11-09

Reconciled stable-periodic-distance in paired `codex/native-periodic-integration`
branches, preserving native backend/import selection and the original source
worktree. First installed build exposed the CRK AD caller of a removed helper;
it now uses both original coordinates. Source operator checks then exposed 24
wrapped-bound derivative failures: Warp remainder omits period derivatives.
Explicit fixed-image Warp pullbacks restore bounds products while skipping
unused local bounds. CPU operator/grid/periodic AD checks now pass both precisions;
new source-import guards pass 26 frontend geometry checks, and complete source
launch rejection passes four representative runs per precision. Installed native
CPU without Warp passes 49 complete-run checks/2 skips per precision, plus Scene
checks, normal resolver and pip check. Seven standalone CPU checks pass; native
cutoff/grid-layout and coverage renewal checks pass. CUDA builds/checks continue.
Existing native runtime files in the installed build match the final sources;
the later Warp-only custom pullback is qualified separately on the Warp runtime.
NEXT: finish CUDA/direct-prepared geometry and all three distinct runtime gates,
retain a bounded M1 checkpoint, then repair the confirmed FP32 range issues.

Core M1 CPU checkpoint `e16abb4`; [integration report](docs/native_periodic_integration_2026_11_09.md) records 645/669 owner passes and final-wheel CPU gates. CUDA qualification remains in progress.

Immutable CPU receipt `frontend-native-periodic-integration-cpu-20261109-r1` finalized and SHA-verified; never rerun its finalizer. Final wheels pass the real no-Warp CPU matrix (49 pass/2 skip per precision). CUDA remains pending.

User steering, 9 November: M4 CompSPH first. Godunov/Inutsuka AD issues join meshless work after merging and are not a prerequisite to M4. Preserve their known failures and already qualified primal routes. Do not send cross-session progress messages.


### M4 implementation progress — 9 November

Pair/output decomposition locates the three CUDA FP32 errors inside smooth
inverse-radius force differentials, before neighbor reduction. A bounded
Wendland2/Monaghan–Gingold1983 and DeltaSPH-viscosity differential now recomputes
local values/Jacobians/cotangents in double while returning original FP32 primal
values and FP32 tensors. The original epsilon Hessian, fixed periodic image and
singular/cutoff/switch replay remain explicit. This is local AD working precision,
not an FP64 simulation default or a tolerance change. Both native and Warp are
repaired; independent Warp checks are added because reference agreement alone
hid the error.

The first CUDA candidate passes all 180 force/heating formulation checks. The
guarded candidate passes the complete CPU owner selection: 537 pass/33 skip FP32,
561 pass/9 skip FP64. Eighty-four CUDA backend/case controls with six reverse
seeds preserve pre-repair finite values and exact NaN/Inf categories. Final
maintained-source refactor, CUDA broad checks, fresh full extension builds and
installed-no-Warp changed-owner qualification continue. No final merge yet.
Scratch evidence uses `/tmp/compsph-m4-*`; final archival receipt pending.

M4 maintained source owner result: CPU FP32/FP64 546/567 passes (33/12
skips), CUDA FP32/FP64 553/574 passes (26/5 skips); zero failures in 579
cases per device/precision. The three inherited CompSPH CUDA FP32 failures
are repaired without tolerance changes. Independent Warp regressions reproduce
two old reference failures; the old CRK Warp result already lay within the
independent tolerance, while the native result missed it. The guarded candidate
also preserves 84 backend/case controls across six cotangent selections. Full
fresh CPU extension and normal installed-no-Warp changed-owner checks pass 14
checks per precision. Full CUDA build, runtime/import/launch closeout and final
receipt remain pending.

M4 guard refinement: a frozen 3D pair has FP32 q=1.00000008e−7 but wider
q=9.99999993e−8. The initial guard admitted a native wider Hessian on the
other side of the declared near-origin branch, changing position cotangents
by 1.39e6; frozen native/Warp baselines agree. Preserve that literal threshold
with an eight-machine-epsilon margin at both the absolute norm floor and
normalized origin threshold, as already done at the support cutoff. A new
independent FP32 declared-Hessian regression passes the original library and
fails the initial candidate. Initial complete fresh CPU/CUDA libraries are
frozen under `/tmp/compsph-m4-before-origin-margin-r5`; rebuild only dependent
units in those newly created caches, then qualify the final guarded sources
and installed wheels. The original three smooth CompSPH failures remain repaired.

### M4 final qualification — 9 November

The origin-threshold margin is qualified. The full 592-case owner suite passes
CPU 547/567 and CUDA 566/586 in FP32/64 with no failures and explicit skips.
Final full native builds reject Warp imports; wheel/source/native-input hashes
match. Separate source launch and import gates pass; installed without Warp
passes CPU 49/two skips per precision, CUDA 49/one skip/one unchanged strict
checkpoint xfail FP32 and 50/one skip FP64. Installed owner AD/graph checks pass
CPU 15/14 and CUDA 34/33 with their explicit skips. Original three CompSPH
failures are repaired; no tolerance or new xfail was introduced. Defined sparse
outputs and all gradients retain frozen singular/threshold classifications;
2,160 ordinary primal tensors are bitwise unchanged.

Current main integration is fast-forward-ready. The frontend's only divergent
main commit contained nine older metadata snapshots, reconciled with the newer
port snapshots in b6b274f0; all 283 old evidence run IDs are retained within 638.
No implementation changes came from that reconciliation and unrelated working
edits remain byte-identical. Next: local main integration, immutable receipt
finalization and documentation closeout. Godunov/Inutsuka AD stays deferred
with meshless work after merging; do not inform other sessions.

### M4 merged closeout — 9 November

Qualified frontend source `0b71c03b`, Core `c2b8aaf` and boundaries `5ac7bf1`
are integrated into their local main branches. Frontend metadata reconciliation
keeps the newer qualification snapshots and every old evidence run ID. All
unrelated contents and staging were checked before/after fast-forwarding; the
original periodic-distance worktree's 22 entry hashes are unchanged. No remote
push or performance branch. The existing native isolation worktrees remain.

Immutable receipt `frontend-compsph-pullback-repair-20261109-r2` is finalized:
3,802 files/2,263,181,981 bytes, manifest SHA-verified. Never rerun its finalizer.
The r1 directory is an unsealed failed administrative copy; its missing host
build-tool metadata failure is preserved in r2, alongside failed numerical
and guard controls. Final source/library/wheel consistency checks pass.
Launch freedom, source import freedom and installed execution without Warp
remain distinct receipts, including the unchanged strict checkpoint xfail.

The selected pre-merge CompSPH stabilization/integration work is complete.
Godunov/Inutsuka AD and later meshless work remain explicitly deferred; the four
known CPU FP32 failures were not hidden, waived or converted to xfails. Keep
ACSPH/dynGPUSPH wrappers, permeability coupling and meshless/solve-level adjoints
deferred. Performance work should start from the merged checkpoint in a later
isolated branch, preserving the user's Focus line and GPU coordination.
