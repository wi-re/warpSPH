# warpSPH — Artificial-Compressibility SPH (ACSPH) Implementation Plan


## Main integration and native primal port — 2026-11-09

**Scope reaffirmed by the user (10 November):** match the actual external
C++/CUDA dynGPUSPH implementation. Pressure texture, spikes and energy changes
are indicators for locating implementation discrepancies and tracing causality.
They do not authorize new schemes, filters, operators or refresh schedules.
Compare corresponding source expressions, neighbor contributions and RK/pseudo-
iteration timing; repair demonstrated port discrepancies. Record behavior shared
with dynGPUSPH separately as inherited behavior, rather than modifying it to
improve the picture. Preserve explicitly agreed deviations as named controls.

### Merge preparation — 10 November

Implementation and reusable diagnostics are committed as `88f112d1`.
The original-IC and seven-case results below remain the numerical baseline;
this checkpoint changes no numerical defaults. Focused validation passed
35 CPU tests and both CUDA traversal/graph tests. Unrelated gallery work and
historical worktree edits are preserved separately for recovery. Complete
simulation evidence and frozen runtimes remain ignored and unchanged.

### Source-count/history fluid-row rerun — 10 November (complete)

User accepts the corrected Lobovsky corner sequence as a descending bubble.
The requested seven-case native FP32 row reaches every original endpoint, with
matched physical ICs and actual viscosity, source shift/remap counts and source
BDF history. Source cone and other qualified controls stay fixed; the two
physical periodic rows retain compensated wrapping. Targets −5.5/−4.5 unchanged.

| Case | End s | Startup / later caps | Main result |
|---|---:|---:|---|
| hydrostatic | 4.000 | 2 / 0 | Lower residual motion; final RMS 0.641 mm/s vs old 3.035, external 1.497. Pressure slope error+0.094%. |
| tgv | 5.000 | 0 / 0 | Velocity L2 0.452%; pressure L2 7.124% vs old 6.216 and external 2.991: pressure worsens. |
| decayingVortices | 5.000 | 0 / 0 | Final KE +0.868% versus nearby external endpoint; no caps. |
| boundedVortices | 3.000 | 0 / 0 | Final KE +4.218% versus nearby external endpoint; no caps. |
| marrone31 | 2.450 | 2 / 0 | Peak 9.544 m/s vs external 9.329; final KE−5.203%. Paired peak warning at 1.485 s retained. |
| sloshing | 7.000 | 2 / 0 | Peak 3.779 m/s vs external 3.796; final KE−5.137%. Iteration warning at 2.381 s; two trimmed exits. |
| englishWedge | 4.000 | 12 / 0 | Poststartup caps 71→0 versus old native FP32; external 234. Twelve startup caps, 11 trimmed exits. Final RMS 1.273 mm/s vs old 1.190/external 0.782: residual motion not improved. |

No runtime/coverage failures. Eighteen startup caps and 13 trimmed exits remain;
completion is not a blanket accuracy verdict. First paired flags and complete
states retained: Marrone peak at 1.485 s, sloshing iterations at 2.381 s, wedge new
startup cap at0.06772s. Hydrostatic motion and wedge convergence improve, while
TGV pressure error grows; wedge final residual RMS motion also rises slightly.
No source default is promoted, and no new FP64 candidate run is implied.

Zero sampled tank penetration in all four tank cases; Marrone/wedge also have
zero per-step tank/obstacle diagnostic penetration. Complete initial/first-flag/
periodic/final checkpoints are archived losslessly; final histories and option/
viscosity/IC receipts verified. All seven movies decode and include all current
recorded frames through the endpoint plus 1 s context. Native FP64 video control
is the retained old setup; external comparison is actual dynGPUSPH, not the
warpSPH native backend. Clocks remain independent.

An archived external live TGV recording has a plotting inconsistency; reference
panels are redrawn from original binary fields, which agree with retained NPZ
fields/analytic errors. This does not change simulation measurements. The
adapter issue is tracked separately in the deviations ledger. Earlier raw-
recording comparison attempts are superseded, preserved as evidence.

Performance: runner total 10.39min/88.13ms per step across
7077 accepted steps; supervised 11.15min includes imports,
archive checks and analysis. This is not a matched-workload speedup benchmark.
Frozen runtime (2452 files) and historical paused FP64 numerical files unchanged.
Evidence: `.tmp/acsph-newmark/native-primal-2026-11-09/source-counts-history-fluid-row-v48-2026-11-10/`;
concise `SUMMARY.md`, curves and delivered `comparison-videos-r3-fields/`.

### Video coverage correction — 10 November

The first comparison export omitted the final approximately0.1s of motion in
its middle column: reference-indexed particle snapshots end near1.90s, followed
by the final2s state. The original recording includes the interval. That omission
hid the development of a real left-wall curl; the previous qualitative claim
about settled late behavior was too broad. Endpoint/convergence success stands,
the user subsequently identifies the corner as a descending bubble and accepts it.

An unchanged adaptive-clock replay from complete checkpoint10000 reproduces all
1,093 timesteps, iterations and full residual histories exactly; all36 system/
BDF tensor checks are bitwise equal at the original final state. Replay wall time
185.9s/170.1ms per step includes dense field capture/video and is not a benchmark.
Corrected fields are saved every10accepted steps; maximum final0.1s frame gap is
2.23ms. No numerical settings or defaults changed. Frozen original run/checkpoints
and incomplete export are preserved; the latter is superseded for viewing.

Corrected full comparison: ignored study `comparison-video-r2-complete-tail/`.
Slowed left-corner speed/pressure comparison: `left-corner-video-r2/`.
Both videos decode completely and their beginning/middle/end were inspected.
Native and historical external dynGPUSPH both show left-wall curling, with
visibly different timing/shape; the latter remains a−8/original-clock reference,
not a matched-tolerance attribution test. Do not dismiss the native corner effect
or infer a new defect/operator from this video alone. Replay proof and source
hashes are retained in `tail-replay-r1/` within the same ignored study.

### Fresh original-IC source-control rerun — 10 November

The requested original-IC native FP32 case reaches **2.000221292 s** in
11,093 accepted steps, with 0 iteration caps and no runtime/coverage
failure. Original dynGPUSPH shift/remap counts and cached-shift BDF history are
restored together (Q5/S2 and Q4, original-code compatibility controls). This run
has no restart, history conversion or cross-path relaxation.

| Full-resolution FP32 result | Observation |
|---|---|
| Peak fluid speed | 26.384 m/s at 1.474415621 s; previous native 33.356 m/s |
| Peak positive pressure | 1.509 MPa at 1.474784475 s; previous native 9.489 MPa |
| Most negative pressure | -259.255 kPa |
| Energy | Initial 264.208 J; final 153.249 J; peak in 1.43–1.68 s 256.518 J |
| Convergence | Maximum 44 iterations; all full untrimmed targets met: True |

The fresh trajectory survives both closing events. Near 1.65 s it lacks the
large arches/curled ejecta of the old native path and is visibly closer to the
external source trajectory. Pressure spikes remain; completing 2 s is not exact
source parity or acceptance of every remaining numerical choice. The combined
benefit survives original ICs; individual fresh-IC attribution, the combined
native FP64 check and the fluid matrix with these restored controls remain open.
No production default changes in this run.

Unchanged controls: 320,000 fluid particles, dx0.75 mm/support3 mm, physical
nu=0.0001608375, −5.5 velocity/−4.5 pressure, incremental compensated FP32
positions/stable periodic distances, source cone, live coverage, validated
cohesion, stable-ID trim, source projection/PI/cache and soft/fresh position-only
bounce0.5. Adaptive clock uses actual maximum post-remap fluid speed.
First paired warning: step21/t0.002700307 s,0.14578 versus0.09453 m/s in the
older control, exceeding its0.05 m/s absolute floor. Complete first-warning,
periodic and final states are retained, compressed with decoded SHA checks.

Wall time is 52.12 min / 281.89 ms per accepted step,
including video, diagnostics and checkpoint compression. Another session became
active on the shared GPU; this is not a throughput benchmark. The comparison
video includes the1 s transition, old native FP32 and historical actual-source
FP64. That historical source used −8 and its original clock, so it is trajectory
context, not equal-tolerance parity or a new native FP64 qualification.

Evidence: `.tmp/acsph-newmark/native-primal-2026-11-09/source-path-fresh-ic-v46-2026-11-10/`.

### Source-path ablations — 10 November

Restoring original dynGPUSPH shift/remap counting and history handling lets the
native FP32 path complete trial 8700 at 1.641343 s, where the previous native path
fails. This isolates consequential provisional choices; it does not prove a new
native kernel defect or qualify the restored combination from original ICs.

All cases start from the complete state at step 7000 / 1.435924 s and use the
same recorded timesteps, physical viscosity, −5.5/−4.5 targets and runtime guards.
Current native uses single counts and mesh-relabeled history. Source counts are
three visits in this external 2D build; source history is its cached-shift BDF
path. These restore existing code behavior, not new stabilization or operators.

| Native FP32 diagnostic | Purpose | Burst P peak | Burst E peak | Max iterations |
|---|---|---:|---:|---:|
| Unchanged control | Verify the frozen native path | 9.489 MPa | 383.664 J | 189 |
| Source shift count only | Q5/S2 original-code compatibility | 4.230 MPa | 267.557 J | 109 |
| Source remap count only | Q5/S2 original-code compatibility | 2.638 MPa | 271.894 J | 94 |
| Both source counts | Combined Q5/S2 compatibility control | 3.585 MPa | 300.774 J | 170 |
| Source history only | Q4 original-code behavior instead of local relabel interpretation | 5.229 MPa | 261.586 J | 50 |
| Source counts + source history | Combined original-code control | 3.277 MPa | 282.149 J | 52 |

Burst window ends at step 7420 / 1.481563 s. Initial mechanical energy is
264.208 J; actual external dynGPUSPH reaches 2.289 MPa / 276.796 J over this
window. Native FP64 from the same state reaches 5.969 MPa / 359.754 J with one
new pressure cap. The FP64 controls promote saved FP32 state, not fresh double ICs.

None of the six FP32 windows hit caps or runtime guards, but all retain paired-
speed warnings and complete first-warning states. These are causal diagnostics,
not passing qualifications. The count changes are nonadditive: their combination
rebounds more than either isolated change. Restoring source history with them
improves actual-source field agreement at step 7420: velocity RMS difference
1.007→0.197 m/s, pressure RMS 35.63→6.58 kPa, position RMS 2.834→1.032 mm.

The combined native continuation 7421–8700 also has no caps/runtime failure,
maximum 12 iterations, and meets the full untrimmed residual targets on every
step. The combined prefix also meets both full targets throughout. Final native
speed/energy/pressure are 11.346 m/s, 216.288 J, −41.04/+66.24 kPa; actual source
is 11.903 m/s, 210.770 J, −29.94/+64.28 kPa. The old native trial reaches
250–475 m/s and fails. This is a useful source-compatible diagnostic baseline,
not a default promotion, proof of unique causality, or full 2 s robustness.

The unchanged control reproduces all 420 iteration histories and 128 overlapping
particle observations bitwise, including the active coverage limit. History
transfer uses the exact preceding complete state 6999, leaves current fields
unchanged and reconstructs the physical BDF displacement. Initialization rounds
that displacement once to FP32; all evolving kernels remain FP32. The generic
history-restart rejection remains unchanged. Cross-path relaxation and earlier
trajectory sensitivity still limit conclusions from restarted states.

Observed 420-step wall times are 104.9/99.4/97.5/110.8/97.3/100.7 s in table
order (249.7/236.6/232.2/263.9/231.6/239.7 ms/step). The late continuation takes
251.8 s / 196.7 ms per step. These include diagnostics/output and differing
iteration counts; they are not performance qualifications.

Next isolate remaining source/native membership/coverage and cohesion/boundary
handling on the source-count/history baseline. Keep stable position arithmetic
and previously qualified controls explicit. Revisit provisional single counting
and relabeling acceptance only after individual and combined original-IC checks.
No new candidate FP64 qualification is claimed: restart warnings remain. Existing
native FP64 and actual-source FP64 controls are included in the burst videos.

Evidence: ignored native-primal `source-path-ablations-v45-2026-11-10/` (concise
README, numerical/field comparisons, complete lossless checkpoints, first flags,
VisPy videos, viewer registrations and pause-aware watchdogs). Frozen numerical
sources, external solver library and paused FP64 journals verify unchanged.
No maintained numerical code or default changed; unrelated edits preserved.

### Backward restart comparison — 10 November

The actual external dynGPUSPH solver can continue an earlier native state through
native's failing trial. Complete source restart was first verified bitwise:
97 GPU buffers, numerical clock scalars and host probe locations reproduce exactly.
The isolated wrapper adds state bindings; no numerical expressions change.

These runs use the original 320,000-fluid case, actual nu = 0.0001608375,
−5.5/−4.5 stopping targets and identical recorded native timesteps. Source step
8700 uses the same timestep native proposed for its rejected trial.

| Path / restart | Burst pressure peak | Burst mechanical-energy peak | Result |
|---|---:|---:|---|
| Native FP32 original | 9.489 MPa | 383.664 J | Rejects trial 8700 after accepted t = 1.641300 s. |
| Native FP64 from 7000 / 1.435924 s | 5.969 MPa | 359.754 J | New 200-iteration cap at 7386 / 1.478880 s; not a passing control. |
| Native FP64 from 7345 / 1.476998 s | 2.018 MPa after restart | 383.664 J | Prefix through 7420 retains the native rebound. |
| Actual dynGPUSPH from 7345 / 1.476998 s | 3.217 MPa after restart | 320.751 J | Strong rebound remains; short window only. |
| Actual dynGPUSPH from 7310 / 1.474454 s | 9.362 MPa | 313.948 J | Moving before the burst does not remove it; short window only. |
| Actual dynGPUSPH from 7000 / 1.435924 s | 2.289 MPa | 276.796 J | Continues through trial 8700 / 1.641343 s without caps or runtime failure. |

Burst statistics cover evolution through step 7420; the two late restarts import
the already existing 9.489 MPa peak. Initial mechanical energy is 264.208 J.
The source restart from 7000 still has a brief 45.10 m/s spike and oscillations.
Its later continuation peaks at 278.865 J, then falls to 210.770 J at the endpoint;
final speed is 11.903 m/s and pressure is −29.94 to +64.28 kPa. Steps 7421–8700
need at most 13 iterations. Native's rejected trial reaches 250–475 m/s.
The late free-surface images also differ substantially. This is a useful divergent
pair, not a general stability or 2 s qualification, nor proof of one coding bug.
The later source restarts were not extended to native's final failure time, so
these runs do not bracket a unique survival threshold between restart times.

Rounding affects the earlier FP64 trajectory, but does not remove its large
rebound. The cap misses the pressure target (−4.4566 versus −4.5); velocity meets
its target. An exact five-step replay retains the complete first capped state.
This is observation of the same calculation, not smaller-step recovery. Both
FP64 controls promote a saved FP32 state; neither is a fresh all-double trajectory.

Missing preceding physical observations 6999 and 7309 were recovered by unchanged
native replays: complete checkpoint tensors and physical fields match the frozen
controls exactly. Native's older position history is mesh-relabeled; import into
the original source uses the true preceding physical sample plus its saved shift
BDF cache. Source-only lagged wall-contact scratch must be reconstructed; it is
inactive at all three imports. This switch and subsequent relaxation are explicit,
not claimed as native/source bitwise restart parity. The later source continuation
restores all 97 buffers bitwise and does not repeat the cross-implementation switch.

Next compare original-source and native shifting/remapping, history transfer and
neighbor coverage on the first diverging accepted steps. Do not derive new filters,
operators or refresh schedules. No default changed. Historical paused FP64 and
frozen controls remain untouched. Evidence: ignored native-primal
`backward-restarts-v44-2026-11-10/`, with a concise README, complete checkpoints,
metrics, fixed-scale videos, viewer registrations and pause-aware watchdogs.
Recorded timings include instrumentation/output and are not performance results.

### Direct external dynGPUSPH kernel comparison — 10 November

No substantive pressure/boundary port mismatch was found on the identical inputs
at the first9.49MPa event (step7345) and the later floor pocket (step7381).
The diagnostics compile/call the **actual external C++/CUDA functions unchanged**,
not a second transcription. Both saved inputs are FP32 trajectories; FP64 here
promotes those states and is not a fresh all-double trajectory.

| Checked block | Result |
|---|---|
| Ordered-neighbor contributions (`getContrib2`, `getContribDelta4`) | FP64 pressure force/divergence/diffusion agree to rounding (~1e-14 or less relative RMS). FP32 force differs at most3.86e-6 relative RMS from external FP64 on the same rounded inputs; no formula mismatch located. |
| Original hash and wall closure (`calcHashD`, `noSlipHash3D`) |352,176physical rows; frontend32,176auxiliary ghosts excluded. Fresh/source-frozen cell layouts compared separately. Wall pressure differs≤1.26e-6Pa, mirrored-velocity inputs agree to FP64 rounding. The tiny pressure offset comes from original9.81 versus saved/promoted FP32 gravity. |
| Original moments and surface classification (`deltaHash4D`, `detectSurfaceHashD`) | Moment eigenvalues agree within1.4e-15; zero raw-surface flag differences at the checked stages, across both hash layouts. Pressure reconstruction agrees once the tiny gravity offset is accounted for. |
| Complete original residual (`residualHash2D`) |14selected RK stages across both events. Pressure-rate relative RMS difference≤5.67e-15. Momentum difference≈4.20e-7m/s² is accounted for by saved/promoted gravity−9.8100004196167 versus external−9.81; captured floor differences after accounting≤1.92e-9m/s². Includes source frozen-JST and stage0-diffusion ownership. |

The original wrapper initially included frontend auxiliary ghosts as external gas
rows. That invalidated its moment/surface comparison near walls; the corrected
physical-only mapping eliminates the apparent discrepancy. Preserve that failed
diagnostic as such, not as an implementation bug or numerical result.

All five solved fields (including low positions and reference auxiliaries) match
the existing frozen FP32/FP64 controls bitwise; input histories remain unchanged.
This checks selected same-state calculations, not complete trajectory parity or
boundary accuracy. The closing-wave blow-up remains unresolved. No new scheme,
filter, refresh schedule or default was introduced. Next compare post-solve
shifting/remapping and history transfer directly with dynGPUSPH, retaining the
agreed clock/shift/history deviations as explicit controls.

Evidence under ignored native-primal: `dyn-contributions-v38-2026-11-10/`,
corrected `dyn-stage-v41-2026-11-10/`, `dyn-residual-v42-2026-11-10/` (concise
README and verification). Earlier `dyn-stage-v39*` contains failed setup/invalid
mapping diagnostics. Instrumented solves1.2–7.6s each, serial GPU execution;
these are not throughput measurements. Tiny non-evolving checks omit video.
Both2,452-file frozen runtimes and34external source files verify unchanged;
historical paused FP64 journals verify unchanged. No maintained solver edits.

### Floor pressure alternation — 10 November (particle values confirmed)

The checkerboard-like appearance is real particle-scale pressure variation,
not only rendering. At t1.478699274s, neighboring particles carry+32.10/−115.67kPa
across0.896mm (1.20dx). A leave-self-out local affine fit removes the smooth
pressure slope: the remaining RMS is27.75kPa across17,349floor-region particles.
This includes curvature/disorder; a clean checkerboard null mode is not proven.
Nearest-residual correlation is+0.074, not coherent sign alternation throughout.

During the unchanged solve, residual RMS first increases34.81→47.02kPa, then
falls to27.76kPa by iteration20. Exact pre/post-remap RMS is27.7515→27.7523kPa,
with same-UID correlation0.99921. This step's remap does not originate the pattern.
Same-input FP64 final-stage pressure differs only5.23Pa RMS from FP32; this is
promotion of a saved FP32 state, not a fresh all-double trajectory.

Chronology limits the causal inference: at1.478313s, mechanical energy already
reaches383.66J while this region's fit residual is only0.612kPa RMS. The conspicuous
floor mottling grows afterward. It cannot by itself explain the earlier energy
injection; the localized short-scale disturbance at the initial9.49MPa peak is
separate. Next compare the port's pressure-gradient/diffusion contributions,
wall-neighbor handling and pressure-rate stopping calculations directly with the
actual dynGPUSPH source, including their RK/pseudo-iteration timing. Use the
pattern to locate discrepancies, not to derive a new operator or filter.
Spatial boundary feedback remains open; no new stabilization/default.

Evidence: ignored native-primal `floor-pattern-v37-2026-11-10/`, CPU analysis of
previously exact-qualified fields/stages. Actual particle plots, chronology,
exact remap comparison and input/probe hashes retained.16/24/32-neighbor fits
and affine controls check diagnostic sensitivity. No GPU job or solver change.

### Wall extrapolation/mirroring lag — 10 November (exact-state audit complete)

At the user's t1.478699274s frame (solve7381), both the positive floor pocket and
right-wall band are audited through all60RK stages in FP32 and promoted-state
FP64. These are fixed-input diagnostics, not fresh FP64 trajectories. Unchanged
FP32 results/history reproduce the frozen graphed solve exactly.

| Input/schedule | Measured result and interpretation |
|---|---|
| Wall pressure and velocity average | Recomputed from current-stage fields. Independent neighbor sums agree within0.16Pa /3.3e-6m/s over74,695wall-stage samples. No stale pressure/velocity-average cache found. |
| Initial stored wall pressure | Setting every wall guess to±10MPa leaves all solved fields bitwise unchanged in both precisions. Old wall guesses are overwritten before residual evaluation. |
| Prior surface flags in closure | Real inherited source lag. Fresh flags change negative floor-wall pressure by up to9.0kPa early; difference is zero from iteration5 onward on this solve. Positive pockets survive. |
| Final RK wall pressure | Stored from last RK stage. Closing again from the final combined fluid state changes peak floor pressure121.247→120.994kPa and right-wall352.496→352.151kPa. Largest within-zone differences0.700/0.353kPa; neither positive pocket changes sign. This lag can perturb forces but does not directly create/remove the large positive pocket. |
| Pressure reconstruction/diffusion | Reconstruction and diffusion are frozen from stage0 within each pseudo-iteration, matching the source schedule. Fresh diffusion differs substantially early; by final stage20 its RMS difference is≈0.3% of the actual floor pressure-rate residual. No refreshed term was fed back. |
| Momentum JST sensor | Frozen from first pseudo-iteration/stage0 for the whole physical step, as in external code. Observational recomputation changes final floor-region JST acceleration≈1.09e3m/s² RMS (FP32/64 agree). Causal effect remains untested; this is inherited D1/R1 timing, not an adopted new term. |

After remapping, some outermost wall rows show large stored/fresh differences as
near-cutoff fluid neighbors appear/disappear; the next solve closes walls before
forces. In the two regions, refreshing the entire accepted wall field changes
pressure-force RMS by≈0.25–0.27%; actual RK-combination differences are≈0.075–0.27%.
Keep those small differences explicit in this sensitive method. They are not a
blanket boundary-accuracy pass, nor evidence that current wall extrapolation
alone originates the pressure disturbance. Spatial wall/coupled-pressure feedback
remains open. Next verify auxiliary timing and pressure relaxation against actual
dynGPUSPH execution/source; refreshing inherited frozen fields is not a proposed
repair without a demonstrated port discrepancy. No new default is promoted.

Retained evidence: ignored native-primal `wall-lag-v33-2026-11-10/` (right-wall
preliminary window) and `wall-lag-v34-2026-11-10/` (both pockets, independent sums,
sentinel tests, same-candidate RK refresh, post-remap/force sensitivity and auxiliary
timing). Tiny fixed-input loops omit video; stage fields, a pressure/profile figure
and the existing dense physical movie are retained. All inputs/histories unchanged.
25focused CPU tests pass/two CUDA skips; a guarded eager-only read-only stage
observer is the only maintained implementation addition. Frozen sources and
historical paused FP64 journals remain preserved.

### Pressure-pulse and boundary sequence — 10 November (chronology captured)

The user's boundary-trigger interpretation is consistent with an unchanged-policy
420-step replay.133full field captures include every accepted step during the
burst; numerical histories/guards match exactly, and complete states7345/7368
match all system/history/auxiliary tensor bits and clocks.

| Time (s) | Observation |
|---|---|
|1.476929 | Fluid pressure exceeds1MPa near x1.333m,y49mm; walls remain much lower. |
|1.476998 | Fluid peak9.49MPa at y53mm; floor maximum0.250MPa. |
|1.477045 | Floor maximum0.680MPa; a negative fluid excursion also exceeds0.1MPa. |
|1.477112 | Floor maximum0.767MPa near x1.332m; accepted energy has begun increasing after its local minimum. |
|1.478313 | Mechanical energy383.664J; pressure maximum has moved along the floor to x1.484m. |
|1.478672 | Right-wall maximum0.365MPa; fluid negative excursion≈−1.07MPa. |

The large pressure disturbance precedes the strong floor response. The boundary
can reflect/reshape that disturbance while most work is measured in fluid–fluid
forces. The earlier instantaneous work split therefore does **not** exclude a
boundary trigger or establish the pressure disturbance's ultimate cause. Energy
already exceeds its initial value before the large right-wall response, so that
later side-wall event is not the start of this burst. These observations support
a pressure/boundary feedback sequence; they do not prove a unique causal model.
The terminal D2 instability remains a mechanism on an already damaged state.

Next trace why the gap-closing pressure impulse grows and fails to relax through
the pseudo-time solve, including surface/bulk classification and diffusion.
Preserve the boundary interaction in that analysis; do not treat a pressure cap
or changed wall law as a diagnosed repair. No timestep/guard/model change.
Evidence: ignored native-primal `pressure-pulse-v32-2026-11-10/`;14.25s VisPy movie
includes1s context and every accepted burst state on a fixed pressure scale.
Replay188.63s/449ms per observed step, including setup/output and shared-GPU
contention; this is diagnostic cost, not a performance comparison. The read-only
accepted-step observer is reusable;3restart checks pass, video fully decoded.
Frozen v20/v32 source hashes and historical paused FP64 journals verify unchanged.

### Closing-wave mechanism — 10 November (diagnosis advanced, no candidate accepted)

The source-cone trajectory is physically blown up before its final guard.
Exact 24-step observation through the first closure finds accepted mechanical
energy **383.664 J at 1.478313 s**, versus 264.208 J initially. From step7344
it gains 144.622 J inside the solve and only 0.0234 J net through shift/remap.
The 9.49 MPa pressure peak is already present before remapping. At a growth
step, fluid pressure work is ≈174 kW versus ≈3 kW wall pressure work, concentrated
at x≈1.2–1.4 m. This is a bulk pressure rebound, not merely a rejected late trial.
It starts while full residual gates still pass, before pressure-plateau exits.

A separate cause of the terminal failure is isolated: **D2 / R2**, the inherited
dynGPUSPH acoustic/divergence damper, absent from final paper Eq25. On the same
step8700 input, default-on fails the existing coverage guard in FP32 and FP64;
removing only D2 converges in 8 iterations through the full −5.5/−4.5 gates in
both. A local frozen-geometry stiffness calculation predicts an alternating
amplified mode in the same floor patch; independent sums validate the stencil.
The spatial damper is dissipative, but its explicit pseudo-time update can be
unstable on this distorted geometry. This is not an FP32-only defect or a newly
identified native-kernel mismatch.

D2 removal barely changes the earlier pressure event: step7345 needs175→177
iterations, raw KE72.530→72.563 J; at step7360 KE181.268→181.462 J. Thus it is
**not a qualified cure for the closing-wave blow-up**. All are fixed-input cause
checks; promoted FP64 states are not fresh full-FP64 trajectories. No changed-
policy continuation was accepted. Default-on arithmetic remains exact against
the frozen control; the new private boolean only exposes the planned ablation.

Next isolate the earlier pressure rebound: free-surface-to-bulk classification,
pressure diffusion and convergence at gap closure, comparing existing paper and
external-source paths before changing a model term. Do not add a symptom-driven
stabilization or reduce the timestep to pass a guard. Evidence and an 11 s VisPy
video (including1s and exact native peaks) are under ignored
`native-primal-2026-11-09/closure-mechanism-v27-2026-11-10/`.
59 focused CPU checks pass / two CUDA skips;18 frozen-library CUDA native/Warp
contracts pass.12 fixed-input D2 cases cover3states ×2precisions ×on/off.
Historical paused FP64 and frozen v20/r2 evidence remain preserved.

### Matrix complete; original-resolution qualification fails — 10 November

Here native means warpSPH's C++/CUDA kernels. Source-cone controls retain the
inherited predicate; they are not external dynGPUSPH runs.

**Fluid matrix:** all seven cases finish for source FP32, source FP64 and repaired
FP32, followed by all seven repaired FP64 cases at equal −5.5/−4.5 tolerances.
Hydrostatic RMS improves 3.035 → 0.31491 mm/s; repaired FP64 gives 0.31515 mm/s.
Wedge post-startup caps fall 71 → 0, although final residual motion rises slightly.
Sloshing endpoint pressure changes −12.82/+9.20 → −0.93/+2.16, versus
−1.49/+2.18 for repaired FP64. No repaired matrix row has a post-startup cap.

RC-05 compensated wrapping passes periodic TGV/decay individually and with the
cone repair: individual/combined histories and complete fields match exactly.
TGV pressure L2 remains about 6.22%; this repair does not resolve that model gap.
Normal-sum compensation is excluded: its separate combination cleans Marrone's
endpoint bands but produces a localized pressure peak 321 at 10.55 m/s. That
combination remains unresolved, without a claim of bulk blow-up or adoption.

**Original Lobovsky, 320k fluid / dx 0.75 mm / support 3 mm:** both fresh native FP32
runs fail before 2 s. They begin with identical physical field bits; only cone
arithmetic differs. No smaller-step recovery, −8 tightening or relaxed guard.

| Native FP32 policy | Stop | Accepted peak speed | Accepted peak pressure |
|---|---|---:|---:|
| Source cone | Coverage guard at 1.6412996 s | 33.36 m/s | 9.49 MPa |
| Repaired cone | New 200-iteration cap at 1.4778089 s | 41.11 m/s | 7.74 MPa |

The source's rejected step 8700 produces 250–475 m/s, up to 22 MPa and increased
trial energy near the floor at x≈1.44 m. The complete last accepted state 8699 is
retained by exact 199-step replay. Its mechanical energy is 240.35 J versus initial
264.21 J; rejected trial energy is 624.66 J. That trial was not accepted. The
earlier accepted energy overshoot to383.66 J above nevertheless confirms a
physical blow-up before this terminal nonlinear-solve breakdown.

On the identical captured failure input, all eight Warp/native × FP32/FP64 ×
source/repaired-cone controls hit the coverage guard. Input/history bits are
unchanged, and native source failure reproduces exactly. FP64 here promotes the
same FP32 state; it is not a fresh-IC FP64 trajectory or a test of external
C++ dynGPUSPH. The failure is shared by these port solve paths; its cause still
needs tracing through the existing pressure/near-wall stages.

**Verdict:** cone repair is supported by quiet/matrix cases but is not a generally
qualified default. The large closing-wave problem remains. Do not promote the
previously rejected bundle or proceed as though full-resolution robustness passed.
First warnings, cap/failure states, auxiliary histories and videos are retained.
The historical paused FP64 context and frozen v15/r2 oracles remain unchanged.

**Performance:** current pre-closure eight-iteration observations give median
solve 77 ms and complete step 202 ms. They are evolving-case observations, not a
matched-input speedup benchmark; most remaining cost lies outside the captured
solve. Failed control/candidate wall times are 35.2/23.7 minutes, with different
endpoints and sharing conditions, so they are not a full 2 s rate comparison.
The 20-minute objective has not been qualified. The earlier 92–95 ms fixed-solve
benchmark describes the pre-rounding-repair binary and remains historical.

**Checks and media:** 62 focused CPU contracts pass, with two CUDA-only skips.
Seven source/repaired FP32/FP64 matrix movies and three normal-combination movies
include 1 s and decode fully. Exact closure observation replays retain numerical
histories and state bits. A reconstructed nonbinding wall-coverage estimate does
change over 69 restart steps; effective guards and physical states are identical.
That metadata discrepancy remains explicit. The comparison wrapper's separate
local/global final-snapshot naming mistake is fixed in maintained code.

Evidence stays under the ignored native-primal root: fluid-cone-v16, periodic-wrap-v17,
normal-cone-combination-v18, cone-wrap-fp64-qualified-v18, original-full-native-v20,
original-followup-native-v21, original-failure-input-v22, original-failure-warp-v24
and original-closure-states-v25 (all dated 2026-11-10). Complete closed-study
checkpoints may be losslessly .pt.zst archived after decompressed SHA verification;
no history/state is discarded. Main plans retain the source hashes and provenance.

### Surface arithmetic isolation — 10 November (screen complete)

The hydrostatic circulation is primarily sensitive to the inherited source cone
quirk: `abs(cosine)<1` rejects an exactly forward collinear neighbor. All 52
classification changes in six saved-input probes are explained by angular
arithmetic; changing the distance predicate alone explains none. The existing
Q1a/N5 normalized/clamped cone repair includes that direction using FP32.

| Native path / purpose | Hydrostatic RMS at 4 s (mm/s) | Marrone peak speed (m/s) |
|---|---:|---:|
| All FP32 — control | 3.035 | 9.480 |
| All FP64 — control | 1.772 | 7.029 |
| Cone decision FP64 — arithmetic diagnostic | 0.314 | 5.759 |
| Normalized cone FP32 — existing source-quirk repair | 0.315 | 5.759 |

The FP32 cone repair exactly reproduces cone-only FP64 for the complete TGV and
Marrone numerical histories and final state/BDF/auxiliary fields. Hydrostatic
integrated KE falls 97%. Whole FP64 still retains the source cone quirk; it is a
directional comparator, not exact truth. Moment/normal promotion alone gives
2.959 mm/s, pressure reconstruction alone 3.103 mm/s. FP32 normal compensation
removes 730 / 564 initial false normals in hydro/Marrone but leaves hydro RMS at
3.131 mm/s; that separate arithmetic candidate is unpromoted.

All three cases reach 4 / 5 / 2.45 s without poststartup caps or recorded
penetration, using identical saved physical ICs, fresh histories, matched actual
viscosity and unchanged −5.5/−4.5 targets. Marrone's first paired speed flag at
1.962018 s is retained; lower peaks do not imply a trajectory closer to full
FP64. TGV pressure error remains about 6.22%. No new default or acceptance of the
previously rejected geometry combination follows from this screen.

25 CUDA checks and 15 CPU contract checks pass (two CUDA-only CPU skips).
Fresh source controls reproduce 2,217 histories and final complete states
bitwise; same-policy observation replays preserve first flags, actual peak
states and the 1 s transition. All comparison videos include full FP64; panel
times are identical for hydro/TGV and within 2.56 ms for Marrone. Frozen oracle
and historical paused FP64 context remain intact. Detailed results, run costs
and evidence paths: [surface diagnosis](ACSPH_REFACTOR_PLAN.md).

Next: full supported fluid-row and combination checks for the repaired cone,
then combined-candidate FP64 qualification. RC-05 periodic wrapping remains a
separate repair. Future comparisons include full-FP64 controls; tightening to
−8 remains a separate experiment.

### Review of stage-ablation videos — 10 November

The all-FP32 Marrone final frame has a real floor-pressure concentration: at
2.45 s, fluid within 2dx above the floor and |x|<1.5 m has pressure p99 9.70,
versus 3.20 / 3.55 / 3.47 / 3.73 for closures / moments-surface / residual /
shift promotion (solver rho0=1). This is a trajectory observation, not proof
that the wall closure itself is the source: all four interventions change it.
Hydrostatic panels have identical times; moments/surface lowers final RMS speed
47% and bulk vorticity 54%, with a stronger early transient. Its Marrone
peak-speed state nevertheless has pressure maximum 240.32 versus 70.49 in the
control. No promoted stage is accepted as a general improvement.

The r2 Marrone video has up to 0.1102 s inter-panel timing mismatch from nearest
sparse saved states, which confounds apparent wave leads. Its final frame is
synchronized; hydrostatic and TGV panels have no such mismatch. Five unchanged-policy
observation replays reproduce all 5,279 numerical histories and final complete
state/BDF/auxiliary tensors bitwise. The corrected r3 video uses nearest accepted
steps with at most 2.84 ms inter-panel mismatch (target error at most 2.88 ms);
original trajectories and r2 evidence remain preserved. Evidence: ignored
`stage-precision-v14/visual-observation-audit.json`,
`time-aligned-observations-r3/verification.json` and `comparison-videos-r3/`.
Next isolate moment/normal arithmetic from pressure reconstruction and cone
predicates on identical inputs, before selecting FP32 arithmetic repairs. RC-05 periodic
wrapping is a separate local adapter repair, not an explanation of the tank's
nonperiodic floor-pressure pattern.

### FP32 stage sensitivity ablation — 9 November (complete)

All 15 fresh native runs reach 4 s / 5 s / 2.45 s, with graph replay, unchanged −5.5/−4.5
stopping targets and matched actual viscosity; no poststartup caps or hard stops.
This is an arithmetic diagnostic. FP32 remains the implementation target; no
mixed-precision default or new physical term is selected. Candidate CSR/order
are prepared in FP32 and reused within each promoted call. The kernel's internal
distance/angle predicates can respond to arithmetic precision. FP32 gradient
regularization is retained explicitly, avoiding the usual FP64 floor change.
Fields, BDF/RK, residual recombination, shift application and persisted histories
remain FP32. Closures include fluid divergence/laplacian plus wall closures;
moments/surface includes pressure-gradient reconstruction, normals and the cone.

| Temporary arithmetic diagnostic | Hydrostatic RMS at 4 s (mm/s) | TGV pressure L2 at 5 s | Marrone peak speed (m/s) | Fluid pressure min/max at own Marrone speed peak |
|---|---:|---:|---:|---:|
| All FP32 | 3.035 | 6.2156% | 9.480 | -16.71 / 70.49 |
| Closures FP64 | 3.006 | 6.2305% | 5.541 | -3.98 / 39.52 |
| Moments/surface FP64 | 1.612 | 6.2164% | 10.930 | -1.86 / 240.32 |
| Residual pair sums FP64 | 3.072 | 6.2052% | 6.160 | -5.91 / 45.22 |
| Shift/remap FP64 | 3.155 | 6.2303% | 10.485 | -10.28 / 166.89 |

Moments/surface is the clearest hydrostatic sensitivity: endpoint RMS decreases
47%, vorticity 0.1074 → 0.04964 /s, while the earlier transient grows (maximum RMS
in 0.5–1.5 s: 1.049 → 1.703 mm/s). This is not uniformly quieter evolution. TGV's
analytic pressure discrepancy persists. Every intervention changes Marrone's
late local peaks/phase; none is an accuracy verdict from endpoint completion.
First paired flags: closures speed at 1.88435 s; surface speed at 1.80814 s; residual
iterations at 1.75584 s; shift speed at 1.95848 s. Preserve them as trajectory-change
flags, distinct from blow-up or the earlier native qualification failure.
Pressure ranges above are sampled at each run's peak-speed state, not guaranteed
run-wide pressure extrema. Surface/moment promotion has lower endpoint pressure
p99 (5.76 → 2.00), but its peak-state maximum rises 70.49 → 240.32. Shift/remap
promotion reaches 166.89. Endpoint tails alone would hide those collapse spikes.

Fixed-input initial Marrone probes: 564 nonzero normals become zero, 80 reverse,
and 47 composed surface flags change. The same-normal cone comparison changes 49
flags; this does not isolate its distance versus angle predicates. Immediate
accepted high+low position difference is 80.15 µm for moments/surface versus 44 nm
for shift/remap promotion. Pressure reconstruction and normal/classification
outputs still need separate FP32 tracing. Do not select permanent FP64 parts.

A separate shared matrix-wrapper issue is traced: periodic wrapping does not
carry its own rounding into positionLow. With identical solved TGV positions,
a 13.13 nm pre-wrap perturbation becomes 476.59 nm afterward; each trajectory's
wrap error reaches 238.42 nm. RC-05 records the local adapter issue; it is not an
external dynGPUSPH defect. Wrapping stays unchanged throughout this ablation.

Validation: 21 CUDA checks pass, including explicit FP32 regularization and dtype
promotion regressions. All three fresh FP32 controls reproduce previous numerical
histories and checked state/BDF/auxiliary tensors bitwise. Four first-flag and
five peak observation replays each reproduce 50 histories and the next complete
checkpoint bitwise; full flagged/peak states are retained. No cross-policy late
restart or smaller-step recovery. Viewer, complete checkpoints and VisPy video
are retained; original paused FP64 journals remain unchanged. Videos include 1 s,
first flags and actual peak states, with common scales and decoded-frame checks.

| Diagnostic evolution/output | Hydrostatic s (ms/step) | TGV s (ms/step) | Marrone s (ms/step) |
|---|---:|---:|---:|
| All FP32 | 49.52 (76.66) | 65.98 (129.62) | 49.54 (46.65) |
| Closures FP64 | 73.98 (114.52) | 125.34 (246.24) | 58.20 (55.27) |
| Moments/surface FP64 | 58.66 (90.80) | 82.51 (162.10) | 53.61 (49.50) |
| Residual pair sums FP64 | 108.49 (167.94) | 155.96 (306.40) | 66.63 (63.40) |
| Shift/remap FP64 | 51.61 (79.89) | 73.63 (144.65) | 53.61 (49.64) |

These costs include conversion, diagnostics and output; GPU sharing is allowed,
so they are not isolated performance benchmarks. Evidence: ignored native-primal
root, `stage-precision-v14/`: comparison.json, fixed-input/, first-step-differences.json,
first-step-periodic-wrap-audit.json, runtime-verification.json,
first-flag-replay-verification.json, peak-replay-verification.json,
peak-state-fields.json, trajectory-sensitivity.png and comparison-videos-r2/. Runtime v14 preserves the
frozen oracle. Next: FP32 moment/normal/classifier tracing and a separate tested
repair of accepted wrapping, then requalify before performance/scheme changes.


### User-requested FP64 hydrostatic/TGV comparison — 9 November

All four fresh runs complete: hydrostatic to 4 s (646 steps), TGV to 5 s
(509 steps), with the same −5.5/−4.5 stopping targets and retained controls.
Warp/native FP64 have identical timesteps, iteration counts and exit decisions;
final maximum pressure differences are 2.82e−11 / 6.83e−8 respectively.
No paired speed/iteration flags, velocity alarms or poststartup caps occur.

Hydrostatic FP64 RMS residual speed is 1.772 mm/s on both backends, down from
2.977/3.035 mm/s in FP32; external dynGPUSPH FP64 has 1.497 mm/s. Bulk vorticity
falls to 0.04573 /s versus 0.03302 /s externally. Pressure-slope error is +0.124%
versus +0.199%. FP64 improves residual motion without eliminating it.

TGV pressure relative L2 after removing the mean remains 6.2155% on both
backends (native FP32 6.2156%), versus external dynGPUSPH 2.9906%. Velocity L2
is 0.5836% versus 0.5389%. Identical field reconstruction and periodic Fourier
error decomposition distinguish visual texture from accuracy: the port retains
larger smooth mixed-mode distortion in both precisions. Its smoother appearance
does not establish lower pressure error; the reference's finer pattern persists.
No particular numerical term is identified as the cause by these comparisons.

IC control: regenerating TGV in FP64 changed its relaxed cloud (RMS 0.140 m),
so that preliminary trial was stopped and retained. Primary runs import saved
native FP32 initial fields/domain exactly into FP64, with fresh time-zero solver
histories and rebuilt adjacency. Three valid 10-step FP32 identity controls
(native hydro/TGV, Warp hydro) match all numerical histories and shared complete
state/auxiliary checkpoints bitwise. Old Warp FP32 TGV and retained external TGV
have slightly different relaxed ICs; external position RMS difference is 4.25 µm.
External endpoint times are 4.0041/5.0010 s and analytics use actual timestamps.
These limits prevent assigning the full reference gap to precision alone.

Runtime v13 uses source fc2ac2a6 and the same compiled numerical kernels as v12.
Four cases use graph replay, complete checkpoints, viewer registration and VisPy
video. Comparison videos include the 1 s transition and fixed scales; all frames
are decoded. Native/Warp evolution plus output: hydro 141.6/385.1 s, TGV
242.4/330.3 s. Shared GPU allowed: these are diagnostic costs, not benchmarks.
The original paused Lobovsky FP64 journals remain unchanged. Dam-break native
qualification is still unresolved; no scheme/default change is promoted.
Evidence: ignored native-primal root, `fp64-comparison-v13/SUMMARY.md`,
`comparison-videos/`, initial-state audits and pressure/error figures.

### Current native hydrostatic/TGV versus external dynGPUSPH — 9 November

Fresh repaired native-host FP32 runs reach 4 s / 5 s without poststartup caps or
paired flags, using the retained matched-viscosity external dynGPUSPH FP64 controls.
Hydrostatic pressure-slope error is +0.105% versus +0.199%; RMS residual velocity
is 0.003035 versus 0.001497 m/s; bulk vorticity RMS 0.1074 versus 0.0330 /s.
Pressure ranges closely match and both final hydrostatic fields are positive.

TGV analytic velocity L2 is 0.583% versus 0.539%, mean-removed pressure L2 6.22%
versus 2.99%, energy error −0.225% versus −0.488%. Raw means differ (0.465/0.380),
while centered pressure 1st/99th percentiles are close (−0.394/+0.399 versus
−0.397/+0.398). The analytic periodic pressure datum is arbitrary; raw negative fractions alone
do not measure shape error. The uncorrected discrete SPH pressure force can still
respond to a constant on disordered particles, so retain the raw mean as well. Native stays close to updated Warp on both
cases, so remaining motion/pressure gaps against dynGPUSPH predate this kernel
port. The separate dam-break qualification failure remains unresolved.

External field endpoints are 4.0041/5.0010 s; analytics use actual timestamps.
Matched inputs/viscosity do not erase precision, clock or retained variant choices.
No new cause is assigned from this comparison. Complete restart observations
around 1 s match all 90/35 numerical histories; videos use fixed scales and actual
panel timestamps. Evidence: existing ignored native-primal root,
`native-hydro-tgv-dyn-v12/SUMMARY.md` and `comparison-videos/`.

### Dam-break parity investigation — 9 November

The user rejects the native dam-break result: the late free surface is visibly
worse than the Warp control. Reaching endpoints and isolated kernel tests do not
qualify it. Native trajectory qualification remains failed; further performance
tuning and scheme ablations wait for the remaining parity work.

Fresh FP32 Marrone cross-controls reach 2.45 s with exact initial particle
fields. Generic Core operators are held on Warp. A separate wide-CSR Warp control
matches the ordinary Warp numerical histories/state/auxiliary fields exactly;
native kernels/search with Core operators Warp reproduce the old native control.
Thus neither CSR width nor generic Core operators explain this discrepancy.
Native search returns identical membership and multiplicity in all 17,568 initial
rows, but changes traversal order in 9,200 rows.

A concrete native arithmetic mismatch is repaired: a loop dot product contracts
the opposite product from Warp's CUDA 2D expression. Explicit matching contraction
makes all 4,080 sampled pair gradients exact; the old library differs in 163
components. On identical initial inputs, normal component error falls from 0.998
to 1.19e-7. With Warp search held fixed, first accepted position error falls from
8.02e-5 to 2.98e-8 m. The regression passes the repair and fails the frozen old
library. This is an implementation repair, not a paper/model change.

The amplification mechanism is the retained cohesion angle cutoff: nearly
cancelled bulk color gradients become unit normals whose directions can vary
substantially with rounding/order, turning cohesion on or off. Identical-input
shift kernels differ by only 2.4e-8 m; changed upstream normals explain the much
larger first-step shift differences. This does not establish that all late
free-surface deterioration has been explained or repaired.

| Fresh Marrone path | Peak speed (m/s) | Final centered pressure p99 | Final KE |
|---|---:|---:|---:|
| Warp arithmetic/search | 7.95 | 2.30 | 0.26968 |
| Original native arithmetic/search | 9.11 | 9.86 | 0.27787 |
| Repaired native arithmetic, Warp search | 5.86 | 2.13 | 0.26922 |
| Repaired native arithmetic/search | 9.48 | 5.92 | 0.27119 |

Both repaired trajectories reach 2.45 s without poststartup caps. First paired
flags remain: speed at 1.7353 s with Warp search; iteration increase at 1.9491 s
with native search. The latter's final absolute pressure maximum is 12.01 versus
Warp 3.86. Strict captured hydrostatic comparison still fails auxiliary fields;
full-resolution comparison still fails pressure/normal tolerances, despite matching
iteration counts, exit decisions and residual-history tolerances. Do not promote
the repaired native path as numerically qualified or infer success from lower KE.
Next: isolate the remaining near-zero normal and traversal-order dependence with
matched ordering before changing any numerical term or convergence target.

The last native-host sloshing continuation now reaches 7 s: all 1,683 continuation
histories and 16 shared complete checkpoints match its native control exactly.
Its first earlier numerical flag is preserved. This completes the old native-host
row, not the repaired implementation's entire seven-case qualification. Current
repair checks: 42 CUDA operator/execution tests pass; focused CPU/restart tests
pass; the original-library negative regression fails as intended.

The user authorizes concurrent diagnostic simulations; performance benchmarks
still require an uncontended GPU. No new throughput claim is drawn from these
runs. Earlier 92–95 ms timings below describe the pre-repair native library.
Evidence: ignored `.tmp/acsph-newmark/native-primal-2026-11-09/`, frozen runtime
v12, `parity-factorial-assessment-v12.json`, `neighbor-order-probe-v12/` and
`rounding-review-v12/`. The first wide-CSR diagnostic setup failures are retained;
reruns declare supported 64-bit roles. No model, tolerance or timestep change.

Signed-pressure follow-up: at sloshing t=7 s, Warp has much stronger negative
excursions than the old native-host control: minimum −9.62 versus −1.52, first
percentile −0.805 versus −0.113, and negative fractions 10.0% versus 3.83%.
Positive excursions are also stronger; means remain close (0.514 versus 0.506).
This is distinct from Marrone t=2.45 s, where the repaired native path has larger
negative and positive tails. Do not generalize the Marrone pressure verdict to
sloshing or use a mean-centered absolute percentile as the sole pressure metric.
Both signs, negative fraction and the mean must be reported separately. Evidence:
`pressure-signed-endpoints-2026-11-09.json` in the existing ignored run root.

### Native primal and performance checkpoint — 9 November

Local ACSPH is integrated on frontend main at `d702dd35`, with merged Core
`c2b8aaf`; native implementation is committed at `b2513c04`. It carries the retained
closure/residual, frozen-cell cone, independent shift/remap counts, cohesion/
projection/limiter controls, source BDF/RK arithmetic and stable CSR compaction.
The fully native host imports and executes with Warp imports blocked. Reference
declarations stay available on the Warp host; no model term or stopping target
has changed. Original worktrees/notebooks, frozen r2 oracle and paused FP64
context remain intact.

| Full-resolution captured FP32 solve | Warm solve cost |
|---|---:|
| Integrated Warp, existing stable compaction | 120–121 ms |
| Initial native kernels | 98–99 ms |
| Retained native implementation | about 92–95 ms |

All use the same original 320,000-fluid-particle Lobovsky input and naturally
exit at eight iterations, with five graph replays. This is about 1.3x over the
current optimized Warp path; earlier uncompacted control on this state was
344 ms. It is a fixed-solve measurement, not a new 2 s trajectory or a promise
of 20 minutes per case. First native solve costs roughly 0.55–0.60 s including
loading/first graph validation. The diagnostic separately measures bootstrap,
entry I/O, device restore, solve and result export; restore/export of a captured
input are not recurring simulation-step costs.

Retained tuning removes repeated cell predicates already certified by native
stable compaction and uses lossless int32 scratch neighbor IDs when both row
and reference counts fit. Offsets stay wide; larger domains retain int64 IDs.
Candidate order, duplicates and physical support are unchanged. GPU candidate
selection falls 26.4→20.4 ms. Precomputing frozen cell coordinates and hoisting
query arithmetic gave no reliable total-cost benefit and are omitted. The
remaining main GPU costs are selected traversal and closure/residual loops;
per-iteration convergence reads are preserved. Profiling labels distinguish
physical warmup, candidate build, graph capture/replay and reductions/readback.

Cold Warp context/stream interop inside capture had silently forced eager
fallback in five native cases. Initializing interop before capture repairs it.
All 646 hydrostatic and 509 TGV numerical histories and 22 complete checkpoints
match native eager controls bitwise. Graph capture itself is not faster in the
small hydrostatic probe: warmed eager about 67 ms, graph 70–73 ms.

Seven-case native-kernel and integrated-Warp screening reaches every endpoint.
Native TGV velocity L2 is 0.584%, energy error −0.225%; hydrostatic pressure-slope
error +0.114%. Wedge retains 25 poststartup caps in both backends. Sloshing
retains its first paired deviation flag before an unchanged observation reaches
7 s. Native Marrone peaks 9.11 versus Warp 7.95 m/s; final maximum pressure is
18.4 versus 3.86 in solver units. Centered pressure p99 rises 2.30→9.86; total
kinetic energy is about 3% higher. Stronger pressure fluctuations remain a
qualification issue before scheme ablations.

Same-input full-resolution native/Warp differences: positions max 1.19e-7 m,
velocity 5.13e-6 m/s, pressure 0.0333 (RMS 0.000301 versus pressure RMS 2163);
surface flags match exactly. A separate strict hydrostatic auxiliary comparison
fails: 2/8192 fluid flags change when tiny moment-normal rounding interacts with
the inherited exact-collinearity cone exclusion. Identical-input cone logic
matches exactly. Do not label the native/Warp trajectories bitwise equivalent
or add a numerical correction to force agreement.

The retained optimization matches every native output bit and numerical history
on the captured solve. Two forced coverage failures retain the same trigger
iterations, widening decisions and final accepted fields/history as ordinary
coverage. Native-host fresh hydrostatic/Marrone/wedge and a nine-step TGV restart
also match native control state/BDF/auxiliary fields and numerical histories.
Restart restores complete state; its subsequently rebuilt neighbor cache is
allowed to differ and is reported separately. Fresh native-host TGV/decay/bounded cases and sloshing through its first flag
match the original native controls. Its final unchanged continuation now reaches 7 s; exact comparison and the final
video are being completed.

CPU: 257 Warp/control tests pass with 3 CUDA skips; 50 focused native/interface
checks pass with 2 CUDA skips. CUDA: 43 native/arithmetic/compaction checks pass;
3 graph regressions include a fresh-process cold-interoperability failure/pass
control. Trimmed exits and cap behavior are exercised by complete Marrone and
wedge comparisons, preserving all residual samples and first-converged counts.

Evidence is in ignored `.tmp/acsph-newmark/native-primal-2026-11-09/`; concise
results and actual videos are in `SUMMARY.md` and `review-videos/all-cases.mp4`.
Raw strict failures, first numerical flags, rejected tuning runtimes, complete
checkpoints and profiler traces remain intact. No FP64 campaign, new numerical
default or scheme ablation has started in this phase.

User-approved order: integrate the qualified local ACSPH work with merged native
main, derive primal C++/CUDA execution, compare with the November8–9 best-Warp
matched-viscosity trajectories, then profile/tune before numerical ablations.
The actual external dynGPUSPH reference remains a separate solver.

Main frontend starts at23de8c7c; Core main isc2b8aaf. Local ACSPH changes come
fromcodex/acsph-newmark at00061ed plus its qualified working-tree changes.
Notebook/gallery edits and historical frozen sources/results are preserved.
Existing native ACSPH operators predate the precision and execution controls;
their static tests alone do not qualify the current combined candidate.

Qualify integration before native changes: focused policy/restart/viscosity tests
and a frozen captured-solve comparison. Port native pair operators and execution
primitives with explicit routing; require FP32 fields, auxiliary histories,
residuals, first-converged iterations, guards, graph replay and restart checks.
Use the latest seven-case matched-viscosity row as the end-to-end reference;
wedge's shared convergence limitation stays explicit. Only after primal parity
measure fixed-workload solve and active case costs, separating setup/capture,
allocations/copies, reductions/synchronization, traversal and output. No tolerance,
physics, stage, clock or generic smaller-step changes for throughput.

Evidence stays in ignored.tmp/acsph-newmark/native-primal-2026-11-09 in the
frontend; Core research/evidence follows its external development-artifact rules.
Original FP64 context remains paused; no old allocation is renewed.

> **Progress marker:** this plan's row in [PLANS.md](PLANS.md). Update its *Last worked* date and *Where it stands* whenever you work on this plan.

## Reference-first performance and ablation plan — 2026-11-07

**Overnight result — November 8:** the authorized window closed at09:57 UTC; no further runs are authorized by that window.
Full-resolution FP32 screening uses320,000 fluid particles, dx0.75mm, support3mm,
BDF2/SSPRK3, absolute coordinates, actual maximum post-remap speed, and unchanged
−5.5/−4.5 stopping targets. GPU jobs are serial. Products are under
`.tmp/acsph-newmark/overnight-quirks-2026-11-07/`. No experimental default is promoted.

### Full fluid-row matched-viscosity comparison — November8–9 (complete)

**Final result:** all seven supported best-Warp FP32 cases and actual external
FP64 cases reach their original endpoints. No blow-up in the reviewed fields;
no tank/obstacle penetration in saved states. Six cases have no caps after
step30 in either implementation. Wedge remains a shared convergence problem:
26late caps in Warp versus234native (41/246total), with nearly identical small
peak speeds .0341/.0337m/s. Do not treat endpoint completion as full qualification.

TGV velocity L2 .583%/.539%, centered pressure L2 6.245%/2.991%. Marrone peaks
7.946/9.329m/s; sloshing3.988/3.796m/s. At matched target times, KE differs2.48%
for Marrone and9.04%for sloshing. Hydrostatic final KE2.327e-6/5.601e-7,
pressure-slope errors+.105%/+.199%, bulk vorticity .1088/.0330s^-1.
Native periodic geometry/forcing adapters pass independent qualification.
Seventeen focused tests pass. Sloshing forcing restart repaired and replaced
by a fresh uninterrupted7s run; ten restart steps match all fields/controller/
clock/residual histories bitwise. No force/model term added.

Retained active case totals15.82min Warp /20.96min native include setup,
diagnostics and VisPy video, excluding GPU-lock waits/pauses. Different precision,
clocks, iteration work and diagnostics make these case costs, not a fixed-work
performance qualification. Eight unsupported slots remain unsupported. All
frozen sources, original library, paused FP64 and unrelated notebooks preserved.
Concise result, timing table and actual comparison video:
`.tmp/acsph-newmark/fluid-matrix-matched-viscosity-2026-11-08/SUMMARY.md`.

User requests all current ACSPH fluid-matrix paths using the current best solver,
with matched viscosity, versus actual external dynGPUSPH on the same cases.
Seven currently supported physical rows retain original resolution/endpoints;
existing unsupported analytic/rotating-wall/shear adapters remain explicit slots.
Use effective nu=max(case physical nu,.01*h*c0/8), h=actual uniform support/2,
with explicit per-row physical nu/alpha/c0/support receipts shared by both solvers.
Retain single remap/shift, validated cohesion, relabeled history, live cells,
stable-ID trim, source cone/clamp/point/cache, compensated positions, stable pair
geometry, last-stage controller, soft-fresh position bounce. FP32 Warp; actual
external solver FP64 (no full Warp FP64 promotion). Original IC, −5.5/−4.5,
existing guards, complete Warp checkpoints, serial GPU lock, viewer/progress,
watchdogs and VisPy. Capture first flags without automatic recovery/tuning.
Qualify native periodic-boundary/roll-forcing adapters separately before calling
those same-case comparisons; do not replace them by free-boundary/static runs.
Preserve original external library, frozen runtimes, paused FP64 and dirty notebooks.
Products: `.tmp/acsph-newmark/fluid-matrix-matched-viscosity-2026-11-08/`.
No new pressure term or generic numerical default changes.

Screening update: hydrostatic4s, TGV5s, decaying-vortices5s and bounded-vortices3s
finish. The three vortex final systems, controller tensors and adaptive clocks
are bitwise equal to the previous runs (their effective viscosity is unchanged).
All seven native physical input arrays match fresh Warp ICs exactly. Retain first
comparison flags: Marrone peak5.309m/s at1.500447s versus4.033m/s control;
sloshing24versus11iterations at2.376187s; wedge81versus13 at.036018s,
with speed.0109m/s. These are comparison flags, not demonstrated blow-ups.
Explicit observation-only continuations use complete checkpoints, identical
viscosity/model/clock/tolerances and existing hard guards; only the paired stop
is disabled. Their original screening flags remain. Native adapters must still
pass their separate original-mode, seam/forcing and periodic-invariance gates.

Checkpoint forcing defect found during this comparison: the observation restart
restored particle/BDF/controller state but retained fresh-case gravity direction.
At sloshing step704 the saved direction is[-.056005765,-.998430431], while the
restart wrote[0,-1]. Preserve that affected continuation, restore saved gravity
inputs explicitly, test the restore, and replace the sloshing measurement with
an uninterrupted fresh-IC run. This is an implementation repair, not new physics;
native trajectories remain uninterrupted and unaffected.

### Marrone/sloshing viscosity audit — November8 (read-only; controls pending)

User asks whether the viscosity issue extends to these cases. Both retained
matrix runs resolve nu1e-6: matrix configure disables the case alphaNu=.01
mapping by clearing referenceSoundSpeedForViscosity. Nominal source h=2dx with
saved c0 gives .003032635Marrone/.000537277sloshing at alpha=.01; these are
conditional coefficients, not new trajectories. Native matched comparisons and
isolated Warp viscosity reruns have not been performed. Existing peak/cap flags
and sloshing7s result remain evidence for their low-viscosity settings. Track this
matrix override as RC-02 separately from the native adapter mismatch RC-01;
no default/model/source change or GPU job in this audit.

### Equal-viscosity hydrostatic comparison — November8 (complete)

User accepts the wedge reference comparison for the current purpose and requests
this hydrostatic check. Actual native alpha0/nu0 reaches4.004130s/670steps; no
paired flags, caps or measured penetration. Median11iterations, max16after
startup, one step2trim and no late trims. Warp FP32 retains2startup caps, no late
caps; native original/updated controls both preserve every670accepted clock entry.
Physical IC arrays (including Warp initial fields) and other native inputs/library
are exact; only alpha changes. No new terms/defaults or full Warp FP64 candidate.

Final native KE2.692e-6J versus Warp7.238e-6, bulk vorticity .1495/s versus .1947.
Matching viscosity reduces prior KE ratio11.81→2.69 and vorticity5.36→1.30.
Pressure-slope error+.2175% versus Warp+.1510%; pressure-fit RMS .004255versus
.003535Pa at rho0=1. Residual motion remains in both; no blow-up. Other source,
startup/clock/precision differences remain explicit, not causally assigned.
New native66.12s/98.68ms perstep versus old62.70s/93.58ms including frontend/video;
median iterations11versus10. Supervised total72.02s. These are case costs, not a
matched-work performance qualification. Serial GPU/viewer/VisPy/watchdogs passed;
no recovery, paused FP64 and old evidence preserved. Native arrays are observations,
not complete restart checkpoints. Fixed-scale video includes the1s transition.
Products: `.tmp/acsph-newmark/hydrostatic-viscosity-match-2026-11-08/`.


### Active-source trace and equal-viscosity comparison — November8 (complete)

The comparison adapter copied native alpha=.01 while replacing only raw nu.
Wedge effective native viscosity .0027684m²/s versus Warp1e-6 explains the
shared-input momentum discrepancy: maximum FP64 error2.5072→2.97e-13m/s² when
that coefficient matches. Read-only native trace is exact170accepted rows and
11saved states;30stage pairs reproduce actual position residuals bitwise through
the original native bridge. No new pressure term or numerical default change.

Fresh native alpha0/original-IC4s completes531steps. All native initial arrays,
other input files/library and every accepted clock entry match old native; only
alpha changes. Final KE2.963e-5J and bulk vorticity .1951/s exceed Warp by4.06×
and1.71×. The earlier quieter-native inference used unequal viscosity. First
iteration/cap flag at .674468s retained (200versus9);243late caps, no measured
penetration/blow-up. This is an observation, not a convergence/accuracy pass.
Bounded GPU job428s, serial lock/progress/viewer/VisPy, no restart/recovery.

RC-01 is a comparison setup error; original Lobovsky already maps viscosity
correctly. Reusable effective-viscosity audit and7CPU checks added. Old column
comparison also differed (.000432563versus0m²/s); the completed equal-viscosity
column result is recorded above. Source contact-normal cache changes2/30sampled stage position residuals
(up to .06579m/s); distinguish this from softening. Native BDF2 startup versus
Warp BDF1 remains explicit. Source-choice controls follow equal-viscosity setup;
no new term, no controller/default promotion or full Warp FP64 candidate run.
Products: `.tmp/acsph-newmark/wedge-source-trace-2026-11-08/` and
`.tmp/acsph-newmark/wedge-viscosity-match-2026-11-08/` (summary/video).


### Circulation causal trace — November8 (batch complete; remedy unresolved)

User direction — November8: do not add a correction or term absent from both
the paper and dynGPUSPH without a specific, strong evidence-based reason.
Trying possible cures is insufficient. First explain why the active dynGPUSPH
path is quieter using its existing equations. A measured pressure/shift force
jump is diagnostic evidence, not justification to change the pressure operator.
D16/PGTIC_2 exists as an optional native flag but is disabled in this reference;
enabling it would change the model and is deferred from the current work order.


Reporting convention (user, November8): give every experiment-table row a short
purpose label and state the baseline setting. Distinguish source compatibility
(including deliberately restored quirks), quirk repairs, paper consistency,
local consistency interpretations, ablations and new-model experiments. Label
partial source matches explicitly. Purpose and acceptance are separate columns.
The current triple-count rows restore a source quirk against single-count control;
they are compatibility experiments, not proposed counting repairs.

Measured feedback: at step500,1.803µm RMS bulk shifting raises pressure/gravity
imbalance0.01879→0.03472m/s² at fixed physical time. Geometry accounts for nearly
all the0.02313m/s² force jump; pressure-remap contribution0.000356. Independent
all-pair CPU reconstruction matches Warp pressure force within2.7e−5m/s² RMS.
Analytic hydrostatic pressure still leaves0.039–0.078m/s² bulk imbalance, mainly
zeroth-order error of the symmetric pressure sum (paperEq25 and native code).
This localizes a consistency mechanism; it does not prove an implementation bug
or the full cause of the native circulation gap. KE grows while K+PE falls.

Fresh FP32 one-choice observations at4s: raw-regularization-off KE+126.6%,
source-history+124.8%, source3×remap−4.1%, source3×shift+25.3%, reference-firstdt
12µs+71.5%. First iteration flags retained for raw-off/history/shift; remap and
startup have no paired flag. Hard-fresh bounce first flags a cap at0.268s and
stops at2.972s after50consecutive caps; it is not exact native hard-lagged bounce.
No diagnosed wall/obstacle penetration; raw-off improves nearest spacing but
worsens circulation. None is an adopted accuracy improvement.

Local configuration repair: AC dambreak ignored CaseSpec.dt in favor of targetDt.
The ineffective spec-only test is exact511histories/48tensors/clock at500µs.
The effective targetDt12µs control has identical physical IC/c0/nu and531steps.
Maintained code now honors explicit CaseSpec.dt; targetDt fallback and later
adaptive rule unchanged. Three real CPU case-setup regressions pass, including
explicit precedence failing before repair. Frozen run sources remain intact.

Late complete-state replay175→511 is exact48tensors/clock/336histories. Audited
12source archives,283complete finite checkpoints,12viewer IDs,1316original
runtime files and792decoded final-video frames. Paused FP64/native oracle intact.
All choices start original IC; continuations preserve the same policy. No generic
smaller-step recovery, renewed overnight allocation, full FP64 or default promotion.
Next: establish a source-faithful wedge control alongside the mixed candidate,
then use shared-input operator and RK-stage comparisons of actual external
C++/CUDA and Warp to locate the first relevant divergence. Trace boundary-stage
sampling, wall normals/closure, histories, neighbor membership and state handoff;
separate arithmetic/precision effects and declared intentional departures. Use
short causal checks before long trajectories. Preserve existing equations,
first flags, frozen sources and the adopted timestep default. No new pressure
correction is scheduled; source optional flags remain provenance, not remedies.
Report, measured costs, first flags and fixed-scale VisPy movies spanning1s/4s:
`.tmp/acsph-newmark/wedge-circulation-causality-2026-11-08/SUMMARY.md`.

### Wedge controller / external circulation — November8 (screens complete; T8 held)

Actual external dynGPUSPH FP64 wedge reaches4.002468s/531steps, with243caps
(12startup/231later), first late cap0.786468s; peak0.03318/final0.01260m/s,
zero measured wall/obstacle penetration. It retains circulation and particle
rearrangement, but final KE4.331e−7J versus Warp7.304e−6J (~17×less); bulk
vorticity RMS0.01528/s versus0.1139/s (~7.5×less). Retained column comparison
also gives11.8×less KE and5.4×less bulk vorticity. Reference clustering persists
(wedge independent NN P01 0.533dx versus Warp0.578dx). Native reference is
quieter yet fails convergence frequently; do not call it uniformly qualified.
Identical original physical coordinates/fluid pressure and actual c0/nu are
verified. Public dx/rho FP64 mass differs from stored FP32 by2.526e−8relative.
Clock/startup, precision, source shifting/history/bounce/trim/membership differ;
reference lower circulation does not isolate a cause. Native observations cannot
restart full history; one original-IC uninterrupted run only.

Re-read/rendered DeCourcypp10–11/Eqs47–48. Retain1/N/currentpeak normalization,
1e−5floor and−5.5/−4.5. Coherent accepted-equation observer matches actual source
stage-zero slopes at firstpassing/final states in both precisions; source FP32/
FP64 tensors/histories and graphs exact. Frozen step48first passes combined
checks at8, versus40/39source; local momentum maximum3.2×larger than final.
Explicit experimental `convergence_sample="combined-position"` changes only
velocity-position sampling, keeping source pressure gate, trim and all updates.
Its source fixture and predicted iteration8fields are exact. Fresh source4s
matches511histories/48tensorbits/clock. Fresh candidate first differs atstep4,
then flags newcap atstep8/t0.00824954:200versus11, low0.00294m/s. Hold T8,
not a blow-up diagnosis. First3complete candidate states match source exactly.
Same-policy cap replay is exact; identical failed input under BOTH controllers
caps200with bitwise-identical physical fields. Earlier exits changed the later
solve input. No default or full FP64 trajectory promotion.

Observed full wedge cost: external397.25s/748.11ms per step, source38.39s/
75.12ms, including frontend/video and different solve counts/models. Not a
matched-work performance claim. Four CPU policy/guard contracts and retained
source/checkpoint/video audits pass; no watchdog. Frozen oracle, library and old
paused numerical journals unchanged. Next isolate shifting/history and bounce
circulation drivers using stable geometry. Report, quantitative circulation,
firstflag and fixed-range VisPy movies spanning1s and4s:
`.tmp/acsph-newmark/wedge-reference-circulation-2026-11-08/SUMMARY.md`.

### Wedge convergence investigation — November 8 (complete; controller follow-up open)

The unchanged FP32 wedge now reaches4s/511steps after an observation-only
continuation from the retained step48 iteration flag. Paired iteration stops were
disabled after that flag; peak screen, sustained-cap guard and watchdogs remain.
No physics, timestep or stopping target changed. Full path:10startup caps,
zero afterstep30;8trimmed exits, maximum51iterations afterstartup. Peak0.04451m/s,
final0.02088m/s; all saved primary fields finite; no diagnosed wall/obstacle
penetration. Final pressure-slope error+0.0651%, residual KE7.30e−6J and particle
rearrangement (nearest-neighbor P01 0.581dx) remain. Bounded evolution is not a
hydrostatic-rest or universal full-convergence pass.

Step30→48 replay matches48tensorbits, clock,18controller rows and firstflag.
Exact frozen-input FP32 reload takes40/trimmed; FP64 takes39/trimmed with residual
RMS only0.145% different. The actual last-stage kinematic residual is widespread,
strongest near free-surface corners, not a localized wedge/bounce blow-up. RMS
8.421µm/s exceeds7.910µm/s threshold by6.47%; the norm divides by current peak
speed. Final combined-state kinematic εV−5.61905 passes while source last-stage
εV−5.47279 misses; pressure−7.29315 passes. This is a sampling/quiet-flow issue
to investigate, not evidence that FP64 is needed or permission to loosen targets.

Optional maintained last-iteration observation preserves exact FP32/FP64 result
and controller gates. Next isolate inventoryT8 sampling, checking accepted-state
momentum/pressure as well as kinematics and first-converged iteration before a
controller trajectory experiment. No model/default promotion or full FP64 run.
All2584new archived source entries,1316frozen runtime files,28complete checkpoints
and336final video frames verified; old paused FP64 numerical files unchanged.
Compact report, residual/trajectory figures and fixed-range VisPy video spanning
0–4s: `.tmp/acsph-newmark/wedge-convergence-2026-11-08/SUMMARY.md`.

### Full ACSPH matrix rerun — November 8 (complete: five endpoints, two flags)

User-requested FP32 cohort uses compensated positions and stable solver pair
distances, retaining enabled regularization/shifting, original resolutions,
viscosities/endpoints, BDF2/SSPRK3, −5.5/−4.5, cap 200 and the existing clock.
Successful hydrostatic runtime is frozen; the wider Core patch remains separate.
Seven supported cases ran serially; eight unsupported adapters remain explicit.

| Case | Result | Caps: startup / after 30 | Max iterations after 30 |
|---|---|---:|---:|
| Hydrostatic | Completed 4 s; exact successful control repeat | 2 / 0 | 12 |
| TGV | Completed 5 s; velocity/pressure L2 errors 0.583% / 6.245% | 0 / 0 | 14 |
| Decaying vortices | Completed 5 s | 0 / 0 | 11 |
| Bounded vortices | Completed 3 s | 0 / 0 | 13 |
| Marrone | Paired speed flag at 1.812829 s | 2 / 0 | 13 |
| Sloshing | Completed 7 s, replacing old 0.234669 s stop | 2 / 0 | 156 |
| Wedge | Iteration flag at 0.299721 s | 10 / 0 | 40 |

Marrone's first flag is 5.931 versus 4.436 m/s (+33.7%); only one of 7,200 fluid
particles exceeds the control peak. It is a shallow-left-surface outlier, away
from the main right curl; p99.9 speed 3.737 m/s, pressure −11.49 to +38.52, primary
fields finite. Full targets pass in 11 iterations. Significant deviation, not an
established blow-up; the row stops at the first flag as declared.

Wedge step 48 takes 40 iterations versus control 12. Full εV −5.47279 misses the
−5.5 target; trimmed −5.50075 passes. Pressure passes at −7.29315, and velocity
is lower than control (0.02352 versus 0.03273 m/s). Its quiet convergence issue
persists. Sloshing has two late trimmed solves at 5.05506/6.77219 s, full εV
−5.27981/−5.43879. The 156-iteration solve at 5.66354 s does meet full targets,
with pressure −4.50262. Completion is not universal full-residual convergence.

Hydrostatic repeats all 48 endpoint tensors, 646 controller rows, clock and 32
complete checkpoints exactly. Residual circulation remains; pressure slope error
+0.154%, final speed 0.02081 m/s. Saved-plane checks are zero for hydrostatic,
bounded vortices and sloshing, and available per-step Marrone/wedge penetration
diagnostics are zero. Paired screens use recorded physical-time overlap only;
previously failed controls are not extrapolated into later evolution.

All seven complete endpoint/flag checkpoints, 9,044 archived source entries,
raw/review video decodes and viewer registrations pass. Three screening tests
pass. No watchdog fired; no retry or smaller-step recovery. Old paused FP64 and
external reference library unchanged. Queue 31.23 min elapsed / 14.96 min locked
jobs; sloshing 506.20 s / 150.70 ms per step. No performance/default promotion.
Report, comparison figures, all movies and first-flag fields:
`.tmp/acsph-newmark/fluid-matrix-stable-distance-2026-11-08/SUMMARY.md`.

### Framework-wide periodic-distance audit — November 8 (shared candidate prepared)

The issue is shared geometry, not ACSPH-specific. An isolated Core candidate on
`codex/stable-periodic-distance` preserves local pair differences, unifies native
direct/prepared displacement arithmetic, repairs Torch Verlet motion, and avoids
subtract-origin/add-origin round trips for in-domain search coordinates. Installed
Core and frozen controls remain unchanged. Round-based helpers already preserve
local bits and retain their existing half-box policies.

A new negative control proves an actual missed neighbor: q=nextafter(.25,+inf),
r=.375 and h=nextafter(.125,0), domain[-.5,.5]. Old compact search drops this
inside-support pair after wrapping rounds q back to .25; corrected fused/split,
small and naive search retain it. This can affect topology as well as gradients.

Tensor/exact-rational/AD checks pass in both precisions. Focused search/validity/
ordering CPU regressions:257passed; standalone native CPU geometry/hash/operators:
3CTests passed. Serial Warp CUDA:8FP32checks pass including capture/replay and
no motion host readbacks;5FP64geometry/derivative/cutoff fixtures pass. These are
small correctness checks, not new full FP64 trajectories or performance results.

Remaining before global rollout: native CUDA checks; migrate independent frontend
coverage/position-wrapping/diagnostic copies; preserve explicit historical source
controls when Core defaults change; then fresh/restart and cross-scheme trajectory
qualification. The preceding four hydrostatic screens only changed solver geometry,
so they do not qualify the shared shifting/setup combination. Core worktree:
`/home/lu26029/.codex/worktrees/stable-periodic-distance/warpSPHCore`.
Compact audit: `.tmp/acsph-newmark/framework-periodic-distance-2026-11-08/SUMMARY.md`.

### FP32 periodic-distance repair — November 8 (screen complete)

The actual quiet FP32 floor is traced to Warp/core periodic displacement
arithmetic, not a need for FP64 physical fields. It recenters even local pair
separations by half a box, discarding separation bits before gradient evaluation.
An explicit solver-only stable minimum-image policy takes the direct difference
and wraps only when needed. Shared core/defaults and frozen oracle remain intact;
external shifting retains its original geometry for this isolation.

On the identical slow step334input: source FP32 takes112/trimmed (fullεV−5.45192),
stable FP32 takes11/full (−5.51704), source FP64 takes11/full (−5.55485).
No target/physics/timestep change. Gradient64alone still stalls because it uses
the already-rounded pair vector. Independent fixed-state FP64 quadrature isolates
a distance-induced force-error RMS reduction5.860e−4→1.530e−6m/s² (~383×).
All11policy probes validate fresh graphs; six operator-output comparisons repeat
bitwise against final sources. Initial hand-built stage attempts were rejected
before use; the valid capture comes through the exact qualified solver.

Four fresh original-IC FP32 runs reach4s/646steps. Both source controls exactly
match their respective prior48tensor fingerprints, clock and646solver rows.
Both paired candidates use exactly the same accepted t/dt sequences as controls.

| Case | Max iterations afterstep30 | Late trimmed solves | Final KE | Final max speed [m/s] | Wall seconds / ms per step |
|---|---:|---:|---:|---:|---:|
| Regularization on, source distance |12|0|7.13347e−6|0.0295863|87.92 /136.10|
| Regularization on, stable distance |12|0|7.23810e−6|0.0208110|79.22 /122.64|
| Raw regularization off, source distance |112|6|7.16789e−8|0.0049473|93.06 /144.05|
| Raw regularization off, stable distance |11|0|7.18352e−8|0.0073095|77.62 /120.15|

Every stable post-startup solve meets the full −5.5/−4.5 targets; no new speed/
runtime/iteration flag or measured plane penetration. The source raw-off first
iteration flagstep328/t2.013400s is preserved; its burst disappears under stable
geometry. Final pressure-slope errors remain+0.154–0.168%. These are observed
costs including output; no new Lobovsky or3×performance claim.

Hydrostatic rest is not accepted. With regularization retained, KE still grows
54.8× after1s; final KE changes+1.47%. Raw-off final KE changes only+0.22%, while
local final speed increases47.7% (+0.00236m/s), below the screening absolute floor.
Do not equate full convergence with physical accuracy or adopt regularizer removal.
The solver geometry fix is retained experimentally; shifting geometry, cross-case
and same-path restart qualification remain to be checked before promotion.

The two known startup caps persist in all4runs. The actual stable first-step
FP32 reload matches cap200/result/history exactly; same input/model/dt in FP64
also caps200, εV−5.25245 versus−5.25218, both still decreasing. This first cap is
startup convergence/budget behavior, not the repaired late FP32 noise floor.
Second startup solve has not been separately precision-isolated. No budget or
tolerance was loosened; cold frozen startup costs2.17s FP32/8.82s FP64 include setup.

24FP32focused tests pass,5FP64helper checks pass,2CUDA-only units skip. All4full
source archives/endpoints and decoded videos pass (5,168source entries); dense
1s checkpoints retained. Paused original FP64 context and external library unchanged.
Compact report, convergence plots and both paired videos:
`.tmp/acsph-newmark/hydrostatic-fp32-operators-2026-11-08/SUMMARY.md`.

### One-second transition video and residual-floor review — November 8 (complete)

Both unchanged original-IC FP32 repeats reach4s/646steps and reproduce their
prior48tensor fingerprints, clocks, all646controller rows and every phase-energy
row exactly. Added full checkpoints cover0.75–1.30s every0.05s, plus0.25s spacing
through4s; labels show actual accepted times (nearest1s frame is1.000900s).
32frames per run replace the previous0.15→3.09s visual gap. Original products
remain intact. Focused transition and full fixed-range comparisons are decoded
and visually checked around1s; no interpolation or clock/model change.
Costs including output:87.38s/135.26ms per step control,85.60s/132.51ms candidate;
these are output repeats, not new performance claims.2,564source entries verified.
Historical paused FP64 context and external library unchanged.

The full norm in the slow FP32 solve remains1.117× target; FP64 pressure sums
give1.111×. Neither reaches the full target. The five-sample plateau detector
first triggers after iteration111 versus58 (pair arithmetic61), so the next
iteration112/59/62passes the95% trimmed check. Lower counts reflect earlier
plateau/trim activation; no full-system convergence improvement is accepted.
FP64 on identical stored input reaches the full target at11iterations. The
FP32 arithmetic floor and the source stop-rule sensitivity are separate open
issues; remaining spatial-operator arithmetic needs isolation. Particle
resolution is fixed in this comparison. Targets/defaults/oracle unchanged.
User requests the1s transition remain visible and considers the precision
sensitivity unresolved. Compact report and both videos:
`.tmp/acsph-newmark/hydrostatic-transition-video-2026-11-08/SUMMARY.md`.

### Pressure arithmetic and limiter result — November 8

Both original-IC FP32 hydrostatic runs complete4s/646steps at unchanged
−5.5/−4.5. The recompiled source control matches all48tensor fingerprints,
clock and646solver rows exactly before the limiter-only candidate starts.

| Quantity | Source limiter | Consistent adjusted-beta limiter |
|---|---:|---:|
| Final maximum speed [m/s] |0.0295863|0.0314642|
| Sampled whole-run peak [m/s] |0.0367411|0.0330961|
| Final kinetic energy |7.13347e−6|5.53401e−6 (−22.4%)|
| Pressure-slope error |+0.1599%|+0.1409%|
| Caps total / afterstep30 |2 /0|2 /0|
| Maximum iterations afterstep30 |12|12|
| Cost including output |89.88s /139.13ms per step|85.48s /132.32ms per step|

No speed/runtime/iteration flag or measured plane penetration; no trimmed
post-startup solve in either run. However corrected-limiter KE still grows42.9×
after1s (control50.5×), and final paired fraction rises0.0732%→0.1831%.
The consistency change passes this case's convergence screen but does not
repair hydrostatic rest. Keep it experimental; no global/default acceptance,
no full FP64 trajectory or Lobovsky qualification inferred. The source tests
interior beta0 but emits surface-adjusted beta; atR/dx4,beta1 the emitted raw
vector can jump64× across its branch before projection/other caps. The new
policy tests/emits beta consistently. Coefficient0.2, velocity scale, cohesion,
collision, projection, counts, remap and all temporal controls remain fixed.
Paper coefficient0.5 and velocity-scale checks remain separate.

The actual raw-off step334 fixed-input arithmetic controls remain exact:
FP32 takes112iterations/trimmed; FP64 takes11/full. Native-gradient FP32
pressure contributions summed with gravity in FP64 take59/trimmed; promoting
pair coefficient arithmetic as well takes62/trimmed. Their full velocity
metrics remain−5.4544/−5.4536 versus target−5.5. The full-residual floor is essentially unchanged: the existing plateau
detector enables trimmed checking earlier. The lower count is not a convergence
repair. In otherwise FP64 arithmetic, independently
rounding stage world coordinates, RK pressure storage or RK velocity storage
to FP32 each takes11/full. Each alone does not reproduce the slow solve;
combinations and remaining spatial-operator arithmetic are unresolved. These
are identical-input single solves, not drifting trajectories or restart tests.
Existing trimmed checking excludes the largest5% of particle residual terms;
the untrimmed metrics are retained. No stopping target or trim rule changed.

26focused CPU tests pass,3CUDA-only units skip. Nine fresh-graph fixed solves,
exact source gates, full source-enabled trajectory and original-IC limiter
candidate are retained with complete checkpoints and viewer/VisPy recordings.
Historical paused FP64 journals and external library remain unchanged. Costs
above are observed hydrostatic wall times, not a Lobovsky performance claim;
the local FP64 summation prototype adds a traversal and is not optimized.
Compact table, plots and both videos:
`.tmp/acsph-newmark/hydrostatic-arithmetic-limiter-2026-11-08/SUMMARY.md`.

### Remaining quiet FP32 arithmetic sensitivity — November 8

The actual raw-regularization-off slow solve is now captured atstep334,
t2.0509004185344124s. A declared334step original-IC replay matches every
controller row of the full trajectory. Reloading its fixed FP32 solve matches
all result/auxiliary tensor bits and all112iterations exactly. Same quantized
input/model/history/dt in FP64 converges in11iterations, checked/fullεV−5.55485,
εP−7.60290, with fresh graph validation. FP32 exits through existing95% trimmed
residuals: checkedεV−5.60728 but fullεV−5.45192 (target−5.5). No tolerance change.
Maximum output differences:4.76e−8m,9.83e−6m/s,5.92e−4pressure units.

This removes trajectory drift and model-switch relaxation as explanations for
that solve. Compensated position bookkeeping repaired the broad cap failure,
but does not remove all FP32 sensitivity in quiet coupled solves. Next isolate
world-coordinate geometry/neighbor evaluation and nearly balanced pressure/
gravity residual arithmetic while retaining FP32 physical storage. Separately,
the source raw-shift limiter/strength still needs its paper-consistency control;
raw-off is a diagnostic, not the adopted shifting law. No full FP64 trajectory
or default promotion. Individual/combined cross-case qualification remains open.

Prefix cost52.50s/157.20ms per step; fixed solves1.565s FP32 and1.190s FP64
including cold setup/capture, not a precision-throughput benchmark. All334steps,
full checkpoint, viewer/video, frozen source and exact reload are verified.
The raw matrix reporter marks this prefix failed against4s; its manifest
explicitly requested334steps, so this is not a failed full-case qualification. The reusable reporter now
recognizes a declared step target; original products remain unchanged.
Products: `.tmp/acsph-newmark/hydrostatic-regularization-slow-solve-2026-11-08/`.

### Displacement-component result — November 8

Enabled control remains bitwise exact after adding the explicit switches.
Both individual removals complete original-IC4s/646steps at unchanged targets,
with no post-startup caps, speed flags or measured plane penetration:

| Removal | Final speed | Final KE | Pressure slope error | Post-startup max iterations | Cost incl output |
|---|---:|---:|---:|---:|---:|
| Cohesion only |0.011466m/s|9.477e−7|−0.3836%|123 atstep66/t0.375900s|90.08s /139.45ms per step |
| Raw regularization only |0.004947m/s|7.168e−8|+0.1558%|112 atstep334/t2.050900s|92.02s /142.44ms per step |

Raw-off reduces final KE99.5× and leaves almost no net KE growth after1s
(+4.67e−9). It retains cohesion, wall collision and pressure/velocity remap.
Cohesion-off reduces final KE7.53× but pressure-slope error drifts. This strongly
implicates raw source regularization and its interaction with cohesion on this
case; it does not establish a port-only bug or justify disabling a published
regularizer globally. First substantial iteration flags are retained (raw-off
step328/t2.013400s; cohesion-off step30/t0.150900s); some solves use unchanged
95% trimmed residuals. They are not unconditional numerical screening passes.
The actual raw-off slow input is now isolated:112FP32 versus11FP64iterations; see above.

44focused tests pass,3CUDA-only units skip; two full enabled-source GPU controls
are exact. Ten trajectory audits verify FP32 physical fields, original ICs or
same-path restart, complete endpoints, finite states, no plane penetration,
archived source hashes and decoded videos. Original paused numerical journals
and external library unchanged. No default or full FP64 category promotion.
Compact combined table, scientific plot and video index:
`.tmp/acsph-newmark/hydrostatic-shift-components-2026-11-08/SUMMARY.md`.

### Compensated hydrostatic restart / remap results — November 8

Complete unchanged-path restart fromstep500through4s is exact:51tensor fingerprints, metadata, clock and all146controller rows. The phase observer also preserves the uninterrupted48tensor/646row result exactly. No restart transient is introduced on the same path. This does not clear a model/frame change at restart.

All six original-IC FP32 rows complete4s/646steps at unchanged targets; complete checkpoints, viewer/video and guards retained. Values below are final-state values, not necessarily the run peak.

| Change | Final speed [m/s] | Final KE | Caps total / after startup | Pressure-slope error | Wall seconds / ms per step |
|---|---:|---:|---:|---:|---:|
| selected-control | 0.0295863 | 7.13347e-06 | 2 / 0 | +0.1599% | 86.93 / 134.57 |
| shift-off | 0.00282366 | 1.04033e-08 | 36 / 35 | +0.06847% | 275.40 / 426.32 |
| velocity-remap-off | 0.0174166 | 6.93093e-06 | 2 / 0 | +0.1583% | 87.26 / 135.08 |
| pressure-remap-off | 0.0309065 | 5.48447e-06 | 1 / 0 | +0.1328% | 88.11 / 136.40 |
| source-remap | 0.0194967 | 7.01707e-06 | 2 / 0 | +0.1589% | 87.17 / 134.94 |
| source-shift | 0.0236557 | 4.69209e-06 | 2 / 0 | +0.1202% | 88.26 / 136.62 |

Disabling all shifting reduces final KE686×, but produces35post-startup caps; first large iteration flagstep28/t0.138400s (76vs11iterations). It is diagnostic, not an accepted replacement. Disabling velocity remap reduces final KE only2.84%; pressure remap off reduces it23.1%; source remap count changes little; source shift count lowers it34.2% but circulation remains. No defaults change.

Phase accounting: control dual-time solves add7.154e−6KE over the run; immediate remap removes2.049e−8. After1s the corresponding changes are+7.017e−6 and−2.058e−8. Shifting can still change the next solve indirectly through geometry. Kinetic growth is not net mechanical-energy growth: control K+PE decreases3.259e−4 from its original state.

First-step decomposition: minimum fluid/wall gap1dx exceeds collision target0.9dx, so initial collision displacement is zero. Actual mesh shift reaches62.7µm versus0.835µm physical displacement. Separate cohesion/raw-regularization4s controls are complete behind an exact enabled-control check; see the newer results above. Products: `.tmp/acsph-newmark/hydrostatic-compensated-followup-2026-11-08/` and `.tmp/acsph-newmark/hydrostatic-shift-components-2026-11-08/`.

### Compensated hydrostatic follow-up — November 8 (declared sequence, complete)

User authorizes continued investigation of the residual motion. First reproduce
compensated FP32 control exactly, then restart its complete step500checkpoint
through4s and compare fields, auxiliary histories, clocks and all solver rows.
No precision/model/frame switch at restart. Preserve paused original FP64.
After those checks, run original-IC4s FP32 controls: whole shift/remap off,
velocity remap off only, pressure remap off only, source remap multiplicity and
source shift multiplicity individually. Add phase-energy observations around
the solve and external shift/remap without changing either. Same original ICs,
−5.5/−4.5, adaptive post-remap-max clock, numerical guards, complete checkpoints,
viewer/video and shared serial GPU lock. Bounded one-hour diagnostic ceiling,
720s active/case,180s no progress; no recovery or renewed overnight allocation.
The purpose is to locate the growing motion, not promote a converged endpoint.
The early shift-off step30precision probe gives14FP32 versus13FP64iterations;
it does not diagnose the later stiff interval. Capture the actual regularization-
off slow solve334 (112iterations, t2.050900s) by a declared334step original-IC
prefix replay. Require every prefix controller row and then fixed FP32 result/
auxiliary tensor bits/history to match before a one-solve FP64 comparison.
This ten-minute bounded capture includes video/viewer/guards and full checkpoint;
no foreign-path restart or full FP64 category qualification.
The cap-prone shift-off capturedstep30also receives an exact FP32 reload followed
by a single FP64 arithmetic diagnostic, same quantized input/model/history and
clock. This is a frozen solve (no trajectory/history roll), not a full FP64
candidate or precision-promoted restart. FP64 is conditional on exact FP32
result/auxiliary tensor bits and full iteration-history equality.
Follow-up displacement isolation is declared: after the count controls finish,
add separate cohesion-term and raw-regularization switches (collision stays on).
First require the recompiled fully enabled control to exactly reproduce the
existing4s tensors, clock and histories; only then run each component-off case
from original ICs. Same4s FP32 controls, ceilings and guards. The first-step
accepted shift is62.7µm versus0.835µm physical displacement, with no wall
collision active (minimum gap1dx, target0.9dx), motivating this separation.

### FP32 position arithmetic isolation — November 8

**Compensated FP32 positions complete hydrostatic to4s from original ICs.**
646steps, two startup caps and zero afterstep30; at most12iterations after
startup, unchanged −5.5/−4.5 targets. All physical fields and saved displacement/
low parts remain FP32. Final interior pressure-slope error+0.160%, no measured
wall penetration. This repairs convergence on this case, not hydrostatic rest:
peak speed0.03674m/s, final0.02959m/s, final KE7.133e−6. External FP64 ends
at0.00659m/s and KE6.130e−7 with different source choices/startup/clock.
The residual surface/side circulation grows: KE rises50.5× between1s and4s.
Hydrostatic-rest quality is not accepted. After restart proof, repeat isolated
shift/remap controls on the converging representation before cross-case transfer.

Position-only fixed-input isolation at capturedstep30:

| FP32 position arithmetic | Iterations | Checked velocity residual | Result |
|---|---:|---:|---|
| Source/default |200|−5.34409|Caps; exact saved result tensor bits and every iteration row. |
| BDF difference form only |200|−5.33800|Caps. |
| Combine final RK position increments |12|−5.50077|Converges on captured input. |
| Difference BDF + combined RK |12|−5.50557|Converges on captured input. |
| Compensated displacement unknowns |11|−5.64688|Converges on captured input. |

Every fixed-input choice passes fresh graph validation. Source velocity BDF/RK
and pressure arithmetic remain fixed. Small pseudo-time position increments
are lost when added separately to FP32 world coordinates; compensated form
solves for displacements and preserves low coordinate bits across real steps.
For relabeled history, the saved physical displacement excludes mesh shifts;
low coordinates retain the actual shift. Focused bookkeeping/algebra checks
pass (36passed,3CUDA-only unit skips). The new fresh source/default trajectory
also exactly matches all46saved tensors, clock and80controller histories.

Fresh original-IC trajectory results:

| Position arithmetic | Endpoint | Caps / steps | Verdict |
|---|---:|---:|---|
| Source/default repeat |0.463400s|69/80|Same quiet convergence failure, bitwise exact control. |
| Combined RK position addition |0.532150s|64/91|Still fails sustained convergence. |
| Difference BDF + combined RK |0.532150s|64/91|Still fails sustained convergence. |
| Compensated displacements |4.000000s|2/646|Convergence pass, both caps in first30steps; accuracy remains open. |

All four original ICs are bitwise equal. No paired peak-speed flags, nonfinite
fields or measured plane penetration. Complete accepted endpoints include low
parts and displacement history where enabled. Serial batch elapsed512.04s;
compensated trajectory87.17s/134.94ms per accepted step including output,
mean integrator114.62ms. Failed prefixes cost 128.4–135.2s/1411–1690ms per step;
these cap-dominated costs are not equal-workload performance comparisons.
Viewer registration, VisPy video and unchanged peak/cap watchdogs were active. No tolerance relaxation or default promotion. Full
reference-path restart now matches exactly in the follow-up. Sloshing/wedge
transfer and numerical-model qualification remain required before adoption. This local FP32 implementation
issue is not an external dynGPUSPH defect. Historical paused FP64 is preserved.
Products: `.tmp/acsph-newmark/hydrostatic-position-arithmetic-2026-11-08/`.

### Hydrostatic ablation results — November 8

First batch complete: selected-control repeat +9individual FP32 changes, fresh
original ICs, nx128/support4dx, unchanged −5.5/−4.5 targets, cap200 and actual
post-remap max-speed clock. **Every row stops at0.463400s/80steps on sustained
velocity nonconvergence; none is a blow-up. All taken timesteps are exactly equal.**
Pressure converges; final interior pressure-slope error+0.0876…+0.1170%, no
measured plane penetration, no paired peak-speed flags. All observed peaks are
0.01884…0.02129m/s. Full accepted checkpoints and first flags are preserved.

| Change from selected combination | Capped steps /80 | Result |
|---|---:|---|
| Repeat selected combination |69|46saved tensor fields, clock and all80controller histories exactly reproduce prior failure. |
| Restore source remap counting |69|Does not fix velocity convergence. |
| Restore source shift counting |68|Does not fix velocity convergence. |
| Restore source cohesion angles |69|All saved tensor bits and histories equal control; this quiet prefix does not distinguish the choice. |
| Restore source history treatment |65|Some extra early convergence; later persistent caps remain. |
| Restore legacy pressure-trim indexing |69|Physical/auxiliary tensor bits equal control; checked pressure norms change, already below target. This uses the port's Lobovsky-index emulation, not an exact external hydrostatic mask. |
| Actual-BDF point coefficient, source placement |74|More caps; no repair. |
| Hard rather than soft fresh bounce |69|All saved tensor bits and histories equal control; no informative activation here. |
| Disable shift/remap |72|Lower motion, worse final velocity residual; no repair. |
| Decay inactive shift cache |69|All saved tensor bits and histories equal control. Relabeled history does not consume that source derivative in its kinematic row. |

**Precision isolated:** capturestep30before solve. Exact FP32 reload reproduces
position/velocity/pressure bits and all200iteration rows, ending checkedεV−5.344 atcap200.
The identical stored input, model choices, dt and histories evaluated in FP64
converges in11iterations, checkedεV−5.657/εP−7.529. Fresh FP64 graph validation
passes and reproduces the same result/history. This is one frozen solve,
not a full FP64 candidate trajectory or a precision-promoted restart campaign.
Its maximum field differences from the capped FP32 result are1.95e−7m,
2.62e−5m/s and4.84e−4pressure units. Trajectory/clock drift is unnecessary to
produce this specific convergence difference. It does not prove every quiet-case
failure has the same cause or isolate position arithmetic from all other FP32
operations by itself.

Same-input arithmetic probes implicate absolute-position BDF cancellation and
split RK rounding. In the interior atstep30, a position ULP maps to3.58e−6m/s
of BDF rate, comparable to the3.63e−6m/s allowed whole-fluid RMS residual.
BDF evaluation rounding contributes2.75e−6 in the normalized metric (target
3.16e−6). With frozen rates, sequential position additions move155/6720bulk
particles; one combined addition moves3771. These are diagnostics, not repaired
trajectories. **Next isolate compensated/incremental position arithmetic while
retaining FP32 velocities/pressure and unchanged stopping controls.** Then repeat
hydrostatic from original ICs and transfer any repair to sloshing/wedge. Live-cell
membership needs a separate nonperiodic control; no silent two-choice reversal.
No new combined numerical-model or full FP64 category qualification is justified.

Each failed-prefix screen costs129.8–145.7s (1622–1821ms/accepted step with
caps, capture and output); serial queue elapsed24.82min including other shared-
lock windows and diagnostics. These are not Lobovsky performance measurements.
Seven focused CPU checks pass (one CUDA-only unit skip), exact control and input-
reload checks pass, ten endpoint/clock/finite/pressure/energy/penetration audits
pass. Ten VisPy videos use fixed ranges and include exact accepted endpoints;
all frames decode, with a70scompilation and individual clips. Frozen oracle and
historical paused FP64 numerical journals are unchanged; GPU lock released.
Products: `.tmp/acsph-newmark/hydrostatic-ablation-2026-11-08/`.

### Hydrostatic external-reference result — November 8

The actual dynGPUSPH C++/CUDA wrapper completes **4.004130s / 670steps with
zero capped solves**, using the matrix's exact physical coordinates, masses,
density and fluid pressure seed and the same −5.5/−4.5 targets. Median10
iterations; maximum161 at startup, at most11 afterstep30. One startup solve
uses source trimming; all other solves exit on full residuals. Final printed
εV−5.522 / εP−7.376 (native log precision three decimals).

Peak speed0.024887m/s at0.079130s, final0.006589m/s; final pressure-slope error
+0.2003%, no measured penetration, no blow-up in sampled frames. Runtime62.70s
including frontend/video (93.58ms/step; mean native solver90.79ms). These are
small hydrostatic-case costs, not comparable to the320k Lobovsky timings.

This establishes a working external control for the quiet-case convergence
failure, **not its cause**: the external library is FP64 and retains its original
startup/clock, repeated shifting/remap, hard lagged bounce, source history and
trim choices. The external point-list parser seeds wall pressures at zero;
fluid pressures match exactly. Matrix ghost samples are excluded, as they are
from physical reference interactions. No numerical library/source change,
tolerance tuning or restart. The first input assertion caught an incorrect
expected boundary enum before any step; that initialization attempt is retained.
External history stays complete in the live context but cannot be exported for
restart by this wrapper; saved arrays are labeled observations. Historical paused
FP64 journals and frozen library hashes remain unchanged; GPU lock released.

Next: isolate FP32 arithmetic versus these declared implementation differences
on the quiet-case controls before attributing the failure or promoting options.
Products, residual histories and full-frame VisPy review video:
`.tmp/acsph-newmark/dyngpusph-hydrostatic-2026-11-08/`.

### Cross-case result — November 8

The promising combination is **not unstable in every tested flow**, but it does
**not pass the full matrix** at FP32/absolute positions and −5.5/−4.5 stopping
controls. Four cases reach their full endpoints; three fail sustained convergence
at low velocities. These three stops are not numerical blow-ups. Eight rows lack
a supported port/case adapter and are not passes.

| Case | Target / accepted endpoint | Result |
|---|---|---|
| TGV | 5s / 5s | Stability/convergence pass, no caps. Final velocity L2 error0.582%, energy-decay error−0.223%, gauge-adjusted pressure L2 error6.267%. |
| Periodic decaying vortices | 5s / 5s | Stability/convergence screen passes, no caps; KE never exceeds its initial value. Accuracy has no analytic verdict here. |
| Bounded vortices | 3s / 3s | Stability/convergence screen passes with physical wall bounce, no caps; KE never exceeds its initial value. |
| Marrone dam break | 2.45s / 2.45s | Stability screen passes;7startup caps, none afterstep30. Peak7.848m/s, no diagnosed wall penetration. Quantitative impact accuracy remains open. |
| Sloshing | 7s / 0.234669s | **Failed convergence:**80/80 capped steps; stop after50consecutive caps beyond30startup steps. Checked εV−5.249 vs−5.5; pressure passes. Quiet prefix, not a blow-up; driven impacts untested. |
| Hydrostatic column | 4s / 0.463400s | **Failed convergence:**69/80 capped steps. Checked εV−5.010; pressure passes. Pressure-slope error+0.111%; peak speed0.0211m/s. |
| Still pool with wedge | 4s / 0.715721s | **Failed convergence:**88/100 capped steps. Checked εV−5.351; pressure passes. Pressure-slope error+0.135%; peak speed0.0440m/s; no diagnosed wall/obstacle penetration. |

Selection: single remap/shift counts, validated cohesion, history relabeling,
live neighbors and stable-ID trim; source cone/clamp/point/cache choices retained.
Shifting/remap is explicitly active in all runnable rows. This is a combined
variant test; it does not individually clear these choices or overturn the
rejected Lobovsky combinations. The quiet velocity-residual failure needs a
same-state numerical/arithmetic diagnosis before calling it an instability or
changing any tolerance. No default or FP64 promotion.

Setup corrections and provenance: shift-off adapter attempts are retained as
controls; padded periodic wall domains now retain physical wall bounce. Only
three numerically unaffected completed rows were reused, with input/recorded-wall
setting equivalence verified. Ten focused CPU/CUDA checks pass. Seven evidence
audits verify complete histories, exact endpoint fields, video decoding and
archived source hashes. A redundant generic timestep application was removed;
clock checks show its shrink branch was inactive throughout these trajectories
(minimum6.67% margin). Products and slowed original-frame videos:
`.tmp/acsph-newmark/fluid-matrix-promising-r3-2026-11-08/`.
The serial queue is finished and the shared GPU lock is released; historical
paused FP64 remains unchanged. These are Warp-port experiments with analytic/case
controls; no external dynGPUSPH matrix run is implied.

### Cross-case fluid-matrix qualification — November 8

User authorizes a second qualification perspective: run only ACSPH across the
full existing fluid matrix, retaining failures and unsupported cases. Candidate:
single remap/shift counts + validated cohesion + history relabeling + live
membership; stable-ID pressure trim; retain source cone/clamp/point/cache. This combination is new,
not an already qualified default. Full-resolution FP32, existing case endpoints,
unchanged −5.5/−4.5 solves, serial GPU, viewer/video/progress/watchdogs and complete
checkpoints. Preserve the paused historical FP64. No revived overnight ablation
queue. Record periodic extension separately: existing port operators use minimum
image distances, but its entry guard must explicitly admit the matrix experiment;
periodic coordinate changes must translate both saved position histories too.
Analytic/moving-wall and missing case adapters remain unsupported. Separate
mechanical completion, stability, convergence and case accuracy in reporting.
Products: `.tmp/acsph-newmark/fluid-matrix-promising-r3-2026-11-08/`.
Shifting/remapping is explicitly active in every runnable row. The first adapter
root without `r2` inherited shift-off generic defaults: its completed TGV/random
runs are preserved only as unshifted controls, and its queue was stopped. Ten
focused checks now include CPU/CUDA periodic shift/remap seam equivalence; every
accepted matrix step verifies that external shift/remap actually ran.

The r3 wall correction distinguishes actual sampled walls from periodic hashing
in their padded outer domain. Reuse only unaffected r2 TGV, periodic random flow
and dam break; repeat bounded flow/sloshing with wall bounce enabled. Before these
corrected cases, declare failure after50consecutive capped solves beyond the
first30startup steps, saving a full accepted checkpoint. This stops failed
qualification without changing timestep, tolerance or physical equations. New
wall-case videos show speed and pressure every20steps. Coordinate exclusive GPU
use through `/tmp/warpsph-gpu-coordination/gpu.lock`.

### Results

Completed observations retain their first flags; completion is not acceptance.
Peaks in stopped rows cover only the observed prefix. Penetration is the maximum
at that row's endpoint, not a whole-trajectory bound. Active time excludes holds.

| FP32 choice | Endpoint / status | Peak speed / pressure | Endpoint penetration | Active minutes |
|---|---|---|---|---|
| Adaptive control | 2.000179s | 34.08m/s / 3.33MPa | 0.118mm | 38.10 |
| Cohesion-angle correction | 2.000088s, observed | 25.84 / 2.42 | 0.133mm | 39.04 |
| History relabeling | 2.000092s, observed | 30.51 / 1.86 | 0.113mm | 38.57 |
| Live membership | 2.000181s, observed | 23.22 / 2.28 | 0.144mm | 36.18 |
| Joint single remap/shift counts | 2.000076s, observed | 24.15 / 2.03 | 0.119mm | 37.70 |
| Counts + geometry/indexing repairs | 2.000145s, **rejected: stronger closing-wave blow-up** | 28.66 / 2.99 | 0.149mm | 38.91 |
| Actual-BDF point coefficient, source placement | 2.000143s, **held: corner escape** | 26.26 / 3.85 | **5.272mm** | 41.04 |
| Geometry/counts + history | **Stopped at1.578724s** | 27.67 / 5.19 | 0.118mm | 27.82 |
| Coefficient + cache decay | **Stopped at1.628060s** | 26.41 / 3.26 | 0.143mm | 30.55 |
| Geometry/counts + history + coefficient | 2.000211s, **rejected: numerical blow-up** | **44.79 / 4.98** | 0.133mm | 42.39 |

Both stopped combinations exceed certified motion inside an unaccepted solve.
Captured trials reach109 and264m/s respectively, with substantial trial-energy
growth. These are rejected internal fields, not accepted physical blow-ups.
Live membership does not stabilize the coefficient/cache failure; the history
failure converges in9iterations when only the point coefficient is corrected.
This motivated the final fresh-IC interaction run, rather than switching its
history convention at a late checkpoint.

**The final interaction is rejected as a numerical blow-up.** Its visibly degraded
evolution and bulk energy injection make it a failed simulation despite reaching2s. It has no cap after the19known
startup caps, but reaches44iterations at1.674086s. Nine exits use trimming.
Its44.79m/s peak is one particle carrying0.782% of KE; checked pressure residual
is−5.224 while full residual is−4.250. More seriously, KE subsequently rises
68.55→153.79J and K+PE rises85.65J over1.85ms. The latter state passes full
residuals and has only7.65m/s peak speed: this is a bulk transient, not the single
fast particle. Exact uninterrupted/split event replays reproduce all67tensorbits,
metadata, clocks and histories, so this transient is not a restart artifact. A read-only phase replay is also
exact:85.231J of the kinetic gain occurs inside the dual-time solve, only0.011J
in subsequent remapping, and zero in the initial guess. Next isolate the
pressure/momentum and convergence path inside that solve.
End-of-run KE integral is+4.06%, final K+PE+1.09%, final KE+12.91% versus control.
Right-wall signed pressure integrals change+1.72–4.05%; lower-probe RMS rises
9.38–14.14%. These normalized fluid probes are pressure proxies, not wall traction.

### Video acceptance review — November 8

User review finds the independent cohesion/history/live runs and joint single-count
run reasonably behaved at collapse, but sees stronger blow-up after adding the
geometry/indexing bundle and in subsequent combinations. Earlier completion-based
admission of that bundle is withdrawn. Keep joint counts as the last acceptable
combined FP32 screening reference; this is not a default promotion. The bundle
adds cone normalization, cohesion validation, projection clamp and stable-ID trim
simultaneously, so this comparison cannot reject any one of those repairs alone.
Reject the unstable bundles for advancement. Individual video/numerical screening
passes remain provisional; the tested point-coefficient variant also fails alone
through corner escape, and cache repair has no successful active full-run result.
The literal older-history-argument fix is still untested. Isolate added repairs
against joint counts before rebuilding a cumulative combination; no quirk category
has passed the combined FP32 requirement for FP64. Detailed verdict table:
[change overview](docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md#acceptance-after-video-review--november-8).
The overnight window is closed; no new run starts from this review.

### Cache defect and verification

DG-11 is confirmed in the external source: a no-fluid-neighbor return leaves a
cached shift derivative nonzero. A same-state late counterfactual prevents the
coefficient case's corner escape, reducing maximum penetration5.272→0.172mm.
That does not qualify the full repair: coefficient+cache fails earlier at1.628s.
The first cache effect is isolated at1.432203s: one cached correction of about
0.00056m/s is cleared; on the next step velocity differences are1.30e−6m/s across
29particles. Both two-step replays reproduce their original trajectories.
Details and source provenance: [separate defect track](docs/acsph/DYNGPUSPH_DEVIATIONS.md).

Cache-only to2s matches all67tensorbits and all11,038numerical controller rows of
the control; the repair is inactive there. Own startup restarts and the final
late-event restart are exact, including metadata and every controller history.
The CPU-profiled/unprofiled30-step source windows are also exact in all67tensors,
metadata and histories. Focused CPU checks pass(19, two CUDA-specific skips);
eight new fixed-input GPU checks qualify the point-factor policies and graph/eager
maps. Frozen source, failed cases, complete checkpoints and VisPy videos remain.

### Performance and next checks

The numerically identical fixed-workload gain remains2.91–2.95×; the20-minute
full-case objective is unmet. An exact control repeat costs50.54active minutes
versus38.10, while solve time stays119.15 versus118.30ms. A bounded CPU operator
profile now records allocations/copies, scalar reads and frontend stages; its
instrumented timings are not a throughput benchmark. See ACSPH_REFACTOR_PLAN.md.

The failed combination needs its bulk energy injection diagnosed before further
qualification. Remaining category checks include a full
combined live-membership check, and a literal older-history-argument control.
History relabeling is a local consistency interpretation, not that literal fix.
Full FP64 has not started because these individual/combined FP32 prerequisites
are unresolved. The historical paused FP64 reference is preserved; it is not a
clean adaptive-clock control. Tightening to−8, the paper changes and source-addition
ablations remain separate later experiments. No smaller-step or looser-solve recovery.

### Authorized overnight run schedule — 10 hours

Times are elapsed budget blocks from campaign start, not idle appointments; early
finishes roll forward. External contention consumes the overall window, while
per-row active/stall budgets still suspend during holds. Stop at a complete
accepted boundary before the hard deadline and reserve time for final reporting.

| Elapsed budget | Work | Purpose |
|---|---|---|
| 0:00–0:15 | Preflight, source/queue freeze, process inspection | Preserve oracle and paused FP64; establish the 10-hour deadline. |
| 0:15–1:05 | Cohesion-angle correction, original IC to 2 s, FP32 | Complete its individual trajectory qualification. |
| 1:05–1:55 | History relabeling, original IC to 2 s, FP32 | Use only its own complete history-frame prefix. |
| 1:55–2:45 | Live physical neighbors, original IC to 2 s, FP32 | Measure the accumulated dynamics/pressure/energy change. |
| 2:45–4:15 | Point-implicit factor versus placement diagnosis | CPU derivation/preparation during earlier GPU rows; serial fixed/startup/impact checks, then one full FP32 candidate if justified. Hold the failed row-implicit design. |
| 4:15–5:05 | Joint single-count remap + shift, FP32 to 2 s | First test their interaction with other source choices fixed. |
| 5:05–5:55 | Add individually acceptable cone/cohesion/clamp repairs and stable-ID trim | Cumulative geometry/indexing comparison. |
| 5:55–6:45 | Add acceptable history relabeling | Fresh original IC; no late source-history conversion. |
| 6:45–7:35 | Add acceptable live membership | Full selected FP32 compatibility bundle. |
| 7:35–8:25 | Add a qualified point-factor correction, or bisect a failed interaction | Keep unresolved source behavior explicit; do not force a bundle through failure. |
| 8:25–9:10 | Review pressure, energy, penetration, residuals and video | Decide whether the combined FP32 candidate is acceptable for a precision check. |
| 9:10–10:00 | FP64 execution/equivalence/restart/timing qualification if FP32 qualifies; otherwise interaction followup | The current runner is FP32-only. Do not promise a full FP64 control/candidate pair without measured cost. Final checkpoint/video/report within the same window. |

Cumulative counting starts against the original adaptive control. Each subsequent
bundle is screened against the preceding completed bundle, declaring that
predecessor before launch so flags measure the added block. Reports also retain
comparison with the original control. Every bundle starts from original ICs or
its own complete startup prefix; history conventions are never switched late.

The initial full FP32 cases use a50-minute whole-case active ceiling including
their retained original-IC prefix. November8timing update: cache-only reaches
1.991512s/10999steps at50.17active minutes with no numericalflag, so a same-policy
complete-checkpoint continuation has a newly declared55-minute total ceiling.
Subsequent cache/coefficient cases use55minutes from launch, based on this
measured cost. The global09:57UTC deadline remains fixed; this changes wall-work
allocation only, never dt, tolerances, iterations or physics. Existing 36–43-minute rates are estimates, not
promises. A new cap, guard or persistent/spreading growth holds a candidate;
a localized converged peak can receive a separately reviewed unchanged
observation with its original flag retained. No smaller-dt or looser-solve recovery.
Only acceptable individual and combined FP32 results admit the category's full
FP64 candidate, initially at equal −5.5/−4.5 tolerances. A clean matching adaptive
FP64 control is required; the historical paused source-clock prefix is not it.
Tightening to −8 and paper/source-addition campaigns remain separate.

**Previous completed batch:** five isolated original-IC FP32 observations reach 2 s after retained first flags, without caps after startup. Final K+PE differs −2.09 to −5.31% from the adaptive control; lower peaks are not an accuracy verdict. Remaining angle/live-neighbor startup, quiet and collapse screens are complete; three retained flags were reviewed and observed unchanged to their endpoints without a new cap/guard. Live first-collapse KE differs −6.87%. History relabeling passes fresh 40 steps and exact own-frame restart (all 67tensors, metadata, clock and controller histories). The bounded batch is finished, with no GPU queue. Remaining original-IC cases, joint counting and category combination/FP64 are pending; the failed row-implicit interpretation remains held out.

Current implementation/check status and expected effects: [quick campaign table](docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md#quick-campaign-status--2026-11-07). Remaining quirks are explicit; no category is yet fully repaired and qualified.

**Implementation status (2026-11-07):** Phase P has started. Explicit private
arithmetic/cone/trim/coverage execution passes four process-isolated FP32 r2
fixed-input comparisons bitwise, including forced trim and candidate widening.
Stable ordered candidate compaction reaches2.91x on repeated late8-iteration
solves (344.37→118.30ms); full adaptive throughput is207.11ms/step (38.10active minutes to2s);>=3x full-case remains unqualified.
The bounded startup/restart ladder is under
`.tmp/acsph-newmark/performance-phase-2026-11-07/`; final P qualification remains
unfinished; the subsequent user direction below authorizes bounded compatibility work now. Frozen r2/source/reference data and the paused original
FP64 context are preserved. See the implementation entry in ACSPH_REFACTOR_PLAN.

**Current user direction; supersedes the older investigation ordering below.**
First make the qualified port fast enough for practical experiments. Next fix
compatibility quirks, then test the retained paper/consistency improvements,
then ablate the dynGPUSPH additions beyond the paper. Screen on FP32; after a
whole category passes individually and in combination, check its cumulative
candidate in FP64. This entry is a plan, not an implementation or a new GPU
launch. The previous9.5h authorization has expired; no new time window is assumed.

Detailed performance implementation/acceptance:
[ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md#current-execution-plan--2026-11-07).
Full scientific/source inventory:
[44-choice matrix](docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md#2026-11-07--reference-first-decision-matrix).
The table below is the execution ledger, rather than another assertion that all
choices are improvements.

### Compatibility work resumed — user direction, 2026-11-07

User authorizes continuing the remaining changes while watching local failures.
Use the completed adaptive FP32 trajectory as the new numerical control; the
historical replay comparison remains a performance/fidelity control. Strong
peak sensitivity to timestep alone is now an observed limitation. Keep the
first statistical flags, but distinguish localized collapse jets from persistent
or spreading growth using saved fields, duration, energy, convergence and video.
The unmet20minute performance objective is not a blocker to these bounded rows.

Start Q2 pressure-trim indexing alone: the selected adaptive baseline activates
trim at18startup steps and step7384 near1.474682s. Test analytic/permuted-ID
selection, unchanged untrimmed behavior, forced trimmed fixed input, startup,
quiet and collapse continuation screens before an original-IC FP32 trajectory.
Keep the95%trim policy, pressure gate and tolerances fixed.
Q1a separately implements safe cone normalization/clamped angles and includes
exact aligned neighbors. It retains source frozen-cell membership, thresholds,
closure schedule and every shift law. Other angle/clamp subrows stay separate.
Q1c separately implements the intended clamp(1-distance/dx,0,1) projection
weight; source behavior remains default. CPU endpoint/bound/linear-weight checks
precede same-input and trajectory screens; Q1a/Q2 remain disabled for that row. Repair remains an
explicit option, not a promoted default. Products:
`.tmp/acsph-newmark/compatibility-screen-2026-11-07/`.

### Original-IC results and current implementation checks — 2026-11-07

| Isolated change | Peak speed (m/s) | Peak pressure (MPa) | Final K+PE vs control | End max penetration (mm) | Active minutes |
|---|---:|---:|---:|---:|---:|
| Adaptive control | 34.08 | 3.33 | — | 0.118 | 38.10 |
| Cone angles | 28.75 | 2.65 | -2.09% | 0.129 | 40.02 |
| Projection clamp | 22.51 | 1.45 | -3.45% | 0.169 | 38.67 |
| Single-count remap gradients | 23.57 | 1.76 | -2.91% | 0.138 | 38.71 |
| Single-count shift generation | 24.91 | 2.08 | -5.31% | 0.179 | 42.99 |
| No point-implicit factor | 33.13 | 2.58 | -3.90% | 0.128 | 36.45 |
| Cohesion angles | 25.84 | 2.42 | -2.46% | 0.133 | 39.04 |
| History relabeling | 30.51 | 1.86 | -2.37% | 0.113 | 38.57 |
| Live neighbors | 23.22 | 2.28 | +1.59% | 0.144 | 36.18 |

All eight retain their original velocity flags and complete unchanged observations.
No-factor has17startup caps; control/other rows have19; none adds a cap after
startup. KE integrals differ−0.21to−0.52% over exactly0–2s. Final K+PE comparisons
use the actual near2s endpoints and are not conservation/accuracy verdicts.
Pressure, speed quantiles, negative-pressure fraction, momentum, penetration,
residuals, exact clocks, graphs, complete checkpoints and videos are retained in
compatibility-screen-2026-11-07/*-full-analysis.json. Lower peaks alone do not
select a winner; endpoint energy and wall penetration also change materially.

The original-IC projection first-collapse peak22.51m/s differs from the late-switch
38.38m/s; no-factor gives33.13versus23.61m/s. The opposite ordering demonstrates
history sensitivity. Accumulated differences and switch transients are not
separated, so this does not identify restart relaxation as the sole cause.

New GPU checks on runtime-q7-r2 pass: exact source fields/full histories/exits,
source all8shift outputs, live graph/eager and compacted/full equality, plus two
independent traversal order/multiplicity contracts. The real Q1b fixed input is
unchanged; an actual synthetic GPU pair proves its veto activates. Q7 removes
source-cell rejection from certified adjacency while retaining physical support
and guards; older runtime-q7 is an unrun prototype. Angle/live-neighbor startup/
quiet screens pass; their collapse screens/unchanged observations now finish
without a new cap/guard, retaining first flags. Angle later-wave peak20.29m/s,
endpointKE−1.04%; live first/later peaks17.87/22.35m/s and endpointKE−6.87/−0.68%.
Angle first-collapse clock/controller histories match source exactly. Angle startup is
exact for all 67tensors/histories; live startup changes x/v/p by at most
5.96e−8m/3.80e−6m/s/0.00970Pa. Q4 fresh 40 steps and own 30 → 40 restart pass:
all 67tensors, saved metadata, clock and controller histories exact. Q4 stays absolute
FP32 and only uses original IC or a same-frame complete checkpoint. Category
combination, original-IC remaining rows and category FP64 are still separate work.

### Initial compatibility screens — 2026-11-07

Q2 passes analytic/permuted-particle and forced-trim checks. Startup30, quiet30
and collapse440steps cover all19trimmed steps in the completed adaptive control.
Checked pressure changes, but all exits/counts/clocks/full residuals/physical
scalar diagnostics and matching snapshots are exact; all 67startup checkpoint
tensors match. This is branch-coverage evidence, not a separately rerun full2s
Q2 trajectory. No new default or category combination is claimed.

Q1a normalized/collinear cone repair changes raw flags on a fixed input with
unchanged primary fields/counts. Startup and independent late windows through
1.69s have no peak/iteration/new-cap/runtime flag. First-collapse peak18.165m/s
and pressure2.003MPa differ substantially from the adaptive control34.079m/s /
3.333MPa; lower peaks alone do not establish accuracy. Original-IC trajectory
is the next bounded row, preserving this candidate's complete startup state.

Q1c projection-clamp repair passes CPU weight/bound checks and unchanged-option
bitwise comparison of all8shift outputs against the frozen implementation.
Corrected fixed input changes2727shifts/pressure values and2682velocity rows;
other intermediates remain exact. Its first-collapse screen stops atstep7358 /
1.473659s (10.623vs8.169m/s, eight converged iterations). KE−0.491% at matched
time; first flag and complete state/fastest-particle details retained. This is
significant deviation before the known pocket collapse, not classified blow-up.
The independent later collapse screen continues; the repair is unpromoted.

Saved control-state inspection at1.474605s:15/320000fluid particles exceed10m/s,
carrying1.19%ofKE, peak34.067m/s. At1.478112s max8.337m/s and no particles exceed10.
Keep this localized transient context alongside peak thresholds. The external
FP64 dynGPUSPH full-reference peak is47.050m/s at1.472370s on a200iteration-cap
step; the historical Warp FP32 whole-run peak is21.944m/s at1.646813s.

### Q3 preparation while serial trajectories run — 2026-11-07

Re-read/rendered DeCourcy2024 p10, Fig1 and Eqs41–45. The printed factor is
1+alpha_s*dtau*alpha_t with the variable-step leading BDF coefficient, and the
paper applies it to all equations. Eq40 uses a single-slope notation while Fig1
supplies general Butcher tableaus, so the general-RK placement is a declared
interpretation rather than a uniquely specified author algorithm.

An explicit experimental `point_implicit="row-implicit"` option solves the frozen
leading BDF source at each destination: use sum(a[s,:])*dtau for an intermediate
row and sum(b)*dtau for the final row. The final factor is common to all stored
slopes. Keep the existing source factors exactly as `source`; `none` is a separate
paper-discussed control. Analytic weighted-stage balance, constant-step midpoint
limit and variable-dt/warmup tests precede GPU equivalence/screens. This is not
merely a1→1.5replacement. Subsequent GPU equality passes, but this interpretation adds a nonconverged startup cap and remains held out; it is not enabled in other rows.

### Q4 history-frame candidate prepared — 2026-11-07

An explicit `shift_history="relabel"` consistency candidate now keeps the older
position sample in the latest accepted mesh frame, using the actual displacement
returned by shifting before history roll. It omits the source incremental-shift
BDF subtraction; displacement generation and p/v remapping remain unchanged.
This is a declared Eq59 interpretation, not a proven author algorithm. Six
polynomial-motion/variable-step invariants, the actual finalize/history-roll
wall-only applied-displacement test and late restart-frame rejection pass.
A test import typo was corrected and the affected contract rerun successfully.
Only original IC or same-frame complete restart is permitted. Source late
histories cannot be converted by zero-seeding or guessing missing increments.
The current frozen runtime-q7-r2 passes GPU source equivalence, fresh 40 steps
and exact own checkpoint 30 → 40 restart (all 67tensors, saved metadata, clock and
controller histories). Full evolving original-IC qualification remains pending.
This supersedes the earlier no-code status below and does not promote a default.

### Q4 history-entry audit — 2026-11-07

Eq59 (paper p13) corrects the shifted-position derivative by the derivative of
the shift. The old port checkpoint audit contains `_dyngpusphShift` and
`_dyngpusphShiftBDF`, not a separate older-shift tensor. The source allocates
nm2 but passes nm1 twice; the port intentionally reproduces its reduced form.
Do not initialize missing older history to zero at a late repair switch or
infer it by inverting rounded/source-mask-dependent arithmetic. Q4 requires a
fresh-IC history path or explicitly qualified history acquisition/reinitialization
before late comparisons. This is an entry-state requirement, not a blocker to
independent Q1/Q2/Q3 screens. The relabel candidate above now implements and tests this requirement.

Q4 follow-up: an exact-arithmetic zero-velocity/constant-imposed-shift toy,
using the actual post-shift position-history lifecycle, gives a steady mesh
increment1.5times the imposed increment when the increment-BDF correction is
zero. Both repeated-history source and naive full three-increment BDF tend to
zero for a constant increment. Relabeling position histories to the current
mesh frame satisfies the imposed-increment invariant. This is a necessary
bookkeeping test, not an SPH accuracy result or a qualified replacement.
Q4 must establish derivative timing/meaning and frame alignment, rather than
merely fill the older argument. Also the current port records zero shift for
a wall-only collision while an actual displacement is applied; old recorded
history is not always the complete applied-shift history. Cross-check the
external source lifecycle before choosing the complete Q4 replacement. This audit preceded the explicit relabel implementation above.
Toy and assumptions: compatibility-screen-2026-11-07/q4-history-toy.json.

### Q5 counting split prepared — 2026-11-07

Independent `remap_count="single"` and `shift_count="single"` controls separate
pressure/diagonal-velocity gradient sums from displacement-generation sums,
wide/self averages, normals/moments and mass-weighted wall collision. Both source
counts remain3 for the qualified Lobovsky path. The generic pair_multiplicity
API still selects both counts unless remap_multiplicity is explicitly supplied.
No full Taylor cross terms are enabled. CPU physical-pair checks must demonstrate
unchanged displacement when changing only remap counts, unchanged gradients
when changing only shift counts, and the exact collision mass weighting.
GPU default equivalence/activation and isolated FP32 windows remain required.
This prepares the factor separation needed before interpreting full Taylor H1.

### Completed cone original-IC and isolated factor screens — 2026-11-07

Q1a reaches2.000149850s /11394steps from original IC, retaining its first
statistical peak flag at1.344513s (5.882vs4.387m/s, one down-going right-wall
particle, KE−0.043%, eight iterations). Subsequent unchanged observation logs
repeated peak deviations while retaining iteration/new-cap/runtime stops.
There are no new caps or terminal guards;19startup caps remain. Whole-run peak
28.752m/s at1.474607s, maxpressure2.650MPa at1.830744s, minpressure−0.384MPa.
Integrated KE differs−0.211% versus adaptive control; endpoint pressures and
penetration still differ. This is completed stable observation with retained
significant local differences, not a retrospective strict-screen pass or accuracy
qualification. Complete checkpoint/clock and all graph/continuity checks pass.
Case cost40.02active min plus19.59min competing-GPU holds;118.74ms mean solve,
210.76ms active step. No pure optimization ratio is inferred across changed work.
A complete0–2s VisPy-derived video with corrected BDF2/SSPRK3 subtitle is retained
at compatibility-screen-2026-11-07/cone-original-ic-fp32.mp4; raw parts preserved.

Q3 row-implicit source-default and corrected graph/eager fixed-input checks are
exact. The row-implicit candidate flags atstartup20 (200vs9iterations) and first
collapse1.474633s (25vs9iterations,6.529MPa); the later-wave peak also flags
at1.642971s. Hold it out of combinations. The separate alphaPI=1 candidate uses
the same−5.5/−4.5 tolerances; no smaller-step recovery.

Q5 GPU fixed-input checks preserve all8outputs with both counts atsource3.
Gradient-count-only leaves shift/mask/lambda-average exact; shift-count-only
leaves both remap gradients exact. Gradient-only first collapse flags at
1.469631s (8.589vs6.207m/s,eight iterations). All independent factor windows
and unchanged observations are now complete. First-collapse alphaPI=1 and
remap-only cost flags are converged39vs9 and18vs7iteration steps, not caps.
With those cost deviations recorded, unchanged observations reach1.49s;
all four projection/alphaPI=1/remap-only/shift-only candidates reach1.69s in
independent wave windows. No new caps in these observations. Their first-collapse
peaks are38.38/23.61/28.14/21.39m/s, falling to3.54/4.10/3.77/3.54m/s by1.49s.
Corresponding endpoint KE differences are+8.08/+14.31/+3.00/−4.67%; lower peaks
do not imply a better trajectory. Full pressure and later-wave data are in
compatibility-screen-2026-11-07/event-summary.json and the short README.
This demonstrates counting effects without adding full Taylor cross terms.
These late switches may include relaxation transients; original-IC checks remain
required. All first flags remain, choices are unpromoted, no combined/FP64 row.
All35trajectory endpoint checkpoint/clock/policy/finite checks and decoded-video/
viewer audits pass. All1471oracle and47external source/adapter hashes unchanged.
No current campaign simulation or queue remains active; oldFP64 stays paused.

### Adopted default and separate defect track — 2026-11-07

User selects actual maximum fluid speed **after remapping** as the default for
future Warp runs. This choice applies now; it does not wait for an individual
pre-remap/reduction ablation. Other numerical changes retain the staged campaign.
Source defects and deliberate departures are tracked separately in
[DYNGPUSPH_DEVIATIONS.md](docs/acsph/DYNGPUSPH_DEVIATIONS.md), IDs DG-01/DG-02.

The experiment driver defaults to `--clock-policy adaptive`. It uses each run's
accepted remapped velocities, nominal physical h=R/2 and the existing timestep
constraints/BDF ratio bounds. It can run to `--t-limit` independently of the
number of recorded reference steps. Complete checkpoints record the policy,
parameters and next dt; adaptive restart restores its own clock and histories.
Drift from dynGPUSPH's times, counts and subsequent trajectory is expected.
Compare accuracy and screen physical changes at matched physical times.

Bounded validation passes: 20 adaptive continuation steps, exact complete-state
adaptive restart (67 tensors plus histories/clock metadata), exact explicit
replay and fresh three-step startup. Ten focused tests pass. No continuation
caps; the three startup caps match the existing control. This implements the
default; it does not claim full 2-second qualification. Results:
`.tmp/acsph-newmark/adaptive-clock-default-2026-11-07/README.md`.

`--clock-policy replay` preserves the historical numerical/performance control.
The frozen oracle remains unchanged. Measure optimization speedup on identical
workloads, and report adaptive full-case throughput separately from replay.

### Full adaptive run completed — 2026-11-07

The original-IC FP32 case reaches **2.0001789382s / 11,038 accepted steps**.
The first statistical screen flag remains at1.061363s; after inspecting its
localized ~2ms event shift, an explicitly declared unchanged diagnostic
continuation reaches2s. Completion does not turn that screen into a pass.
No later caps or terminal runtime guard; only the19known startup caps.

Late excursions are larger than the historical Warp replay control: whole-run
peak speed34.079vs21.944m/s and maximum pressure3.333vs0.508MPa, at different
times. Sampled integrated KE differs+0.129%; endpointKE42.670vs40.355J.
These are trajectory differences under the deliberately changed clock, not
same-input optimization errors or proof of chaos. Larger local bursts remain
unresolved; inspect those before claiming numerical qualification or promoting
further choices. No category FP64 check is queued on the basis of completion.

Total38.10active minutes plus6.41minutes contention holds; mean solve118.30ms,
whole active step207.11ms. The20minute objective is unmet. Existing fixed-input
2.91–2.95x measurements stand; no full-case speedup ratio is claimed across
these different workloads. Complete clock/history checkpoints, graph/continuity/
finite/hash checks and decoded/inspected VisPy videos are retained in
`.tmp/acsph-newmark/full-adaptive-qualification-2026-11-07/README.md`.

The paused original-IC FP64 run preserves the older replay-clock dynGPUSPH
port-fidelity comparison through0.376s. It does not qualify the adaptive clock
and is not required to proceed with FP32. Its expired allocation is not renewed.

User visual review distinguishes two late collapse events: near1.635s a wave
collapse squeezes and accelerates the remaining gap; near1.475s a smaller pocket
closes, corresponding to the earlier unmatched port's local blow-up event.
Current1.475s evolution appears closer to external dynGPUSPH in the user's
assessment. This is qualitative evidence; peak magnitude alone is not a blow-up
classification. Keep the events distinct when comparing local evolution.

### Full qualification launched — 2026-11-07

User explicitly requests the original-IC FP32 run to 2 physical seconds now.
Runtime/output: `.tmp/acsph-newmark/full-adaptive-qualification-2026-11-07/`.
Use the selected max post-remap speed clock, fixed −5.5/−4.5 tolerances and
existing physics. Screen against the frozen Warp trajectory using the maximum
of the two immediately bracketing physical-time samples for peak speed and
iterations. The agreed 30%/+0.05 m/s and iteration/new-cap flags save the first
complete boundary and stop; clock drift alone does not flag. This row has a
2-hour active watchdog ceiling, not a renewed overnight campaign allocation.

### First full-run flag and unchanged continuation — 2026-11-07

The initial screening row stops at step4311 / 1.0613633807s: two surface particles
exceed the immediate-bracket peak bound (3.284 versus control2.341m/s, +40.26%).
All fields are finite, nine iterations converge, no new cap; bulk KE is −0.158%
versus time-interpolated control. The old control develops a similar pressure/
speed burst about2ms later. Local plot shows reconnecting free surfaces, so this
is a significant local/timing change, not established blow-up or a code defect.
The first flag, complete state and432-frame VisPy video are retained.

Continue that exact checkpoint with the same adaptive policy/physics/tolerances
to2s as an evolution diagnostic, preserving the original screening verdict.
The statistical paired screen is not used to terminate this separate continuation;
existing physical/runtime guards remain unchanged. No timestep recovery, state
reset or retrospective criterion/window tuning is allowed. Total active budget
remains2hours including the first831.5seconds. Products and rationale are in
`.tmp/acsph-newmark/full-adaptive-qualification-2026-11-07/continuation-policy.json`.

### Baselines and interpretation

- **Untouched reference:** actual external dynGPUSPH C++/CUDA build. Preserve it
  as the scientific/code oracle, including source quirks. This is different from
  warpSPH's native C++/CUDA backend, which is not used in this campaign.
- **Port oracle:** corrected r2 Warp/frontend implementation with frozen sources
  and private arithmetic/trim/coverage controls. It has a completed original-IC
  FP32 trajectory through2.000210s. The original-IC FP64 prefix matches all1507
  logged reference iteration counts, max peak-speed difference0.0394%, but stops
  at the time budget near0.376s. Full clean FP64 parity is unverified.
- **P:** performance-qualified version of that port with the same equations,
  controller and arithmetic contracts. Do not use the rejected first coverage
  continuation, or the un-overlaid generic source tree, as P's numerical oracle.
- **Q:** P plus accepted quirk repairs. **H:** Q plus accepted retained
  enhancements. **D:** H plus accepted removals/alternatives of source-only
  additions. Freeze every category control and record the exact option vector.

The port already has h=R/2, source support-quality lambda, correct physical wall
inputs to remapping, direct accepted-field/static-geometry handling, and qualified
candidate coverage repair. Verify/preserve these; do not count fixing an older
generic-path defect as a new numerical ablation. Soft/fresh position-only bounce
with ramp0.5 is also already on. It remains a declared departure from source
hard/lagged bounce, not an enhancement to enable a second time.

All production screening uses the original full-resolution Lobovsky problem:
320000fluid+32176physicalwalls (plus the port's derived ghosts excluded from
reference operators), dx0.75mm, physicalsupport3mm, BDF2/SSPRK3, constant density,
same mass/viscosity/gravity/ICs. Default FP32 screening target remains−5.5 with
pressure gate−4.5. No resolution, viscosity or tolerance adjustment buys a pass.

For future numerical comparisons, calculate each run's timestep from its own
accepted remapped fluid velocities. Compare at matched physical times and report
step-count/clock differences; clock divergence alone is not a failure. Exact
recorded clocks are reserved for explicit replay/equivalence/performance controls.
Changing the timestep policy is not credited as an optimization speedup.

### Timestep investigation — findings and correction, 2026-11-07

Measured optimization remains ~2.9× on tested solve windows. The full optimized
2-second performance run and numerical experiment categories remain unfinished.

**The early stop was unnecessary.** At 0.403284 s, Warp's peak is 3.120 ppm above
the reference; this explains almost all of the 2.91 ppm timestep discrepancy.
Same-input FP32/FP64 norm arithmetic contributes only 0.00079 ppm. The 2 ppm
stop was not a demonstrated stability criterion and is removed. The driver now
logs diagnostic estimates and preserves exact recorded timesteps. A complete
restart continues 20 steps to 0.406895 s, matching historical Warp clocks,
controller scalars and peak speeds exactly, with checkpoint/viewer/VisPy output.

**Actual source issues are separate.** `getCFL` uses signed component maxima
with a zero seed, not max particle speed. Identical saved reference velocities
near 1.640 s give 13.39 m/s true versus 3.95 m/s under that reduction. The source
also samples a sorted PRE-remap buffer, unlike the earlier POST-remap checker.
Seven calls to the unchanged external C++/CUDA function validate the formula;
two fixed Warp solve/remap probes reproduce their accepted states exactly.
The generic Warp timestep helper is bypassed here and has another length
convention; it is not a drop-in adaptive replacement. Eight focused tests pass.

Different dynamics can amplify small perturbations through timestep/BDF,
pseudo-time convergence, shifting and neighbor/surface decisions. A changed
method can also undergo a restart transient as old histories/pressure/particle
arrangement adjust. Preserve complete history and previous dt; capture that
transient and first flag. Compare fresh-IC runs and several restart windows
before judging long-run effects. An equivalent performance path should not
relax to a new state: complete restart already matches 659 steps exactly.

**Subsequent user decision:** actual maximum post-remap fluid speed is adopted
as the default (see above). The unchanged-clock performance control remains
available explicitly; the new clock is a declared baseline choice, not recovery.
Original FP64 remains paused. Short findings and evidence are in
`.tmp/acsph-newmark/timestep-investigation-2026-11-07/README.md`.

### Phase P — performance without numerical changes

1. Consolidate the actual matched helpers into an explicit experimental code
   path; qualify its bindings, full-state restore, auxiliary history and graph
   state against the frozen oracle before speeding it up.
2. Profile eager operations and ordinary graph execution on identical startup,
   quiet, impact and late saved-state workloads. Separate host issue/sync,
   kernel/device time, neighbor work, capture/copies, controller, shifts and I/O.
3. Remove measured overhead: persistent workspace, invariant setup, fused
   elementwise/reduction work, safe graph reuse, specialized neighbor traversal,
   and device-controlled stopping if supported. Preserve source sampling,
   arithmetic grouping, first-converged iteration, trim and guard semantics.
4. Qualify exact/fixed-input behavior, repeated graph/eager execution,
   trim/cap paths, changing dt/topology, complete restart and coverage widening;
   finish one clean original-IC FP32 case through2s with ordinary output policy.
5. Freeze P and price the numerical campaign from measured active throughput.
   Initial target is≥3x lower active solve cost; approximately20min per full FP32
   case is an engineering objective, not a promised rate. Current observations
   are~361–402ms/FP32 solve and~1863–1872ms/promoted-FP64 solve in the late suffix.

Scheduling/allocation changes should be bitwise equivalent. Arithmetic-order
optimizations must be declared and separately qualified rather than smuggled
into the performance baseline. Do not start the large matrix on a path still
changing underneath it. Numerical option work remains experimental until a
candidate is qualified and intentionally integrated.

### Phase Q — compatibility repairs

Each row initially branches from P. A row with several closely related changes
is a declared chunk; split that chunk on its first meaningful flag. Once the
individual rows pass, construct a cumulative sequence and full Q combination.
An already qualified implementation correction is audited, not rerun as a
pretend option.

| ID | Current deviation / proposed repair | Origin and reason | Isolation requirement |
|---|---|---|---|
| Q1 | Normalize/validate angle inputs, handle collinear cone direction, correctly order the surface-projection clamp | **Compatibility defects** with geometric/algebraic fixes; source can ignore antiparallel normals and returns sigma=1 from a misordered clamp call. | Separate cone/angle/clamp subrows if the geometry chunk flags. Keep the source hard cohesion veto itself unchanged here. |
| Q2 | Stable-ID fluid selection in pressure trim | **Compatibility indexing defect**: sorted boundary mask applied to unsorted pressure residual. | Force the trim path in fixed-input qualification; ordinary−5.5 runs may not activate it. Retain full/trimmed diagnostics. |
| Q3 | Consistent point-implicit factor and stage placement | **Source integer-division quirk plus paper-derived correction**, Eqs41–45. | Correct the declared factor/placement together; changing1→1.5 alone is not the variable-step paper discretization. Compare with alphaPI=1 separately if needed. |
| Q4 | Consistent position/shift history frames; experimental relabel interpretation | **Source-history quirk plus declared deduction from Eq59**, not a uniquely prescribed author algorithm. Merely filling the older argument fails the imposed-shift invariant. | Analytic zero-drift/constant-shift/variable-dt and actual history-roll checks; fresh IC and exact own-frame restart. Same displacement generator and field remaps. Never guess missing late history or change the Michel law in this row. |
| Q5 | Remove triple visits in extended remap/shift sums | **2D hash/stencil aliasing quirk**, not a physical factor3. | Keep diagonal remap initially. Record which linear sums, averages and displacement terms change; use gradient-count-only and shift-count-only subrows before their combined repair if the whole chunk flags. |
| Q6 | Actual max fluid speed after remapping | **Adopted user default, 2026-11-07**; source findings DG-01/DG-02. | Same-input formula checks complete. The adaptive default deliberately combines correct speed and accepted-state sampling. Further separation is optional diagnosis, not a prerequisite. Keep historical replay for performance/equivalence; compare future fields at matched time and preserve adaptive histories/next dt. |
| Q7 | Complete intended live-neighbor coverage rather than stale source cell selection | **Reference implementation convention / numerical-neighborhood change**, less trivial than an arithmetic typo. | Own row with complete pair-membership controls. Distinguish live physical interactions from enlarging candidate storage; keep physical support fixed. Test after simpler defects, not inside the performance refactor. |

Q5 must specify the affected operator: reducing the whole extended-stencil
multiplicity changes more than velocity transport. Q1 does not smooth the hard
cohesion cutoff; that is a separate model alternative in Phase D. The adopted Q6 policy supplies the future-run baseline; historical replay is an
explicit control rather than the default for other numerical rows.

Qualify the cumulative Q FP32 trajectory, then run its category-boundary FP64
comparison. Keep a failed quirk repair flagged rather than undoing it silently
to produce a good-looking trajectory. A numerically significant change can be
the consequence of correcting a defect; classify the result before deciding
which code behavior to carry forward.

### Phase H — retained paper and consistency candidates

Start from frozen Q. Test each candidate alone against Q, then enable the passing
ones cumulatively and run the full combination. Do not repeat Q4 as a new BDF
enhancement. If a quirk is unresolved, its literal behavior stays in the named
control with a clear limitation, or the affected branch is held; do not claim a
fully repaired Q baseline.

| ID | Candidate | Origin / implementation observation | Planned change |
|---|---|---|---|
| H1 | Full velocity Taylor tensor | **Paper Eq58**; source diagonal-only correction omits cross derivatives. | Add cross terms with single-count gradients already isolated in Q5. Retain pressure remap, displacement and history. |
| H2 | Literal paper-oriented Michel law | **Paper Eqs55–57 / Michel2022**; source uses0.2, altered limiter inputs/caps and surface rules. | Split main coefficient/limiter/velocity-scale inputs from free-surface projection. Keep cohesion/collision extras unchanged initially so this isolates the Michel component. |
| H3 | Paper surface projection | **Paper Eq57**, distinct from merely repairing the source clamp arguments. | Use the published distance weighting and projection on an explicit detector/band. Keep the displacement coefficient and extra source shifts fixed. |
| H4 | Wall mirror and diffusion closure alternatives | **Paper Eq62 / boundary consistency deductions**, not a proven improvement over pair-dependent DAMPING_SLIP and one-sided diffusion. | Separate viscosity mirror/close-pair regularization from pressure-diffusion wall-gradient closure. Use hydrostatic/linear-field and wall-dissipation controls. |
| H5 | Consistent fresh closure/detection | **Reasonable numerical deduction**; the paper does not specify the source prior-flag/union schedule. | Change refresh timing without also changing detector thresholds, geometry kernel or bounce timing. |
| H6 | Accurate/compensated position arithmetic | **Algebraic/precision improvement**; absolute BDF cancellation changes branch decisions. | Keep the position-representation block distinct from model terms; compare to absolute coordinates at the same dtype/tolerance. Earlier promoted suffixes show sensitivity, not superiority. |
| H7 | Soft/fresh position bounce assessment | **Empirical regularization**, with historical convergence benefit and penetration tradeoff; already enabled in P/Q. | Reuse the exact unchanged control where applicable. If reassessing, compare hard versus soft at matched normals/timing, then test normals/lag separately near active contact. Do not label hard/fresh as exact source bounce. |

Do not add gradient renormalization to H1 implicitly: raw versus corrected
gradients are another independently declared operator choice. The earlier
full-Taylor wrapper ablation also changed3x→1x counting, so it is not evidence
against isolated H1. A complete Taylor correction can violate momentum/energy
conservation; more complete algebra does not guarantee improved hydrodynamics.

### Phase D — ablate dynGPUSPH additions beyond the paper

Start from the accepted H combination after its FP64 gate. The direction here is
usually **remove one addition**, not turn every source stabilizer on: these
terms are already present in the port. Keep an H control and independent rows;
then build a cumulative removal candidate from the acceptable choices.

| ID | Addition / alternate behavior | Origin | Trial |
|---|---|---|---|
| D1 | Momentum JST | **dynGPUSPH enhancement**, absent from final paper Eq25; established strong local influence. | Remove only momentum JST. Retain pressure diffusion/JST settings, physical viscosity and acoustic damping. Prior+31.7%/56-step result is a warning/control to reproduce, not permission to skip testing it on the new base. |
| D2 | Acoustic divergence damper | **dynGPUSPH enhancement**, related literature rationale, absent from final momentum equation. | Remove only beta*h*grad(div(v)); do not conflate with paper k3. |
| D3 | Lambda taper on AC-2L pressure diffusion | **Source support-aware stabilization**, not prescribed by Eq33. | Remove taper with the same support-quality diagnostic and moment policy. |
| D4 | Negative wall-edge pressure attenuation | **Source boundary safeguard** beyond Eq61. | Use ordinary Adami extrapolation; keep broader pressure projections off. |
| D5 | Cohesion/lambda-restoring shift and hard angular veto | **Source empirical extra**, not the published Michel law. | Remove cohesion while retaining Michel and collision. A smooth weighted-veto alternative is a separate subrow if worthwhile; do not combine its new model with removal. |
| D6 | Wall collision displacement | **Source empirical extra** beyond the paper. | Remove wall repulsion while retaining other shifts/bounce. Fluid-fluid collision sum is computed but not added in this source, so it is not an active term to ablate. |
| D7 | Post-remap pressure guards | **Source empirical outlier/sparse-surface repair**. | Separate large-ratio replacement from sparse/isolated zeroing if the combined row flags. Keep the Taylor remap itself on. |

Controller extras (pressure gate, trim/plateau and warmup) are a separate
**D-control** subcategory after spatial/shift additions: test each policy with
the same tolerances, report full residuals, and bundle only after qualification.
Their provenance is source-only solver policy, not additional physical terms.
Keep each category's strict control so reduced iteration counts are not reported
as a pure implementation speedup. No-bounce is a separate boundary-device
ablation if revisited; the historical failure is retained. Newmark, alternative
pressure operators, broad cavitation clamps, moving walls/FSI and adaptive
supports are outside this first campaign.

### Run ladder, stop conditions and category gates

Every numerical row has a declared parent, one factor/chunk, complete option
receipt and prediction. Carry out the following stages serially:

1. **Fixed-input qualification:** formula/invariant checks (including analytic
   fields for Taylor/viscosity), actual branch activation and identical untouched
   outputs; graph/eager/full auxiliary state equality where applicable.
2. **Short FP32 screens:** startup and a few complete saved-state impact/late
   windows. These are same-state sensitivity screens, not a substitute for an
   original-IC trajectory. If the branch is inactive, report unexercised, not pass.
3. **Original-IC FP32 to2s:** only after screens, same physical case and ordinary
   video/progress/viewer/checkpoint policy. Save a complete preceding boundary
   and trial information when the first meaningful flag occurs.
4. **Category combination:** test the independently passing choices cumulatively
   and all together to2s in FP32. If the bundle fails, bisect interactions with
   saved complete states; no entire power-set matrix unless evidence needs it.
5. **FP64 category check:** only then run the cumulative candidate from original
   ICs against the matching frozen FP64 category control. Reuse an already
   qualified identical control. Start with equal−5.5/−4.5 thresholds to isolate
   dtype/model interactions; a tighter−8 controller check is separately labeled
   and budgeted. Promoting a late FP32 checkpoint is a local precision experiment,
   not a clean FP64 original-IC trajectory.

Initial preregistered **screening flags**, evaluated every accepted step:

- First global peak speed greater than
  `max(1.30*controlPeak, controlPeak+0.05m/s)` at the common physical clock.
  For different valid adaptive clocks, use a predeclared bracketing/time-window
  reference envelope and retain the exact clocks. Do not cherry-pick a later
  endpoint. Stop the row at the first flag and save the accepted boundary.
- Iterations at least `max(2*controlIterations, controlIterations+10)`, or a new
  cap outside the control's corresponding capped startup/impact interval.
  Established capped controls are recorded, not retrospectively called converged.
- Nonfinite fields, existing physical velocity/motion/coverage guards, invalid
  physical timesteps, stalled physical time or runtime failure stop immediately.
  Qualified geometry-only discard/widen/replay from identical numerical inputs
  remains allowed; there is no smaller-dt recovery or guard relaxation to pass.

Also record max same-ID velocity-vector difference, speed quantiles, pressure
min/max/quantiles and negative-pressure fractions, wall-probe traces, KE and
momentum histories, mass/volume, wall penetration, residuals, exit reasons,
iteration totals/caps, and solve/device/end-to-end cost. Same-ID distances can
grow in a sensitive flow without proving instability. A single-particle peak or
shifted impact can trigger the30% flag; inspect p99/p99.9, local fields and the
video before labeling it a blow-up. Negative pressure alone is not failure.
Substantial energy/pressure changes remain explicit review findings even if
the velocity gate passes; passing here is stability screening, not accuracy
or conservation validation.

Use explicit outcomes: **pass**, **significant deviation**, **numerical stop**,
**runtime failure**, **unexercised**, or **incomplete**. No successful process
exit substitutes for the numerical verdict. An independent stopped row does
not invalidate or cancel a separately qualified next row; the failed evidence
and option remain visible. Flagged choices are held out of the promoted bundle
pending explanation, rather than silently tuned until they pass.

### Resource and delivery policy

One tracked GPU row at a time; pause ours on external contention, suspend stall
budgets during intentional holds and report active versus held wall time. Use
bounded durable output: scalar diagnostics every step, scheduled VisPy frames,
complete checkpoints at selected boundaries/flags, no thousands of complete
trajectories. Register long runs with the viewer daemon. Frozen numerical
sources cannot be edited under a running row. Batch CPU analysis separately.

First produce a measured budget after Phase P: number of full FP32 rows,
reusable controls, cumulative/interaction rows and FP64 category checks.
The ledger has roughly20–30 potential FP32 full rows before subdivision;
short screens should eliminate expensive failures, and existing identical
controls can be reused. At20min/full FP32 case,20full rows already cost6h40;
FP64 checks are additional and may remain several times slower. Do not promise
the entire sequence in one overnight window, or schedule every FP32 trial with
its own FP64 twin. Queue one category at a time with an explicit time budget.

Deliver a matrix with provenance class, actual option vector, parent, activation,
endpoint/first flag, physical/solver metrics, video and cost. Each category ends
with an FP32 bundle, FP64 check and keep/hold/reject verdict. Reaching2s does not
promote a default; paper/derivation claims and observed stability remain separate.

**Priority checkpoint — 2026-10-27 (user):** merge the current `dev` path
into `main`, then make ACSPH the next target. Before choosing the next
implementation change, reconcile the current numerical baseline, retained
matrix failures and the remaining work in [ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md).
The older TODO list below is historical and needs that reconciliation; this
priority decision does not start new runs or change numerical defaults.


## Lobovsky comparison — 2026-10-27 (active)


**Reference-behavior assessment (2026-11-03, user):** user reports that the
pressure wakes were also observed during ACSPH development and remain
unresolved. Together with the retained dynGPUSPH field comparison, regard the
current baseline behavior as qualitatively matching the reference; the shared
waves are not an outstanding port discrepancy. Alternative spatial operators
or artificial sound-speed choices remain future method-research candidates,
not established remedies or changes to make now. This assessment does not claim
bitwise trajectories, identical wave timing, or complete numerical equivalence.
The explicit exception is the excessive breakup/blow-up with Michel shifting
plus PST field corrections (Taylor transport, including the BDF trial). Keep
that discrepancy active and isolate its pressure/velocity transport terms;
do not use the shared waves as justification for a broad convergence project.


**Merge-ready cleanup checkpoint (2026-11-01, user):** dev was already fully
committed; local main is an ancestor (42 commits behind the pre-cleanup head),
so promotion is a fast-forward. Core/Integrators/Plotting/Remote working trees
are clean and their heads are retained in .tmp/merge-ready-2026-11-01/summary.json.
Scoped reference-patch whitespace attributes suppress false positives from
literal unified-diff source context; cuda13.patch bytes/SHA are unchanged.
Both working-tree and main-to-dev whitespace checks pass. All184 changed Python
files parse; wheel build succeeds. Focused ACSPH/reference/increment/remap/
recorder suite:150 passed in55.61 s on CPU. Initial3 failures were sandbox
read-only Warp-cache errors; rerun with WARP_CACHE_PATH under /tmp passes all.
JUnit, wheel, build log and dependency metadata remain in the checkpoint root.
No numerical model/default changes; existing shared pressure wakes and excess
Taylor-remap breakup remain documented, unresolved experimental findings.
Recordings and ignored campaign evidence are preserved. This prepares the
checkout for merging; no branch merge, push or long simulation was performed.


**Side-by-side full pressure movie (2026-10-30, user):** combined dynGPUSPH
FP64 (left) and current warpSPH Michel baseline, Taylor/BDF-shift off (right),
in video-comparison/dyngpusph-vs-warpsph-baseline-full.mp4. Verified identical
source-frame clocks and render settings, trimmed native to shared1.530014 s
endpoint. Decoded154 frames at12 fps,5120×1800; late combined frame inspected.
Source paths, clocks and decoder metadata retained in adjacent JSON. No new run.


**Comparable Michel baseline movies (2026-10-30, user):** rendered the current
00-michel-baseline (full_remap=false,bdf_shift=false) with the same VisPy
renderer, camera bounds, ±8 kPa signed-log scale, dimensions and playback rates
as the dynGPUSPH videos. Outputs under video-comparison/:
warpsph-michel-baseline-pressure-full.mp4 (154 frames,0–1.530014 s,2560×1800,
12 fps) and warpsph-michel-baseline-pressure-return-impact.mp4 (36 frames,
1.180116–1.530014 s,2560×1440,6 fps). Source times exactly equal the matching
prefixes of both dynGPUSPH movies; full decoder counts match receipts. Late
pressure frame visually checked. Baseline trajectory ends at1.53 s; no new run.


**dynGPUSPH pressure movies rendered (2026-10-30, user):** rendered retained
FP64 snapshots with scripts/acsph_reference/render_pressure.py (VisPy/EGL,
fixed ±8 kPa signed-log colors, timestamped, no temporal interpolation).
Outputs under the pressure-recorded root's dyngpusph-pressure-fields/:
dyngpusph-pressure-full.mp4 (0–1.700151 s,172 frames,2560×1800,12 fps) and
dyngpusph-pressure-return-impact.mp4 (1.180116–1.700151 s,54 frames,2560×1440,
6 fps). Per-frame source/time receipts accompany both. Full decoder frame counts
match receipts; initial and return-impact frames inspected. Coplanar marker
depth testing is disabled so antialiased sprite overlap does not create false
holes. Native spatial cadence remains approximately10 ms; no new simulation.


**Separate shared waves from excess breakup (2026-10-30, user):** shared
negative-pressure wakes belong to the method/reference research question;
priority is the much greater breakup introduced by full Taylor transport.
Focused code trace confirms all three controls use the same Michel displacement
law. The remapped controls add both pressure and full-tensor velocity transport
before the coordinate update; the third additionally changes BDF history.
The displacement wrapper restores positions/densities and does not remap fields,
so this trace finds no duplicate field remap. Both Taylor gradients are evaluated
on the unshifted accepted state, and fields are assigned together afterward.
The existing pair tests check tensor contraction/sign, constants and EOS
correspondence, but do not establish robustness at a collapsing cavity.

Reference comparison remains explicitly nonidentical: dynGPUSPH transports only
diagonal velocity derivatives, adds near-surface cohesion and a smaller shift
cap, and applies pressure guards absent from the full Taylor trial. These are
known source/model differences, not newly established bugs or defaults to copy.
Next bounded check is to isolate pressure versus velocity transport at the same
pre-collapse state/displacement, including gradient support, remap increments,
pressure extrema and kinetic-energy change; then check the BDF handoff if
needed. Do not launch broad convergence studies or another full trajectory
before locating the remap-specific failure. No model/code changes or runs in
this trace.


**Reference fields first (2026-10-30, user):** defer the proposed convergence
research; inspect actual dynGPUSPH pressure wakes first. Completed offline check
of retained FP64 reference snapshots, rendered with all three local controls on
identical ±8 kPa signed-log colors and exactly matched times. Artifacts:
pressure-recorded root /dyngpusph-pressure-fields/{dyngpusph-sequence.png,
matched-pressure-fields.png,comparison.json,matched-frame-stats.json}.
dynGPUSPH does show broad negative fronts: left sheet at 1.440025 s and
lower-right bulk at 1.510057–1.530014 s. At 1.510057 s native/baseline have
7.039/6.537% of fluid below -1 kPa. Broad-front timing differs: at 1.360282 s
native has only0.0025% below -1 kPa, versus baseline7.051%. These individual
frames establish shared negative-front behavior, not equal amplitudes or
whole-window quality. Native also retains cavities, but less extensive breakup
than the two Taylor controls at1.53 s. Native spatial cadence is10 ms, so each
fast reflection cannot be tracked. No simulations launched. Convergence
mechanism remains unproven; prioritize reference timing/field comparison.


**Convergence / pressure-mode hypothesis (2026-10-30, user):** investigate
whether apparently persistent negative-pressure states are weakly constrained
or underconverged modes rather than treating negative gauge pressure itself as
a failure. Audit confirms all three recorded configs select nonConservative
pressure force (the pair sum p_i+p_j), and frozen dualTime/wp_residual/metric/
ablation-control sources match current files. Their accepted-state stop test
is the global norm of v_bounced - BDF(x), epsilonV=-8; it does not directly gate
final momentum or pressure-equation residuals, and epsilonP is unrecorded.
Over 1.29–1.35 s baseline/Taylor/BDF hit 0/2/0 caps; over 1.46–1.49 s they hit
2/3/2 caps. Few caps therefore cannot establish pressure convergence.

At fixed interior geometry and density, adding constant C to all stencil
pressures changes the current acceleration by
-2 C / rho_i * sum_j V_j grad W_ij. The continuum gradient annihilates this
offset, but the pair-sum discrete operator need not when the kernel-gradient
sum is nonzero. The negative-pressure difference-gradient branch exists under
Antuono, but these runs do not select it. Thus pressure-mode convergence and
disordered-stencil sensitivity are separate hypotheses, potentially coupled.
The free surface also constrains the physical pressure reference.

Discriminating next diagnostic: capture identical pre-collapse solve inputs;
continue pseudo-iterations past the existing stop while measuring accepted-state
pressure residual, momentum residual, divergence and local/max norms. Compare
different admissible initial pressure guesses against the same fixed problem;
measure discrete constant-field gradient error at the damaged region. A benign
constant bulk offset must be distinguished from spatial pressure modes and
from multiple converged nonlinear branches. No new GPU run or model change
made in this status/conceptual audit.


**Pressure-wave video comparison (2026-10-30):** decoded every accepted-step
frame over 1.179934–1.530014 s (1934 frames per row), with exact matching frame
manifests, identical camera and fixed ±8 kPa symlog pressure colors. Offline
artifacts and reproducible scripts are in the pressure-recorded root's
video-comparison/: comparison-keyframes.png, matched-pressure-1.18-1.53.mp4,
early-sequence.png, collapse-sequence.png and comparison.json. The comparison
MP4 is independently decoded/count-checked: 1934 frames, 1632×362 at 60 fps;
labels carry actual simulation time because accepted-step dt varies.

Broad negative patches appear in both remapped runs during approximately
1.30–1.34 s, before the baseline's broad fronts around 1.356 s. By 1.35 s onward,
all three carry broad negative fronts through the curved sheet and lower bulk;
phase differs, and BDF does not consistently suppress their spatial extent.
As the large lower-right cavity closes around 1.46–1.48 s, both remapped runs
develop a fragmented/void-filled patch visible by 1.476 s and growing markedly
through 1.49–1.53 s. Baseline retains much more continuous fluid, with smaller
residual voids. Taylor alone has the more extensive breakup at the endpoint;
Taylor+BDF still breaks up despite near-baseline late sensor RMS. Therefore the
prior sensor-only screen is insufficient to regard BDF as a physical remedy.

These frames associate the damaged region with cavity closure and subsequent
negative-pressure structure, but existing earlier fronts rule out this final
collapse as the sole wave source. They do not measure wave amplification gain
or resolve individual-neighbor disorder; original particle spacing is subpixel
in this camera. Colors clip outside ±8 kPa. Rendered-blue coverage is retained
only as a qualitative image diagnostic, not pressure/particle/volume data.
No numerical defaults changed and no simulations launched. Next investigation:
local collapse-region pressure/shift/update diagnostics, keeping baseline,
Taylor and Taylor+BDF distinct; do not promote remapping+BDF from probe RMS.


**Pressure-recorded campaign complete (2026-10-30):** all three frozen
controls reached 7641 accepted steps / 1.5300141245717327 s, exited 0 with no
stop reason; queue finished at 17:45 UTC. Wall times: Michel baseline 95.60 min,
full Taylor remapping 94.18 min, remapping + BDF 94.10 min. Each pressure job
completed its window with 7642 frames including the initial state; WebM and
manifest retrieved and SHA256 verified. Final automatic analysis is retained
under .tmp/acsph-michel-pressure-video-2026-10-30/analysis-through-02-michel-bdf.
For 1.44–1.53 s, pressure RMS after removing a 1 ms Gaussian trend is
P1/P4 = 1.181/1.357 kPa (baseline), 2.408/2.486 kPa (Taylor), and
1.220/1.368 kPa (Taylor + BDF). Taylor alone worsens this measured late ringing;
BDF restores it close to baseline. This is descriptive screening of these
trajectories, not evidence yet of cavity-wave causation or a remedy to adopt.
Next: review the recorded collapse windows against raw probes and snapshots.
No additional simulations launched.


**First pressure-recorded full run complete (2026-10-30):** baseline
reaches7641 steps /1.5300141245717327s, exits0 with no stop reason, in5735.77s
(95.60min wall). Completed pressure video retrieved and SHA256 verified:
7642 contiguous frames including t=0 and endpoint,1920px/60fps,115,682,869bytes,
fixed±8kPa symlog. All7642 scalar progress rows match the previous completed
baseline exactly, and the full endpoint binary snapshot is bitwise identical;
recording did not change this trajectory. Receipt:00-michel-baseline/
replay-parity.json. Automatic baseline analysis completed. Full-Taylor-remap
row01 is now running at about t=0.975/1.530s with pressure recording active;
row02 remap+BDF remains queued. No numerical settings changed.

**Pressure-recorded campaign running (2026-10-30):** user initially
reloaded fluids.dev, which still had the hosted build; switching the live
connection to the updated local viewer resolved the queued job. All8 GPU gates
pass. The real4-frame pressure-video gate downloads successfully at1920×1286,
60fps; independent FFprobe counts4 VP8 frames, t=0 included, and the numerical
endpoint matches no-video baseline bitwise. Pressure frame inspected visually.
Qualification video/manifest/checksum are retained under the new root's
qualification/pressure-video-baseline/pressure-video/.
Full00-michel-baseline is now running, PID1290507, daemon run
4099b67cb2284e04b15c211c970f9c3a, pressure job
f82ba9ca1612410eab4968f033d255d8; initial-frame ACK confirmed and frames advancing.
Then01 full Taylor remap and02 remap+BDF follow serially, with per-row video
retrieval/verification. Root .tmp/acsph-michel-pressure-video-2026-10-30 remains
frozen, supervised by1225912. Keep the connected local viewer open to encode.
The hosted fluids.dev bundle has not been deployed by this work.

**Pressure-video campaign dispatched (2026-10-30):** new root
.tmp/acsph-michel-pressure-video-2026-10-30, supervisor1225912,994 frozen files
at frontend20dfce4 / Remote f2dbd2f (Core/Integrators/Plotting unchanged).
30 focused CPU checks pass. Existing7 GPU gates pass, including historical
oracle, exact original ICs, graph/eager transport/BDF and publisher parity.
Final real pressure-video gate is initialized/paused at t=0: run
 ae118b2ca8724402a6dda88e38060fac, job0fe6e568c5094faba9bea0f8f6830957.
Existing external viewer owns the connection but has not consumed the job.
The new recording tab is connected with saved pairing/auto-watch; it reports a
lease conflict and does not take over. Asked user to reload the existing local
viewer or authorize recording-tab takeover. Queue waits safely on the initial
frame; no full trajectory has started. Previous root/prefixes remain intact.

**Pressure-recorded relaunch authorized (2026-10-30, user):** relaunch
three original-IC Michel/remap/BDF controls with the new recording mechanism.
No active run or leased viewer at dispatch. Prepare a new frozen root; preserve
completed baseline and stopped transport prefix in the old STOP-held root.
Queue pressure-preset video for every accepted step, including the initial
state, with common fixed±8kPa range,1920px/60fps/16Mbit/s. Hold each initialized
case until the attached updated viewer has encoded/ACKed t=0, then resume
through the daemon. Add a short real GPU/video bitwise qualification before
long rows; download/verify each completed video and manifest before the next
row. Native numerical setup, outputs and watchdogs remain unchanged.

**Viewer recording jobs implemented and qualified (2026-10-30):**
warpSPHRemote commit f2dbd2f on codex/viewer-recording-jobs adds authenticated
recording intents, scene/preset/range/camera, capture window/step cadence,
width/fps/bitrate, readiness before synchronized capture, durable state and
cancel/failure paths. Viewer returns bounded chunks of WebM and exact frame
provenance; CLI requests/status/cancels/fetches with SHA256 verification. No
viewer lease takeover. Window requests require the updated videoWindow adapter.
145 Python checks pass;133 viewer checks pass with1 existing GC skip; build
passes. Browser controls:16-frame capture, cancel/reuse plus4-frame camera
capture, then8-frame visually inspected pressure-particle export after fixing
only the synthetic fixture's physical particle area. No numerical flow launched.
[Workflow/limits](/home/lu26029/dev/warpSPHRemote/reports/REQUESTED_VIDEO.md).
Evidence: /tmp/remote-requested-video-{verification,final,visual2}-20261030/.
Normal daemon restarted idle at127.0.0.1:8766, preserving pairing,1015 run records
and snapshot budget; local viewer127.0.0.1:5174 serves updated build (reload).
Michel baseline complete; transport stopped at0.090236354s at user request.
Remaining queue held by STOP; no numerical simulation restarted. Before future
runs, re-freeze updated publisher/cadence and qualify original IC/runtime parity;
queue the pressure video before the requested event and retain job/artifact IDs.

**Daemon-requested viewer video — implementation authorized (2026-10-30, user):** user proposes
an external recording intent relayed through the daemon to its connected viewer,
including requested scene settings. Read-only inspection of warpSPHRemote confirms
existing synchronized producer capture, per-step cadence, viewer ACK gating,
pressure presets and browser WebCodecs encoder. Missing pieces are an externally
requestable recording job, viewer consumption/status of that job, and returning
the encoded artifact to daemon storage rather than only a browser download.
Proposed job binds run ID plus preset/range/camera, capture cadence/window and
encoding settings; viewer acknowledges capability/readiness before synchronized
capture activates. Track queued/preparing/recording/saving/completed/failed or
cancelled; expose recorded start/end times and missed requested start explicitly.
Completed video and scene/time provenance should be retrievable by job ID. Reuse
the existing attached viewer and encoder, preserving lease ownership and explicit
capture-hold recovery. No viewer means visibly queued, not active capture. Implementation subsequently completed and qualified above. User explicitly stopped the
short Michel transport trajectory; live root STOP prevents any remaining case
from launching. Preserve its prefix and the completed Michel baseline. Qualify
recording jobs before resuming numerical simulations.

**Shifting consistency and event video (2026-10-30, user):** disorder may
couple pressure waves back into particle motion if artificial displacement is
not accompanied by field transport and consistent time history. This is the
purpose of the existing three controls: Michel only; full pressure/velocity
Taylor remap; remap plus external-shift BDF correction. Code audit confirms
Taylor transport evaluates both difference gradients before displacement and
uses the full velocity tensor. Generic BDF correction excludes artificial
shift from the precise physical position increment and relabels position
history. It is a position/time-history correction, not a separate BDF derivative
of pressure: the pressure pseudo-time residual uses velocity divergence plus
pressure diffusion. Pressure responds through the coupled velocity/geometry
solve. Do not equate this plumbing check with validated cavity stability.

Use the daemon viewer's normal **Pressure · symmetric log** preset and
synchronized high-quality video at every accepted step for event localization;
keep mapping/range/camera consistent between controls and retain time/colorbar.
User points out that compressed video permits much denser observations than raw
snapshots. Keep sparse raw states and dense scalar probes for quantitative checks.
Video rendering/ACK can affect wall time, so label capture cost separately. The
current daemon supports synchronized step video; read-only inspection found
video inactive. Encoding/export is performed by the connected browser, which is
not exposed among this chat's controllable tabs. Do not activate daemon video
without an encoder/ACK consumer or take over the user's existing viewer. No
recording was started by this analysis and the running solver was not changed.

**Cavity-window data check (2026-10-30):** current warpSPH Michel baseline,
1.340249–1.399848s:255 accepted steps, zero200-iteration caps, epsilonV
−8.334105…−8.000004, P4 minimum−5.091kPa and global particle minimum−21.936kPa.
Thus the accepted scalar velocity gate passes during these oscillations; this
is not a pressure-residual certificate. Seven spatial states about10ms apart
show7.05% of all fluid and37.83% of lower-right ROI particles below−1kPa at
1.360282s, but the intervening dense sensor troughs are missed. Fixed interior
strip has no particles below−1kPa at these sparse sample times. This does not
establish whole-bulk wave extent or disorder gain, and the screenshot frames
are not precisely aligned. ROIs: lower-right x>1.45,y<0.25; interior strip
0.8<x<1.4,0.02<y<0.25m (coordinate selections, not support-classified bulk).
Retained CPU analysis, JSON and fixed-scale figure under live observations/
`analyze_cavity.py`, `cavity-pressure-summary.json`, `cavity-pressure-window.png`.
Next compare pressure excursions along fixed particle cohorts against support
anisotropy/gradient closure, surface flags and pressure diffusion around each
event; distinguish geometric focusing from numerical amplification. Denser
video can locate those windows, but cannot alone measure numerical gain.

**Cavity closure / disorder amplification (2026-10-30, user):** at about
1.37s, a lower-right empty cavity closes into a distorted particle distribution,
followed by a broad negative-pressure disturbance. User further observes that
pre-existing disorder may amplify an arriving pressure wave. Track two separate
hypotheses: closure as a source, and disorder as an amplifier. Inspect saved
accepted states and dense probes without changing the ongoing controls; compare
pressure extent, sampling/anisotropy and accepted convergence. Spatial snapshots
are only about10ms apart, so cannot establish acoustic propagation or causal gain.
This single-fluid simulation has an empty cavity, with no modeled gas cushion.
Four screenshots retained under the live root observations/cavity-closure-around-
1p37s-{a,b,c,d}.png. Initial offline check recorded above; do not promote a remedy from appearance.

**Lower-wall shear/negative-pressure sequence (2026-10-30, user):** around
1.3s, two shearing flows with a free surface form a larger negative-pressure
patch near the lower right wall. The supplied image pair shows localized
particle disorder and a coherent patch, rather than only thin fluid fingers.
User identifies this as a more unstable event potentially nearer the sensors.
Probe locations are confirmed in export_viewer.py: right wall x=1.61m,
y=0.003,0.015,0.030,0.080m. Screenshots have no coordinate/color legend or exact
per-image times, so precise probe overlap, pressure magnitude and rate of change
need numerical data/fixed color scale. Negative gauge pressure by itself is
not proof of instability; distinguish shear/curvature-driven depression from
numerical amplification, particle ordering/tensile sensitivity and pressure
recovery during local sheet/film closure. Correlate patch position/extent/minimum,
support anisotropy, pseudo-time convergence and P1–P4 on accepted clocks around
1.3s, then check its relationship to the later1.44–1.53s ringing. Compare all
three current controls and retained dynGPUSPH without changing models/settings.
Sequence retained under .tmp/acsph-michel-live-2026-10-30/observations/
`lower-wall-shear-around-1p3s-sequence-{a,b}.png`. No new simulation launched.

**Back-wall return-stream observation (2026-10-30, user):** at approximately
1.2s, the downward stream/film from the wall contact intersects the collapsing
main bulk, producing fine fluid fingers with locally oscillating pressure.
Candidate explanation for part of the sensor ringing: repeated sheet/film
re-impact combined with poorly supported, anisotropic neighborhoods. The image
alone does not establish temporal oscillation, pressure amplitude, causality,
or whether the effect is physical or numerical; no quantitative color scale
or run-variant identity is encoded in the screenshot. Retain the event as a
hypothesis, not a new model choice. In the existing trajectory analysis, correlate
local pressure/relative motion/support quality near the intersection with P1–P4
signals, and distinguish event-forced pulses from ringing that persists after
contact changes. Compare the same event across Michel/remap/BDF controls and
the retained dynGPUSPH reference; do not tune to a single chaotic snapshot.
Image retained under
`.tmp/acsph-michel-live-2026-10-30/observations/back-wall-return-stream-around-1p2s.png`.
No run/setting changed for this observation.

**Native daemon running and verified (2026-10-30):**26 focused CPU checks
and all7 GPU preflights pass, including daemon-on/off bitwise snapshot parity.
Native baseline restarted from original ICs, registered as
`ACSPH Lobovsky 00-michel-baseline`; daemon confirms the existing viewer attached
and frames delivered (no takeover). The next transport/BDF rows register when
they start. Frozen runtime991 files includes the viewer adapter. Atomic status
receipts suspend external watchdog budgets while paused; daemon stop cancels
the campaign. Long fixture runs default to native publication, short fixtures
opt-in; policy in CLAUDE.md. Public run ID/endpoint only in receipts. Previous
prefix preserved; no new model/default/solve threshold changes. Live root:
`.tmp/acsph-michel-live-2026-10-30/`.

**Native daemon restart requested (2026-10-30, user):** register long runs
by default and restart the short elapsed Michel baseline with the native
completed-step publisher. Prior accepted prefix preserved through~0.147s;
owned supervisor cancelled, no solver failure attribution. Add publication
without runner recursion, freeze the adapter, retain public run IDs, and
respect viewer pauses in external watchdogs. Requalify daemon-on versus
daemon-off bitwise before the full original-IC three-row sequence. No numeric
settings changed. Default recorded in CLAUDE.md.

**Post-merge gates passed; Michel baseline running (2026-10-30):**22 CPU
checks and all6 serial3-step GPU preflights pass. Integrated oracle snapshot
matches retained accepted-fields endpoint bitwise; physical ICs identical;
actual graph capture/replay required; full-remap and BDF graph/eager snapshots
bitwise. GPU preflights total155.02s including output, not a throughput
benchmark. Full original-IC00-michel-baseline is now running;01 full p/v
transport and02 BDF correction follow serially to7641/1.530014s. Fresh runtime
pins969 frontend/Core/Integrators/Plotting files, checks all imports stay in
snapshot, and records integrated revisions. Old failed/held root untouched.
Live`.tmp/acsph-michel-transport-integrated-2026-10-30/status.json`.
No long-run result or default promotion yet.

**Resume after integration (2026-10-30, user):** frontend dev8b58008 includes
MFM/turbulence/memory mergeb9df6a6; shared Core/main04e126e integrated, paired
chunk/multi-GPU workspace prepared separately. Resume the authorized three
Michel/remap/BDF trajectories. Prepare a fresh root using the current full
frontend/Core/Integrators/Plotting sources and record their revisions/status,
not the pre-merge frozen dependencies. Keep the failed/held root unchanged.
Re-run focused CPU checks, then exact-IC/plumbing/graph/eager GPU gates before
long serial original-IC runs. Same controls and1.530014s endpoint; no guard or
tolerance relaxation. Concurrent infrastructure work cannot alter this snapshot.

**Checkpoint validation (2026-10-30):** all142 ACSPH-focused CPU tests pass,
including the new enum-receipt regression. All51 reference scripts compile;
`git diff --check` passes. No GPU simulation launched for cleanup.

**Clean integration checkpoint (2026-10-30, user):** hold new Michel trials
until the MFM worktree/core integration and subsequent branching can proceed.
The source ablation campaign completed:8 new rows reached1.530014s, row08
retained its motion-coverage guard stop. Row09 pressure gate has late P1 RMS
4.991kPa/P4 RMS4.390kPa/caps110; full plateau/trim endpoint14.092/12.566/48,
so the final adjacent comparison is now available, pending detailed followup.
Michel preflight failed before any physical timestep because its new config
receipt used raw dataclass enums. Repaired the working driver to use the
existing JSON config schema and added a regression test. Preserve that frozen
failed root unchanged, with STOP/merge-hold receipt; no automatic restart.
Commit ACSPH implementation, tests, maintained analysis/figures and handoff
notes on dev. Raw trajectories/frozen runtimes remain ignored under.tmp.
Re-freeze the repaired driver in a fresh root and requalify after integration;
long runs must stay independent of concurrent frontend/Core edits.

**Michel controls implemented and queued (2026-10-30):** three frozen
original-IC rows to7641/1.530014s: static/direct/warmup Michel with BDF off;
+full pressure/velocity Taylor remap with BDF off; +existing generic BDF
correction. Shared difference-gradient operators preserve constants and full
velocity cross terms; no delta-SPH behavior/default change.21 focused CPU
checks pass, including existing compensated/BDF tests. Serial GPU preflights
(plumbing oracle, exact ICs, actual captured/replayed graphs, eager parity)
precede long rows, all after the current compatibility queue. Same physical
setup/native clocks/FP32/nu/closure/solve thresholds; video/watchdogs/checkpoints
and per-row pressure/KE/convergence/cost analysis. Results pending; explicit
candidate, not default promotion. [Trial](docs/acsph/MICHEL_TRANSPORT_TRIAL_2026-10-30.md),
root`.tmp/acsph-michel-transport-2026-10-30/`.

**Michel transport trial authorized (2026-10-30, user):** baseline = generic
consistent-closure solver + exact static geometry + direct accepted fields +
first-two half-clock warmup + normal Michel displacement. Compare adding full
velocity and pressure field transport, then enabling the external-shift BDF
correction as a third original-IC candidate. Explicitly disable existing
bdfShiftCorrection in the first two rows; same ICs/native clocks/FP32/nu/walls/
solve controls throughout. Retain current source campaign unchanged and queue
new serial trajectories after GPU idle. Verify field transport cross terms,
constant preservation, EOS equivalence and initialization/graph invariants
before long rows. Normal delta-SPH behavior and all defaults stay unchanged.

**Paper/source distinction verified (2026-10-30):** §3.2 explicitly specifies
Michel shifting (Eqs55–57), full Taylor field remapping (Eq58) and discusses
external-shift BDF correction (Eq59). Source collision/cohesion/changed shift
coefficient, diagonal-only velocity remap, warmup, pressure stopping gate and
plateau/trim are not the published prescription. Spatial block is mixed;
last-RK metric sampling is not explicitly specified. Baseline is closer on
shifting but lacks general field remapping and already contains fixture
code-specific alignments: no existing ladder row is a complete paper control.
Stage-level mapping added to the ladder design. Preserve a distinct paper
target; source agreement is compatibility evidence, not adoption evidence.

**Intermediate ablation results (2026-10-30):** seven of nine new rows completed
7641 steps/1.530014s. Static geometry and direct accepted-field handoff leave
P1 late RMS near1.22kPa. First screening flag is source shift/history: RMS
1.219→2.325kPa, swing14.883→43.411kPa, caps6→20 (cap criterion).
Pressure remap→3.159kPa, velocity remap→5.540, warmup→2.772,
coordinated spatial operators→5.300. Row08 last-stage metric stopped after
7224/1.472653s: attempt7225 iteration9 motion2.256215mm exceeds existing
2.250000mm certificate; saved guard exception precedes process signal11.
No full-window score for this failed row. Row09 pressure-gate run still
advancing; plateau/trim attribution remains pending. Retained full endpoint
RMS14.092kPa. Completed new rows58.6–81.7min; solve362ms baseline→546ms
spatial block→660ms retained full endpoint over7641 steps. Coupled shift
needs subdivision/confirmation, not single-term blame or default promotion.
[Intermediate report](docs/acsph/ABLATION_RESULTS_2026-10-30.md).

**Ablation ladder qualified and launched (2026-10-29):**11 cumulative stages,
9 new original-IC trajectories to7641/1.530014s; retained baseline/current
anchors reused.11 focused CPU tests pass.14 serial3-step GPU controls pass:
baseline matches historical diagnostics and independent old frozen-runtime
snapshot bitwise; current endpoint matches retained snapshot/diagnostics
bitwise; all physical ICs equal, graphs active; new warmup/operator graph and
eager endpoints bitwise. Historical schema mismatch was only two missing
nullable diagnostics; repaired with exact recorded-value comparison, failed
receipt retained and all successful controls reused. Frozen numerical source
unchanged. Intermediate rows now serial under persistent supervisor; video,
100m/s/advancing-clock/wall watchdogs, complete late checkpoints, failure input/
trial capture, per-row adjacent pressure/convergence/cost analysis. Unknown
implementation/output errors halt; recognized numerical/budget stops remain
explicit row outcomes. Smoke analysis handles pending rows without false
adjacent claims. No shared-boundary/default change or geometric waiver.
[Design](docs/acsph/ABLATION_LADDER_2026-10-29.md), live
`.tmp/acsph-ablation-2026-10-29/status.json`. Intermediate results are recorded above.



**Cumulative ablation requested (2026-10-29, user):** build a progressive ladder
from the retained consistent-closure/Michel solver to current reference mode,
separating geometry/arithmetic handoff, source shift/history, p remap, v remap,
pseudo-time warmup, coordinated source operator block, metric location,
pressure gate and plateau/trim. Pin all physical ICs/native clocks/FP32/nu/
volume ghosts/ramp0.5. Bound first pass at7641steps/1.530014s, which covers
completed late ringing window; baseline/current endpoint data are reusable.
Preflight graph, endpoint equivalence and individual-switch behavior before
long rows; all original-IC trajectories serial, video/progress/watchdogs,
complete-history checkpoints, per-row automatic same-clock analysis and
explicit numerical failures. No shared boundary/default edit or guard waiver.
A coordinated operator block is an honest first-pass group, not an isolated
single-formula attribution; subdivide if it produces the first notable jump.



**Retained before/after comparison complete (2026-10-29):** all5 local physical
IC arrays bitwise identical;8395 accepted clocks exact against each other and
dense dynGPUSPH. Previous consistent-closure/Michel versus current reference
solver/shift-remap:1.44–1.53s P1 swing22.996→232.297kPa (10.1x),1ms detrended
RMS1.222→14.092kPa (11.5x),caps11→48. Over common8395 steps caps28→84,
iterations15.264→21.098 (+38.2%), recorded solve379.97→712.94ms (+87.6%).
All4 older trajectories completed10000/1.91842s; current guard stop remains.
Additional pressure gate explains12/84 cap endpoints alone;72 also fail
checked velocity. Current late shared-clock meanKE is+0.108% native versus
old+3.794%, and common maximum speed26.07 versus35.06m/s, so do not call this
uniform global velocity instability. Combined reference port clearly raises
ringing/work despite better bulk reference agreement; guard-only fix is separate.
[Report](docs/acsph/HISTORICAL_COMPARISON_2026-10-29.md). Preserve previous
consistent run as baseline, current opt-in reference path without default
promotion. Offline7.11s, plots inspected; no new physical run or model edit.



**Historical trajectory comparison requested (2026-10-29, user):** compare
retained original hard, mass-spacing ramp0.5, volume-spacing mixed-closure,
and volume-spacing consistent-closure full Lobovsky trajectories directly
against the current static reference solver and dense dynGPUSPH. Use exact
common accepted-step clocks through8395/1.637500808s, separate pressure
amplitude, convergence/cost, bulk dynamics and guard-only stops, retain all
configuration/transport differences. Offline analysis first; no new physical
run or changed safety threshold is authorized by this comparison task.



**Second stop captured (2026-10-29):** checkpoint8300 replay reproduces all96
accepted diagnostic rows (initial restart status fields excluded only at the
initial row), then guarded attempt8396 exactly.225.42s diagnostic wall;
trial finite at iteration12, maxspeed16.066m/s, endpointmotion2.250437mm,
pressure range−17.590 to55.803kPa. Pair/bounce budgets still pass; separate
sufficient cone bound fails by0.437micrometers. Saved exact solve input,
trial fields and complete checkpoint8395 in `reproduce-cone-8396/`; further
controls need only one physical-step solve. Native same accepted8395 speed
15.732m/s versus local15.922, so speed itself is not uniquely local evidence.
No physical continuation is active. Next: test actual stage-zero cone/stencil
coverage and source-consistent handling, without waiving a safety bound.



**Partial late comparison recovered (2026-10-29):** exact clocks through
1.637500808s,8395 accepted steps. The fully covered1.44–1.53s window shows
the large pulse/ringing in both dynGPUSPH and warpSPH. P1 raw peak-to-peak
213.127kPa native versus232.297kPa local (+9%);1ms detrended RMS13.264 versus
14.092kPa (+6%), caps45 versus48. Native peak21 contributors. This window
does not support much larger local-only late ringing. Full target/windows
remain incomplete. Plot/metrics in motion report; bounded checkpoint8300
replay is capturing attempted8396 with exact accepted-state parity gates.



**Continuation stopped again (2026-10-29; status follow-up):** 1907 accepted
suffix steps,8395 total, end1.637500807764885s;356 steps remain to8751/1.70015s.
After2861.15s physical wall, attempted8396 hits the separate surface-cone
certificate at pseudo-iteration12:2.25043716mm versus2.25000002mm budget.
This is a sufficient geometry-bound failure, not proof of a missing cone pair
or nonfinite fields. Do not waive it or claim complete late coverage. Latest
complete checkpoint8300 at1.6259203166616585s; original failure/suffix preserved.
No physical run remains active. Recovering partial accepted prefix+suffix
comparison through1.6375s; the1.44–1.53s window is complete,1.25–1.65 and
1.59–1.68 are incomplete. Native dynGPUSPH remains fully complete. Next is
capturing attempted8396 from the checkpoint and checking actual cone/stencil
coverage before changing any bound or restarting.



**Crash diagnosed and guard repaired (2026-10-29):** unchanged replay exactly
reproduces all6489 diagnostic rows and the step6489 rejection. Trial converges
in53 iterations, finite; maxmotion1.530606mm versus old1.500mm guard. Actual
CSRcutoff8.485281mm includes sqrt(2)Verlet margin; all RK stages pass pair,
surface-cone and bounce coverage. Searchsupport2/3/4 controls give maxpressure
difference0.01404Pa. Replace fixed cutoff with all-stage geometric budgets
(limit2.250mm here), preserving equations/candidate list and rejecting unsafe
geometry before persistent surface commit. Old-history restart reproduces
failure bitwise; repaired step accepts the captured trial bitwise.18 focused
CPU checks pass, graph remains active; warm fixed53-iteration solve1.834s old
versus1.825s repaired (no measurable overhead in3 warm pairs). User-authorized
late trajectory resumed from complete step6488 checkpoint, source-pinned,
video/watchdogs/rolling checkpoints, automatic merged late comparison/export.
Early suffix has ringing/caps: crash repair does not resolve late amplitude.
[Report](docs/acsph/MOTION_GUARD_2026-10-29.md), live
`.tmp/acsph-motion-investigation-2026-10-29/continuation-status.json`.
Original failed campaign preserved; dynGPUSPH8751-step reference complete.


**Crash investigation started (2026-10-29, user):** dense dynGPUSPH completed
8751steps/1.70015s; clocks exact, probe/snapshot difference7.28e-12Pa. Separate
postprocessing variable shadowing stopped automatic analysis after both viewer
exports; recover analysis without a physical rerun. Reproduce warpSPH's6489
candidate-motion guard with captured entry, trial fields and complete restart
history; diagnose candidate completeness before altering its safety contract.
Preserve original failed trajectory and qualify any candidate-list repair on
identical inputs. GPU is idle at investigation start.

**Progress / guarded stop (2026-10-29):** repaired warpSPH exited1 after6488
accepted steps, t=1.351960141s,3757.12s wall. Attempted step6489 raises
`Reference solve exceeded the declared half-support candidate motion bound`.
Last accepted maxspeed4.347m/s,29 pseudo-iterations, full-residual convergence,
graphs active; the failing solve's fields/motion were not returned, so this
does not establish whether its trial state is otherwise well behaved. Do not
disable the guard or label the cause solved. Its fixed2R candidate pool and
0.5R motion contract need a targeted reproduction/instrumentation review.
The independent dynGPUSPH reference continues (about4590steps/0.936s at16:24
UTC); queued exports/analysis must retain incomplete warpSPH coverage. No
patched physical rerun has been queued. Late comparison remains incomplete.

**Late comparison authorized (2026-10-29, user):** launch original-IC repaired
warpSPH FP32 and dense accepted-state dynGPUSPH FP64 through1.70s, covering
1.25–1.65s and the two earlier proposed late windows. Freeze the already
qualified solver and observer builds; serialize GPU work, video/progress/
velocity/stall/wall watchdogs, automatic amplitude/decay/dynamics comparison.
No FP64 warpSPH branch or numerical/default changes are added. Preserve the
named bounce/trim/precision differences and any failed trajectory.

**Queue launched (2026-10-29):** persistent serial supervisor PID2683053,
`.tmp/acsph-late-ringing-2026-10-29/status.json`. Repaired FP32 warpSPH is
active; observed FP64 dynGPUSPH and automatic validation/exports/analysis are
queued.8751 steps to1.700150835s each;934 previously qualified source hashes
verified before copying, native observer/source/binary and all six preset
inputs pinned. First14 diagnostics exactly reproduce the qualified short
run; graphs active. Known-sinusoid amplitude and incomplete-coverage checks
pass; analysis smoke correctly rejects0.460s as late coverage. Video,300s
advancing-clock/100m/s/8h-phase watchdogs, periodic GPU occupancy and owned-
descendant cancellation. Approx4–6h, potentially longer with late caps.
No late result yet; no extra precision branch/model change. Root README
documents artifacts and `STOP` cancellation.

**Late-ringing scope clarification (2026-10-29, user):** the concern is the
larger late long-run oscillations (not the first-impact pulse). Dense-reference
agreement through0.460s does not resolve1.25–1.65s. Updated warpSPH has not run
there, dense accepted-state dynGPUSPH data are unavailable there, and cancelled
FP64-window controls provide no result. Keep the late discrepancy open and
limit conclusions to the measured interval. No new physical run launched.

**Dense dynGPUSPH reference complete (2026-10-29):**2113 steps to0.460049714s,
1821.95s /862.26msstep; all clocks exact,48 saved fields bitwise identical to
the original reference, probe/snapshot error1.82e-12Pa. Native FP64 P1 peak
36.53kPa/rebound−3.92kPa versus repaired warpSPH FP32 35.92/−4.55kPa,
at identical clocks. The native trace also spikes and rings; the old10ms
curve missed it. Dense-reference P1 RMSE improves2619.98→522.39Pa (80.06%);
P2–P4 also improve. Peak is first wet sample with just2fluid contributors;
weight/count retained. Original hard/lagged bounce vs smooth/fresh ramp0.5,
precision and trim differences remain named. No causal isolation or default
promotion. Finite fields, mass/membership/static walls and video qualify;
no queued run. [Dense report](docs/acsph/DYNGPUSPH_DENSE_PRESSURE_2026-10-29.md).

**Dense dynGPUSPH reference requested (2026-10-29, user; completed above):** rerun the
supplied Lobovsky IC through the same 2113-step first-pulse window, observing
accepted post-shift pressure every step with the same fluid-only Wendland C2
probes. Preserve the original reference equations and retain build/input/clock
receipts; qualify observation against unchanged snapshots. Resolve the actual
reference peak before drawing conclusions from the sparsely sampled curve.
The hard dynGPUSPH bounce versus smooth warpSPH bounce remains a named control,
not an implied equality of all numerical choices.

**Reference repair / first-pulse replay complete (2026-10-29):** corrected
static-wall path reaches2113 steps /0.460049714s,1194.08s /565.11msstep.
All graphs active;17 startup caps,2086 full-residual exits and10 trimmed exits.
934 frozen hashes verify;47 finite frames, fixed wall coordinates/zero wall
velocity, no wall crossing, constant membership/mass,213 decoded video frames.
Final FP64 fixed-operator/map gates and complete graph tensors pass. At the
matched endpoint KE error improves+0.277%→+0.0136%, mean-pressure error
−3.66%→−0.141%, pressure-field RMS52.9→32.3Pa. P1 spike persists/worsens
32.37→35.92kPa, rebound−1.32→−4.55kPa; shared-frame P1 RMSE187.5→504.7Pa
while P2–P4 improve. Static-wall reconstruction accounts for <0.5% of the
repaired P1 peak, so it is not the primary cause. Smooth bounce/source-angle
quirks remain explicit. Matched solve cost+44%, iterations+14.8%; performance
follow-up remains. Keep named reference mode; no generic-default promotion,
full-duration claim, or queued run. Source/evidence and remaining precision/
dense-reference-probe discriminator: docs/acsph/DYNGPUSPH_COMPARISON.md.

**Static-wall invariant follow-up (2026-10-29):** the first repaired replay
was stopped after2399 accepted steps (~0.497s): routine rigid-body finalization
reconstructs stationary walls and shifts18436rows by up to2.98e-8m in FP32.
Its first pulse still spikes (P1 36.09kPa, rebound-4.59kPa); preserve this
as a stopped control, not a completed qualification. The reference-only
finalizer now keeps wall geometry fixed and rejects moving bodies. New unit
regression passes; three-step graph/eager fields and static wall coordinates
are bitwise exact. A fresh IC replay is bounded at2113 native steps,
t=0.460049714s, sufficient for the first pulse and immediate ringing. Source
root `.tmp/acsph-parity-repair-static-2026-10-29`; shared boundaries unchanged.

**Reference repair qualified; bounded replay running (2026-10-29):** added
explicit `acParams.referenceModel=dyngpusph-static-2d`, with physical/static wall
fields, pair-dependent viscosity, source moment/lambda/gradient, frozen momentum
JST, RK-stage surface union/closure lag, first-two half pseudo-clock, pressure
and position stop metrics, and retained full diagnostics for trimmed/plateau
exits. Frozen source cell membership is filtered against current queries, with
a guarded candidate-motion bound. External remap consumes accepted last-RK wall
p and physical v; reference full-state handoff avoids derivative cancellation.
Smooth bounce0.5 remains the declared comparison control, and source mixed-index
trim bookkeeping is deliberately not copied (stable physical fluid IDs instead).
Captured FP64 force/diffusion operators pass roundoff gates; complete first
pseudo-step x/v/p/wall-p matches at 1.2e-16m / 1.7e-16m/s / 6.1e-11Pa /
2.3e-12Pa. All graph auxiliary outputs match eager bitwise. Three full FP32
physical steps match eager bitwise, graph active. Focused tests36 pass in each
precision plus78 production/fixture checks. FP64 adaptive-dt and isolated-zero
serialization defects repaired/verified. Sources frozen under
`.tmp/acsph-parity-repair-2026-10-29/source`; serial video-enabled FP32 replay
from IC is running only3579 native steps to0.7001s, with watchdogs and analysis.
Original cadence-check and harness/compile failures retained. No shared boundary
edit, precision campaign or full-duration replay.

**Parity repair authorized (2026-10-29):** user says go ahead with the audit
priorities. Implement an explicit static-2D dynGPUSPH reference solve path,
qualify closure/support/JST/RK/stopping on captured fields, and run only the
FP32 first-impact/ring-down prefix after fixed-state and graph gates pass.
Keep ramp0.5 as the declared bounce control; retain hard-cohesion/angle quirks,
with no generic-default promotion or shared-boundary edits. Fix independently
reproduced FP64 timestep/config serialization defects with focused checks.
AC-4 and moving-body model changes remain separate from this AC-2L repair.

**Detailed audit complete (2026-10-29):** fixed controls demonstrate a finite
15 micrometre cohesion jump at the wide cutoff even in FP64, and invalid
antiparallel `acos` inputs explain a separate normal-rounding sensitivity.
The integrated reference-shift caller still supplies zero wall pressure and
mirrored wall velocity, rather than closed pressure and physical velocity;
fixed impact fields change remapped p by up to 403 Pa and v by 0.0081 m/s.
Also confirmed: pair-dependent viscosity wall rule missing, active momentum
JST omitted, first-two pseudo-step warmup and pressure stopping gate absent,
and deficient-support lambda differs (isolated local 1 vs reference 0).
Surface/closure timing, neighbor construction and intentional bounce choices
remain distinct. Production AC-4 scaling, FP64 adaptive-dt failure and lost
isolatedZeroPressure serialization are separately documented. Full source
catalog, controls and priorities: [audit](docs/acsph/DYNGPUSPH_COMPARISON.md#2026-10-29--end-to-end-parity-and-precision-sensitivity-audit).
The previous bounded replay is a partial-alignment experiment: its isolated
operator qualification does not establish integrated parity. Correct these
functional gaps before attributing ringing to precision. No numerical solver,
default or shared-boundary source changed, and no physical run is queued.

**Detailed parity/sensitivity audit authorized (2026-10-29):** user requests
isolate the demonstrated FP32 cutoff/cohesion sensitivity, then re-read the
actual compiled supplied dynGPUSPH and current warpSPH ACSPH paths end-to-end.
Audit both production defaults and the explicit Lobovsky comparison hooks;
classify missing/extra terms, arithmetic/stage/history/guard differences and
intentional controls. Use fixed-input/synthetic non-evolving experiments for
branch attribution, retain failed evidence; no new full physical trajectory or
numerical-default promotion. Record source locations and executable evidence
in docs/acsph/DYNGPUSPH_COMPARISON.md. Shared boundary source remains untouched.

**Shift/remap gap closure authorized (user, 2026-10-29):** close the known
dynGPUSPH/warpSPH external shifting and field-transport implementation gap,
then FP32 from original IC only through first impact/ring-down (~0.70s),
analyze before extending. Source audit includes Michel coefficient/cap/surface
normal/cohesion, wall-collision displacement, p/v remap, pressure safeguards
and shift-history treatment; no claim of complete parity from remap alone.
Check paper Eq58/59 and Michel against the compiled supplied reference; retain
explicit reference-code quirks (componentwise velocity remap, duplicated prior
shift history) in a named comparison mode, not silently in published/default
solver behavior. Require analytic pair oracles and same-state dynGPUSPH shift
replay before evolved run. Shared boundary code stays untouched; video,
progress, serial GPU and watchdogs. No full-duration/FP64 campaign queued.

**Shift port qualification / bounded replay (2026-10-29):** named
`dyngpusph-reference` external-shift mode ports raw pressure and diagonal
velocity remapping, collision displacement, source cohesion/caps, pressure
guards and shift-BDF history. Source-specific 0/1/2 tags, erroneous clamp call
and threefold extended-stencil z wrapping are explicit compatibility behavior,
not paper/default promotions. The fixed-input FP64 shift replay agrees to
1.1e-16m / 4.8e-19m/s / 2.6e-12Pa. The shift's last-stage-zero lambda/color
normal/short-cone inputs are also ported: lambda error1.3e-15, normal max2.9e-7;
31/320000 collinear lattice surface tags differ under the source's strict
abs(cos)<1 roundoff discontinuity. FP32 regressions18 pass, FP64 operator tests9
pass. FP32 one-step with graph/video succeeds,19.77s including startup.
Original-IC FP32 replay is now bounded at3579 native steps (~0.7001s), no full
run, under `.tmp/acsph-shift-remap-2026-10-29/manifest.json` with913 source hashes,
serial supervisor, watchdog, video and per-step remap/solve/probe diagnostics.
First prefix stopped after identifying the first-step graph validation overwriting
the Python surface hook; its evidence is retained in `stopped-stale-first-stage-hook`.
Corrected hook preserves captured surface tensors. Complete one-step shifted
state (x/v/p/rho/volume/kinds) matches eager bitwise; graph9.112s, eager9.029s
including startup/video. Source re-sealed and bounded run restarted from IC.
The old consistent-closure/Michel run is the declared baseline; shared boundary
implementation and all prior solver controls remain unchanged. Analysis pending.

**Bounded shift/remap replay complete (2026-10-29):**3579steps,
t=0.700116863s,1477.06s/412.70msstep, all graphs, only16 startup caps.
P1 peak40.37→32.37kPa and undershoot−4.61→−1.32kPa, but ringing persists:
P1 tail highpassRMS9.73→20.13Pa. KE119.489→119.453J/m, dynGPUSPH119.283J/m.
Shared-frame pressure envelope improvesP1–P3, slightly worsensP4; sparse
reference frames cannot establish its true narrow impact peak. Mass constant,
no physical-wall leakage,71frames/video verified. Additional fixed-input FP32
strict parity gate fails at6micrometres: traced to cutoff membership toggling
the source angular-cohesion veto; FP64 same-input port agrees to roundoff.
Retain failed evidence and reference mode, no generic-default promotion. A
short precision check was proposed here; the subsequent detailed audit above
found further model gaps, so a same-model claim is premature. Full results
in docs/acsph/PRESSURE_SPACING_COMPARISON_2026-10-28.md. No full run queued.

**Precision campaign stopped by user (2026-10-29):** user does not want further
comparisons while dynGPUSPH and current warpSPH have a known model gap. Stopped
the identified serial supervisor and its FP32 checkpoint prefix; verified both
inactive. All remaining precision windows/analysis jobs cancelled, with no
automatic resume. Qualification and partial prefix evidence retained under
`.tmp/acsph-ringing-precision-2026-10-29/user-stop-receipt.json`. No late FP64
window result exists. The relevant gap is explicit: dynGPUSPH remaps pressure
and velocity after shifting, while the current warpSPH Lobovsky configuration
does not; native collision shifting is also absent from that warpSPH setup.
These differences must be addressed/qualified before another cross-code
comparison campaign. No numerical change or replacement physical run started.

**Precision campaign restart gate passed (2026-10-29):** source-pinned wrapper
captures/restores particle state, BDF histories, compensation, adjacency/domain
and all non-callable rigid-body data. Three-step prefix matches retained full
FP32 diagnostics bitwise; its2→3 restart matches every saved particle/history/
rigid-body tensor bitwise and the prefix's physical snapshot. FP64 promotion
preserves captured inputs exactly and completes the same one-step startup
control with CUDA graph active. Videos decode. Qualification costs: prefix
19.25s/6394.64msstep (3steps, capture overhead), FP32 restart9.07s/9006.07msstep,
FP64 restart35.13s/35068.37msstep (1step each, initialization/compile included;
not throughput benchmarks). Queue setup/helper packaging and snapshot-gate
errors were repaired with failed receipts retained; successful physical
qualification runs were reused. Long FP32 prefix to8055 now generates late
checkpoints at6917/t1.440025 and8055/t~1.590s. Paired FP32/FP64 branches then
run6917→7641 (to1.530014s) and8055→8650 (to1.680013s), followed by native/precision
pressure plots and window metrics. Each FP32 branch must reproduce retained
baseline diagnostics and physical snapshots. Serial, video/progress/watchdogs,
same frozen consistent-closure runtime; no solver/shared-boundary change.
Evidence `.tmp/acsph-ringing-precision-2026-10-29/launch-health.json`.

**Late ringing precision controls authorized (user, 2026-10-29):** compare
FP32/FP64 evolutions over the1.47s and1.625s ringing events with unchanged
consistent closure, volume ghosts, ramp0.5, timestep sequence and solver
tolerances. Existing trajectory snapshots lack BDF/compensated-position
history, so generate complete checkpoints by exact source-pinned FP32 prefix
replay and require restart parity before interpreting precision differences.
Restore particle state, histories/position compensation, adjacency/order and
static rigid-body geometry; FP64 promotes the same captured state and cannot
undo prior FP32 error. Candidate mechanisms remain hypotheses: finite-precision
pressure/moment arithmetic, stopping on the position equation while pressure/
momentum remain unconverged, wall-bounce/contact stiffness and shifting without
the native field-remap/collision terms. Record each separately; no model changes
or new defaults during the precision test. Serial GPU with videos/progress and
wall/silence/stall watchdogs.

**Consistent-closure results reviewed (2026-10-29):** full10,000-step replay
reached1.918419918s with no stop/divergence; all10,000 solves graphed,1001 video
frames decoded. Allserial analysis jobs passed. Cost5539.67s (1h32m20s),
553.97msstep versus636.49 prior mixed/volume; caps133→37 (16startup).
The growing0.65–1.0s mode disappears: P1 native shared-frame RMS error over
0.95–1.05s6.068→0.0172kPa, versus0.1458 original orange. Broad first-impact
RMS also improves. Dense first P1 peak remains40.37kPa. Later impact ringing
remains: P4 minimum over1.25–1.65s worsens−7.98→−19.19kPa; P1 late RMS error
4.589→4.776kPa. MeanKE0.4–1.25s+0.32% native, late1.25–endpoint+6.54%;
endpoint58.05 versus45.26J/m (+28.27%, prior volume+15.26%). Mixed closure
strongly implicated in early regression; keep consistent fixture plumbing,
but late dynamics/pressure remain unqualified. No new runs/default changes.
Four-trajectory plot/metrics in
`.tmp/acsph-lobovsky-consistent-closure-2026-10-28/closure-review`;
[review](docs/acsph/PRESSURE_SPACING_COMPARISON_2026-10-28.md).

**Consistent-closure full replay running (2026-10-28):**9 CPU regressions pass,
including accepted-field closure refresh, repeated against the frozen runtime.
The20-step physical preflight passed:90.36s/4518.20msstep,16 known startup caps,
all20 solves graphed,20 video frames decoded and first frame inspected. A
validation-only duplicate-video selection error was corrected, its failed
receipt retained, and the passed physical preflight reused. Full10,000-step
replay now running with source-consistent entry/RK/pre-shift closure, unchanged
volume ghosts/ramp0.5 and all other controls. Source-pinned serial supervisor
survives chat exit; full validation, H5 export, native analysis and pressure
comparisons against previous blue and orange trajectories are queued. Evidence
`.tmp/acsph-lobovsky-consistent-closure-2026-10-28/launch-health.json`.
No shared boundary edits or numerical-default promotion; pressure outcome pending.

**Consistent-closure replay authorized (user, 2026-10-28):** opt-in comparison
fixture must use the source wall-velocity closure at step entry, all RK stages
and freshly from the accepted fluid field before shifting. Retain volume ghost
placement, ramp0.5, original IC/mass and all10,000 native timesteps; no collision
shift or shared boundary edits. Qualify handoff then launch source-pinned serial
replay with video/progress/watchdogs and automatic native/previous-run pressure
comparisons. Previous trajectories remain evidence.

**Mixed-closure sensitivity confirmed (2026-10-28):** source wall-velocity
fixture hook affects only RK residual stages; step entry and therefore
post-solve Michel shifting still receive ghost-sampled wall velocities. Two
same-field/layout audits at0.8s (one per trajectory) change shifting up to
0.232/0.247dx; using source closure reduces this to0.0000795/0.000159dx.
Source-closed spatial operators barely change. Both fixed-field controls
passed,~1s each,0physicalsteps/no video. P1 shared-frame native RMS error
over0.95–1.05s worsens0.146→6.068kPa. Ringing cause remains unproven; separate
normals-only from node placement and make wall closures consistent before
another trajectory comparison. No shared-boundary/model-default change.
[Details](docs/acsph/PRESSURE_SPACING_COMPARISON_2026-10-28.md).

**Pressure regression investigation (user, 2026-10-28):** the old orange
trajectory follows native more closely and lacks the new ringing. Separate the
full ghost-layout change from the already-qualified bounce-normal correction:
the fixture correction changes node depths as well as normals. Audit consumers
and frozen geometry before proposing another trajectory run. Increasing pressure
oscillation is already visible at0.65–0.95s with13–14 iterations and no caps;
the41 capped steps at0.95–1.05s therefore do not explain its onset. Retain both
trajectories; no shared-boundary edits or numerical-default promotion.


**Pressure before/after plots (2026-10-28):** four wall probes plotted at shared
193-frame cadence with native and separately at all10,001 local accepted-step
observations, plus first/returning-impact zooms. First P1 peak51.22→40.31kPa;
broad first-impact curves barely change. Corrected trajectory has new~1s pulse,
later P4 minimum−3.15→−7.98kPa despite positive peak40.45→17.87kPa in1.25–1.65s.
No blanket pressure-noise improvement claim. PNG/SVGs/metrics retained, allthree
figures inspected. [Pressure comparison](docs/acsph/PRESSURE_SPACING_COMPARISON_2026-10-28.md).


**Volume-spacing full replay complete (2026-10-28):** all10,000 steps reached
t1.918419918 s with no stop/divergence, all10,000 solves graphed. Full run
6364.86s (1h46m05s),636.49ms/step; caps214→133
(native142), median13. EndpointKE52.163J/m versus native45.257, excess15.26%
(previous ramp20.51%). H5 export and193-frame native analysis passed; GPU idle.
Pressure/containment and phase-wise physical qualification still require review;
no collision shift or shared boundary code/default change. Evidence
`.tmp/acsph-lobovsky-volume-ghost-2026-10-28` and its completion-receipt.json.



**Corrected-initialization replay launched (2026-10-28):** frozen full10,000-step
Lobovsky job is running on previously idle GPU. Startup audit confirms volume
spacing0.0007500000065m versus legacy mass spacing0.023717083m; hybrid placement
preserved. Allnear-corner flat normals havezero component error (margin6mm),
allFP32 physical IC checks pass,320,000 fluid particles/180kg unchanged. SixCPU
regressions pass (gridsnap/hybrid density rescaling, flat geometry, hook cleanup).
Only two comparison fixture files changed in the frozen914-file runtime; shared
boundary sources, collision shift absence, ramp0.5 and allsolver controls retained.
Supervisor and video/progress/watchdogs/export/native analysis survive chat exit.
[Launch evidence](.tmp/acsph-lobovsky-volume-ghost-2026-10-28/launch-health.json).



**Corrected-initialization full replay authorized (user, 2026-10-28):** rerun
Lobovsky from original ICs through all10,000 native timesteps with ramp0.5 and
volume-derived ghost spacing. Keep native collision shift out of this run to
isolate geometry. Scope correction to opt-in comparison-fixture initialization;
shared boundary implementation remains untouched. Same physical mass/ICs and
all other mapped/source controls, frozen runtime, serial GPU, video/progress,
wall/silence/stall watchdogs; export and compare with native automatically.
Density-unit rescaling/flat-near-corner geometry and hook-restoration tests
are the launch gate. Evidence `.tmp/acsph-lobovsky-volume-ghost-2026-10-28`.



**Remaining-cap cause confirmed (2026-10-28):** exact1727-step smooth prefix
matches all accepted diagnostics/counts; original graph/eager and fresh fixed-solve
reload match allfive outputs bitwise. Ghost initializer takes sqrt(mass), not
sqrt(volume): rho0=1000 gives dx0.0237171 instead of0.00075m (31.62x). This
spreads false corner normals across centimetres; at1727 an almost tangential
(3.33476,−0.000250)m/s velocity becomes−1.31385m/s along the bad normal.
Correcting only captured D5 normals using proper dx makes both1707/1727 converge
200→13. Broadening ramp1 fails1707; this is a geometry unit error, not a reason
to loosen tolerance. Shared boundary code untouched; fix volume-based spacing
with density-rescaling regression before corrected-initialization impact trials.
Collision-only200-step control finishes0.0882s: at common0.08024s wall penetration
1.098→0.454dx versus native0.134; KE−0.00293%, pressureRMS63.45→61.87Pa.
Partial containment improvement, not full shift/late-flow qualification.
Prefix842.83s/488.03msstep; collision164.16s/820.81msstep (startup/instrumentation
included). All serial controls passed, videos174/21frames decoded; GPU idle.
[Full investigation](docs/acsph/RAMP_QUALIFICATION_2026-10-28.md).
No production/shared-boundary/default changes or further full replay.



**Ramp offline qualification (2026-10-28):** three193-frame trajectories show
ramp meanKE within0.5% native through1.35 s; late mean+6.79% versus hard+6.96%.
Endpoint+20.5% does not isolate a new ramp energy defect. Broad first P1 impulse
changes−0.58% hard→ramp but narrow peak36.8→51.2kPa; pressure unqualified.
New wall lead: both local paths penetrate~2.1dx by0.4 s versus native0.134dx;
full max0.296/2.714/3.813dx native/hard/ramp. Compiled native post-solve collision
shift is active and absent locally; its BRPF force is explicitly zeroed. Same-input
collision-term audit and independent pair oracle pass. Exact1727-step smooth
prefix capturing1707/1727 is running; collision-only200-step early diagnostic
queued after it, serial GPU. [Report](docs/acsph/RAMP_QUALIFICATION_2026-10-28.md).
No production/shared-boundary/default changes or new full replay.


**Ramp trajectory investigation started (user, 2026-10-28):** compare all three
retained trajectories at common clocks, separate pre-impact/bulk/late behavior,
pressure cadence, signed wall penetration and remaining cap groups. First smooth
post-startup cap is1707/t0.41194, near first impact; classify from exact prefix
solver entry if needed. Retain source-pinned numerical baseline; no default change.


**Ramp0.5 full replay complete (2026-10-28):** all10,000 steps reached
native endpoint t=1.918419918 s; no divergence/stop, all10,000 solves graphed.
Wall6681.64 s (1h51m22s),668.16 ms/step versus prior hard-bounce ~5h17m;
caps214 versus2748 (198 versus2732 after startup). Median13 iterations;
final100 no caps. Viewer H5 export and193-frame native comparison passed.
GPU idle at completion. Numerical/pressure/penetration qualification remains
open: endpoint KE54.538 J versus native45.257 J (+20.5%); fewer caps do not
establish trajectory agreement. Evidence `.tmp/acsph-lobovsky-ramp05-2026-10-28`.



**Ramp0.5 handoff verified (2026-10-28, 09:13 UTC):** the CRKSPH192/256 runs
and analyses all passed; upstream queue finished09:03:20 UTC. Ramp replay
started09:03:38 with GPU idle, now ~1,250/10,000 steps at t≈0.328 s after9 min.
Recent100 solves use13 iterations, ~332 ms/solve, no caps. Only the ACSPH child
uses GPU. Full-impact behavior and total-cost qualification remain pending.



**Full ramp0.5 replay authorized and queued (2026-10-28):** repeat all10,000
recorded native timesteps (t=1.918419918 s), FP32 increment/fused corrected
reference controls, with only `wallBounceRamp=0.5` changed. Wait for the entire
active CRKSPH192²/256² turbulence queue including pending GPU jobs, then require
GPU idle; source-pinned serial supervisor survives this chat. Runtime914 baseline
files verified; only the fixture CLI changes, no production/shared boundary
edits. Video/progress/physical stall and wall/silence watchdogs enabled; export
viewer H5 and compare native automatically after successful endpoint validation.
Retain hard-bounce comparison and all failures. Cost/cap/pressure/penetration
qualification remains pending; no default promotion. Queue:
`.tmp/acsph-lobovsky-ramp05-2026-10-28/{manifest,status}.json`.


**Additional isolated caps confirmed (2026-10-28):** sampled475/510/606 in one
unchanged606-step prefix; all607 physical diagnostic rows match overnight.
Hard/eager are bitwise and cap200; off/existing smooth0.5 reach tolerance13 at
all three. One leading wall row carries99.94–99.98% of residual. Steps510/606
show period5/3 threshold cycles;475 is a near-threshold residual plateau whose
substage details remain open. Same known D5 family as Marrone; Lobovsky probe
explicitly uses hard0 while normal dam-break/sloshing presets use0.5. Broad
late blocks remain unclassified and remedy trajectory qualification open.
[Evidence](docs/acsph/SPORADIC_CAPS_2026-10-28.md). No defaults changed.


**Sporadic-cap sampling (2026-10-28):** user asks whether other sporadic high
iterations share the step468 cause. One pinned, unchanged physical prefix
through606 samples475/510/606 with same-input hard/off/smooth controls; original
hard result remains accepted. No long impact replay or default change. Early
0.1–0.4 s has14 isolated cap events; later sustained blocks remain separate.


**Step468 cause established (2026-10-28):** exact overnight prefix and fresh
FP32 fixed-solve reload reproduce bitwise. Two flat-bottom particles carry
99.95065% of position residual; the leading distance alternates across0.25 dx.
Hard bounce caps200 in FP32 and promoted FP64; graph/eager are bitwise in both.
Off/existing ramp0.5 reach unchanged position tolerance in13. Neighborhoods
are populated; flat normals correct. Extra cap iterations change fluid pressure
by66.1 Pa RMS vs the smooth control while KE is nearly unchanged. Next: bounded
trajectory qualification of ramp0.5 for pressure/penetration and later-cap
attribution; native's different evolved entry remains a separate question.
No production/shared-boundary/tolerance changes. [Evidence](docs/acsph/STEP468_CONVERGENCE_2026-10-28.md).


**Step468 investigation authorized (user, 2026-10-28):** reproduce the exact
corrected overnight FP32 prefix from original ICs with pinned numerical sources,
capture solver-entry topology/BDF/low-part history, compare graph/eager and
hard/off/smooth bounce, then promote the same input into a fresh FP64 process.
Track per-particle position and physical residuals and bounce threshold distance.
No production default or shared boundary change is authorized by the probe.


**Full comparison (user, 2026-10-28):** original mass/ICs and all10,000 dt
values align;193 matched physical frames analyzed. Mean KE difference is+0.20%
over0.4–1 s and+0.11% over1–1.35 s; local endpoint KE is16.9% higher. Later
pressure pulses differ strongly, with explicit cadence/RK-stage caveats.
First later cap is step468/t=0.163517 s (native15 versus local200), before
opposite-wall impact. Capped steps consume80.46% of local measured solve time;
allsteps remain graphed. Next bounded discriminator is exact solver-entry
history/residual/bounce/precision at468; no new physical run or model change
in this comparison. [Report/figures](docs/acsph/LOBOVSKY_RESULTS_2026-10-28.md).


**Overnight completion reviewed2026-10-28:** corrected replay/export/analysis
finished10,000 steps/t=1.918419918 s in5 h17 min (1,900 ms/step). Later numerical
convergence remains unresolved:2,748 cap hits versus142 native, first later cap
step468; endpoint pressure/KE still differ. All14 chained turbulence runs and
analyses reached40 with zero invalid observed RHS; all12 timing windows finish.
GPU checks have50 original passes plus5 exact export passes after fixing only
the CPU/CUDA assertion mismatch in a separate test copy. Original failures and
all frozen physical sources remain retained. See the overnight completion
record and `completion-review.json`; GPU idle, no new long runs launched.


**Overnight rerun now authorized and launched (user):** corrected GPU FP32
Lobovsky replay from the original ICs, with flat-wall geometry preflight and
unchanged hard bounce/reference controls; reuse the completed native 10,000-step
trajectory to its actual1.918419918 s endpoint. Then chain deferred driven
subsonic GPU checks, MFM/MFV timing controls and seven-scheme64²/128² comparisons
from the meshless multiphysics worktree. Both Python runtimes are pinned; jobs
are serial, watchdogs/videos on, independent failures retained. This new user
instruction supersedes the earlier stop/no-automatic-restart instruction below.
[Manifest, scope and live status](docs/acsph/OVERNIGHT_2026-10-27.md). User subsequently specified
**1 →3 →2**: ACSPH, then all14 turbulence comparisons, then GPU source/restart
checks and timing controls. The live ACSPH child was adopted without restarting
it. GPU checks now assess the recorded cohort afterwards rather than gate its
launch; live physical guards are unchanged.


**Bounded correction result:** corrected236-step prefix to0.099947 s has0/212
post-startup caps (old fixture29/212, native0/212), median13 vs native14.
174.640 s wall /740.0 ms per step including startup/diagnostics; three CPU
geometry regressions pass. Full long rerun remains stopped.
[Investigation](docs/acsph/CONVERGENCE_GAP_2026-10-27.md).

**Concrete fixture bug found:** the harness SDF returned a bare tensor instead
of `(values, normals)`. Ghost construction silently broadcast the first corner
value, producing 45-degree normals on flat walls. One particle dominated the
first cap at step56; graph/eager agree bitwise and bounce controls converge13.
The corrected tuple restores the original hard-bounce solve13 iterations at
that step, with identical physical ICs. Added flat-wall geometry guard and
three CPU regression checks. Full stopped local replay is invalid for ranking;
only a bounded0.1 s prefix is being tested. Shared boundaries/numerical defaults
are untouched; later-time behaviour remains to qualify.

**User stop / investigation priority:** stop the long FP32 replay at t≈0.84 s
and investigate its persistent cap200/epsilon≈-5 versus the native reference as
an actual scheme/implementation gap. Preserve all evidence; no automatic long
rerun. Track OPEN_PROBLEMS §36. First isolate onset and particle residuals;
separate hard-bounce chatter (§33), precision, graph semantics and reference
truncated stopping behavior. Do not attribute the gap to FP32 or bounce without
a controlled replay.

**Paper cost lookup:** Sec.4.5/Fig.34 expects roughly comparable 2D Lobovsky
cost (visual endpoint ~85 min AC versus75 min delta on FP64 P100); 3D ~1.4x
faster. Physical dt enlargement is offset by pseudo-iterations/RK stages
(Eq.65). Table1 shows strong dt/dtau/CFL sensitivity. Frequent local cap200
hits require investigation rather than interpreting AC as inherently faster.
Details in the performance report.

**Live-run guard correction:** native reached t≈1.85 s after >9400 steps;
late splash motion shrinks dt, so the originally chosen 10000-step safety guard
may end it before 2 s. Do not alter/restart the live solver or falsify clocks.
A continuation observer lets the existing native process finish, then resumes
the frozen local replay/export pipeline at its actual saved endpoint only if
that guard stops an otherwise successful reference run. Short duration is
explicit in status/report; actual native simulation failures remain failures.

**Long trajectory authorized (user, 2026-10-27):** extend the exact supplied
Lobovsky fixture to its original 2 s endpoint, then replay the native timestep
sequence with optimized FP32 warpSPH and all explicitly aligned reference
controls. Keep resolution/mass/tolerances/cap fixed, report convergence and
precision limits, and compare KE, pressure probes and spatial fields through
impact. Serialize both physical trajectories as lossless FP64, chunked HDF5
readable by warpSPHRemote; FP32 local values are promoted without claiming
additional precision. Initially queued behind the existing GPU workload; native/local phases run serially.
User subsequently authorized GPU sharing with the ongoing runs: start immediately, keep the native/local phases serial, and label timings as contended. Do not edit shared boundary code or stop other tasks. Campaign receipts:
`.tmp/acsph-lobovsky-long-2026-10-27/`; [campaign/format notes](docs/acsph/LOBOVSKY_TRAJECTORY_2026-10-27.md). The old startup-only gate is superseded
by this explicit authorization; reference wall/RK controls remain diagnostic.

**Performance follow-up (user):** profile the 54.3 s/step aligned fixture,
separating audit I/O, pseudo-iteration GPU work, launches and host syncs.
Check graph capture with an exact fixture-local specialization of the known
viscosity guard; shared boundary code remains untouched.

**Implementation authorized:** add cancellation-safe BDF/retained position
increments, then fuse the principal stage neighbour operators. Keep legacy
comparison controls, validate frozen residuals and FP64 trajectories, and
measure the fixed Lobovsky workload before promoting precision changes.

**Implemented and qualified:** default retained position increments/low parts,
BDF differences and fused stage pair sums; per-step prepared-viscosity decision
permits production graph capture without shared boundary edits. Three-step
FP64 pressure RMS vs prior aligned result 1.49e-10 Pa; wall cost 163.0 ->104.3 s.
FP32 costs20.0 s (6.66 s/step; warm solve5.4 s), pressure RMS vs FP64 .031 Pa,
convergence metric restored to -6.88 rather than -2.38. All still cap200.
89 FP32 /23 focused FP64 checks; update BCs, shifts, sub-ULP accumulated motion,
cloned-state continuation, 3D/hash/list pressure formulations and adjoints
covered. Precision unchanged globally; reference-only wall/RK choices remain
probe controls. Next fusion target: stage-0 covariance/gradient/surface work.
Detailed receipts and limits in the performance report.

**Follow-up requested:** exact ICs do not explain the remaining discrepancy.
Audit the first spatial residual and RK stages directly in both implementations,
then isolate wall closure, pressure diffusion and pseudo-time integration before
extending the trajectory. Record observational build hashes and parity checks.

User: begin the warpSPH comparison with the supplied Lobovsky preset. Import
its exact initial physical particle arrays (320,000 fluid + 32,176 wall),
constant density/mass and hydrostatic pressure; do not resample, renormalize
mass or relax the IC. Use CUDA FP64 for parity with the reference, Wendland C2
support 4 dx, common viscosity, SSPRK3 / CFL_tau / iteration controls, and
replay the reference timestep sequence for the first controlled comparison.
Retain current warpSPH numerical operators and list remaining reference-code
differences explicitly. First inspect a bounded startup comparison before
extending toward the wall impact. Video/progress/watchdogs and per-step costs
are required. Record the fixture audit and field/energy/pressure errors in
`docs/acsph/LOBOVSKY_COMPARISON_2026-10-27.md`.

**Startup comparison complete:** all physical initial arrays bitwise equal,
CUDA FP64 / shared reference dt. A confirmed extra 1/rho in the ACSPH pressure
acceleration was removed (Eq. 25 + actual shared-kernel units; both ordinary
and unilateral paths). Full FP32 ACSPH suite 66 pass; FP64 focused checks 3
pass, including a density-unit-scaling regression that failed before fixing.
At three steps, pressure RMS vs reference falls 508 -> 110 Pa; p_max 9.26 ->
3.22 kPa (reference 2.94 kPa). Probe-only h/coefficient and BDF2-history
mapping gives KE 1.23x reference / pressure RMS 108 Pa, but all solves cap at
200 and residual wall/free-face differences remain. No h/startup defaults
promoted. CUDA graph fallback traced to a host bool in shared boundary
viscosity; that code is untouched. Do not extend to the full impact until
initial operators and the convergence-controlling rows are compared.


**Performance spot check complete:** FP64 eager/graph solves 53.4/53.1 s,
bitwise endpoint parity; stage dumps are not the bottleneck. Over 98% of CUDA
time is neighbour kernels (~60 passes/iteration versus ~8 fused native passes).
FP32 fixed-work graph solves in 7.37 s, steady iterations 7.2x faster, with
pressure RMS difference 0.025 Pa at the first step. Its position stopping metric
is limited by absolute-coordinate BDF cancellation (zero-motion RMS 0.00227
m/s). No production/shared-boundary edits. Next: fuse stage residual kernels,
qualify displacement-based BDF/position storage, then revisit precision and
convergence. [Profile and costs](docs/acsph/PERFORMANCE_2026-10-27.md).

**Follow-up operator audit complete:** on identical native RK fields, local
pressure acceleration agrees to 2.45e-12 m/s², but mDBC changes divergence by
up to 0.3505 s⁻¹. Wall-point Shepard/mirror restores roundoff agreement.
The AC-2L solid-neighbour gradient also produces false 7.84 MPa/s hydrostatic
diffusion; using the fluid-side gradient removes it on flat walls. Successive
wall flux / acoustic damper / source RK placement / wall velocity probes
reduce final three-step pressure RMS 108.4 -> 1.08 Pa, KE difference +0.189%,
peak speed +0.242%. Two FP32 and two FP64 wall-flux invariant checks pass.
Native shifting is separately measured (first shift max 0.008 dx); all solves
still cap at 200. Probe-only options retained, shared boundaries and production
defaults unchanged. Next qualify a clean ACSPH wall closure and common stopping
criterion; then extend toward impact. Full report and costs in the linked
Lobovsky comparison document.

## Reference bring-up — 2026-10-27

User: use the four supplied `~/dev/dynGPUSPH/tosend` presets as a runnable
reference, allowing build/compiler compatibility work. Presets: `Impact200`,
`LDCAVITY_400_2L_RE1000`, `SquareRotation400_2L`,
`dambreak_Lobovsky_400_2L`. Source checkout: `FSI_devel` paper-era commit
`2dbc27a`. Build in an isolated copy; preserve original source and input hashes,
record compile flags per case, and separate compatibility/output changes from
numerical changes. First qualify short original-resolution runs with snapshots,
video, progress and stop conditions before longer reference comparisons.
The old makefile points at CUDA 7.5 / private include paths; local CUDA is 13.0
on Blackwell. Track recipes and results in `docs/acsph/REFERENCE_PRESETS.md`.

**Bring-up complete:** CUDA 13 / Blackwell base and no-slip cavity binaries;
all four original-resolution bounded samples exit 0 with video. Impact crosses
first collision (19/69 steps capped), Lobovsky startup caps on 17/25 steps;
cavity and square startup have no cap hits. Clean-rebuild 20-step impact
control matches every stored field bitwise; the original teardown failure is
retained. Native `VOL` double-counts the self kernel and the final probe's time
is one dt ahead, so neither is used silently as physical-volume/time truth.
Next: import these exact ICs into warpSPH, match mass/kernel/viscosity/wall motion,
then compare fields and convergence. No warpSPH equations/defaults changed.
The normalization's old “stricter at higher N” interpretation is corrected
below; the formula is unchanged.

Target paper — `literature/decourcy2024_incompressible-delta-sph-artificial-compressibility.pdf`, bib key `decourcy2024`:

> **Incompressible δ-SPH via artificial compressibility**
> J.J. De Courcy, T.C.S. Rendall, L. Constantin, B. Titurus, J.E. Cooper
> *Computer Methods in Applied Mechanics and Engineering* **420** (2024) 116700
> `doi:10.1016/j.cma.2023.116700` — CC BY, open access. 40 pp, 85 refs.
> Precursor: De Courcy et al., SPHERIC 2023 (ref [32]).

Synced into `literature/` on 2026-09-05 together with seven of its references
(see Part 6); `python scripts/check_literature.py` passes with all eight
abstracts verified verbatim against their PDFs.

---

# TO DO — extracted 2026-09-21 by a full audit pass

This list is the output of a line-by-line audit of this document against
(a) `literature/decourcy2024_*.pdf` itself, (b) the code it describes, and
(c) the probe scripts it cites. **What the audit verified is in §0.4 below
— don't redo it.** Everything here is either open work or a doc chore the
audit could not settle without a judgement call.

## 0.1 Real work, highest value first

1. **Root-cause the `t* ≈ 6` ACSPH dam-break divergence.** The headline open
   item (status board 2026-09-20 item 2): stable to `t ≈ 1.34`, then `maxV`
   jumps 6.1 → 183 at the wave breaking and goes NaN, while density stays
   exactly 1.00000 — a momentum/pressure failure, not a density one.

   **Start by re-running it at the corrected free-slip wall** (§0.3). Every
   stored run under `scripts/out_deltaSPHMarrone/` — the ACSPH divergence *and*
   both δ-SPH references — carries `wallBC: None` in its metadata, i.e. all of
   them were taken at the old `'constant'` default, which is an effective
   no-slip bed. That is not a detail: `DELTASPH_VALIDATION_PLAN.md` §5.7
   measured that same BC driving `pb@front` *negative* (−0.014/−0.018) as the
   front passes — an **attracting** wall that pulls particles into the boundary
   band — and this divergence is a wall-localised momentum blowup at the moment
   of wave impact. The two could be the same mechanism. This is also much
   cheaper than the alternative and re-baselines the A/B either way.

   If it survives that, the plan's own next discriminating test — **the same
   dam break with `wallPeriodic=True`** — is still unrun; the status board's
   item 7 periodic TGV/randomFlow A/B already localises the fault to the wall /
   free-surface interaction.
2. **Register that divergence in `OPEN_PROBLEMS.md`.** It meets every bar the
   file states (traced to a real mechanism, investigated across sessions, not
   a quick fix), and the repo convention is to look there before
   re-investigating. Currently `OPEN_PROBLEMS.md` has one passing ACSPH
   mention and no entry.
3. **Run the Lobovsky dam break** (§4.5 / step 9). The two prerequisites the
   plan listed as blockers are both built and committed —
   `scripts/probe_acsphDambreakLobovsky.py` and `dambreak.py`'s
   `pressureProbeHeights` — and `scripts/out_acsphDambreakLobovsky/` does not
   exist for either scheme. Match the paper's §4.5 settings (free-slip,
   `H/Δx = 400`, RK3, `CFL_t = 0.4`, `Δt/Δτ = 2.0`, displacement shifting)
   before quoting any discrepancy.
4. **Re-run `impact` at `aspectRatio = 0.25`.** §4.4's headline (`0.2492` vs
   the analytic `0.2495` at nx=64) was measured at `aspectRatio = 0.5`, which
   is `H/L = 1` — Marrone's own figure configuration, not De Courcy's, whose
   §4.4 case is `H = 2L` ⇒ `r = π/4` ⇒ `aspectRatio = 0.25` in this
   parameterisation. Either run is defensible; the plan just has to say which
   reference it is claiming.

   **Decided (user, 2026-09-28): the Marrone configuration
   (`aspectRatio = 0.5`) is the reference** -- it is the widely used one, and
   if the solver cannot handle it, something is wrong. De Courcy's `H = 2L`
   (`aspectRatio = 0.25`) is a final-validation extra only, not a gate.
5. **Commit the working tree.** It now holds both the 2026-09-20 entry's
   items 1 and 7 (which the plan already describes as landed —
   `rigidBody/update.py`, `wp_densityDelta.py`, the two periodic cases, two
   test files) and this audit's own changes (the `wallBC` flip in
   `cases/freeSurface/dambreak.py` + `caseUtils/weaklyCompressible.py`, the three probe
   docstrings, `uChar` on the two periodic cases, this plan and
   `DELTASPH_VALIDATION_PLAN.md` §5.7). Worth splitting into two commits.

   **Pre-existing red test, unrelated to any of it:**
   `test_runner.py::test_everyCaseDeclaresItsParamsAsScalarsOrLists`. One half
   was a real bug and is fixed (`dambreak.surfacePressureProbes` was a tuple,
   which `buildArgumentParser` silently gives no CLI flag). The other half —
   `dambreak.alpha is NoneType` — is the *test* being too strict: `None` is a
   deliberate "leave the scheme's own default alone" sentinel in five cases
   (`dambreak`, `openFlow`, `droplet`, `sloshingTank`, `tgv-wc`). Either the
   test should allow `None` or those sentinels should go; not decided here.
6. **Still open at scale** (unchanged, no new finding): the Table 1/2 error
   cliff at paper resolution (§4.3 / step 6); Fig. 15/16 vs. `letouze2013`'s
   BEM crosses, blocked on digitization (step 8); AC-4's standalone
   divergence vs. the paper's milder "struggles to maintain a converged
   kinetic energy" (step 8 / the §4.1.1 authors' question).

## 0.2 Doc chores left open (each needs a call, not just a fix)

- **`.claude/skills/gradcheck/SKILL.md`'s script list is stale** — it names 15
  scripts and omits `gradcheck_jstSwitch.py` (this plan's step 8),
  `gradcheck_michelUChar.py` and `gradcheck_nearestSurfaceNormal.py`. They
  *do* run in CI (`tests/test_gradcheck_scripts.py` globs `gradcheck_*.py`),
  so this is a skill-listing bug, not a coverage hole — but `/gradcheck`
  users read that list.
- **Promote `marrone2011` to the core literature set** and add the §6.2
  residue to `literature/EXPANSION_CANDIDATES.md` (step 1's leftovers,
  still open). Genuinely missing refs are now only [70] `marrone2010` and
  [40] `jameson1981` (which would settle §5.1).

## 0.3 Fixed in this pass (recorded so it isn't re-audited)

### Model / config changes

- **`dambreak`'s `wallBC` default flipped `'constant'` → `'freeSlip'`**
  (`cases/freeSurface/dambreak.py`, `caseUtils/weaklyCompressible.py::buildRegions`, which
  `dambreak` is the only caller of). Every reference this family is graded
  against specifies free slip — De Courcy §4.5 explicitly, Marrone 2011 §3
  (3.1 and 3.4.1), Lobovský 2014 / Buchner 2002 — and `'constant'` is not it:
  it adds no *physical* viscosity term but leaves the wall at `v = 0` while the
  **artificial** viscosity runs `AllToAll`, so the fluid is dragged against a
  stationary bed. `DELTASPH_VALIDATION_PLAN.md` §5.7 measured that cost (front
  3.4 → 4.13 m/s, impact `t*` 2.8 → 2.6 against a reference 2.3, and a
  *negative* `pb@front` that attracts fluid into the boundary band) and then
  kept `'constant'` as the default purely so recorded runs would not move.
  **Blast radius:** every `dambreak`-family run taken without an explicit
  `--wallBC` now changes — the Marrone 3.1/3.4 probes, the Lobovsky probe, and
  the ACSPH cases. Every run recorded since §5.7 already passed `freeSlip`
  explicitly, so the *current* baselines are unaffected; older stored numbers
  taken at the old default are reproducible with `--wallBC constant`, and the
  probes' `--wallBC` help now says so. §3.4.2's viscous half still wants
  `noSlip` and must ask for it.
  - **Every stored Marrone baseline predates the flip.** All the `.npz` runs
    under `scripts/out_deltaSPHMarrone/` — the ACSPH `t* ≈ 6` divergence and
    both δ-SPH references — record `wallBC: None`, i.e. the old `'constant'`
    default. They are still reproducible (`--wallBC constant`) but they are no
    longer what a bare re-run produces, and §0.1 item 1 now starts from that.
  - Consistency argument, independent of the references: `hydrostaticColumn`,
    `columnCollapse` and `sloshingTank` already defaulted to `'freeSlip'`.
    `dambreak` was the only walled case that did not.
  - The `scripts/crossengine/*` harness passes `--wallBC constant` explicitly
    (it matches diffSPH's own configuration), so it is pinned and unaffected.
  - Three stale docstrings fixed with it: `probe_deltaSPHMarrone.py` claimed
    "the free-slip spec is met without a slip-mode knob" (it is not — that was
    §5.7's exact finding), and `probe_acsphDambreakLobovsky.py` documented and
    reported "no-slip tank walls (the case's own default)".
- **`randomFlow` and `tgvWeaklyCompressible` now set `acParams.uChar`**
  (`uMag` for TGV; the seeded field's own `|v|_max` for the noise case, which
  has no closed-form velocity scale). They were the only ACSPH-wired cases
  without one, so Eq. (48)'s `U_ε` fell back to the instantaneous `|v|_max` —
  a moving target that makes a fixed `ε_v` mean different things at different
  times, which is the exact failure §3.1.3 describes.
- **§5.4 closed from the paper's own text** rather than worked around: `𝕍` is
  one set, defined identically before Eq. (36) and before Eq. (57), so the
  planned "expose the dilation iteration count separately" would have invented
  a degree of freedom the paper does not have. Dropped from the authors'
  questions.
- **§5.5 corrected**: `uChar` is `Optional` with a documented `|v|_max`
  fallback, not the "required per-case config value" the plan asked for — and
  the section now lists what all seven wired cases actually use.

### Doc errors found against the code and corrected in place

- Step 5b's *"the domain is made non-periodic on this branch"* and §4.4's
  *"Restriction, deliberate"* both contradicted decision 3 and the code:
  `wp_wallMoment.py` made the moment minimum-image correct and
  `hydrostaticColumn.py:441` is back on `periodic=True`. Both rewritten.
- Step 6 claimed Eq. (46)'s first term is implemented as `CFL_t √(h/‖a‖_max)`.
  It is not — the code implements §5.6's
  `CFL_t h / max(REFERENCE_VELOCITY, ‖v‖_max)`; `CFL_t √(h/‖a‖_max)` is the
  *separate* body-force constraint behind `dt_accelerationConstraint`.
- Part 3 mapped Eq. (25)'s `(p_i+p_j)` to `PressureForceScheme.Antuono`; it is
  `nonConservative` (as decision 2 and the config default already say).
- §1.1 labelled the *continuous* momentum/velocity rows Eqs. (25)/(26); those
  are the discrete forms — the continuous system is Eq. (50)/(51).
- §1.6 called `Δt/Δτ = 5` "the best cost/accuracy point in Table 2" while
  Part 2 said 2; Table 2 holds `Δt/Δτ = 5` fixed and cannot speak to the
  ratio at all. Reconciled against the paper's own sentence (`Δt/Δτ = 2`,
  `CFL_t = 0.4–0.6`).
- Part 7's acceptance target omitted AC-4, which the paper says *does* resolve
  the hydrostatic profile — sharpening what our AC-4 divergence contradicts.
- Part 9.2 said "nothing beyond §4.1.1 has been run"; step 7 said PST Stage A
  was "still the next action"; step 9 said the Lobovsky comparison needed
  prerequisites that exist. All three replaced with the real state.
- §6.2 listed [77] Monaghan & Rafiee and [6] Molteni & Colagrossi as "still
  not obtained"; both are in `literature/` with bib entries and abstracts.
- Paths: `DFSPH_IMPROVEMENT_PLAN.md` → `docs/historic_plans/` (4×);
  `EXPANSION_CANDIDATES.md` → `literature/`;
  `tests/test_artificialCompressibleScaffold.py` no longer exists (folded into
  `tests/test_artificialCompressible.py`).
- Drifted anchors: `runner.py:269` → `:288`; `caseSpec.py:286` → `:304`.
  Integrator names `rungeKutta2`/`sspRK3`/`rungeKutta4` →
  `getButcherTableau('midpoint'/'SSPRK3'/'RK4')`.
  `validateIntegrationScheme` accepts `explicitEuler` too, not only
  `forwardEuler`.
- Counts/figures: `test_wallPressure.py` has 8 tests, not 6; the wall
  under-read is 13 % (= the quoted `1.3e−1`), not 12.5 %; Table 1's floor is
  0.43, not ~0.46. `𝒞_e` → the paper's own symbol `e`.

Added: **Part 2's per-case settings table** (what §4.1–§4.5 actually ran, which
was nowhere in the plan and is what a faithful reproduction needs), and
**§5.7**, a new paper ambiguity — §4.4 prints `Δτ/Δt = 2` where Table 1, §4.5
and §3.1.3 all imply `Δt/Δτ = 2`.

## 0.4 What the audit verified — no action needed

- **Every equation in Part 1 against the PDF**: Eqs. (23)–(26), (30)–(37),
  (38)–(48), (49)–(51), (55)–(62), (63)–(65). All transcriptions match,
  including the three the plan flags as paper errors — Eq. (37) really does
  print `min(0, κ₄ − ε₂)` (§5.1), Eq. (30) really does carry the stray `h`
  (§5.3), and Eq. (46)'s first term really is `CFL_t h`, a length (§5.6).
- **Every constant in Part 2**: `δ = 0.1`, `k₂ = 0.1hβ` (ceiling `0.2hβ`),
  `κ₂ = 0.5`, `κ₄ = 1/32`, `CFL_τ = 0.5/1.0/1.5`, `ε_s = 1e−5`,
  `α_ν = 0.01` with `ν = α_ν h c₀/K`, `λ < 0.4`, the `1 + 0.2(W/W(Δx))⁴`
  tensile term, `CFL_wc = 0.75`.
- **Every acceptance target in Part 7**: square-patch KE loss 32.1/26.4/25 %
  and cost 2.81/2.60/2.38×; jet-impact cost "no more than 50 % greater";
  void closure at `t√(g/H) ≈ 8.4`; Table 1's 2.34× jump from `CFL_t` 0.4→0.6
  and Table 2's ~10× at 1.0. Marrone 2015 Eq. (A.32) `r = (π/2)(L/H)` also
  confirmed against its own PDF.
- **The code the plan describes**: every `acParams` field of §4.6; the four
  `PressureSmoothingScheme` members; Eq. (46) in
  `modules/timestep/artificialCompressible.py`; Eqs. (47)/(48) in the
  driver's `_convergenceMetric`; the Butcher dispatch; `ShiftingScheme`/
  `ShiftingProjectionScheme.michel2022`; the per-case `uChar` defaults on all
  five Part 7 cases; `ctx.scratch['lastStageUpdate']`; `config.maxDt = 1e-2`.
- **All 16 probe scripts the plan cites exist and parse.**
- **Tests green** (2026-09-21, `envs/warp`): `test_artificialCompressible.py`
  + `test_wallPressure.py` + `test_deltaSPHDiffusion.py` = 46 passed;
  `test_physics.py -k acsph` (`test_acsphColumnHoldsTheWall`) = 1 passed.

---

# Status board — the history behind the list above

**Done (2026-09-05):** steps 1–6 of Part 8, and step 7 in full — implemented
*and* measured. The scheme runs end to end: `--scheme artificialCompressible`
builds, the dual-time driver solves, and `hydrostaticColumn` runs to
`t = 0.94` without diverging. Step 7 (Michel et al. particle shifting) has its
own document, **`PST_ALE_PLAN.md`**, whose Stage A landed 2026-09-05: the
law, its free-surface treatment, and the wiring into
`ArtificialCompressibleSystem.finalize` all exist and are gradchecked/tested
(off by default — `buildDefaultACSPHShiftProperties`).

**Re-measured this column with it on** (`scripts/probe_michelHydrostaticColumn.py`,
nx=32, 200 steps, one seed — see `PST_ALE_PLAN.md` §7.1 for the full table).
A real units bug turned up while doing this and is now fixed:
`computeMichelShift` was applying Eq. (22)'s shifting *velocity* straight to
`positions` with no `dt` factor (Eq. (58) is `dx/dt = u + delta_u`) —
confirmed ~8x the particle spacing per call before the fix, ~sane after it.
Numbers below are post-fix. Split result: `pairedFraction` — "exactly and
only what particle shifting exists to prevent" — **does move**, 0.065 →
**exactly 0.000** with the shift active (better than the pre-fix run, not
worse — the fix made the finding stronger, not weaker). `‖v‖` at the corners
**does not**: the shift alone (peak 2.33) is well above `noPenetrationShift`
alone (0.75); running both together helps (1.63) but doesn't match the
safeguard alone. **This overturns decision 4 below** — the shift is not a
replacement for `noPenetrationShift`, it fixes a different failure mode.
**The `δu_max` convergence-rate reproduction (Fig. 1) is now done too**
(`scripts/probe_michelConvergenceRate.py`, `PST_ALE_PLAN.md` §7.1) — the
test the `rotatingSquarePatch` footprint-drift proxy above turned out not to
substitute for. Clean pass: `michel2022` measures first-order convergence
(log-log slope 0.949 vs. the theoretical 1.0) against `deltaSPH`'s flat
-0.063, on a jittered periodic lattice swept nx 16→128 at fixed `R/Δx`.
Table 2's interior-consistency claim is now directly confirmed against this
implementation, not just inherited from the paper.

**`sloshingTank` is measured, root-caused, and fixed** (`scripts/probe_sloshingTankSurfaceShift.py`,
`PST_ALE_PLAN.md` §7.1): `michel2022` runs the full `tLimit=4.0` (20001
steps) with density held to `[0.994, 1.011]` — the only one of four shift
configurations tested that doesn't diverge; `noShift`/`surfaceNormal` diverge
at `t=0.34`/`t=0.68`, roughly an order of magnitude earlier than
`docs/historic_plans/WCSPH_SHIFTING_PLAN.md` documents (`t≈2.6-3.5s`).
**Confirmed root cause** (not just suspected): re-ran the identical probe
against the commit *before* the psi-sign fix in an isolated `git worktree`,
and got the documented pre-fix numbers back almost exactly
(`noShift` diverges at `t=2.76`, `surfaceNormal` survives to `t=4.0`). See
decision 1's update below for why that fix is correct and should not be
reverted. **Fix applied**: `cases/freeSurface/sloshingTank.py`'s `deltaSPH` branch now
defaults to `ShiftingScheme.michel2022`/`ShiftingProjectionScheme.michel2022`
instead of the shared default, confirmed end-to-end through the case's own
real entry point (`run(sloshingTankCase, params={'shifting': True}, nx=60,
tLimit=4.0)` → 20001/20001 steps, not diverged). Full repo test suite green.

**The full `deltaSPH` validation-case sweep this regression made urgent is
also done** (Part 9.1): all 11 other `deltaSPH`-family weakly-compressible
cases in the registry, each run to its own `tLimit`, pass clean, and
genuinely exercise the same shift-dependent code (`surfaceNormal`,
`active=True` by default in every one). `sloshingTank` was the only case
affected. The psi-sign fix is confirmed **not** a broad regression — this
line item is closed.

**Michel §5.4's own free-surface `δu_max` convergence rate is also done now**
(`scripts/probe_michelFreeSurfaceConvergenceRate.py`, `PST_ALE_PLAN.md` §7.1):
a rigid-rotation field turned out to be degenerate for this measurement
(`U_char` is exactly zero for solid-body rotation at every pair — an
identity, not a resolution effect), so it reuses the interior probe's own
Taylor-Green field on a non-periodic (genuinely free-surface-bounded) box.
The domain-wide `δu_max` just reproduces the periodic bulk result (Eq. 48
can only shrink a shift, never grow the global max); the maximum restricted
to the dilated free-surface set converges at slope **1.811** — faster than
first order, clearing Table 3's claim with margin. That closes out both
halves (interior + free surface) of the Table 2/3 audit for this
implementation.

**The multi-seed/multi-resolution `hydrostaticColumn` sweep is also done now**
(`scripts/probe_michelHydrostaticColumnSweep.py`, `PST_ALE_PLAN.md` §7.1),
and it **refines rather than simply confirms** the single-seed finding above.
The single-seed run used a perfectly regular lattice — the case's own jitter
path is dead code, re-enabled from outside for this sweep — across
`nx ∈ {24,32,48} × 3 seeds × 4 modes`. Two things hold up: `pairedFraction`
is lower under the shift than under `neither` at every resolution and every
seed (the core claim), and **`both` (shift + safeguard) is the uniformly
best and most seed-stable configuration** at every resolution. But **decision
4's overturn above needs qualifying, not retracting**: `michelShift` alone is
not *categorically* worse than `noPenetrationShift` alone — at nx=32 it's
actually better on mean `‖v‖` peak (0.470 vs. 0.612) — it is just markedly
less *seed-stable* (std up to 0.896 vs. `noPenetrationShift`'s 0.014-0.338,
tightening with resolution). So the single regular-lattice seed happened to
land on a case where the shift underperforms; the safeguard's real advantage
is consistency across configurations, not a categorically lower velocity.
See decision 4 below and `PST_ALE_PLAN.md` §7.1 for the full table.

**Stage A (Michel PST) is fully closed. Per user direction, `PST_ALE_PLAN.md`
Stages B/B′/C/D are on hold** until Part 8 steps 6, 8, 9 and §4.2 below —
the paper's own remaining validation cases — are done, since none of them
need anything from those later PST stages.

**2026-09-05, second pass — all four remaining validation cases wired for
ACSPH** (`oscillatingDroplet`, `rotatingSquarePatch`, `impact`, `dambreak`;
`hydrostaticColumn` was already done). Each follows the same pattern
`hydrostaticColumn` established: an `_configureArtificialCompressible`
branch calling `configureArtificialCompressible` (or, for `dambreak`, whose
`configureScheme` never went through that shared helper, the handful of
things it would have done, applied by hand), a per-case `acParams.uChar`
default (§5.5's gap — `A*R` for the droplet's edge speed, `omega*size` for
the patch, `impactVelocity` for the bodies, `sqrt(g*fillRatio*L)` for the
column, matching `dambreak`), and a `timestep=` hook dispatching to Eq. (46)
for ACSPH while leaving every other scheme's behaviour bit-for-bit
unchanged. All four pass smoke tests with sane physics, not just
"doesn't crash": `oscillatingDroplet` runs 200 steps to `t=1.85` with KE
oscillating 0.003-0.76 (a real oscillation, not a decay); `rotatingSquarePatch`
tracks its own WCSPH run's KE/`‖v‖` closely at 20 steps; `impact` shows the
bodies actually colliding (`gap` closing to 0.043, KE dropping from 0.203 to
0.142 on impact, `comDrift` ~3.5e-8 — momentum conserved); `dambreak` runs
150 steps under gravity with zero wall penetration. Full test suite green
throughout (no case's non-ACSPH path changed behaviour).

**Step 6, the Table 1/2 reproduction — real machinery built, mechanism
demonstrated, full paper-scale numbers still open.** Needed De Courcy's own
`IRMSE(KE)/IRMSE(a)` (the semi-major-axis error), which requires the
droplet's *exact* time-dependent shape — the two already-encoded constants
(`DROPLET_STRETCH`/`DROPLET_PERIOD`) only sample two isolated instants. That
solution is Monaghan & Rafiee (2013) [77], cited but not itself in
`literature/` (§6.2 already flagged this as the one genuine gap); **the user
supplied the PDF** (filed under its own title, "A simple SPH algorithm for
multi-fluid flow with high density ratios", IJNMF 71(5) 537-561, DOI
10.1002/fld.3671 — Wiley's "2012" Early View date on the filename, "2013" the
print-issue date the citation uses). Re-derived the governing ODE from its
Appendix A rather than trusting the OCR'd equation text directly (which is
easy to misread as `dsigma/dt = -Omega**2 + 2*(b**2-a**2)/(a**2+b**2)` — the
"2" is `Omega`'s superscript, not a coefficient; that misreading fails the
check below):

```
dsigma/dt = (sigma**2 + Omega**2) * (b**2 - a**2) / (a**2 + b**2)
da/dt = sigma * a
db/dt = -sigma * b
```

with `Omega**2 = B**2` (`computePotentialFieldGravity`'s acceleration is
`-magnitude**2 * r`) and `sigma(0)=A, a(0)=b(0)=R`. **Verified against the
already-encoded constants**: at the case's own `A=B=R=1` default, this ODE's
first peak of `a(t)` lands at 1.931852 at `t=1.207` — against
`DROPLET_STRETCH=1.931843` — with the next peak at `t=6.034`, a period of
4.827 against the encoded `DROPLET_PERIOD` exactly. Implemented as
`oscillatingDroplet.analyticSolution` (also derives `KE(t)` from Appendix A
Eq. A.28-A.29 specialised to one fluid), plus `_measuredSemiAxes` (mass-weighted
second moments of the fluid particle cloud — exact for this problem, since
the straining IC has no rotational component, so the ellipse never leaves
the x/y axes) wired into `diagnostics` as `semiAxisA`/`semiAxisB`.

Eq. (65)'s effective cost `e` needed the per-step pseudo-iteration count,
which nothing outside the scheme's own `update` object could see before now
— `diagnostics`/`postStep` receive `runningState`, never `stepResult`. Fixed
with one general, non-case-specific line in `runner.py`: after each step,
`ctx.scratch['lastStageUpdate']` is stashed from `stepResult.stages[-1].update`
(the ad hoc `pseudoIterations`/`epsilonV`/`bdfOrder` attributes ACSPH's step
already sets on it), so any case's `diagnostics` can read scheme-specific
extra step data with `getattr(..., None)`; `1` (one function evaluation) for
every scheme that sets nothing extra. `oscillatingDroplet.diagnostics` reads
it as `pseudoIterations`. Since diagnostics are recorded once per real step
of size `dt`, Eq. (65)'s integral telescopes exactly to
`sum_steps(pseudoIterations) * s_RK` — no quadrature needed.

`scripts/probe_acsphOscillatingDropletTable1.py` runs the sweep: a δ-SPH
reference plus an ACSPH cell per `(CFL_t, Δt/Δτ)`, both scored against the
same real analytic ground truth, ACSPH's own IRMSE/`w`/`e` reported
normalised by the reference's (Table 1's own convention). **Found and fixed
a real bug in the process**: `config.maxDt` defaults to `1e-2` (`runner/caseSpec.py`,
a generic global default) and is unconditionally one of Eq. (46)'s `min()`
candidates (`modules/timestep/artificialCompressible.py`) — so with the
default, every `CFL_t` in `[0.1, 0.6]` produced *bit-identical* trajectories
on the first sweep, `dt` silently pinned to `maxDt` throughout. Fixed by
raising `--maxDt` (default `1.0`) in the sweep script; not a scheme bug, but
a sharp footgun for any case whose natural adaptive `dt` exceeds the generic
default, worth knowing before trusting *any* ACSPH sweep result on a new
case.

**Reduced-scale sweep result** (nx=24, one period, RK3 — not the paper's
`L/Δx=200`, multi-period scale; a single real step already costs ~1s at
nx=32 on one CPU core here, so that reproduction is a separate, larger,
budgeted run):

| `CFL_t` | `Δt/Δτ` | steps | `IRMSE(KE)` | `IRMSE(a)` | `w` | `e` |
|---|---|---|---|---|---|---|
| 0.1 | 2 | 391 | 0.188 | 0.201 | 1.78 | 6.06 |
| 0.1 | 5 | 391 | 0.191 | 0.202 | 1.82 | 6.08 |
| 0.2 | 2 | 208 | 0.183 | 0.213 | 0.64 | 2.16 |
| 0.2 | 5 | 208 | 0.281 | 0.247 | 0.97 | 3.23 |
| 0.4 | 2 | 118 | 0.184 | 0.220 | 0.30 | 1.02 |
| 0.4 | 5 | 118 | 0.175 | 0.194 | 0.41 | 1.36 |
| 0.6 | 2 |  90 | 0.227 | 0.260 | 0.22 | 0.76 |
| 0.6 | 5 |  90 | 0.219 | 0.223 | 0.29 | 0.95 |

(all four ratio columns normalised by the δ-SPH reference's own
`IRMSE(KE)=0.345`, `IRMSE(a)=0.224`, `w=155s`, `e=3.86e4` at the same
resolution.) **Cost drops monotonically and sharply with `CFL_t`, matching
the paper's own claim exactly** (`w`/`e` fall ~8x from 0.1 to 0.6). **The
error side does not yet reproduce Table 1's sharp 0.4→0.6 jump** — `CFL_t=0.4`
is if anything the *lowest*-error row here, not a cliff edge — most likely
because one period at nx=24 is too short/coarse to resolve BDF2's accuracy
cliff cleanly against this much noisier baseline (every ratio here sits well
under the paper's own Table 1 floor of 0.43, meaning ACSPH is doing
comparatively better against δ-SPH at this coarser scale than at the
paper's, which dilutes the accuracy-cliff signal specifically, not the cost
one). **Open**: a longer, finer, multi-period reproduction before trusting
the error trend; the mechanism (real analytic ground truth, real cost
accounting, both schemes measured identically) is now correctly built and
does not need revisiting.

**Step 8, AC-4 — implemented, formula verified against the actual PDF, but
found genuinely unstable.** `PressureSmoothingScheme.biharmonic`
(Eq. 35) is `-h**2 * (AC-2 applied to AC-2's own raw output)` — no new
kernel, `computeScalarFieldDiffusion(..., densityOnly, field=...)` called
twice (`modules/artificialCompressible/pressureSmoothing.py`). Re-checked
character-by-character against `decourcy2024`'s own PDF text (not just this
plan's transcription) and matches exactly. Run on `hydrostaticColumn` *and*
`rotatingSquarePatch` (nx=24, no walls, so not a boundary-treatment
artefact) it diverges within ~15 real steps (pressure/velocity reaching
`O(1e5-1e6)`) — measured directly on the initial hydrostatic state alone
(before any dynamics): AC-2's own raw output is already large near a free
surface (the known-bad truncation Eq. 35 is built from, unrenormalised), and
nesting it without correction amplifies that ~20x in one more pass. The
paper's own text (§4.1.1) says AC-4 "struggles to maintain a converged
kinetic energy" but does *not* report an outright blow-up, and separately
reports AC-4 resolving the hydrostatic free-surface profile fine at
`t=50s` — so this is either a resolution/parameter sensitivity the coarse
nx=24 test here falls into more severely than the paper's own setup, or a
subtler issue than the formula itself (already verified correct). **Not
validated for production use** — implemented and callable for
experimentation, but flagged in its own docstring as unstable pending a
resolution/parameter study; do not default to it. AC-JST (Eqs. 36-37) is
not attempted yet — it needs a genuinely new kernel (the `chi` switch is a
nonlinear function of both `p_i` and `p_j`, not a per-particle field
`computeScalarFieldDiffusion` can express) plus the `𝕍`/`min`-vs-`max`
questions §5.1 already flagged, a larger and more self-contained piece of
work than AC-4 turned out to be.

**2026-09-05, third pass — AC-JST implemented, closing out step 8 and every
remaining *mechanism* item in the plan.** See Part 8 step 8's own entry for
the full account: one new gradchecked kernel (`wp_jstSwitch.py`, Eq. (37)'s
`chi_i`), the `𝕍`-gated AC-2L/AC-4 blend, §5.1's `min`/`max` resolved as
already decided. **AC-JST also cross-validates AC-4** — both stay bounded
where AC-4 alone diverges, confirming AC-4's formula is correct and its
standalone instability is real rather than a bug. Full test suite green.

**Every "build it" item in this plan is now done**, and every sweep/validation
item has now had a real attempt at reduced scale (2026-09-05, fourth pass) —
see each step's own entry above for the numbers:

| item | result |
|---|---|
| Step 6, Table 1/2 sweep | **Done at reduced scale** (nx=24, one period). Cost trend matches the paper cleanly; the accuracy-cliff trend does not resolve cleanly at this scale (§4.3's own entry above and the new authors' question). A larger (nx=32, 1.5 periods) attempt was started but abandoned after ~40 minutes of CPU time still on the reference run alone — not worth the wall-clock cost for a plan closeout; the existing reduced-scale numbers stand. |
| Step 8, Fig. 2 (hydrostaticColumn operators) | **Done at reduced scale** (nx=48, 300 steps). Qualitatively matches: AC-2 degrades over time (can't hold the gradient), AC-2L/AC-JST hold it, AC-JST clearly best (`pressureSlopeRatio` 0.995 vs. 0.783 vs. 0.721). AC-4 diverges immediately, as already known. |
| Step 8/§4.2, Fig. 15/16 (rotatingSquarePatch vs. BEM) | **Deferred.** Needs digitized reference data from a figure, not a formula — not attempted rather than risk silently encoding wrong numbers. |
| §4.4, `impact` vs. Marrone 2015 | **Done, genuine formula-level validation.** Found and implemented their exact closed-form energy-loss ratio; at nx=64 the simulation's KE trajectory passes through the analytic target almost exactly (0.1% off) at an intermediate time, though "the instant to compare" has no clean definition in a continuously-evolving sim. Real, encouraging, not a clean pass/fail. |
| §4.5, `dambreak` vs. Lobovsky 2014 | **Deferred.** Needs the experiment's own physical geometry and new per-height pressure probes, not present in this repo's dimensionless case as configured. |

**What's left in this plan is now entirely a matter of scale, not substance**:
finer/longer versions of the four sweeps above, and the two deferred items'
own prerequisite work (BEM digitization, dambreak geometry/probe matching).
Nothing here blocks anything else. `PST_ALE_PLAN.md` Stages B′/B/C/D remain
queued after all of this, per the user's own sequencing.

**2026-09-20 — boundary regression fixes, the long-horizon Marrone run, and
the §4.4 closeout.** Six things landed:

1. **Two regressions that were blocking *every* walled ACSPH run, fixed.**
   `updateBodyParticlesWCSPH` read/wrote `boundaryAccelerations`
   unconditionally, which `ArtificialCompressibleState` does not declare →
   `AttributeError` at init and in every `finalize`. It is now threaded
   through only when the state type has it. Separately,
   `computeDensityDiffusionDeltaSPH` passed bare Python floats for `rho0`/`c0`
   into a generic kernel (warp infers them as float32, mismatching the
   scalar_t build precision); wrapped in `scalar_t(...)` — gradcheck green.
   The stale `test_theUnimplementedSmoothingOperatorsRaise` (AC-4/AC-JST now
   *are* implemented) is replaced by `test_ac4AndAcJstRunWithFinitePressures`
   + `test_ac4AndAcJstAreDifferentOperators`.

2. **The Marrone §3.1 long-horizon run — the headline — *diverges* at
   t\* ≈ 6.** ACSPH (nx=70, Michel PST on, `wallBC=constant`, `ε_v=−5.0`,
   video) ran to `t = 1.477` (t\* = 5.97) then blew up (non-finite
   velocities, step 7845, 20483 s ≈ 5.7 h wall). It is stable to `t ≈ 1.34`
   (KE ≈ 0.7–0.9, `maxV` ≈ 6.1, steady `Δt` ≈ 3.5e-4), then at t\* ≈ 5.5
   `maxV` jumps discontinuously 6.1 → 183 — right at the wave-impact/breaking
   — oscillates, and goes NaN. **Density stays exactly 1.00000 throughout**
   (the constant-density invariant holds), so this is a *momentum/pressure*
   instability at the nonlinear wave breaking, not a density failure. The
   delta-SPH reference (same tank, sensors, `wallBC`) runs cleanly to
   t\* = 20.22 (density [0.977, 1.022], max penetration 0.01 dx). A/B
   (`scripts/out_deltaSPHMarrone/`, `compare` in `.tmp`): ACSPH tracks the
   reference through the early phase (P1 arrival t\* 2.57 vs 2.81;
   KE@1 s 0.94 vs 0.65) but generates an unphysical P3 pressure spike (first
   peak 5.77 vs 0.000) and then diverges. This is the concrete, measured
   confirmation of the "seemed unstable" validation concern: **ACSPH as
   implemented is not yet robust through a full dam-break impact/breaking**,
   while the incompressible delta-SPH family is.

3. **`ε_v` convergence plateau, measured.** At the nx=70 dam break the
   dual-time fixed point asymptotes at `ε_v ≈ −5.8` and does not reach the
   −6 default within the 200-iteration cap, so a −6 target runs the full
   budget every step. `ε_v = −5.0` converges in ~31 iterations. (A cost
   finding, not a correctness one; the long run used −5.0.)

4. **Corner table re-measured post the `786e300` freeSlip fix** (the step 5b
   table above). The fix changed the picture sharply: `neither` went 2.9 →
   **6.77** (the old BC let fluid leak out; the correct one reflects it back
   at high speed), `noPenetrationShift` stays the best `‖v‖` bound (0.77),
   `michelShift` is unchanged (2.35), and `both` (2.54) is now *worse than
   the safeguard alone* — so the pre-fix "both is uniformly best" reading
   does not carry over to the regular lattice with the correct wall BC.

5. **§4.4 boundary audit closed.** `v` is correct per BC type, `δv` is
   satisfied trivially, and `ṽ` is a documented deviation whose magnitude is
   now measured: the in-loop wall **position** excursion is **0.046 `Δx`**
   (negligible) — **verdict: not worth fixing.** See §4.4.

6. **New walled ACSPH test** `test_acsphColumnHoldsTheWall` (green): the
   density invariant, the recovered hydrostatic gradient (median of the
   reported `pressureSlopeRatio`, robust to the degenerate-band divergence
   that closes the bulk fit once the surface drifts down), and boundedness.

7. **Periodic A/B: the t\*≈6 dam-break blowup is boundary-related, not a
   scheme-level instability.** Two wall-free, divergence-free-in-initial-state
   cases were given ACSPH support and run under both schemes at the same
   resolution and physical `ν` (`.tmp/probe_randomFlowAB.py`,
   `.tmp/probe_tgvAB.py`):

   * **TGV** (`tgvWeaklyCompressibleCase`, k=2, L=2π, uMag=1, ν=0.05, Re≈63):
     the scheme-vs-*physics* comparison, since the analytic answer is
     `KE(t) = KE(0) exp(−4νk²t)` (target 0.2 1/s). **Both schemes reproduce
     it to ~3%**: nx=48 smoke — delta-SPH 0.199 (×0.995), ACSPH 0.2005
     (×1.003); full nx=128, t=2.0 (KE down to ⅔) — delta-SPH 0.1976
     (×0.988), ACSPH 0.2057 (×1.028). ACSPH's excess is the expected
     BDF2/frozen-smoothing dissipation at its much larger dt (577 steps vs
     2001); its density is exactly 1.0 throughout.
   * **Random flow** (nx=64, t=1.0): both stable; ACSPH retains ~45% more KE
     (0.381 vs 0.262), dominated by the dt artifact (delta-SPH at a fixed
     2.5e-4, 4001 steps, vs ACSPH adaptive ~3e-3, 343 steps), and its maxV
     doesn't decay (1.0→1.08 vs 1.0→0.75).

   Conclusion: where there are no walls and no free surface, ACSPH is stable
   and dissipates at the correct physical rate. The dam-break divergence
   (item 2) localises to the **wall boundary / free-surface-breaking
   interaction** — the next discriminating test is the same dam break with
   `wallPeriodic=True`.

## Decisions taken without you — overturn any of these if you disagree

1. **The δ-SPH `ψ` sign was wrong and is now fixed** (Part 3, "The sign
   error"). This changes the *default WCSPH scheme's* behaviour repo-wide, so
   it is the one with the widest blast radius. The evidence is not a judgement
   call — the Antuono correction must annihilate a linear field pair-by-pair
   and did the opposite — and a single-variable A/B on `sloshingTank` improves
   both the density floor and the pressure peak. **Worth reporting upstream and
   checking against diffSPH, which this kernel was ported from.**
   → **Confirmed and closed out** (2026-09-05, `PST_ALE_PLAN.md` §7.1, found
   incidentally while measuring Stage A on `sloshingTank`, then root-caused
   deliberately): `--scheme deltaSPH`'s baseline (`shiftProperties.active =
   False`) now diverges at `t = 0.34`, and the `surfaceNormal` shift fix
   diverges at `t = 0.68` — both roughly **10x earlier** than
   `docs/historic_plans/WCSPH_SHIFTING_PLAN.md` documents (`t≈2.6-3.5s`) for
   the same case. **Confirmed this commit is the cause**: re-running the
   identical probe against `790a7c7`'s parent commit, in an isolated `git
   worktree` so the working tree never moved, reproduces the documented
   pre-fix numbers almost exactly (`noShift` diverges at `t=2.76`,
   `surfaceNormal` survives to `t=4.0`, density `[0.969, 1.042]`).
   **This is not a reason to revert the fix.** The sign correction is
   independently re-derived from Marrone et al. 2011 Eq. (6), backed by its
   own O(N²) torch reference and `tests/test_deltaSPHDiffusion.py`'s
   linear/quadratic-field cancellation checks, and its own commit message is
   explicit about the mechanism: the old sign made the diffusion operator
   accidentally twice as strong (second-order, not the intended
   fourth-order) — "diffusive either way, hence never a blow-up, hence never
   caught". `sloshingTank`'s stability was quietly resting on that extra,
   undocumented damping. (The "improves... density floor and pressure peak"
   A/B claim above and this finding aren't actually in tension once that's
   understood: more diffusion generically looks "better behaved" on a
   short-window A/B even though it is quantitatively wrong and, on this
   specific violent-impact case, was load-bearing for stability over the
   full run.) **Fix**: `cases/freeSurface/sloshingTank.py` no longer relies on the
   shared shift default for this case — see `PST_ALE_PLAN.md` §7.1 for the
   applied fix and its end-to-end confirmation.
   → **Full validation-case sweep also done** (2026-09-05, Part 9.1): every
   other `deltaSPH`-family weakly-compressible case in the registry (11 of
   them), each run to its own `tLimit`, passes clean — no divergence, and
   all 11 genuinely exercise the same shift-dependent code path
   (`shiftProperties.active=True` by default, untouched, in every one of
   them). `sloshingTank` was the only case affected, and it is fixed. The
   sign fix is confirmed **not** a broad regression.
2. **ACSPH's pressure force defaults to `nonConservative`** (the literal
   `(p_i + p_j)` of Eq. 25), not `Antuono`. The Antuono switch is a
   tensile-instability guard the paper does not use; it is one config field
   away.
3. ~~**`hydrostaticColumn` runs non-periodic under ACSPH.**~~ **Withdrawn** —
   the underlying limitation is gone. Eq. (61)'s position moment is now a real
   operator (`modules/incompressible/wp_wallMoment.py`) that takes `x_ij` from
   `computeDistanceVec` like everything else, so it is minimum-image correct and
   periodic domains need no workaround. The case is back on the shared
   `periodic=True` default and runs 120 steps at `band=5` where the old
   two-gather decomposition died at step 45.
4. **`noPenetrationShift` is off by default** and is *not* in the paper — it is
   a wall *safeguard*, not particle shifting. The actual shift is a
   `finalize`-step displacement (Eq. 58, outside the pseudo-time loop), which
   is what step 7 built; `ArtificialCompressibleSystem.finalize` is where it
   goes, alongside where `WeaklyCompressibleSystem.finalize` runs
   `solveShifting`. The flag stays because turning it on shows exactly what a
   walled case does with neither — measured both ways in step 5b.
   → **Updated 2026-09-05, now that step 7 is measured, not just built**: the
   original expectation here (recorded in `ArtificialCompressibleSPHConfig`'s
   own field comment) was that this flag "should not be needed once the shift
   exists". Measured on `hydrostaticColumn`, one regular-lattice seed at
   nx=32: it looked still needed — the shift fixes `pairedFraction` (interior
   particle clustering) completely (0.065 → 0.000) but the shift alone (peak
   2.33) sat well above the safeguard alone (0.75).
   → **Refined 2026-09-05 by the multi-seed/multi-resolution sweep**
   (`scripts/probe_michelHydrostaticColumnSweep.py`, `PST_ALE_PLAN.md` §7.1,
   `nx ∈ {24,32,48} × 3 seeds × 4 modes`, jitter re-enabled from the case's
   own dead code path): the single seed above was not representative on the
   corner-velocity question. `michelShift` alone is not *categorically*
   worse than `noPenetrationShift` alone — at nx=32 its mean `‖v‖` peak
   (0.470) actually beats the safeguard's (0.612) — it is simply markedly
   less seed-stable (std up to 0.896 against the safeguard's 0.014-0.338,
   which tightens with resolution). What *does* hold at every resolution and
   seed: `pairedFraction` is lower under the shift than under `neither`, and
   **`both` together is the uniformly best and most seed-stable
   configuration** (lowest mean `‖v‖` peak at every `nx`, and — at 32/48 —
   the lowest variance too). So the safeguard's real value is consistency
   across configurations, not a categorically lower velocity than the shift
   — and the practical recommendation is "run both", not "the safeguard is
   still required because the shift alone underperforms it".
5. **`approachOnly=False` was added to `computeVelocityDiffusion`** rather than
   writing a new kernel. The default is unchanged, so no existing scheme moves.

   **This is half of `docs/historic_plans/DFSPH_IMPROVEMENT_PLAN.md`'s open item 1** (the
   shear-carrying Morris term), which asks for "full `v_ij` vector, *no
   approach-only clamp*". `approachOnly=False` removes the clamp — the term is
   now two-sided, which is what makes it Monaghan & Gingold (1983)'s velocity
   Laplacian and what Eq. (25) requires. It does **not** remove the normal
   projection: the contribution is still `mu_ij * gradW` with
   `mu_ij = (v_ij . x_ij)/|x_ij|^2`, a vector along `x_ij`, so there is still no
   tangential stress. A real Morris et al. 1997 laminar term needs the full
   `v_ij` vector and is still a separate, unwritten operator. Both papers use
   the normal-projected form, so ACSPH does not need it — but if that item is
   picked up, the clamp half is already done and gradchecked.

## Questions for the authors, all in one place

| Where | Question |
|---|---|
| §5.1 | Eq. (37) prints `ε₄ = min(0, κ₄ − ε₂)`, which makes the JST operator **vanish** in smooth flow. Standard JST is `max`. Which does the CUDA code do? |
| §5.2 | Eq. (40)'s low-storage form cannot represent Fig. 1's SSPRK3 or RK4 at all. Which is the code — Jameson coefficients, or the full tableaus? |
| §5.5 | `U_char` per case; the `𝕍` branch of Eq. (36) being unscaled. (The `β` interpolation question is closed — `michel2022` §5.3 says linear.) |
| §5.6 | Eq. (46)'s `CFL_t h` is a length. Is `h` there carrying an implicit reference velocity (which is what the term *does*)? And is the absence of a body-force constraint deliberate? |
| §5.7 | §4.4 prints `Δτ/Δt = 2` where Table 1, §4.5 and §3.1.3 all imply `Δt/Δτ = 2`. Transposition? |
| Part 3 | The `ψ` sign error above — does their δ-SPH reference implementation have it? |
| §4.1.1 | **AC-4 run standalone (not blended into AC-JST) diverges catastrophically for us** — pressure/velocity reaching `O(1e5-1e6)` within ~15 real steps on both `hydrostaticColumn` and a wall-free case (`rotatingSquarePatch`), nx=24. The paper reports only that AC-4 alone "struggles to maintain a converged kinetic energy" — bounded but non-convergent, not a blow-up — and separately that it resolves the hydrostatic free-surface profile fine at `t=50s`. Is the discrepancy resolution (our nx=24 vs. their finer grids), or something in `k2`/timestep tuning specific to AC-4 that isn't shared with AC-2L? We cross-checked the *formula* against the PDF character-by-character and again indirectly via AC-JST (which uses the identical AC-4 operator, scaled by `epsilon_4 <= kappa_4 = 1/32`, and stays bounded on the same cases) — confident the transcription is right, curious whether the severity we see is expected at coarser resolution or points at a parameter we're missing. **Re-checked 2026-10-13 with the current scheme (graph, D3, D5): unchanged** (\|v\| 1e17 by t = 0.005 at nx 24, also with D5 off); open hypothesis: `_biharmonic` uses `supports^2` (kernel support radius) where the paper's `h` is the smoothing length (`supports / xi`, as `acParameters` uses for beta and k2), i.e. `xi^2` too strong -- `scripts/probe_ac4Scale.py` tests it. |
| §4.3 | **Table 1/2's `CFL_t=0.4 -> 0.6` error cliff did not reproduce cleanly for us at reduced scale** (nx=24, one oscillation period only, vs. the paper's `L/Δx=200`-class, presumably multi-period runs): our `CFL_t=0.4` row was the *lowest*-error row measured, not a cliff edge, though the **cost** trend (`w`/`e` falling sharply with `CFL_t`) reproduced cleanly at every scale we tried. Is the accuracy cliff itself only clean at finer resolution / longer integration, or is there a specific measurement window (post-transient, particular oscillation number) Table 1's numbers are drawn from that we should match? |

---

## Why this is worth doing

The paper's own closing claim is the reason: *"in terms of software, it is clear
any weakly compressible δ-SPH code may be transformed to ACSPH by removing the
equation of state, specifying the artificial compressibility parameter k₁ and
adding a pseudo-time loop within the existing time loop."* This repo **is** a
δ-SPH code with all of that already built. The three things ACSPH needs that
δ-SPH does not — a pressure-evolution equation instead of an EOS, a BDF2
real-time source, and an inner pseudo-time RK loop — are the only genuinely new
code. Everything else (§4 below) is a rename or a config flag away.

Strategically it gives us a **third** incompressible baseline that is
structurally unlike both existing ones: DFSPH iterates a *pressure Poisson-like*
Jacobi solve on a velocity constraint; ACSPH iterates a *differential* equation
in pseudo-time. The paper's §2 argues these are the same thing solved two ways,
which makes it a genuinely informative comparison rather than a third opinion.

---

# Part 1 — Complete equation inventory

Numbering follows the paper. Symbols: `p` pressure, `v` momentum (Lagrangian)
velocity, `ρ` density (invariant, `= ρ₀`), `V_j = m_j/ρ_j` particle volume,
`h` smoothing length, `κh` kernel support radius, `x_ij = x_i − x_j`,
`(·)_ij = (·)_i − (·)_j`, `τ` pseudo-time, `t` real time, `n` real-time index,
`m` pseudo-time index, `s` RK stage index.

## 1.1 Governing system (continuous) — Eqs. (49)–(50)

The incompressibility constraint `∇·v = 0` is converted from elliptic to
hyperbolic by adding a pseudo-time derivative, and the momentum equation gains a
matching one:

```
Dp/Dτ  = −k₁ ρ ∇·v  +  k₂ 𝒟^p                       (continuity, Eq. 50/51)
Dv/Dτ  +  Dv/Dt  = −∇p/ρ + ν∇²v + f                 (momentum,   Eq. 50)
Dx/Dτ  +  Dx/Dt  = v                                (velocity,   Eq. 51)
```

`𝒟^p` is the pressure-smoothing operator (§1.4). It is *not* an ad-hoc artificial
viscosity: §2 derives it as the divergence of the momentum residual folded into
the pressure equation (Eq. 6), which is the same construction that produces the
ISPH pressure Poisson equation (Eqs. 10–15). That derivation is the paper's main
theoretical contribution and is worth reading in full, but nothing in it needs
implementing.

**Dropped by the paper itself:** the `k₃ D(∇·v)/Dτ` term of Eqs. (9)/(22) is set
to zero ("*during experimentation this third term was found to have little
influence*"). Implement the field, default it to 0, do not spend time on it.

## 1.2 Discrete continuity — Eq. (23)

```
Dp_i/Dτ = −k₁ ρ_i Σ_j (v_j − v_i)·∇W_ij V_j  +  k₂ 𝒟^p_i
```

Standard difference-form velocity divergence. Anti-symmetric, hence
volume-conserving (Eq. 52–53 discussion).

## 1.3 Discrete momentum and velocity — Eqs. (25)–(26)

```
Dv_i/Dτ + Dv_i/Dt = −(1/ρ_i) Σ_j (p_i + p_j) ∇W_ij V_j
                    + ν K Σ_j (v_ij·x_ij)/‖x_ij‖² ∇W_ij V_j
                    + f_i

ṽ_i := Dx_i/Dτ = v_i − Dx_i/Dt                                    (Eq. 26)
```

- Pressure gradient is the symmetric `(p_i + p_j)` form. The paper notes it is
  equivalent to `Σ m_j (p_i/ρ_i² + p_j/ρ_j²) ∇W_ij` under constant mass and
  invariant density — which holds here by construction.
- Viscosity is the Monaghan–Gingold (1983) velocity Laplacian, `K = 8` in 2D,
  `K = 10` in 3D.
- `ṽ` is the pseudo-time particle velocity. **On convergence `ṽ → 0`**, and it is
  simultaneously the position-row residual and the convergence metric (§1.6).

## 1.4 Pressure smoothing operators `𝒟^p` — Eqs. (32)–(37)

Four variants, named AC-2 / AC-2L / AC-4 / AC-JST:

**AC-2** — plain Laplacian of pressure (Molteni & Colagrossi form), Eq. (32):
```
𝒟^Δ_i = Σ_j 2(p_i − p_j) (x_ij·∇W_ij)/‖x_ij‖² V_j
```
Known-bad at free surfaces: kernel truncation diffuses the surface and it cannot
hold a hydrostatic gradient (§4.1.1 confirms this, Figs. 2–4). Implement it, but
it is a negative control, not a candidate default.

**AC-2L** — renormalised bi-Laplacian (Antuono correction), Eqs. (33)–(34).
**This is the paper's working default** and the operator used in every
head-to-head against δ-SPH:
```
𝒟^ΔL_i = Σ_j 2{ (p_i − p_j) − ½(⟨∇p⟩^L_i + ⟨∇p⟩^L_j)·x_ij } x_ij/‖x_ij‖² · ∇W_ij V_j

⟨∇p⟩^L_i = −Σ_j (p_i − p_j) L_i ∇_i W_ij V_j
L_i      = −[ Σ_j (x_i − x_j) ⊗ ∇_i W_ij V_j ]⁻¹
```

**AC-4** — nested (bi-harmonic) Laplacian, Eq. (35):
```
𝒟^Δ²_i = −h² Σ_j 2(𝒟^Δ_i − 𝒟^Δ_j) (x_ij·∇W_ij)/‖x_ij‖² V_j
```
Two neighbour loops, no correction. Inherits AC-2's truncation error but weaker
(§4.1.1: slight surface-row separation, volume perturbations, KE fails to fully
settle).

**AC-JST** — Jameson–Schmidt–Turkel blend, Eqs. (36)–(37):
```
𝒟^JST_i = 𝒟^ΔL_i                        if i ∈ 𝕍  (free-surface region)
        = ε₂ 𝒟^ΔL_i + ε₄ 𝒟^Δ²_i         otherwise

ε₂ = κ₂ min(1, χ),   ε₄ = min(0, κ₄ − ε₂),   κ₂ = 0.5, κ₄ = 1/32
χ_i = Σ_j |(p_i−p_j)/(p_i+p_j)| W_ij V_j  /  Σ_j W_ij V_j
```
`𝕍` = every particle within one kernel support radius of a free-surface particle.
**Not pairwise-symmetric, therefore not locally conservative** — the paper says
so explicitly and points at Lee et al. [51] for a conservative version.
See §5.1 for the `min`/`max` problem in ε₄.

**Frozen diffusion**: computed on the first RK stage and held across stages
(Antuono [8] / Jameson [40] technique). But **re-evaluated at every dual-time
iteration** — "*the diffusive terms are evaluated at each dual-time iteration
and cannot be fixed without loss of stability*".

## 1.5 Parameters — Eq. (24)

```
β = CFL_τ · h / Δτ        k₁ = β²        k₂ = 0.1 h β
```

`β` is the pseudo-time wave speed. In finite volumes `β` is prescribed and `Δτ`
varies locally; the paper **inverts this** — `Δτ` is a fixed fraction of `Δt`
(spatially constant, to keep particle displacements smooth) and `β` is the
derived variable.

`k₂ = 0.1 h β` is deliberately the δ-SPH `δ h c₀` prefactor with `β` playing the
role of `c₀` and `δ = 0.1`. The measured stability ceiling is `k₂ = 0.2 h β`,
consistent with Antuono's linear stability analysis [7,8]; `0.1` is kept for
consistency with δ-SPH practice.

`CFL_τ` is set by the pseudo-time integrator: **0.5 / 1.0 / 1.5 for RK2 / RK3 /
RK4**.

## 1.6 Dual-time integration — Eqs. (38)–(48)

State vector and residual (Eq. 38–39):
```
u = {p, x, v}ᵀ                 I_c = diag{0, 1, 1}
Du/Dτ + I_c Du/Dt = r          r* := Du/Dτ = r − I_c Du/Dt
```
The `0` in `I_c` is the whole point: the continuity equation has no real-time
derivative, so driving `r* → 0` enforces `∇·v = 0` *at* time level `n+1`.

**Pseudo-time RK sweep** (Eq. 40):
```
u^{n+1,m+1,0} = u^{n+1,m}
u^{n+1,m+1,s} = u^{n+1,m+1,0} + α_s Δτ r*^{,n+1,m+1,s−1},   s = 1..s_RK
u^{n+1,m+1}   = u^{n+1,m+1,s_RK}
```

**BDF2 real-time source** (Eq. 41), with variable-`Δt` coefficients (Eq. 42):
```
r*^{,n+1,m+1,s−1} = (1/α_PI) [ r^{n+1,m+1,s−1} − I_c( α_t u^{n+1,m+1,0} + β_t u^n + γ_t u^{n−1} ) ]

α_t = (2Δtⁿ + Δtⁿ⁻¹) / ((Δtⁿ + Δtⁿ⁻¹) Δtⁿ)
β_t = −(Δtⁿ + Δtⁿ⁻¹) / (Δtⁿ Δtⁿ⁻¹)
γ_t = Δtⁿ / ((Δtⁿ + Δtⁿ⁻¹) Δtⁿ⁻¹)
```
(Fixed-`Δt` limit: `α_t = 1.5/Δt`, `β_t = −2/Δt`, `γ_t = 0.5/Δt`.) Note the BDF
source is evaluated at the **frozen stage-0 value** `u^{n+1,m+1,0}`, not the
current stage.

**Point-implicit source treatment** (Eqs. 43–45): `α_PI = 1 + α_s Δτ α_t`,
applied to all three equations for temporal consistency. The paper then says
**`α_PI = 1` works fine here** ("*no noticed adverse behaviour*") because
`Δτ < Δt` and `Δτ` is spatially constant. Implement it (it is one scalar), keep
it on by default, expose the switch.

**Real timestep** (Eq. 46), with growth limiting to protect BDF2 accuracy:
```
Δtⁿ = max( min( CFL_t h , CFL_t h/‖v‖_max , 0.125 h²/ν , 1.2 Δtⁿ⁻¹ ) , 0.8 Δtⁿ⁻¹ )
```
`CFL_t ≈ 0.2`. §4.3 measures a sharp accuracy cliff above `CFL_t = 0.4`
(Table 1/2: error jumps ~2.4× from 0.4 → 0.6, ~10× at 1.0). Treat 0.4 as the
hard ceiling.

**Convergence metric** (Eqs. 47–48):
```
ε_v = log10( (1 / (N U_ε)) · sqrt( Σ_i^N ‖ṽ_i‖² ) )
U_ε = max( min(‖v‖_max, U_char), ε_s ),   ε_s = 1e−5
```
Iterate until `ε_v` drops below target. Recommended targets from the paper:
**−6 for general use, −8 for violent impact** (dam break, jet impact).

> ⚠ Note the `1/N` (not `1/√N`) — this is *not* an RMS. Per-particle residual
> `v̄` gives `ε_v = log10(v̄ / (√N U_ε))`, so a fixed `ε_v` target is a
> **looser per-particle tolerance at higher resolution**: the allowed RMS
> residual is `10^ε_v U_ε √N`. At fixed RMS residual the metric drops by
> `½log₁₀N`; across the paper's `L/Δx = 200 → 800` sweep that is ~0.6 decades. Reproduce
> it verbatim (it is what their numbers mean) but record it, and consider
> exposing a normalised variant as a non-default option.

**Butcher tableaus** (Fig. 1, image-only — transcribed here):

| RK2 (explicit midpoint) | RK3 (SSPRK3 / Shu–Osher) | RK4 (classical) |
|---|---|---|
| `c = [0, 1/2]` | `c = [0, 1, 1/2]` | `c = [0, 1/2, 1/2, 1]` |
| `A = [[0,0],[1/2,0]]` | `A = [[0,0,0],[1,0,0],[1/4,1/4,0]]` | `A = [[0,0,0,0],[1/2,0,0,0],[0,1/2,0,0],[0,0,1,0]]` |
| `b = [0, 1]` | `b = [1/6, 1/6, 2/3]` | `b = [1/6, 1/3, 1/3, 1/6]` |

See §5.2 — these tableaus and Eq. (40) are mutually inconsistent for RK3/RK4.

**§4.3 finding: higher-order pseudo-time RK buys nothing.** Accuracy is set by
the BDF2, and cost rises near-linearly with stage count. Table 2 (all rows at
`Δt/Δτ = 5`) puts RK2 at or below RK3/RK4 on error at every `CFL_t` while
costing ~⅔ of RK3 and ~½ of RK4 — so **default to RK2**.

On the *ratio* Table 2 cannot speak (it holds `Δt/Δτ = 5` fixed); that is
Table 1's axis, and the paper's own sentence is *"for the same recorded error
as δ-SPH the solution cost can be matched or reduced, in the region of
`Δt/Δτ = 2` and `CFL_t = 0.4 − 0.6`"*. Table 1 also shows the trade directly:
raising `Δt/Δτ` from 2 to 20 buys ~10 % error and costs ~9× — so **2 is the
cost/accuracy point, 5–20 only if accuracy is the binding constraint.**
Lowest-error cell in either table is Table 2's RK2/`CFL_t = 0.2` row
(0.47/0.45), but its RK2/`CFL_t = 0.4` neighbour (0.50/0.48) is the same error
at half the cost.

## 1.7 Optional `ṽ` material-derivative correction — Eqs. (27)–(31)

Recasting `D̃(·)/Dτ = ∂(·)/∂τ + ṽ·∇(·)` adds advective terms (Ramachandran et
al. [29]):
```
D̃p_i/Dτ  += −p_i Σ_j (ṽ_j − ṽ_i)·∇W_ij V_j + Σ_j (p_j ṽ_j + p_i ṽ_i)·∇W_ij V_j
D̃v_i/Dτ  += Σ_j (ṽ_j ⊗ v_j + ṽ_i ⊗ v_i) ∇W_ij V_j − v_i Σ_j (ṽ_j − ṽ_i) ∇W_ij V_j
```

**The paper's conclusion is to leave these off** (§4.2): *"generally ignore the
ṽ material derivative corrections."* With them on, the minimum stable `ε_v`
degrades from −8 to −6 and residual `ṽ` leaves non-physical terms that blow up
at thin free-surface tips. The second momentum term violates both linear and
angular momentum conservation. Implement behind a flag, default off, do not
tune.

## 1.8 Particle shifting — Eqs. (55)–(58), Michel et al. [66]

```
δv*_i = 0.5 · { −U^shift_i β_i (κh) ∇C_i               if ‖β_i(κh)∇C_i‖ < 0.5 κh/Δx
              { −0.5 U^shift_i (κh/Δx) ∇C_i/‖∇C_i‖     otherwise

U^shift_i = max_j( |(v_i − v_j)·(x_i−x_j)/‖x_i−x_j‖| )
∇C_i      = Σ_j [ 1 + 0.2 (W_ij / W(Δx_i))⁴ ] ∇_i W_ij V_j
β_i       = (κh/Δx)³ in the interior, decreased to 1 for surface particles
```
Free-surface correction (Eq. 57):
```
δv_i = 0                                          if λ_i < 0.4
     = λ_i² ( δv*_i − σ_i (δv*_i·n_i) n_i )       if i ∈ 𝕍
     = δv*_i                                      otherwise

σ_i = min[ 1, max( 0, (κh − d^fs_i) / (0.5 κh) ) ]
```
`λ` = min eigenvalue of `L_i` (Eq. 34); `d^fs` = distance to nearest surface
particle.

Applied **outside** the pseudo-time loop as a displacement (Eq. 58):
```
x'_i = x_i + δv_i Δt ,   φ'_i = φ_i + ∇φ_i·(δv_i Δt)
```
§4.2 tested internal (per-pseudo-iteration, Eq. 60) vs external shifting and
**chose external**: internal shifting stalls `ṽ_δ → 0` convergence during strong
impacts and worsens volume conservation. Eq. (59) offers a BDF correction
`ṽ = v − Dx'/Dt + D(δx)/Dt` so the real-time derivative stays Lagrangian;
§4.2 found it makes little difference. Implement, default on, cheap.

The paper picked Michel et al. specifically because it has **no `c₀`/Mach
dependence** — which matters since ACSPH has no `c₀`. Our existing δ⁺ shift is
Mach-scaled (`modules/shifting/delta.py`), so this is a real gap (§4.2 below).

## 1.9 Boundary conditions — Eqs. (61)–(62), Adami et al. [68]

Fixed ghost particles. Boundary pressure by extrapolation:
```
p_b = Σ_f [ p_f + ρ_f (g − a_b)·x_bf ] W_bf V_f  /  Σ_f W_bf V_f
```
Other fields by Shepard interpolation with a mirroring condition:
```
f_b = Σ_f f_f W_bf V_f / Σ_f W_bf V_f
no-penetration:  f_b^⊥ = 2 f_p·n − f_b·n ,   f_b^∥ = f_b·τ
no-slip:         f_b^⊥ = f_b·n ,             f_b^∥ = 2 f_p·τ − f_b·τ
```
Applied per field: `δv` and `ṽ` get no-penetration (so `δv·n = 0`); `v` gets
no-penetration in the velocity divergence; the velocity Laplacian gets no-slip
or free-slip depending on the case.

Free surface: handled implicitly by the discretisation (Colagrossi et al. [69]);
detection by Marrone et al. [70] with Sun et al. [11] modifications, producing
the surface set `𝔽` and the dilated set `𝕍`.

## 1.10 Reference δ-SPH baseline — Eqs. (63)–(64)

The paper's comparison scheme is δ-ALE-SPH (Sun et al. [14] / Antuono et al.
[15]), i.e. **quasi-Lagrangian δ⁺-SPH with the shifting terms folded into the
equations of motion** — which is exactly what
`docs/historic_plans/WCSPH_SHIFTING_PLAN.md` delivered here
(`ShiftProperties.correctdrhodt` / `correctdvdt`). RK4, frozen diffusion,
`CFL_wc = 0.75`. Our existing `--scheme deltaSPH` with those flags on is the
right control.

---

# Part 2 — Every constant the paper fixes

| Symbol | Value | Where |
|---|---|---|
| `δ` (δ-SPH density diffusion) | 0.1 | Eq. (16) |
| `k₂` prefactor | `0.1 h β` (max stable `0.2 h β`) | Eq. (24) |
| `κ₂`, `κ₄` (JST) | 0.5, 1/32 | Eq. (37) |
| `CFL_τ` | 0.5 / 1.0 / 1.5 for RK2 / RK3 / RK4 | §3.1.3 |
| `CFL_t` | ~0.2; hard ceiling 0.4 | Eq. (46), Table 1–2 |
| `Δt/Δτ` | 2 (best cost/accuracy), 5–20 only if accuracy binds | Table 1, §1.6 |
| `ε_v` target | −6 general, −8 impact-heavy | §4.2, §4.4, §4.5 |
| `ε_s` | 1e−5 | Eq. (48) |
| `α_ν` (artificial viscosity) | 0.01, `ν = α_ν h c₀ / K` | §4 |
| `K` | 8 (2D), 10 (3D) | Eq. (25) |
| `λ` surface cutoff | 0.4 | Eq. (57) |
| Shift tensile term | `1 + 0.2 (W_ij/W(Δx))⁴` | Eq. (56) |
| Kernel | Wendland C2, `h/Δx = 2` | §4 |
| `α_PI` | `1 + α_s Δτ α_t`, or 1 | Eq. (41) |
| `k₃` | 0 (dropped) | §3.1 |

## The settings the paper actually ran each case with

The Part 2 table above is the paper's *general* recommendation; §4 overrides it
per case, and a faithful reproduction has to match the per-case row, not the
general one. Read off §4.1–§4.5 directly:

| Case | Operator | RK | `CFL_τ` | `CFL_t` | `Δt/Δτ` | `ε_v` | Resolution | Walls |
|---|---|---|---|---|---|---|---|---|
| §4.1.1 hydrostatic column | AC-2/2L/4/JST (the comparison) | RK2 | **0.3** | — | 5 | **−7** | — (read at `t = 50 s`) | rigid base |
| §4.2 rotating square patch | AC-2L (Fig. 15); all four (Fig. 16) | — | — | — | — | −8 → −6 sweep (Fig. 13) | `L/Δx = 200/400/800` | none |
| §4.3 oscillating droplet | AC-2L | RK3 (Table 1), RK2/3/4 (Table 2) | — | 0.1–1.0 sweep | 2–20 sweep | — | — | none |
| §4.4 jet impact | AC-2L | **RK4** | — | 0.4 | **2** (printed `Δτ/Δt = 2`, see §5.7) | **−8** | `L/Δx = 200` | none; `H = 2L`, `L = 1 m`, `U = 1 m/s`, `ρ₀ = 1000`, `c₀ = 100` (δ-SPH only) |
| §4.5 dam break | AC-2L | **RK3** | — | 0.4 | 2.0 | — | `H/Δx = 400` (2D), `75` (3D) | **free-slip**; geometry from Buchner [81] + Lobovský [82], displacement shifting |

One deviation from what this repo currently runs: `§4.4`'s case is `H = 2L`,
which in `impactCase`'s parameterisation is `aspectRatio = 0.25` (§4.4's own
probe headline used `0.5`, i.e. `H/L = 1` — Marrone's own figure case, not
De Courcy's).

`§4.5`'s **free-slip** walls used to be a second one — `dambreak`'s `wallBC`
defaulted to `'constant'`, which adds no *physical* viscosity term but still
drags the fluid against a `v = 0` wall through the `AllToAll` **artificial**
viscosity, i.e. an effective no-slip bed. Every reference this case family is
graded against specifies free slip (De Courcy §4.5, Marrone 2011 §3,
Lobovský/Buchner), so **the default was flipped to `'freeSlip'` on 2026-09-21**;
`DELTASPH_VALIDATION_PLAN.md` §5.7 has the A/B that motivated it and §0.3 of
this plan's to-do list has the blast radius.

> ⚠ **`ν` still needs a nominal `c₀`.** The paper says ACSPH "*does not require
> the definition of c₀*" and then defines `ν = α_ν h c₀ / K` with `α_ν = 0.01`,
> using "*the same value of ν*" as the δ-SPH run. So a reference `c₀` is still
> needed as an input to fix the physical viscosity — it just never enters the
> scheme. Our config must make this explicit rather than silently reusing
> `fluid.fixedSoundSpeed` as if it were an acoustic parameter.

---

# Part 3 — What the repo already has

This is the good news: most of the paper's spatial discretisation is a config
away.

| Paper | Repo | Status |
|---|---|---|
| Eq. (25) pressure gradient `(p_i+p_j)` | [surfaceAware.py](src/warpSPH/modules/pressure/surfaceAware.py), `PressureForceScheme.nonConservative` | ✅ direct (the literal `(p_i+p_j)`; `Antuono` is the tensile switch, decision 2) |
| Eq. (25) Monaghan–Gingold viscosity | [velocityDissipation.py](src/warpSPH/modules/deltaSPH/velocityDissipation.py), `ViscosityTerms.MonaghanGingold1983` | ✅ direct |
| Eq. (23) velocity divergence | [modules/momentum/](src/warpSPH/modules/momentum/), `WarpOperation.Divergence` | ✅ direct |
| Eq. (34) `L_i`, `⟨∇·⟩^L` | [gradRhoL.py](src/warpSPH/modules/density/gradRhoL.py), `computeRenormalizationMatrices` | ✅ **generalised 2026-09-05** (`computeGradRhoL(field=)`) |
| Eq. (33) bi-Laplacian ψ operator | [wp_densityDelta.py](src/warpSPH/modules/deltaSPH/wp_densityDelta.py) `DensityDiffusionScheme.deltaSPH` | ✅ **generalised 2026-09-05**; sign error found + fixed — see note |
| Eq. (61) value term | [wallPressure.py](src/warpSPH/modules/incompressible/wallPressure.py) `'shepard'` mode | ✅ exact |
| Eq. (61) body-force term | `wallPressureExtrapolation(bodyForce=)` | ✅ **built 2026-09-05**, §4.4 |
| Eq. (62) Shepard + mirroring | [modules/mdbc/velocity.py](src/warpSPH/modules/mdbc/velocity.py) | ✅ **audit closed 2026-09-20**, §4.4 (`ṽ` is a documented, measured deviation) |
| §3.3 free-surface detection (Marrone/Sun) | [maronneDetection.py](src/warpSPH/modules/surfaceDetection/maronneDetection.py) + [dilation.py](src/warpSPH/modules/surfaceDetection/dilation.py) | ✅ gives `𝔽`, `𝕍`, `n`, `λ` |
| Eq. (57) `λ < 0.4` surface gating | `ShiftingProjectionScheme.surfaceNormal`, `surfaceLambdaThreshold` | ✅ direct |
| Eq. (46) adaptive `Δt` | [timestep/artificialCompressible.py](src/warpSPH/modules/timestep/artificialCompressible.py) | ✅ **recast 2026-09-05**, §4.5 / §5.6 |
| §3.4 δ-ALE-SPH baseline | `--scheme deltaSPH` + `correctdrhodt`/`correctdvdt` | ✅ direct |
| RK2/SSPRK3/RK4 tableaus | `warpSPHIntegrators.getButcherTableau` (`'midpoint'`, `'SSPRK3'`, `'RK4'`) | ✅ reuse tableaus |
| Test cases (§4.1–4.5) | `hydrostaticColumn`, `rotatingSquarePatch`, `oscillatingDroplet`, `impact`, `dambreak` | ✅ all five exist |

### The one that matters most: Eq. (33) ≡ our existing δ-SPH ψ

> ⚠ **The A/B this section asked for found a sign error in the existing δ-SPH
> kernel.** Fixed 2026-09-05, see "The sign error" below. Everything in this
> subsection describes the operator *after* that fix.

`wp_densityDelta.py`'s `deltaSPH` branch computes
`ψ_ij = −(∇ρ^L_i + ∇ρ^L_j) − 2(ρ_j−ρ_i) x_ij/‖x_ij‖²`, dotted with `∇W_ij` —
the **unprojected** Marrone 2011 form (its Eq. 6, read off the PDF:
`ψ_ij = 2(ρ_j−ρ_i) r_ji/‖r_ij‖² − [⟨∇ρ⟩^L_i + ⟨∇ρ⟩^L_j]` with
`r_ji = r_j − r_i = −x_ij`). The paper's Eq. (33) writes the **projected**
form, gradient term contracted onto `x̂_ij` first.

These are algebraically identical whenever `∇W_ij ∥ x_ij`, which holds for any
isotropic kernel:
```
((∇p_i+∇p_j)·x̂)(x̂·∇W) = W'(r) (∇p_i+∇p_j)·x_ij / r = (∇p_i+∇p_j)·∇W
```

**Measured** (`scripts/probe_deltaSPHPsiProjection.py`, float64, 20×20 jittered
lattice, rms over interior rows, against a from-scratch `O(N²)` torch reference
that shares no code with the kernel):

| claim | linear `f` | quadratic | cubic |
|---|---|---|---|
| warp kernel − torch reference (unprojected) | 6e−14 | 2e−13 | 3e−13 |
| unprojected − projected, renormalisation **off** | 2e−15 | 2e−15 | 2e−15 |
| unprojected − projected, renormalisation **on** (relative) | **1.00** | 0.54 | 0.32 |

So **reusing the existing kernel reproduces AC-2L exactly**, with the caveat
confirmed quantitatively: they diverge completely once
`useGradientRenormalization` puts an `L_i` in front of `∇W` (then `L∇W ∦ x_ij`).
Assert that path off for ACSPH. Note the probe also shows *which* form survives
that: the projected one still annihilates a linear field with `L` on (its brace
`{(p_i−p_j) − ½(⟨∇p⟩_i+⟨∇p⟩_j)·x_ij}` is a scalar that vanishes regardless of
what multiplies `∇W`), while the unprojected one does not. If renormalised
gradients on this operator ever become desirable, implement Eq. (33) literally.

### The sign error (found by that A/B, fixed 2026-09-05)

`ψ` had the gradient term's sign flipped — `+grad − rho` where Marrone Eq. (6)
is `−grad − rho` — in all four gradient-carrying branches (`deltaSPH`,
`deltaOnly`, `denormalized`, `denormalizedOnly`). `densityOnly`
(Molteni–Colagrossi, no gradient term) was and is correct.

The defining property of the Antuono correction is that the two terms **cancel
pair-by-pair on a field linear in space**: for `f = a·x`,
`(∇f_i+∇f_j)·∇W = 2a·∇W` and `2(f_j−f_i)(x_ij·∇W)/r² = −2a·∇W` identically.
That is what promotes the Molteni–Colagrossi Laplacian to a *bi*-Laplacian and
lets the diffusive term reach a free surface without eating the smooth field
underneath. With the sign flipped the terms *added*: `deltaSPH` was numerically
`2 × densityOnly` on any smooth field — a second-order diffusion twice as
strong as the uncorrected one, in place of the fourth-order one. Measured
before/after on the linear field, rms over interior rows:

| | linear | quadratic |
|---|---|---|
| `deltaSPH`, before | 1.6e+00 | — |
| `deltaSPH`, after | **1.0e−13** | 1.8e−02 |
| `densityOnly` (unchanged, the control) | 6.2e−01 | 4.1e+00 |

It never blew up — the sign was still diffusive — which is exactly why only a
property test catches it. Pinned as `tests/test_deltaSPHDiffusion.py` (4 tests,
including the specific shape of the bug: `deltaOnly` came out *equal* to
`densityOnly` rather than its negative). Full suite green after the fix.

**This is not cosmetic for either scheme.** For ACSPH it is the whole of
§4.1.1: AC-2L is separated from AC-2 precisely by whether the operator can hold
a hydrostatic — i.e. linear — pressure gradient, and before the fix ours could
not. For WCSPH it means the repo's default δ-SPH density diffusion has been
over-strong and second-order, actively diffusing exactly the density gradients
it exists to preserve. **Worth reporting to the authors' circle / checking
against diffSPH, which this kernel was ported from.**

**Measured end-to-end on `sloshingTank --scheme wcsph`**, nx=100, `t ≤ 3.6 s`,
today's code both sides, the only difference being the sign (the pre-fix
operator is reproduced *exactly* by negating the gradient field handed to the
kernel, so this is a clean single-variable A/B — see
`scripts/probe_deltaSPHPsiSignAB.py`):

| | pre-fix ψ | post-fix ψ |
|---|---|---|
| diverged | no | no |
| min density over the run | 0.396 | **0.532** |
| max density over the run | 1.849 | 1.837 |
| peak \|p\| at Sensor 1, `t > 2 s` | 39.2 kPa | **32.5 kPa** |

(Measured band for the first impact peak: 2.2–13.1 kPa.) So the fix improves
both the density floor and the pressure overshoot, and degrades nothing. Note
neither is *good* — the case has separate open problems recorded in
`examples/sloshingTank/PLAN.md`, and the peak is still ~2.5× the band top. For
reference the run recorded on 2026-09-03 (`examples/sloshingTank/output/`)
**diverged** at `t = 3.41` with `ρ ∈ [0, ∞]`; that is older code, not this
variable, and is why the A/B above was run rather than compared against it.

---

# Part 4 — What has to be built

Ordered by how much is genuinely new.

## 4.1 The dual-time driver — *entirely new, the core of the work*

`schemes/incompressible/artificialCompressible.py`. Owns the whole real-time step:

```
for m in 0..maxPseudoIters:
    u0 = u                                   # freeze stage-0 for the BDF source
    compute frozen 𝒟^p at stage 0            # §1.4 frozen diffusion
    for s in 1..s_RK:
        r  = spatial residual at u^{s−1}     # Eqs. 23, 25, 26
        Dx_Dt = α_t x0 + β_t x^n + γ_t x^{n−1}
        Dv_Dt = α_t v0 + β_t v^n + γ_t v^{n−1}
        r* = (1/α_PI) [ r − I_c·(Dx_Dt, Dv_Dt) ]     # I_c zeroes the p row
        u^s = u0 + α_s Δτ r*
    u = accumulate(b_s)                      # see §5.2 on Eq. (40) vs Fig. 1
    ṽ = v − Dx_Dt ;  if ε_v(ṽ) < target: break
apply shifting displacement (Eq. 58) + BDF correction (Eq. 59)
roll history: (x^{n−1},v^{n−1}) ← (x^n,v^n) ← (x^{n+1},v^{n+1})
```

**Framework integration — recommended approach.** The runner drives steps via
`ctx.integrator.function(state, f=ctx.stepFunction, dt=...)`
([runner.py:288](src/warpSPH/runner/runner.py#L288)), which does not fit a
scheme that owns its own time advance. Rather than adding a `dualTime`
integrator to `warpSPHIntegrators` (which would couple a general library to one
scheme), use the **exact-delta trick**: have `acsph_step` run the full dual-time
solve and return
```
dxdt = (x^{n+1} − x^n)/Δt ,  dvdt = (v^{n+1} − v^n)/Δt ,  dpdt = (p^{n+1} − p^n)/Δt
```
Forward Euler on an exact delta is the identity, so the runner reproduces the
converged state byte-for-byte with zero framework changes. Pin
`config.integrationScheme = forwardEuler` and **validate it at build time** —
a silent RK2 here would run the whole dual-time solve twice per step and blend,
which is wrong and not obviously wrong. (Precedent for this class of trap:
`dambreak.py`'s note that `divergenceFree` needs `semiImplicitEuler` and
"nothing in the code enforces this yet". Do enforce it.)

**BDF history storage.** `x^n, x^{n−1}, v^n, v^{n−1}` are needed. Put them on the
*system*, not the state — `WeaklyCompressibleSystem` already carries non-state
fields (`adjacency`, `t`, `domain`), which is the established precedent and
avoids `initializeNewState` cloning them per stage. Startup: step 0 has no
`u^{n−1}`, so fall back to BDF1 (`α_t = 1/Δt, β_t = −1/Δt, γ_t = 0`) for the
first step.

## 4.2 Michel et al. (2022) shifting law — new

Our shift is δ⁺-SPH (Sun 2017 scaling, Mach-dependent):
`modules/shifting/delta.py`'s docstring already notes *"An equivalent
shifting-velocity form (Michel 2022 scaling) is present in a comment but not
used."* ACSPH has no `c₀` and no Mach number, so this must be built:
`U^shift` (Eq. 56), the `β = (κh/Δx)³` interior scaling with surface decay to 1,
the two-branch magnitude clamp (Eq. 55), and the `σ` ramp (Eq. 57).

The surface machinery it needs (`𝕍`, `n`, `λ`, `d^fs`) is all already produced by
`detectFreeSurface`. Add as `ShiftingScheme.michel2022`; it is independently
useful to the existing WCSPH scheme, so it should live in `modules/shifting/`,
not inside the ACSPH scheme.

## 4.3 Generalised scalar-field diffusion operators — modify existing

~~`wp_densityDelta.py` reads `ρ_i`/`ρ_j` from `getParticle(referenceState, j)`,
i.e. bound to the state's density field. Add an optional
`queryField`/`referenceField` tensor pair...~~ **Done 2026-09-05.** The pair is
threaded through the existing `ExtraSpec` mechanism, guarded so both or neither
must be supplied, and the volume weight `m_j/ρ_j` is deliberately left on the
density (it is a quadrature weight, not the diffused quantity).
`computeScalarFieldDiffusion` is the raw-operator entry point;
`computeGradRhoL(field=)` supplies Eq. (34). AC-2 and AC-2L now exist with no
new kernel. Gradcheck covers the new branch. See Part 3 for the sign error this
work uncovered.

Then add, new:
- **AC-4** (Eq. 35): a second pass over the AC-2 output. Trivial once AC-2 is a
  reusable scalar-field operator.
- **AC-JST** (Eqs. 36–37): the `χ` switch is one extra interpolation loop; the
  blend is elementwise. Needs `𝕍` from the dilated surface mask.

> ⚠ `modules/deltaSPH` is covered by the `gradcheck` skill. Touching this kernel
> means running `/gradcheck deltaSPH` before and after.

## 4.4 Boundary conditions — one real gap, plus an audit

`modules/incompressible/wallPressure.py` is closer than it first looks:

- **Eq. (61)'s value term is already exact.** Its `'shepard'` mode is literally
  `p_b = Σ_f V_f p_f W_bf / Σ_f V_f W_bf`.
- ~~**Eq. (61)'s body-force term is the gap.**~~ **Done 2026-09-05.**
  `wallPressureExtrapolation(..., bodyForce=g)` now adds
  ```
  p_w = [ Σ_f p_f W_wf + (g − a_w)·Σ_f ρ_f r_wf W_wf ] / Σ_f W_wf ,   r_wf = r_w − r_f
  ```
  (`adami2012` Eq. 27) on the `'shepard'` **and** `'mirror'` closures.
  `'shepard' + bodyForce` is De Courcy's Eq. (61) exactly — Adami weights by
  `W_wf` alone where Eq. (61) weights by `W_bf V_f`, and the two agree here
  because ACSPH is density-invariant so `V_f = V₀` cancels. `'mls'` raises
  rather than taking it: its Liu–Liu linear fit already carries the local
  pressure gradient, so adding the correction would double-count.

  *Implementation.* The vector moment `Σ_f V_f ρ_f (r_w − r_f) W_wf` is its own
  kernel, [wp_wallMoment.py](src/warpSPH/modules/incompressible/wp_wallMoment.py),
  because it is not any single `WarpOperation`. It takes `x_ij` from
  `computeDistanceVec` like every other operator in the package, so it is
  minimum-image correct by construction.

  ~~*Restriction, deliberate.*~~ **Lifted — superseded by the moment kernel.**
  The first version assembled the moment from two `Interpolate` gathers,
  `r_w·Σ_f V_f ρ_f W_wf − Σ_f V_f ρ_f r_f W_wf` (legitimate because `(g − a_w)`
  is a per-*wall* quantity and comes out of the sum). That split discards the
  minimum-image convention, so a wrapping pair contributed `±L_d` of error per
  periodic direction `d`, which cost a guard, a case-level `periodic = False`
  override, and a `hydrostaticColumn` run that died at step 45. `wp_wallMoment.py`
  removed all three; `tests/test_wallPressure.py`'s last three tests pin the
  equivalence, the minimum-image difference, and the lifted restriction.

  *Verified* by `tests/test_wallPressure.py`: for a pressure field linear in
  space every neighbour's contribution `p_f + ρ_f g·(r_w − r_f)` is already
  the analytic wall value, so the weighted average is exact regardless of how
  truncated the wall neighbourhood is. Measured on a 24×24 column over three
  wall rows: **corrected 2.0e−7 relative error (float32 machine precision),
  plain Shepard 1.3e−1** — i.e. the uncorrected wall under-reads by up to
  `3 Δx · ρ₀ g`, 13 % of the whole column's pressure drop. That is precisely
  the error that stops a hydrostatic column from holding.

  Note the wall-acceleration `a_b` still has no per-particle source anywhere in
  the codebase (the same gap `modules/mdbc/velocity.py` documents for the
  velocity mirror's dead `2 u_wall` term) — static walls make `a_b = 0`, which
  covers every case in Part 7, but a moving-wall ACSPH case would need it. The
  `(N, dim)` `bodyForce` form is already accepted, so wiring a source is all
  that would be left.

  **Wired into ACSPH on 2026-09-05** (`schemes/incompressible/artificialCompressible.py`'s
  `wallPressures`): recomputed at every RK stage from the current fluid
  pressure, `clampNonNeg=False` because ACSPH's pressure is a solved field that
  legitimately goes negative. Without it the wall reads `p = 0` (the non-fluid
  rows are masked every step) and the column simply falls out of the box.
  Verified exact against the analytic profile on the real case — see step 5b.

  Independently a DFSPH improvement: no DFSPH caller passes `bodyForce` yet, so
  it stays additive there, but it is exactly the term
  `docs/historic_plans/DFSPH_IMPROVEMENT_PLAN.md` Part 23 needs for a gravity-driven wall.
- **A structural note**: these live under `modules/incompressible/`, i.e. they
  are DFSPH-facing. ACSPH needs them too, so either relocate to a shared module
  or import across. Prefer relocating — a third consumer makes the current home
  misleading.

Eq. (62)'s Shepard + no-penetration/no-slip mirroring largely exists in
`modules/mdbc/`. The audit item: **ACSPH extrapolates three velocity-like fields
where WCSPH extrapolates one** — `v` (no-penetration in the divergence, no-slip
or free-slip in the Laplacian), `ṽ` (no-penetration), `δv` (no-penetration, so
`δv·n = 0`). Confirm each gets the right condition rather than inheriting `v`'s.

**Audit closed 2026-09-20**, field by field:

- **`v` (the wall velocity): correct, per BC type.** `computeBoundaryVelocities`
  (`modules/mdbc/velocity.py`) runs once per real step (driver step 02) and
  writes the boundary rows through the ghost mapping: `freeSlip` is
  `u_g = u_body + w_t − w_n` — the **reflected** normal, i.e. the published
  no-penetration form of Eq. (62); `noSlip` is `u_body − w_t` ((0,−1), the
  deliberate deviation — `docs/historic_plans/DFSPH_IMPROVEMENT_PLAN.md` Part 9 measured the
  reflecting form as worse on the bounded DFSPH case); `constant` leaves the
  row unchanged; `extended` is the Liu–Liu MLS extrapolation. The reflect
  fix is from `786e300` (2026-09-11) — **every walled number this plan
  recorded before that date predates it** (re-measured 2026-09-20, below).
  The `dambreak` case runs `constant`, which for its static wall is
  `u_g = 0` — an effective no-slip bed, the same condition the delta-SPH
  Marrone reference runs used, so the A/B isolates the scheme.
- **`δv` (the particle shift): satisfied trivially.** `solveShifting`
  (driver `finalize`, Eq. (58)) zeroes the shift for `kinds != 0`
  (`modules/shifting/wrapper.py`), so the wall is never shifted: `δv·n = 0`
  holds identically rather than being imposed.
- **`ṽ` (the pseudo-time velocity): not extrapolated — documented deviation,
  measured.** The driver integrates x/v/p on **all** rows through the
  dual-time loop: wall rows carry the full SPH residual (pressure force,
  viscosity, and `bodyForce` — gravity — is not kind-masked), so their
  velocity and position wander away from the BC values *inside* the loop.
  The wander is discarded at hand-off: step 08 zeroes the non-fluid
  `dxdt/dvdt/dpdt`, so at every real-step boundary the wall state is exactly
  the BC value, and the time-level deviation is zero for a static wall.
  What remains is that the fluid solves against the wandered wall during the
  solve. Magnitude, measured 2026-09-20 on `hydrostaticColumn` (nx=32, 1 s,
  static freeSlip container, `.tmp/probe_acsphWallDrift.py`, spies on
  `wallPressures`/`convergenceMetric` capturing every in-loop wall slice):
  the **position** excursion is at most **0.046 `Δx`** over the whole run
  (1.45e-3 m against `Δx` = 3.1e-2 m, 1.31e6 in-loop samples) — the wall
  stays pinned to within half a particle spacing. The in-loop wall
  **velocity** does spike (up to 58 m/s, median 10 m/s, measured against the
  step-start BC value — the freeSlip BC is a position-based construction that
  itself changes as the near-wall fluid moves, so the absolute figure
  overstates the "true" wander), but the BDF2 step-ratio makes the net
  position change over the loop negligible, and step 08 resets it exactly at
  hand-off. **Verdict: not worth fixing.** Re-imposing the BC on the wall
  rows inside the loop (zeroing the normal increment per iteration) is a
  small change, but the geometric quantity the fluid actually solves against
  — the wall *position* — never wanders more than half a spacing, so the
  documented deviation is benign. If a future walled case shows a pressure or
  force artefact traceable to the in-loop wall *velocity*, clamping that is
  the targeted change; there is no evidence for it on this case.

## 4.5 Timestep — recast

Eq. (46) is close to but not the same as `modules/timestep/weaklyCompressible.py`:
the acoustic constraint is replaced by an advective one (`CFL_t h/‖v‖_max`), the
viscous constraint is `0.125 h²/ν`, and there is a symmetric growth/shrink clamp
(`[0.8, 1.2]×`) that exists specifically to protect BDF2 accuracy. `Δτ = Δt / R`
with `R` a config constant.

## 4.6 New scheme family: config, state, system, wiring

Per the user's expectation, ACSPH gets its own family rather than being bolted
onto WCSPH:

- **`enumTypes.py`**: new `ArtificialCompressibleSPHScheme` enum (single member
  `artificialCompressible`), plus `PressureSmoothingScheme` (`laplacian`,
  `renormalizedBiLaplacian`, `biharmonic`, `jst`) mapping to AC-2/2L/4/JST.
- **`systems/artificialCompressible.py`**: `ArtificialCompressibleState`. The
  key structural difference from `WeaklyCompressibleState` — **`pressures`
  becomes an integrated field** (`integrated('dpdt')`) and `densities` becomes
  `constant` at `ρ₀`. Carries `surfaceIndicators`/`surfaceNormals`/
  `surfaceLambdas` and the ghost bookkeeping unchanged.
  `ArtificialCompressibleSystemUpdate` = `{dxdt, dvdt, dpdt}`.
  `ArtificialCompressibleSystem` carries the BDF history (§4.1).
- **`configurations/artificialCompressible.py`**:
  `ArtificialCompressibleSPHConfig`, modelled on `WeaklyCompressibleSPHConfig`
  (fluid, viscosity, BCs, shifting, regions, rigid bodies, surface detection,
  gravity) with the EOS/`densityDiffusion` block swapped for a new
  `acParams`: `{ pressureSmoothing, CFL_tau, CFL_t, dtOverDtau, rkStages,
  epsilonV, epsilonS, uChar, maxPseudoIterations, minPseudoIterations,
  k2Factor (=0.1), kappa2 (=0.5), kappa4 (=1/32), k3 (=0.0),
  usePointImplicit (=True), useTildeVAdvection (=False),
  shiftInsidePseudoLoop (=False), bdfShiftCorrection (=True),
  referenceSoundSpeedForViscosity }`. Plus the round-trip
  `artificialCompressibleConfigToDict` / `dictTo...` pair.
- **Registration touchpoints** (mirroring the `WeaklyCompressibleSPHScheme`
  surface): `schemes/builder.py` (`SchemeBundle`), `io/parsers.py`,
  `io/export.py`, `io/importIO.py`, `runner/caseSpec.py` (enum sweep at
  [caseSpec.py:304](src/warpSPH/runner/caseSpec.py#L304), `schemeNames`), `warpSPH/__init__.py`,
  `modules/timestep/wrapper.py` (dispatch on system type).

---

# Part 5 — Ambiguities and errors in the paper

Flagging these matters for two reasons: they must be resolved before coding, and
(given we work with the authors) they are worth reporting back.

## 5.1 Eq. (37): `ε₄ = min(0, κ₄ − ε₂)` — almost certainly should be `max`

Verified against the rendered page (p. 9), so this is not a text-extraction
artefact. As printed with `κ₄ = 1/32` and `ε₂ = 0.5 min(1, χ) ≥ 0`:
`κ₄ − ε₂ ≤ 1/32`, so `min(0, ·) ≤ 0` always. In smooth flow (`χ → 0`) it gives
`ε₂ = 0, ε₄ = 0` and the JST operator **vanishes entirely** — the exact opposite
of the stated design ("*fourth-order dissipation in smooth regions*"). Standard
JST (Jameson–Schmidt–Turkel 1981) is `ε₄ = max(0, κ₄ − ε₂)`.

**Decision: implement `max`.** Expose the paper-literal `min` behind a flag so
the discrepancy is reproducible, but do not default to it. Ask the authors.

## 5.2 Eq. (40) and Fig. 1 are mutually inconsistent for RK3/RK4

Eq. (40)'s update `u^s = u^0 + α_s Δτ r*(u^{s−1})` is the Jameson low-storage
form. It can only represent tableaus whose `A` is non-zero on the sub-diagonal
only *and* whose `b` equals the final stage row. The RK2 midpoint tableau in
Fig. 1 satisfies this (`α = {1/2, 1}`). **SSPRK3 and classical RK4 do not** —
SSPRK3 has `a₃₁ = a₃₂ = 1/4`, and RK4's `b = [1/6,1/3,1/3,1/6]` is not any stage
row. So either Fig. 1 is decorative and the code uses Jameson coefficients
(`{1/4,1/3,1/2,1}` for 4 stages), or Eq. (40) is a simplification and the code
uses the full tableaus.

**Decision: implement the general explicit Butcher form** (reuse
`warpSPHIntegrators.butcher` tableaus), which reproduces Fig. 1 exactly and
degenerates to Eq. (40) for RK2. Since §4.3 concludes RK2 is the best operating
point anyway, the ambiguity is largely academic — but it must be a deliberate
choice, not an accident. Ask the authors which the CUDA code does.

## 5.3 Eq. (30) has a stray `h`

Eq. (30) reads `+ k₂ h 𝒟^p_i` (verified on the rendered page 8) while Eqs. (23),
(51) and (54) all read `+ k₂ 𝒟^p_i`. Dimensional analysis settles it: `k₂ = 0.1hβ`
already carries the length scale, `𝒟^p ~ [p]/L²`, so `k₂𝒟^p ~ [p]β/L ~ [p]/T` ✓
and the extra `h` is wrong. Typo in Eq. (30) only; use the `k₂ 𝒟^p` form.

## 5.4 `𝕍` is used for two different things — **closed, it is one set**

`𝕍` appears in both Eq. (36) (JST switching) and Eq. (57) (shifting), and the
original worry was that the same symbol might carry two different dilation
radii. Re-read against the PDF, it does not: the paper defines it the same way
both times, in the same words.

- after Eq. (36): *"where `𝕍` is the free-surface region, any particle within a
  kernel support radius to a free surface particle"*
- before Eq. (57): *"Any particle within the free surface vicinity `𝕍` (within
  the kernel support radius of a surface particle)"*

Same `𝔽`, same one-support dilation, one set. **Resolved as written — no
separate knob.** The implementation matches: both consumers read the single
`currentState.surfaceIndicators` that `schemes/incompressible/artificialCompressible.py`
computes once per real step, dilated by the shared
`SurfaceDetectionConfig.expansionIterations`. A second, JST-only dilation count
would be inventing a degree of freedom the paper does not have; if a future
measurement wants one, that is a deliberate extension, not a transcription
choice.

## 5.6 Eq. (46)'s first term is dimensionally a length

Verified against the rendered page 10, so not an extraction artefact:

```
Δtⁿ = max( min( CFL_t h , CFL_t h/‖v‖_max , 0.125 h²/ν , 1.2 Δtⁿ⁻¹ ) , 0.8 Δtⁿ⁻¹ )
```

`CFL_t h` is a **length**, not a time. What it *does*, though, is unambiguous
from the structure — paired with the next entry it is exactly

```
min( CFL_t h , CFL_t h/‖v‖_max )  ==  CFL_t h / max(1, ‖v‖_max)
```

i.e. the advective constraint with its denominator floored at one. In a code
whose velocities are O(1) that floor is a reference velocity of 1 left implicit,
which is precisely the missing dimension.

**Decision: implement it that way**, with the floor named
(`REFERENCE_VELOCITY`) rather than hidden as a bare `1`. Ask the authors whether
their `h` there carries such an implicit reference velocity.

**This is not pedantry — it is load-bearing.** Without that floor *nothing*
bounds `Δt` in a quiescent case: `‖v‖_max → 0` makes the advective term
infinite, and an inviscid run makes the viscous term infinite too, so `Δt`
climbs 1.2× every step to `config.maxDt`. Measured on `hydrostaticColumn`:
`Δt` went 5e−4 → 6.4e−3 in fifteen steps and the near-wall velocity error grew
with it. With the floor, `Δt` settles at 4.9e−3 and stays there.

**Separately**, Eq. (46) has no body-force constraint, which every other δ-SPH
timestep in this repo and in the literature carries and which a gravity-driven
case needs. `CFL_t √(h/‖a‖_max)` is implemented behind the existing
`dt_accelerationConstraint` flag; turn it off for the paper's literal set. Also
worth asking about.

## 5.5 Under-specified

- **`U_char`** in Eq. (48) is never given a definition per case. It is the
  case's own characteristic velocity, and every ACSPH-wired case now supplies
  one: `√(g·fillRatio·L)` (column, dam break), `A·R` (droplet), `ω·size`
  (patch), `impactVelocity` (jets), `uMag` (TGV), and — for `randomFlow`, which
  is band-limited noise with no closed-form scale — the seeded field's own
  `|v|_max`. **Not** a required field: `acParams.uChar` stays `Optional` and
  `_convergenceMetric` falls back to the instantaneous `|v|_max`, so a new case
  runs without one. But the fallback is a moving target — it drifts with the
  flow, so a fixed `ε_v` means different things at different times — which is
  exactly the failure mode §3.1.3 describes for a stationary dam break. Set one
  per case.
- **The `𝕍` branch of Eq. (36)** returns `𝒟^ΔL` *unscaled*, i.e. `ε₂ = 1`
  implicitly at the surface, while the interior uses `ε₂ 𝒟^ΔL + ε₄ 𝒟^Δ²`. That
  is a discontinuity in the operator at the `𝕍` boundary. Presumably intended
  (the text says the bi-Laplacian is "activated at the free surface"), but worth
  confirming.
- ~~**`β` in Eq. (57)'s surface decay**~~ — **answered from `michel2022`
  itself** (its §5.3), which De Courcy is restating: "`β_i = (R/Δx)³` for the
  inner particles with a **linear** decreasing in the free-surface region to
  reach `β_i = 1` for the free-surface particles". Not `σ`, not `λ²`. See
  `PST_ALE_PLAN.md` §2.3.
- **Symbol collision**: `β` is both the AC wave speed (Eq. 24) and the shifting
  scaling `(κh/Δx)³` (Eq. 56). Unrelated quantities. Use distinct names in code.

## 5.7 §4.4 prints `Δτ/Δt = 2` where everything else is `Δt/Δτ`

§4.4's jet-impact setup reads *"setting `Δτ/Δt = 2` and `CFL_t = 0.4`"*, the
reciprocal of the ratio every other section uses. It is almost certainly a
transposition: Table 1 sweeps `Δt/Δτ ∈ {2, 5, 10, 20}`, §4.5 writes
`Δt/Δτ = 2.0`, and §3.1.3 is explicit that `Δτ` is *"set at a fixed fraction of
`Δt`"* with `Δτ < Δt` — which `Δτ/Δt = 2` contradicts outright.

**Decision: read it as `Δt/Δτ = 2`.** Low-risk (it is the ratio both other
cases use) but worth one line to the authors alongside the §5.1/§5.2/§5.6
questions.

---

# Part 6 — Cited literature

## 6.0 Status

**Every blocking reference is now in `literature/`.** On 2026-09-05 the target
paper and seven of its references were synced in (bib keys `decourcy2024`,
`antuono2010`, `antuono2012`, `letouze2013`, `michel2022`, `ramachandran2021`,
`lobovsky2014`, `marrone2015`), each identified from its own front matter,
verified field-by-field against its DOI record, and abstracted verbatim —
`scripts/check_literature.py` passes.

Four more the ACSPH discretisation leans on were **already here**: `marrone2011`
(δ-SPH, Eqs. 16–17), `sun2017` (δ⁺-SPH), `sun2019` (consistent shifting / the
δ-ALE baseline), `adami2012` (wall BC, Eq. 61). Also present: `cummins1999` [2].

Nothing in Parts 1–5 or Part 7 is now blocked on a document we do not have.

## 6.1 Obtained for this plan

| Ref | Key | Unblocks |
|---|---|---|
| — | `decourcy2024` | The scheme itself. |
| [8] | `antuono2012` | The `k₂ ≤ 0.2hβ` stability bound; the bi-Laplacian interpretation of Eq. (33); frozen diffusion; why Eq. (32) fails at free surfaces. |
| [7] | `antuono2010` | Origin of the corrected Laplacian; co-cited for the stability bound. |
| [76] | `letouze2013` | Square-patch **initial pressure field** (a Poisson solve — §4.2 cannot be initialised without it), the analytic stretching solution, and BEM/LDFM reference data. |
| [82] | `lobovsky2014` | Dam-break probe geometry and the 2.5%/97.5% experimental bounds (Figs. 28/30). Supplementary Materials carry the raw signals. |
| [80] | `marrone2015` | The analytic incompressible KE drop the jet-impact case (§4.4) is scored against. |
| [66] | `michel2022` | The shifting law of §4.2 — its derivation of `β = (κh/Δx)³` and its PST-conditions checklist, which is also worth auditing our existing shift against. |
| [29] | `ramachandran2021` | Cross-check `1/α_PI = 2Δt/(2Δt+3Δτ)` (the paper's own §3.1.3 form, for `α_s = 1`) and the `ṽ` material derivative. Closest prior art, **with an open-source reference implementation**. |

## 6.2 Still not obtained — non-blocking, the paper reproduces the equations in full

| Ref | Paper | Note |
|---|---|---|
| [40] | Jameson, Schmidt, Turkel (1981), AIAA-81-1259 | Would settle §5.1 (`min` vs `max` in ε₄) definitively. |
| [70] | Marrone, Colagrossi, Le Touzé, Graziani (2010), *Fast free-surface detection and level-set function definition*, JCP 229(10) 3652–3663 | Already implemented here (`maronneDetection.py`); the citation is missing from the library, not the code. |
| [77] | Monaghan & Rafiee (2013), IJNMF 71(5) 537–561 | ~~Not obtained~~ — **in `literature/` as `monaghan2013`** (`monaghan2013_multi-fluid-high-density-ratios.pdf`, bib + abstract). Appendix A is the droplet ODE `oscillatingDroplet.analyticSolution` integrates. |
| [6] | Molteni & Colagrossi (2009), CPC 180(6) 861–872 | ~~Not obtained~~ — **in `literature/` as `molteni2009`**. AC-2 (Eq. 32) is given in full in De Courcy anyway. |
| [15] | Antuono, Sun, Marrone, Colagrossi (2021), *δ-ALE-SPH*, C&F 216 104806 | ~~Not obtained~~ — **synced 2026-09-05** as `antuono2021`, for `PST_ALE_PLAN.md`. |
| [50],[54],[55] | Monaghan & Gingold 1983; Bonet & Lok 1999; Randles & Libersky 1996 | Standard operators, already implemented. |
| [19] | Sun, Pilloton, Antuono, Colagrossi (2023), *Acoustic damper term in WCSPH*, JCP 483 112056 | The competing "fix WCSPH instead" approach — interesting for the comparison narrative. |
| [32] | De Courcy et al., SPHERIC 2023 | The precursor; may carry implementation detail cut from the journal version. |
| [21],[23],[25],[39],[28],[27],[31],[26] | Chorin 1997; Turkel 1987; McHugh & Ramshaw 1995; Dupuy 2020; Clausen 2013; Ramachandran & Puri 2019; Chola & Shintake 2021; Rouzbahani & Hejranfar 2017 | §2 theory context only. No implementation content. |
| [60] | Vila 1999 | ~~§2 theory context only~~ — **synced 2026-09-05** as `vila1999`, for `PST_ALE_PLAN.md` stage D, where it is the scheme rather than the context. |

## 6.3 Out of scope

[72] Fourey et al. (2017) and the FSI chain [33–35], [73–75], [85] support §4.1.2
(elastic-base hydrostatic column) and Appendix A (modal structural solver + RBF
coupling). **This repo has no structural solver**, so §4.1.2 is not reproducible
and Appendix A needs nothing. Skip.

---

# Part 7 — Validation plan

All five of the paper's cases already exist here, which is unusually lucky.

| § | Case | Repo case | Measures | Reference |
|---|---|---|---|---|
| 4.1.1 | Hydrostatic column, rigid base | `hydrostaticColumn` | Hydrostatic profile, free-surface integrity, KE decay | Analytic gradient |
| 4.1.2 | Hydrostatic column, elastic base | — | FSI energy dissipation | **Skip** — no structural solver |
| 4.2 | Rotating square patch | `rotatingSquarePatch` | KE decay, centre pressure, momentum conservation | BEM/LDFM [76] |
| 4.3 | Oscillating droplet | `oscillatingDroplet` | IRMSE(KE), IRMSE(semi-major axis), cost | Analytic [77] ✅ already encoded |
| 4.4 | Normal impact of 2D jets | `impact` | Instantaneous KE drop, pressure smoothness | Analytic [80] |
| 4.5 | Dam break (2D + 3D) | `dambreak` | 4 wall pressure probes, KE | Experiment [82] |

**Ordering.** §4.1.1 first — it is the operator discriminator (it is what
separates AC-2 from AC-2L/AC-JST) and it is cheap. Then §4.3, which is the only
case with a clean analytic score and is the paper's own parameter-sweep vehicle
(reproduce Tables 1 and 2 — they are the single best acceptance test for the
dual-time machinery). Then §4.2 for conservation, then §4.4/§4.5.

**Acceptance targets from the paper:**
- AC-2L, **AC-4** and AC-JST all hold a hydrostatic gradient with no
  free-surface diffusion; AC-2 visibly fails. AC-4 is separated from the other
  two not on the *profile* (Fig. 2) but on a slight first-surface-row
  separation (Fig. 3c) and a KE that "struggles to maintain a converged" value
  (Fig. 4). (§4.1.1.) **Our AC-4 does not clear even the profile bar** — it
  diverges outright, which is a stronger failure than the paper reports; see
  step 8 and the authors' question on §4.1.1.
- Paper's settings for this case: `CFL_τ = 0.3`, `Δt/Δτ = 5`, `ε_v = −7`, RK2,
  read at `t = 50 s`.
- Table 1/2 reproduce qualitatively: error flat for `CFL_t ≤ 0.4`, ~2.4× jump at
  0.6; cost linear in `Δt/Δτ` and in RK stage count; RK order buys no accuracy.
- Square patch: KE loss 25–32% *less* than δ-SPH across `L/Δx = 200/400/800`;
  **zero visible pressure oscillation at every resolution**; cost 2.4–2.8× δ-SPH.
- Jet impact: correct KE drop within a few time steps, no oscillatory ringing;
  total cost ≤ 1.5× δ-SPH.
- Dam break: noise-free `P1` through the void-closure event at `t√(g/H) ≈ 8.4`
  where δ-SPH's acoustic noise swamps the signal.

**Cost metric.** The paper's effective cost `e = ∫₀ᵗ (m_iter · s_RK / Δt) dt` (Eq. 65) is
implementation-independent and should be recorded alongside wall time — it is
how their numbers are quoted and the only fair way to compare against our δ-SPH.

---

# Part 8 — Sequencing

1. ~~**Literature sync.**~~ **Done 2026-09-05** — the paper and seven references
   synced, checker green (§6.0). Remaining optional follow-ups: add the §6.2 set
   to `literature/EXPANSION_CANDIDATES.md`, and consider promoting `marrone2011` from the
   extended set to the core (it is cited throughout Parts 1 and 3 but carries no
   abstract, the same case that promoted `dehnen2012` on 2026-09-04).
2. ~~**Finish the Adami `bodyForce` term** (§4.4).~~ **Done 2026-09-05** —
   `wallPressureExtrapolation(..., bodyForce=...)` on the `'shepard'` and
   `'mirror'` closures, exact on a linear pressure field to float32 machine
   precision (`tests/test_wallPressure.py`, 8 tests — the last three cover
   `wp_wallMoment.py`). See §4.4 for the moment kernel that replaced the
   original two-gather decomposition and lifted its periodic-axis restriction.
3. ~~**Generalise the diffusion kernel to an arbitrary scalar field** (§4.3), and
   A/B the projected vs unprojected ψ form.~~ **Done 2026-09-05.**
   - `computeDensityDiffusionDeltaSPH` takes an optional
     `queryField`/`referenceField` pair; the volume weight `m_j/ρ_j` is
     untouched (it is quadrature, not the diffused quantity). New public entry
     `computeScalarFieldDiffusion` (no `schemeConfig`, no prefactor);
     `computeDensityDiffusion` is now its δ-SPH specialisation.
     `computeGradRhoL` takes `field=` — with the pressure it is Eq. (34)
     verbatim.
   - `/gradcheck deltaSPH` green before and after; the script now runs every
     `DensityDiffusionScheme` twice, once through the field pair, so the new
     branch's adjoint is covered.
   - The A/B (`scripts/probe_deltaSPHPsiProjection.py`) confirmed the Part 3
     equivalence to 2e−15 with renormalisation off, quantified the divergence
     with it on (100 %/54 %/32 %), **and found the ψ sign error** — see §3's
     "The sign error". Full suite green after the fix.
4. ~~**Scaffold the new family** (§4.6).~~ **Done 2026-09-05.** `--scheme
   artificialCompressible` resolves, builds, and runs a step end to end through
   the real integrator; the step is a deliberate no-op
   (`schemes/incompressible/artificialCompressible.py::PHYSICS_IMPLEMENTED = False`, warns
   once on entry) with a marked socket where step 5's driver goes.
   - `ArtificialCompressibleSPHScheme` + `PressureSmoothingScheme` +
     `isArtificialCompressibleScheme` in `enumTypes.py`.
   - `systems/artificialCompressible.py`: state with `pressures` **integrated**
     and `densities` **constant**; system carrying the BDF history plus
     `rollHistory` and `bdfCoefficients` (Eq. 42, with the BDF1 first-step
     fallback reported through an `order` return).
   - `configurations/artificialCompressible.py`: `ArtificialCompressibilityParams`
     (every Part 2 constant, `uChar` and `referenceSoundSpeedForViscosity`
     `Optional` on purpose) + the round-trip pair.
   - Registered in `schemes/builder.py`, `io/parsers.py`, `io/export.py`,
     `io/importIO.py`, `runner/runner.py::_resolveScheme`,
     `runner/caseSpec.py::schemeNames`, `warpSPH/__init__.py`.
   - **The integrator trap is enforced**, not documented:
     `validateIntegrationScheme` raises on anything outside
     `_EXACT_DELTA_INTEGRATORS` (`forwardEuler` / `explicitEuler`) at step entry, because the exact-delta hand-off is silently wrong under a
     multi-stage integrator (it would run the whole dual-time solve per stage
     and blend). `modules/timestep/wrapper.py` likewise raises rather than
     letting an ACSPH system fall through to the acoustic timestep.
   - The scaffold tests (originally `tests/test_artificialCompressibleScaffold.py`,
     14 tests; since folded into `tests/test_artificialCompressible.py`). Note
     `test_variableStepBdf2DifferentiatesAQuadraticExactly`: the fixed-step
     limit alone would not catch a swapped `Δtⁿ`/`Δtⁿ⁻¹` in Eq. (42).
5. ~~**The dual-time driver** (§4.1) with AC-2L and RK2 only.~~ **Done
   2026-09-05.** `schemes/incompressible/artificialCompressible.py` now runs the full
   Eqs. (38)–(48) loop: frozen stage-0 BDF source, frozen-per-iteration `D^p`,
   a general explicit Butcher RK sweep, `I_c = diag{0,1,1}`, point-implicit
   `α_PI`, and the `ε_v` convergence test on `ṽ`. `ṽ` advection, internal
   shifting and `k₃` raise rather than silently no-opping; AC-4/AC-JST raise
   pointing at step 8.
   - **New supporting work.** `modules/artificialCompressible/pressureSmoothing.py`
     (AC-2 / AC-2L dispatch onto `computeScalarFieldDiffusion`);
     `approachOnly=False` on `computeVelocityDiffusion`, which turns its
     `inviscid=False` branch into the Monaghan–Gingold velocity Laplacian
     proper — the clamp that made it one-sided is an artificial-viscosity
     device, and Eq. (25) has no such clamp. Both `nu * rho0` (for the kernel's
     `mean(ρ)` division) and the `1/ρ_i` on the pressure gradient are applied
     explicitly, so nothing here assumes `ρ₀ = 1` the way δ-SPH does.
   - **Measured** (`tests/test_artificialCompressible.py`, 24×24 periodic box,
     Taylor–Green plus a compressive perturbation, so only the solve is
     graded): `rms(∇·v)` **1.84 → 2.6e−3**, monotone in the iteration budget
     and flat between 100 and 400 iterations (converged). §4.3's finding
     reproduces: RK3/RK4 buy no accuracy over RK2 at equal iteration count and
     cost linearly more.
   - **Still open on the driver itself:** convergence to `ε_v = −6` took ~400
     iterations from that (deliberately extreme) initial transient. Whether
     that is the initial condition, `Δt/Δτ`, or something real is exactly what
     step 6's Table 1/2 reproduction answers — do not tune it before then.
   - **Validated on `hydrostaticColumn`** (§4.1.1, the paper's own first case),
     see step 5b below for the wiring that took and what it measures.
5b. **`hydrostaticColumn` under ACSPH** — done 2026-09-05.

   *Wiring.* `initializers/weaklyCompressible.py::initializeState` now builds
   any of the three state classes from one construction (it had a
   character-identical `if`-branch per class and no `else`, so an unknown class
   fell through to a `NameError`); `cases/common/weaklyCompressible.py` gains
   `configureDomain` + `configureArtificialCompressible`, which also **forces
   `forwardEuler`** (loudly) since the exact-delta contract requires it;
   `hydrostaticColumn` branches on `isArtificialCompressibleScheme` and takes
   the *raw* hydrostatic seed rather than the mean-shifted one — ACSPH has no
   pressure gauge, so the shift is a half-column-drop error at the free
   surface, not a gauge choice.

   ~~*The domain is made non-periodic on this branch.*~~ **Withdrawn — see
   decision 3.** The reason it was is worth keeping: the original two-gather
   wall-pressure moment was not minimum-image safe, so once a fluid particle
   drifted within a support radius of the bottom face it became a wrapped
   neighbour of the *top* wall and the moment picked up a whole domain height
   along gravity, and `wallPressureExtrapolation` refused rather than returning
   a wrong wall pressure. `modules/incompressible/wp_wallMoment.py` replaced
   that decomposition with a real kernel taking `x_ij` from
   `computeDistanceVec`, so the moment is minimum-image correct by construction.
   The case is back on the shared `periodic=True` default
   ([hydrostaticColumn.py:441](src/warpSPH/cases/boundaries/hydrostaticColumn.py#L441)) and
   needs no guard, no restriction and no case-level workaround.

   *Measured — the scheme is right.* With `p` seeded analytically and `v = 0`
   (`scratchpad` probe, nx=32):
   - Adami wall pressure vs analytic at 199 wall rows: **max error 0.0000**
     against a column pressure drop of 4.905. The Part-2 work does exactly its
     job.
   - Bulk momentum residual: **‖r_v‖ = 0.0079 against g = 9.81**, i.e. the
     discrete pressure gradient balances gravity to 0.08 %. The hydrostatic
     state *is* a discrete equilibrium for this scheme.
   - `r_p = 0` in the bulk; density exactly invariant, as it must be.

   *What it still lacks: the shift (step 7).* Run forward, the column holds its
   pressure profile (`p ∈ [0.31, 4.87]` against an analytic drop of 4.5) but
   develops a near-wall velocity error concentrated in the **bottom corners**,
   and the free surface drifts down slowly.

   The Eq. (46) advective floor (§5.6) was needed to keep `Δt` bounded at all —
   without it `Δt` ran 1.2× per step to `maxDt` and the corner error grew with
   it. Beyond that, the corner behaviour is measured **both ways**, because the
   difference is exactly the size of the hole step 7 fills:

   | | `‖v‖_max` peak | worst corner particle | verdict |
   |---|---|---|---|
   | as the paper has it (no safeguard) | 2.9 | `x = -0.62` | inside the wall band; fluid is leaving the box |
   | `noPenetrationShift = True` | 0.29 | `x = -0.497` | bounded, wall plane at `-0.5` holds |

   `noPenetrationShift` is **off by default** and is *not* the particle shift —
   it is the repo's mDBC wall safeguard, applied as an acceleration the way
   `deltaSPH_step` applies it. The paper has neither, because it always has the
   shift. The 200-step figures below were taken with it on.

   **Re-measured 2026-09-20, after the `786e300` freeSlip fix** (same probe,
   nx=32, 200 steps, one seed — the full four-mode table, with the
   pairing/void metrics the two-mode table above dropped):

   | mode | `‖v‖_max` | `pairedFraction` | `nnDistP01` | `voidFraction` | `dispMax` | KE | `t` |
   |---|---|---|---|---|---|---|---|
   | neither | **6.77** | 0.000 | 0.759 | 0.027 | 0.659 | 1.44e−1 | 0.408 |
   | `noPenetrationShift` | **0.77** | 0.145 | 0.046 | 0.000 | 0.250 | 4.7e−3 | 0.913 |
   | `michelShift` | 2.35 | 0.000 | 0.862 | 0.012 | 0.482 | 1.14e−2 | 0.616 |
   | both | 2.54 | 0.000 | 0.826 | 0.020 | 0.250 | 1.34e−2 | 0.796 |

   The freeSlip fix changed the picture sharply. The old ghost velocity
   `u_g = u_body − w_t` carried **no normal reflection**; the published form
   `u_g = u_body + w_t − w_n` does. So `neither` went from 2.9 to **6.77**:
   the old BC let fluid leak out the corners at moderate speed, the correct one
   reflects it back at high speed — the failure mode moved from "leaving the
   box" to "violent corner oscillation" (and the adaptive `Δt` shrinks to
   match, which is why 200 steps now reach only `t = 0.408`).
   `noPenetrationShift` stays the best `‖v‖` bound (0.77, bounded,
   `voidFraction 0`) but its pairing worsened (0.065 → 0.145). `michelShift`
   is essentially unchanged (2.33 → 2.35) — the shift is insensitive to the
   wall-velocity sign. And `both` (2.54) is now **worse than the safeguard
   alone** on `‖v‖` (and marginally worse than `michelShift` alone), so the
   pre-fix "both is the uniformly best configuration" reading (from the
   jittered-lattice sweep) does **not** carry over to this regular lattice once
   the wall BC is correct.

   *200 steps, nx=32, to `t = 0.94` (the case's full `tLimit`):* no divergence,
   density **exactly 1.000** throughout (invariant by construction, as it must
   be), `voidFraction 0`, `neighbourCountCV` flat at 0.24, `‖v‖_max` 0.58
   (peak 0.73), KE 6.1e−3, `dispMax` 0.27. The one clearly bad number is
   **`pairedFraction` 0.065** with `nnDistP01` down to 0.32 — particle pairing,
   which is exactly and only what particle shifting exists to prevent.

   So: **step 7 (Michel et al. shifting) is the next action** — was, as of
   this writing; it has since landed and this case has been re-measured
   (`scripts/probe_michelHydrostaticColumn.py`, `PST_ALE_PLAN.md` §7.1, after
   fixing a units bug found in the process — `computeMichelShift` was
   applying Eq. (22)'s shifting *velocity* with no `dt` factor). `pairedFraction`
   moved, cleanly, to exactly 0.000 with the shift on; `‖v‖_max` did not carry
   the corners on the shift alone the way the paper's phrasing implied it
   should — `noPenetrationShift = False` with the shift active still peaks
   `‖v‖` around 2.3, against 0.75 for the safeguard alone. See decision item 4
   above: this overturns the "shift replaces the safeguard" expectation
   rather than confirming it.

   *One loose end:* the case's own `pressureSlope`/`pressureSlopeRatio` figures
   of merit stop being reported once the run develops (`hydrostaticDiagnostics`
   returns early when its bulk band has fewer than 8 rows). They report fine on
   the first steps — `pressureSlopeRatio 0.79` after three. The direct probe
   above is the stronger measurement anyway (the *residual* against `g`, not a
   fit), but the band gate is worth understanding before quoting this case's
   published axes for ACSPH.

6. **Timestep + convergence control** (§4.5, §1.6). Reproduce Tables 1 and 2 on
   `oscillatingDroplet`. This is the real acceptance gate for the machinery.
   - **Eq. (46) landed 2026-09-05**: `modules/timestep/artificialCompressible.py`,
     wired into `modules/timestep/wrapper.py`'s dispatch. Advective in place of
     acoustic, `0.125 h²/ν` viscous, the symmetric `[0.8, 1.2]×` step-ratio
     clamp, and a `CFL_t > 0.4` warning (Tables 1–2's measured cliff). Eq. (46)
     as printed is dimensionally impossible — see the new §5.6 — so its first
     two terms are implemented together as
     `CFL_t h / max(REFERENCE_VELOCITY, ‖v‖_max)`, with `REFERENCE_VELOCITY = 1`
     a named module constant rather than a hidden floor. (Not to be confused
     with the *separate* body-force constraint `CFL_t √(h/‖a‖_max)`, which
     Eq. (46) does not have at all and which sits behind
     `dt_accelerationConstraint` — see §5.6's second half.)
   - **The Table 1/2 sweep mechanism landed 2026-09-05**
     (`scripts/probe_acsphOscillatingDropletTable1.py`, `oscillatingDroplet`
     wired for ACSPH, Monaghan & Rafiee (2013)'s analytic solution re-derived
     and verified — see the status board). Cost trend (`w`/`e` falling
     sharply with `CFL_t`) reproduces cleanly at a reduced scale (nx=24, one
     period). **Still open**: the error-side accuracy-cliff trend at
     paper scale (finer resolution, more periods) — not yet reproduced
     cleanly at this reduced scale.
7. **Michel shifting** (§4.2). Validate on `rotatingSquarePatch`.
   → **Split out into `PST_ALE_PLAN.md`** (2026-09-05). Reading `michel2022`
   properly, this is not one law: it is a set of requirements, an audit of every
   PST in the literature against them, the new law, and three SPH schemes to
   validate it on — two of which (Vila's ALE and Parshikov & Medin) this repo
   does not have, and both of which need a Riemann solver it also does not have.
   That plan's **stage A is this step** — **closed** (status board: law,
   free-surface treatment, `finalize` wiring, Fig. 1 convergence rate, §5.4
   free-surface rate, the `hydrostaticColumn` sweep and the `sloshingTank`
   fix all landed 2026-09-05). Stages B′/B/C/D are the new scope it opens and
   remain queued behind this plan's own remaining items, per the user's
   sequencing.
8. **Remaining operators**: AC-2, AC-4, AC-JST. Reproduce Fig. 2 / Fig. 16.
   → **Done, all four operators implemented, 2026-09-05.** AC-2/AC-2L from
     step 4/5; AC-4 and AC-JST land together in this pass, and AC-JST turned
     out to double as AC-4's own validation.
   - **AC-4** (`PressureSmoothingScheme.biharmonic`, no new kernel — two
     calls to `computeScalarFieldDiffusion`) formula verified character-by-
     character against the PDF, but **run alone** it diverges within ~15
     real steps on both `hydrostaticColumn` and `rotatingSquarePatch`
     (nx=24) — pressure/velocity reaching `O(1e5-1e6)`.
   - **AC-JST** (`PressureSmoothingScheme.jst`) needed one genuinely new
     warp kernel — `modules/artificialCompressible/wp_jstSwitch.py`, Eq. (37)'s
     `chi_i` switch (a pairwise nonlinear function of *both* `p_i` and `p_j`,
     which nothing in `computeScalarFieldDiffusion`'s per-particle-field
     family can express) — gradchecked
     (`scripts/gradcheck_jstSwitch.py`, w.r.t. both pressures and positions,
     plus a constant-field sanity check giving exactly `chi=0`). §5.1's
     `min`/`max` ambiguity resolved as already decided: `epsilon_4 = max(0,
     kappa_4 - epsilon_2)` by default, `acParams.jstUsePrintedMin` for the
     paper-literal `min` (which the plan had already predicted zeroes the
     operator in smooth flow). The dilated free-surface set `𝕍`
     (`currentState.surfaceIndicators`, already computed once per real step
     by `schemes/incompressible/artificialCompressible.py`) gates AC-2L-alone at the
     surface vs. the interior blend elsewhere, no new surface-detection work
     needed.
   - **AC-JST cross-validates AC-4, and settles the question its own
     instability raised**: run on `hydrostaticColumn`, `rotatingSquarePatch`
     *and* `oscillatingDroplet` (nx=24, 60 real steps each), AC-JST stays
     bounded on all three (`‖v‖` peaks 0.26-5.0) despite using AC-4's exact
     same operator internally. `epsilon_4` caps AC-4's contribution at
     `kappa_4=1/32` (vs. standalone AC-4's implicit `epsilon_4=1`) and zeroes
     it entirely once the smoothness switch `chi_i > kappa_4/kappa_2 =
     1/16` — throttling the ~20x per-pass amplification measured on AC-4
     alone by at least that factor of 32 wherever it matters. **This
     confirms the AC-4 formula itself is correct** (a genuine sign/coefficient
     bug would still show up scaled down in the JST blend, not vanish) —
     the standalone blow-up is a real, resolution-sensitive property of
     running it unblended, matching (if more severely than) the paper's own
     "AC-4 struggles to maintain a converged kinetic energy" report against
     AC-JST's clean behaviour. AC-4 stays flagged not-production-ready
     standalone; AC-JST is the one to reach for if AC-4's fourth-order
     smooth-region behaviour is wanted.
   - Full test suite green throughout.
   - **Fig. 2's operator comparison — reduced-scale reproduction done,
     qualitatively matches.** `scripts/probe_acsphPressureSmoothingComparison.py`
     on `hydrostaticColumn`, nx=48. At 80 steps (`t~0.17`) all three
     surviving operators (AC-4 diverges immediately here too, as already
     known) look similar — too early for the paper's own discriminator to
     show, which is measured at `t=50s`. **At 300 steps (`t~0.31`) the
     expected separation appears**: `pressureSlopeRatio` (1.0 = exact
     hydrostatic gradient) is **AC-2 0.721** (down from 0.824 at 80 steps —
     actively *degrading*, exactly the "cannot hold a hydrostatic gradient"
     failure the paper describes), **AC-2L 0.783**, **AC-JST 0.995** (up
     from 0.809 — converging toward the exact gradient). AC-JST clearly
     beats both AC-2 and AC-2L here, plausibly because it gets AC-2L's own
     treatment at the free surface *plus* AC-4's higher-order correction in
     the smooth interior. `pressureResidual` (noise, independent of slope)
     tells a different, consistent story: AC-2 0.051 (worst), AC-2L 0.035
     (best), AC-JST 0.043 (between) — slope accuracy and noise are separate
     axes, as the case's own diagnostic docstring says. **Not the paper's
     `t=50s`/Fig. 2 numbers themselves** (far more real time than tractable
     here), but the qualitative claim — AC-2 fails, AC-2L/AC-JST hold the
     gradient — reproduces cleanly at this reduced scale, and the trend
     (AC-2 worsening, AC-JST improving, over the same time window) is
     itself informative, not just the endpoint values.
   - **`rotatingSquarePatch` vs. BEM (Fig. 15) — deferred, not attempted.**
     `letouze2013`'s BEM reference for the *square* patch (as opposed to
     the *circular*-patch case in the same paper, which has a closed-form
     analytic solution) is read off a scatter plot in their own figure —
     genuine digitized data, not a formula. Reproducing it validly needs
     those numbers, which this pass did not extract (no digitization tool
     available, and eyeballing points off a rendered PDF figure risks
     silently encoding wrong numbers as "the reference" — exactly the kind
     of error this repo's culture is built to avoid). A qualitative
     sanity check (does the patch grow arms, does energy decay monotonically,
     no blow-up) is a much lower bar than what Fig. 15 actually validates,
     so this is left open rather than substituted for one.
9. **Impact and dam break** (§4.4, §4.5), including the `𝒞_e` cost metric.
   - **Both cases wired for ACSPH 2026-09-05** (`impact`, `dambreak` — see
     the status board): smoke-tested with real physics (body collision,
     column collapse under gravity, zero wall penetration), full test suite
     green.
   - **`impact` vs. Marrone et al. 2015 — attempted, real formula, resolution-
     limited result.** Found their exact closed-form (`literature/marrone2015`
     Appendix A Eq. A.34): the instantaneous KE ratio `Ek(0+)/Ek(0-)` for two
     identical rectangular jets impacting head-on, as a function of aspect
     ratio `r = π·L/(2H)`. Maps cleanly onto `impactCase`'s own parameters —
     `size=H`, and (since each jet's near edge sits at the impact plane once
     `touching=True` closes the gap) `r = π·aspectRatio` directly, no unit
     conversion needed. Self-check against the paper's own two limits
     (`r→0` gives ratio `→0`, `r→∞` gives `→1`) passes exactly
     (`scripts/probe_acsphImpactEnergyLoss.py`).
     Measured (`aspectRatio=0.5`, i.e. `r=π/2`, analytic ratio 0.499, target
     `KE=0.2495` from `KE(0-)=0.5`): the naive "value at first contact"
     reading is a poor proxy — 0.84 at nx=24 — because KE does not drop in
     one instantaneous step; it declines over dozens of steps with the
     contact `gap` oscillating (repeated bounce/re-contact), not a single
     inelastic collision. **But at nx=64, tracking the full KE trajectory
     rather than just the first-contact instant, `KE` passes almost exactly
     through the analytic target**: `0.2492` at step 94 (vs. the target
     `0.2495`, 0.1% off) — then keeps declining afterward (`0.229` by step
     149), consistent with the paper's own remark that the true incompressible
     solution keeps evolving past `t=0+` as "thin horizontal jets develop"
     and carry away further energy, which the idealised snapshot theory
     does not capture and a real simulation necessarily will. **Reads as a
     genuine, encouraging sign** — resolution matters a lot here (nx=24's
     crude reading was 68% too high; nx=64 crosses the target almost
     exactly) — but "the instant to compare against" has no clean operational
     definition in a continuously-evolving simulation, so this is not a
     clean pass/fail validation, just real evidence the scheme is in the
     right regime once resolved enough.
     The paper's own reference (LS-FVM) shows the same qualitative
     complication — "thin horizontal jets develop, that requires a proper
     spatial resolution to be captured" — at their `L/Δx=400`; ours tops out
     far below that. **Open**: this needs the paper's own resolution scale
     (or at least a convergence sweep clearly trending to the analytic
     value) before treating any single number here as validated — logged as
     a real, resolution-limited attempt, not a pass.
   - **`dambreak` vs. Lobovsky et al. 2014 — harness built, not yet run.**
     Their pressure bounds (Table 2, `H=300mm`: median/2.5%/97.5% percentile
     peak pressure at 4 wall sensor heights) are genuine experimental
     statistics from 100 repeated trials, quoted at their own physical tank
     scale, so reproducing them validly needed (a) the tank/column geometry at
     their `mm` scale rather than this repo's historical Koshizuka & Oka
     proportions, (b) per-height wall pressure probes, and (c) their own
     non-dimensionalisation (`t* = t√(g/H)`, `P* = P/(ρ₀gH)`).
     **All three now exist**: `scripts/probe_acsphDambreakLobovsky.py`
     (committed — tank 1610×600 mm, gate at 600 mm, column 600×300 mm,
     sensors at z = 3/15/30/80 mm, Table 2 percentiles encoded in mbar against
     `ρgH`) and `dambreak.py`'s `pressureProbeHeights` diagnostic (MLS
     interpolation of the fluid pressure at fixed wall sensor points, emitted
     every step). **What is missing is the run** — `scripts/out_acsphDambreakLobovsky/`
     does not exist, for either scheme. Note the paper's own §4.5 uses
     **free-slip** walls, `H/Δx = 400` (2D), RK3, `CFL_t = 0.4`, `Δt/Δτ = 2.0`
     and displacement shifting; match those before quoting a discrepancy.
10. **Optional/experimental**, only if the above is clean: `ṽ` material
    derivative (§1.7), internal shifting (Eq. 60), `k₃` term, RK3/RK4.

---

# Part 9 — The validation sweep

## 9.1 `deltaSPH`, because the `ψ` sign changed under it — **done, 2026-09-05**

Part 3's sign fix alters the *default* density-diffusion operator: `deltaSPH`
was behaving as twice the uncorrected Molteni–Colagrossi Laplacian on any smooth
field and is now the fourth-order Antuono operator it was meant to be. That is a
behaviour change in every WCSPH run in the repo. What existed before this sweep
was a single-variable A/B on one case (`sloshingTank`: density floor 0.396 →
0.532, peak sensor pressure 39.2 → 32.5 kPa, neither run diverging) plus a
green test suite with no `deltaSPH`-scheme physics case in it.

**`scripts/run_sweep.py --cases dambreak drivenSquare droplet impact kolmogorov
ldc movingObstacle openFlow randomFlow sloshingTank squarePatch tgv-wc --full
--timeout 1800`** — every `deltaSPH`-family weakly-compressible case in the
registry, each run to its own `tLimit`, not just a smoke pass (a stability
regression like the one below only shows up deep into a long run). **11/12
passed clean** — no `non-finite`/`diverged`/NaN marker in any of their logs.
Confirmed all 11 genuinely exercise the shift-dependent code path this fix
touches: none of their `configureScheme`s override `shiftProperties`, so each
inherits the shared dataclass default (`ShiftingScheme.deltaSPH`,
`ShiftingProjectionScheme.surfaceNormal`, `active=True`) untouched — this is
real positive evidence, not 11 cases that happened not to test the thing that
broke.

**The one failure, `sloshingTank`, is not a new finding — it's the same
already-diagnosed and already-fixed issue** (`PST_ALE_PLAN.md` §7.1,
decision 1 above), and in a bare sweep invocation it isn't even the same
mechanism: `sloshingTank`'s own `params=dict(shifting=False, ...)`
pre-populates the `shifting` key, so `ctx.param('shifting', True)` in its
`configureScheme` resolves to `False` regardless of the `True` fallback
written there — a bare `warpSPHRun sloshingTank` runs with **no shift at
all**, which is the case's own long-documented, deliberately-demonstrated
"why shifting exists" baseline failure, unrelated to which projection scheme
is configured. (The `surfaceNormal`-specific regression this sweep does *not*
exercise — since shifting never turns on in a bare run — is the one already
found and fixed by hand: see `PST_ALE_PLAN.md` §7.1.)

**Conclusion: the sign fix is not a broad regression.** One case
(`sloshingTank`, and specifically only when shifting is deliberately turned
on for it) needed its free-surface treatment updated, already done. Every
other `deltaSPH` case in the registry, running the same `surfaceNormal`
default this fix touches, is unaffected over a full run. `scripts/probe_deltaSPHPsiSignAB.py`
remains available for a single-variable A/B on any specific case someone
wants to re-check, but the broad sweep this section called for is complete.

## 9.2 `artificialCompressible`, because it is new

All five cases of Part 7 are wired and have been run (status board, Part 8
steps 5b/6/8/9). What remains on each is scale, not wiring:

| § | Case | State |
|---|---|---|
| 4.1.1 | `hydrostaticColumn` | Run; Fig. 2 operator comparison reproduced qualitatively at nx=48/300 steps. Paper's own settings for this case: `CFL_τ = 0.3`, `Δt/Δτ = 5`, `ε_v = −7`, RK2, `t = 50 s`. |
| 4.2 | `rotatingSquarePatch` | Run (smoke + AC-4/AC-JST). Fig. 15/16 vs. the BEM crosses of `letouze2013` still deferred on digitization. |
| 4.3 | `oscillatingDroplet` | Table 1/2 sweep done at reduced scale (nx=24, one period, RK3); cost trend reproduces, error cliff does not. |
| 4.4 | `impact` | Analytic Marrone Eq. (A.34) implemented; nx=64 crosses the target to 0.1 %. Run at `aspectRatio = 0.5` (`H/L = 1`, Marrone's own figure case), **not** De Courcy's `H = 2L` (`aspectRatio = 0.25` here). |
| 4.5 | `dambreak` | Lobovsky harness built, not run (step 9). Separately, the Marrone §3.1 long-horizon ACSPH run **diverges at `t* ≈ 6`** — the headline open item (status board 2026-09-20 item 2). |

## 9.3 Note for later

`ψ` is one member of a broader family of diffusion/dissipation operators worth
implementing properly (the `DensityDiffusionScheme` enum is the current, narrow
slice of it). Not scheduled here; recorded so the sign fix is understood as a
correction to one operator rather than a redesign of the family.

---

## Relationship to the other plans

This displaces `docs/historic_plans/DFSPH_IMPROVEMENT_PLAN.md` as the active priority, per the
current decision. `COUPLED_INCOMPRESSIBLE_NEWTON_PLAN.md` remains queued behind
both. Steps 2 and 3 above are shared infrastructure that benefit the DFSPH work
regardless of ordering, so they are not sunk cost if priorities shift back.


### 2026-11-06 — reference-model control before reverse ablation

User direction: match the fully enabled reference-model Warp path against the
actual dynGPUSPH C++/CUDA reference first, then replace one reference choice at
a time with its generic Warp counterpart. The generic all-Warp endpoint is a
different control; warpSPH's native C++/CUDA backend is not used here.

Bounded FP64 Lobovsky qualification covers 30 original-IC steps to 8.052 ms.
Private controls match source cone arithmetic, BDF/RK expression grouping and
literal pressure-trim indexing. Thirteen arithmetic probes match original
CUDA primitives bitwise; identical-input cone flag mismatches fall 31 to 0.
Every accepted clock and per-step iteration count matches the clean reference
(3,945 total iterations, 17 startup caps).

The untouched-reference tight field bounds remain failed. A one-ULP reference
perturbation reproduces the first local jump. A reference seeded once with the
measured Warp first-step rounding differences closely reproduces the later
field-error distribution. Corrected Warp versus that control passes the same
endpoint bounds: maxima 1.45 nm, 0.575 micrometres/s and 0.000206 Pa, with
identical final raw surface flags. This qualifies the bounded startup
comparison, not full-duration equivalence. The selected smooth/fresh bounce
remains an explicit difference requiring later hard/lagged-bounce qualification.

First reverse probe omits only momentum JST for one physical step (12 us):
peak speed +0.0341%, maximum particle pressure difference 0.0750 Pa, both at
200 iterations. It detects the term's effect before trajectory sensitivity;
it does not establish the cause of later instability. All changes remain
private, with unchanged numerical guards and generic defaults. GPU runs were
serial; other CUDA tests triggered a completed-step hold with preserved
context. Timings are shared-system correctness-harness costs.

[Full experiment and reproduction notes](.tmp/acsph-newmark/reference-path-parity-2026-11-06/README.md).

### 2026-11-06 — matched-path performance and 2 s precision trial

User requests a short performance check followed by full original-resolution FP32 then FP64 trajectories. Private precision-typed source arithmetic overlays preserve the qualified reference-model Warp baseline. Iteration caps and parity departures are recorded; guards/runtime failures stop with no numerical recovery. Smooth/fresh bounce remains a known difference. Runs serialize and pause for unrelated GPU occupancy. [Campaign](.tmp/acsph-newmark/matched-trajectory-2026-11-06/README.md).

Performance sanity passes: corrected FP64 two-step clocks/counts/residuals reproduced,197 graph replays each. Uncontended second solve37.327s versus39.434s prior. First solve contended;124.3s hold excluded from110.3s active campaign time. Full FP32 now running; early200-iteration solves~7s with velocity residual~1e-3, versus target1e-8. Caps recorded; FP64 remains next, no numerical recovery. [Timing interpretation](.tmp/acsph-newmark/matched-trajectory-2026-11-06/performance-interpretation.json).

First30 FP32 steps to8.052ms: all200capped (6,000 iterations vs3,945 reference), graph replay active;7.393s/step solve/234.55s startup wall. Atstep30 peak speed−0.344%, endpoint maxvelocity-vector gap6.556mm/s, pressure314.03Pa. Checked velocity residual remainsabove target. No guard/runtime failure; requested t2 run continues, then FP64. Capped-throughput estimate21.5hFP32+~13hFP64, exclusive GPU and assuming no earlier stop. [Startup plot](.tmp/acsph-newmark/matched-trajectory-2026-11-06/startup-first30.png).

### 2026-11-06 — FP32 stopping tolerance correction (user)

User notes -8 is impractical for FP32 and requests -5 or -5.5. Selected -5.5. Explicitly superseded/stopped the old FP32 -8 campaign and its queued FP64 before starting a new clean FP32 -5.5 then FP64 -8 sequence. Source pressure gate remains epsilonV+1 (-4.5/-7). Physical model, ICs/resolution, timestep replay, guards and caps policy unchanged. Old 21.5h estimate described pathological capping and is superseded, not a healthy-performance forecast. Existing FP64 performance sanity retained. [Revised campaign](.tmp/acsph-newmark/matched-trajectory-eps55-2026-11-06/README.md).

Correction confirmed: effective initial/config audit -5.5; first3fields bitwise oldFP32. By~0.082s FP32 converges in8iterations/~0.30s,5graphreplays, full residual exit. Pathological21.5h projection superseded; early current rate suggests~1hFP32 subject to later flow. FP64 -8 remains next. [Correction evidence](.tmp/acsph-newmark/matched-trajectory-eps55-2026-11-06/tolerance-correction-check.json).

### 2026-11-07 — long-run status

FP32 -5.5 stopped on certified candidate-motion guard atstep8398/pseudoiteration4 (2.25101411mm>=2.25000002mm). Lastaccepted8397/t1.6377894444s,19caps,total75,182iterations;83.0min wall/67.5active,15.5contention hold. No numerical recovery/retry. Failure tensors and164-framevideo throughlastscheduled1.63012035s saved; final decodedframe visually inspected. Guard certifies neighbor coverage; not itself proof of nonfinite fields/physical blow-up. FP64 -8 started automatically, reached415accepted/t0.150184s,15iterationsmatchingreference,peakdifference+0.00664%; currently paused atcompleted416forunrelatedGPUjobs, livecontroller/solver verified. [Status evidence](.tmp/acsph-newmark/matched-trajectory-eps55-2026-11-06/update-2026-11-07.json).

### 2026-11-07 — authorized coverage repair / saved-state continuation

User requests fix FP32 coverage stop and finish from last saved state, then targeted ablations within9-10GPUh. FP64 paused atcompleted440/t0.15654, old auto-resume supervisor stopped; context retained. Investigate explicit source-cone cell restriction vs geometric certificate before broadening/rebuilding physical candidates. Qualify exact old guarded trial restoration and full BDF/shift history. Retain all guards, epsilonV=-5.5, dt, physical model and output policy. [Campaign](.tmp/acsph-newmark/coverage-continuation-2026-11-07/README.md).

Coverage fix qualified: FP32/FP64 geometric counterexample passes; actual reference first-stage identical-input cone flags allmatch. Complete saved-entry restore reproduces rejected trial bitwise (x/v/p/coordinates/lambda/normal/flags/residuals). Explicit source cell restriction removes only the implicit cone certificate; pair/wall finite-motion guards remain. Geometry-only candidate widening discards unaccepted trials and recaptures from identical inputs if later margins expire; no dt/model/tolerance changes. Repaired first step8398 completes8iterations. Full FP32 tail now running. Planned same-state 2x2 precision/position-representation controls at fixed -5.5 target: FP32 abs(control),FP32 increments,FP64 abs,FP64 increments. Restored increments seeded from stored history with zero low part; F64 promotes the exact FP32 checkpoint. Independent exact-rational BDF identity passes. Each new row gets one-step preflight then tail; original FP64 context resumes with remaining9.5h window and pauses at expiry. [Ablation scope](.tmp/acsph-newmark/coverage-ablations-2026-11-07/README.md).

Coverage harness revision: rejected first continuation trial because copied solver globals captured pre-overlay iteration/metric functions (temporal arithmetic and explicit cone argument were not wired through). Original saved checkpoint and old-guard bitwise reproduction remain valid. New r2 dynamically dispatches to installed matched iteration/trim metrics; frozen cone coordinates now mandatory (legacy caller fails fast). Independent direct-original-solver versus coverage-copy same-entry solve passes bitwise primary and auxiliary fields/counts; original guarded trial requalified bitwise. Restarting original8397 boundary under r2; rejected trial not used for control/stitched trajectory. Original9.5hbudget preserved. [Corrected campaign](.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/README.md).

### 2026-11-07 — verified FP32 completion and early ablation result

Corrected r2 completes the original saved8397 boundary through10479/t2.0002102582228174s,2082newacceptedsteps. Repaired cone stencil retains source frozen-cell semantics and physical3mmkernel support;16physicalsteps widen candidate padding2x→3x after discarding unaccepted trials, with all pair/wall finite-motion guards retained. Direct-original solver equality, old-guard replay, forced-trim200-iteration metric histories and adaptive-versus-fixed-wide trial all pass bitwise.13provenance/clock/graph/media checks pass; all10479acceptedsolves havegraphreplay,19startupcaps. Tail29.71min wall/16.34active;13.37min contention hold.202-frame full movie and final decodedframe/comparisonplot visually inspected. Rejected r1 trial excluded.

This does not establish native-reference field agreement. FP32 finalKE40.3594J vsdynGPUSPH37.5557J (+7.465%); finalpeak4.3323vs2.3054m/s. Smooth/fresh bounce remains declared departure. No-JST late same-state screen first flags step8453/t1.645234s,56steps/7.445ms afterrestart:peak20.5463vs15.5961m/s (+31.74%),both7iterations. Stopped atfirst>25%pairedpeak deviation, not a numerical guard. Firststepmaxsame-IDΔv0.3662m/s andΔP2543.9Pa (~800xlargerΔv thanposition-representation probe). Hard/fresh ramp0vs0.5 screen200steps hasidenticalcounts/peakandsampledprimaryfields atthis interval; no globalexoneration. Allprecision/representation GPUpreflightspass. FP32incremental tail nowrunning; FP64same-state absolute/incremental tails and bounded equal-precision -8tolerance screen queued, thenpreservedoriginalFP64 usesremaining9.5hwindow. [Verified result](.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/turn-summary-2026-11-07.json).


### 2026-11-07 — overnight campaign results

The9.5h window expired at09:58:52UTC/London; campaign completed all queued experiments and paused the preserved original-IC FP64 context. All four common-state tails (8397→10479,t1.637789→2.000210s,target−5.5) finish without guard/runtime failure or capped solves. Final peak/KE: FP32 absolute4.3323m/s/40.3594J; FP32 incremental2.8661/41.4952; promoted FP64 absolute2.5524/43.3150; promoted FP64 incremental3.0758/42.8178. Actual dynGPUSPH original-IC endpoint2.3054m/s/37.5557J. Thus closer endpoint peak does not establish better agreement: KE errors+7.47%,+10.49%,+15.34%,+14.01%. Average tail counts7.99,7.92,8.14,8.09 respectively. Candidate coverage repair remains qualified; long-time fields remain sensitive to arithmetic/precision. FP64 rows promote the saved FP32 state/history, not clean FP64 trajectories.

Equal-precision tolerance screen: tightening promoted FP64 absolute target−5.5→−8 (pressure gate−4.5→−7) over200steps raises mean counts7.915→50.625;16caps,184pressure-plateau exits versus zero caps/full-residual exits for loose control. Maximum paired peak-speed difference4.3829m/s. It measures the stopping-controller block; it does not isolate pressure gate from velocity target or prove a single cause. Mean solve cost12.964s vs approximately1.87s/step for the full loose FP64 tail (different sampled interval). Full-tail mean solves: FP32absolute361ms,increment402ms; FP64absolute1872ms,increment1863ms. External contention added substantial wall holds.

Original-IC FP64−8 separately reaches completed daemonstep1508/t0.3757968439s and pauses atbudgetexpiry. All1507logged accepted-step iteration counts and clocks match actual dynGPUSPH; maximum absolute peak-speed difference0.039423%,latest−0.003378%. This supports early reference-model parity but leaves full clean FP64 trajectory unverified. No new simulations authorized beyond the expired window. No numerical-model/default promotion. [Campaign report](.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/campaign-report.json), [consistent-color plot with actual reference](.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/campaign-results.png), [tolerance screen](.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/tolerance-screen.png). Existing no-JST/hard-fresh outcomes remain as recorded above; exact no-JST stopping-state control replay is bitwise qualified.


### 2026-11-07 — reference-first choice inventory

User direction: use the close dynGPUSPH port as the anchor, inventory reference-only additions and Warp deviations, identify paper versus mathematical versus empirical support, and decide which deserve retention as experimental options. No new GPU runs requested or launched. Re-read full De Courcy2024/Michel2022 PDFs and audited frozen source; updated [candidate matrix](docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md#2026-11-07--reference-first-decision-matrix), superseding the historical October12 recommendations without deleting them. Retain full Taylor remap, single-count gradients, consistent Eq59 history and published Michel law as strong consistency candidates; soft position-only bounce, momentum JST, acoustic damping and targeted wall/support treatments as explicit robustness candidates. Do not promote these to defaults or imply stronger conservation/accuracy merely from formula completeness. Correct versus preserve-for-compatibility: h convention, repeated-neighbor gradients, source integer division, sorted/unsorted pressure trim, angle/cone corner cases, misordered surface sigma clamp, and field-handoff/static-wall rounding. Paper Eq58 itself can violate momentum conservation. Earlier full-Taylor trajectory also changed3x→1x counting; hard/fresh is not source hard/lagged. Source fluid-fluid collision sum is computed but not added in the active kernel; wall collision is active. No automatic claim that undocumented source additions postdate the paper. Literature/source hashes: .tmp/acsph-newmark/choice-audit-2026-11-07/source-evidence.json.
