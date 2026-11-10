# ACSPH scheme refactor: modules, fused kernels, one graph per step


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

The main hydrostatic sensitivity is traced to the inherited source cone quirk,
not cured by normal-sum compensation. The external source's `abs(cosine)<1`
excludes a forward neighbor at exactly cosine=1. In six saved-input probes,
CPU emulation of CUDA's FMA/normalization matches both native GPU decisions on
all 52 changed rows. All 52 require the angular precision change and have a
source cosine=1 rejection; changing only the distance predicate explains none.
This attribution is specific to these saved probes, not every future state.

Existing Q1a/N5 robust normalization/clamped-acos includes the collinear forward
neighbor in FP32. It exactly reproduces the cone-only FP64 intervention through
all 509 TGV and 1052 Marrone numerical histories and final state/BDF/auxiliary
fields. Hydrostatic differs from step 2 but ends at 0.315 versus 0.314 mm/s. Whole
FP64 retains the literal source quirk, explaining why it need not match this
repair. Full double is a directional comparator, not an accuracy oracle.

| Path / purpose | Hydrostatic RMS at 4 s (mm/s) | TGV pressure L2 at 5 s | Marrone peak speed (m/s) | Marrone floor pressure p99 at 2.45 s |
|---|---:|---:|---:|---:|
| All FP32 — control | 3.035 | 6.2156% | 9.480 | 9.702 |
| All FP64 — control | 1.772 | 6.2155% | 7.029 | 2.812 |
| Moment/normal FP64 — arithmetic diagnostic | 2.959 | 6.2023% | 5.660 | 2.696 |
| Pressure reconstruction FP64 — arithmetic diagnostic | 3.103 | 6.2103% | 6.004 | 3.106 |
| Cone FP64 — arithmetic diagnostic | 0.314 | 6.2156% | 5.759 | 3.934 |
| Compensated normal FP32 — arithmetic candidate | 3.131 | 6.2156% | 5.650 | 3.772 |
| Normalized cone FP32 — existing Q1a/N5 quirk repair | 0.315 | 6.2156% | 5.759 | 3.934 |

All cases use the same saved physical initial fields, fresh histories, matched
actual viscosity, adaptive actual-max/post-remap clock and −5.5/−4.5 targets.
All 21 fresh primary runs (including source/full-double controls) reach 4 / 5 / 2.45 s,
with graph replay, no poststartup caps or recorded penetration. Pressure numbers
use solver rho0=1; floor band is fluid within 2dx above the floor and |x|<1.5m.
The bundled surface-FP64 result remains separately retained (hydro 1.612 mm/s,
Marrone peak 10.930 m/s and pressure 240.32 at that speed peak).

The FP32 cone repair reduces hydrostatic integrated KE 97.0% relative to source.
In Marrone, integrated KE changes +0.367% and final K+PE +2.78%; its first paired
speed flag remains at 1.962018 s (3.895 versus 2.942 m/s). Its pressure min/max at its
own peak-speed state are −8.32 / 56.05, versus source −16.71 / 70.49 and full-double
−9.68 / 76.96. These are not guaranteed run-wide pressure extrema. Endpoint fluid
velocity RMS distance to full-double is 0.650 m/s, versus source 0.608 m/s: lower
peaks/pressure tails do not imply convergence of the collapse trajectory.
No new hard guard or bulk energy-growth failure is observed. TGV pressure error
remains about 6.22%; this repair does not resolve that shared discrepancy.

Normal-sum compensation is a separate, optional local arithmetic candidate.
It removes 730 / 564 initial false normals in hydro/Marrone against the fixed-input
double operator, and reduces raw-normal error in saved later states. It changes
no matrix, pressure reconstruction or threshold. It leaves hydrostatic RMS at
3.131 mm/s, and its pressure minimum at its own Marrone peak is −23.71; retain the
local cancellation repair as diagnostic evidence, without a general adoption
verdict. The implementation target remains FP32 throughout.

Validation: 25 CUDA checks pass, including a direct forward-axis cone regression,
centrosymmetric zero-normal,
partial-output isolation and raw-observer identity; 15 CPU contract checks pass
with two CUDA-only skips. Fresh FP32 source controls
reproduce all 2217 original numerical histories and final state/BDF/auxiliary
fields bitwise. Same-policy FP64 observation continuations reproduce 1,141 histories
bitwise, including the 1 s transition and first flag; five extrema continuations
reproduce 377 histories and next complete states bitwise. First flags and actual
peak-speed states are complete checkpoints, not particle-only snapshots. Videos
include all-FP64: exact shared times for hydro/TGV, at most 2.56 ms panel spread for
Marrone, no field interpolation. Every encoded frame is decoded and checked.
Historical paused FP64 numerical journals remain unchanged.

Diagnostic evolution/output costs (conversion/video/checkpoints included; not
isolated performance benchmarks):

| Path | Hydrostatic s (ms/step) | TGV s (ms/step) | Marrone s (ms/step) |
|---|---:|---:|---:|
| All FP32 — control | 50.35 (77.95) | 70.52 (138.55) | 51.53 (48.53) |
| All FP64 — control | 141.76 (219.44) | 246.41 (484.11) | 94.93 (89.38) |
| Moment/normal FP64 — arithmetic diagnostic | 58.26 (90.18) | 87.34 (171.60) | 53.56 (50.96) |
| Pressure reconstruction FP64 — arithmetic diagnostic | 58.31 (90.26) | 88.33 (173.54) | 55.27 (52.54) |
| Cone FP64 — arithmetic diagnostic | 54.42 (84.24) | 73.72 (144.82) | 52.29 (49.70) |
| Compensated normal FP32 — arithmetic candidate | 50.43 (78.07) | 70.26 (138.03) | 51.26 (48.78) |
| Normalized cone FP32 — existing Q1a/N5 quirk repair | 52.49 (81.26) | 70.29 (138.10) | 51.32 (48.79) |

Evidence: ignored
`.tmp/acsph-newmark/native-primal-2026-11-09/surface-arithmetic-v15-2026-11-10/`,
especially comparison.json,
cone-predicate-audit.json, cone-policy-equivalence.json, source-verification.json,
fixed-input/, extrema-verification.json, peak-state-fields.json and
comparison-videos/. Frozen v14 oracle preserved; v15 runtime/source/binary hashes
are retained. Executed observation schedules and exact restart checks are
retained with the evidence. No numerical control changed during any run.

Verdict: Q1a/N5 passes the local geometry proof and this three-case completion
screen, with Marrone trajectory flags retained. It is not a default change or
full category qualification. Previous rejected geometry combinations remain
rejected. Next: full supported fluid-row and combination checks before selecting
the repaired cone; only then a combined-candidate FP64 qualification. The local
RC-05 periodic wrapping repair remains separate. Future comparisons include a
full-FP64 control; tightening tolerances to −8 is a separate experiment.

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

## Current execution plan — 2026-11-07

**November9 matched-viscosity fluid row:** seven endpoints in both best Warp
FP32 and actual external FP64. Wedge has26/234poststartup caps despite quiet
fields; no full convergence qualification or numerical-default promotion.
Active seven-case totals15.82/20.96min include setup/diagnostics/video and differ
in clocks, iterations and precision; they are not fixed-workload speedups or the
320,000-particle Lobovsky target. Explicit viscosity and forcing-restart controls
are maintained;17focused tests and a ten-step bitwise restart gate pass.
Original numerical native objects and frozen oracles remain intact. Result/video:
`fluid-matrix-matched-viscosity-2026-11-08/SUMMARY.md` under the ignored run root.

**November8 hydrostatic comparison:** equal-viscosity actual native finishes4s/
670steps with no flags/caps/penetration. Bulk vorticity gap5.36→1.30; KE ratio
11.81→2.69 after matching nu0. Exact IC/native-clock/input/library gates pass.
New native66.12s/98.68ms perstep versus old62.70s/93.58ms; more iterations,
not a fixed-workload performance regression/qualification. No solver/default
change; frozen oracle and paused FP64 preserved. See hydrostatic-viscosity-match-
2026-11-08/SUMMARY.md under the ignored run root.

**November8 shared-input trace:** read-only native170step/11state exact gate
passes. Momentum kernels agree in FP64 to2.97e-13m/s² after matching effective
viscosity; old native wedge/column comparisons accidentally retained alpha=.01
and were more viscous than Warp. Their cost/circulation ratios do not establish
a matched-model gap. Fresh equal-viscosity native wedge completes4s with KE4.06×Warp and243late
caps; old quieter-native comparison reverses. Reusable input audit added; existing Lobovsky coefficient mapping/defaults remain unchanged.

**November8 causal batch:** pressure/shift consistency is localized; independent
force sums and exact replay pass, but no new accuracy candidate is promoted.
Only maintained code repair is explicit startup-dt precedence (3CPU setup checks).
Wedge control38.35s/75.05ms per step; changed model/clock observations are not
matched-work speedups. Full-resolution performance target remains unchanged.
See wedge-circulation-causality-2026-11-08/SUMMARY.md under the ignored run root.

**November8 external/controller check:** dynGPUSPH wedge4.002s retains243caps
and residual circulation; its KE is17×lower than selected Warp. T8 velocity-only
combined sampling is held after a fresh step8newcap. Source4s remains exact511
histories/48tensors; same failed input caps200under both controllers with identical
physical fields. New option remains explicit, never a source/default speedup.
Observed source38.39s/75.12ms per step versus external397.25s/748.11ms includes
different iteration counts/models and frontend/video. Current numerical report:
`.tmp/acsph-newmark/wedge-reference-circulation-2026-11-08/SUMMARY.md`.

**November 8 wedge follow-up:** unchanged FP32 observation reaches4s/511steps
with no late caps;8trim exits and residual circulation remain. Exact restart and
frozen-input controls pass. Same-input FP64 still takes39/trimmed versus40FP32;
last-stage versus combined-state residual sampling is the next numerical question.
This does not alter source-equivalent performance controls or qualify a controller.

**November 8 cross-case screen:** compensated FP32 positions plus stable solver
geometry complete five matrix endpoints; Marrone flags a local speed outlier and
the wedge flags 40 versus 12 iterations. Sloshing reaches 7 s but retains two
late trimmed exits and a 156-iteration full solve. This is numerical evidence,
not full-resolution performance qualification; see ACSPH_PLAN.md's current table.

**November8 numerical arithmetic result:** stable periodic pair differences remove
the captured quiet FP32 floor without FP64 physical operators (112/trimmed→11/full).
Fresh4s enabled/raw-off screens and exact source controls are complete; both stable
rows meet full targets after startup. This numerical-repair candidate is tracked
in ACSPH_PLAN.md. Existing performance-control/oracle behavior remains source mode;
observed hydrostatic costs are not a new full-resolution performance qualification.

**November8 arithmetic/limiter isolation:** the extended explicit switches retain
an exact48tensor/646row original-IC source control. The limiter-only4s candidate
is numerically convergent but leaves growing residual motion. Local FP64 pressure
summation prototypes add a traversal and only partially reduce the frozen slow
solve; they are diagnostics, not retained speedups. Hydrostatic observed costs
89.88s control/85.48s candidate include output and do not establish a performance
improvement. Full results and remaining arithmetic work are at the top of ACSPH_PLAN.md.

**November8repeat timing:** cache-only control reaches2s with all67tensorbits
and11038numerical controller rows exactly equal to the adaptive control. Mean
solve119.15ms stays near118.30ms, while total active cost rises38.10→50.54min
(207.11→274.74ms/step). Extra observed cost is outside the measured solve;
frontend/setup/output and host contention need separate attribution. This is
not a demonstrated numerical or kernel regression and not a3×active-cost win.
Existing accepted-step timestamps also show the extra outside-solve cost on
ordinary steps, not only at the10-step plotting cadence. Median outside-solve
interval:69.9→120.6ms overall; after1.5s, ordinary phase3 is110.4→208.2ms,
while the interval following a plotted step is147.9→297.2ms. These cohorts
include frontend work, copies/reductions, snapshots, publication and collection;
they do not isolate a specific function. The generic runner/media source hashes
match. Next profile the external shift/setup and output paths separately;
source-policy conditionals in the enlarged shift kernel are one untested cost
hypothesis, not an attribution. Raw data: overnight-quirks-2026-11-07/
outside-solve-cadence-analysis.json.

The original50min row budget stops at1.991512s; an unchanged full-checkpoint
continuation finishes within a newly declared55min allocation. Global10hdeadline
is fixed. Numerical histories, first-converged iterations and tolerances remain exact.


**Final host profile (November 8):** a30-step source-control replay with CPU
operator/stage profiling matches its unprofiled counterpart in all67tensors,
metadata, clock and every controller row. The window records9,098copy calls,
11,020empty-strided allocations and1,375local-scalar reads, including setup and
capture. Three neighbor-list build calls occur per physical step. CPU scope
averages include122.2ms in the dual-time loop and11.0ms in the runner's explicit
synchronization. These times include host waits and nested scopes; they are
not CUDA kernel durations or uninstrumented throughput. Asynchronous rendering
needs its own measurement. Allocation/copy reuse and redundant host readbacks
are concrete next profiling targets. Native video/progress/watchdogs remained on.

### Implementation started — 2026-11-07

**Overnight continuation, November 7–8:** a new user-authorized 10-hour elapsed
window has completed its compatibility observations and is closed. Existing 2.91–2.95× fixed-workload
performance is retained; numerical variants remain separate from performance
claims. CPU point-factor isolation passes 13 algebra checks. Explicit FP64
selection and checkpoint-precision guards are implemented and reject precision promotion; FP64 execution
qualification is still pending. See the live schedule in ACSPH_PLAN.md.

Private explicit execution now lives in
`src/warpSPH/modules/artificialCompressible/referenceExecution/`, selected
through `_dyngpusphExecution` at the existing dual-time dispatch boundary.
Typed serializable policy is separate from per-solve trim/candidate scratch;
no inspect/exec/string rewriting or solver-module rebinding occurs on this path.
Absolute positions are the performance-control default; generic defaults and
the frozen oracle remain unchanged. November8position-only experimental controls
add difference BDF, combined RK position updates and compensated displacements.
The compensated FP32 hydrostatic case now reaches4s without post-startup caps;
this is numerical implementation evidence, not a source-equivalent speedup.
See ACSPH_PLAN.md for the arithmetic isolation and remaining accuracy/restart work.

Process-isolated FP32 P0 checks against corrected r2 pass bitwise: ordinary graph,
eager, forced -8/200-iteration trim fixture (not a trajectory tolerance change),
and adaptive candidate widening from scale1 through1.5 to2.25. Primary/surface
fields, frozen cells, residual histories, exact counts, exit reasons, motion and
coverage decisions agree. These are fixed-input checks, not full restart or
complete-trajectory qualification.

P1 traces identify enlarged candidate traversal as the principal kernel cost.
The late fixture has142237154candidate pairs and17381163retained stage pairs.
P2 stable row compaction applies only existing self/ghost/source-cell/physical
cutoff rejection, preserving retained order and multiplicity. Cooperative
32-lane prefix scans preserve order across chunks without atomic append.
Repeated unprofiled8-iteration solves (first/cold solve excluded) measure
344.37ms control,153.49ms scalar filtering,118.30ms cooperative filtering:
2.91x for this fixed late workload, not a full-case rate or a>=3x qualification.
Cached frozen-cell integers measured154.0ms versus153.49ms scalar filtering;
that added complexity is not retained. Instrumented traces are not timing data.

Receipts/frozen candidate runtimes:
`.tmp/acsph-newmark/performance-phase-2026-11-07/`.
Bounded original-IC startup control/candidate, complete restart, trim/widening
checks of final integration and targeted traversal tests are the current ladder.
The adaptive original-IC control completes2s in38.10active minutes; the20minute
objective and>=3x full-case target remain unmet. The user authorizes bounded
compatibility work while performance qualification remains open. Q/H/D category
qualification still requires individual and combined FP32 before FP64. Original FP64
PID979363 remains paused; no renewed overnight allocation is assumed.

User direction: optimize the qualified dynGPUSPH-model Warp port first, then
screen compatibility repairs, retained improvements, and source-only additions
in that order. Use FP32 to screen individual choices and combinations; pay for
FP64 only after a category passes its FP32 gates. This supersedes the historical
generic-solver priorities below for the current Lobovsky investigation. It does
not start a new GPU campaign or extend the expired overnight allocation.

The numerical experiment sequence and deviation ledger are in
[ACSPH_PLAN.md](ACSPH_PLAN.md#reference-first-performance-and-ablation-plan--2026-11-07).
The 44-choice paper/source audit is
[CANDIDATE_CHANGES_OVERVIEW.md](docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md#2026-11-07--reference-first-decision-matrix).

### Measured results and remaining work

The explicit implementation matches the frozen oracle exactly in fixed-input,
startup, auxiliary-history and complete-checkpoint restart comparisons. Late
fixed-input solves improve from 344.37 to 118.30 ms (2.91×); the first 30 steps
improve from 126.55 to 42.91 s of solver time (2.95×). Four targeted tests pass.
A 659-step restart reproduces all 67 endpoint tensors and controller histories.
These results do not yet establish full-case throughput or the 20-minute target.
Measured repeated-harness peak memory increases from 2.39 to 4.42 GB, including
overlapping retained results; candidate-index scratch is about 626 MB.

The old diagnostic stopped at 0.403284 s on a 2.91 ppm timestep difference.
Same-input investigation shows the paired velocities differ by 3.120 ppm; norm
arithmetic contributes only 0.00079 ppm. This was not evidence of instability.
The arbitrary stop is removed; diagnostic estimates are logged without changing
recorded timesteps. A bounded complete restart crosses the old cutoff, matching
20 historical Warp steps exactly to 0.406895 s. Frontend 9.03 s / 451.5 ms per
step includes setup/output; mean solve 165.3 ms, median 107.4 ms, not a paired
benchmark. The full 2-second performance comparison remains to be finished.

Actual source signed-component speed reduction and pre-remap buffer sampling
are separate numerical issues, verified on identical saved inputs. Actual maximum post-remap speed has subsequently been selected by the user as
the future-run default; explicit replay preserves the old performance control. It does not block measuring
the unchanged recorded-clock port. The original FP64 run remains paused.
Findings: `.tmp/acsph-newmark/timestep-investigation-2026-11-07/README.md`.

Results, complete checkpoints and video are under
`.tmp/acsph-newmark/performance-phase-2026-11-07/`; its README is the short
status account and RECOVERY contains operational instructions.

### Current clock policy — user decision, 2026-11-07

Future campaign runs default to actual maximum **post-remap fluid speed**.
This is a declared numerical baseline change, not part of the measured ~2.9×
optimization gain. Explicit `--clock-policy replay` retains identical historical
workloads for performance/equivalence measurements. The adaptive driver supports
physical-time limits and clock-aware complete restart; source arithmetic and
solver/traversal behavior on fixed inputs remain unchanged. Drift from external
dynGPUSPH clocks/counts is expected. Source defects have their own ledger:
[DYNGPUSPH_DEVIATIONS.md](docs/acsph/DYNGPUSPH_DEVIATIONS.md).

The bounded default/adaptive-restart/replay/startup checks pass, with ten focused
tests. Adaptive restart reproduces all 67 tensors and histories exactly; explicit
replay preserves the old control. Validation costs are reported separately in
`.tmp/acsph-newmark/adaptive-clock-default-2026-11-07/README.md`; they do not
replace the existing fixed-workload performance measurements.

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

### Subsequent user direction — 2026-11-07

Continue compatibility changes on the completed adaptive control while monitoring
collapse-localized versus persistent/spreading excursions. The20minute objective
remains unmet; it does not block these bounded isolated experiments. Numerical
progress and the Q2 pressure-trim repair are tracked in ACSPH_PLAN.md.

### P0. Establish the actual implementation being optimized

The authoritative baseline is the corrected November7 r2 campaign and its
frozen dependencies/private controls, not merely the current generic
`src/warpSPH` implementation. The successful run installs explicit frozen-cell
cone membership, matched typed BDF/RK arithmetic, literal source trim indexing
and geometry-only candidate widening through private helpers. A prior copied
namespace captured stale functions and produced a rejected trajectory.

Reconcile those helpers into a small, explicit experimental implementation
with typed configuration, an explicit problem/workspace/controller boundary,
and complete state ownership. Remove inspect/string-rewrite/dynamic-global
dependencies from the new execution path. Preserve the old runtime as an
immutable oracle. Do not add supported public flags or alter generic models
before qualification; reusable behavior-preserving kernel improvements can
subsequently be integrated through existing module/backend interfaces.

Baseline: original Lobovsky ICs, 320000 fluid/32176 physical walls, dx0.75mm,
physical support3mm, BDF2/SSPRK3, FP32 absolute coordinates, epsilonV=-5.5,
pressure gate=-4.5, existing source warmup/trim/plateau/cap behavior, replayed
reference clocks and all active source stabilization/shifting. Preserve the
existing soft/fresh position-only bounce0.5 as an explicit comparison departure.
It is already enabled, not a later enhancement to turn on again. Exact static
walls, physical remap inputs and h=R/2 are already qualified corrections.

Restore full states/history/auxiliary fields, not just exported x/v/p snapshots.
Retain graph/eager and original-solver equality controls, the forced-trim test,
the original8397 failure/restart, and adaptive-versus-fixed-wide coverage tests.
No ignored rejected trial becomes a control. First establish exact equivalence
of the consolidated path before optimizing it.

### P1. Profile representative costs before selecting optimizations

Read the real call path in both eager and graph mode. Use a short eager call
audit/profiler to expose operations and syncs, then measure actual graph replay
and end-to-end case throughput with instrumentation disabled. Existing graphs
remain the ordinary-run default; the historical eager-first principle means
understanding/removing work before hiding it in captures, not running all
qualification trajectories eagerly.

Use original-IC capped startup plus complete saved-state windows covering quiet
flow, wall impact, late negative-pressure activity and the repaired1.638s
region. Generate a missing complete checkpoint rather than pretending a movie
snapshot is restartable. Freeze each window's step/count/input workload for
timing; repeated identical control windows establish timing noise. Run GPU work
serially and pause at completed steps during external contention.

Measure CPU issue time, CUDA event span/GPU kernel time, launches, host syncs,
bytes allocated/copied, scratch high-water mark, pair counts/overcoverage,
graph capture/recapture/replay and eager warmup, and per-step subdivision into:
frontend setup, neighbor/contact work, RK/residuals, reductions/controller,
shifting/finalization, diagnostics/viewer, checkpoints and rendering.

Observed old full-tail solve means are approximately361ms FP32 absolute,
402ms FP32 incremental and1863–1872ms promoted FP64. These are case observations,
not an isolated profile or proof of the dominant bottleneck. Capped-startup
timings must not be extrapolated to the whole run. Paused wall time and external
contention are reported separately from active solver/device time.

### P2. Optimize unchanged numerical work, in measured order

| Area | Concrete source observation / candidate | Contract |
|---|---|---|
| Persistent workspace | Iteration constructs stage tensors and parameters; graph wrapper clones inputs/outputs. Replace avoidable allocation/copy with fixed buffers and explicit ping-pong ownership. | Do not alias accepted histories, previous-stage values, saved failures or auxiliary fields. Qualify repeated replay and restart, not one call only. |
| Warmup, capture and graph reuse | Current solver executes its first3 iterations eagerly and constructs a normal graph per physical solve. Supply evolving dt/BDF parameters and state through buffers; cache only with valid topology/shape/dtype keys. | Keep both warmup numerical iterations, switch initialization and the original first-converged iteration. Recapture on capacity/shape/ownership changes. |
| Controller / reductions | Full metric uses several Torch gathers, FP64 temporaries and reductions plus a host read each iteration; trimmed mode adds sorting/another read. | Fuse compatible reductions and motion/finite flags, retaining source precision, full norms and exact stop/plateau/trim semantics. Sorting optimization must retain source mask and selected percentile until the quirk phase. |
| RK/JST/bounce arithmetic | Matched RK has typed kernels, but JST weighting, masks, bounce and state composition still issue elementwise work. | Fuse elementwise passes while preserving the established scalar arithmetic/grouping and stage dependencies. Never recompute a changed field earlier just to fuse it. |
| Neighbor traversal | The port constructs enlarged CSR candidates per solve; source-cell membership/hash predicates are evaluated in pair loops. Profile overscan versus rebuild cost. | Precompute invariant cell metadata; assess narrower specialized traversals or indexed source buckets while retaining exact source-cell membership, physical cutoffs, multiplicity and coverage. A smaller unchecked radius is not an optimization. |
| Frontend setup | Generic preparation may duplicate checks, boundary/surface work, constants or copying already owned by the reference path. | Move invariant validation to setup; remove only demonstrably unused work. Preserve direct accepted fields, rigid/static geometry, histories and remap wall inputs. |
| Device-controlled solve | If the installed stack supports it, use a device controller/conditional graph so convergence does not drain the pipeline every iteration. | Device termination must latch the first accepted iteration, apply no subsequent updates, and retain exit reasons, coverage recovery and completed-step pause/stop control. If unsupported, retain the measured host-controller fallback. |
| Diagnostics and output | Python history/JSON per iteration and synchronous exports may add overhead. Batch scalar records and use bounded output staging; render VisPy from retained frames. | Keep per-step progress, watchdogs, viewer, requested video and enough diagnostic state for the gates. Do not use reduced resolution, less physics or fewer pseudo-iterations as a speedup. |

Optimize lower-level eager work and state ownership before attempting larger
graph reuse/device control. Graph captures already replay in the successful
baseline: simply enabling graphs is not a new performance improvement.

### P3. Performance acceptance and exit

Pure scheduling/allocation changes must reproduce fixed-input primary and
auxiliary fields, masks, histories, coverage decisions, exit reasons and exact
iteration counts. Prefer bitwise equality. A fusion/reduction/traversal that
changes arithmetic order requires its own recorded numerical qualification;
do not silently relax tolerances because its long trajectory looks similar.
Preserve a strict-arithmetic control if a faster arithmetic variant is retained.

Qualify startup, trim-active/capped solves, ordinary solves, evolving dt, topology
renewal, graph/eager equality, repeated graph reuse, full restart and coverage
widening. Then complete one original-IC FP32 trajectory to2s with the ordinary
output/viewer policy. Keep both frozen baseline and fast outputs for comparison.
Run focused kernel/operator/gradient checks where the edited operations need
them; do not substitute a whole-repository sweep for these numerical contracts.

Report throughput at fixed iteration workload, complete-case active time and
ms/accepted step, and a projected cost per ablation. Initial engineering target:
at least3x lower active solver cost, with an aspirational full FP32 case around
20minutes rather than roughly an hour; this is a target to test, not a promised
hardware result. Establish the measured cost floor and best achieved speedup
before deciding whether another complex optimization is worth delaying the
experiments. Do not weaken any numerical guard or controller to meet the target.

Freeze the qualified fast baseline, write the measured campaign budget, then
begin the numerical categories in ACSPH_PLAN. Performance qualification is not
numerical-model promotion. No performance work is implemented by this planning
entry.

## Historical refactor plan

> **Progress marker:** this plan's row in [PLANS.md](PLANS.md). Opened 2026-10-13 on the user's instruction ("clean up the scheme
> first": the ACSPH run is at 25-40 % GPU utilisation and every comparison is impractical). Related: OPEN_PROBLEMS §33,
> [ACSPH_PLAN.md](ACSPH_PLAN.md), `docs/acsph/DYNGPUSPH_COMPARISON.md` ("Launch overhead").
>
> **2026-10-14:** the cleanup recipe, the shared helpers and the lessons that came out of applying it to the other schemes (CompSPH, Monaghan, CRKSPH, GSPH, Inutsuka,
> meshless, delta-SPH) are in [SCHEME_CLEANUP_PLAN.md](SCHEME_CLEANUP_PLAN.md); phase 6 below is done there. ACSPH's own phases 2-5 are still open: start from that plan's section 1
> (baselines in eager AND graph mode first) and its section 5 (graph-vs-eager comparison, address-read hazards).

## 1. What is wrong (measured / read from the code, 2026-10-13)

`schemes/incompressible/artificialCompressible.py` is 906 lines. `artificialCompressible_step` is ~350 lines and contains, as nested closures
and inline torch, everything the repo otherwise puts in `modules/`:

| Inline in the scheme | Belongs in |
|---|---|
| `pseudoIteration` (the dual-time body: BDF source, surface flags, wall pressure, diffusion, RK stage loop, `project`, convergence metric) | a dual-time solver module |
| `wallBounceSetup` / `wallBounce` (D5: pair filtering, scatter_reduce, index_add: ~10 tiny torch launches per call, called up to 4x per iteration) | a wall-contact module, as a warp kernel |
| `wallPressures`, `_wallAdjacent`, `_unilateralWall*` | `modules/incompressible/wallPressure.py` (already holds the extrapolation) |
| `diffusionTaper`, `taperOf`, `surfaceFlags`, `project` (mask arithmetic) | the pressure-smoothing / surface-detection modules |
| `_spatialResidual`, `_viscosity`, `_ViscosityShim` | a residual module |
| the RK stage axpy/accumulate (`xs = xs + dtau*a*kx[l]` ... `torch.where(fluid, ...)`), per iteration ~100 elementwise torch launches | one fused warp kernel per stage |
| `convergenceMetricDevice` + a host `bool(epsT < target)` read at schedule points | a device-side stop flag |

Consequence (measured): ~260 launches per pseudo-iteration, the iteration body is captured into a CUDA graph **once per real step**
(one eager iteration + one capture, ~14 of 37 ms on a cheap Marrone step), per-step setup (Verlet, boundary velocities, surface
detection, bounce setup, forcing) is eager, and the stop test is a host sync. GPU utilisation 25-40 %. The whole-step graph that
delta-SPH has (`runner._stepGraphable`, `GraphedIntegratorStep`) is not available to ACSPH at all.

The same drift is under way in `schemes/weaklyCompressible/deltaSPH.py` (`_surfaceMaskAcrossStages`, `_graphedRHS`, `_rhsIsGraphable`, section-by-section
inline calls in `_deltaSPH_rhs`). Part of the inline ACSPH code (wall bounce, taper, the surface-flag closure) was added in the
2026-10-12/13 sessions on top of the existing pattern; the pattern itself is older.

## 2. Target design

* `modules/artificialCompressible/dualTime.py`: a frozen `DualTimeProblem` and free functions `iterate(problem, x, v, p)` / `solveDualTime(...)` (no solver object: nothing mutable to hold; user's call 2026-10-13 -- dependencies explicit, maps onto kernel arguments and static graph buffers). Later: persistent device buffers (x, v, p
  iterates, stage slopes, the BDF history, the masks) and a small device array of per-step scalars (`dtau`, `alphaT/betaT/gammaT`,
  `k1`, `nu`, tableau coefficients). The step becomes: build the adjacency, fill the scalars, `solver.solve(...)`.
* Fused warp kernels (`wp_*.py`, the repo convention: `warpOperation`-style, gradcheck-covered where differentiable):
  RK stage combine + fluid mask, projection (`clamp_min` / zero masks), wall bounce (one kernel over wall-fluid pairs, no
  scatter_reduce), the convergence metric writing a device flag.
* **One graph launch per real step, no host syncs**: the loop `while not converged and m < max` runs inside the graph with
  `wp.capture_while` (warp 1.17 has it; conditional graph nodes), the per-step scalars are graph inputs, so the graph is captured
  once per Verlet-list generation (the existing `GraphedIntegratorStep` keying) instead of once per step.
* Then wire ACSPH into the whole-step graph (pre-loop setup and `finalize` shifting are the remaining eager parts).
* Same treatment for the delta-SPH scheme afterwards (phase 5), no behaviour change.

## 3. Phases (REORDERED 2026-10-13, user: optimise the eager code first, worry about graph capture afterwards)

Graph capture hides the cost it should be measured against (a replay issues no ops, a per-step capture adds work) and demands
a sync-free, fixed-shape step, which is the same work as removing the syncs. So: **all development and measurement is eager
(`--no-cudaGraph`, `audit_case.py --no-cudaGraph`); graphs are a bolt-on at the end** (case defaults stay `cudaGraph=True`
meanwhile so ordinary runs stay fast). Each phase ends bitwise-checked, audited and committed; GPU jobs one at a time.

| # | Phase | Check |
|---|---|---|
| 0 | Eager baseline (below) | numbers recorded |
| 1 | **Done.** Extract into modules, no behaviour change | 64 tests, bitwise vs previous commit |
| 2 | Remove host syncs from the step (device-resident scalars: viscosity, bounce setup, parameters/BDF, forcing, solver setup, timestep hook, Verlet validity, shifting; one batched stop-test read) | audit `sync/step` per section; bitwise |
| 3 | Collapse the torch-op storms: fused warp kernels for the RK stage combine + fluid mask, projection, wall bounce (pair kernel, no scatter_reduce), convergence metric, surface-flag/taper arithmetic | audit `ops/step`, `launch/step`; per-kernel tests vs the torch reference; gradcheck script if differentiable; bitwise or tolerance stated |
| 4 | Per-step setup (contact masks, bounce setup, parameters, solver construction) as one or two kernels / cached per Verlet generation | audit |
| 5 | Only then graphs: persistent graph per Verlet generation, device-side stop test (`capture_while`), whole-step graph | utilisation >= 80 %, ms/step vs the eager phase-4 number |
| 6 | **Done 2026-10-14** (SCHEME_CLEANUP_PLAN.md): same extraction + cleanup in `schemes/weaklyCompressible/deltaSPH.py` | its tests + Marrone 3.1 reference timing (108.7 s) |

Acceptance: Marrone 3.1 nx 70 and sloshing nx 100 with graphs OFF at high GPU utilisation and low `sync/step`, then graphs ON as a bonus.

**Phase 0, eager baseline (2026-10-13, graph off, forensics off, video off, idle GPU):** Marrone 3.1 nx 70, t <= 0.3 (183 steps):
**127.5 ms/step, GPU 23 %** (graphed: ~42 ms/step). Audit (`dambreak`, nx 70, 50 steps after 10 warm-up; `scripts/out_callAudit/acsph_eager_baseline.txt`):
**21,058 torch ops, 907 warp launches, 25.7 syncs per integrator step** (dual-time loop 20,413 ops / 886 launches / 10.1 syncs at ~42 pseudo-iterations per step,
i.e. ~483 ops and 21 launches per iteration; contact masks + bounce setup 5.0 syncs; Verlet 2.8; stop test 6.1; timestep hook 9.2; step
timer, speed read, diagnostics ~1-1.6 each). Coverage 100 % of ops / launches, 99.9 % of syncs.

## 3a. Status

**Phase 1 done (2026-10-13).** `schemes/incompressible/artificialCompressible.py` 906 -> 133 lines (59 of them the module docstring): the step is
calls into `modules/artificialCompressible/` and nothing else. New modules: `parameters.py` (acParameters, convergence metric), `surfaceFlags.py` (`SurfaceFlags`, `detectSurface`, taper), `wallClosure.py` (Eq. 61 wall pressure,
unilateral variants, `WallBounce`/`makeWallBounce`, `ContactMasks`/`contactMasks`), `residual.py` (the spatial residual and viscosity),
`forcing.py` (`bodyForces`); configuration facts and checks live in `configurations/artificialCompressible.py` (`RK_TABLEAUS`, `RECOMMENDED_CFL_TAU`, `EXACT_DELTA_INTEGRATORS`, `ArtificialCompressibilityParams.validate()`, `ArtificialCompressibleSPHConfig.validate(simulationConfig)`; the step makes one guard call) -- user's rule, 2026-10-13: configuration and its validity checks go in the configurations, not in a module folder called from the step, `workingState.py`, `dualTime.py` (`DualTimeProblem`, `iterate`, `solveDualTime`, `exactDeltaUpdate`, `zeroNonFluidRows`,
`bdfHistory`). The same code moved, only renamed (underscores dropped) and split; no arithmetic changed. Checked: 64 tests green
(`tests/test_artificialCompressible.py` now imports from the modules), and Marrone 3.1 nx 70 to t = 0.3 against the previous commit in
a worktree: same 183 steps, identical per-step `maxVelocity` / `kineticEnergy` rows (66 compared), 42.3 vs 42.2 ms/step. `probe_contactLine.py`'s
`--wallMode` monkeypatches now target `dualTime` / `residual`. **Phase 0 baseline** (GPU idle apart from the other user's llama-server,
which was not running at the time; graph on, forensics off, video off): Marrone nx 70 early window **42 ms/step**; sloshing nx 100 first 3 s
**88.6 ms/step**, GPU 70 % by `nvidia-smi`, 200-iteration cap hit for the first 0.5 s at rest and 90 / 72 mean iterations in t 0.5-1.5 (separate
convergence issue, not the utilisation cause); aligned sloshing nx 100 31.7 ms/step (other session, t = 2.23). The per-iteration body is still the
same ~260 torch launches: phases 2-4 are the actual speed-up.

## 3b. Where the host time goes (call audit, 2026-10-13)

`WARPSPHCORE_AUDIT=1` (new, `warpSPHCore/callAudit.py`, rides on `record_function`) on Marrone 3.1 nx 70, graph on, 68 steps: about **22 host
syncs per step**, each a pipeline drain: ~8 dual-time convergence checks (`dualTime.py` `solve`), 3 `viscosityScalars` host reads
(`residual.py`; cached per tensor object, so once per step), 2 in `wallBounceSetup` (`bool(ghost.any())`, an `int(sum)` for the one-time message),
1 `torch.cuda.synchronize` in the per-step graph capture, ~2.6 each in the Verlet validity check and in shifting, ~5 in the timestep
(`computeTimestep`, `asTensor`), 1 diagnostics read. The dual-time section issues ~1150 torch ops per step even with graphs on
(the eager first iteration and the capture). These are phase 3's target list: device-resident scalars (viscosity, bounce setup), a persistent
graph, a device-side stop test, and then the shared pieces (Verlet validity, shifting, timestep).

## 3c. Adjacency capacity and raw pair lists (design notes, user decisions 2026-10-13)

* **Capacity-padded adjacency** (prerequisite for the phase-5 persistent graph; opt-in `capacity` on the Verlet build in
  warpSPHCore, default off): allocate the edge arrays ~10 % over the real count, rebuild in place while the count fits, reallocate
  only on overflow (a device flag, read at the Verlet validity check that already syncs) or when the real count falls below
  ~50 % of the capacity. This also removes the per-rebuild `torch.sum(edge_count).cpu().item()` allocate sync
  (`radiusSearch/compactHash/search.py`). Per-particle CSR kernels (`edgeOffsets`/`numNeighbors`) never touch the tail.
* **Padding convention: `i = j = -1`, no dummy particle.** A dummy row would leak an internal convention (a dead particle with no physics)
  into exported traces. Consumers of raw `i`/`j` check `0 <= i < n` before use (careful: a torch gather with `-1` silently wraps to the last
  element, so mask before indexing). The count is never taken from `adjacency.i.numel()`.
* **`adjacency.i` is the velocity-Verlet list, not the active pairs**: it is a superset, so consumers of raw pairs must already test
  actual interaction (`dist < h`) or Verlet membership. Nothing may treat its length as a pair count.
* **Raw `i`/`j` interactions are a development convenience, to be avoided in new code** (the dense `i` tensor itself is a candidate
  for removal later; per-particle CSR kernels are the target). Known raw users to retire: `wallBounceSetup` / `makeWallBounce`
  (the fluid-wall pair filter, phases 3-4: make it a CSR wall-neighbour kernel).
* Inlets / outlets (changing particle count) are not supported here; out of scope.
* **The core change has its own plan: `~/dev/warpSPHCore/ADJACENCY_CAPACITY_PLAN.md`** (sync sites, design, consumer inventory, steps). The consumer-side guard (`0 <= i < n` before using a raw pair) is independent of it and a no-op on today's adjacency, so it can land here at any time.

## 3d. CompSPH / CRKSPH as the proving ground (2026-10-13, user) -- lessons to bring back

The user redirected the work: get the same cleanup working on CompSPH / CRKSPH first (they have the same stage structure and are
cheaper to audit), then apply what holds to ACSPH. Full account with evidence: **`docs/compsph_step/README.md`** (commits, audit tables,
the scripts that produced every number, bugs found). Per-step on `sod2d` CompSPH: 975 ops / 22 launches / 24 syncs -> 443 / 21.6 / 3.7.
Lessons that carry over to the ACSPH phases above:

* **Stage systems are copies of the step's INITIAL state**: anything a stage learns (the pair list it rebuilt, a flag) must be carried
  explicitly (`PairWork`, `startFromLatest`); otherwise stage 1 repeats stage 0's work on stale input.
* **Tableau weights decide what must be stored across stages**: `RungeKuttaB` now passes `stageWeights` to the system's `initialize`
  (opt-in) and supports one optional second pass (`rerunRequest`); midpoint (`b = [0, 1]`) stores nothing across stages, Heun / SSPRK3 /
  RK4 do. A step whose `finalize` cannot complete from what the stages stored asks for the step again, the second pass uses what the
  first found out. ACSPH's pseudo-time loop is the same shape (BDF2 history is the "pair work").
* **Decide list rebuilds at step END, read one flag per step**: per-stage device flags (`verletStaleFlag`), the buffer usage `verletUsage`,
  ONE host read in `finalize`; rebuild then if `usage + 1.25 x (learned per-step usage) >= 1`; a failing in-step flag -> conservative second
  pass. A fixed margin was wrong for some tableau (scan in the README): learn it.
* **Fused / fixed-shape pieces first, graphs after** (the user's order held): the validity check was 38 % of all ops as 44 torch ops
  (now 2 warp launches); the hash-map build is 108 ops / 0 syncs with fixed shapes (`HashMapSlots`) and graph-replayable; rebuilds are
  eager and outside any graph (user decision), writing into the padded buffers when `inPlace` is on.
* **Responsibilities explicit in the step, not hidden in a helper**: the wall support clamp is its own module called after the list; the
  support solve returns supports (and optionally density) and does not own the adjacency (`supportSolveOnGrid`).
* **Hidden-failure checklist for refactors that rename or reorder**: `hasattr`/`getattr` with string names, identity-keyed caches, code paths
  no test covers (wall cases, `NoScheme`): both regressions of this day were found by a smoke run over all registered cases
  (`docs/compsph_step/evidence/scripts/smokeCompressible.py`) and by bisecting commits against a baseline worktree.

ACSPH items that this changes: phase 2 (host syncs) can reuse the step-end single-read pattern for the dual-time stop test; phase 5's
persistent graph can rely on `CapacityPolicy.inPlace` + the flags above; the `iterate` loop's per-iteration validity is not needed once
the list is decided at step end.

## 4. Risks / open questions

* `wp.capture_while` with torch tensors and torch ops inside the body (conditional nodes need CUDA >= 12.4; driver here is 13.3 /
  toolkit 12.9). Fallback: a fixed-count unrolled graph with the stop flag masking updates.
* Phase 3 changes when the loop stops (first converged iteration instead of the next checkpoint): not bitwise with today's runs,
  only with the every-iteration eager reference.
* Two sessions edit this file today (the user's call who owns the refactor); no edits to `schemes/incompressible/artificialCompressible.py` by a
  second session while a phase is open.
