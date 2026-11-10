# dynGPUSPH defects and intentional Warp departures

**User review (10 November):** corrected corner footage shows a descending
bubble rather than an explosion; user accepts it. The source-count/history
configuration proceeds to the seven-case matched-viscosity native FP32 fluid
row. This supersedes the prior unresolved corner-quality note, without changing
any numerical operator or default.

This is the defect/decision ledger for the **external dynGPUSPH C++/CUDA solver**
(`FSI_devel@2dbc27a`), separate from the performance plan and the
[44-choice method inventory](CANDIDATE_CHANGES_OVERVIEW.md). It does not describe
warpSPH's own native backend. Frozen reference sources and results stay intact.

## Restored-source fluid row and plotting adapter — 10 November

All seven restored-count/history native FP32 cases reach their endpoints with
zero caps after startup. Hydrostatic motion and wedge convergence improve, but
TGV pressure accuracy worsens and wedge residual motion does not improve.
These remain source-consistency controls, without a new operator/default.

The archived external live TGV movie has a spatial field-pattern inconsistency.
Original binary and NPZ fields agree and reproduce the retained analytical
errors 0.539% velocity / 2.991% pressure. Current delivered reference panels are
redrawn from those fields. The cause of the archived live-rendering mismatch remains untraced. It does
not establish a defect in dynGPUSPH physics; frozen solver/evidence remain intact.
Earlier live-recording composites in this new study are superseded. No new
reference simulations were needed. Plan tops and the new row SUMMARY record
configuration, warnings, complete states and corrected media.

## Video-coverage correction — 10 November

The first fresh-IC comparison skipped the final~0.1s in the native middle
column. Exact unchanged replay restores it; complete final system/BDF state is
bitwise equal. Native and historical external dynGPUSPH both show left-corner
curling, with different timing/shape. This remains an unresolved behavior, not a
new established external defect or a reason to add an operator/filter. Full
convergence and endpoint completion remain valid; qualitative acceptance stays
open. Corrected full and slowed corner videos are recorded at the plan tops.

## Fresh original-IC restoration — 10 November

The combined original-source shift/remap counts and cached-shift BDF history
reach 2.000221292s from original ICs in native FP32: no caps/guards, all full
residual targets met, maximum 44 iterations. Peak pressure
falls 9.489→1.509MPa and speed 33.356→26.384m/s
relative to the previous single-count/relabel native run. The −259kPa excursion
and paired-speed warnings remain; the fresh start does not make spikes vanish.
This removes local departures (Q4/Q5/S2); it is not a new external defect or
a paper endorsement of inherited triple visits. Combined native FP64/matrix
checks remain open. Evidence: `source-path-fresh-ic-v46-2026-11-10/` under the
ignored native-primal study root; plan tops contain the configuration/results.

## Original-source count/history restoration — 10 November

The native FP32 control with single shift/remap counting and local mesh-relabeled
history reaches 9.489 MPa / 383.664 J in the captured closing-wave burst. Restoring
source shift count alone gives 4.230 MPa / 267.557 J; remap count alone gives
2.638 MPa / 271.894 J; both counts give 3.585 MPa / 300.774 J. Restoring source
history alone gives 5.229 MPa / 261.586 J. Their combined original-source path
gives 3.277 MPa / 282.149 J, versus actual dynGPUSPH 2.289 MPa / 276.796 J.

These are source-consistency controls. The triple visit remains the inherited
2D traversal quirk (Q5/S2); original history remains distinct from the local
relabel interpretation (Q4). Better behavior after restoring them is not a new
external defect, a paper endorsement of triple counting or unique causality.
The combined native continuation completes the old failing trial at1.641343s:
11.346m/s,216.288J,−41.04/+66.24kPa; source11.903m/s,210.770J,−29.94/+64.28kPa.
It meets full untrimmed velocity/pressure targets on every combined step, without
caps. First paired-speed warnings remain recorded; no default is promoted.

Current fields and clocks are shared. The source-history transfer uses exact
physical state6999, preserves current state7000, and leaves the generic frame-
switch rejection intact. Restart relaxation and remaining coverage/cohesion/
boundary differences remain explicit. Evidence: ignored native-primal
`source-path-ablations-v45-2026-11-10/`; plan tops contain the table and limits.

## Backward restart evidence — 10 November (cause still unresolved)

Actual external dynGPUSPH, restarted from native step 7310 (1.474454 s),
reproduces a 9.362 MPa pressure burst and a 313.948 J mechanical-energy rebound.
Native reaches 9.489 MPa and 383.664 J. Starting source earlier, at step 7000
(1.435924 s), reduces the initial burst to 2.289 MPa / 276.796 J and completes
native's failing trial at 1.641343 s without a cap. A brief 45.10 m/s spike remains;
this is not a blanket stability pass. Initial mechanical energy is 264.208 J.

This establishes different outcomes from a common saved native state under the
same recorded clock, viscosity and stopping tolerances. It does not identify a
new external defect or show which port departure is responsible. Original source
shift/history/bounce behavior, coverage and cross-path history/contact transfer
remain explicit. The source-to-source restart itself is bitwise qualified for
all 97 numerical buffers, clock scalars and host probe locations. The matched-start native FP64 promotion still rebounds to 359.754 J and has a
new pressure cap; a late promotion retains the full native rebound. These are
promoted-state controls, not fresh all-double trajectories. No numerical default or extra stabilization is introduced.

Evidence: ignored native-primal `backward-restarts-v44-2026-11-10/`; plan tops
contain the comparison table and its limits.

## D2 / R2 acoustic damper — 10 November (inherited addition, local instability isolated)

The external source adds `beta*h*grad(div(v))` to momentum
(`HashFunctions_cuda.cuh:2544`, pair sum `sph.cuh:717`). It is absent from final
paper Eq25. This is an inherited stabilization option, not a newly proven
external coding bug. Its explicit pseudo-time stability depends on particle
geometry even though the spatial operator is dissipative.

On the native source-cone step8700 captured input, default-on hits the coverage
guard in both FP32 and FP64. Removing only D2 reaches full residual gates in8
iterations in both. Independent divergence/gradient sums agree with native;
the stiff mode is localized near x1.445m,y4mm, where a pair is separated by0.24dx.
Frozen-geometry local damping amplification is about−1.97 without the BDF term
(−3.86 including it), consistent with observed alternating growth. This is a
restricted stiffness diagnostic, not the full moving-geometry Jacobian.

The earlier1.477s accepted pressure rebound remains: energy rises to383.664J
from264.208J initially. Exact phase accounting assigns144.622J of the captured
increase to the solve and0.0234J to shift/remap. D2 removal barely changes saved
inputs during that earlier event. Do not promote it as a full trajectory cure.
The new explicit private control defaults on; unchanged-control outputs and
terminal failure reproduce exactly. No guards or timesteps were relaxed.
Evidence: ignored native-primal study `closure-mechanism-v27-2026-11-10/`;
current numerical/refactor plans retain the unresolved pressure-path work.

## Adopted timestep defaults — user decision, 2026-11-07

Future Warp campaign runs calculate the next timestep from the **actual maximum
fluid speed after velocity remapping**. These are accepted fields used by the
next physical solve. Both choices are defaults; source-bug emulation is not a
prerequisite for continuing the campaign.

The matched model retains physical h = support/2, existing viscosity/CFL limits,
minimum/maximum dt and the [0.8, 1.2] BDF step-ratio clamp. This is not permission
to change solve tolerances or other physics. Recorded-clock replay remains an
explicit control for comparisons of identical performance workloads.

Independent timesteps will change BDF coefficients, pseudo-time increments,
step counts and trajectories. That drift is expected. Compare physical fields
at matched physical times; do not require reference step-count, clock or
iteration-history equality after this intentional change. Keep the first
numerical flag and any restart transient visible.

## Local comparison wrapper RC-05 — 9–10 November (periodic matrix qualification complete)

The shared Warp/native matrix helper `wrap_histories` changes the high position
and BDF images using FP32 remainder/addition, while leaving `positionLow` unchanged.
The low component therefore omits rounding introduced by the wrap itself. This
is our comparison adapter, not a defect in external dynGPUSPH or native kernels.

On the first TGV step, the FP32 and shift-promoted runs have bitwise identical
solved positions. Reconstructing their shift application and wrapping matches
the saved checkpoints exactly: maximum high+low difference grows from 13.13 to 476.59 nm
across wrapping, with individual wrap error up to 238.42 nm. This does not establish
that wrapping causes the persistent TGV pressure-shape gap. It remains unchanged
in all 15 stage-precision ablations; the subsequent compensated-wrap repair
and focused regression retain that distinction. Evidence: ignored native-primal root, `stage-precision-v14/`
`first-step-periodic-wrap-audit.json` and complete first-step captures/checkpoints.

The optional matrix row `acsph_wrap='compensated'` now uses an exact one-box
translation and FP32 TwoSum to retain the wrap's rounding in `positionLow`.
BDF coordinate histories receive the same box translation; `positionStep`
remains a physical displacement. This requires incremental positions and
explicitly rejects multiple-box crossings, whose product error is not qualified.
The source policy remains the default and stays frozen in the cone campaign.

Focused tests distinguish a linear hydrostatic pressure profile from a one-row
stripe, preserve the wrap's high+low coordinate and physical displacement, and
ensure observational paired flags do not disable sustained-cap guards. A saved
TGV first-step input with a deliberate 1 mm diagnostic translation gives
133 nm maximum source-wrap loss versus zero measured double-reference error
for the compensated path. This input experiment is not a trajectory result.
Fresh FP32 TGV (509 steps) and decaying flow (934 steps) now complete with
wrap-only and cone-plus-wrap policies, with no warnings or caps. Their numerical
histories, physical/BDF fields and auxiliary tensors match exactly between the
individual and combined paths. TGV pressure L2 changes only 6.2156% → 6.2221%.
The declared combined candidate also completes the full seven-case FP64 matrix
at equal tolerances, using compensated wrapping only in these physical periodic
rows. This qualifies the adapter repair in that scope; it does not resolve the
TGV model error, qualify multiple-box crossings or promote every experimental
choice to a default.
Evidence: ignored `fluid-cone-v16-2026-11-10/periodic-wrap-small-crossing-audit.json`.

## Local restart observations RC-06/RC-07 — 10 November

These concern our diagnostic adapters, not external dynGPUSPH.

- **RC-06, unresolved metadata fidelity:** a rebuilt wall-coverage certificate
  differs for 69 steps after a normalized-cone restart. Maximum motion and the
  tighter effective pair guard stay exact; numerical histories, complete endpoint
  system/auxiliary tensor bits and matching-time snapshots are exact. This window
  does not show numerical relaxation, but all certificate metadata is not bitwise
  restored. Preserve the discrepancy; do not call the strict metadata check passed.
- **RC-07, output naming fixed:** final snapshot export used local invocation
  nSteps after restart, producing an extra valid final state under an earlier
  step filename. The maintained wrapper now uses absolute completed step. Frozen
  products remain intact; existing analysis verifies snapshot time before matching
  filenames. Complete checkpoints already had correct absolute step/time.

## Comparison setup repair RC-02 — November9

The Warp fluid-row wrapper now uses each explicitly declared matched sound
speed before case initialization. Recomputing it from the measured maximum of
a unit-normalized FP32 noise field produced c0 = 9.99999945 instead of the
declared 10, triggering the strict viscosity-input guard before evolution.
Pinning the declared physical input fixes setup without loosening validation,
rescaling velocity or changing solver tolerances. This is our comparison-wrapper
repair, not a defect in external dynGPUSPH. The original failed preflight is
retained beside the fresh completed runs.

## Comparison setup error RC-01 — November8 (corrected and tested)

The native wedge/column adapters copied a preset artificial-viscosity alpha=.01
while replacing only raw nu. Active `kernel.cuh:viscous_term3` applies
`max(nu,alpha*h*c0/8)` in2D. Wedge: native .0027684043 versus Warp1e-6m²/s;
column: native .0004325632 versus Warp0. Their quieter native circulation is an
unequal-viscosity observation; the prior matched-nu description was incorrect.
This is an adapter/comparison mistake, not a dynGPUSPH defect or new model term.
The historical Lobovsky comparator already used the correct effective formula.

A read-only native trace is exact170steps/11saved states against the original
run. On30shared RK inputs, compiled-native bounce agrees bitwise; correcting
only viscosity reduces FP64 momentum disagreement2.5072→2.97e-13m/s².
Pressure closure/gradient/diffusion also agree. The source uses fresh stage
velocity with a cached contact normal, not lagged velocity; refreshing that
cache changes2of30sampled position residuals, up to .06579m/s at step129/RK0
(iterations8and200). Soft versus hard bounce differs up to .06342m/s; cache
timing and softening remain separate explicit controls.
Native starts BDF2 with prior dt10µs, unlike Warp's startup BDF1.

Fresh native alpha0/original-IC wedge finishes4.002468s/531steps. Its clock and
physical ICs are exact against old native; only alpha changes. KE2.963e-5J is
4.06×Warp and bulk vorticity .1951/s is1.71×Warp; the old quieter-native gap
reverses. First flag is a new cap at .674468s (200versus9);243poststartup caps
remain, no measured penetration or blow-up. Existing model/clock/startup
differences remain across implementations; no default promotion follows.
The matching hydrostatic alpha0/nu0 run completes4.004130s/670steps with no
paired flags, caps or penetration. Physical ICs and every native clock entry are
exact against old native. KE2.692e-6J versus Warp7.238e-6; bulk vorticity .1495/s
versus .1947. Viscosity matching reduces old KE ratio11.81→2.69 and vorticity
5.36→1.30. Pressure-slope error+.2175% versus Warp+.1510%. Other model/startup/
clock/precision differences remain; no new term is justified by this comparison.
Report/video: `hydrostatic-viscosity-match-2026-11-08/` under the ignored run root.

Use `scripts/acsph_reference/viscosity_diagnostics.py --require-match` before
future comparisons. Original sources/inputs/results and paused FP64 are preserved.
Products: `wedge-source-trace-2026-11-08/`, `wedge-viscosity-match-2026-11-08/`
under the ignored ACSPH run root.

## Matrix configuration override RC-02 — November8–9 (explicit control implemented)

The matched-viscosity rerun now uses the actual uniform half-support, not nominal
2dx: nu=.0030324522 for Marrone and .00053703455 for sloshing. Both Warp FP32
runs reach their endpoints; all seven external comparisons are now complete. The audit
below describes the earlier low-viscosity runs. No generic solver default changes.


The ACSPH matrix profile sets `referenceSoundSpeedForViscosity=None` after case
configuration. Marrone3.1 and sloshing each configure alphaNu=.01 and a reference
sound speed, but their saved matrix checkpoints retain alphaNu=.01 with that
mapping disabled; resolved nu=1e-6 in both. This is a Warp matrix-adapter setting,
not an external dynGPUSPH defect or an effect shared by every framework path.
It means the matrix's claim to retain ordinary case viscosity was incomplete.

| Purpose / case | Actual matrix nu (m²/s) | Conditional source alpha=.01 nu (m²/s) | Comparison status |
|---|---:|---:|---|
| Configuration audit: Marrone3.1 |1e-6|.003032635 (~3033×)|Not run with matched native viscosity|
| Configuration audit: sloshing |1e-6|.000537277 (~537×)|Not run with matched native viscosity|

Conditional values use saved c0=121.3054/47.7580 and nominal dx=.01/.0045,
source h=2dx and K=8. They are calculated coefficients, not measured native runs.
Generic case packing length differs from source h; do not conflate restoring
case mapping with matching source coefficients. Marrone's t1.812829s peak flag
and sloshing's7s completion describe the low-viscosity matrix configuration.
The viscosity effect on those trajectories is untested. No solver/default or
saved trajectory changed by this audit; isolated controls remain to be run.

## Source findings

| ID | Finding and evidence | Consequence / decision |
|---|---|---|
| DG-01 | `cfl.cuh:vect_maximum`, `cfl.cu:getCFL`: signed component maxima with a zero seed, followed by vector length. Verified with seven calls to the unchanged reference function. | Can miss fast negative motion or combine components from different particles. Actual maximum particle norm is the adopted Warp default. Near 1.640 s the same saved reference velocities give 13.39 m/s true versus 3.95 m/s under the source reduction. |
| DG-02 | **Sampling convention:** `gpusph3d.cu`: final reorder populates `m_dSortedVel`, `ShiftHash` changes accepted `vel_np1_d`, then the next `getCFL` reads the older sorted buffer. | Samples pre-remap velocities although the next physical solve starts from remapped velocities. Accepted post-remap sampling is the adopted Warp default. Its effect is distinct from DG-01; saved-state probes isolate both. |
| DG-03 | Extended z stencil revisits the populated 2D plane, multiplying raw remap/shift sums; inventory S2 / plan Q5. | Preserve as a historical compatibility control. Test single counting independently from full Taylor transport. No new default selected here. |
| DG-04 | Literal integer division `(3/2)` in point-implicit RK factor; inventory T4 / Q3. | Gives 1, not 1.5. Coefficient-only controls now distinguish literal 1.5/dt from the actual variable-step BDF coefficient while retaining source placement. Stage placement is a separate experiment. |
| DG-05 | Sorted boundary mask applied to unsorted pressure residual in trimmed convergence; inventory N6 / Q2. | Can select the wrong rows. Stable-ID selection is the intended repair; current compatibility oracle retains the source indexing for equivalence checks. |
| DG-06 | Shift BDF call repeats the previous shift in both history arguments despite an older-shift buffer; inventory S4 / Q4. | Not a consistent general shift derivative. Keep the displacement generator fixed when testing correct history bookkeeping. |
| DG-07 | Unnormalised/unchecked angle arguments and exact collinear exclusions; inventory N5 / Q1. | Can make angle tests undefined or exclude aligned/antiparallel cases. Geometry fixes need their own tests; do not smooth the cohesion cutoff at the same time. |
| DG-08 | Misordered surface-distance `clamp` arguments at `HashFunctions_cuda.cuh:1930`; inventory N8 / Q1. | Does not implement the apparent intended projection weight. Preserve the source expression in the oracle and test a specified corrected formula separately. |
| DG-09 | `particles.cu:Get_PT_derivs2_bounce_back` contains the no-op expression `vel[i] - veli`; inventory T1. | Record the implementation fact. Replacing it with an assignment changes the position-only bounce model, and earlier tests of velocity overwrite failed. Do not automatically adopt that change as a typo fix. |
| DG-10 | **Cell-membership convention:** source hashes at step entry but queries evolving stage positions through those old buckets; inventory N4 / Q7. | Complete live membership is a separate numerical-neighborhood change. Current geometry-only candidate widening preserves source membership and physical support; it does not repair or replace that convention. |
| DG-11 | `HashFunctions_cuda.cuh:1867–1879`: no-neighbor/no-fluid-neighbor returns occur after zeroing current shift but before updating `deltaU_BDF` at1960; `particles.cu:644` still subtracts that cache in the next position BDF source. | Confirmed source behavior, preserved by the port. Exact corner replay shows recorded shift zero while cached correction remains(−0.84094,−0.23077)m/s over hundreds of steps. Source-mode replay reproduces67tensorbits, clock and controller histories exactly. A separately declared cache-decay counterfactual from the same complete1.913479s state prevents this escape: tracked endpoint penetration5.272→0.098mm; all-particle maximum5.272→0.172mm. Cache-only original-IC2s matches all67tensorbits and11038numerical histories of the control, but coefficient+cache stops at1.628060s on an internal-motion guard. Thus the bounded corner fix does not qualify the full combination. This is distinct from the broader Q4 history-frame interpretation. |
| DG-12 | Surface limiter tests interior beta0 but emits adjusted beta below the threshold; `HashFunctions_cuda.cuh:1887–1900`, inventory S5/H2. | A surface raw-vector discontinuity (up to64× atR/dx4). Limiter-only hydrostatic check completes4s with KE−22.4%, but residual circulation persists. Explicit experimental correction; source oracle/defaults preserved. See the dedicated result below. |

Findings DG-03–10 carry the provenance and retention judgments in the linked
inventory; listing them here does not mean their repairs have passed trajectories.

## First cache-driven divergence — November 8

Both complete coefficient trajectories are identical through step7000,
t=1.432098s. At step7001, the only tensor change is the cached derivative of
UID206397: (−0.00055639,0.00005086)m/s becomes zero. Current recorded shift is
zero; positions, velocities, pressures and adaptive clock are exactly equal.
On step7002, maximum position/velocity/pressure differences are3.85e−8m,
1.30e−6m/s and0.0307Pa, involving9/29/124rows. Both replays exactly reproduce
their respective original-IC numerical histories. Later, the first collapse
and the1.628s internal-solve failure differ. This demonstrates propagation
from a small, causally isolated cache update; it does not make the full repair
qualified. Data: overnight-quirks-2026-11-07/cache-first-activation-analysis.json.

## Current local interpretation failure — November 8

History relabeling is a declared local consistency interpretation, not a uniquely
specified repair to the external solver. It completes individually, but adding
it to joint single counts and geometry/indexing repairs stops at1.578724s.
The last accepted state is finite (3.491m/s,9iterations,0.118mm penetration);
the next unaccepted solve reaches16.35mm internal motion atiteration51 and
requires candidate scale10.34 beyond8. Hold this combination and its live
successor. This failure does not itself establish a new dynGPUSPH defect.
A complete endpoint is reconstructed by exact controller/clock/metric replay
from8000→8112; unaccepted-trial capture is prepared for localization.

## Local frontend configuration quirk WF-01 — November8 (fixed)

AC dambreak initialConditions silently replaced an explicit CaseSpec.dt with its
targetDt parameter. The requested12µs run actually starts500µs and matches every
one of511control histories,48tensors and clock. The effective targetDt12µs run
has identical physical IC/c0/nu; it reaches4s but KE rises72%. Maintained case
setup now honors explicit dt with unchanged targetDt fallback; all3real CPU
setup regressions pass, including the explicit branch failing before repair.
This is a Warp frontend configuration bug, not an external dynGPUSPH defect.

## Pressure/shift consistency mechanism — November8 (remedy unresolved)

At3.916s,1.8µm RMS bulk shifting raises pressure/gravity RMS0.0188→0.0347m/s²;
geometry contributes0.0231m/s² force change, pressure remap0.000356. Independent
all-pair CPU sums agree with Warp to2.7e−5m/s². PaperEq25 and native source both
use the same symmetric pressure sum; analytic hydrostatic pressure on the saved
geometries leaves0.039–0.078m/s² imbalance, predominantly zeroth-order error.
This is a measured discretization/geometry mechanism, not a newly established
coding bug. No single tested history/count/startup choice explains the quieter
native result. Hard-fresh bounce fails sustained convergence and is distinct from
native hard-lagged sampling. KE grows while total K+PE falls in both controls.
User direction: trace the quieter active reference path before proposing a cure.
No new pressure correction is scheduled. D16/PGTIC_2 is an optional source flag,
but is disabled in this reference and is deferred from the current work order.
Next compare source-faithful controls and shared-input C++/CUDA/Warp stages,
including boundary timing, histories, membership and handoff. The measured force
jump alone is not a causal explanation of the circulation gap.
Report and videos: `.tmp/acsph-newmark/wedge-circulation-causality-2026-11-08/SUMMARY.md`.

## External wedge circulation and local T8 screen — November8

Actual unmodified dynGPUSPH FP64 wedge completes4.002468s/531steps with243caps
(231poststartup). First late cap at0.786468s; no measured penetration/blow-up.
It retains circulation, but final KE is17×lower and bulk vorticity7.5×lower than
the selected Warp FP32 combination. The retained column ratios are11.8×/5.4×.
Both cluster particles; reference lower circulation is not universal numerical
qualification. Wedge physical IC/c0/nu matched, with explicit FP32→FP64 mass
rounding, source clock/startup/model/membership differences. No new external-code
defect or cause is established by those ratios.

Local T8 velocity-only final-combination sampling remains explicit and held:
frozen step48passes at8instead of40, but fresh FP32 flags newcap atstep8 (200vs11).
Source full4s and the failed replay are exact. Both controllers on the failed
step8input cap200with identical physical fields, confirming trajectory effects
from earlier exits. No changed norm/threshold/default. Shift/history and bounce
circulation drivers are next. Report and fixed-range movies:
`.tmp/acsph-newmark/wedge-reference-circulation-2026-11-08/SUMMARY.md`.

## Local wedge residual sampling — November 8

The compensated-position/stable-distance Warp wedge reaches4s after observing
past its retained step48 iteration flag;10startup caps,0late caps and8trim exits.
An exact same-input test still takes40/trimmed in FP32 and39/trimmed in FP64;
this is not the previous local precision-only floor. The actual final-stage
residual is widespread near surface corners, while the final combined-state
kinematic norm passes (−5.61905 versus source stage−5.47279, target−5.5).
T8 remains a controller investigation, not a proven source defect or a selected
new stopping rule. The external dynGPUSPH wedge has not been tested here.
Residual circulation/rearrangement persist despite bounded evolution and
pressure slope error+0.0651%; no default promotion. Report:
`.tmp/acsph-newmark/wedge-convergence-2026-11-08/SUMMARY.md`.

## Local Warp cross-case convergence failure — November 8

The promising mixed variant passes endpoint stability/convergence screening for
TGV, periodic random flow and bounded random flow; dam break reaches2.45s with
7startup caps and no later caps or diagnosed penetration. TGV final velocity L2
error is0.582%, energy decay−0.223%, gauge-adjusted pressure L2 error6.267%.
Sloshing/column/wedge instead stop at0.234669/0.463400/0.715721s on sustained
velocity-residual nonconvergence. The pressure residuals pass; speeds stay below
0.0161/0.0211/0.0440m/s in the logged prefixes. Column/wedge pressure slopes are
within0.111/0.135% of hydrostatic. This is a quiet convergence failure, not a
blow-up diagnosis or a newly established external dynGPUSPH bug. FP32 absolute
arithmetic and the low-speed relative metric are avenues to investigate, not
proven causes. Complete accepted checkpoints and first flags are preserved.

This experiment explicitly extends the local pair path to periodic domains and
retains wall bounce in padded periodic sampled-wall cases. Earlier shift-off or
missing-bounce adapter attempts are not candidate qualification. See the
cross-case section of CANDIDATE_CHANGES_OVERVIEW.md for outcomes and provenance.

## Rejected Warp run: numerical blow-up — November 8

The Warp geometry/counting/history/actual-BDF-coefficient run is rejected as a
numerical blow-up despite reaching2s. Its evolution is visibly degraded. KE rises68.55→153.79J after the first collapse; K+PE rises
85.65J over1.85ms. Uninterrupted and split event replays match all67tensorbits,
metadata, clock and controller histories. Read-only phase tracing is also exact:
85.231J of kinetic gain is inside the dual-time solve,0.011J in subsequent
remapping, zero in the initial guess. This localizes the next pressure/momentum
and convergence investigation; it does not establish a new external-code defect.
All experiments retain the agreed timestep and stopping controls.

## Isolated compatibility implementation — 2026-11-07

DG-05 has an explicit `pressure_trim="stable-id"` option. Analytic selection,
particle-permutation and forced-trim checks pass. Short screens replay all19
trim-activated steps in the completed adaptive control with identical exits,
clocks, physical diagnostics and matching snapshots;67startup checkpoint tensors
are exact. The checked pressure norm changes, but it does not alter these exits.
This is not an independently rerun full2s candidate or a promoted default.

DG-07 cone normalization/collinear handling is isolated as Q1a
`cone_angles="normalized"`; source frozen cells and thresholds remain fixed.
Fixed-input default fields/history match and the corrected flag branch activates.
Startup and independent late screens through1.69s have no paired peak/iteration
flag or new cap. Original-IC reaches2.000150s/11394steps, retaining its first
1.344513s peak flag; unchanged observation then completes with19startup caps
only. Whole-run peak28.75m/s and pressure2.65MPa; integrated KE−0.211% versus
adaptive control. This is observed stability, not accuracy qualification. Cohesion-angle validation is
now separately implemented as `cohesion_angles="validated"`: scale/normalize
finite directions, clamp acos input, explicitly veto cohesion for zero/nonfinite
directions. The hard cutoff/strength/caps remain source behavior. Analytic and
actual-pair CPU and GPU activation contracts pass, and source GPU outputs are
exact. The selected real fixed input is unchanged, so its hydrodynamic effect
was unexercised there. Fresh30-step startup reproduces all 67saved tensors,
clock and histories exactly; quiet30-step histories are also exact. Collapse
screens now complete: first-collapse clock/controller histories exact, later-wave
flag at1.641573s retained, then unchanged observation to1.69s with peak20.29m/s
and endpointKE−1.04%. No new caps. Original-IC 2 s remains pending; no default promoted.

Overnight Q1b original-IC observation now reaches2.000088s after its retained1.376089s flag. Whole peaks25.84m/s and2.42MPa occur near1.83305s; KEintegral+0.167%, finalK+PE−2.46%, endpoint penetration0.133mm. Nineteen known startup caps only, post-startup maximum10iterations. Complete video and state reviewed; admitted to an experimental combination, not promoted to default.

DG-08 has an explicit Q1c `projection_clamp="distance"` option implementing
clamp(1-distance/dx,0,1). Unchanged-option all8shift outputs are bitwise exact;
corrected input changes2727shift/pressure rows and2682velocity rows. First flags
are retained at1.473659s and1.635119s in independent collapse windows. Same-state
unchanged late observations complete1.49/1.69s and the jets subside. The original-IC
trajectory now reaches2.000105s/11064steps after its retained1.392338s flag.
Whole peak22.515m/s/1.448MPa, KE integral−0.252%, finalKE−0.944% and
finalK+PE−3.45% versus control;
maximum penetration169µm versus118µm. Nineteen known startup caps only, maximum
nine iterations afterward. The late-switch38.38m/s/3.41MPa result remains distinct.
Observed stability does not establish accuracy or promote a default.
Other displacement/cohesion/collision/remap/history laws stay fixed.

DG-04 now separates coefficient and placement controls. `source-3over2` changes only the literal integer-division result, retaining source RK weights. `source-bdf` instead uses the actual leading BDF coefficient, including BDF1 startup and variable-step BDF2, with source weights retained. `row-source` changes placement alone, retaining the source 1/dt coefficient. Thirteen CPU algebra checks and eight GPU source/graph/eager fixed-input checks pass. All three controls complete fresh30steps with19known startup caps only; step20 costs12full/16trimmed/12full iterations versus source9full. The combined actual-BDF/row case reproduces the earlier200 cap and complete controller history exactly, checkedV≈−5.479 against−5.5 with normalstartup pressure/speed: a convergence stall, not blow-up. Actual-BDF coefficient with source placement is selected for quiet/event and then conditional full original-IC checks; the other two controls are diagnostic. No replacement is adopted.

Earlier DG-04 checks used source, row-implicit and alphaPI=1 options. The declared
row-implicit generalization adds a nonconverged startup cap (200vs9iterations)
and is held out. alphaPI=1 completes both late collapse observations, but retains
peak/cost flags; first-collapse peak23.61m/s, pressure3.51MPa, endpoint KE+14.31%.
The separate original-IC no-factor observation reaches2.000130s/11310steps after
its retained1.061091s flag: whole peaks33.13m/s/2.58MPa, KE integral−0.521%,
finalK+PE−3.90%, penetration0.128mm versus0.118mm. It has17startup caps versus
control19 and none afterward; maximum15iterations after startup. This is a
finite observation, not a preferred-default or accuracy verdict.

DG-03 is split into independent remap-gradient and shift-generation counts.
Both source counts preserve all8GPU outputs; cross-factor isolation passes.
Single-count first-collapse observations complete with peaks28.14/21.39m/s,
pressure3.02/1.94MPa and endpoint KE+3.00/−4.67%. First flags remain, including
a converged remap-only18vs7iteration cost flag. No full Taylor cross terms
are enabled. Separate original-IC observations now reach2s after retained flags:
remap-only whole peaks23.57m/s/1.76MPa, KE integral−0.477%, finalK+PE−2.91%;
shift-only24.91m/s/2.08MPa, KE integral−0.350%, finalK+PE−5.31%. Penetration
is0.138/0.179mm versuscontrol0.118mm. Both have19known startup caps only.
The joint repair now reaches2.000076s after retained peak/cost flags, with24.15m/s/2.03MPa, KEintegral−0.0127%,finalK+PE−0.82% and endpoint penetration0.119mm. Nineteen known startup caps only;max18iterations afterstartup. These nonadditive energy/penetration changes remain review findings even though the trajectories remain finite.

DG-06 now has an explicit experimental `shift_history="relabel"` interpretation:
relabel the older position sample by actual applied displacement before history
roll and omit the source incremental-shift BDF subtraction. Displacement and
field remapping are unchanged. Variable-step polynomial-motion, actual finalize/
roll and incompatible late-restart rejection contracts pass on CPU. GPU source
equivalence, fresh 40 steps and own checkpoint 30 → 40 restart now pass, with all 67
saved tensors, metadata, clock and controller histories exact. Original-IC observation now reaches2.000092s after its retained1.360948s flag, with peak30.51m/s, maximumpressure1.86MPa, KEintegral−0.335%, finalK+PE−2.37% and endpoint penetration0.113mm. Only19known startup caps, post-startup maximum9iterations. Full state/video reviewed; experimental combinations admitted, no default promotion. It does not guess missing older increments.

DG-10 has an explicit `cell_membership="live"` candidate. Its r2 implementation removes source-cell rejection from the certified
stage and remap adjacency, retaining the physical cutoff and fixed support.
Source mode keeps literal entry-cell semantics; candidate storage/motion guards
remain fixed. A0.31mm crossing fixture restores the supported interaction
without admitting an outside-support pair, and tested live moment/shift outputs
match complete physical operators. CPU contracts and GPU default equivalence, live graph/eager and compacted/full
traversal comparisons pass. Fresh30-step and quiet30-step screens complete
without flags. Startup x/v/p differences are at most5.96e−8m/3.80e−6m/s/0.00970Pa;
quiet clock drift is about1.4ns after30steps. Both collapse windows retain
velocity flags, followed by unchanged finite observations without new caps.
First/later peaks17.87/22.35m/s, endpointKE−6.87/−0.68%; the lower first peak
comes with a substantial dynamics change. Original-IC observation now reaches2.000181s after its retained1.320581s flag:23.22m/s,2.28MPa, KEintegral+0.795%, finalK+PE+1.59%, finalKE+12.46%, endpoint penetration0.144mm. Nineteen known startup caps only; post-startup maximum10iterations. Full state/video reviewed; experimental combination admitted, no default promotion. Source membership remains default.

Products and current state:
`../../.tmp/acsph-newmark/compatibility-screen-2026-11-07/`.

## Corner-contact failure exposed by the coefficient check — 2026-11-08

Actual-BDF coefficient with source RK placement reaches2s/11535steps, with
26.26m/s maximum speed and3.85MPa maximum pressure. It has19known startup
caps only, retains peak/cost flags, and costs41.04active minutes. It is held
from accepted combinations: one fluid particle, UID319523, reaches the closed
upper-left corner near1.824s, then leaves the left wall and ends5.27mm outside
at y1.3497m. Every other endpoint particle is below0.25mm penetration.
This is localized contact failure rather than bulk blow-up. An observer-only replay reproduces all67tensors, saved metadata, clock and controller histories exactly. It exposes DG-11: a stale position-history correction keeps pushing left while actual recorded shift is zero. A separate cache-decay counterfactual is required before attributing the escape solely to it; fresh/soft bounce and corner interaction are not yet exonerated. Preserve the coefficient
repair as an experimental option and investigate the geometry/contact coupling.
The unchanged joint-counting campaign continues independently.

## Timestep and dissipation coupling

The matched source uses beta=0.75*h/dtau, with dtau tied to the physical dt.
Its added momentum JST coefficients include beta*h and beta*h^3; the acoustic
divergence term also contains beta*h. Therefore a clock-policy change directly
changes stabilization coefficients as well as integration/stage histories.
Momentum JST does not generally vanish at convergence. This is a source-model
choice, not a newly established source bug or a measured attribution of the
observed peak difference. Keep it explicit in D1/D2 ablations; a fixed-h temporal
refinement of this source algorithm also changes these coefficients.

The extra cohesion and wall-collision displacements have another clock coupling:
unlike the main Michel displacement, they have no explicit dt multiplier.
Changing the number of physical steps changes how often these geometric
increments and their field remaps are applied. For example, the cohesion cap is
0.01h = 15 micrometres here; its nominal increment/dt scale changes with dt.
This is not a measured attribution of a velocity peak. Q4 tests position-history
contamination separately, while D5/D6 test removing the extra displacements;
neither effect should be folded into a claim of ordinary integration error.

## Departures that are choices, not source bugs

Soft/fresh position-only bounce 0.5 is already enabled in the port. Momentum JST,
cohesion, collision shifting and other source-only additions have separate
published/empirical justifications and planned ablations. FP32 screening at
velocity target −5.5 / pressure gate −4.5 is an explicit accuracy/cost choice.
Those decisions must not be mixed into the defect count or described as fixes.
The rejected stale-function namespace was a Warp experiment harness bug, not a
dynGPUSPH defect; it remains excluded from all controls.

## Evidence and campaign status

Timestep findings: `../../.tmp/acsph-newmark/timestep-investigation-2026-11-07/`.
Ten focused tests and bounded adaptive/restart/replay/startup checks pass; full
long-time validation is still part of the campaign. Default implementation/validation:
`../../.tmp/acsph-newmark/adaptive-clock-default-2026-11-07/`.
Execution and numerical screening remain in [ACSPH_PLAN.md](../../ACSPH_PLAN.md);
performance measurements remain in [ACSPH_REFACTOR_PLAN.md](../../ACSPH_REFACTOR_PLAN.md).

## Hydrostatic external control — November 8

The actual external FP64 library completes the matrix hydrostatic geometry to
4.004130s,670steps, zero caps, median10iterations (post-startup maximum11).
Selected Warp FP32 stops0.463400s with69/80caps despite similarly quiet motion.
External peak0.024887m/s, final0.006589m/s; pressure-slope error+0.2003%; no
measured penetration. This is not a new external defect: it establishes a
working comparison for the local convergence floor. Exact physical geometry,
fluid pressure, density and masses are verified. External startup/clock,
hard bounce, repeated shift/remap and source history/trim remain in use; its
point-list reader seeds wall pressure at zero. Precision and these choices
must be isolated before assigning cause. Library/oracle and historical paused
run remain unchanged. Data/video: dyngpusph-hydrostatic-2026-11-08 under the
ignored ACSPH experiment root.

## Isolated local FP32 convergence gap — November 8

Fresh hydrostatic repeat +9individual FP32 perturbations all stop0.463400s on
persistent velocity caps; pressure converges, motion remains quiet, no paired
peak flag or penetration. Taken clocks are exactly identical. Reversing selected
count/cohesion/history/trim choices or changing point coefficient/bounce/shift/cache
does not repair it. Three choices have no observable field/controller effect on
this prefix; pressure trim changes only already-small checked pressure norms.

An exact capturedstep30reload reproduces the FP32cap200 and every iteration row.
The identical quantized input/history/model evaluated in FP64 converges in11,
including fresh FP64 graph validation. Maximum output differences are1.95e−7m,
2.62e−5m/s and4.84e−4pressure units. This is a local precision diagnostic,
not a new external dynGPUSPH defect or a full promoted FP64 trajectory. Same-input
BDF/RK tests expose absolute-position cancellation and increments lost to split
rounding; next isolate position arithmetic with FP32 velocities/pressure and
unchanged −5.5/−4.5 targets. No model/default acceptance follows from this batch.
Evidence/video: hydrostatic-ablation-2026-11-08 under the ignored ACSPH root.

## Local FP32 position-update repair — November 8

This is a Warp-port arithmetic issue, not an observed external source bug.
On exactly the same captured input, changing position arithmetic alone turns
cap200 into convergence11–12 while velocity/pressure stay FP32. Difference BDF
alone fails; split RK world-coordinate additions lose sub-ULP increments.
Compensated displacement coordinates preserve them and carry low coordinate
bits between physical steps. Relabeled-history displacements exclude mesh
shift; low coordinate bookkeeping includes it.

Fresh original-IC compensated FP32 hydrostatic completes4s/646steps at the same
−5.5/−4.5 targets, two startup caps and none afterstep30. Pressure-slope error
+0.160%, no measured penetration. Peak0.03674m/s, final0.02959m/s and
KE7.133e−6: residual motion remains greater than the external FP64 control
(final0.00659m/s,KE6.130e−7), which also differs in source choices/startup/clock.
Do not attribute the remaining difference to precision alone. No default/model
promotion; same-path restart is now exact in the follow-up; cross-case transfer remains pending.
Data/video: hydrostatic-position-arithmetic-2026-11-08 under the ignored root.

The simpler combined-RK and difference-BDF+combined-RK absolute forms both stop
at0.532150s/91steps with64caps. Their fixed-input success does not transfer to
the evolving trajectory; retain them as isolation evidence, not accepted repairs.

Hydrostatic-rest quality is not accepted: compensated KE grows50.5× between1s
and4s. Next establish restart equivalence, then isolate shift/remap on this
converging representation; the earlier absolute-coordinate ablations could not
reach this interval because of the residual floor.


## Warp-only periodic displacement precision loss — November 8

This finding belongs to Warp/core arithmetic, not external dynGPUSPH.
`warpSPHCore/math/wp_distance.py:moduloDistanceComponent` projects each
coordinate, then `mod_warp` adds/subtracts half the domain span even for local
pairs. The hydrostatic fixture has periodic neighbor-domain flags outside its
wall layers, so this path runs for ordinary nearby particles. At FP32 box-scale
precision, recentering coarsens their small separation before the gradient is
evaluated. This is separate from absolute-position BDF cancellation.

On the same frozen step334coordinates/pressures, independent FP64 Wendland2
quadrature changing only the pair vector gives pressure-force RMS error
5.860e−4m/s² legacy versus1.530e−6stable (~383×). Pair-vector RMS error drops
2.757e−8→1.201e−10m. No broken pair antisymmetry was observed in this actual
state; a near-ulp unit-box fixture demonstrates that additional possible flaw.

Explicit experimental `pair_distance='stable-periodic'` takes the direct
coordinate difference and wraps only outside the nearest-image interval,
including the existing positive-half-box tie convention. Solver closures,
moments, residuals and cone use it consistently; external shifting still uses
legacy geometry in this isolation. Shared core and oracle remain unchanged.
The actual slow input now takes11FP32iterations with full residual−5.51704
(target−5.5), versus112/trimmed source and11/full FP64. Adding FP64 pressure
summation/gradient is unnecessary: those stable-distance combinations also
stop11/full. Rounded coordinates/P/V in otherwise FP64 arithmetic likewise
reach11/full. The earlier gradient64-only52iteration result still consumed
already-rounded native pair displacements and retained the floor.

**Shared-framework audit:** the same Warp routine supplies many non-ACSPH
operators. Independent Torch Verlet-motion recentering and search position
round trips also lose local bits; a new negative control proves a missed
inside-support neighbor. An isolated Core candidate repairs these paths and
aligns native direct/prepared geometry, with focused CPU/Warp CUDA checks.
Native CUDA and frontend-copy/trajectory integration remain; installed Core is
unchanged. This broadens the Warp/framework issue, not the external dynGPUSPH
bug list. See the current ACSPH_PLAN.md audit and its compact result link.

**Cross-case screen with compensated positions:** five matrix endpoints complete,
including sloshing to 7 s; its two late trimmed solves and 156-iteration pressure
solve remain. Wedge still misses the full velocity target at a 40-versus-12
iteration flag. Marrone flags one fast surface particle while meeting full
residual targets. The hydrostatic repair does not establish a framework-wide
cure; these remain Warp-port diagnostics, not newly attributed external defects.
The current ACSPH_PLAN.md table links every movie and complete first-flag state.

Thus the captured FP32 floor has a concrete arithmetic cause; the source
five-sample plateau/trim rule separately amplifies its iteration-count
sensitivity. A lower trimmed count alone remains no repair. Fresh original-IC
4s controls now pass post-startup full convergence with regularization enabled
and disabled. Raw-off maximum112→11iterations,6→0trimmed exits; source gates and
accepted clocks exact. Residual circulation remains with regularization enabled;
raw-off local final speed increases47.7% despite nearly unchanged KE. All runs
retain2startup caps; the first also caps200in identical-input FP64, with almost
the same decreasing residual. Cross-case/restart/shifting geometry remain open;
no defaults or full-FP64 trajectory promoted.
Products: hydrostatic-fp32-operators-2026-11-08 under the ignored experiment root.

## Quiet FP32 floor versus stopping-rule sensitivity — November 8

Two effects must remain separate (inventory T10/D7). On identical saved
step334inputs, FP64 reaches the full target in11iterations; FP32 never does.
Its final full norm is1.117× the target, versus1.111× with FP64 pressure
summation. This is an unresolved FP32 arithmetic floor.

The external `gpusph3d.cu:1443–1472` has a separate five-sample plateau test:
it compares the range of log10 velocity metrics with0.001times their mean
absolute magnitude, then enables the95% trimmed norm. The explicit port
preserves this source behavior. In the frozen FP32 history it first triggers
after iteration111; FP64 pressure summation shifts that to58 (pair arithmetic
to61). The following iterations112/59/62stop through the trimmed norm.
The lower counts therefore do not demonstrate faster convergence of the full
system. Small changes to noisy plateau fluctuations alter a discrete stopping
choice while the full residual floor remains almost unchanged. Record as
stopping-rule sensitivity; no mixed-precision repair or speedup accepted.
The underlying spatial/operator arithmetic and approximate stop policy need
independent checks. Targets, source behavior and frozen oracle remain intact.
Detailed fixed-history review: hydrostatic-transition-video-2026-11-08/
residual-plateau-review.json under the ignored experiment root.

## Surface-beta limiter consistency — November 8

DG-12 (S5/H2): external `HashFunctions_cuda.cuh:1887–1900` tests
`length(beta0*R*C) < 0.5*(R/dx)` but emits `beta*R*C` below that threshold;
above it emits the full capped vector. Surface beta differs from interior
beta0. AtR/dx4,beta0=64,beta=1 this gives a64× discontinuity in emitted raw
magnitude before later projection/caps. The frozen oracle preserves it.

Explicit Warp `shift_limiter='adjusted-beta'` tests/emits beta consistently,
with source coefficient0.2 and all other controls unchanged. Unit fixtures
verify continuity/interior equivalence. Fresh original-IC FP32 hydrostatic4s
then passes convergence: no new flags, no late caps, max12iterations after30.
Final KE−22.4%, pressure-slope error+0.1599%→+0.1409%, but final maximum speed
+6.35%, KE still grows42.9× after1s and paired fraction rises. This is a local
consistency correction, not a complete paper-law replacement or accepted
hydrostatic/default repair. Coefficient0.5 and velocity scale remain separate.

Local arithmetic diagnosis on the fixed raw-off slow input is distinct from
an external defect: FP64 pressure sum/gravity with FP32 native gradients gives
59iterations, FP64 pair coefficients plus sum gives62; both still trimmed
(full velocity metrics approximately−5.454 versus target−5.5). The full floor
is essentially unchanged; earlier plateau/trim activation explains the lower
count. Independently
rounding geometry, pressure storage or velocity storage to FP32 in otherwise
FP64 solves each still gives11/full. No changed clock, trajectory drift or
restart transient is involved. Remaining spatial/coupled arithmetic unresolved.
Products/table/videos: hydrostatic-arithmetic-limiter-2026-11-08/SUMMARY.md.

## Hydrostatic displacement diagnosis — November 8

The same compensated FP32 step500restart reproduces all146remaining steps
exactly, including51tensor fingerprints, metadata, histories and clock. A
model/frame switch at restart is still a different experiment.

Original-IC4s ablations locate the sustained motion in shift/geometry coupling:
whole shift-off lowers final KE686× but introduces35late caps; velocity-remap
off scarcely changes KE, pressure-remap off reduces it23.1%. Immediate remap
slightly removes KE while dual-time solves add it. Raw regularization off
retains cohesion/collision/remap and lowers final KE99.5×, final speed0.00495m/s,
pressure slope+0.156%, no late caps. Cohesion-off lowers KE7.53× but slope
−0.384%. Brief112/123iteration bursts remain, and the actual raw-off slow
input now gives112FP32/trimmed versus11FP64/full on identical stored inputs. This is not automatic
numerical acceptance or a newly established external implementation defect.

First-step shift62.7µm versus physical0.835µm, no wall collision then. Source
raw law and its interior-beta limiter test were checked against external
HashFunctions_cuda.cuh; the S5 limiter-only consistency control is now tested
above; coefficient/scale remain untested. Disabling a regularizer is diagnostic; particle-distribution and
cross-case costs still matter. No defaults change. Videos/table:
`.tmp/acsph-newmark/hydrostatic-shift-components-2026-11-08/SUMMARY.md`.

Actual slow-solve precision isolation is complete: raw-off step334/t2.050900s
replays from original ICs with all334controller rows exact. Its FP32 frozen
solve reproduces every tensor and112iterations, then exits95% trimmed
(fullεV−5.45192,checked−5.60728). Identical input/history/model/dt in FP64
converges11/full (−5.55485), fresh graph validation passed. Remaining local
arithmetic sensitivity survives compensated position bookkeeping; no trajectory
drift or foreign restart is involved. Next isolate geometry/force evaluation,
not adopt FP64 or silently relax tolerances. No new external defect established.


## Matrix checkpoint forcing RC-03 — November9 (repaired and qualified)

The matrix restart hook restored particle/BDF/controller tensors but omitted the
saved gravity configuration. Sloshing's first step after the step704 restart used
[0,-1] instead of[-.056005765,-.998430431], a .550m/s² acceleration error. The
next postStep restored the intended forcing, but the transient altered the later
trajectory. The affected continuation is retained and excluded from comparisons.

The hook now restores the saved gravity inputs before any RHS and retains case
phase diagnostics. A fresh uninterrupted7s run is exact through the original
704step prefix; its3172steps replace the affected3086step observation. A ten-step
restart matches every state/controller tensor, first-converged residual history,
gravity input and timestep bitwise. Seventeen focused configuration/restart tests
pass. This repair adds no force/model term. It qualifies same-path restarts;
changing numerical pathways may still legitimately change a later trajectory.
Evidence: `fluid-matrix-matched-viscosity-2026-11-08/warp-forcing-repair/`.

## Reference output mass cache RC-04 — November9 (measurement handled)

The private native point-mass initializer updates the solver's GPU mass array;
its output-only binary writer cached the original host masses before that input.
Accepted-step metrics and owner NPZ fields contain the correct matched masses.
For those binary observations, analysis uses the checked input masses in fixed
original particle order. Raw snapshots remain intact. Final measurements prefer
the owner NPZ state and agree with accepted metrics. This is adapter output
bookkeeping, not an upstream dynGPUSPH equation defect or a physics change.


Matched-viscosity matrix outcome (November9): both implementations reach all
seven endpoints. Wedge has26/234poststartup caps in Warp FP32/native FP64,
with almost equal small peak speeds .0341/.0337m/s. The remaining convergence
issue is shared by the external solver and cannot be assigned solely to FP32.
Closed bounded-vortex pressure means differ (.312/.943); this is retained as a
pressure-datum/consistency observation, not labeled a blow-up or fixed by a new
term. Full result and videos: `fluid-matrix-matched-viscosity-2026-11-08/`.
