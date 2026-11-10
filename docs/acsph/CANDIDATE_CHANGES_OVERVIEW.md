# ACSPH: every candidate change vs the authors' code, side by side

**Restored-source row (10 November):** source shift/remap counts and source BDF
history complete all seven native FP32 endpoints, without poststartup caps.
Hydrostatic RMS 3.035→0.641 mm/s; wedge late caps 71→0, with slightly higher final
residual motion. TGV pressure L2 worsens 6.216→7.124% (external 2.991%). Source-code
compatibility restoration is not a universal accuracy improvement; warnings,
18 startup caps and 13 trimmed exits remain. No default or new FP64 qualification.
Full-tail videos and exact configuration/results are recorded at the plan tops.

**User review (10 November):** corrected corner footage shows a descending
bubble rather than an explosion; user accepts it. The source-count/history
configuration proceeds to the seven-case matched-viscosity native FP32 fluid
row. This supersedes the prior unresolved corner-quality note, without changing
any numerical operator or default.

**Video correction (November10):** original-IC comparison middle column skipped
the final~0.1s. Corrected full/corner videos use an unchanged, bitwise-verified
tail replay. The left-wall curl is real and remains a visual-quality question;
2s completion/full convergence alone do not accept that behavior. Historical
external dynGPUSPH also curls at the corner, with different shape/timing. No
new numerical choice or default is introduced; plan tops record the correction.

**November10 original-IC source restoration:** Fresh original-IC native FP32 with restored source shift/remap counts and source BDF history completes 2.000221s/11093steps without caps/guards; all full residual targets met. Peak pressure 1.509MPa versus previous 9.489MPa; speed 26.38m/s. Earlier local single-count/relabel path fails at1.6413s. First paired warning and complete states retained; video includes1s and actual-source FP64 context (historical−8). Benefit survives original ICs; individual IC attribution, combined native FP64/matrix and remaining membership/cohesion/boundary audits open. No default promotion.

**Native implementation work — November9:** the qualified local controls are
integrated on main. C++/CUDA primal execution and performance checks are in
[ACSPH_REFACTOR_PLAN.md](../../ACSPH_REFACTOR_PLAN.md). This changes execution,
not the retention status of the 44 numerical choices below. Seven endpoints
are reached on the new native path, with sloshing deviations, Marrone pressure
differences and shared wedge caps still explicit; no new numerical default is
promoted. The user rejects the native dam-break surface. A local dot/length
contraction repair is tested, but the repaired native path remains unqualified;
remaining ordering/normal sensitivity is implementation work, not a new scheme
choice or a change to the retention table.

**November10 native precision diagnosis:** Q1a/N5's inherited collinear-cone
exclusion is now isolated in saved inputs: all 52 observed source/FP64 classifier
flips are angular, with source cosine=1 rejections. The existing normalized/clamped
FP32 cone repair exactly reproduces the cone-only FP64 intervention for full TGV
and Marrone trajectories, and reduces native hydrostatic RMS 3.035 → 0.315 mm/s.
Whole native FP64 gives 1.772 mm/s and retains the literal source cone quirk. All
three endpoints complete without poststartup caps/recorded penetration; Marrone's
first paired speed flag at 1.962 s remains. This is an additional individual/native
screen, not acceptance of the previously rejected geometry bundle or a new
default. Normal-sum compensation is a separate local arithmetic diagnostic and
does not cure circulation. Full results, purpose labels and costs are in
[ACSPH_REFACTOR_PLAN.md](../../ACSPH_REFACTOR_PLAN.md). Future comparisons include
full-FP64 controls with equal stopping tolerances.

**November10 full qualification outcome:** source/repaired native FP32 and FP64
complete the seven-case fluid matrix. Hydrostatic repaired RMS agrees within
0.075% across precision, wedge post-startup caps fall 71 → 0, and sloshing pressure
bands improve. RC-05 wrapping passes periodic cases individually/combined but
leaves the ≈6.22% TGV pressure gap. Normal-sum compensation remains a separate,
unresolved arithmetic combination (Marrone peak pressure 321).

**Previous single-count/relabel 320k qualification fails:** source cone stops at 1.64130 s on the coverage
guard; repaired cone stops earlier at 1.47781 s on a new 200-iteration cap. Accepted
speed peaks are 33.36/41.11 m/s and pressure peaks 9.49/7.74 MPa. The source's rejected
next trial reaches 250–475 m/s and up to 22MPa; it is not accepted physical evolution.
All eight same-input Warp/native × FP32/FP64 × cone controls also hit the coverage
guard. This is not solely a native-kernel or FP32-only failure on that state; a
fresh full-resolution FP64 trajectory and external reference response are not
established by this promoted-state diagnostic. Retain the quiet-case cone repair
evidence, but do not promote it as generally robust, accept the old rejected
bundle, or mark all 44 choices resolved. Complete cap/failure/peak states and videos
are retained under ignored native-primal study roots; current plans record them.

**November10 direct external-kernel audit:** same-state checks at the initial
9.49MPa burst and later floor pocket find no substantive mismatch in pressure
contributions, wall closure, moments/surface flags or full residual assembly.
Actual dynGPUSPH CUDA functions are called unchanged; corrected physical-only
mapping gives zero surface-flag differences. Frozen FP32/64 solved controls remain
bitwise exact. This is implementation-consistency evidence, not a new candidate,
repair or full-trajectory pass. Next compare shift/remap/history transfer while
preserving explicitly agreed deviations. Details are at the top of both plans.

**November10 source-path ablations:** restoring original repeated shift/remap
counts and original history handling lets native FP32 complete the previous
failure trial at 1.641343 s. All combined steps meet full residual targets with
no caps. Burst energy falls 383.664→282.149 J (actual source276.796 J), and end-
burst source pressure RMS difference falls35.63→6.58 kPa. Isolated count changes
and source history improve this window, but count effects are nonadditive and all
variants retain paired-speed flags. This weakens acceptance of the provisional
single-count/relabel combination on the original320k case; it does not promote
triple counting as a paper improvement or discard earlier individual-IC results.
This is original-code compatibility evidence, not a new filter/operator. Further
membership/cohesion/boundary comparisons and original-IC qualification remain.

**November10 backward restart diagnosis:** actual dynGPUSPH from the native
1.435924s checkpoint completes the native failure trial at1.641343s with no caps.
Starting later still reproduces the severe pressure/energy burst. The matched-start promoted native FP64 control still rebounds to 359.754 J and
has a new 200-iteration pressure cap; the late control retains 383.664 J. This does not accept/reject a numerical choice,
prove a particular defect or qualify2s robustness. State/history transfer and
original source behavior remain explicit; see both plan tops for the comparison.

**November9 comparison update:** the best combined variant with explicit matched
viscosity reaches all seven supported fluid-row endpoints, as does actual external
dynGPUSPH. Wedge retains26/234poststartup caps (Warp FP32/native FP64) in quiet
fields. This second view does not promote all44choices or erase previous failed
collapse runs. Viscosity mapping and checkpoint forcing are wrapper repairs,
not extra physical terms; periodic/roll inputs are separately qualified reference
case adapters. The fresh sloshing run and ten-step exact restart gate replace an
affected continuation. Result/video: `fluid-matrix-matched-viscosity-2026-11-08/`
under the ignored run root.


## Quick campaign status — 2026-11-08

**The implementation quirks are not all resolved.** Several isolated original-IC
FP32 observations reach 2 s, retaining their first deviation flags. The November 8
combination below is rejected as a numerical blow-up because of bulk energy injection
and visibly degraded evolution. Remaining
repairs have short-window or restart evidence, as listed below. They remain
experimental; finite evolution alone does not establish accuracy or adoption.
Actual maximum post-remap speed is already the adopted timestep default.
“Expected” describes the reason for an untested check, not a promised improvement.

Table reporting: each experimental row carries a purpose label independently of
its outcome: source match / restored source quirk, quirk repair, paper consistency,
local interpretation, ablation or new model. Partial source matches say what is
still different. In the current wedge table, triple shift/remap counts deliberately
restore source duplicate visits against a single-count baseline; source history
restores quirky original bookkeeping; hard-fresh bounce is only a partial source
match. None of those labels means accepted or paper-consistent.

**Current constraint (user, November8):** explain the active paper/reference path
before proposing new terms. No pressure-gradient correction is scheduled merely
because a force imbalance was measured. D16 is an existing optional native flag,
disabled in the reference; enabling it is deferred, and would be a model change.

### Equal-viscosity hydrostatic check — November8

**Comparison setup repair:** actual native nu0/alpha0 reaches4s/670steps, no
flags/caps/penetration. Median11iterations, max16after startup. Initial physical
arrays and670native clock entries are exact; only alpha changes from old native.
Final KE2.692e-6J versus Warp7.238e-6, bulk vorticity .1495/s versus .1947.
The previous viscosity-mismatched ratios shrink11.81→2.69 for KE and5.36→1.30
for vorticity. Mean hydrostatic slope differs+.2175% native/+.1510%Warp.
Residual motion remains; this is not evidence of a new missing pressure term.
Report/video: `.tmp/acsph-newmark/hydrostatic-viscosity-match-2026-11-08/`.

### Active-source trace: viscosity setup mismatch — November8

**Comparison-setup repair, not a new term:** native input alpha=.01 produced
effective wedge viscosity .0027684m²/s versus Warp1e-6, and column .000432563
versus Warp0. Previous circulation ratios therefore do not isolate precision or
implementation. Shared-state FP64 momentum agrees to2.97e-13m/s² when the active
coefficient matches; native trace itself is exact170steps/11observations. Fresh
native alpha0 wedge reaches4s: KE4.06×Warp and bulk vorticity1.71×Warp, reversing
the old comparison;243late caps remain, first new cap at .674468s, no measured
penetration/blow-up. Original reference retained.
The Lobovsky comparator already mapped effective viscosity correctly.

### Wedge causal isolation — November8

Shifting disturbs pressure/gravity equilibrium at fixed physical time:1.8µm RMS
bulk shift gives0.0231m/s² force jump, almost entirely geometry rather than pressure
remap. Independent sums validate the sampled Warp pressure force to2.7e−5m/s²;
analytic hydrostatic imbalance is0.039–0.078m/s², mostly symmetric-sum consistency
error shared by paperEq25/native formula. This is not a new coding-defect verdict.
Raw-off/source-history/source3×shift increase4s KE127/125/25%; source3×remap−4%.
Reference-firstdt12µs increasesKE72% despite no paired flag. Hard-fresh bounce
stops at2.972s/50consecutive caps. Preserve all first flags; no accuracy/default
promotion. Local CaseSpec.dt precedence bug is fixed separately (3CPU regressions);
its ineffective setting run exactly reproduces the control. Next: source-faithful
wedge control and same-input external C++/CUDA versus Warp operator/stage tracing,
including boundary sampling, histories, membership and state handoff. The measured
shift/force coupling does not yet explain the reference circulation gap.
Report/videos: `.tmp/acsph-newmark/wedge-circulation-causality-2026-11-08/SUMMARY.md`.

### External circulation and T8 screen — November8

The actual external FP64 wedge reaches4.002s but caps243/531solves (231late).
Its residual KE is17×lower and bulk vorticity7.5×lower than selected Warp;
retained column ratios are11.8×/5.4×. Both rearrange/cluster particles. Exact
physical IC/c0 checked for wedge; raw nu matched but effective viscosity differed
as corrected above; startup/clock, precision and source model
choices differ. This is not a one-choice attribution or an external accuracy pass.
T8 velocity-only combined-position sampling is now explicit and **held**:
fixed input40→8with exact predicted fields, but fresh original-IC FP32 flags
newcap atstep8 (200versus11). First exit changes atstep4; same failed input under
both controllers caps200and returns identical physical fields. Source4s is exact
511histories/48tensors/clock; failed replay also exact. No looser threshold,
default or full FP64 trajectory. Next isolate shifting/history/bounce drivers.
Report and videos: `.tmp/acsph-newmark/wedge-reference-circulation-2026-11-08/SUMMARY.md`.

### Current wedge follow-up — November 8

With N2 compensated positions and N3 stable solver geometry, the unchanged wedge
observation reaches4s/511steps:10startup caps,0late caps,8trims, peak0.04451m/s.
Residual circulation and particle rearrangement remain; final pressure slope+0.0651%.
The original step48 paired iteration flag is retained. Exact replay/reload gates
pass, and same-input FP64 still takes39/trimmed versus40FP32. This differs from
the hydrostatic precision-only floor. Actual last-stage εV−5.47279 misses while
final combined-state kinematic εV−5.61905 passes. T8 sampling is now the next
explicit controller investigation; accepted-state momentum/pressure and earliest
passing iteration still need checks. No changed default or full FP64 trajectory.
Report/video: `.tmp/acsph-newmark/wedge-convergence-2026-11-08/SUMMARY.md`.

### Cross-case result — November 8 (earlier absolute-coordinate cohort)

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

### Hydrostatic ablation — November 8

Repeat +9one-choice FP32 trials all fail quiet velocity convergence at0.463400s,
with exactly equal taken clocks, pressure converged and no paired speed flag or
penetration. Restore source remap/shift/cohesion/history/trim individually; test
actual-BDF point coefficient, hard fresh bounce, shift-off and cache decay:
none repairs it. Cohesion, hard bounce and cache variants are bitwise identical
to the selected control here; legacy trim changes pressure norms without changing
fields. These quiet-case results do not settle Lobovsky acceptance.

The same captured failing input gives FP32cap200 versus FP64convergence11.
Position-only FP32 isolation now identifies a local implementation cause: source
and difference-only BDF cap200; combined final position increments converge12;
compensated displacement unknowns converge11. Velocity/pressure arithmetic and
stopping targets are unchanged, and all choices pass fresh graph validation.
The new default path exactly reproduces the captured solve and full80step prefix.

**H6/N2 now has fresh-IC FP32 hydrostatic evidence:** compensated coordinates
complete4s/646steps, two startup caps and none afterstep30, final pressure-slope
error+0.160%, no measured penetration. Peak/final speeds0.03674/0.02959m/s;
residual surface/side circulation persists, with50.5× KE growth from1s to4s. This is a convergence repair, not a
hydrostatic-rest or cross-case acceptance. Full same-path restart equivalence is now confirmed;
slosh/wedge transfer remains open; no default or FP64 promotion. Both simpler absolute-coordinate trajectories still fail sustained convergence
at0.532150s/91steps (64caps), despite solving the fixed captured problem. Products:
`.tmp/acsph-newmark/hydrostatic-position-arithmetic-2026-11-08/`.
Earlier ablation table/figure/all10videos:
`.tmp/acsph-newmark/hydrostatic-ablation-2026-11-08/`.

### Compensated hydrostatic: displacement diagnosis — November 8

Complete same-path step500restart matches all146remaining solver rows, clock,
metadata and51tensor fingerprints; no same-path relaxation transient. Enabled
control also matches after adding explicit displacement/field-remap switches.
All tests below use fresh original-IC FP32, same −5.5/−4.5, full4s/646steps.

| Diagnostic | Effect on final KE versus compensated control | Caveat |
|---|---:|---|
| Whole shift/remap off |686× lower|35post-startup caps; not an accepted replacement. |
| Velocity field remap off |2.84% lower|Circulation remains. |
| Pressure field remap off |23.1% lower|Circulation remains. |
| Source remap / shift multiplicity |1.63% /34.2% lower|Neither removes growing motion. |
| Cohesion displacement off (S7 / D5) |7.53× lower|Pressure slope drifts to−0.384%;123iteration burst. |
| Raw regularization off (S5 diagnostic / H2) |99.5× lower|Final speed0.00495m/s, slope+0.156%; no late caps, but112iteration burst near2.05s. |

Control immediate remap removes a little KE; growth occurs in subsequent dual-
time solves. This implicates displacement/geometry coupling, not immediate
velocity interpolation as its main source. Raw-off retains cohesion, wall
collision and field remapping. First-step shift62.7µm versus physical0.835µm;
no initial collision activation. No observed blow-up/plane penetration in these
runs, but retained iteration flags prevent unconditional screening acceptance.
The actual raw-off slow solve now reloads exactly at112FP32iterations; identical-input FP64 converges11/full residuals. Compensated positions do not remove every quiet FP32 arithmetic issue.

This is case-specific evidence, not a paper-law or global-default verdict.
The S5 limiter-only candidate now completes fresh FP32 hydrostatic4s/646steps:
final KE22.4% lower, but final speed6.35% higher and KE still grows42.9× after1s.
No post-startup caps or new flags; same source control exact48tensors/646rows.
It removes the source interior-beta/adjusted-beta threshold discontinuity, but
is not a hydrostatic-rest repair or accepted global default. Coefficient/scale
checks remain separate. Fixed-input local FP64 pressure sums change the quiet
112iteration burst to59/62 through earlier plateau/trim activation, with almost
the same full-residual floor; each independently FP32-rounded
geometry/P/V storage diagnostic in otherwise FP64 arithmetic remains11/full.
No new external defect is established by a local removal. Compact table and
all recorded/checkpoint video links:
`.tmp/acsph-newmark/hydrostatic-shift-components-2026-11-08/SUMMARY.md`.

### FP32 pair-distance arithmetic — November 8

The quiet fixed-input floor is traced to periodic distance recentering in Warp
core math (N3), separate from compensated position BDF (N2). Solver-only stable
minimum-image differences retain FP32 physical fields and native operators:
actual slow solve112/trimmed→11/full, matching the FP64 count at unchanged
−5.5/−4.5. The earlier gradient64-only52iteration diagnostic retains native pair
vectors and does not repair the floor. Same-state FP64 quadrature isolates a
~383× reduction in distance-induced pressure-force error. No shared-core or
oracle default is changed; original-IC4s enabled/raw-off controls are complete: stable raw-off max112→11iterations,6→0trimmed exits. Both stable rows meet full targets afterstep30;2startup caps remain, first also caps in FP64. Enabled circulation persists; no default or cross-case qualification.
The shared-framework audit additionally reproduces a missed inside-support
neighbor caused by position wrapping. An isolated Core candidate repairs shared
Warp geometry, Torch motion checks and search preparation; native direct/prepared
geometry is aligned. Focused CPU and bounded Warp CUDA checks pass. Installed
Core remains unchanged; native CUDA, independent frontend copies and trajectory/
restart integration remain before global rollout. This remains N3 arithmetic.
Combined N2/N3 matrix screen: five supported endpoints, including sloshing to
7 s, but two late sloshing trims and a 156-iteration solve remain. Wedge stops
at a 40-versus-12 iteration flag; Marrone at a one-particle +33.7% speed flag.
Hydrostatic repeats all 32 saved states exactly and still circulates. These
results hold global adoption pending the remaining geometry/trajectory work.
This is an implementation arithmetic candidate within the existing44choices,
not a new physical term or a proof that shifting/cross-case accuracy is resolved.

### Hydrostatic external control — November 8

Actual dynGPUSPH FP64 through its unchanged wrapper completes4.004130s,
670steps, zero caps; median10iterations and at most11afterstep30. Peak speed
0.024887m/s; final pressure-slope error+0.2003%, no measured penetration or
sampled blow-up. The selected Warp FP32 combination stopped0.463400s with
69/80capped solves. Physical geometry, mass/density and fluid pressure seeds
match exactly; external precision, startup/clock, hard bounce, repeated
shift/remap/history and source trimming differ. Its input reader seeds wall
pressure at zero. This is a working external diagnostic, not attribution to any
one option or acceptance of the selected combination. Data/video:
`.tmp/acsph-newmark/dyngpusph-hydrostatic-2026-11-08/`.

### Acceptance after video review — November 8

The first four shared videos are independent variants: cohesion, history relabeling,
live membership, then joint single remap/shift counts. They are not a cumulative
sequence. The user finds their collapsing wave reasonably behaved. These are
**provisional individual FP32 screening passes**, not adopted defaults or full
category acceptance. The joint single-count run is the last acceptable combined
reference in this comparison.

Adding cone normalization, cohesion validation, the projection-clamp fix and
stable-ID pressure trimming together makes the closing-wave blow-up visibly worse.
**Reject that geometry/indexing bundle for advancement.** Its modest integral
energy difference and finite endpoint did not detect the observed failure. This
supersedes the earlier admission based on a reportedly coherent video. Individual
repair evidence remains valid, but the failed bundle does not identify a culprit.

| Quirk or local interpretation | Current acceptance verdict |
|---|---|
| Actual maximum post-remap speed for timestep selection | **Keep: adopted** by user decision. |
| Single remap/shift neighbor counts | **Provisional FP32 pass**, individually and jointly; no default or category FP64 promotion. |
| Cohesion-angle validation | **Provisional individual FP32 pass**; combined geometry bundle rejected. |
| Cone normalization and projection-clamp fix | Individual runs completed; **combination acceptance withdrawn**. Their individual videos were not among the latest shared set, so that review does not newly clear them. |
| Pressure-trim indexing | Fixed-input/activated-branch checks pass; **full trajectory acceptance unresolved**. Included in rejected bundle. |
| History relabeling | **Provisional individual FP32 pass**; geometry/count/history combination rejected on instability/guard. Literal repeated older-argument repair remains untested. |
| Live neighbor membership | **Provisional individual FP32 pass**; full combined trajectory remains unqualified. |
| Actual-BDF point coefficient with source stage placement | **Reject tested variant for adoption**: corner escape alone; unstable combinations. Factor and stage placement still need separation. |
| Inactive-row cached shift derivative repair | Defect confirmed and bounded corner repair works; **unresolved globally**. Cache-only run is unchanged because the repair is inactive; coefficient/cache combination rejected on instability/guard. |
| Previously qualified port fidelity and geometry-only storage widening | **Keep**; these preserve oracle behavior and are distinct from the failed geometry/indexing bundle. |

Later history/geometry, coefficient/cache, and geometry/count/history/coefficient
runs are rejected failed combinations, not merely finite candidates awaiting
promotion. The last injects85.65J mechanical energy in1.85ms. No whole quirk
category is accepted, no new default is promoted, and no category FP64 is warranted.
Before another cumulative qualification, isolate additions to the joint-count
reference one at a time, compare the closing-wave event, then test only the
surviving combination. This is a proposed order; the overnight window is closed.

### Implementation quirks and fidelity repairs

| Item / inventory ID | Planned check and current status | Observed effect, or expectation if untested |
|---|---|---|
| Wrong speed reduction and pre-remap sampling (Q6 / T12) | Adopted; same-input checks, exact complete restart and original-IC FP32 2 s complete. | Adaptive-control peak 34.08 m/s versus historical matched Warp 21.94 m/s; finite completion with retained deviation flag. This combines both clock changes and independent trajectory evolution, not an attribution to either alone. |
| Cone normalization and collinear exclusion (Q1a / N5) | Implemented; analytic/fixed-input, late windows and original-IC FP32 2 s complete; flag retained. | Peak 28.75 m/s, maximum pressure 2.65 MPa; integrated KE −0.211% versus adaptive control. No caps after known startup. Not yet adopted. |
| Cohesion-angle validity (Q1b / N5) | CPU/GPU activation and short windows checked; original-IC observation now reaches 2.000088 s after its retained 1.376089 s flag. | Whole peak 25.84 m/s / 2.42 MPa near 1.83305 s. KE integral +0.167%, final K+PE −2.46%, endpoint penetration 0.133 mm. Only 19 known startup caps, post-startup maximum 10 iterations. Hard veto unchanged; no accuracy/default verdict. |
| Pressure-trim indexing (Q2 / N6) | Implemented; analytic/permuted-ID, forced trim and all 19 control trim activations checked. No separate full 2 s. | Correct checked pressure norm; unchanged exits and physical outputs in tested branches. |
| Projection clamp argument order (Q1c / N8) | Fixed-input, late-window and original-IC checks complete. Original-IC observation reaches 2.000105 s after its retained 1.392338 s flag. | Whole peak 22.51 m/s / 1.45 MPa, KE integral −0.252%, final maximum penetration 0.169 mm versus control 0.118 mm. Earlier late-switch peak 38.38 m/s / 3.41 MPa differs substantially. No accuracy/default verdict; this is not the complete paper projection. |
| Point-implicit integer division and placement (Q3 / T4) | Coefficient-only actual-BDF/source-placement completes original-IC2s with retained peak/cost flags; held from acceptance for a localized wall-contact failure. Combined row interpretation remains held at reproduced startup cap. | Whole26.26m/s/3.85MPa, KEintegral+0.512%, finalK+PE−5.90%;19known startup caps only, maximum27iterations after startup. One particle reaches the upper-left closed corner then leaks5.27mm through the left wall; every other endpoint particle stays below0.25mm. No default promotion. The separate row combination stalls checkedV≈−5.479 vs−5.5 atstep20. |
| Repeated shift-history argument / history frames (Q4 / S4) | Literal older-argument-only repair remains untested; the following results are for the distinct local relabel interpretation. CPU/GPU startup and exact own-frame restart pass; original-IC observation now reaches 2.000092 s after its retained 1.360948 s flag. | Whole peak 30.51 m/s / maximum pressure 1.86 MPa; KE integral −0.335%, final K+PE −2.37%, endpoint penetration 0.113 mm. Only 19 known startup caps, post-startup maximum 9 iterations. All 67 tensors/metadata/clock/histories match on restart. **Adding it to joint counts+geometry stops at1.578724s on internal-motion coverage guard; combination held.** Declared relabel interpretation; incompatible late source histories remain rejected. |
| Stale cached shift derivative on no-fluid-neighbor return (DG-11) | Source exact replay and same-state corner counterfactual complete; cache-only original-IC2s completes with all67tensorbits/all11038numerical histories equal to control; repair inactive there. Coefficient+cache full run stops at1.628060s on internal-motion guard; combination held. | Recomputing the derivative on inactive fluid rows prevents the demonstrated corner escape: endpoint all-particle penetration5.272→0.172mm. Bounded corner success is insufficient for adoption; the full combination fails before reaching that corner. |
| Triple neighbor visits (Q5 / S2) | Independent remap-only and shift-only repairs and their joint original-IC observation all reach2s after retained flags. | Isolated peaks23.57/24.91m/s,1.76/2.08MPa; joint24.15m/s/2.03MPa, KEintegral−0.0127%,finalK+PE−0.82%,penetration0.119mm. Joint has19known startup caps only,max18iterations afterstartup. Interactions are nonadditive; no full Taylor cross terms or default promotion. |
| Stale source cells versus live neighbors (Q7 / N4) | CPU/GPU and short-window checks complete; original-IC observation now reaches 2.000181 s after its retained 1.320581 s flag. | Whole peak 23.22 m/s / 2.28 MPa, KE integral +0.795%, final K+PE +1.59%, final KE +12.46%, endpoint penetration 0.144 mm. Only 19 known startup caps, post-startup maximum 10 iterations. Substantial dynamics change; admitted to experimental combinations, unpromoted. Geometry-only storage widening did not already test this. |
| Port fidelity: h=R/2, support lambda, remap wall inputs, accepted-field/static-wall handoff, arithmetic and candidate storage (N1/N3/N7/R7/R9) | Already corrected/preserved in the qualified port; fixed-input/restart/traversal checks complete. | Preserve existing equations and oracle behavior. These are not new model alternatives to turn on. Full performance target remains unmet. |

Late-window KE differences refer to the labeled first-collapse or later-wave
endpoints near 1.49 or 1.69 s, paired against control at the candidate time. Late windows switch
from complete control checkpoints and may contain relaxation transients. They do
not replace original-IC qualification or isolate the cause of a peak shift.

### Differences from the paper: retained candidates and source additions

| Item / inventory ID | Planned check and current status | Observed effect, or expected tradeoff |
|---|---|---|
| Full velocity Taylor tensor (H1 / S1) | Planned after counting repair; no isolated trajectory yet. | Restore cross-component transport. Earlier full-Taylor test also changed counting, so it cannot answer this. More complete transport need not conserve energy/momentum. |
| Michel coefficient, limiter and velocity scale (H2 / S5) | Limiter-only fresh FP32 hydrostatic4s checked: no late caps/flags; final KE−22.4%, still42.9× growth after1s, final speed+6.35%. No default acceptance. Paper coefficient/velocity-scale checks remain planned. Raw-off diagnostic lowers KE99.5×, with a112iteration burst. | Earlier bundled peak change ~1.1%; not attribution. Paper coefficient 0.5 versus source 0.2 changes the main shift strength; coefficient/scale effects still need isolation. Limiter alone is not sufficient. |
| Published surface projection (H3 / S6) | Planned; distinct from clamp repair. | Change normal displacement/distance weighting to the declared paper law. Surface quality and conservation effects uncertain. |
| Wall viscosity mirror, close-pair rule and pressure-diffusion closure (H4 / R5/R6) | Planned as separate controls; no new campaign trajectories. | Test linear/hydrostatic consistency, wall loads, penetration and viscous dissipation. Neither closure is presumed superior on truncated support. |
| Fresh wall closure / surface refresh schedule (H5 / R8) | **Source timing diagnostic at t1.478699274s:** current-stage wall pressure/velocity sums verified; old wall guesses±10MPa have no effect. Fresh surface flags alter negative wall pressure up to9kPa early, then agree from iteration5. Final-RK wall lag0.35–0.70kPa; positive pockets remain under fresh closure. No changed-schedule trajectory qualified. | Isolate the inherited prior-flag/union schedule and coupled pressure relaxation; a current wall average does not establish boundary accuracy or exclude reflection feedback. |
| Momentum JST (D1 / R1) | Removal planned again on the accepted new control; prior local removal checked. | Prior removal increased peak speed 31.7% after 56 steps. Expect less damping, possible stronger jets/instability. Its coefficient depends on timestep. |
| Acoustic/divergence damper (D2 / R2) | **dynGPUSPH addition; same-input cause check.** Native step8700: on fails coverage in FP32/FP64; off converges8iterations/full gates in both. Earlier pressure rebound barely changes. No fresh-IC/default qualification. | Removal resolves the terminal stiff pseudo-time mode on this state; it does not resolve earlier bulk energy injection. Check fresh trajectories and cross-case influence separately. |
| Support-dependent pressure-diffusion taper (D3 / R3) | Removal planned; historical other-case evidence only. | Restore diffusion on weakly supported rows; could smooth pressure or damage thin free-surface structures. |
| Negative wall-edge pressure attenuation (D4 / R4) | Removal planned; historical other-case evidence only. | Restore unattenuated wall extrapolation; measure tensile wall behavior and pressure loads. No broad pressure clamp implied. |
| Extra cohesion shift and extra wall-collision shift (D5/D6 / S7/S8) | Cohesion removal individually checked on compensated hydrostatic: KE7.53× lower, pressure slope−0.384%,123iteration burst. Wall-collision removal remains planned; initial collision was inactive. | Cohesion may maintain particle distribution; collision may limit penetration. Removing either can reduce artificial displacement while losing regularization. Fluid-fluid collision shift is inactive here. |
| Post-remap pressure overrides (D7 / S3) | Planned, splitting outlier replacement from sparse/isolated zeroing as needed. | Expose their effects on spikes and sparse support; retain Taylor remapping itself. |
| Warmup, pressure gate, trim/plateau exits (D-control / T5/T9/T10) | Separate controller subcategory planned; not isolated on new control. | Potentially fewer iterations or more complete convergence, depending on the change. Full residuals and capped steps must remain visible; a cost reduction is not equivalent accuracy. |

### Deliberate Warp choices and deferred controls

| Item / inventory ID | Planned check and current status | Observed effect, or expected tradeoff |
|---|---|---|
| Soft position-only bounce, width 0.5 (H7 / T1/T2) | Already enabled. Historical active-contact checks; recent late hard/soft screen was inactive. Active-contact reassessment planned. | Historical other-case cost 333→175 s with penetration 0.28→0.41 dx. Current late equality does not qualify contact behavior. Velocity overwrite is not an accepted typo fix; prior tests failed. |
| Fresh bounce activation, ghost normals and corner ties (H7 / T3) | Already differs from source lagged/particle-gradient bounce; separate comparison planned. | Expected changes near contacts/corners. Hold smoothing fixed while testing normals and activation timing. |
| FP32 absolute coordinates versus compensated/incremental or FP64 (H6 / N2) | Four late suffixes reach2s. Fresh-IC compensated FP32 hydrostatic completes4s/646steps with zero post-startup caps; same-path146step restart exact; cross-case checks pending. | Substantial energy/trajectory differences; no preferred representation established. Promoting a saved FP32 state is not a clean FP64 run. |
| Screening tolerances −5.5/−4.5 versus tighter −8 (T11) | Current deliberate cost/accuracy choice. Equal-tolerance category FP64 first; tightening separately planned. | Prior promoted-FP64 200-step joint tightening increased mean iterations 7.915→50.625, with caps/plateaus; it does not isolate velocity tolerance alone. |
| Accepted-state versus last-stage residual, BDF1 startup, RK/CFL/acceleration constraints (T6/T7/T8/T12) | Inventory/research controls; not scheduled in the first Q/H/D campaign. Existing settings fixed. Historical startup-controller checks only. | Could change startup impulses, acceptance, cost and trajectories. No established accuracy advantage. |
| Alternative pressure operators/forces, broad cavitation clamps, pseudo-advection/k3/internal shifting, Newmark, moving walls/FSI/adaptive support/surface tension (I1–I6) | Inactive and outside this first campaign. | Separate method/capability validation would be required; these cannot explain the active baseline. |

### Overnight combination result — November 8

Counts plus geometry/indexing repairs reach2s with28.66m/s peak and0.149mm
endpoint penetration, but are rejected for advancement after the user identifies
a stronger closing-wave blow-up in the video. Adding history alone stops at1.578724s inside an
unaccepted solve; coefficient plus cache decay separately stops at1.628060s.
Adding the actual-BDF coefficient to the history/geometry/counting bundle reaches
2.000211s with44.79m/s,4.98MPa and0.133mm penetration, but is **rejected as a
numerical blow-up**. Its visibly degraded evolution accompanies bulk kinetic
energy reaching153.79J and mechanical energy increasing85.65J in1.85ms. Exact split/uninterrupted
replays rule out restart drift; phase tracing assigns85.231J to the dual-time
solve versus0.011J to remapping. This is the next pressure/momentum-convergence
investigation. No experimental default or full FP64 category promotion.

### What comes next

Original-IC FP32 observations for cohesion-angle validation, history relabeling
and live neighbors now complete2s after reviewed first flags, without a new
post-startup cap or guard. Their full state/video reviews admit experimental
combinations; no default is promoted. Separate the factor correction from the RK-stage placement in the failed
point-implicit interpretation before calling that quirk resolved. Review retained flags using
pressure, energy, penetration and event timing; finite completion alone does not
select a default. Joint counting and the geometry/indexing combination now complete2s with retained flags and no post-startup caps. Their endpoint penetrations are0.119/0.149mm; the history addition stops at1.578724s on internal-motion coverage guard. The corrected-coefficient interaction is rejected as a numerical blow-up despite completing2s; combined live membership remains pending. A separate coefficient-only case exposes the DG-11 stale-cache corner failure, with a successful bounded cache-decay counterfactual but no full repair qualification yet.

First isolate the additions to joint counts that produced the rejected geometry
bundle. Then test only the surviving quirk repairs cumulatively and all together
to2s in FP32. Only after the individual results and the combination are acceptable does
that category's combined candidate receive a clean original-IC FP64 check with
equal tolerances. Repeat that pattern for retained paper/consistency candidates,
then source-addition removals. A finite flagged observation is not automatically
a passed candidate. Existing source behaviors that remain unresolved must be
listed explicitly in any intermediate control.

## 2026-11-07 — reference-first decision matrix

Implementation update: Phase P is underway; explicit private r2 controls pass
fixed-input equivalence and stable traversal is being qualified. Actual maximum post-remap fluid speed is now the user-selected timestep
default; other numerical choices remain unpromoted. Retention merits and the
44-choice matrix below remain unchanged; performance receipts are in
`.tmp/acsph-newmark/performance-phase-2026-11-07/` and ACSPH_REFACTOR_PLAN.

Compatibility follow-up: Q2 pressure-trim selection, Q1a cone geometry and Q1c
projection-clamp repairs are now explicit independent experimental options.
Q3 point-implicit and Q5 independent remap/shift counts are also implemented
as isolated options. Five original-IC candidates complete2s after retained
peak flags; pressure/energy/penetration changes remain explicit review findings.
Current results and first-flag evidence are in ACSPH_PLAN.md and the separate
[deviation ledger](DYNGPUSPH_DEVIATIONS.md). None is a promoted numerical default;
original-IC and category-combination checks remain distinct from same-state
screens. Peak changes during collapse are reviewed with localization and decay.

Execution order and current-state observations are recorded in the [November7 performance/ablation plan](../../ACSPH_PLAN.md#reference-first-performance-and-ablation-plan--2026-11-07): performance qualification, compatibility repairs, retained improvements, then source-addition ablations; category FP64 checks follow individual and cumulative FP32 gates.

This matrix supersedes the October 12 recommendations below. It separates the
published method, the supplied dynGPUSPH implementation, and intentional Warp
variants. **Paper-supported**, **mathematically motivated**, and **empirically
useful** are different claims. None alone establishes better dam-break accuracy.

**Reference scope.** dynGPUSPH means the external `FSI_devel@2dbc27a` C++/CUDA
solver and the qualified Lobovsky build, not warpSPH's native C++/CUDA backend.
The matched port uses Warp operators plus frontend/Torch arithmetic. Its original-IC
FP64 trajectory has 1,507 logged steps through approximately 0.376 s with every
iteration count matching and maximum peak-speed discrepancy 0.0394%. Full clean
FP64 agreement through 2 s is still unverified. Smooth/fresh bounce remains a
declared departure; a ramp-zero screen does not reproduce source lag and normals.
The four completed 2 s suffixes promote/resume the same FP32 checkpoint and use
a looser stopping target; they do not qualify full-reference agreement.

**Sources reread for this matrix:** De Courcy et al.,
[CMAME 420 (2024), 116700](https://doi.org/10.1016/j.cma.2023.116700),
particularly Eqs. 22–25, 33–48, 55–62 and Sections 4.2–4.5; Michel et al.,
[JCP 459 (2022), 110999](https://doi.org/10.1016/j.jcp.2022.110999),
particularly its consistency/invariance analysis and free-surface extension.
Full local PDFs were reread, rather than inferring formulas from the old plan.
The frozen source is under
`../../.tmp/acsph-newmark/native-bridge-2026-11-06/source/`.
The matched-port source and private arithmetic/trim controls are recorded in the
November 6–7 experiment manifests. Generic Warp choices below are alternatives,
not claims that every alternative is enabled in every run.

The optimization matches the frozen oracle in completed comparisons and is
about 2.9× faster in measured solve windows. The premature 2 ppm timestep stop
is removed: same-time velocity divergence explains the first discrepancy;
20 unchanged-clock continuation steps match historical Warp exactly. Source
signed-component reduction and pre-remap timing are isolated on identical inputs.
The user has selected actual maximum post-remap fluid speed as the future-run
default; replay remains explicit. These findings and other source defects are
tracked in [DYNGPUSPH_DEVIATIONS.md](DYNGPUSPH_DEVIATIONS.md). Full performance
qualification and the remaining numerical experiments are unfinished.

### Field transport and particle shifting

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **S1. Velocity Taylor remap: full tensor** | Eq. 58 applies a directional Taylor derivative to each field component. | Componentwise product of shift and diagonal velocity gradient; cross derivatives omitted. | **Strong keep candidate:** full `grad(v) * dx` follows the written formula and has analytic cross-component tests. It need not conserve momentum/energy; Section 4.3 explicitly notes conservation effects from Eq. 58. The earlier evolving ablation also changed neighbor multiplicity, so it does not isolate cross terms. |
| **S2. Remap pair counting / gradient normalization** | A physical neighbor contributes once to the SPH sum. No factor-three prescription. | This 2D build's extended z stencil revisits the populated plane three times, multiplying raw remap gradients; gradients are not moment-renormalized. | **Use single counting as the intended operator; retain triple counting only for compatibility.** Test multiplicity separately from full-tensor transport. Gradient renormalization is another distinct candidate, not automatically implied by Eq. 58 or by full-tensor remapping. |
| **S3. Pressure Taylor remap and post-remap pressure overrides** | Eq. 58 supports pressure remapping, not the following overrides. | Raw difference gradient, then replace an interior pressure more than 200 times its local mean; zero pressure for a raw-surface row with lambda < 0.1; isolated-row special cases. | **Keep Taylor remapping; keep the overrides as separately named robustness experiments.** Removing all safeguards at once conflates transport with pressure repair. No blanket nonnegative-pressure projection is justified by this rule. |
| **S4. External-shift BDF correction** | Eq. 59 corrects the position derivative for artificial displacement; the paper tests it but finds little difference in its square-patch example. | Literally `BDF(deltaCurrent, deltaPrevious, deltaPrevious)`, despite an older-shift buffer existing. It is not a general consistent discretization of Eq. 59. | **Strong keep candidate:** history bookkeeping that removes artificial displacement from the Lagrangian BDF derivative. Qualify constant shift, variable dt and zero physical drift; mathematical consistency does not establish long-run improvement. |
| **S5. Main Michel displacement strength / limiter / velocity scale** | Eqs. 55–57 adopt the Mach-independent Michel law, including its 0.5 prefactor, support-dependent beta and limiter. | Prefactor 0.2; limiter tests interior beta even when surface-adjusted beta differs; source-specific caps; Ushift samples fluid neighbors while the generic Warp route can include walls. | **Keep a paper-oriented Michel branch.** Compare coefficient, limiter and velocity-scale inputs separately before comparing the entire shift block. Prior 200-step full-displacement replacement changed peak speed by up to about 1.1%, not proof of a root cause. |
| **S6. Surface projection and lambda scaling of the shift** | Eq. 57 specifies low-support cutoff, surface-band projection and lambda-squared weighting. Michel's free-surface extension supplies the rationale. | Extra direction check: project only outward motion; source-specific surface-distance rule and lambda-squared application. | **Keep the literal paper projection as a candidate.** Inward/outward handling and surface-band definition are actual numerical choices, not precision fixes. Check normal displacement and surface convergence. |
| **S7. Lambda-restoring / cohesion displacement** | Not specified in Eqs. 55–59. | Adds a wide-support lambda-gradient displacement, scaled by 5h, capped at 0.01h; low-lambda and angular vetoes; no dt prefactor. | **Keep only as an explicitly empirical source stabilizer.** It has a plausible particle-distribution purpose, but needs dt/resolution, volume and energy checks. Do not call it the published Michel law. |
| **S8. Wall collision displacement** | The paper's boundary treatment does not prescribe this extra shift. | Wall repulsion below 0.9dx is added independently of the main Michel shift. A 0.5dx fluid-collision sum is computed but its final addition is commented out in the audited kernel. | **Keep wall repulsion as an optional boundary regularization.** Measure penetration and wall pressure. Do not describe fluid-fluid collision shifting as active in this reference build. |

Evidence: `HashFunctions_cuda.cuh:1740–1990`, `sph.cuh:331–435`, and Warp
`modules/artificialCompressible/dyngpusphShifting.py`;
`modules/shifting/transport.py:taylorShiftFields` and `michel.py`.
The factor-three/full-tensor confounding and measured cross contributions are in
the retained November 6 wrapper velocity-remap ablation, not inferred from its
global peak-speed curve.

### Residual stabilization, support and wall physics

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **R1. Momentum JST dissipation** | Not in the final published momentum discretization, Eq. 25. Paper pressure JST is a different operator. | Active second/fourth velocity dissipation, using a frozen sensor and wall blending, even when pressure smoothing is AC-2L. | **Keep as a high-priority explicit stabilization option.** Omission is paper-oriented, not automatically better. At the late shared checkpoint, omission raises peak speed 31.74% after 56 steps and makes minimum pressure more negative; it has a demonstrated effect. |
| **R2. Acoustic/divergence damper** | Related damping is discussed via earlier literature, but this added momentum term is absent from the final Eq. 25. It is not the paper's disabled k3 pressure term. | Adds beta*h*grad(div(v)). | **Keep as a separately controlled stabilization option.** It should become small as discrete divergence vanishes; finite-convergence behavior, energy loss and pressure response still need measurement. |
| **R3. Lambda taper on pressure diffusion** | Not specified for AC-2L in Eq. 33. | C2 ramp: off at lambda <= 0.1, full at >= 0.4. | **Keep as a support-aware empirical option.** Plausible near fragments; it changes the equation on those rows and can leave under-supported pressure undiffused. Older controls did not establish it as necessary. |
| **R4. Negative wall-pressure attenuation near a free edge** | Eq. 61 is the unattenuated Adami extrapolation. | Negative-only, wall-only attenuation using neighboring lambda, activated by an actual raw-edge neighbor. | **Keep as a targeted wall/free-surface option.** Narrower than clamping all pressures. Compare with unmodified Eq. 61 using wall loads, hydrostatic balance and wetting/dewetting behavior. |
| **R5. Wall viscosity velocity rule and close-pair treatment** | Eq. 62 describes mirrored no-penetration/free-slip fields. | Continuity uses a free-slip mirror; viscosity uses pair-dependent `DAMPING_SLIP` (prescribed normal, query-fluid tangential velocity). Very close pairs are skipped rather than denominator-regularized. | **Keep the paper-mirror alternative, with force/viscous-dissipation tests.** A single wall velocity cannot represent both source pair rules. Standard regularized viscosity is independently defensible; do not bundle its denominator change with the boundary rule. |
| **R6. AC-2L wall gradient closure** | Eq. 33 has the corrected gradient at both ends; the wall-gradient prescription is not explicit there. | Wall pairs use twice the fluid-side gradient; wall gradient is zero. | **Keep both named closures for testing.** Generic reconstructed wall gradients are not automatically more accurate on truncated support. Hydrostatic linear pressure and wall-flux consistency are the discriminators. |
| **R7. Support-quality lambda versus safe matrix inversion** | Moment matrix/eigenvalue and surface-support rationale: Eqs. 34, 57 and cited detection method. | Signed minimum eigenvalue; det threshold 1e-6; failed inverse gives lambda 0 / raw gradient. | **Keep robust inversion, but separate it from physical support quality.** The generic identity fallback can make an isolated row report lambda 1. That is a support-diagnostic defect to correct, not a useful lambda=1 model option. The exact det cutoff is numerical regularization, not a paper constant. |
| **R8. Surface algorithm and stage timing** | Marrone/Sun-style detection is cited; exact refresh/lag schedule is not prescribed. | Recompute moments/raw detection at RK0 of each pseudo-iteration; close walls first using prior flags; accumulate vicinity across stages. | **Keep consistent fresh detection as a candidate; preserve source timing for compatibility.** Frozen-per-step or alternative detectors need explicit tests. Newer data does not by itself prove a better coupled iteration. |
| **R9. Wall field inputs to remapping** | Eq. 58 must use a coherent field at the unshifted state; Eq. 61 supplies wall pressure. | Retains last-stage closed wall pressure and physical wall velocity for external remapping. | **Correct inconsistent inputs rather than keeping the old accident.** The old zero-wall-pressure/mirrored-remap input changed remapped p/v on identical fluid states. A deliberately different extension could be tested, but is not the same operator. |

Evidence: `HashFunctions_cuda.cuh:2135–2155,2420–2630,3630–3900`,
`sph.cuh:getContrib2`, `kernel.cuh:DAMPING_SLIP`;
Warp `dyngpusphOperators.py`, `wallClosure.py`, `parameters.py` and
`pressureSmoothing.py`. In the static, surface-tension-off build, the extra
accVST input in source wall extrapolation is zero; it is not a missing active
fluid-acceleration term.

### Bounce and temporal/convergence choices

| Choice | Published basis | dynGPUSPH behavior | Warp alternative and merit |
|---|---|---|---|
| **T1. Position-only bounce versus no bounce** | The paper supplies wall no-penetration fields, not this fluid-row reflection rule. | Hard reflection below 0.25dx in the position residual; physical velocity is not overwritten. | **Keep bounce as an empirical boundary device.** Historical dam-break controls show its utility. Fixing the source's `vel[i] - veli` no-op to assign velocity changes the model; older tests of that change failed. |
| **T2. Soft bounce** | No direct formula in the ACSPH paper; numerical regularization of a discontinuous activation. | Hard on/off switch. | **Keep as a well-motivated engineering candidate, not a paper correction.** Historical same-case runs cut wall-bounce iteration cycling and runtime (333s -> 175s), with larger penetration (0.28 -> 0.41dx). Recent 200-step late ramp screen was inactive/identical, so it neither confirms nor rejects impact benefits. |
| **T3. Bounce normals, tie handling and activation lag** | Paper does not prescribe this bounce implementation. | Particle-gradient normals and switch from the preceding residual. | **Separate from smoothing.** Warp ghost-derived normals, summed nearest ties and fresh stage geometry are plausible boundary variants; corner normals and lag need their own comparison. Hard/fresh Warp is not hard/lagged dynGPUSPH. Active-source trace confirms fresh RK velocity with cached normals; refreshing those normals changes2/30sampled stages (max .06579m/s in position residual). |
| **T4. Point-implicit RK factors** | Eqs. 41–45 motivate the BDF-based factor; the paper also finds alphaPI=1 usable. | Destination-row/final-b factors and literal C++ `(3/2)==1`. | **Keep the paper factor or alphaPI=1; source expression only for compatibility.** Do not elevate integer division to a physical model. Correcting only 1 -> 1.5 still does not reproduce the variable-dt BDF factor or the paper placement. |
| **T5. First-two-iteration warmup** | Not prescribed; beta/dtau coupling itself follows Eq. 24. | Halve dtau for the first two iterations of every real step, with corresponding beta/k1/k2/damper changes. | **Keep as an explicit iterative-solver stabilization option.** It changes more than two extra cheap iterations. Test cost and converged fields against a common stopping policy. |
| **T6. BDF startup** | Variable-step BDF2 in Eqs. 41–42; these do not establish the duplicated-history/minDt initializer. | Duplicate previous states, dtPrev=minDt, use BDF2 immediately. | **Keep a consistent BDF1 startup as an alternative.** Needs temporal convergence/startup-impulse tests; source startup stays in the compatibility baseline. |
| **T7. RK scheme, CFLtau and dt/dtau** | Paper tests RK2/3/4, lists CFLtau 0.5/1/1.5; dam-break uses RK3, CFLt 0.4 and dt/dtau 2. | SSPRK3, CFLtau 0.75 in this source build; supplied case sets real/pseudo controls. | **Keep these as documented solver parameters.** 0.75 is a conservative code choice rather than the printed RK3 value. Do not conflate a parameter sweep with a port fix. |
| **T8. Velocity residual and sample state** | Eq. 47 uses norm/(N*Uepsilon), not RMS; exact last-stage versus accepted-combination sampling is not explicit. | Last RK-stage position residual with source shift handling. | **Experimental variant implemented; held after fresh wedge screening.** Same-input40→8, but fresh FP32 creates a step8cap (200versus11); earlier exits change the later input. Compare full equations, not iteration count alone. The 30-step startup matrix already showed the controller changes counts much more than update-map substitution. Preserve full residual diagnostics either way. |
| **T9. Pressure gate** | Paper presents one convergence metric, Eq. 47. | Also requires normalized pressure residual below velocity target+1. | **Keep as an additional convergence check.** It has a residual-based reason, but the normalization/gap use source conventions; demonstrate benefit using pressure/divergence errors and cost. |
| **T10. Trimmed convergence and pressure-plateau exit** | Not prescribed in the paper. | Can discard worst 5% of residual rows, or stop on pressure plateau while the velocity target passes. | **Retain only as explicitly labeled approximate stopping.** Useful to diagnose cost/floating plateaus; it hides the worst contact-line rows and is not equivalent to solving all equations. Always report full norms, trimmed norms and exit reason. Fixed-input hydrostatic review: source112 versus local FP64 pressure-sum59iterations comes from plateau-trigger timing111→58, while full norm remains11–12% above target; no convergence repair. |
| **T11. Tolerance and Uepsilon cap** | Eq. 48 caps/floors velocity normalization; paper investigates tolerance tradeoffs. Its impact examples use tighter targets than the general -6 recommendation. | Uchar=0.1*c0ref; target -8 in the qualified reference. | **Keep precision-aware targets and explicit Uchar.** -5.5 is an accuracy/cost choice, not an equivalent -8 solve. In 200 promoted-FP64 steps, tightening the velocity target and pressure gate together raises mean counts 7.915 -> 50.625, with 16 caps and 184 pressure-plateau exits. This does not isolate the velocity target alone. |
| **T12. Physical timestep constraints and speed reduction** | Eq. 46 uses max speed, viscosity and reference-speed limits, with growth/shrink bounds; no acceleration constraint. | Force constraint computed but disabled; speed reduction uses componentwise positive maxima, not max particle norm. | **Default selected by user, 2026-11-07:** actual maximum fluid norm after remapping, retaining the matched length/constraint/BDF clamp conventions. Future trajectories may drift from dynGPUSPH; compare at matched physical time. Source signed-component reduction and pre-remap sampling are tracked as DG-01/DG-02. Explicit replay is only a historical/performance control; acceleration remains a separate choice. |
| **T13. Cap policy** | A fixed 200-iteration cap is an implementation/execution policy, not a convergence proof. | May accept a capped step and continue. | **Keep policy explicit.** Established runs record caps and stop on physical guard/runtime failure. Fail-fast and approximate continuation have different purposes; never label a capped solve converged. |

Evidence: `particles.cu:Get_PT_derivs2_bounce_back`,
`gpusph3d.cu:1105–1111,1179,1354,1407–1473`, `cfl.cu:150–200`,
`HashFunctions.cu:1056–1110`; Warp `dualTime.py`, `wallClosure.py`,
`dyngpusphReference.py`. Historical bounce evidence is in the companion source
audit, October 13 section; the recent hard/fresh screen tested only its selected
late interval. The normalized residual is not simply bounded by machine epsilon;
precision-aware tolerances require measured residual/field behavior.

### Numerical implementation: fixes versus compatibility quirks

| Choice | Basis / reference behavior | Merit verdict |
|---|---|---|
| **N1. Correct ACSPH length convention** | Paper and reference use h=R/2 for Wendland C2. Generic packing length R/xi is different. | **Fix the parameter mapping, not a competing physical model.** It changes beta, k2 and viscosity. A packing-length convention can remain in the core if ACSPH converts explicitly. |
| **N2. Accurate coordinates and incremental BDF** | Source stores positions/p/rho/m as double; SINGLEP changes selected intermediates, not every field. Absolute-coordinate BDF can cancel in FP32. | **Keep compensated/incremental arithmetic and mixed precision as implementation candidates.** They preserve the intended equations algebraically, not bitwise. All four late suffixes finish, but final energy errors remain +7.5–15.3%; promoted FP64 is not a clean FP64 rerun. Fresh-IC compensated FP32 hydrostatic now completes4s with zero post-startup caps at unchanged tolerances; rest accuracy and cross-case/restart checks remain open. |
| **N3. Stage FMA/grouping and reduction arithmetic** | Source scalar-typed arithmetic order differs from generic frontend expressions; tiny changes can flip discrete surface decisions. | **Match for the oracle, optimize only with qualification.** Different rounding is not a new physical model. Quiet hydrostatic precision isolation now finds periodic pair-distance recentering loses separation bits: explicit stable minimum-image FP32 takes11/full versus112/trimmed source on identical input. Fresh4s raw-off max112→11and6→0trimmed exits; enabled circulation remains. Cross-case/restart/shifting qualification remains separate. The corrected temporal/cone/trim overlays are necessary to qualify the reference path. |
| **N4. Frozen cell membership versus complete live neighbors** | Source hashes at physical-step entry but queries evolving positions using those old cell buckets. | **Keep literal cells only for compatibility.** A mathematically complete live-neighbor operator is a separate implementation improvement. The repaired port preserves source cell semantics while widening candidate storage as needed; it does not enlarge physical support or silently substitute live source cells. |
| **N5. Source angle/cone discontinuities** | Unclamped acos can ignore nearly antiparallel normals; hard unweighted wide-cutoff veto gives a finite cohesion jump; cone excludes exactly collinear forward neighbors via abs(cos)<1. | **Do not preserve these as preferred physics.** Normalize/clamp or use valid dot tests; include the collinear direction in an intended cone. A continuous weighted veto is a new model candidate, not a mere clamp fix. Compare separately with the literal compatibility branch. |
| **N6. Pressure-trim boundary mask indexing** | Source mixes sorted boundary flags with an unsorted pressure residual in the trimmed path. | **Compatibility-only defect.** Stable physical-ID fluid selection is the intended norm. The private port reproduces the bug to match the reference, not because it is defensible stopping physics. |
| **N7. Accepted field handoff / static geometry** | A delta handoff can lose a tiny target through subtract/divide/multiply/add; generic body reconstruction can round stationary walls. | **Fix implementation fidelity.** Direct accepted-field handoff and exact static geometry preserve solver intent; do not keep rounding accidents as named model options. |
| **N8. Shift surface-projection clamp arguments** | Source calls `clamp(0, 1, 1-d/dx)` while its helper takes `(value, low, high)`. The result is exactly 1 in the active branch, not the apparent smooth ramp. | **Compatibility-only defect.** A correctly ordered ramp is a valid candidate; the paper's sigma distance law is a separate, explicitly defined option. Do not assume repairing the arguments alone reproduces Eq. 57. |

### Nondefault or inactive choices

These must not be blamed for the current AC-2L/static-wall experiment.

| Choice | Published/source status | Merit verdict |
|---|---|---|
| **I1. Pressure AC-JST versus AC-2L** | Both appear in the paper. Source JST sensor, freeze schedule, kappa4=0.1 and surface treatment differ from the paper-oriented kappa4=1/32 branch. Printed Eq. 37 uses min where the stabilizing standard/source implementation uses max. | **Keep separately named pressure operators, with the printed-sign branch only as a diagnostic.** Pressure JST is inactive here; momentum JST is active. |
| **I2. Standalone AC-4** | Paper Eq. 35 uses h^2. Generic code uses R^2; source pmethod3 also has an extra 0.1 and a different boundary outer sum. At matched outer k2 and otherwise equal operators this is a factor-40 local/source strength difference. | **Correct scaling before judging the method.** An unqualified coefficient mismatch is not a justified alternative. Inactive here. |
| **I3. Pressure-force alternatives, broad cavitation clamps, isolated-pressure projection** | Paper Eq. 25/source Lobovsky LINEARPG use the basic symmetric pressure form. PGTIC/PGTIC_2 source branches and Warp alternatives are distinct models; broad clamps are not equivalent to negative wall-edge attenuation. | **Keep only for independently justified experiments.** They are off in the matched case. Negative pressure is not by itself an error. |
| **I4. Pseudo-time advection, k3, internal shifting** | The paper discusses them but chooses to omit advection/k3 and prefers external shifting; the qualified source also disables them. | **Low-priority research controls, not missing active terms.** Adding every formally available term is not automatically more correct. |
| **I5. Newmark instead of BDF2** | Not the paper/reference real-time discretization. | **Research integrator only.** Requires its own stability/order/history tests after the reference model is qualified. |
| **I6. Moving walls/FSI, adaptive support, other shifting laws or surface tension** | Outside the static 2D qualified path; the source supports configurations not covered by this port. | **Separate capability audits.** Do not infer correctness from the static dam break, or turn an unsupported feature into a silent model choice. |

### Recommended retained candidates

Keep an immutable **dynGPUSPH compatibility baseline**, including documented
quirks, so an experiment changes one declared block. The strongest paper/
consistency candidates are S1 (full Taylor tensor), S2 (single counting), S4
(consistent shift history), S5–S6 (published Michel law) and the paper wall
mirror/closure controls. N1 and the intended norm/mask/geometry fixes are
implementation corrections, rather than optional numerical physics.

Keep soft position-only bounce, momentum JST, acoustic damping, wall-edge pressure
attenuation and support taper as **named robustness candidates** with different
levels of evidence. Keep extra cohesion/collision shifts more cautiously because
they add finite displacements outside the published law. Trim/plateau belongs in
the stopping-policy ledger, not in an accuracy claim. No candidate is promoted
to a default by this audit, and no new GPU trajectory is started.

Spheral's local SPH/CRKSPH sources were checked for the ACSPH-specific mechanisms;
they do not supply an applicable ACSPH dual-time/shifting-history implementation
to use as a second oracle. The direct paper formulas and controlled analytic
tests are the applicable consistency evidence here.

For remapping, first separate 1x versus 3x counting from diagonal versus full
tensor on identical inputs; for bounce, separate ramp from normals and lag;
for Eq. 59, separate history correction from displacement generation. These
splits are needed before interpreting the earlier block-level ablations.

## Historical October 12 matrix

> Companion to [DYNGPUSPH_COMPARISON.md](DYNGPUSPH_COMPARISON.md) (the file:line evidence) and
> [ACSPH_PLAN.md](../../ACSPH_PLAN.md). Written 2026-10-12 while the D5-only run was in flight.
> "Tip" = dynGPUSPH `origin/FSI_devel@2dbc27a` (Dec 2023). "Paper" = De Courcy et al., CMAME 420 (2024) 116700.
> Compute columns are **operation counts from reading the code, not measurements** unless a number is marked
> measured; see §3 for why the measured wall times cannot be used to price individual flags.

## 1. Scheme changes (what could plausibly move the result)

| ID | Change | What the paper says | Ours before (baseline code) | What the tip does | Compute and other repercussions | Evidence so far (Marrone 3.1, nx 70) |
|---|---|---|---|---|---|---|
| **D5** | Position-row wall bounce-back | Nothing. Wall particles carry a no-penetration (mirrored) `ṽ`, `δv` and `v`-in-divergence (Eqs. 61-62, §3.3), but the *fluid* particle's own `ṽ` is not constrained. | Position row `Dx/Dτ = v − BDF(x)` with the raw velocity (`schemes/incompressible/artificialCompressible.py`, `rX = vs`); wall rows only get the mDBC velocity mirror (`computeBoundaryVelocities`, per RK stage). `noPenetrationShift` (an mDBC displacement safeguard, off by default) is a different device. Failing runs log `maxPenetrationDx` 4-5, i.e. fluid ends up several dx inside the wall. | A fluid row within 0.25 dx of a wall particle and moving into it has the normal part of its velocity reversed **in the position-row residual only** (`Get_PT_derivs2_bounce_back`; the kernel's `vel[i] - veli` is a no-op typo, `v` is untouched). | Setup per step: filter the adjacency to fluid-wall pairs (about 14k at nx 70). Per RK stage: gather + `scatter_reduce` + `index_add` over those pairs, roughly 10 tiny kernels. FLOPs negligible; on a launch-bound, graph-off code that is on the order of +5-10 % per stage, about zero once graphed. Needs mDBC ghost offsets for the normals (no ghosts = silent no-op; we warn). Physics side effects: x and v disagree for rows in contact, so a converged `ṽ` of those rows is not zero by construction, and the bounce is not momentum-conserving. | **Necessary**: switching it off (all else on) fails at t\* 3.93, \|v\| 77. Sufficiency (alone) is the run in flight. |
| **D1** | Attenuate negative wall pressure beside an edge particle | Eq. (61) only: Adami extrapolation with the hydrostatic term, no clamp, no edge condition. | Eq. (61) as written via `wallPressures()` -> `wallPressureExtrapolation(mode='shepard', clampNonNeg=False)`, recomputed every RK stage. No edge condition. The only tension remedies were the `cavitationProjection` modes (`wall`, `vicinity`, `contact`, `fluid`) and `isolatedZeroPressure`, all broader sets, all default `off`. | If any fluid neighbour of a wall row is an edge particle and `p_w < 0`: May snapshot sets `p_w = 0`; tip scales it by `Σ max(0, 2(λ−½)) W V / Σ W V`. Every RK stage. | `lambda` form costs 4 extra Shepard sweeps over wall rows per call (our `_shepardValue` recomputes the denominator each time; 2 of the 4 are avoidable by reusing `den`). The existing wall pressure is 3 sweeps. Wall rows are about a third of the rows, so roughly +10 % per stage as written, +5 % if the denominator is shared. No host sync. Behaviour: the clamp makes the wall one-sided exactly where fluid is exposed to air; a wall that cannot pull is the unilateral idea, applied narrowly. | Not needed: switching it off, run still reaches t\* 9.91. Alone: `zero` delays failure to t\* 4.3, `lambda` no gain. |
| **D2** | Re-detect the surface (`λ`, normals, `L`) every dual-time iteration | Silent. Detection is "required" for the JST region 𝕍 and the shift (§3.3), no statement on when. | `detectFreeSurface` once per real step (`acsph - 04`), frozen through the whole loop; the flags feed the JST region 𝕍, the `cavitationProjection` masks and `surfaceIndicators` handed to the shift (the shift re-detects on its own, `michel2022` always does). | Every iteration, first RK stage (`RKsubit == 0`: `deltaHash4D` + `detectSurfaceHashD`). | Per iteration (not per stage): renormalisation matrices + eigenvalues, the colour/Barecasco test, `detectIsolated` (2 sweeps), dilation (1 per expansion) is about 5-6 full sweeps. An iteration with RK3 is about 33 sweeps, so about +18 %; with RK2 about 23, so about +26 %. **Graph risk: not checked for host syncs.** If `detectFreeSurface` syncs, capture fails and the loop falls back to eager (we would see it in the log). | Not needed: switching it off, run still reaches t\* 9.91. |
| **D3** | Taper `k2 D^p` by a C2 ramp of `λ` (0 at 0.1, 1 at 0.4) | `D^p` is applied everywhere (AC-2L); AC-JST switches to AC-2L inside 𝕍 (Eq. 36). No `λ` dependence. | `k2 D^p` everywhere (`rP = -k1 ρ div v + k2 D^p`, `_spatialResidual`). | `Laplacian · C2_interp(λ, 0.1, 0.4)` in the pressure residual. | One elementwise multiply on N values per iteration: free. Behaviour: removes diffusion on thinly supported rows, which breaks the local conservation of the pressure smoothing there (it is already not conservative for JST, which the paper says openly). | Not needed: switching it off, run still reaches t\* 9.91. Alone: no effect (alarm t\* 2.79 vs 2.78). |
| **D4** | JST switch variant | Eq. (37): `χ` = pressure-ratio average, `ε4 = min(0, κ4−ε2)` (printed; code uses `max`), `κ2 = ½`, `κ4 = 1/32`, bi-Laplacian forced on 𝕍. | `PressureSmoothingScheme.jst` with the paper's `χ` (`wp_jstSwitch.py`), `ε4` with `max`, κ2 ½, κ4 1/32, bi-Laplacian forced on the dilated set 𝕍 (`_jst`). Default smoothing is AC-2L, not JST; `jstUsePrintedMin` reproduces the printed `min`. | Different formula: `J = 0.1h² Σ|Plap_j−Plap_i|/\|p_i+p_j\|` (unweighted), `ε2 = ½ min(2,J)`, `ε4 = max(0, 0.1−ε2)`, frozen at the first iteration of the step, no surface override. | Same number of sweeps as the paper's switch (one for `χ`/`J`, one for `Plap`). Only matters if running `.jst`; the authors' `pmethod` for their runs is not in the repo. | Not tried. |
| **S2.3a** | Velocity JST dissipation | **Not in the paper** (momentum has only the Monaghan-Gingold Laplacian, Eq. 25). | None. Viscosity is `ν K Σ (v_ij·x_ij)/|x_ij|² ∇W V` only (`_viscosity`), `ν = α_ν h c0_ref / K`. | `ε2v β h ∇²v + ε4v(−β h³ ∇⁴v)` with `ε2v = 0.01 min(10,J)`, `ε4v = max(0, 0.005−0.1 ε2v)`, blended to 2nd order near walls. | `velLap` (1 sweep) + `∇²(velLap)` (1 more) per stage. Adds a dissipation that survives convergence, so it changes the converged answer (unlike `D(∇·v)/Dτ`-type pseudo-time damping). | Not tried. Reserve. |
| **S2.3b** | Divergence damper `β h ∇(∇·v)` | The paper's own analogue is `k3 D(∇·v)/Dτ`, set to 0 ("little influence", §3.1); ref. [19] (Sun) uses the momentum form in WCSPH. | `acParams.k3` exists and raises `NotImplementedError` if non-zero; no momentum damper. | On in the momentum residual with `β h` (the snapshot used the physical `c0`). | `div v` (1 sweep) + its gradient (1 sweep) per stage. Vanishes only as `∇·v → 0`; at convergence it is small but not exactly zero. | Not tried. Reserve. |
| **D13** | Wall extrapolation details | Shepard + mirror for `p`, `v`, `ṽ`, `δv` (Eqs. 61-62). Free- or no-slip chosen for the Laplacian only. | mDBC ghost mirror (`computeBoundaryVelocities`, free-slip reflect or no-slip, `modules/mdbc/velocity.py`) re-applied per RK stage on `v`; wall rows are frozen unknowns (their increments are zeroed); `ṽ` is not extrapolated to wall rows at all. | Wall rows get Shepard `v` **and** Shepard `ṽ`; mirror applied pair by pair; free-slip viscous term uses a "damping" slip (half the mirror's normal drag). | +1 Shepard per stage for `ṽ`; no new neighbour structure. | Not tried. |
| **D14** | One-sided wall flux in the pressure Laplacian | Eq. (33) is written for a particle pair with a gradient at both ends. Wall treatment unstated. | Shared δ-SPH kernel: `(∇p_i + ∇p_j)` for every neighbour kind; a wall row's gradient comes from its own truncated support. | Wall neighbour: `ψ = 2((p_i−p_j) − ∇p_i·r)`; wall rows get `λ = 1`. | Free (a branch in the kernel). | Not tried. |
| **D16** | TIC: renormalised pressure gradient (`PGTIC_2`) | Not used; `(p_i+p_j)` throughout (Eq. 25). | `nonConservative` `(p_i+p_j)`; Antuono switch available, off. | Compile flag; renormalises `PG2` for non-surface rows with `kernSum < 0.95`, with a memory array across iterations. Which flag the paper runs used is unknown. | +1 sweep (outer-product accumulation) and a small matrix inverse per row per stage, about +10 %. | Not tried. |
| **D15** | Shifting variant | Michel et al. (Eqs. 55-58), external displacement, `λ < 0.4` cut, `½ U^shift`. | Michel as written, `finalize` step. | `-0.2 U Δt` (not ½), plus a hard-sphere collision shift (0.5 dx fluid, 0.9 dx wall) acting even at low `λ`, plus a `∇λ` cohesion term capped at 0.01 h. | Once per real step, not per iteration: negligible next to the dual-time loop (the tip searches a 5x5 cell stencil there, about 3x the usual neighbour cost, once per step). | Not tried. Post-paper experiments. |

## 2. Convergence, pseudo-time and configuration (cost levers, little physics)

| ID | Change | Paper | Ours before (baseline code) | Tip | Compute and other repercussions | Evidence so far |
|---|---|---|---|---|---|---|
| **D9** | RK3 with `CFL_τ = 0.75` | Fig. 1 tableaus; `CFL_τ` 0.5 / 1.0 / 1.5 for RK2 / RK3 / RK4. §4.5 dam break uses RK3. §4.3: higher order buys no accuracy, costs near-linearly in stages. | `rkStages = 2` (explicit midpoint), `cflTau = 0.5` (the paper's recommended operating point, §4.3). | SSPRK3, `RK_ps_CFL = 0.75` (the May snapshot 1.0). | 3 residual evaluations per iteration vs 2 (+50 %), partly repaid by the larger pseudo-step (0.75 vs 0.5). Measured (confounded, see §3): RK2 521 vs RK3 577 ms/step, i.e. RK3 about +10 % per real step. | Not needed (RK2 survives). |
| **Δt/Δτ, CFL_t** | `Δt/Δτ = 2`, `CFL_t = 0.4` | §4.5: `CFL_t 0.4`, `Δt/Δτ 2.0`. Table 1: raising `Δt/Δτ` 2 → 20 buys about 10 % error for about 9x cost; sharp accuracy cliff above `CFL_t 0.4`. | `dtOverDtau = 5`, `cflT = 0.2` (config defaults; `dambreak` does not override). | Runtime inputs, not in the repo. | The biggest cost lever. Measured: old values 4704 steps / 3790 s vs 2446 / 1412 s, 2.7x wall (confounded). | Not needed for survival. Cost lever only. |
| **D12** | Drop the acceleration constraint from `Δt` | Eq. (46) has none. | `dt_accelerationConstraint = True` in the scheme config, **and on in `dambreak` by default** (`acAccelConstraint=True`; the case's own comment records that it binds through the impact, driving `dt` to about 5e-5 and costing about 10x; `False` restores the paper's literal constraint set). | Computed, then commented out of the `min` (`cfl.cu:185`). | Larger `Δt` on impacts, so fewer steps. | Not needed for survival. |
| **D10** | `U_char = 0.1 c0_ref` | Eq. (48): `U_ε = max(min(‖v‖max, U_char), ε_s)`; text says normalising by `U_char` alone is wrong, no value given. | `acParams.uChar = None` (= `‖v‖max`) by default; `dambreak` sets `sqrt(gH)` (about 2.4 for Marrone) when unset. | `clamp(max\|v\|, 1e-5, 0.1·c0)` (about 12), so effectively `‖v‖max`. | Zero cost; changes only when the loop is declared converged (looser by at most 1 decade-ish for fast flow). | `uchar` leave-one-out not run. |
| **D6** | Pressure-residual gate in the stop test | Only the `ṽ` metric (Eqs. 47-48). | One metric, `ε_v` (`convergenceMetricDevice`), read back on an adaptive schedule (50/75/85 % of the previous step's first-converged count, then every other iteration); `epsilonV` default −6 (the runs used −5); cap `maxPseudoIterations = 200`. | `log10 ε_v < minres` **and** `log10 ε_p < minres+1`, `ε_p = ‖R_p‖/N · Δt/(ρ0 0.01 c0²)`. | One extra device reduction per check; a host read at the checkpoints. Makes the loop *stricter*, so slightly more iterations. | Not tried. |
| **D7** | Stall exit with a truncated metric | Not in the paper. §4.2 notes internal shifting can leave `ṽ_δ` stalled; the paper's answer is external shifting, not a stall exit. | No stall detection: runs to the cap unless `ε_v < target`. | If the last 5 `log10 ε_v` span < 0.1 % of their mean, switch to a metric that drops the worst 5 % of rows; stop if pressure also stalls. | Saves iterations (the float32 plateau at −5.8 makes us burn the cap every step: `-5` converged in about 31 iterations vs 200, a >6x cut, per the config note). Costs a device sort of N values at each check. **It hides the worst 5 % of rows, which is exactly where a contact line fails, so keep it off for diagnosis.** | Fixed-input mechanism traced: plateau trigger111→58 under pressure-sum arithmetic; full residual floor essentially unchanged. No removal or replacement trajectory yet. |
| **D8** | `Δτ` halved for the first 2 iterations | Not in the paper. | Constant `Δτ = Δt/R` for every iteration. | `Δt/(2R)` for iterations 0-1, `Δt/R` after. | No cost; a stability aid for the cold start of each step. | Not tried. |
| **D11** | Their `α_PI` | Eqs. 43-45: `α_PI = 1 + α_s Δτ α_t`, or 1 ("works fine"). | The paper's form (`usePointImplicit=True`). | `1/(1 + c_b Δτ·(3/2)/Δt)` with C++ integer division, so `(3/2) = 1`; uses `c_b` of the stage being formed. | Free. Effective value closer to 1 than ours. | Not tried; low value. |

## 3. What the measured wall times can and cannot say

Marrone 3.1 nx 70, tLimit 2.45, video on, per-step forensics on, CUDA graphs off, and **the GPU shared with an LM Studio
`llama-server` (about 63 GB, 89 % utilisation) for the later runs**:

| Run (all-aligned unless noted) | steps | wall s | ms/step |
|---|---|---|---|
| all on | 2446 | 1412 | 577 |
| RK2 (`rk` off) | 2341 | 1220 | 521 |
| acceleration constraint on | 2445 | 1330 | 544 |
| per-iteration detection off | 2371 | 1300 | 548 |
| Δt/Δτ 5, CFL_t 0.2 | 4704 | 3790 | 806 |
| λ taper off | 2352 | 1845 | 784 (GPU likely shared) |
| D1 off | 2557 | 1760 | 688 (GPU likely shared) |

The spread inside one configuration (521-577 for near-identical work, 784 when the GPU was shared) is larger than any
single flag's expected effect, and the 25 % GPU utilisation the runs showed means the time is host launch overhead, not
kernel work. So **per-flag prices must come from a controlled micro-benchmark on an idle GPU**, per-stage and
per-iteration, graph on and off (`benchmarks/marrone31/bench_step.py` splits a step into integrator / hook / diagnostics
with launches and syncs). That is the first task of the optimisation pass, after the attribution is finished.

## 4. What the evidence suggests (to be confirmed by the D5-only run)

The failing runs show the fluid ending up 4-5 dx inside the wall (`maxPenetrationDx`) right before the blow-up, and the one
piece whose removal breaks the all-aligned run is the position-row no-penetration device. That points at the position row
(`Dx/Dτ = ṽ`) as the leak: the paper constrains wall particles' `ṽ` but nothing stops a *fluid* particle's own `ṽ` from
carrying it through the wall between detections. If the D5-only run survives, the principled version of D5 is a
no-penetration constraint on the position update itself (a physics-derived criterion, not a threshold), and the
authors' bounce-back is one cheap way of imposing it.
