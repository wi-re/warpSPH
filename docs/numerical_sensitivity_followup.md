# Numerical sensitivity follow-up

Status: recorded for follow-up, 4 November 2026. Native implementation
correctness and usability are the active priority. This document preserves
numerical-method and conditioning findings so that they can be resumed after
the supported native routes and their remaining failures are established.

The primary record is [the native qualification ledger](native_frontend_operators.md).
Close statistics, agreement in FP64, or sensitivity in Warp do not qualify an
unexplained native discrepancy. Incorrect masks, material rules, addressing,
ordering, derivatives, stage behavior or restart behavior remain implementation
issues in that primary track. A native-specific difference stays there until
its cause and acceptability have been established on identical input states.

## Recorded findings

### NS-01: deltaSPH density/state-update conditioning

Status: shared FP32 effect measured; representation improvement deferred.
In periodic vortex decay, density RHS assembly and stored-state updates
contribute approximately -0.001674 mechanical-energy units, 0.42% of initial
energy. Modeled density-diffusion work is approximately -0.000218. With exactly
promoted initial fields and the same sound speed, the rounding contribution
falls to approximately 1e-16 in FP64. Warp/native final FP64 mechanical energies
agree to 3.37e-12 relative.

This identifies a shared conditioning target, not a proof of FP32 native
correctness. Pressure/compression and viscous histories also change with
precision; the endpoint shift cannot all be assigned to one rounding term.
The complete work ledger includes measured rounding residuals and closes by
construction. Its closure is accounting, not an independent conservation test.

Resume with a common-state update oracle separating RHS assembly from storage
rounding. Evaluate any compensated or split representation in Warp and native
with the same equations and tolerances. Preserve accepted-state UID/layout,
rejected-step and restart contracts, and measure its cost separately.

### NS-02: CRK pressure-pair cancellation and small energy increments

Status: the primary track identified and repaired a native reverse-radius
inconsistency in `61969fb`. Broader conditioning research remains deferred.
The shared pair helper used a reverse displacement with the forward kernel
radius and normalization floor; directional FP32 periodic radii can differ.
This was an implementation defect, not explained by cancellation alone.
On the captured second wave RHS, the repaired native pressure-sum error versus
an independent directional-geometry/long-double-physics oracle falls from
3.74549e-4 to 4.02220e-5, compared with Warp 4.76852e-5. Repaired live pair,
force and heating arrays pass the original operator tolerances on CPU/CUDA.
The primary ledger and `main-qualification-20261104` evidence record the
regression, independent oracle and complete-call qualification. This entry
retains the broader research context without attributing the repaired defect
to shared sensitivity.
The CPU wave force probe has median pair cancellation around 28,000:1.
Differences already occur within pressure-pair arithmetic before final
reduction. A host FP64 sum of each backend's own pair terms isolates reduction
error only; it is not an independent pair-physics oracle. Only live edge ranges
are valid; unwritten padded capacity is excluded.

In the canonical CPU CRK wave, FP64 backend velocity errors agree within about
6e-13 absolute and final total energies within about 2e-16. The thermal
background is approximately 1.8 million times initial acoustic energy. An FP32
total-energy drift near 1e-7 relative can therefore be 10–16% of that signal.
Acoustic energy is a small-amplitude diagnostic, not an exact nonlinear
invariant; accepted conserved energy and primitive diagnostics stay distinct.

The primary track has now bounded the captured identical-state FP32 pair
differences with an independent reference; this does not close every
conditioning or long-trajectory question. Subsequent research can investigate better-conditioned pair arithmetic and
storage of small internal-energy increments without silently changing the
discrete force/work method. Lane-count tuning does not resolve this by itself.

### NS-03: tensile stabilization versus compatible pressure work

Status: shared method trade-off demonstrated; no production change proposed.
The query-local Antuono negative-pressure switch is incompatible with the
ordinary continuity pressure-work identity. Default periodic TGV has a
dt-weighted same-RHS pressure/continuity power imbalance of -0.02863675 in Warp,
closely reproduced by native. The all-plus pressure counterfactual gives
approximately +1.30e-8, with its finite-update work recorded separately.
Maximum momentum drift falls from 0.161% to approximately 0.000073% of the
initial flow scale sqrt(2*M*K).

However, all-plus increases pairing and viscous loss and lowers final stored
mechanical energy. Better pair conservation alone does not establish a better
particle solution. The historical enum `nonConservative` names the all-plus
branch; its name does not determine the measured balance. A future formulation
study must assess both tensile stability and compatible work, independently of
the port. The analytic pair regression preserves and checks the current method.

### NS-04: historical ACSPH position arithmetic

Status: historical explanation retained; excluded as a main trajectory-parity
target because ACSPH is actively changing and expensive to run.
Fresh current Warp vortex kinetic energy is 4.28703% below the historical saved
endpoint despite identical initial energy and accepted clocks. Incremental BDF
position arithmetic and fused residuals were already enabled before the
frontend port checkpoint `00061ed`. All-Warp absolute-position controls finish
within +0.002305% / -0.005046% of history with fusion enabled / disabled.
Disabling fusion alone retains the approximately 4.287% gap.

This separates a pre-port arithmetic change from native conversion. It does
not establish which historical formulation is more accurate. No further ACSPH
trajectory sweeps are needed for native qualification on the strength of this
finding. Supported native operators and execution contracts still require
their ordinary implementation checks.

### NS-05: long TaylorCouette trajectory dispersion after runtime repair

Status: observation retained; cause unresolved. This is not an attribution of
the main-track graph-storage defect to sensitivity. Repairs `e95c1b8` and
`096d306` address an independently reproduced missing tensor owner. Fresh
all-Warp and native-both controls then complete the original nx96, 125,000-step
t=25 row with enabled inner RHS graphs. The 500-step cross-backend checkpoints
all pass the original scaled 2e-4 field gate, while the full endpoint does not:
maximum UID position/velocity differences are 0.174623 / 0.137648, and density
differs by 0.001323. No gate was relaxed or reclassified as a pass.

Final profile amplitude differs by +0.248%, fluid kinetic energy by +0.456%,
and inner/outer torque magnitudes by +0.625% / +0.448%. Initial fields, accepted
clocks, masses, kinds and UIDs match. Those aggregate comparisons do not prove
the cause of the trajectory differences. The primary ledger retains the
unresolved long endpoint parity limit alongside the qualified runtime repair.

Evidence: `core/experiments/native-taylor-matrix-qualification-20261104-r2/`
and the six 500-step controls in `native-taylor-entry-qualification-20261104-r4/`.
Full controls use frozen frontend `e95c1b8`, numerical library `1fdf3a7` and
execution core `70276cf`; source and binary receipts are retained. Future
research should distinguish accumulated particle phase drift from common-state
operator defects using paired restarts/RHS evaluations at declared intermediate
times. Feed any implementation defect back into the main track; do not presume
that a small final aggregate difference explains a failed particle-field gate.
No further formulation experiment is part of this main-track increment.

### NS-06: projection warm-start signs and density-source amplification

Status: causal CUDA controls and independent row oracles retained; no production
method, tolerance or lane policy changed. This was found while checking the
next two original nx128 analytic hydrostatic rows on frozen frontend `dd57b79`
and paired core `e14cc90`. Both backends complete 4,000 steps to t=4. DFSPH
shifting hits its density-projection cap on 3,996 steps in both; IISPH hits its
cap on 71 native / 60 Warp steps. Neither full endpoint passes the original
scaled 2e-4 particle-field gate. Final RMS-speed/kinetic-energy differences are
+0.0878% / +0.1757% for shifting and -0.2549% / -0.5092% for IISPH; those
aggregates do not waive the field or convergence limits.

Twelve independent accepted-step calls use bitwise-identical saved Warp
initial/final inputs with all-Warp, native-core and native-both selectors.
The first shifting step passes with native core alone but fails with native
frontend (velocity difference 0.0323157). Family and single-operation ablations
isolate the first IISPH density-rate call. Its maximum backend difference is
2.98e-8, while 271 positive/negative decisions differ. Every affected row has
a nonzero prior pressure impulse. The `source < 0` warm-start rule converts
those sign differences into pressure-guess jumps up to 2.14594.

An independent long-double Wendland4 equation on saved FP32 inputs puts the
affected true rates below 2.31e-18, with median cancellation about 1.42e12.
Native has smaller maximum/mean row error in both captured initial-rate and
large intermediate-rate examples. Some cancelled intermediate outputs still
fail the probe's 3e-5 per-element comparison; those failures remain recorded.
Replacing only the first density-rate call with Warp in a diagnostic control,
then retaining native execution, reduces velocity difference to 3.92e-8 and
passes the unchanged accepted-step gate. This is a causal counterfactual,
not a production mixed-backend fallback or a tolerance waiver.

The late IISPH common-state step instead fails pressure with native core alone:
0.00165337 absolute, 2.962e-4 scaled, while velocity differs by 8.58e-6. A
2.384e-7 difference in recomputed particle density explains this sample:
using only Warp's density sum reduces pressure difference to 3.34e-6 and
velocity to 8.30e-8, passing the same step gate. The independent long-double
mass-sum oracle gives maximum density errors 2.50e-7 native / 2.64e-7 Warp.
No incorrect native density equation was established by this control.

Future formulation work should address the warm-start discontinuity and
conditioning of the density source before applying equivalent changes to both
backends. Test the existing cap-limited baselines explicitly and retain the
original convergence limits. Do not force bitwise agreement with a less
accurate reduction or start another lane sweep as a substitute for that work.
The main track retains the failed gates and continues operator/execution
qualification independently.

Raw evidence roots under `core/experiments/`: `native-projection-matrix-qualification-20261104`,
`native-projection-common-state-20261104`, `native-projection-ablation-20261104-r1`,
`native-projection-operator-isolation-20261104`, `native-projection-density-causal-20261104`,
and `native-projection-iisph-density-causal-20261104`. Retained research sources
and report: `experiments/frontend-operators/projection-matrix-qualification-20261104/`.

The 5 November unrelaxed nx64/nx256 TGV performance extension gives an actual
shared FP32 instability in both backends, not merely a field-gate mismatch.
Twenty-five nx64 steps at requested dt=1e-4 reach only t≈.001003 while kinetic
energy grows roughly 1.8e10-fold. The larger dt=1e-3 still grows energy ~1.3e8-fold;
the existing periodicMeanFree source variant does not cure it. Fresh FP64
controls instead reach the full t=.0025 with energy ratios .999894454204 Warp /
.999894454249 native and maximum speeds .99771101 / .99771358. Enabling the
case's 32-step relaxation with seeded 1% jitter fails inside the initial IISPH
pressure iteration in both backends. This remains a shared formulation/precision
target; no floor, iteration budget or tolerance is changed. The FP32 timing
window is excluded from performance claims. Exact variants and failures are in
external `compressible-soundness-20261105/pressure-range/iisph-window-controls/`.

The [native neighborhood integration](native_neighborhood_2026_11_05.md) exposes
the same class of problem in the tiny nx8/default-IISPH relaxation stress. On
identical first-solve fields, Warp-order, native-order and sorted-Warp lists have
the same 4,070 edges and identical divergent residual history: the measured
Jacobi iteration spectral radius is about 1.79, and the 100-iteration residual
is about 1.93e22. Subsequent relaxation positions reach about 1e22. Native search
then encounters nonfinite pressure; original Warp search lets that stress finish,
which does not establish a valid initialization. This is not a qualified native
search control or a reason to loosen a pressure target. Default module search
choices remain unchanged; explicit native neighborhood selection and its stable
delta/delta+/DFSPH lifecycle controls are recorded separately. Inputs, spectrum
probes and failures are retained under external `native-neighborhood-20261105/`.

## Evidence and resumption

The completed periodic study has 53 target runs, 23 maintained fluid-table
reanalyses and unchanged field gates. It is not full solver-parity qualification
or the full-resolution compressible matrix: Gresho uses nx64 to t=3 and the
two-gas contact nx64 to t=0.5. All studied particles have fluid kind; this does
not rule out a separate mask issue in boundary cases. The interrupted final AC
prefix and its fresh completed rerun are both retained.

- Numerical frontend source: `b1e3e60`, unchanged through test `1958a32` and
  qualification documentation `7bbd564`.
- Fixed execution core: `70276cfadd438d8ed35abdb86416cc4c232e5c3d`; paired core
  checkout unchanged at `996b605`.
- Retained reproduction code and full report: research commit `badbca7`,
  `warpSPHDevelopment/core/research/native-backend/experiments/frontend-operators/periodic-energy-isolation-20261104/`.
- Raw states, work histories, UID errors, spectra, figures, dispatch/source/binary
  receipts, preserved failures and final verification:
  `warpSPHDevelopment/core/experiments/periodic-energy-isolation-20261104/`.
- Earlier robustness findings and qualified fixes: research commit `d7a522d`
  and the sibling evidence study `frontend-robustness-20261104/`.

Resume from these receipts rather than reusing unrecorded temporary scripts.
Record future findings under the stable NS identifiers with source pins,
observations, unresolved questions and the next discriminating experiment.
Keep probes/reproduction code in the external research repository and raw
evidence in the external experiment workspace. Feed any discovered native
implementation defect back into the primary ledger immediately. Numerical
method changes need their own qualification and performance measurements.

## NS-07: periodic pressure rounding after the main implementation repairs

The native frontend's actual PESPH startup failure and missing conductivity
multiplier are repaired on the main track (`229e7b0`, `869c615`). Small historical
particle-field differences are diagnostics rather than release verdicts.

A captured Monaghan Sod RHS pressure call, with identical FP32 inputs, CSR and
grad-h factors, was checked against an independent long-double B7 pair-force
calculation. Warp/native mean absolute errors are 1.27914e-2 / 4.15665e-5;
max errors are 1.91188e-2 / 3.19767e-4. Mass-weighted net force is -1.42950e-2 /
4.29122e-8, versus a -3.31e-18 oracle balance. Core canonical minimum-image
arithmetic avoids the legacy add-half/subtract cancellation. Do not force
native to reproduce that reference bias. This is one-state evidence, not a
complete attribution of every remaining trajectory difference.

Evidence: external `native-monaghan-discrepancy-20261104/common-pressure-r3/`
and `pressure-oracle.json`. Research sources are retained under
`experiments/frontend-operators/compressible-main-fixes-20261104/`.
The initial pressure observer used a nonexistent adjacency field; its next
version attempted to switch core via an environment variable after import,
which does not select a different core backend. Both failed/superseded probes
are retained; only r3 uses explicit native dispatch and supports these numbers.

Follow-up: quantify the reference periodic-rounding bias across scales/kernels
and investigate remaining medium case-level differences after the repaired
conductivity. Keep this detailed formulation work separate from native primal
implementation acceptance. It does not justify changing current methods,
operator tolerances or backend defaults as part of the port.

## NS-08: entropy thermal integration and reconstruction tradeoffs

The user explicitly authorized a separate eight-hour compressible soundness
investigation on 5 November. Its maintained changes and concise evidence are
in `compressible_soundness_2026_11_05.md`; native implementation defects remain
separate from shared method behavior. Core `08e3d86` applies relative periodic
geometry to Warp too, resolving the captured NS-07 force bias by about 325x
in the CPU mean-error oracle. It does not close all near-seam conditioning.

The explicit experimental NonlocalThermal entropy source uses the exact
nonlocal discrete energy derivative and conducts its conjugate temperature.
Independent continuous-power and entropy oracles pass. Full nx256 Sedov
energy drift is -0.2434%, -0.0748%, -0.0224% at CFL .15, .075, .0375;
the remaining error decreases under timestep refinement. Future work can study
a finite-step entropy/energy update with positivity and entropy guarantees,
using fixed prescribed-energy ICs and matched accepted states. Do not restore
SwiftLocal merely to reproduce historical trajectories or silently substitute
the alternative into the historical method row. Gamma-three Kidder keeps its
PressureVolume IC because the ThermalEnergy fixed-point initialization contract
requires gamma below two.

Bounded reconstructed normal velocity removes negative dissipative work in
cold Noh for both Warp and native, but increases Gresho analytical error. Fresh
same-formulation CRK Gresho differs by 0.503% in the error metric and 0.00425%
in retained kinetic energy between backends; the approximately 47% historical
error-metric change primarily reflects the method change. Further accuracy /
admissibility tradeoffs belong here, with independent work/positivity checks
and explicitly recorded policies. They are not evidence for bitwise historical
backend acceptance. The full same-source outlier and performance controls are
retained under `core/experiments/compressible-soundness-20261105/`.

Fresh original nx100, t=7 two-material equilibrium controls retain a larger
contact-flow sensitivity for Mono/CD. Monaghan pressure-error values are
.38757408 native / .38437212 Warp (gap .32020% of P0); peculiar kinetic energies
are .0002392705 / .0002251793 (+6.26%). CD pressure errors are .28036821 /
.30214643 (gap -2.17782% of P0), with peculiar kinetic energies .0001674870 /
.0001774903 (-5.64%). These spurious-flow quantities should vanish in the
analytical equilibrium; their relative changes are not total-energy changes.
Both implementations have substantial shared contact error. CRK's P0-scaled
backend error gap is .0004470%, MFM/MFV about 1e-5%. All primary IC hashes match,
and Warp traces contain zero native calls. All particles have fluid kind;
this is a two-gamma material check, not a boundary-mask test.

The full Mono/CD endpoint attribution remains open. Resume with identical saved
initial/late closures and real CSR, compare pressure/work/switch calls against
independent higher-precision equations, then locate the first differing accepted
stage. Do not change core selectors after import or infer an implementation bug
from relative changes in small spurious-flow metrics alone. Original missing-
protocol launcher failures and corrected fresh results are retained in external
`pressure-range/final-two-gas-controls{,-r3}/`.

## NS-09: shared meshless reconstruction under uniform velocity boosts

An unmodified core `ec98cc0` spatial-reconstruction control isolates two shared
targets in Warp and the actual templated native pair header. With timestep zero,
stored side velocities `B` and `B+16`, face velocity `B+8`, and a unit limited
gradient correction, the stored-input long-double oracle gives relative face
velocity -7. Both CPU implementations give -7 at B=0 and -8 at B=1e8 in FP32;
FP64 repeats the loss at B=2^55. Adding the small correction before subtracting
the face velocity loses a representable relative correction. This is a range
stress control, not an attribution of the completed matrix's errors.

Separately, the component pair limiter's sign-dependent scalar bound is not
translation invariant even in FP64: `(i,j,face)=(.01,.11,-.5)`, fraction .5,
psi1 .5 and psi2 .25 gives .00166667; boosting all three by 10 and subtracting
10 afterwards gives -.04. This policy effect is distinct from rounding loss.

No source fix is promoted and no native-only failure is inferred. A follow-up
should separate positive density/pressure restrictions from velocity limiting,
form small relative reconstruction increments without cancellation, preserve
canonical-pair antisymmetry, and retain the existing lab-frame MUSCL-Hancock
prediction contract. Simply substituting a face-frame PDE changes the method.
Require independent flux/work oracles, active smooth/shock convergence and
matched boosted trajectories before changing either backend. CPU helper/Warp
FP32/FP64 evidence and compiler/source hashes are retained in external
`compressible-soundness-20261105/meshless-reconstruction-boost-followup/`;
the research sources are `probe_meshless_reconstruction_boost.{cpp,py}`.

## NS-10: delta+ impact histories after the full fluid row

The 5 November full Sun delta+ row uses frozen frontend `2c265e6` and core
`3277efd`, with independent native-both and fresh all-Warp calls. The main
runtime/derived-value qualification is in
[the full-row report](delta_plus_fluid_matrix_2026_11_05.md). Physical declarations
and numerical tolerances remain unchanged. This item records unresolved
attribution questions; it does not establish that a backend difference is either
an implementation defect or harmless numerical sensitivity.

The user accepted the native outcome for this tested delta+ row on 5 November.
Keep the implementation: the measured sloshing pressure-trace error is lower and
late oscillations look reduced, although no separate oscillation metric was
computed. Detailed attribution below is optional and non-blocking for this row's
acceptance. Neither chaotic amplification nor universal native superiority is
established by these observations.

Marrone reaches t=2.45 with identical primary initial fields and zero mass
drift. Native/fresh-Warp final kinetic energy differs by -1.03752%; the
time-integrated relative L2 energy-history difference is 1.24124%. A brief
excursion at t=2.025351 reaches 0.0913429 kinetic-energy units, 8.65810% of the
peak Warp kinetic energy. The maintained P1/P2 pressure scores against coarse
Buchner digitization are 33.1928% native and 32.9893% Warp; the coarse reference
does not resolve a close accuracy ranking.

Sloshing reaches t=7 on both backends with identical initial positions, masses,
velocities, densities and supports, zero mass drift and no velocity alarms.
Native/fresh-Warp final kinetic energy differs by -5.90550%; energy-history
relative L2 is 8.54262%, and the maximum absolute difference is 14.5541% of peak
reference kinetic energy at t=5.6486. The 10 ms-smoothed wall-sensor peak changes
are +27.5139%, -14.9312% and -2.98143%; independent fluid-probe peak changes
are -38.5458%, -46.8516% and -7.57200%. Peak-time shifts are retained separately.
The completed runs preserve UID/kind order and fixed boundary positions, so
their cached wall-sensor indices remain valid.

The native sloshing pressure-trace error against the SPHERIC measurement is
138.761%, versus 157.358% for fresh Warp. Both errors remain large. This
independent reference is essential: the native/Warp gap alone does not identify
which result is more accurate. The case-native wall sensor is a Tait-pressure
conversion of a boundary density; the fluid probe is a different spatial
observation. Their opposite first-impact changes exclude a single constant
pressure-scale explanation, without localizing the numerical cause.

If this follow-up is resumed, retain common accepted states before the first
sloshing impact and replay boundary density/EOS, surface classification, both
frozen diffusion rates,
pressure force and accepted-step shifting independently. Keep CSR, input
particles, kinds/materials and stage ownership identical. Verify native pair
physics and masks against independent small oracles before assigning remaining
differences to summation, conditioning or discontinuous switches. Existing
kind-mask and Liu audits are prior evidence, not a replacement for these
late-state checks. Preserve the distinction between a replay at common input
and a trajectory already changed by preceding native operations.

Evidence: external `core/experiments/delta-plus-fluid-matrix-20261105/`;
reproduction and analysis sources in the matching research experiment directory.
The main report contains the complete matrix and the established case scores.

## NS-11: plain DFSPH analytic-wall projection budgets

The 5 November plain DFSPH (`df_np_cd`, excluding VD+PS) hydrostatic analytic-wall
pair reaches t=4 in 4,000 steps on both backends, using frontend `c37471f` and
core `3277efd`. Both consume the same retained prepared fixture; summation
density is recomputed by the selected backend. Native records 1,777 CD-budget
steps versus 60 for fresh all-Warp. Neither has a DF-budget step or mass drift.
Completion does not establish convergence on the capped steps.

The reported CD statistic is an averaged density-constraint residual. Its
declared threshold is 1e-4 for rho0=1 (0.01%); capped-step median/max values are
1.1742e-4 / 1.5125e-4 native and 1.1874e-4 / 1.4875e-4 Warp. Native caps extend
from t=.005 to 2.735; Warp caps extend from .005 to .106. The maximum residual
sizes are similar, while their duration differs substantially. Tolerances and
iteration budgets are unchanged.

Independent rest-state diagnostics favor native in this pair: tail pressure-slope
ratios are 1.00443249 native / 1.00717059 Warp, and tail maximum speeds are
.00966789 / .01215317. The established worst normalized rest-state scores are
.443249% / .717059%. More cap events therefore do not by themselves establish
a worse final physical state, but they remain an explicit solver-budget limit.

The subsequent [iteration investigation](dfsph_iteration_investigation_2026_11_05.md)
finds no general native iteration increase across the full row. Analytic
hydrostatics cycles between short and capped CD solves; its mean iteration count
is actually lower on native. Twelve common-state public integrator replays have
identical iteration counts within every Warp/native pair. At t=.004, source
differences around 2.4e-7 change the `source < 0` warm-start mask at one or two
particles, creating .17–.31 pressure-guess gaps. Replacing only those differing
guesses reduces the same-state final pressure gap by 18–44× with the remaining
native equations unchanged. This identifies a shared discontinuous warm-start
amplifier; no native algebra or particle-kind defect was identified by these tests.

Two full t=4 diagnostic runs raise only the CD ceiling to 512, retain the original
1e-4 tolerance and half-history warm start, and require at most 158 iterations.
Both finish with zero CD caps and mean CD work of 75.22925 Warp / 75.22825 native.
The original 100-iteration ceiling therefore truncates solves and sustains
different history feedback. This is diagnostic evidence, not an adopted default.
Simply doubling pressure history raises pressure excursions; simply removing
the sign gate worsens maximum capped residuals. Neither shortcut is qualified.
Production numerical settings remain unchanged. Any robust warm-start/stopping
reformulation needs its own physical and convergence qualification; keep it
separate from native execution coverage and do not loosen the solver target.

Evidence: `core/experiments/dfsph-fluid-matrix-20261105/` in the development
workspace; reproduction scripts are in the matching external research directory.
The new common-state, causal and ceiling controls are retained separately under
`core/experiments/dfsph-iteration-investigation-20261105/`, with matching research
sources. The original full-row data remain unchanged.

## NS-12: plain DFSPH impact-derived differences

The completed `df_np_cd` CUDA row uses frontend `c37471f` / core `3277efd`,
fresh independent all-Warp/native-both processes, shared prepared fixtures and
unchanged settings. Initial positions, velocities, masses and supports match
exactly; density is recomputed by the selected backend. All four impact pairs
complete without mass drift or DF caps. CD caps match (3/3 sampled Marrone,
1/1 analytic Marrone, zero for both sloshing walls).

| Case / wall | Native vs fresh final K | Energy-history relative L2 | Fresh Warp pressure score [%] | Native pressure score [%] |
| --- | ---: | ---: | ---: | ---: |
| Marrone / particles | -4.29566% | 1.57294% | 45.3565 | 45.2902 |
| Marrone / analytic | -9.21908% | 2.63356% | 46.4238 | 48.4703 |
| Sloshing / particles | -0.856080% | 2.64452% | 80.3266 | 67.5854 |
| Sloshing / analytic | -0.459521% | 3.17510% | 69.1038 | 70.5628 |

Pressure scores retain the established coarse Buchner and full SPHERIC criteria;
lower is better within the respective criterion. They are not particle-error
gates. Analytic Marrone's maximum energy gap is 0.0480380 at t=2.004675,
4.63098% of peak Warp energy. The endpoint difference is larger relative to its
smaller late energy. Neither that normalization nor visual trajectory similarity
establishes the cause of the remaining differences.

If attribution is resumed, analytic Marrone provides the clearest endpoint
outlier. Capture a common accepted state before the late rebound, then replay
boundary reconstruction, nonpressure prediction and DF/CD pressure operations
with matched physical histories. Saved initial/final fields and diagnostics do
not substitute for a newly captured common late state. No implementation defect
or chaotic cause is established by this row; keep numerical attribution separate
from the completed execution/derived-metric report. Do not force agreement with
historical Warp or relax the declared solver tolerances.

The [full-row report](dfsph_fluid_matrix_2026_11_05.md) and external
`core/experiments/dfsph-fluid-matrix-20261105/` retain the figures, exact metrics,
dispatch/field audit, source/library receipts and reproduction scripts.
