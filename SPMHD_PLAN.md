# Smoothed particle magnetohydrodynamics

## CUDA benchmark integration, 27 December 2026

The user approved completing the integration checks and merging into
local `dev`. Revision `42fee739` incorporates the shared CRK changes at
`73fca9ea`. Revision `4c708132` registers the supported scheme under
[`schemes/magnetic`](src/warpSPH/schemes/magnetic/spmhd.py) and moves 11
operator and graph test modules into normal discovery. Existing hydrodynamic
defaults are unchanged.

**Supported scope.** The [CUDA benchmark interface](docs/mhd_scaffolding.md#support-and-reference-limits)
covers fresh runs in the prescribed particle order for 14 families and
137 named presets. The reference solver and parameters belong to each
preset. Full comparisons require FP64. The earlier short graph and eager
checks covered all presets. In the [35 full comparisons](#runner-discrepancies-and-performance-26-december-2026),
31 passed every check. Three differed only in an inactive timestep bound.
Planar Brio–Wu remains a diagnostic with strict clock, rate and state misses.
The [central wave controls](#startup-and-central-shock-26-december-2026)
give no reason to change the scheme or relax the comparison. Restart,
particle reordering and arbitrary 3D setups remain outside this scope.

**Integration checks.** The [local evidence](reports/spmhd/merge27/README.md)
records 211 FP32 and 212 FP64 magnetic checks, 316 comparison-tool checks,
176 shared operator and graph checks, and 184 integration checks. Both
FP64-only PESPH gradient checks passed separately. The first integration
pass exposed a stale failure-cleanup fixture after the shared runner began
forwarding the prepared case and spec. The fixture now verifies both
objects before raising the intended allocation error. Cleanup behavior
and the numerical model are unchanged. The documented Orszag–Tang
configuration and import checks passed. The full repository suite was
collected only. This integration used the existing external trajectories.

## Experimental scope through 26 December 2026

The user requested a separate worktree on 22 December, a literature survey first and Sol subagents for
implementation and derivation. Experimental work can continue between
reviews. The 23 December decision was to reproduce a complete established
method before combining choices. On 25 December the user selected the
NDSPMHD executable comparison, requested continued multidimensional
verification and deferred merging until the implementation has broad
benchmark coverage.

The user rejected the CPU implementations and required a rewrite using
the repository's state, scheme and solver split with Warp GPU acceleration.
Revision `6286c656` removes the previous solver paths. It retains the
independent reference readers, original input decks, continuum checks
and validation criteria. The [implementation guide](docs/mhd_scaffolding.md)
maps each equation and driver to its owner. The [normal runner integration](#normal-runner-integration-26-december-2026)
first exposed the cases in the experimental worktree. Existing solver defaults are unchanged.

On 26 December the user clarified the deliverable. Reproduce the behavior
of existing implementations in warpSPH with the published or explicitly
specified parameters for each case. Share the solver infrastructure and
expose the options required by those implementations. A universal parameter
set is optional. Designing a new scheme or tuning defaults across cases is
outside this implementation task.

## Startup and central shock, 26 December 2026

The user requested a breakdown of the startup cost and continued work
on the central Brio–Wu discrepancy. Separate viewer setup, initial output,
graph setup and first integration on the same three runner presets.
Compare the central wave with matched intervals and restored step inputs.
Check transverse structure and the effect of accumulation order without
changing the benchmark, physical settings or acceptance limits.

**Outcome.** The [startup breakdown](reports/spmhd/followup26/README.md)
attributes 98–99.6% of warm first-step latency to scene setup and frame
zero. Keep batched VisPy text and grid lines for the shared 1D profiles.
On `mshk7` warm median plot setup fell from 2.76 s to 0.506 s with identical
pixels. A per-canvas glyph atlas helped the external 2D and 3D renderer in
an isolated probe. Leave integration of that option to warpSPHPlotting.
Do not intercept VisPy constructors in the runner.

The [central wave](reports/spmhd/followup26/central/README.md) still
fails strictly. Fortran-only variations in the clock or in floating-point
contraction also cross both tolerances. At the matched-interval crossing,
the full dBx difference is 1.27e−5 and the restored-parent difference is
1.42e−14. [Swapping the actual addition orders](reports/spmhd/followup26/pairs/README.md)
leaves rounding-scale residuals. All 16 sampled neighbor sets agree.
The relative RMS difference between the mean central velocity profiles at
the endpoint is 1.29e−8. Keep the original failure, clock and boundary.
These controls give no reason to alter the physical scheme or enforce
pairwise summation order. Revisit if a restored-input discrepancy exceeds
the reference arithmetic variation or a resolved wave quantity disagrees.

The user requested a plotting-library performance branch on 26 December.
Investigate scene construction and first draw in the separate
`warpSPHPlotting` worktree on `codex/vispy-startup`. Verify on the same
Orszag–Tang and 3D seed presets with the normal runner and viewer.
Preserve the original camera, scales, labels and frame schedule.

The [plotting branch report](../warpSPHPlotting/reports/VISPY_STARTUP.md)
records the result for `warpSPHPlotting` commit `915bf17` against
`d491b4f`. Four runs per case and revision reduced median setup from
4.204 to 1.552 s for ot32 and 2.125 to 1.081 s for seed16. All 288
candidate frames matched the baseline pixel for pixel. Whole-run elapsed
time fell 40% and 36%. No solver code or dependency pin changed. To try
the branch in this checkout, prepend the plotting worktree's `src` to
`PYTHONPATH`. Keep the runner's compatibility path for older versions
until the new library is a supported dependency.

## Runner discrepancies and performance, 26 December 2026

Following the user's request, first investigate the five strict misses in
the normal runner matrix. Check the first diverging Phantom correction,
localization and propagation of the planar shock discrepancy and the raw
force bound versus the selected intervals. Keep release settings, strict
limits and the earlier controls fixed. Then isolate GPU integration,
accepted-step observation, validation and rendering costs on matched inputs.
Compare timing distributions on the same device and verify any change
against the saved trajectories. Use [local evidence](reports/spmhd/audit26/README.md).

**Verdict.** Keep Phantom v1.0’s half-kick before drift in the position
adapter. Keep NDSPMHD’s separate position additions and the shared
leapfrog driver. The independent [Alfvén check](reports/spmhd/audit26/alfven/README.md)
eliminated all 141 original FP32 correction differences. A diagnostic
intervention on just the first rounded value had the same effect. No
reference state or particle-specific override enters the implementation.
[All 21 Phantom comparisons](reports/spmhd/audit26/controls.md) passed,
including both seeded resolutions, three cleaning modes and both
Courant factors. The earlier failed run remains the pre-change baseline.

Keep the original [clock tests](reports/spmhd/audit26/clocks/README.md)
and report actual timestep selection separately. Swapping or omitting the
force bound left all 2,760 advancing intervals per code exactly unchanged.
The three clock-only cases still miss their strict raw bounds. Planar
[Brio–Wu](reports/spmhd/audit26/brio/README.md) also fails the state and
rate tests. In paired one-ULP controls the fixed-strip drift amplifies
edge differences in both codes. Suppressing that drift in both leaves a
7.73e−7 central velocity difference. Keep the drifting release boundary.
Next isolate the central wave on the same intervals using the first
interior rate crossing, including transverse row structure and neighbor
order, before considering a change.

Keep 64-thread blocks for the independent particle kernels. The
[alternating A/B trials](reports/spmhd/audit26/performance.md) reduced
median CUDA step time by 13–44% on the RTX PRO 6000 Blackwell across
11 cases. Startup and video are separate costs. All [35 full histories](reports/spmhd/audit26/histories.md)
retained identical arrays, indices and rates through 12,600 accepted
graph replays without fallback. These comprise 14 NDSPMHD and 21
Phantom runs. Of these, 31 pass all external checks, including 13 of the
original 17. This is an experimental result on one GPU. The targeted
[test runs](reports/spmhd/audit26/tests-and-output.log) passed 568 checks
in FP64 and 122 in FP32. The external comparisons used FP64.

## Conservative stress on the sheet, 26 December 2026

The [stress comparison](reports/spmhd/sheet-stress/README.md) adds
four force-2 trajectories and a 32-column force-6 baseline. Each
[paired input](docs/mhd_scaffolding.md#comparing-conservative-stress-on-the-sheet)
changes only the force flag. All five passed every gate and all 45
public dump pairs matched. Both codes kept peak impulse below 8.33e−16
with force 2. No force-2 snapshot showed a neighbour closer than half
a spacing. With artificial resistivity on, both forces retained about
40.5% of the initial unsigned flux at 64 columns, but force 2 increased
the magnitude of the final relative energy error from 0.0129% to 0.0652%.
The [offset work](reports/spmhd/sheet-stress/formulation.md) accounts
for 92.2% of the latter. Retain both reference options. Neither the
energy result nor the [paired diagnostics](reports/spmhd/sheet-stress/tables.md)
justify changing defaults.

The [combined comparison](reports/spmhd/paired50/README.md) covers 50
independent CUDA and NDSPMHD pairs across the interface, diffusion,
sheet and stress matrices. The seven strict misses remain recorded.
Timing repeats exactly reproduced the original seven CUDA interface
histories. The original unseeded timing gap did not recur.

## Double current sheet, 26 December 2026

The [matched sheet](reports/spmhd/sheet/README.md) uses
[Gardiner & Stone (2005), §5.5](https://arxiv.org/pdf/astro-ph/0501557#page=36)
initial conditions with the [NDSPMHD v2.1 rotor controls](docs/mhd_scaffolding.md#double-current-sheet).
Nine of twelve CUDA runs passed every gate. All 90 public dump pairs
were identical. At 128 columns through t = 4 the nominal case missed
the rate and clock gates. Removing artificial resistivity also missed
the state gate. The half-Courant 64-column off control missed only the
clock gate. All 2,856 [restored steps](reports/spmhd/sheet/tables.md)
passed. Keep the independent failures.

At t = 4 nominal unsigned flux retention at 32, 64 and 128 columns
was 20.0%, 40.5% and 56.8%. The 256² Athena++ grid retained 89.5%.
The [field contours](reports/spmhd/sheet/field-lines.png) show islands
on the grid that the particle cases do not reproduce. At 64 columns
disabling artificial resistivity retained 99.7% but produced an
impulse of 0.02808. The [force audit](reports/spmhd/sheet/impulse.md)
accounts for this in both codes through the nonconservative force-6
correction. Halving Courant reduced the impulse to 0.01380. Refining
to 128 columns at nominal Courant increased it to 0.03671 on CUDA
and 0.03710 in the reference. Keep the benchmark as a dissipation
and momentum test. Neither setting establishes a reconnection rate.

Use the [corrected-state budgets](reports/spmhd/sheet/reference_budget.md)
and [upstream divergence scale](reports/spmhd/sheet/divergence.md) near
a reversal. The [conservative stress comparison](#conservative-stress-on-the-sheet-26-december-2026) checks the momentum and energy tradeoff.

## Ohmic diffusion, 26 December 2026

The [constant-η comparison](reports/spmhd/ohmic/README.md) matches
NDSPMHD v2.1 on a [force-free helix](docs/mhd_scaffolding.md#explicit-ohmic-diffusion).
All eight positive-η cases passed every gate. The three zero controls
passed the state and rate checks, including 263 replay transitions,
but missed the raw force clock. Its bound was never selected. Used
step differences were at most 6.0e−15. All 231 pairs of reference
dumps matched byte for byte.

At η = 0.003 the inferred diffusivity bias decreased from −3.04% to
−0.193% over 16 to 64 columns. The final relative field RMS error was
0.0458% at 64 columns and changed by 2.1e−7 absolute at half Courant.
Thermal gain was 0.004350842 versus magnetic loss of 0.004350845.
The [results and costs](reports/spmhd/ohmic/tables.md) retain the
inactive-clock failures. Keep the matched option experimental. The
largest η Δt / min(h)² was 0.107. The release force clock lacks the
general parabolic scaling, and unequal corrected gradients can leave
a pair energy residual.

## Magnetic interfaces and shear, 26 December 2026

The [paired benchmark](reports/spmhd/layers/README.md) uses the
magnetic field assigned by the v2.1 Kelvin–Helmholtz setup with MHD
enabled in its hydrodynamic input. The [controls](docs/mhd_scaffolding.md#magnetic-pressure-balance-and-shear-layers)
include the release spacing, three field strengths, unseeded runs and
a separate stationary contact. All 154 public dump pairs were identical
across the two reference builds. Of 22 CUDA comparisons, 21 passed
every [strict gate](reports/spmhd/layers/criteria.md).

At 113,546 particles, the first rate miss involved two particles at
step 214. One conductive interaction accounted for most of the
difference. All 378 [restored CUDA steps](reports/spmhd/layers/replay.md)
passed. Keep the independent trajectory failure. The final mode-six
amplitudes were 0.00037952 and 0.00037998 for CUDA and NDSPMHD.

The [six Athena++ grids and particle histories](reports/spmhd/layers/tables.md)
leave the growth rate unresolved. At 96 columns the unseeded run
produced comparable transverse kinetic energy with mode amplitude
below 2e−13. At the static contact the release conductivity reduced
the final RMS pressure error from 0.186 to 0.0612 but broadened the
lower density transition from 0.0275 to 0.0685. Retain the matched
options and both diagnostics. No default changes.

## Magnetized blast, 26 December 2026

The [matched blast](reports/spmhd/blast/README.md) uses the periodic
[Tricco & Price (2012) initial state](https://www.cs.mun.ca/~tstricco/papers/TriccoPrice2012.pdf#page=14)
with the uncleaned NDSPMHD v2.1 rotor controls. The four CUDA comparisons
passed all [predeclared gates](reports/spmhd/blast/criteria.md) across
425 steps through t = 0.02. All 44 public dumps were identical between
ordinary and diagnostic reference builds. The largest scaled history
error was 7.38e−11. [Costs, budgets and viewer receipts](reports/spmhd/blast/tables.md)
include both CUDA passes and both Athena++ grids.

The P = 1.1 contour on 128 × 148 particles lay 0.0152 farther along
the field and 0.0091 farther across it than on the 512² constrained-
transport grid. The differences decreased with refinement. At 64
columns, halving Courant moved both mean radii by less than 0.00006.
The fine SPH runs lost 0.54% of total energy and reached peak
h|div B|/|B| = 0.0404. Keep the [controls](docs/mhd_scaffolding.md#periodic-magnetic-blast)
for implementation and resolution checks. The paper's full-resolution
cleaning study remains open.

## Artificial resistivity, 26 December 2026

The [matched comparison](reports/spmhd/resistivity/README.md) covers
five NDSPMHD v2.1 options each on the Alfvén wave, current loop and
Ryu–Jones shock, plus six resolution or timestep checks. The Warp rate
operator uses the [release source terms](docs/mhd_scaffolding.md#ndspmhd-artificial-resistivity)
with their tenfold divergence weight. No physical resistivity was added.

All 641 public dumps agreed byte for byte across the original and
instrumented reference builds. All 21 independent CUDA runs passed
state, rate and accepted clock checks across 11,993 steps. Fourteen
passed every [gate](reports/spmhd/resistivity/criteria.md). The seven
loop runs missed the raw force proposal tolerance, including in replay.
That limit was at least 1,128 times the Courant limit. No threshold
changed. The [tables](reports/spmhd/resistivity/tables.md) retain
timings, viewer receipts, budgets and all 3,352 restored transitions.

Fixed αB = 0.5 retained 26.1% of wave amplitude after five periods and
24.6% of loop energy after one crossing. Switch 3 retained 95.7% and
99.97% respectively. Fixed resistivity broadened the left fast shock
from 0.00548 to 0.00655 and reduced density undershoot from 6.09% to
3.50% relative to disabling it. Keep the explicit reference options.
No universal default or convergence order follows from this comparison.

## Tensile stability, 26 December 2026

The [matched benchmark](reports/spmhd/tensile/README.md) covers two
archived NDSPMHD v2.1 waves and 14 local equilibrium controls. All 516
public dumps were byte-identical across release and instrumented builds.
The [unchanged gates](reports/spmhd/tensile/criteria.md) passed eight
trajectories. Seven more passed state, rate and accepted clock checks
but failed on an unused force proposal. Both solvers reproduced that
proposal from their own accelerations to 2.23e−16 relative precision.
The [tables](reports/spmhd/tensile/tables.md) include every run, timing,
viewer receipt and all 1,091 restored transitions.

The unstable wave used force 3 with the archived B/ρ induction switch.
Both solvers first showed close neighbors at t = 0.5 and reached 100%
at t = 1.2. All 664 isolated steps passed. Independent trajectories
separated, ending in 639 CUDA and 664 reference steps. Moving each
in-plane reference velocity one ULP away from zero gave 651 steps.
All three gained over 200% energy. Retain this input as an instability
test only. The corrected wave passed through t = 5 without pairing.

With β = 0.1 and a 1% alternating column perturbation, force 3 paired
all particles by t = 0.25. Force 6 paired none. Both outcomes held at
half Courant. The [actual force laws](docs/mhd_scaffolding.md#tensile-instability-and-uniform-field-controls)
differ in field projections as well as subtraction. Keep both as explicit
reference options. No default change. Random disorder, spatial refinement
and an isolated subtraction comparison remain open.

## Seeded divergence, 26 December 2026

The [seeded comparison](reports/spmhd/seed3d/README.md) passed all
12 independent trajectories, 2,700 steps and 252 public output checks.
The [protocol](reports/spmhd/seed3d/criteria.md) uses a local longitudinal
mode on the uniform Phantom lattice with the unchanged v1.0 executable.
The [guide](docs/mhd_scaffolding.md#seeded-magnetic-divergence) records
the setup-only patch, release switch and score. Wave-only uses a positive
10⁻³⁰ reference decay to retain propagation and exact zero damping in Warp.
With cleaning off, both solvers retain the initial field.

Keep these controls. Halving the Courant factor reduced the phase-speed
difference from the initial discrete operator estimate by factors of
3.99 and 3.90 at nx = 16 and 32. At C_cour = 0.30, σ = 1 removed 98.34%
and 89.04% of the initial magnetic energy. Both modes are overdamped.
The strongest Bₓ or φ discrepancy was below 7.68e−18. Raw inactive force
markers differ but agree in classification on every proposal. All 204
saved arrays of the two archived regression cases remained identical.

Keep the weak-mode results separate from strongly varying cleaning speeds.

## Three-dimensional implementation, 26 December 2026

The [3D guide](docs/mhd_scaffolding.md#matching-phantom-v10-on-periodic-3d-waves)
describes the 26 December implementation and benchmark commands. The
[comparison](reports/spmhd/waves3d/README.md) covers 1,825 independent
steps, three modes and three resolutions. All 84 public reference payloads
were unchanged by the rate recorder. The six fast and slow cases passed
all executable checks. The fast inputs vary dissipation and the density
tolerance. Preserve them as independent controls. The slow inputs keep
those choices fixed. Neither result identifies the historical table producer.

The three oblique Alfvén cases use the paper orientation reconstructed
from an incomplete archive. The setup-only wave-speed assignment leaves
the release evolution untouched. The two higher resolutions passed the
strict trajectory checks. At nx = 16 a one-ULP difference in the stored
FP32 grad-h correction appears at step 49. The worst scaled error reaches
1.267e−7 against the 1e−7 gate. Keep the failure. All 925 individual
transitions pass when started from the corresponding Phantom input. The
signed phase speeds of −0.777, −0.862 and −0.935 approach the analytic
−1. The field amplitudes after five periods are 0.0474, 0.0571 and
0.0722 for the imposed 0.1. Phase wrapping makes the five-period B₂
error a poor standalone convergence measure.

Keep the release viscosity switch at the last sampled h and the force
at the projected h. This removes a measured staging discrepancy in replay.
Keep one bounded candidate list per stage for these waves. The [A/B
check](reports/spmhd/waves3d/neighbor-comparison.json) found bitwise
agreement across the six magnetosonic histories. Both force divergence
operators have independent trace checks. The separate density-loop
divergence with mixed neighbor h values remains unmatched.

Keep the shared neighbor collector specialized by grid dimension. A
[controlled comparison](reports/spmhd/waves3d/controls/isolation.json)
traced the Tóth slowdown to handling volume stencils on the line grid.
Specialization brought graph time from 1.138–1.139 back to 0.963–0.978
ms/step against 0.973–0.977 on bb62b714. All five line and plane controls
and all nine wave trajectories retained byte-identical arrays. Register
both concrete overloads before graph capture to avoid a missing kernel
when switching dimensions. The focused CUDA suite passed 183 tests in
FP64 and 176 in FP32, with six FP64-only setup checks skipped in FP32.

The [seeded benchmark](#seeded-divergence-26-december-2026) follows
up these wave controls. Preserve the failed strict score. No production
defaults or merge decision follow from these results.

## Matched benchmark procedure and next cases

Keep the nine NDSPMHD decks and their recorded outcomes as regression controls. For each
additional comparison, identify the paper or code release, input files,
build choices, initialization, numerical options, resolution, output times
and diagnostics. Record differences between the paper and executable.
Freeze the reference outputs and comparison criteria before scoring Warp.
Preserve each case's kernel, induction variable, force law, dissipation,
cleaning and timestep choices. Document unavailable options and unmatched
settings explicitly.

Report implementation agreement separately from physical accuracy. A
shared phase error, for example, can pass the executable comparison while
missing the analytic wave target. Retain native arithmetic and the strict
vortex trajectory diagnostic with its original thresholds. Include
physical budgets and resolution trends alongside sensitive trajectories.
Keep local experiments separate from reference reproductions.

## Benchmark and modelling inventory

### Current NDSPMHD v2.1 comparisons

The nine decks below use the [same CUDA implementation](docs/mhd_scaffolding.md#warp-cuda-particle-solver)
with case-specific options. The [measurements](#shared-implementation-and-measurements-25-december-2026)
cover 31 earlier independent trajectories and four separate cleaning controls.
The [planar comparison](reports/spmhd/matched26/README.md) adds three
release inputs and repeats five regression cases.

| Case and input | Reference comparison | Independent checks and open items |
| --- | --- | --- |
| 1D Brio–Wu, `mshk1.in` | Passed | Retain profiles and spacing and timestep controls. |
| Ryu–Jones, `mshk3.in` | Passed, including Morris controls | Retain Riemann profiles and shock jumps. |
| Tóth strong shock, `mshk7.in` | Passed, including direct B controls | Track shock heating and profile errors under refinement. |
| Oblique circularly polarized Alfvén wave, `mstable.in` | Passed | Separate phase and amplitude. Nominal field RMS misses the 5% one-period target, refined run passes. |
| Unstable oblique Alfvén wave, `munstable.in` | [Strict trajectory failed](#tensile-stability-26-december-2026). All 664 restored transitions passed. | Pairing onset and peak reproduced. Late energy growth is unphysical in both solvers. |
| Orszag–Tang, `morstang.in` | Strict 128² trajectory failed. All 910 restored steps passed. | Retain Athena++ comparison, spectra and arithmetic controls. Follow localized divergence and late momentum drift under refinement. |
| Rotor, `test5-2Dmhdrotor/mrotor.in` | Passed all checks through t = 0.15. | Compare density, pressure, Mach number, magnetic pressure, disk angular momentum and directional expansion. Retain the reference allocation caveat. |
| Advected current loop, `test7-2Dcurrent-loop-advection/jadvect.in` | States and rates passed through ten crossings. Strict raw force clock failed. | The force limit was always at least 233 times the Courant limit. Retain both clocks, field shape, magnetic energy loss and volume-weighted divergence. |
| Planar Brio–Wu, `test1.1-2Dbriowu-shock/mshk1.in` and `mshk1.shk` | Strict trajectory and clock failed. All 661 restored transitions passed. | The cubic input ends at t = 0.08. Track the fixed edge, interior profiles and transverse motion separately. Score Morris, quintic and vector-potential inputs separately if pursued. |

### Planar comparison, 26 December 2026

The [three new examples](docs/mhd_scaffolding.md#rotor-current-loop-and-planar-briowu)
use the shared graph driver and the release settings for each case.
The [comparison bundle](reports/spmhd/matched26/comparison.zip) includes
paired videos and the strict scores. The original and instrumented builds
produced identical public dumps at all 126 outputs. All 3,064 individual
CUDA transitions passed the state and rate limits when restored from the
reference. The loop still misses the inactive force clock in replay.
Correcting fixed-row divergence and periodic image viscosity removed
systematic local errors in planar Brio–Wu. Its independent trajectory
remains sensitive near the fixed boundary. The first one-ULP control also
reassigned three fixed rows. Use the follow-up controls below to separate
these effects. Keep the original limits and the unresolved results. Repeat performance
measurements on an idle GPU. The five regression cases passed, including
the reduced 32² vortex. This does not change the 128² verdict.

### Failure investigation, 26 December 2026

The [failure report](reports/spmhd/failures26/README.md) and
[boundary figure](reports/spmhd/failures26/boundary.png) cover the two
failed planar cases. Restoring Fortran's own inputs reproduces all bytes
of both histories and public dumps. The [reverse replay](docs/mhd_scaffolding.md#checking-the-release-stepper-on-cuda-states)
also passes state and rate tolerances at every CUDA input. Keep the loop
force clock formula. The saved accelerations and stage lengths reproduce
both sets of raw limits exactly and the force bound never selects a step.

The reference's drifting fixed strips amplify perturbations. Holding their
positions stationary suppressed the growth in a local diagnostic. Keep
the release closure in the matched deck. Changing the global timestep
sequence transmits a large boundary perturbation to the interior. The
actual CUDA intervals alone account for only part of the observed
interior separation. Retain strict scores and spatial diagnostics.

The [Phantom parent and child comparison](reports/spmhd/failures26/phantom/README.md)
rules out the March 2018 induction transition alone as an explanation of
the historical field norms. Use the reproducible v1.0 run as a separate
executable target for 3D. The historical producer remains unidentified.

### Further cases and published model options

These are candidates requiring a reproducible reference and specified
parameters. The [survey](#survey-and-selection-22-december-2026) records
alternative formulations. For each selected method reproduce the complete
applicable reference first. Keep supplementary physical tests separately
labelled. An analytic check alone cannot qualify a match to an executable.

| Candidate | Status and comparison to establish |
| --- | --- |
| True 3D oblique Alfvén and linear fast and slow magnetosonic waves | The [paper-era Phantom executable](reports/spmhd/matched26/phantom/README.md) completed the 1,440-particle fast and slow reference cases. The [reconstructed SPLASH field norms](reports/spmhd/matched26/phantom/norms.md) differ from the archived tables. Keep this runnable release separate from the historical targets. The [3D implementation](#three-dimensional-implementation-26-december-2026) covers fast and slow modes at three resolutions. Only the slow series holds its numerical controls fixed. The oblique series also covers three resolutions. Rotation and temporal convergence controls remain open. |
| Seeded magnetic divergence | [All 12 weak-mode comparisons passed](#seeded-divergence-26-december-2026). Separate off, wave-only and damped controls cover both force operators and energy transfer. Strongly varying cleaning speeds remain open. |
| Perturbed low-β equilibrium and tensile instability | [Ordered and alternating-column controls](#tensile-stability-26-december-2026) at β = 0.1, 1 and 10 passed state and rate checks. Retain inactive clock failures. Random disorder remains open. |
| Artificial dissipation | Matched fixed and switched NDSPMHD artificial resistivity on waves, loops and shocks. Separate gradient switches, signal speeds, viscosity and conductivity remain open where specified. |
| Magnetized blast wave | [Four NDSPMHD controls passed](#magnetized-blast-26-december-2026). Compared directional pressure contours and profiles with 256² and 512² Athena++ grids. Full-resolution cleaning remains open. |
| Pressure-balanced magnetic discontinuity | [Seven matches](#magnetic-interfaces-and-shear-26-december-2026). Conductivity reduces pressure errors while broadening the density jump. |
| Magnetized Kelvin–Helmholtz instability | [Fourteen strict matches in fifteen comparisons](#magnetic-interfaces-and-shear-26-december-2026). The original spacing passes isolated replay. Growth is resolution sensitive. |
| Ohmic resistivity and magnetic diffusion | [Eight positive-η matches](#ohmic-diffusion-26-december-2026) and three zero controls with unused clock failures. |
| Current sheet and reconnection | [Nine of twelve strict matches](#double-current-sheet-26-december-2026) with a force-6 momentum audit. Four CT comparisons show resolution-sensitive numerical reconnection. [Five stress controls](#conservative-stress-on-the-sheet-26-december-2026) passed all gates. |

### Longer-term applications and non-ideal physics

Each proposal requires a named existing implementation and case before
it enters the matched suite.

| Candidate | Physical checks |
| --- | --- |
| Anisotropic thermal conduction | Check parallel and perpendicular heat transport and thermal energy balance. |
| Ambipolar diffusion | Check magnetic drift, damping and heating in partially ionized gas. |
| Hall MHD | Check dispersive wave propagation and timestep restrictions. |
| Decaying 3D MHD turbulence | Compare spectra, energy transfer, decay and effective dissipation. |
| Driven turbulence and turbulent dynamo | Match forcing and initial fields. Compare weak-field amplification, saturation and energy budgets. |
| Magnetoconvection | Match thermal and magnetic boundary conditions, heat flux and magnetic response. Coordinate with the [driving and magnetoconvection work](docs/mhd_scaffolding.md#magnetic-driving-and-magnetoconvection). |

### Normal runner integration, 26 December 2026

User decision on 26 December 2026. Route the experimental CUDA implementation
through normal cases and the registered scheme. Keep matched settings and the
reference programs as validation clients. Work only in the experimental tree.

1. Register the scheme, configuration and stage entry. Use the shared runner
   and graph lifecycle with the release clock, retained rates and device status.
   Check one Orszag–Tang case before extending the numerical comparison.
2. Separate all physical setups and presets from reference file tooling.
   Register parameterized families with ordinary case declarations and CLI
   discovery. Preserve the 137 named parameter sets and check their metadata.
3. Expose physical B, divergence and cleaning through standard plotting and
   completed-step publication, including lower dimensional states with
   three-component fields. Keep traces optional for comparisons.
4. Retire the parallel benchmark loop. Review neighborhood, timestep and
   observation overlap against shared helpers. Retain only specializations
   needed for the matched equations, clock or device-resident execution.
5. Exercise the normal CLI, rendered fields, graph replay and callbacks.
   Compare output indices, states, rates, physical diagnostics and costs to
   the frozen pre-integration histories and the pinned reference results.
   Preserve earlier failures and report unverified coverage separately.

**Outcome on the experimental branch.** The [case guide](docs/mhd_scaffolding.md#running-a-magnetic-case)
covers 14 registered families and 137 presets. The shared runner owns
stepping, graph replay, acceptance, watchdogs and output. The registered
scheme uses the existing leapfrog driver and the release-specific device
clock. The validation client adds history capture and reference scoring.
It has no separate simulation loop. The shared plotting hooks and native
completed-step adapter expose physical magnetic fields in 1D, 2D and 3D.

The [comparison and movies](reports/spmhd/runner26/README.md) record
17 complete trajectories, 8,415 accepted graph replays, zero fallbacks
and 398 decoded frames. Every saved trace and dump array matched the
prior CUDA history. Twelve runs passed every external check. Three missed
the inactive force-clock check. The Phantom Alfvén wave and planar
Brio–Wu trajectory retain their earlier discrepancies. Two additional
wave movies cover unpaired presets. All 137 short graph and eager checks
agreed exactly. This is a migration result, not a new physical qualification.

A shared-runner audit isolated repeated GPU mask indexing in the plot
backend. Packing the display fields once per frame reduced the eight-step
Orszag–Tang audit from 1,060 host synchronizations to 25. All plotted
pixels below the title were unchanged. Three full comparisons repeated
after this change matched again. The runner reads one packed observation
per accepted step for the normal callbacks and watchdogs. The old benchmark
could queue a block between reads. Timing varied in both directions.
Retain the cost investigation and the existing trajectory failures before
considering a merge. Full stage files use eager stepping and do not yet
support restart. Particle reordering remains unsupported.

### Implementation and verification work

- Preserve the state, system, scheme and solver split. Reuse Core search,
  periodicity, kernel evaluation, density machinery and shared integration.
  Verify each added option against the paper and code, with Spheral checks
  where applicable. Keep the published method, executable behavior and
  local controls identifiable in the comparison.
- Supply runnable examples, reference provenance, regression tests and
  reproduction instructions. Retain failed comparisons, matched profiles,
  time histories, videos and conservation, positivity and dissipation
  diagnostics. Follow the repository run and viewer rules. Deliver
  intermediate results in the experimental worktree.
- Track the open [GPU cost investigation](#vortex-sensitivity-and-graph-cost-25-december-2026).
  Repeat timings on an uncontended device. Record wall time, ms/step,
  CUDA time, activities, copies and host synchronization. Preserve graph
  replay and verify unchanged results after shared-driver optimizations.
- Formal time order, general 3D support beyond periodic waves,
  checkpoint/restart equivalence and production integration remain
  unverified. Keep public defaults unchanged
  and review benchmark coverage before a later merge.

## Physical interpretation, 26 December 2026

The [matched budget review](reports/spmhd/systematics/budgets/README.md)
uses 101 common outputs and 11 Fortran runs. Keep native evaluation of
the kernel and initial conditions. CUDA energy partition, entropy and
magnetic divergence statistics agree with the observed control ranges.
Peak normalized momentum drift was 16.44 ppm against 9.56–15.04 ppm,
and final resolved density power differed by 0.02374% against a maximum
of 0.02211% among the eight seeds. Neither establishes a material Warp
bias. Preserve the failed trajectory diagnostics. Prioritize resolution
sensitivity of drift, localized divergence and independent physical
accuracy over matching a particular floating-point evaluation order.

## Systematic differences, 25 December 2026

The [arithmetic controls](reports/spmhd/systematics/README.md) isolate
a small systematic startup difference. Of 16,384 densities, 12,046 are
lower on CUDA and the rest agree. Substituting the release kernel values
on a fixed lattice reduces the signed mean magnitude by 64.6%. Reversing
the gather alone barely changes it. The mean over 909 restored physical
updates is −7.49e−20 versus a mean absolute error of 4.56e−17.

With all eight original calibration runs and limits fixed, the GPU
exceeded 13/14 limits. Separate validation runs matching only W throughout
or only initial velocity and B each exceeded none. Enabling contraction
only in the Fortran rates object gave final velocity RMS separation
0.00952 from identical physical inputs. This supports sensitivity to
arithmetic. Localized errors remain possible. Keep both substitutions
diagnostic and the independent result unresolved. The optional signed
replay summary preserved every recorded local comparison. All 109
focused FP64 tests passed.

## Vortex sensitivity and graph cost, 25 December 2026

The user agreed to keep the strict trajectory comparison as a diagnostic,
establish a late-time reference envelope and investigate high device
activity. See the [matched report](reports/spmhd/activity/README.md),
[separation plot](reports/spmhd/activity/sensitivity.png) and
[verification bundle](reports/spmhd/activity/comparison.zip). The
[guide](docs/mhd_scaffolding.md#checking-vortex-sensitivity) describes
both comparison modes. All work remains experimental.

- The three state constructions in synchronized leapfrog each cloned
  15 tensors. Endpoint prediction cloned Ω once more. In `f21b0cf9`
  the full driver borrows unchanged inputs while protecting in-place
  writes. Standard stage calls retain isolated storage. The shared
  integration formulas, reference rates and fixed graph inputs remain.
- Ryu–Jones dropped from 203 to 141 device activities per step and from
  65 to 5 copy events. The 128² vortex dropped from 172 to 126 and from
  50 to 4. The remaining tagged updates issue many small arithmetic
  kernels. Preserve the shared driver and evaluate any fusion there.
  Competing processes affected both timing series. The full vortex took
  11.801 s (12.968 ms/step, 5.068 CUDA ms/step), up from 10.563 s
  (11.607 ms/step, 3.963 on CUDA). Throughput improvement is unproven.
- All 35 histories and output archives were byte-identical to `27527d93`.
  The 107 focused FP64 and 81 FP32 tests passed. All 910 restored vortex
  transitions passed. Keep the reduction in copies.
- In `e6354929` the optional envelope uses eight seeded, one-spacing
  velocity perturbations of the original executable. The outward-only
  holdout passes. The GPU run exceeds 13 of 14 empirical limits. The
  largest excess is 35.8% for the peak normalized coarse By error
  (7.40e−5 vs 5.45e−5). One of eight controls also falls outside the
  remaining seven when left out. Velocity separation grew at 31.62–32.08
  per unit time for the references and 32.13 for the GPU. These are
  finite perturbation growth rates. The largest Lyapunov exponent is
  undetermined. Resolved shell discrepancies on a 64² grid stay below
  0.024% of total reference band power at t = 1.
- Verdict remains unresolved. Initial velocity perturbations alone do
  not bound all sources of arithmetic variation. Keep the measured
  envelope fixed. Independently vary reference arithmetic or compiler
  evaluation order before attributing the excess to the magnetic model.

## Shared implementation and measurements, 25 December 2026

The user requested removal of duplicate machinery and new measurements
with the same acceptance criteria. Revision `27527d93` removes the local
integrator kernels and full-step scheme. The example calls the registered
synchronized leapfrog. The system handles tagged state and the predicted
endpoint. The scheme supplies stage derivatives. The stage calls
`solveStageSupport` with a resident Monaghan extension, shares density
moments with PESPH and uses Core spline values and radial derivatives.
The [implementation guide](docs/mhd_scaffolding.md) explains why reflected
slots, the q² lookup, the release Newton residual and device termination
require specialization. The registry warns about retained leapfrog rates.
These decks predict endpoint velocity. Formal time order remains unverified.

The [baseline report](reports/spmhd/shared/README.md) and
[comparison archive](reports/spmhd/shared/comparison.zip) include all
35 cases, timing pairs, profiler output, physical controls and the
synchronized movie. Compare the [previous CUDA report](reports/spmhd/cuda/README.md)
at `6286c656`. Both runs start independently from the decks and use the
unmodified NDSPMHD v2.1 executable and its dump-checked diagnostic build.
The thresholds remain 1e−7 for scaled state and rates and 1e−10 for
absolute clock errors. All output schedules and pass/fail outcomes match
the previous implementation. All runs retained positive density, pressure
and internal energy.

| Check | Outcome and decision |
| --- | --- |
| Independent runs | All 20 shock tubes and 10 of 11 periodic trajectories passed. No change to the public roster or defaults. |
| 128² Orszag–Tang | Reached t = 1 at step 910 with all 101 output indices matched. Rates first exceeded tolerance at step 418, state at 419 and clocks at 558. Final peak density difference was 0.01120. Keep the trajectory marked failed. |
| Local consistency | All 910 isolated transitions from restored reference inputs passed. Peak scaled state error was 1.32e−14 and rate error was 1.23e−12. The separate one-ULP Fortran perturbation reached a peak density difference of 0.01054. The origin of the growth remains unresolved. |
| Resolution | One-period Alfvén field RMS was 8.15% at nominal resolution, 8.97% at half Courant and 1.76% at 64 × 128. The nominal 5% target remains open. Against Athena++ at t = 0.5, vortex density MAE fell from 0.0387 at 16² to 0.0111 at 128². |
| Cleaning | Four optional controls reduced mean divergence. At 64² the endpoint mean fell from 0.02487 to 0.01573 and ideal-energy drift rose from 0.269% to 0.404%. Keep separate from release qualification. |
| Cost | The 128² validation loop took 10.563 s or 11.607 ms/step. CUDA events measured 3.963 ms/step versus 2.684 previously, with competing GPU work observed. Matched early-step timings increased 29–38% for shocks and 2.8–9.8% for periodic cases. This is a regression. |
| Profiling | One graph launch per warm step with no host sync inside replay. Ryu–Jones device activities rose from 57 to 203 per step, including more tensor operations and copies. The number of density sweeps was unchanged. |
| Tests | 95 focused FP64 and 69 FP32 tests passed. A separate PESPH infinite-mass gradient discrepancy reproduces on the original and shared reductions. The full repository suite was collected only. |

The activity investigation above follows up this baseline. No 3D,
restart or production qualification is claimed.

The prior experiments and their unresolved failures remain in the
[retired investigation record](reports/spmhd/cuda/retired-plan.md)
and in `8b714376:SPMHD_PLAN.md`. They do not qualify this implementation.

## Survey and selection, 22 December 2026

The question here is which **particle** discretization can carry magnetic forces,
induction and divergence control through the existing SPH stages. The earlier
[meshless plan](DRIVEN_TURBULENCE_PLAN.md#stages-g-and-h-mhd-and-magnetic-driving)
keeps its own MFM/MFV ordering. Its [independent oracles](docs/mhd_scaffolding.md)
already cover exact waves and diffusion. No magnetic evolution was found in
the committed frontend. Do not put B in the hydro conserved vector.

| Family and evidence | What it buys | What to test or what is missing |
| --- | --- | --- |
| [Price & Monaghan II](https://arxiv.org/abs/astro-ph/0310790), [Tricco review](https://arxiv.org/abs/2311.13666) §§3–5 | A variational pair of mass-weighted induction and symmetric Maxwell stress. Compatible thermal work permits a discrete energy check. | Attractive longitudinal stress can clump particles at low plasma beta. Børve subtraction sacrifices exact momentum. Test that change separately on disordered, strongly magnetized lattices and measure momentum injection. |
| [Tricco & Price](https://arxiv.org/abs/1206.6159), [Tricco, Price & Bate](https://arxiv.org/abs/1607.02394), [OpenGadget3 study](https://arxiv.org/abs/2511.19615) | Conjugate difference divergence and symmetric gradient exchange energy with a wave field. Evolving psi/c_h handles variable wave speeds. Cosmological tests provide evidence beyond wave tubes. | Cleaning transports and damps a particular discrete divergence. It does not guarantee zero monopole force. Track symmetric force divergence separately, and distinguish energy transfer from loss. |
| [Wissing & Shen](https://arxiv.org/abs/1909.09650) | Geometric density weights target contact errors. | Requires matched induction and work. Compare at a pressure-balanced density jump before shear or dynamo claims. |
| [Iwasaki & Inutsuka](https://arxiv.org/abs/1106.3389) | A compressive Riemann solve plus characteristics for transverse waves offers a shock-oriented alternative. | Needs MHD reconstruction and a tested transverse solve. Hydro GSPH alone cannot capture rotational discontinuities. Compare Brio–Wu and a rotational wave separately. |
| [Wurster et al.](https://arxiv.org/abs/1706.07721), [SWIFT preprint](https://arxiv.org/abs/2608.06978) | Artificial resistivity choices and newer switched dissipative terms address discontinuities over large dynamic ranges. | Compare magnetic decay, weak-field amplification and shock heating. Numerical resistivity cannot specify a physical magnetic Reynolds number. |
| [Tsukamoto 2026](https://arxiv.org/abs/2606.28197) | An adjoint elliptic projection can reduce the chosen divergence towards roundoff with non-increasing magnetic energy. | Promising second constraint method. Benchmark the actual residual, null space, solve cost and graph safety with Core linear algebra before adopting. |
| [Hopkins & Raives](https://arxiv.org/abs/1505.02783) | Finite-volume meshless MHD offers a useful independent comparator. | Requires magnetic Riemann fluxes and moving-face, volume and mass accounting. Euler potentials restrict winding/topology and vector potentials add gauge and stability issues (Tricco §3). Neither supplies a drop-in particle constraint. |

Local Spheral 116c71f2e has no MHD, magneticField or magnetohydrodynamics
implementation under src. GIZMO 519be7dc hydro/hydro_core_sph.h, MAGNETIC
block, forms the Maxwell dyad less half the trace of the dyad times I, pairs a
symmetric cleaning gradient with direct differences, and has extra normal-field
correction and dissipation machinery. This is a structural cross-check only.
The published equations govern the baseline. No reference-code switches copied.

## Reproducible reference options, 24 December 2026

The closest runnable follow-up to Price & Monaghan (2004) Paper I is Daniel Price's
[NDSPMHD v2.1](https://users.monash.edu/~dprice/ndspmhd/). The
[2012 paper](https://arxiv.org/abs/1012.1885) accompanies the initial
release. The 2015 v2.1 source and matching [worked examples](https://ndspmhd.readthedocs.io/en/latest/examples.html)
define a later, independently reproducible target. The [source](https://github.com/danieljprice/ndspmhd/releases/download/v2.1/ndspmhd-v2.1.tar.gz)
and [examples](https://github.com/danieljprice/ndspmhd/releases/download/v2.1/ndspmhd-examples-v2.1.tar.gz)
downloaded successfully. The unmodified Brio–Wu 1D target built with
GNU Fortran 13.3.0 using SYSTEM=gfortran and NDSPMHD_DIR set to the
unpacked release. The [local evidence](reports/spmhd/reference-survey-20261224/SHA256SUMS)
keeps both archives with checksums and the compiler log. Build only,
with warnings. No numerical run or claim of agreement.

* Start with MHD/test1-1.5Dbriowu-shock/mshk1.in and mshk1.shk. They
  specify the same far states as Paper I Figure 2, γ = 2 and t = 0.1.
  The Makefile selects setup_shockND.f90, which sets dsmooth = 0.
  The inputs specify spacing 0.000705, cubic spline, density summation,
  hfact = 1.2, C = 0.3, switched viscosity, fixed artificial conductivity
  and resistivity, direct B evolution and no divergence cleaning. The
  build selects stepND_leapfrog_mhd.f90. Treat the complete release
  configuration as one method. Do not transplant its choices into Paper I.
* MHD/test2-1.75Dmhd-shock/mshk3.in exercises the seven-wave Ryu–Jones
  problem in [Figure 13](https://arxiv.org/pdf/1012.1885#page=35), with
  cubic spline and t = 0.2. Its resistivity switch differs from mshk1.
  [Figure 14](https://arxiv.org/pdf/1012.1885#page=36) uses 2D quintic
  Brio–Wu. It cannot validate the 1D cubic run. The examples provide
  inputs and plotting instructions. Generate and freeze full reference
  dumps before a port. Keep the independent Athena++ comparison.
* [Phantom](https://arxiv.org/abs/1702.03930) has a stronger published
  convergence target for waves. The [companion archive](https://github.com/phantomSPH/phantom-examples/tree/586e55d4acb6810d4cd2e9c01d6881cd35b0f70c/mhd)
  includes seven resolutions of [Alfvén error norms](https://github.com/phantomSPH/phantom-examples/blob/586e55d4acb6810d4cd2e9c01d6881cd35b0f70c/mhd/alfven/errors.txt),
  linear wave tables and Brio–Wu inputs. Some input files point to
  prior output dumps absent from the archive. Pin the executable and
  regenerate the initial conditions, then check the norm definition and
  output number before comparing. The [current derivative tests](https://github.com/danieljprice/phantom/blob/cd5cae065b47d854ce0bc6b7706a83ebece3710b/src/tests/test_derivs.f90#L487-L549)
  also provide isolated MHD tolerances. A newer checkout cannot establish
  the precise executable used in 2018.
