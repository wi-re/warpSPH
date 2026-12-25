# Smoothed particle magnetohydrodynamics

On 22 December 2026 the user requested a separate investigation, literature survey first, followed by schemes, validation and useful examples. Branch `codex/spmhd` starts from dev fast-forwarded to the committed frontend at 745cef1c.

**Current result.** The [multidimensional comparison](#multidimensional-verdict-25-december-2026)
matches ten of eleven NDSPMHD v2.1 trajectories. The full 128² vortex
fails the strict long-time comparison. The supplied wave misses its 5%
accuracy target. Active cleaning lowers mean divergence with increased
energy drift. Keep the experimental CPU FP64 solver and all controls in
this worktree. No shared default has been selected.
See the [benchmark evidence](reports/spmhd/nd21-2d/README.md) and
[reproduction guide](docs/mhd_scaffolding.md#periodic-multidimensional-ndspmhd).

**One-dimensional results.** The [inflow comparison](#inflow-verdict-25-december-2026)
matches NDSPMHD v2.1 for eight Ryu–Jones and eight Tóth runs, extending the
[four Brio–Wu comparisons](#ndspmhd-matched-benchmark-verdict-25-december-2026).
The independent Riemann solutions and grid comparisons separate physical
accuracy from release parity. See the [evidence](reports/spmhd/nd21-inflow/README.md)
and [reproduction guide](docs/mhd_scaffolding.md#matching-the-ryujones-and-tóth-inflow-tubes).
The release examples remain experimental CPU FP64 paths. The separate
[2004 reproduction](#two-shock-verdict-23-december-2026) remains open.

**Earlier work.** The isolated solver covers periodic, fixed-support
ideal SPMHD, constrained cleaning and optional shock terms. Known-field
wave tests pass. Particle crossings in Brio–Wu and late vortex overshoot
prevent production qualification. Keep the registered solver roster and
defaults unchanged. See the [example commands and equations](docs/mhd_scaffolding.md),
[measured decisions](#force-shock-and-vortex-decisions-22-december-2026)
and [latest diagnostic comparison](#diagnostic-comparison-at-the-observed-instability-scale).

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

## First experiment and gates declared before implementation

Use the experimental acoustic-core precedent, with **fixed, common support**,
periodic equal-spacing starts, n_h=4, raw kernel and one lattice mass correction,
ideal gas, no artificial transport, no force subtraction. Test smooth gas-pressure
dominated flows first. Compare the conservative ideal SPH equations with the same
scheme plus constrained cleaning. Separate undamped exchange from damping. Keep
RK4, fresh stages, masses, thermal u and geometry fixed across each comparison.
Use the built-in time integrator and Core search and derivatives. No new registry
or public configuration switch pending acceptance. The tenets in CONTRIBUTING.md
also keep experimental hypotheses beside the experiment.

1. Uniform translation and zero-field recovery. Compare to the hydro operator.
   Require FP64 force and derivative residuals below 1e-10 on a small lattice.
   Exercise unequal density and compression in the instantaneous total-energy
   and momentum balances including cleaning energy (absolute error below 1e-10).
2. Circular Alfvén wave, both transverse components. At one crossing require
   relative transverse RMS below 5% at nx=64, decreasing from nx=32, amplitude
   loss below 1%, relative total energy and entropy drift below 1e-5, positive
   pressure and u. Halve dt at fixed nx to separate time and spatial error.
3. Seed a longitudinal Fourier error. Measure RMS and max difference divergence,
   symmetric divergence, wave energy and damping against cleaning off. Target at
   least a factor two RMS reduction after a half sound crossing with damping,
   and energy exchange without loss in the undamped semidiscrete check.
4. Before shock or production use, add explicit dissipation and measure a shock
   tube against an independent reference, then rotor, Orszag–Tang, field-loop
   advection, strongly magnetized disorder and 3D convergence. Adaptive support,
   restart, boundaries, CUDA graphs and performance need their own gates.

## Strong-field extension, 22 December 2026

Test the symmetric force-divergence correction in [Iwasaki 2015,
eq. 2](https://arxiv.org/abs/1509.04369) and Tricco eq. 39. GIZMO's
hydro_toplevel.cc lines 676–679 also contain a normal-field subtraction with
other source terms. Our variant varies only the force coefficient xi = 0,
1/2 or 1. Do not insert this in the thermal work or induction update.
The nonconservative work and momentum defect are genuine costs.

For longitudinal motions along a constant field the magnetic force vanishes
in the continuum. Use a standing sound wave, Bx=4, rho=P=mu=1 (beta=1/8),
v_x=0.001 sin(8 pi x), half a wave period. Hold cleaning off, common dt cap,
support and integrator fixed. Compare each with identical unmagnetized SPH
and with the linear acoustic solution. Require positive pressure, no particle
crossings, final velocity RMS error below 10% of initial RMS, relative energy
and absolute momentum changes below 1e-6. Check that the half correction
cancels the spurious guide-field acceleration on a distorted line to 1e-10
in FP64. Measure the momentum and work costs separately on a nonuniform
magnetic state. A passing aligned case alone cannot select a default.

## First results and decisions, 22 December 2026

[Equations and reproduction](docs/mhd_scaffolding.md) · [operator checks](examples/spmhd/test_periodic.py)
· [trajectory checks](examples/spmhd/validate.py) · [local evidence](reports/spmhd/README.md).
The evidence directory is ignored. Timings below include progress and VisPy
drawing, excluding setup and encoding. All trajectories were short serial CPU
FP64 fixtures. No pre-existing particle MHD times. Core 16e463e, Integrators
103ecf7, Plotting d491b4f, Warp 1.17.0. The current experiment uses one
Core velocity-gradient call for three components. The previous scalar-call
version gave identical wave and seed results. The 64-particle wave went
from 2.481 s / 11.12 ms per step to 2.234 s / 10.02 ms per step, including
rendering. Treat these as observations, not isolated kernel benchmarks.

**Keep for smooth controls.** The calibrated density, hydro recovery,
semidiscrete energy, entropy work and momentum checks pass in 1D, 2D and
3D, including compression with variable cleaning speed. At nx=64 the
Alfvén field and velocity both have 4.026% relative error after one period,
down from 15.95% at 32. Phase lag is 0.04026 rad and relative amplitude loss
7.6e-10. Halving dt changes field error by 3.03e-8. Pressure stays 1, u 1.5,
entropy proxy unchanged, divergence zero. The error is predominantly spatial.

| Control | Steps | Wall s | ms/step | Relative energy change | Observable |
| --- | ---: | ---: | ---: | ---: | --- |
| Alfvén 32 | 112 | 1.309 | 11.68 | −2.15e-10 | 0.159505 field error |
| Alfvén 64 | 223 | 2.234 | 10.02 | −7.54e-12 | 0.04025595 |
| Alfvén 64 half dt | 445 | 3.714 | 8.35 | −2.35e-13 | 0.04025592 |
| Seed off | 65 | 0.990 | 15.24 | −1.33e-15 | RMS / max 0.08660 / 0.12188 |
| Seed wave only | 65 | 1.140 | 17.54 | −1.14e-11 | 0.08550 / 0.12034 |
| Seed sigma 0.2 | 65 | 1.108 | 17.04 | −1.61e-5 | 0.01456 / 0.02050 |

**Keep constrained cleaning as an option.** At half a sound crossing
the damped mode reduces difference RMS 5.95-fold versus off. Symmetric
RMS agrees to the shown digits on this near-lattice case only. Damping removes
energy without heating. Magnetic plus cleaning energy falls from 2.5e-5 to
8.52e-7. The instantaneous loss equals the predicted damping power within
the FP64 gate. Across the seed endpoints P > 0.99996, u > 1.4999, entropy
proxy change below 2e-14, absolute momentum below 3e-17. Sigma is a local test
choice. A single mode at one resolution does not establish an optimal value.

**Reject uncorrected stress for low beta. Retain half subtraction as an
experiment.** Relative longitudinal velocity errors at half a wave period
follow. Every cell gives error, wall seconds and ms/step. The two timestep
caps are 0.0018 and 0.0009. The first cold sound control took 2.919 s /
54.06 ms per step with compilation. The table uses its warm repeat.

| Field and xi | 64, 54 steps | 64 half dt, 108 steps | 128, 108 steps unless marked |
| --- | --- | --- | --- |
| No field | 0.005616, 0.896, 16.59 | — | 0.000816, 1.321, 12.23 |
| Guide 0 | 6.885, 0.868, 16.07 | 6.887, 1.323, 12.25 | 2510, 2.122, 17.11 (124 steps) |
| Guide 0.5 | 0.005616, 0.937, 17.36 | 0.005616, 1.351, 12.51 | 0.000816, 1.445, 13.38 |
| Guide 1 | 0.6255, 0.990, 18.33 | 0.6255, 1.377, 12.75 | 0.06971, 1.465, 13.56 |

At 64 the uncorrected energy drift is only −1.63e-10 while symmetric
divergence RMS reaches 0.410 and difference RMS stays below 1e-9. At 128
the alarm starts at step 74, t=0.0666. Particle order breaks (minimum signed
gap −4.83 dx), P falls to 0.602 and u to 1.224 at the endpoint. Energy and
entropy proxy change by −1.60e-6 and +3.03e-6. This failed control is retained.
Half subtraction matches gas-only motion, minimum gap > 0.999 dx, endpoint
P > 0.9998 and u > 1.4998. Energy drift stays below 3.1e-10, entropy change
below 3e-15 and absolute momentum below 5e-17. Full subtraction fails the
coarse accuracy gate despite passing at 128. On the distorted 2D fixture
half subtraction itself adds net force (1.53e-5, ~0, −0.002454) and work
rate −0.002399. No universal correction or new default is justified.

**Scope.** 50 CPU checks pass separately in FP32 and FP64, plus the FP64
CUDA graph replay of a single 2D derivative with Core deferred validity checks
(51 passed on the host). Eight saved-trajectory checks pass. No whole-step
graph, long-run GPU cost, native backend, restart, shock or turbulent-flow
qualification. Next compare oblique low-beta propagation and momentum drift,
then add paired shock dissipation with independent Brio–Wu reference data.

## Oblique and shock gates, 22 December 2026

User direction on 22 December 2026 assigns the main implementation and
derivations to Sol subagents. This work stays on the existing SPMHD branch.
Keep xi, viscosity and magnetic dissipation as separate comparisons and
preserve counterexamples. No decisions to change defaults.

- **Oblique modes.** In a periodic square use k = 2π(1,2), equal normal and
  transverse background field strengths and a transverse vector with in-plane
  and out-of-plane components, beta = 1/8. Compare the slow and fast
  magnetosonic modes, xi = 0, 0.5, 1 with cleaning and dissipation off.
  Require positive rho, P and u, absolute phase error below 0.20 rad, mode
  amplitude within 15%, normalized perturbation RMS errors below 0.25
  (rho, v, B and P) on refinement and decreasing. Require absolute relative
  energy and entropy drift below 1e-6 and momentum change below 1% of
  the initial wave RMS momentum scale. Check spurious modes and both
  divergences. Change resolution and cap dt independently.
- **Shock dissipation.** Check zero coefficients, uniform fields, compression
  versus expansion, magnetic damping, pair momentum, positive heating and
  energy transfer separately before interpreting the tube. Follow the
  original fixed-support scope. Match initial thermal pressure using actual
  summation density. Measure in-plane and transverse dynamics and minimum
  spacing. Do not infer a physical resistivity.
- **Brio–Wu.** Primary jump x=0, companion at the periodic seam ±1.
  Measure the central unit interval at t=0.1, gamma=2 and mu=1. Reference
  from the [Athena++ Brio–Wu input](https://github.com/PrincetonUniversity/athena/blob/5756e631ad52016aa6b8a27995c7cd955963a145/inputs/mhd/athinput.bw)
  and HLLD, with a reference grid refinement check. This is a numerical
  comparator. Require positivity, undisturbed far states (normalized max
  residual <0.10 on 0.45≤|x|≤0.5), resolved vx and vy, maximum Bx error
  below 0.15, absolute relative energy change below 0.02, and uniform-grid
  MAE for rho, P, vx, vy, By and Bx below 0.08, 0.10, 0.16, 0.25, 0.20
  and 0.05 respectively. Check crossing, entropy, momentum, timestep and
  refinement independently. Passing broad screening limits is insufficient
  to qualify a shock scheme.

For smooth transport cost, compare the circular wave at nx=64 after one
period with both coefficients off, viscosity alone and resistivity alone,
each coefficient 1 when enabled. Keep the previous 1% amplitude-loss,
5% RMS and 1e-5 energy/entropy limits. This probes whether a constant shock
coefficient is acceptable away from shocks. It does not fit a switch.
For Brio–Wu use fixed xi=1 and sigma=0.2 as one trial, measure viscosity
first against no pair dissipation, then add resistivity at fixed viscosity.
Keep these local example settings distinct from solver defaults.

At fixed xi=1 and sigma=0.2, repeat the viscosity-only row at half dt and
at nx=256. The gap must stay positive under refinement even if all six
profile errors pass. For the oblique field error, separate the initial
projection from the evolved result. Project the initial derivative onto
the continuum polarizations and check for decreasing transverse field and
acceleration errors between 32² and 64² at xi=0.5. These diagnostics change
no evolution equations.

## Oblique waves and shock results, 22 December 2026

[Reproduction and equations](docs/mhd_scaffolding.md#oblique-propagation) ·
[local measurements, timings and movies for all 24 runs](reports/spmhd/oblique-shock/README.md).
All new trajectories were short serial FP64 CPU controls. These trials
retain the same fixed support, calibrated masses, fresh RK4 stages and
three-component physics. The shock tube has two particle masses.

**Keep the oblique fast wave as a regression. Slow-wave accuracy remains
unresolved.** With half tensile correction and no dissipation or cleaning,
the fast mode passes the 32² to 64² comparison. At 64² the worst relative
RMS is 0.129, phase lag 0.132 rad and amplitude error 0.74%. The slow
mode's magnetic RMS falls from 1.578 to 0.707, but the transverse amplitude
still overshoots by 69.5%. Halving the initial timestep at 32² changes
the fast and slow magnetic RMS by less than 0.00018. At 32² the slow
magnetic RMS with xi=1 is 2.346. With xi=0 it reaches 7192 after a velocity
alarm at step 106, despite absolute relative energy change below 6e-9.
All three fast runs at 32² exceed the RMS limit.

For both 64² half-correction runs, rho and P stay above 0.998 and u above
1.498. Absolute energy and entropy drifts are below 1.1e-10 and 4e-13,
and normalized momentum change below 1.3e-6. Difference and symmetric
divergence RMS are 8.05e-7 and 0.00192 for fast, 4.63e-8 and 0.00179 for
slow. The fast run took 17.673 s (299.55 ms/step), the slow run 75.824 s
(279.79 ms/step). No previous 2D baseline.

[Propagating the measured seed](examples/spmhd/oblique_modes.py) in the
linear continuum predicts a relative slow transverse fundamental error
of 0.051 at 64², versus 0.707 measured. The [initial derivative](examples/spmhd/oblique_stage.py)
already mixes the two polarizations. After accounting for the measured
seed, normal and transverse acceleration residuals at 32² are 131% and
113% of the respective ideal rates, including a reversed transverse sign.
At 64² they are 43.5% and 37.3%, versus 3.11% for transverse induction.
The undisturbed control stays below 7.4e-14. Next isolate the discrete
stress, pressure and tensile terms at fixed seed before changing integrators
or introducing a new pressure gradient.

**Keep shock terms opt-in. Reject constant unit resistivity for smooth
transport.** The [pair discretization](docs/mhd_scaffolding.md#artificial-viscosity-and-resistivity)
uses [Price & Monaghan III](https://arxiv.org/abs/astro-ph/0509083) and
[Tricco & Price](https://arxiv.org/abs/1309.5437) with a local fast upper
bound and constant coefficients. Spheral 116c71f2e SPH/SPH.cc pairs
viscosity with work but has no magnetic counterpart. GIZMO 519be7dc
hydro/hydro_core_sph.h uses different signal speeds and switches. On
distorted 1D–3D controls the extra material energy rate cancels within
1.4e-17. Disabled derivatives and timestep limits agree bitwise with the
previous implementation. No new stage synchronization or launch when off.

At nx=64 and dt capped at 0.0015 (667 steps), viscosity alone matches
the disabled Alfvén result, field error 0.04026 and unchanged entropy.
Resistivity alone leaves 62.7% of the amplitude, field error 0.376 and
entropy proxy change +0.00407 despite energy drift below 5e-13. Timings
off / viscosity / resistivity were 5.465 / 6.455 / 6.331 s or 8.19 /
9.68 / 9.49 ms per step. The enabled cost includes another pair traversal
per stage and a timestep estimate. These are single runs with drawing.

**Reject both tested shock prescriptions for general use.** The
[Athena++ input](https://github.com/PrincetonUniversity/athena/blob/5756e631ad52016aa6b8a27995c7cd955963a145/inputs/mhd/athinput.bw)
with VL2, HLLD and outflow boundaries gives a numerical comparator.
Restricting 4096 to 2048 cells gives MAE below 0.001 in all six fields
against a separate 2048 run. The native table and NPZ agree exactly.
The particle comparison uses the 4096-cell grid. Each row below passed
the broad profile and positivity gates. A negative signed gap indicates
that some particles exchanged order during evolution.

| nx | αV | αB | MAE rho | MAE P | MAE vx | MAE vy | MAE By | Min gap / dx | ΔE/E | Δentropy proxy | Wall s | ms/step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0 | 0 | .0186 | .0303 | .1071 | .1505 | .0756 | −13.07 | .00245 | 1.66e-7 | 6.288 | 15.72 |
| 128 | 1 | 0 | .0154 | .0259 | .0586 | .1063 | .0685 | +.0949 | .00446 | .0705 | 6.743 | 16.86 |
| 128 | 1 | 1 | .0266 | .0462 | .0689 | .1033 | .0519 | −.0573 | .00185 | .2148 | 6.910 | 17.27 |
| 256 | 1 | 0 | .0146 | .0260 | .0526 | .0953 | .0439 | −1.951 | .00296 | .0823 | 14.231 | 17.79 |
| 256 | 1 | 1 | .0201 | .0320 | .0480 | .0683 | .0343 | −.2651 | .00079 | .1648 | 13.977 | 17.47 |

Maximum Bx error stayed below 5.6e-6, absolute momentum change below
3e-15 across the symmetric two-jump domain. Halving dt at 128 changes
each dissipative minimum gap by less than 0.00003 dx. Viscosity alone
loses order at 256 and pressure MAE increases slightly. Adding resistivity
improves By and vy while increasing the density and pressure errors versus
viscosity alone. The tighter five-field refinement comparison in the saved
validator is a diagnostic added after the first runs. Both variants fail
the independent order check. Next locate the first crossing relative to the
mass jump and compare a switched magnetic term against the same smooth
and discontinuous controls. No default change.

The combined SPMHD and reference suite passes 89 FP64 checks, including
reverse-mode differentiation at fixed adjacency and CUDA graph replay of
the 2D stage and timestep with each pair option jointly off and on. CPU FP32
passes 86 with the two CUDA checks and FP64 gradcheck skipped. Whole-step
GPU replay, production shock handling and 3D flow validation remain open.

## Force balance and selective dissipation, 22 December 2026

The user authorized continued investigation on the isolated experimental
worktree without pausing for review between steps. Preserve the controlled
comparisons above, including failures. Continue to use Sol for derivations
and implementation. No production promotion.

1. Split the t=0 slow-wave residual into gas pressure, magnetic pressure,
   tension and monopole subtraction. Reassemble to 1e-10 in FP64 and
   compare signed coefficients to the measured-seed continuum prediction.
   Test a matched alternative stress and induction if indicated. Use the
   existing aligned, fast and slow criteria at unchanged support, xi and
   timestep policy. Check conservation and zero-field behavior explicitly.
2. Record the first signed Brio–Wu order violation, original particle
   labels and masses, location relative to the contact, and neighboring
   states. Reproduce the prior 128 and 256 results to 1e-6 in gap/dx,
   without changing dynamics. Keep the existing six profile limits,
   strict positive spacing and refinement checks.
3. Compare selective magnetic dissipation with both off and constant
   unit resistivity at fixed viscosity. Measure the identical circular
   wave (nx=64, cap 0.0015) and tube (nx=128 and 256). Preserve previous
   amplitude, entropy, accuracy, timestep and ordering gates. Verify the
   heat identity, nonnegative coefficients, timestep and derivative replay.
   Reject a switch that merely turns off at the initial discontinuity if
   it cannot control the evolved jump.

### GPU refinement and perturbation controls

Use the existing GraphedIntegratorStep for the short oblique benchmark.
Match the CPU wave, keep the device timestep live, and join accepted-state
bounds and progress to the deferred validity read. Require eager parity
and zero disabled captures. Compare endpoint RMS and phase against CPU
at 32² or 64² to 1e-7 absolute for stable FP64 flows, then extend the
same one-period control to 128² and higher to check spatial convergence.
Record warmup, fallback, accepted replay counts and elapsed cost.

At t=0, compare subtracting the entire constant stress with a perturbation
energy formulation, both at xi=0. Isolate the reference pressure and
magnetic pieces. An explicitly prescribed uniform reference can be used
only for a test with that background. Require positive states, the earlier
RMS, amplitude, phase and drift limits, and the corresponding instantaneous
energy and momentum identities before retaining such a variant. Check
physical energy separately from any modified invariant.

The original first paired-dissipation crossing is between the second and
third light particles at both resolutions. To check sensitivity to the
kernel, compare Core Wendland C2 with cubic at identical compact support,
same mass ratio, recalibrated lattice masses and unchanged initial P and B.
Use the same Brio–Wu limits with fixed unit viscosity, xi=1 and sigma=0.2.
Compare each signal against its own cubic row. Require positive spacing
throughout, decreasing profile errors on refinement (except Bx near zero)
and the existing budgets. The [Dehnen & Aly analysis](https://arxiv.org/abs/1204.2471)
motivates a sensitivity test. Its three-dimensional pairing results do
not diagnose this one-dimensional shock.

### Nonlinear equilibrium in motion

Test the low-amplitude results against a nonlinear rotating equilibrium.
Use a compact, periodic variant of the [Balsara vortex](https://arxiv.org/abs/astro-ph/0308249)
with unit density, mu=1, gamma=5/3, uniform pressure plus magnetic pressure
equal to 1, and equal magnetic and rotational speeds. Choose radius 0.3
in a unit square, peak swirl 0.2, background velocity (1, 0) and one box
crossing. Use a compact radial factor (1−r²/R²)^4 inside the vortex and
zero outside so the periodic seam is exact. Compare the unshifted
conservative scheme against P0=1 alone. Use identical physical states,
fresh RK4, no cleaning, xi=0 and no pair dissipation. Check the advected
profiles at current positions, pressure balance and both divergence
estimators. At 128² require normalized velocity and magnetic RMS <0.10
and decreasing from 64², density and total pressure RMS <0.01, peak
swirl within 10%, positive states, absolute momentum change <1e-6,
relative energy and entropy drift <1e-5, and report normalized divergence.
Repeat the better control at half dt and with zero bulk velocity to
separate timestep and frame effects. Keep errors relative to rotational
motion after subtracting the prescribed boost.

### Pressure jump at the first crossing

The two low-mass pairs close slowly with large thermal pressure variations
among their immediate neighbors. At the previous accepted step, 2w/c̄ is
0.0062 for fast resistivity and 0.0342 for the transverse signal. Test
[Price (2008), eqs. 28–33](https://arxiv.org/abs/0709.2772) artificial
thermal conduction, reusing the existing explicit-pressure operator at
unit coefficient. Compare against zero with cubic, xi=1, sigma=0.2 and
both existing dissipation coefficients 1. Change only conductivity within
each signal choice. This is a gas-pressure sensor, so test separately a
uniform gas pressure contact, unequal masses and heat flow from larger u
to smaller u. Require zero integrated thermal work to 1e-10, dissipative
sign, timestep limiting, unchanged magnetic and momentum derivatives,
and the original refinement, positivity, order and accuracy gates. Check
a pressure-balanced magnetic discontinuity to quantify false conduction.

### Vortex kernel and replay sensitivity

At 128² the unshifted cubic vortex conserves physical energy yet loses
profile accuracy under refinement. P₀=1 reduces profile errors and fails
the physical energy gate. Keep the gates. Vary only the compact kernel
using Core Wendland C2 and calibrated masses, at R=4 dx, for the same
boosted controls. Measure both energy budgets and the change in volume
sum that accompanies a constant pressure shift. Check sensitivity to the
Verlet buffer separately. The current boosted vortex rebuilds about every
second step. Compare 1.2 and 2.0 at 64² with the same kernel, require
identical steps, no hidden disabled graph and profile RMS changes below
1e-6. Count accepted replays, rebuilds and end-to-end cost with video.
No change to the default buffer follows from a single timing.

### Order beyond the first refinement

A positive coarse gap can change sign at the next resolution. If either
conductive signal passes the 128 and 256 checks, retain the same coefficient
and try 512 with dt capped at 0.0000625. Repeat the 128 case with half
the timestep. Use the same reference grid and the same six MAE, positivity,
ordering and energy gates. Report any first failing time in units of dx
to distinguish an early local crossing from later growth.

### Periodic volume constraint

The pressure reference trades physical energy for the volume term P₀ Σm/ρ.
Test a local research variant of the variational SPH pairing for a periodic
box. Preserve the initial calibrated volume exactly by a common density
rescaling. Subtract the volume-weighted mean expansion and pair it with
the mean of gas minus magnetic pressure. This scalar version leaves the
physical B rate unchanged at fixed geometry and physical state. A full
tensor projection would also change the shear response, so defer it.
This is a new hypothesis beyond the surveyed papers. Compare with both cubic vortex controls above at
unchanged initial physical state, gas EOS and support. Do not combine it
with any reference, tensile subtraction, cleaning or dissipation. Use the
same profile, positivity, momentum, physical energy and entropy gates.
In FP64 require instantaneous physical power, linear momentum rate and
volume rate below 1e-10 on a nonuniform state. Check the density rate by
finite differences, an aligned guide field, gradients and whole-step replay.
Record reductions and timing. Any drift of the volume-weighted magnetic
mean or local divergence remains a cost to measure.

### Shared stepper timing check

The first warm repeat of the 64² magnetic-reference slow wave was slower
after extraction of the shared stepper. Compare two more alternating pairs
of frozen before/after versions with video, equal steps, graph counts and
identical endpoint metrics. Keep the observations separate from cold
compilation time and from the physics gates.

### Shock resolution and support

The conductive transverse 256 case reaches t/dx = 25.6. At 512 the
two light particles nearest the jump cross at 25.952. The 256 endpoint
therefore does not establish robustness. Compare the cubic 512 control
with R/dx = 4√2, recalibrating masses and using the actual density sum
to preserve physical P and B. This tests the direction of the joint
limit in [Zhu, Hernquist & Li](https://arxiv.org/abs/1410.4222) using a
local one-dimensional R proportional to √dx anchored at nx=256.
Keep signal, all coefficients, dt cap, endpoint and acceptance criteria.
Record motion of the first two light particles, including any closing
speed at the endpoint. Require positive order and the original gates at
least through t/R = 9.05. R/dx = 8 at 512 would stop at 6.4, before the
original event in support units. If the 512 case succeeds, try the next
refinement along the same path before considering it robust.

### Nonlinear refinement beyond the acceptance pair

The fixed-volume vortex at 128² meets the 64² to 128² targets, with
the peak swirl only one percentage point inside its tolerance. Check
256² with unchanged cubic support ratio and buffer. Retain all gates
and require both relative profile errors to keep falling. Report peak
and both normalized divergence estimates, and watch for loss of accuracy
at late time even if the energy and sampled volume remain constant.

## Force, shock and vortex decisions, 22 December 2026

[Equations and commands](docs/mhd_scaffolding.md) · [local evidence and
timings](reports/spmhd/force-switch/README.md). Short serial FP64 fixtures
include progress and VisPy drawing, excluding setup and final encoding.
All model changes are opt-in. The accepted-state order test stays strict.

**Known uniform field — keep the magnetic reference for smooth controls.**
The initial acceleration split closes within 4.2e-13. Symmetric differentiation
of constant stress on displaced particles dominates the slow-wave residual.
Geometric weights change little at this amplitude. Subtracting the magnetic
dyad alone leaves a large normal residual. The energy-paired reference
reaches an instantaneous modified power residual of 3.5e-17 on the distorted
fixture, versus 0.00124 with direct constant tensor subtraction. Physical
power for the paired variant is still 0.00756. See [Price & Monaghan III,
§4.1](https://arxiv.org/abs/astro-ph/0509083) for the distinct published
dyad subtraction. Local Spheral 116c71f2e has conventional P/ρ² in SPH.cc,
no matching magnetic correction.

| One period, field RMS at 32² → 64² → 128² | Verdict |
| --- | --- |
| Slow, magnetic reference, 0.359 → 0.0892 → 0.0291 | Pass at 64² and 128². Halving dt at 64² changes RMS by 2.1e-7. |
| Fast, magnetic reference, 0.690 → 0.186 → 0.0499 | Pass at 64² and 128². Maximum 64² phase error 0.197 rad is close to the 0.20 limit. |
| Slow, half tensile correction, 0.707 at 64² → 0.350 at 128² | Reject. Velocity RMS grows from 0.142 to 2.12. |
| Full pressure and magnetic reference | Both modes exceed 0.20 rad at 64² and pass at 128². Retain as a comparison. |

Aligned magnetic-reference velocity RMS is 0.00562 → 0.000816 at 64 → 128.
The circular wave has 0.0403 field error at 64. There is no general choice
of B₀ for a wound or nonuniform field.

**Replay — retain as an explicit example path.** Matched CPU and CUDA
endpoint RMS and phase agree within 1.3e-12. The warm half-correction
slow wave at 64² took 3.62 s / 13.34 ms per step on CUDA versus 75.82 s /
279.79 ms on CPU. Cold fast 32² cost 8.66 s / 288.60 ms on CUDA versus
4.42 s / 147 ms on CPU. Alternating the original and extracted stepper
for the magnetic 64² slow wave gave 14.54 → 14.65 and 14.72 → 13.75 ms
per step, identical histories and 270 accepted replays out of 270.
The boosted cubic 64² vortex rebuilt on 162 of 324 steps. Increasing
Verlet scale alone from 1.2 to 2 cut this to 36 and reduced cost from
8.04 s / 24.82 ms to 6.63 s / 20.47 ms. Maximum RMS difference was
2.0e-14. The larger list also costs memory. Leave the default unchanged.

**Shock order — reject a pass based on the coarse endpoint.** Instrumented
repeats reproduce the earlier profiles exactly. Unit viscosity and fast
resistivity first cross the second and third light particles on step 274
at both resolutions, t = 0.0685 and 0.03425. Without resistivity the
256 case crosses at 0.05525. Wendland C2 worsens minimum gaps to −0.489
and −0.673 dx. The transverse signal alone changes the first crossing
to step 222, minimum gap −0.533 dx, insensitive to halving dt. Wendland
with this signal reaches −0.836 dx. The transverse switch improves the
64-particle wave amplitude from 0.627 to 0.994, but the entropy proxy
rises 7.95e-5, still 2.01e-5 at 128. Keep it as a diagnostic only.

At unit thermal conductivity the fast signal yields minimum gap +0.0259
→ −0.0105 dx. With transverse resistivity, 128 and 256 pass, including
a half-step check at 128. At 512, mean errors continue falling (By
0.0490 → 0.0293 → 0.0176), all states stay positive, relative energy
drift falls to 0.00079 and entropy proxy growth to 0.0971, yet minimum
gap changes from +0.0201 → +0.00826 → −0.192 dx. The first two light
particles cross at step 811, t/dx = 25.952. The 256 run ends after
800 steps at 25.6. Extrapolating the mirrored pair’s last gap and
velocity predicts t = 0.101385 at 256, within 1.4e-5 of the rescaled
512 crossing. The failure is delayed and local. At 256 the added
conductivity costs 16.24 s / 20.31 ms versus 14.09 s / 17.62 ms.
The existing gas-pressure sensor also conducts across a magnetically
balanced jump. Spheral's ArtificialConduction.cc supplies a hydrodynamic
comparison only. No heat switch is selected as a default.

**Nonlinear rotation — retain the volume experiment as a diagnostic.**
Cubic velocity/field RMS worsens from 0.587/0.278 to 0.652/0.291.
Wendland improves the unshifted 128² result to 0.295/0.202, still outside
the gates. The cubic gas reference reaches 0.0936/0.0447, but physical
energy rises 2.66e-4 relative while the shifted energy stays within
7e-13. The volume change accounts for this difference. Wendland with
the gas reference also misses the profile limits.

The scalar fixed-volume variant retains physical magnetic induction.
This differs from distributing kinetic work with the half-step velocity
as in [Owen](https://arxiv.org/abs/0906.3029) and Spheral's
CompatibleDifferenceSpecificThermalEnergyPolicy.cc. On a distorted
unequal-mass state, physical power, momentum rate and volume rate are
below 5.3e-17. The integrated magnetic flux rate there is
(0.0370, 0.0150, 0.0135). The constraint supplies no flux invariant.
It adds four scalar reductions per stage and two at finalization, all
on device. The 128² crossing cost 20.91 s / 32.67 ms per step versus
19.54 s / 30.53 ms with the gas shift. Relative physical energy drift
is 1.39e-13, entropy drift 8.93e-14 and maximum sampled volume change
6.67e-16. Half dt and zero boost each change velocity and field RMS by
less than 8e-10. The two normalized divergence RMS values are 0.00355
and 0.0155. Symmetry suppresses the mean field drift in this case.

**Refinement reverses the profile verdict.** At 256², velocity and field
RMS rise to 0.377 and 0.216 while the physical energy drift is −4.52e-12.
Peak swirl reaches 1.889 times the target. Total pressure RMS 0.01065
also fails and the divergence RMS values rise to 0.0181 and 0.0575.
The run took 89.61 s / 69.14 ms per step. Retain this as a failure
control. There is no evidence of robust nonlinear convergence.

### Late vortex growth

Repeat the failing 256² case with half the initial timestep cap and all
other settings frozen. Compare RMS histories before and after t=0.6,
including peak rotational speed. Check the sign and resolution scaling
of the highest-frequency longitudinal and transverse response on the
local uniform lattice using the field and pressure at peak rotation.
Account for the actual volume-weighted pressure offset. Compare with
the unshifted and P₀=1 controls. Require the existing 1e-10 instantaneous
identities, and report unstable modes and their limits. A frozen lattice
is a mechanism check, not a measurement of the vortex growth rate.

The half-step 256² run took 135.55 s / 53.07 ms per step. At t ≈ 0.6,
0.8, 1, velocity RMS is 0.0134, 0.200 and 0.377 in both runs. Halving
dt changes final velocity and field RMS by −9.75e-6 and −1.31e-6, and
peak swirl ratio by −0.000125. This rejects timestep truncation as the
main cause of the late growth.

**More shock neighbors move the failure.** The larger support at 512
keeps the first light pair at +0.606 dx, but labels 515 and 516 cross
on step 596, t = 0.03725. Minimum gap −0.120 dx, energy drift +0.00238,
entropy change +0.105. The run cost 45.43 s / 28.37 ms versus 40.49 s /
25.29 ms at 4 dx. All six MAEs pass. Reject this remedy and stop this
support path at the failed gate.

### Retaining compressive stress at the vortex peak

A uniform-lattice analysis at the analytic peak predicts incompatible
stiffness signs for axial and checkerboard modes with cubic. Wendland
C2 has positive Hessian sums for both. Test a single physical choice
for this kernel. With total pressure one, peak B²/mu = 0.04, retain a
fraction 0.04 of the pressure background to avoid positive longitudinal
stress at startup. Use χ = 1 − 0.04 = 0.96 without fitting a run.
Interpolate the density rescaling geometrically by raising it to χ.
Then replace mean dilation and mean effective pressure subtractions by
χ times their original values. Keep the same physical B rate, adiabatic
work and physical energy. The volume sum is no longer prescribed. Check
the algebra, gradients, initial stiffness, positivity, volume, flux and
both divergence estimates. This is an experimental model developed here.

Compare χ=0 (ordinary), χ=1 (fixed volume) and χ=0.96 on Wendland C2
at 64² and 128². Retain the existing gates except the constant-volume
requirement specific to χ=1. Go to 256² for a passing pair. Keep cubic
as a separate prior control. Do not tune χ after seeing the result.

**The Wendland pair misses the velocity gate.** At 128², χ=1 gives
0.143 velocity RMS and a 1.290 peak ratio. χ=0.96 gives 0.120 and 1.087.
The latter passes the peak gate but misses the velocity limit. Neither
qualifies for acceptance. Do not adjust the limit or the exponent.

### Diagnostic comparison at the observed instability scale

The instability of the cubic reference was visible only at 256². To
test the frozen-mode prediction at that scale despite the failed 128²
accuracy gate, compare the two Wendland exponents there strictly as a
diagnostic. Hold support, kernel, timestep policy, boost and all initial
data fixed. Look for growth of velocity RMS and peak speed over the
last 40% of the crossing. Report both refined validators including the
earlier failed gates. A later improvement cannot erase a failed pair.

**Frozen response.** The [static probe](examples/spmhd/vortex_lattice.py)
assesses the pressure-offset hypothesis using the linear stability method
of [Iwasaki](https://arxiv.org/abs/1509.04369) and [Dehnen & Aly,
§3](https://arxiv.org/abs/1204.2471). The Core stage agrees with the
independent Hessian sums to 6.9e-9 in dx² K. The maximum instantaneous
energy, momentum or volume residual is 1.93e-17. Cubic has opposite
axial and checkerboard Hessian signs, so a scalar shift cannot stabilize
every sampled mode at nonzero field. At 256² the largest frozen growth
rates with full volume constraint are 9.45 for cubic and 25.53 for
Wendland C2. Spheral's negative gas pressure correction in SPH.cc has
no equivalent magnetic threshold. The separate [measurements and costs](reports/spmhd/force-switch/vortex-nyquist.md)
include both polarizations and the residuals at each resolution.

For χ=0.96 the initial offset is 0.95721424. Peak longitudinal stress
changes from +0.03710 to −0.00279. All six sampled Wendland polarizations
are restoring, with minimum dx² K of 5.11e-6. A field increase of only
3.4% at fixed total pressure and offset would remove this margin. Physical
power and linear momentum residuals on the distorted state are below 3e-17.
The volume rate agrees with the predicted −2.705e-5. The magnetic flux
rate is still nonzero. Extra work is a device power per density refresh
and two scalar multiplies per stage, with no additional global reduction.

**Dynamic test — the partial constraint reduces late growth but fails
qualification.** On the same Wendland lattice at 256², the full and
partial constraints gave these volume-weighted relative errors.

| Time | Full v / B | Partial v / B | Full / partial peak speed divided by 0.2 |
| --- | --- | --- | --- |
| ≈0.6 | 0.0192 / 0.0138 | 0.0201 / 0.0155 | 1.033 / 1.011 |
| ≈0.8 | 0.225 / 0.112 | 0.0452 / 0.0362 | 1.533 / 1.030 |
| 1.0 | 0.433 / 0.272 | 0.0944 / 0.0635 | 1.834 / 1.113 |

At χ=0.96 all reported states remain positive. Physical energy and entropy
drift stay below 3e-14, absolute momentum drift below 4e-16, and mean B
drift below 7e-14. Maximum volume change is 2.13e-5. Difference and
symmetric normalized divergence RMS are 0.00241 and 0.00887, down from
0.0252 and 0.0743. Full and partial cases took 68.53 s / 52.80 ms
and 68.56 s / 53.65 ms per step, with 648 and 638 eager rebuilds.
The late growth is consistent with the frozen comparison but the modes
do not establish causality. The 128² velocity and 256² peak-speed
requirements still fail. No coefficient or tolerance change follows.

The next discriminating measurements are a full neighbor force budget
at the first shock crossing and a spectrum on the deformed vortex before
peak growth. Keep the tube and vortex as failure controls. Do not move
to a production registration, magnetic walls or turbulent flow on this
evidence.

### Mechanism checks on the failed trajectories

Reproduce the 512 conductive transverse shock and save the accepted
state immediately before the crossing, including all interacting
neighbors of both light particles. Separate pressure, magnetic pressure,
tension, monopole subtraction and viscosity. Require the sum to reproduce
the fixed-state Core stage to 1e-9 absolute and the original first event
to the same step. Distinguish the direct pair from external neighbors
and instantaneous acceleration from the preceding approach velocity.
This is a diagnosis, with no model change.

On the 256² Wendland vortex compare both exponents on the same initial
lattice. At the existing output times, project the velocity error from
the moving exact solution onto Fourier modes of the original material
labels. Separate axis and checkerboard parity from the wider high-mode
band. Verify Parseval on known inputs, and unchanged endpoint profiles
to 1e-10 from the prior two runs. Compare the components around t=0.6,
0.8 and 1. Deformation prevents interpreting a material wavenumber as
a fixed physical wavelength. A large short-scale contribution cannot
identify an eigenmode or establish a unique cause.

**Shock force balance.** The rerun (37.89 s / 23.67 ms per step,
previously 40.49 s / 25.29 ms) reproduces the endpoint profiles bitwise.
The [snapshot](reports/spmhd/force-switch/crossing512/crossing.npz)
at step 810 has gap 1.4391e-6 and relative velocity −0.023655.
Both mirrored pairs cross on step 811. The [full force audit](reports/spmhd/force-switch/crossing-force512.json)
reproduces the stored density, pressure and field exactly. The independent
neighbor sums and restaged forces agree to 3.88e-13. For the two light
particles 512 and 513, positive relative acceleration opens the gap.

| Contribution to relative acceleration along x | Value |
| --- | ---: |
| Gas pressure | +1.34534 |
| Magnetic pressure | −13.45320 |
| Tension | +0.04372 |
| Tensile correction | −0.04372 |
| Artificial viscosity | +11.88846 |
| Net | −0.21940 |

The pair itself contributes +0.54064. Neighbor 511 contributes −27.4019,
mostly magnetic pressure, countered by other light neighbors. Direct
viscous repulsion contributes only +0.00499. This diagnoses the final
instant of closure. Earlier velocities and the time-integrated work
could have different origins. Increasing the direct viscosity coefficient
on this evidence alone is unjustified.

**Vortex spectrum.** The [two repeats](reports/spmhd/force-switch/spectra-comparison.txt)
reproduce all prior endpoint profile metrics exactly. Full and partial
constraint timings are 68.35 s / 52.66 ms and 67.63 s / 52.92 ms per
step, versus 68.53 s / 52.80 ms and 68.56 s / 53.65 ms. Parseval
residuals stay below 2.2e-19. The high band contains wavelengths up to
four initial particle spacings in material coordinates.

| Time | Full high RMS / share of squared error | Partial high RMS / share |
| --- | --- | --- |
| ≈0.6 | 2.21e-4 / 4.62% | 1.45e-5 / 0.018% |
| ≈0.8 | 0.00688 / 33.2% | 0.000796 / 10.7% |
| 1.0 | 0.01525 / 45.7% | 0.00344 / 45.9% |

The endpoint shares are similar even though both short- and long-scale
absolute errors are much smaller for χ=0.96. In the full case, the two
exact axis bins together account for 0.042% of the high-band power.
The checkerboard amplitude is below 6e-9. A single coherent Nyquist
pattern does not explain the observed error. Localized and sheared
patterns remain possible. The frozen uniform-lattice result is a
screen for poor choices, not a sufficient stability criterion.

**Verification.** Focused SPMHD and continuum reference tests pass 235
in FP64 including CUDA, and 218 in CPU FP32 with 17 precision/device
skips. Warp warns about non-leaf gradient access in two direction tests.
Both derivatives agree with finite differences. The import audit,
13,658-test collection, seven case-spec checks and the shared dissipation
gradient script passed. The full repository suite was not executed.
The [local index](reports/spmhd/force-switch/README.md) covers 70 movies
and 2,850 decoded frames for this phase. It retains the failed trajectory
checks, timings, frozen source hashes and evidence checksums. The
solver remains experimental pending a convergent contact treatment and
a nonlinear formulation that meets both profile and conservation gates.

## Single published method first, 23 December 2026

The user requested one established method from initialization through
time integration and comparison to the paper before mixing methods.
Pause the local variants. Check the paper and available primary source,
identify a complete published configuration with minimal optional physics,
and document the exact benchmark and comparison criteria before running.
Record omissions or disagreements explicitly. Do not use the earlier
hybrid results as verification of a named method.

### Paper I reproduction gates, declared before trajectories

Use [Price & Monaghan 2004, Paper I](https://arxiv.org/abs/astro-ph/0310789)
§7.3 Figure 2. This is a one-dimensional, fixed-end test of the paper's
switched total-energy method. Retain its continuity and h equations, symmetric
kernel average, direct induction, short-range stress and work, approach-only
dissipation, and previous-midpoint predictor. Do not add later grad-h,
cleaning, resistivity switches, force subtraction or contact corrections.
Read the 804 dots per panel and their spacing from the vector figure. Use
the smoothed equal-mass recurrence with left spacing 0.0007. Record any
interpretations of inconsistent print or unspecified startup separately.

* Compare the six profiles at t=0.1 on 4096 uniform cell centres over
  [-0.45, 0.45] by piecewise linear interpolation. Require mean absolute
  error below 2% of each published marker range and max error below 25%
  of each range for a profile match. These are local reproduction criteria.
  Also measure corresponding-particle errors and the distance to the
  separately drawn Balsara reference. Do not tune to the plot.
* Require positive density, h, pressure and thermal energy throughout,
  no particle crossings, unchanged fixed ends, and max |Bx−0.75| < 1e-10
  in FP64. Track entropy proxy, switch extrema, energy drift and endpoint
  impulse against the continuum stress difference (0.09, −0.15, 0).
  Report the artificial stress work and numerical budget separately.
* Keep one baseline with Courant 0.8. Check half Courant at 804 and
  nominal half/double resolution at fixed Courant. Report timings with
  rendering and retain stopped runs. A converging continuum error and
  agreement with finite-resolution SPH dots are separate questions.

### Diagnose the Paper I mismatch before further model work

The published-Courant run missed five of six mean profile gates. The
half-Courant control quieted the left plateau but retained the right-edge
transverse spike. Check the discrete Nyquist mode of the published predictor,
the centred-spacing recurrence against the plotted fixed ends, and neighbour
coverage. Independently accumulate the omitted fixed-row midpoint energy and
impulse. Require the discrete budgets after these reactions and (54) to close
within 1e-10 in FP64. Repeat the resolution series at half Courant to test
the timestep explanation. No coefficient changes or added physics.

The exact centred recurrence alternates the final gaps by ±2.406%,
whereas uniform spacing is consistent with the vector figure. As a separate
initial-condition diagnosis, compare only the spacing update with the
[author's later midpoint placement](https://github.com/danieljprice/ndspmhd/blob/2795d57843ea5d7451187723c0f7e68b7084469e/src/setup_shock1DND_mhd2.f90#L152-L187).
Hold all physical profiles, left seed, mass, width, stepper and pair terms
fixed. Predict a reduction of peak |vy| by a factor of at least two in
0.42 < x < 0.46 at 804, using both existing timestep settings. No such
change is expected to cure the left Nyquist instability. Check the fine
grid at half Courant. Exclude this initialization from the reproduction
verdict because it violates (67) in the transition.

### Paper I verdict, 23 December 2026

**Unresolved.** Keep the implementation for reproduction and diagnostic
work only. The [guide](docs/mhd_scaffolding.md#reproducing-price--monaghan-i)
records the printed sign and energy conflicts, numerical interpretations,
initialization and commands. Spheral 116c71f2e has no corresponding MHD
solver. Its SPH.cc:422–439 uses a hydrodynamic pressure correction with
a fourth power. Its CheapSynchronousRK2.cc:75–108 has related stage history
but different rejection and boundary handling. Neither supplies the missing
original Figure 2 source. Price's thesis and later NDSPMHD support the
transverse energy pairing but differ in other numerical choices.

At 804 particles and the paper's C = 0.8 the six normalized errors against
the *SPH markers* were as follows. The mean and peak limits are 2% and 25%.

| Error / marker range | ρ | P | vx | vy | By | u |
|---|---:|---:|---:|---:|---:|---:|
| Mean (%) | 2.17 | 2.07 | 4.07 | 2.34 | 1.84 | 2.50 |
| Peak (%) | 17.50 | 23.69 | 24.41 | 34.76 | 11.43 | 26.06 |

The tube reached t = 0.1 with positive density, pressure and u (minima
0.11136, 0.08537, 0.68110), ordered particles (minimum gap 0.000553),
K in [0.05, 0.4363], fixed ends and unchanged Bx. Entropy proxy increased
by 0.04371. Physical energy increased by 0.006178, comprising 0.011132
artificial stress work and −0.004954 exchanged with the ends. The impulse
was (0.09218, −0.14733, 0) versus (0.09, −0.15, 0) in the continuum.
Discrete energy and impulse residuals were below 4e−16. An independent
all-pairs check and 1025 frozen geometries found no missing or asymmetric
interactions. The nominal 402, 804 and 1608 sequence had 402, 804 and
1607 rows. Normal velocity MAE against the separate 4096-cell Athena++
reference was 0.0408, 0.0423, 0.0780. Refining this setup fails.

Two controls localize different problems.

1. At a uniform spacing Δ, the alternating axial mode gives
   ω²Δ² = 3.2/ρ and damping times Δ = (32/27) Kmin cf. At fixed dt
   the history predictor on a linear mode has characteristic polynomial
   g² − (1 + 3z/2)g + z/2, with z = λ dt. The left spectral radius at the
   measured first dt is 1.04077, falling to 0.99245 at half dt.
   Max |vx| for x < −0.3 fell from 0.214 to 1.76e−12. This frozen result
   explains a source of left noise. It does not predict shock dynamics.
2. At C = 0.8 changing only the initial spacing to the author's later
   midpoint rule reduced right-side max |vy| from 0.558 to 0.000349
   but left max |vx| at 0.221. At C = 0.4 the right peak fell from
   0.539 to 0.000401. This placement violates (67) by up to 2.89%.
   With both controls all six mean profile errors lie between 0.48% and
   1.46%, but the u peak error is 26.74% near x = 0.066. That control
   cannot verify Paper I. It also shows the uniform-lattice impulse
   factor 80/81 from the uncalibrated 1D cubic gradient sum at h/Δ = 1.5.

The [local evidence index](reports/spmhd/pm04/README.md) records 19
completed short CPU fixtures and the cold-start failure, all timings,
frozen source hashes, 780 decoded frames and the separate Balsara and
Athena++ comparisons. The final 448-step baseline took 2.69–3.63 s
(6.01–8.09 ms/step including rendering). The last paired rendering check
was 6.19 before and 6.01 ms/step after the marker visibility fix.
These are instrumented example costs. No GPU or production-speed claim.

Seek the original Figure 2 particle setup, timestep history and energy
implementation or an author-confirmed correction before claiming an
exact reproduction. No evidence here justifies promoting a new default.

### Paper I cross-check with a second shock, 23 December 2026

Continue the single-paper investigation. Seek original source or errata,
test the inferred setup independently against the switch-on shock in §7.3
Figure 3, and use the second published state to discriminate between
timestep and spacing sensitivity. Keep one shared Paper I solver, the
Figure 2 thresholds and all earlier artifacts. No new model terms. Check
the actual plotted markers, endpoints and reported precision before runs.

The original [source archive](https://arxiv.org/src/astro-ph/0310789)
contains TeX and PGPLOT strokes from 20 October 2003, with no solver
or trajectory. The complete Figure 3 series has 800 markers per panel,
dense-side spacing 0.00075 and t = 0.15. Use γ = 5/3, Bx = 1, left
(ρ, P, By) = (1, 1, 1), right (0.2, 0.1, 0), both at rest, and the
same six fixed rows per end. Retain the 2% mean, 25% peak and 1e−10
discrete budget gates. The physical net impulse is (0.21, −0.15, 0).
Require the 804-particle Figure 2 saved trajectory endpoint to replay
bitwise after the shared implementation changes.

Before running, predict stronger left growth at C = 0.8 than in Figure 2
(uniform axial alternating-mode gain 1.244 vs 1.041). Repeat at C = 0.4
and check the spacing-only control at each step size. Use C = 0.2 to
separate timestep effects if growth remains. At a stable common step
compare the paper's Kmin = 0.05 with 0.1 and a frozen K = 0.5, changing
only one setting at a time. Hold β = 1 for that isolated comparison.
Test the reported fast-shock broadening with the width between 90% and
10% of the By jump in the Ryu–Jones line near x = 0.35. Measure ripple
by the standard deviation of By on the trailing plateau, x = 0.27–0.32.
Report features missing or ambiguous when there is no resolved front.
Repeat the key comparison at half and double particle count. Record any
loss of positivity or ordering with the stopped state, step and time.

The Figure 3 replay localized a switch-rate reverse-mode discrepancy in
a new derivative test. Check it against central differences and the
earlier source, require FP64 directional agreement within 1e−5 relative
and 2e−8 absolute, and preserve forward results. This is a separate
implementation check from the profile comparison.

The arXiv TeX confirms that (71) contains only normal magnetic energy,
in conflict with (35) and the sign proof. In an ignored, frozen copy,
remove only the transverse magnetic energy difference (zero replacement
because Bx is constant) to measure the literal (71) interpretation.
Compare Figures 2 and 3 at C = 0.4 with identical centred starts, and
Figure 3 at its published step. Keep the approach gate fixed as in (60).
The energy difference is quadratic in transverse field and vanishes for
the alternating displacement at fixed B. Predict no cure for the
full-step instability. Check whether both profiles improve and satisfy
all existing peak gates, positivity, entropy and budgets. Do not promote
an interpretation that loses the per-particle heating sign proof.

### Independent width prediction, before the wider-start trajectories

The original EPS tick and endpoint bounds and reconstructed particle energy
suggest a specific initialization discrepancy. Under (67) the printed
d = ΔR/2 gives right tips 0.49917789 and 0.49792710. The later author
[setup routine](https://github.com/danieljprice/ndspmhd/blob/2795d57843ea5d7451187723c0f7e68b7084469e/src/setup_shock1DND_mhd2.f90#L152-L194)
uses x/ΔR in its logistic branch, though that revision sets the smoothing
cutoff to zero and uses a different placement rule. Take only that width
as a hypothesis. With centred (67), d = ΔR predicts 0.49935225 and
0.49800088, both inside the EPS uniform-tip intervals at nominal mass.
Right-gap alternation falls from 2.406% and 2.581% to 0.021% and 0.031%.
Initial energies become 1.32096 and 1.57084, near the plotted final
energies 1.32141 and 1.57065 before accounting for (54) and reservoirs.
These estimates motivate a control. They do not identify the historical
solver or justify changing the published defaults.

For each figure compare d = ΔR against d = ΔR/2 at C = 0.4 and 0.8 with
otherwise identical solver, centred seed, mass, K, β and stopping rules.
Predict at least a tenfold reduction in peak right-plateau |vx| over the
first 20 steps, persistence of the left instability at C = 0.8, and lower
peak thermal error at C = 0.4. Keep all original gates. Check C = 0.2 and
nominal half and double counts at C = 0.4 for the width control. Record
all cases including failed controls. Keep these runs distinct from the
published-parameter comparisons.

The wider centred control at C = 0.4 passed the nominal marker limits for
both tubes. Repeat the published dissipation comparison on that width to
check whether broadening and trailing dispersion are independent of the
initialization. Replay Figure 2 at half Courant to recover the first-20-step
plateau trace absent from the older archive. Require exact endpoint parity
with that archive. Verify the original and corrected gradients by identical
forward profiles and plateaus. Only the historical defaults can qualify
as a literal Paper I reproduction.

### Two-shock verdict, 23 December 2026

**Keep the implementation and the two diagnostic examples. Historical
reproduction remains unresolved.** The same Price & Monaghan I operator
and history stepper now cover Figures 2 and 3. No subsequent formulation
or additional dissipation term enters these tests. The [usage guide](docs/mhd_scaffolding.md#reproducing-price--monaghan-i)
gives commands, source links, and equation choices. The default validator
requires the published parameters. Controls require an explicit diagnostic
flag. The [local evidence index](reports/spmhd/pm04-switchon/README.md)
links all 33 serial FP64 CPU runs, including four stopped states, decoded
movies, timings, source manifests and the separate validation reports.

**Discriminating the two effects.** The table gives the worst spatial
mean and peak errors across six fields as percentages of their respective
marker ranges. Each pair must be below 2% and 25%. ΔR is the initial
nominal right spacing. All rows use (67) and switched Kmin = 0.05.

| d | Courant | Figure 2 mean / peak (%) | Figure 3 mean / peak (%) |
|---|---:|---:|---:|
| ΔR/2 | 0.8 | 4.074 / 34.763 | crossing at step 165, t = 0.039459 |
| ΔR/2 | 0.4 | 2.317 / 33.536 | 1.479 / 29.751 |
| ΔR | 0.8 | 2.829 / 30.618 | crossing at step 171, t = 0.040424 |
| ΔR | 0.4 | 0.452 / 10.319 | 0.569 / 11.124 |
| ΔR | 0.2 | 0.450 / 10.324 | 0.567 / 11.086 |

* With the printed width and C = 0.8, Figure 3 first crosses near
  x = −0.257 with a gap of −4.13e−5 despite positive pressure. At C = 0.4
  it completes, with peak vx and u errors of 26.81% and 29.75% near
  the slow shock. At C = 0.2 the u peak remains 29.73%. Midpoint
  placement at C = 0.8 completes with a 302% u peak, and at 0.4 gives
  27.65%. Reject placement alone as an explanation.
* The alternating axial gain on the left at C = 0.8 is 1.04077 and
  1.24371 respectively, falling to 0.99245 and 0.99840 at C = 0.4.
  A scan across wavenumbers predicts larger peak gains of 1.12104 and
  1.24861 at C = 0.8. Fitting log max |vx| on the left during early
  growth from 1e−10 to 1e−3 gives factors of 1.113 and 1.239 per step.
  The direction-dependent dissipation projection gives onset near
  C = 0.510 and 0.419. Pure transverse modes can avoid the gate, and
  Figure 2 has a growing right spatial branch. These are local
  diagnostics, not universal timestep bounds.
* At C = 0.4, widening only (66) reduced peak right |vx| in the first
  20 steps from 0.066737 to 0.000597 and from 0.080915 to 0.000982.
  Smoothing changes the initial energies, even though the far states,
  particle masses, centred placement rule and endpoints in time agree.
* Removing the transverse energy exchange to read (71) literally still
  produced a Figure 3 crossing at step 164. At C = 0.4 the u peaks were
  206.25% and 30.10%. Reject this change and retain the pairing in
  (35) and (40). The printed sign discrepancy remains documented.

**Resolution and budgets.** At d = ΔR and C = 0.4 each tube passes all
34 checks, including the six decreasing errors against its separate
solid-line solution at nominal half, full and double counts. Figure 2
has 1607 particles at nominal 1608. Normal velocity MAE falls from
0.05137 through 0.02604 to 0.01422 in Figure 2 and from 0.02448 through
0.01538 to 0.01117 in Figure 3. All six Figure 2 errors also decrease
against the independent 4096-cell Athena++ reference, with vx MAE
0.05103, 0.02582 and 0.01390. A decreasing error over this range does
not establish an asymptotic rate at discontinuities.

At nominal count the minimum pressures are 0.08259 and 0.09823.
Density, thermal energy and gaps stay positive, fixed ends and Bx are
unchanged and the entropy proxies rise by 0.011204 and 0.007730.
Physical energies rise by 0.000618 and 0.000566 including tensile work
and end exchange. The energy and impulse residuals are below 1e−15.
The impulses are (0.088876, −0.148162) and (0.207407, −0.148148),
consistent with the known cubic-lattice traction bias.

**Switch comparison.** The Figure 3 markers give a 90–10% By width
of 0.02823 and a trailing standard deviation of 0.00498. Holding β = 1
and C = 0.4 isolates the coefficient effects reported in §7.3.

| K | Printed d, width / standard deviation | Wider d, width / standard deviation |
|---|---:|---:|
| Switched, floor 0.05 | 0.02768 / 0.00728 | 0.02761 / 0.00869 |
| Switched, floor 0.1 | 0.03341 / 0.00208 | 0.03394 / 0.00253 |
| Constant 0.5 | 0.07794 / 0.01400 | 0.07887 / 0.01549 |

The higher floor quiets the wake at a cost in width. Constant K broadens
the shock by nearly three times at nominal resolution. Both orderings
persist at 400 and 1600 with printed d. A broad transition enters the
trailing window, especially at 400, so this statistic also measures
smearing. Keep the published floor. Spheral 116c71f2e has related
compression and decay in MorrisMonaghanReducingViscosity.cc with a
different decay law and no corresponding MHD benchmark.

**Limits on inference.** The original EPS strokes constrain plausible
starts independently of profile scoring. Assuming affine axes, nearest
integer rounding and nominal mass, fit 11 ticks, 150 quiet left markers
and six fixed right markers in each column. The worst residuals in
plotter units at printed d are 0.701 and 0.523 compared with a half-unit
rounding interval. The wider starts give 0.492 and 0.483. Reconstructed
energy intervals using plotted ρ, u, velocity and field are
[1.319788, 1.322905] and [1.569862, 1.571422]. The wider final energies
1.321574 and 1.571403 fit both. Some plotted pressure values disagree
with the equation of state even allowing for rounding. Wider midpoint
placement also fits the tips. These conditional bounds cannot recover
the original initializer, step history or treatment of (71). The
[arXiv source](https://arxiv.org/src/astro-ph/0310789) contains neither
the numerical code nor particle dumps. An original input deck, source
revision or author clarification would discriminate between hypotheses.

**Implementation and cost.** Warp reverse replay lost the compression
gate and the winning signal in the dynamic neighbour loop. Isolating
the completed sums and evaluating each winning pair again within the
same launch restored the switch and Courant gradients against centred
differences. The four-particle directional discrepancy was below 4e−10.
Both Figure 2 archived endpoints replay bitwise. The corrected code
preserves the repeated profiles, stopped state and plateau histories
byte for byte. No additional host read or kernel launch was introduced.
The measured Figure 2 and 3 repeats changed from 5.836 to 5.911 and
3.502 to 3.648 ms/step, respectively. These single CPU pairs show
1.3% and 4.2% increases with rendering included. They do not separate
kernel cost from timing noise. The two wider C = 0.4 examples took
3.433 s for 854 steps (4.019 ms/step) and 4.193 s for 1181 steps
(3.550 ms/step). No GPU performance claim or production change.

### Reproducible reference options, 24 December 2026

The closest runnable follow-up to Paper I is Daniel Price's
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

Recommendation only. Preserve the existing Paper I work and hold off on
new implementation or model selection until a reference is chosen.

### NDSPMHD matched benchmark, 25 December 2026

The user authorized the pinned NDSPMHD plan and requested a matched
comparison. Start with unmodified v2.1 and its supplied 1D mshk1 inputs.
Preserve source, build, dumps, actual step times and a separate diagnostic
build for full-precision state and rates. Require identical release and
instrumented physical dump data. Independently initialize warpSPH and
advance from its own rates and timesteps. Do not import the Fortran
solution into the new solver. Compare state and derivatives at startup,
early steps, all output times, and the published t = 0.1 endpoint.
Report raw maxima, spatial MAE, normalized peak and mean errors, actual
counts, clocks, dissipation, positivity, budgets and cost. The primary
gate is below 1% spatial mean and 5% peak per non-constant field relative
to its reference range at the endpoint. Target 1e−7 relative to a unit
or field scale for initial states and rates and the first step. Check
the independent Athena++ profile to separate code parity from physics
error. Preserve failures. No changes to Paper I or registered schemes.

The first paired trajectory passed the final profiles but missed the
startup viscosity derivative. The second passed all original checks after
fixing an implicit float32 conversion in interpolation. Before sensitivity
runs, freeze the solver and check the same comparison with only C halved
(0.15) or only psep halved or doubled (0.0003525 or 0.00141). Scale the
extended domain and particle mass with spacing exactly as the release
does. Require the same output step indices per pair. For regression also
measure maximum trajectory errors, using 1e−7 of max(1, reference peak)
per state and rate and absolute 1e−10 for clocks. Record even a missed
strict check separately from the original profile gates. Evaluate spatial
errors against the same independent grid under refinement.

### NDSPMHD matched benchmark verdict, 25 December 2026

**Keep as a reference benchmark.** Code c7d59ad9 and comparison tools
745bab78 reproduce the selected release on CPU in FP64. They do not
resolve the historical 2004 configuration. The [usage guide](docs/mhd_scaffolding.md#matching-ndspmhd-v21-on-briowu)
records equations, release-specific choices, ownership and commands.
The [local evidence](reports/spmhd/nd21/README.md) links the original
inputs, full dumps, per-step rates, hashes, timings, failed trial, movies
and an independent Athena++ comparison. The [portable subset](reports/spmhd/nd21/comparison.zip)
contains eleven snapshots from each solver for each case.

Both codes use their own initializers, neighbor searches, density solves,
derivatives and timesteps. The Fortran release and diagnostic build gave
byte-identical binary dumps at all 44 outputs. Repeating the four warpSPH
runs from the committed source reproduced their previous full traces byte
for byte. The cross-code comparison uses numerical tolerances. Each pair
passed 19 checks, including every physical state and retained rate, step
clocks and endpoint profiles. The table reports the worst field at t = 0.1
as a fraction of its NDSPMHD range. Wall time per step excludes rendering
in both columns. Fortran includes initialization, logging and binary output.
The warpSPH number covers the stepper alone.

| Control | N | Steps | Mean / range | Peak / range | Fortran ms | warpSPH ms |
|---|---:|---:|---:|---:|---:|---:|
| Double spacing | 405 | 393 | 6.77e−14 | 9.13e−13 | 0.174 | 3.328 |
| Supplied mshk1 | 804 | 758 | 9.92e−14 | 1.49e−12 | 0.269 | 4.193 |
| Half spacing | 1602 | 1477 | 3.66e−13 | 4.53e−12 | 0.490 | 6.097 |
| Half Courant | 804 | 1509 | 1.18e−13 | 3.33e−12 | 0.256 | 4.239 |

The nominal tube had 715 dense and 89 light particles plus four reflected
ghosts. The full state and rate discrepancy at startup was 4.21e−16 on
the declared scale and 2.84e−14 on the first nonzero step. The 758
iterations include the release's zero-duration bootstrap. Across all
steps the largest absolute x and By discrepancies were 6.94e−15 and
1.86e−12, and the maximum time difference was 8.74e−16. Peak acceleration
error was 1.02e−8 in absolute units, or 3.15e−12 on the reference scale.
The largest scaled discrepancy across all four histories was 3.64e−11.
The first implementation's 1.87e−7 viscosity-rate error at step 2 failed
the startup gate even though its final profiles passed. Explicit FP64
interpolation fixed the bin origin. A focused test reproduces the
ambient float32 condition.

**Physical accuracy.** Both solvers show the same finite-resolution
shock smearing and thermal overshoot. Against the 4096-cell Athena++
HLLD solution at t = 0.1 the spatial mean absolute errors decrease in
all six fields as spacing falls. Halving Courant alone has little effect.

| Particles | ρ | P | vx | vy | By | u |
|---|---:|---:|---:|---:|---:|---:|
| 405 | .01147 | .01696 | .04047 | .04811 | .02591 | .06263 |
| 804 | .00721 | .01084 | .02400 | .03104 | .01551 | .04326 |
| 1602 | .00482 | .00785 | .01510 | .02146 | .00992 | .03132 |

Energy drift falls from +0.233% to +0.120% to +0.061%. Nominal
minimum gap, density, pressure and thermal energy are 0.000633, 0.11667,
0.08751 and 0.64060. The mass-weighted log entropy proxy rises by
0.01942. Maximum Bx drift is below 1e−13. Momentum changes by
(0.090042, −0.149736), close to the expected (0.09, −0.15) from the
end tractions. The release logs nonzero mean force and a denormal flag.
Required states and rates stayed finite. A two-particle check accounts
for kinetic work of the release's global stress offset. That work and
the boundary fluxes prevent inferring conservation from solver parity.
The Spheral 116c71f2e check remains limited to the viscosity-switch
structure because its source has no matching magnetic solver.

**Cost and limits.** The nominal executable took 0.204 s. The warpSPH
stepper took 3.178 s, about 16 times slower. Including monitoring and
VisPy rendering the loop took 6.569 s (8.667 ms/step) against the prior
6.717 s (8.862 ms/step). The Python and Torch reference uses Core
neighbor search and release-specific kernel tables. It is CPU-only.
No registered solver, CUDA step, production default or Paper I operator
changed. The following comparison extends this verification to the
Ryu–Jones seven-wave case. Multidimensional divergence control remains open.

### NDSPMHD inflow shock benchmarks, 25 December 2026

Continue the user-directed scheme and case matching in this worktree.
Keep the v2.1 executable and independent initialization. Add the supplied
mshk3 seven-wave Ryu–Jones tube, then mshk7 cubic Tóth strong shock.
These test out-of-plane terms, switched resistivity, incoming fixed
particles and the B/ρ option. Use original decks first, with no import
of numerical states into the solver. Compare the actual initial states,
predictor derivatives, zero-duration bootstrap and every physical step.
Require original and traced Fortran dumps to agree byte for byte. Keep
the Brio–Wu thresholds of 1e−7 per state and rate scaled by max(1, peak),
1e−10 absolute clocks and identical output step indices. Score endpoint
profiles at 4096 points inside [−0.45, 0.45] with 1% mean and 5% peak
limits per nonconstant field. Also report finite states, minimum gaps,
physical pressure, end exchange, energy, entropy and timings. Test
sensitivity with half Courant and changed spacing, confirm Brio–Wu
regression and use independent MHD grid data where available. Preserve
failed trials in ignored reports. No production or default change.

### Single-variable Tóth control

The supplied test3 README proposes changing only imhd from 1 to 11
and predicts a less accurate transverse field jump with direct B.
Compare both formulations with their own pristine executable, then
compare By against the same 4096-cell HLLD solution over the interior
and post-shock plateaus (−0.20 to −0.08 and 0.08 to 0.20) at t = 0.08.
Use smaller interior By MAE and smaller absolute plateau bias as the
directional test. Repeat at altered spacing and Courant factor. Track
Bx departures separately. The original B/ρ run already spans 1.40648
to 1.42046 for nominal Bx = 1.410474. Apply the full trajectory gate
to both native and physical B for that branch, reserve the constant-Bx
gate for direct evolution. No choice is promoted by port parity alone.

Check whether the exact-solution tables referenced by the supplied
SPLASH settings are applicable to these same decks. Keep table provenance,
units and initial-state or time mismatches visible alongside HLLD errors.

### Ryu–Jones magnetic force control

The released test2 README also proposes changing just imagforce from 2
to 5 while keeping direct B. Check the Morris difference force against
the paper and released RHS before comparing nominal, halved Courant and
changed spacing pairs with the same gates as above. Report momentum
residuals and transverse wave errors against the same independent data.
Prefer a force only if it reduces the transverse field and velocity
errors without increasing momentum residuals or losing positivity.

The independent grid places the seventh Ryu–Jones wave near x = 0.453,
just beyond the declared score interval. Retain the original gate and add
a second 4096-point score on [−0.49, 0.49] with the same limits and plots
covering all waves. In Tóth the predefined right window contains a slow
shock at x ≈ 0.113. Retain it as a mixed-region diagnostic, and also
compare the flat post-shock regions [−0.30,−0.18] and [0.18,0.30].

### Independent Riemann check

The historical SPLASH overlay rounds states and replaces the left slow
rarefaction by a jump. Compare both cases with the pinned modern SPLASH
Riemann solver run on the exact .shk and gamma tokens. Require maximum
scaled ideal jump and integrated balance errors below 1e−8 before using
the modern solution. Retain the historical data as an overlay only.
Check the Tóth fast shocks independently using mass-derived speed and
induction and stress residuals on the flat intervals identified above.

### Inflow verdict, 25 December 2026

**Keep the two release implementations as verification fixtures.** All
16 inflow pairs passed 396 checks over 50,744 loop iterations. The
[comparison report](reports/spmhd/nd21-inflow/README.md) records individual
settings, video, timing, conservation and physical errors. All 304 pristine
binary dumps matched the traced executable byte for byte. The largest
scaled difference in any accepted state or rate was 4.68e−11 and the
largest absolute clock difference was 1.53e−14. All step indices agreed.
All runs maintained positive density, pressure, thermal energy and particle
ordering. The original executable signalled IEEE_DENORMAL at termination.
All measured quantities were finite. The earlier Brio–Wu trace repeated
byte for byte. Local Spheral 116c71f2e has no matching magnetic solver.

The [independent comparisons](reports/spmhd/nd21-inflow/physical.json)
use [Ryu & Jones, Figs. 2a and 1a](https://arxiv.org/pdf/astro-ph/9404074#page=24)
with the actual deck constants. Pinned modern SPLASH solutions satisfied
all jump, entropy, fan and integrated conservation checks. The largest
scaled jump residual was 2.21e−12 and the largest integral residual
4.89e−11. Athena++ HLLD provides a separate 4096-cell solution. The
historical plotting tables are retained for comparison only.

| Released case | N | Steps | Peak / range vs Fortran | By MAE vs Riemann, coarse → nominal → fine | Work-adjusted ΔE/E at nominal |
|---|---:|---:|---:|---|---:|
| Ryu–Jones | 821 | 1064 | 2.11e−12 | 0.00894 → 0.00502 → 0.00291 | +0.0109% |
| Tóth | 532 | 3548 | 1.25e−11 | 0.10274 → 0.05987 → 0.03682 | +0.00978% |

**Morris force.** Reject promotion. Substituting the difference force
of [Price & Monaghan III, §4.2](https://academic.oup.com/mnras/article/364/2/384/1032730)
reduces both magnetic errors at all four settings. Nominal By MAE falls
from 0.005018 to 0.004393 while vz MAE rises from 0.003698 to 0.003720
and transverse impulse error rises from 2.24e−5 to 2.00e−4. The
difference force retains its sign on pair reversal, so transverse
momentum is a material limitation.

**Tóth induction.** Keep direct B as an opt-in control. The supplied
README's qualitative expectation of worse direct-field jumps did not
hold on the outer flat plateaus. Nominal direct B reduced By MAE from
0.05987 to 0.05894. Left and right absolute induction flux residuals
fell from 0.0573% and 0.241% to 0.0348% and 0.140%. The direction held
at all four settings but weakened at half Courant. The nominal maximum
physical Bx departure was 0.00999 with B/ρ and 1.26e−13 with direct B.
The original right window includes the slow shock and gives a worse
signed bias magnitude with direct B, 0.08387 versus 0.07968 against
HLLD. The original two-window criterion therefore fails. Pressure and
density errors also increase slightly. This leaves no basis to change
the released default.

**Scope and cost.** With live plotting, the nominal warpSPH loops took
9.934 s (9.336 ms/step) and 20.059 s (5.654 ms/step) respectively.
Stepper-only costs were 5.135 and 4.621 ms/step versus original Fortran
process timings of 0.230 and 0.149 ms/step excluding rendering. The
Brio–Wu stepper took 4.352 ms/step versus 4.193 in the preceding
comparison, inside the earlier trial spread. These examples change
no production solver or GPU step. The next independent qualification
target is a multidimensional case with a measured divergence budget.

### Multidimensional qualification, 25 December 2026

The user wants the complete MHD effort kept on the experimental worktree
until one working configuration and well-supported options serve a broad
case set. Keep the implementation and evidence here for a later merge.
Use the same pinned v2.1 release. Start with test4 mstable, the 2.5D
circularly polarised Alfvén wave, comparing against both the release
and its analytic solution. Then use test6 morstang for interacting shocks.
Preserve the original decks and distinguish reduced-cost controls explicitly.
Use one shared solver with case settings for the evolved variable, magnetic
force, divergence cleaning, kernel, viscosity and resistivity as supported.
Do not change a combination of options and attribute the effect to one.

Require original and diagnostic Fortran dumps identical, independently
sampled initial states, finite positive gas, matching particle identities
modulo periodic wraps, and record clock and derivative agreement. Target
1e−7 scaled peak in initial states and rates, 1e−10 absolute clock and
1e−7 scaled accepted-state differences for smooth evolutions. Measure
wave amplitude, phase and vector error against the exact solution after
one and five periods. Target <5% relative transverse field error after
one period at the supplied spacing. Score shock structure, conservation,
entropy, cost and h |div B| / |B| mean and maxima in nonlinear runs,
distinguishing pointwise and aggregate evidence. Check timestep and
spacing sensitivity. Test a single divergence-control change against
the matching release control before recommending a default.

The selected leapfrog in v2.1 advances ψ but never applies gradψ to B.
Compare a release idivbzero=2 control to off at 32² through t=0.5, with
all physical fields checked separately from ψ. After testing the original,
use a distinctly labelled local constrained-cleaning option following
Tricco, Price & Bate (2016) with σ=0.3, direct B, unchanged force,
dissipation and timestep rules. Check conjugate energy exchange and
damping, then require smaller time-averaged mean divergence and endpoint
mean divergence at two spacings and half Courant. Track tails, ideal and
cleaning energy, momentum, entropy, positivity, timing and changes to
density and magnetic structure. Do not promote solely for reducing the mean.

The unmodified test4 run has 8.15% relative transverse RMS error after
one period. Preserve the failed 5% gate. Test a finer 64 × 128 spacing
for one period, a coarser 16 × 32 wave and a half-Courant calculation
at 32 × 64 to distinguish phase dispersion from time error.

For the nonlinear test include the unmodified morstang 128² t=1
release trajectory and compare the independently evolved candidate.
Check divergence control against 16², 32² and 64² to t=0.5 and the
32² half-Courant control. Use a separately built 128² Athena++ HLLD
solution at t=0.5 to assess the changes to physical structure. The
reference and its staggered field have discretization errors of their
own. Score the same particle positions for the grid comparison and
use a fixed coarse grid for spatially averaged quantities.

### Late-time particle separation at 128²

The unmodified morstang pair reached 910 steps but failed the original
state, rate and clock gates. Preserve that failure. Localize its onset,
replay isolated one-step updates at reference states including late times
and compare the size of the separation with an independent sensitivity
control. Change the Fortran initial conditions only by a documented
binary64 spacing perturbation. Keep the original formula, ordering,
compiler, parameters, clock and output schedule. Use the same field
and particle metrics plus the same coarse-grid structure comparison.
Roundoff sensitivity cannot by itself qualify a failed pointwise gate.

### Multidimensional verdict, 25 December 2026

**Keep the two reference decks and controls.** One periodic CPU FP64
integrator handles two spatial dimensions with three velocity and field
components. The wave evolves B/ρ and the vortex evolves B. The scheme,
state, sampler, density iteration, pair rates, timestep and example
diagnostics retain their separate owners. No registry or default change.
The [report](reports/spmhd/nd21-2d/README.md) records every cost,
comparison, failed attempt, movie and verification receipt.

Across the eleven pairs the original and instrumented Fortran builds
produced 491 byte-identical public dumps. Ten paired trajectories passed startup,
state, rates and clock checks. Their largest scaled field or rate error
was 8.59e−11. All runs kept positive density, thermal energy and pressure.
The 128² release vortex completed 910 steps in both implementations.
The CPU loop took 237.69 s (261.20 ms/step), with 254.25 ms/step in the
solver. The original Fortran process took 17.64 s (19.38 ms/step), excluding
movie rendering. There is a substantial performance gap.

**Wave accuracy remains open.** Relative transverse field RMS at one
period was 33.64%, 8.15% and 1.76% on 16 × 32, 32 × 64 and 64 × 128.
Half Courant on the supplied lattice gave 8.97%. At five periods its
nominal error was 40.27%, amplitude 0.9834, phase −0.4078 rad. Refining
the lattice helps. Reducing the timestep alone does not meet the target.

**Vortex trajectory fails.** Scaled rate and state errors first crossed
1e−7 at steps 367 and 407 with unchanged support graphs and nearest
particle identities. The inactive force limit first exceeded 1e−10 at
step 557. Accepted times crossed that threshold at 561. At t=1 the peak
density gap was 0.01269 and the mean 0.0001081. A separate Fortran run
moving both horizontal velocities one binary64 increment away from zero
gave 0.01054 and 0.0001030. The mean density gaps on the 8 × 8 maps were
6.08e−6 and 6.02e−6. This supports amplification of small perturbations.
It does not identify a unique cause or rescind the failed comparison.

**Local update passes.** Replaying every one of the 910 transitions
from its saved Fortran state and retained rates gave peak scaled state
error 1.32e−14, scaled derivative error 1.09e−12 and absolute clock
error 3.10e−15 including the separate startup check. The full replay
took 229.35 s (251.76 ms/fixture). These checks test the discrete step.
They do not demonstrate free-running pointwise agreement at late times.

**Retain active cleaning as an option.** The native ψ switch had no
effect on the physical output at 32². Its first reproduction missed a
partial density reset. The corrected version matches, and both results
are retained. The separately enabled Tricco, Price & Bate (2016) pair
reduced time and endpoint mean divergence at all four settings. At 64²
and t=0.5 the endpoint mean fell from 0.02487 to 0.01573, the 99th
percentile from 0.2367 to 0.1415 and energy drift rose from +0.269%
to +0.404%. Peak normalized divergence rose from 2.49 to 9.06 near a
weak field. The field-weighted symmetric divergence RMS barely changed.
Against 128² Athena++ at t=0.5 the baseline density MAE decreased from
0.03874 at 16² to 0.01110 at 128². Cleaning changes the six field
errors in both directions. This comparison cannot justify a default.

**Next.** Hold the integrator fixed and separate wave phase dispersion
from neighbor count and kernel choice. Before selecting a common
configuration, test cleaning in a controlled advected divergence pulse
and check its energy budget and shock tradeoffs on the same vortex
matrix. Full three-dimensional sampling, rates and tests remain open.
