# Smoothed particle magnetohydrodynamics

On 22 December 2026 the user requested a separate investigation, literature survey first, followed by schemes, validation and useful examples. Branch `codex/spmhd` starts from dev fast-forwarded to the committed frontend at 745cef1c.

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
