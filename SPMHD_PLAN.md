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
