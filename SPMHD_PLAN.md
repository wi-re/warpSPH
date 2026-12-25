# Smoothed particle magnetohydrodynamics

## Current decision, 25 December 2026

Keep the work experimental on `codex/spmhd`. The user requested a separate
worktree on 22 December, a literature survey first and Sol subagents for
implementation and derivation. Experimental work can continue between
reviews. The 23 December decision was to reproduce a complete established
method before combining choices. On 25 December the user selected the
NDSPMHD executable comparison, requested continued multidimensional
verification and reserved any merge for a broadly tested configuration.

The user rejected the CPU implementations and required a rewrite using
the repository's state, scheme and solver split with Warp GPU acceleration.
Revision `6286c656` removes the previous solver paths. It retains the
independent reference readers, original input decks, continuum checks
and validation criteria. The [implementation guide](docs/mhd_scaffolding.md)
maps each equation and driver to its owner. The public solver roster and
defaults are unchanged.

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

The [new report](reports/spmhd/shared/README.md) and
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

Keep the shared architecture experimental. Reduce graph work through the
shared state lifecycle and measure again. For the trajectory failure,
compare pair membership and reduction order before step 418, preserving
the independent reference and tolerances. No 3D, restart or production
qualification is claimed.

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
