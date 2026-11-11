# Controlled wall metrics for FP32 qualification

11 November 2026. User clarification: free-surface flows amplify tiny perturbations, so use hydrostatic balance and moving-obstacle metrics to assess precision changes. The earlier 12.93% particlewise terminal velocity separation in the dam break is retained as a stress-test diagnostic; it is not an accuracy rejection criterion. Independent local primal/VJP/JVP controls remain required.

The first controlled runs show close physical-metric agreement between the [FP32 continuity closure](native_fp32_continuity_2026_11_11.md), its previous mixed-precision implementation and matched FP64. This supports keeping that bounded closure change. It does not qualify the whole pipeline as FP32: geometry, contact and other closures still contain FP64.

Research: `warpSPHDevelopment/core/research/native-backend/experiments/native_controlled_walls_20261111`. Evidence: `warpSPHDevelopment/core/experiments/native-controlled-walls/2026-11-11-r1`. Sources: frontend `85b0e6a8`, boundaries `66b59b5`, Core `02dfc28`, integrators `33df9b9`, with the viewer source separately pinned. Exact previous `wallContinuity` is frozen from frontend `7f77c741`; all other implementation/library inputs are shared. No physical model or maintained operator code changed in this experiment.

## Controls and reference quantities

Native fluid/search/frontend and fixed polygon walls throughout; iso-thermal EOS `p = c0^2 (rho-rho0)`, rho0=1, c0=32, nx=32, dx=1/32, H=4dx, free-slip walls, alpha=.01 and Fourtakas delta=.1. Two fresh symplectic RHS stages per completed step, dt=.00025, 1,000 steps to .25 s. Both all-FP64 controls also run at half dt for 2,000 steps over the same physical horizon. This is a temporal check at one spatial resolution, not a spatial convergence study.

All three treatments consume exactly the same rounded FP32 fluid positions, density, mass, support, velocity and initial body pose/rates. FP64 promotes those values without resampling. Geometry uses binary-exact tank bounds and square half-size; initial angle/rates are also binary-exact. Input equality and source hashes are checked. Independent preparation/reference calculations and post-step diagnostics use FP64; this is separate from the production FP32 execution target.

**Hydrostatic tank:** unit square [-.5,.5]^2, fluid in its lower half, 512 particles. Gravity is the common rounded value 9.8100004196167. For the actual isothermal EOS, `dp/dy=-rho g` gives `rho(y)=rho0 exp(g(eta-y)/c0^2)` and `p(y)=rho0 c0^2 expm1(g(eta-y)/c0^2)`, eta=0. These follow directly from the maintained EOS in `modules/eos/weaklyCompressible.py`; the incompressible linear profile is not substituted. Initial mass is rho(y) dx^2, preserving sampled cell volume. Shifting is off, matching the still-column control's purpose; free-surface detection remains on. No equilibration, mass calibration, background pressure, smoothing or extra stabilization is introduced.

Measure residual speed/kinetic energy, pressure error relative to that profile at current positions, density error, pressure slope, wall support force divided by fluid weight, mass and penetration. Pressure fitting excludes two spacings next to bottom, sides and initial free surface; masks are recorded by the frozen script. Pressure-error RMS is normalized by rho0 g H_column=4.9050002098.

**Moving square:** closed unit-square tank, initially stationary uniform liquid outside a .25-side square, 960 particles. No gravity or free surface. The prescribed square translates at U=1/16 and rotates at omega=1/4, starting at angle 1/16; all rates/poses advance through production body integration. Shifting is off in every treatment. Measure density variation, kinetic energy, fluid momentum, pressure/viscous force and torque, body pose error, gaps and near-wall relative normal velocity. There is no analytical transient flow/load solution asserted here. The near-wall metric samples particle centres within one dx of the square, so it is not a zero-at-the-surface boundary-condition residual.

## Physical metrics

Terminal values at .25 s:

| Metric | Previous mixed closure / FP32 state | FP32 continuity | Matched FP64 |
|---|---:|---:|---:|
| Tank RMS residual speed [m/s] | .004304415 | .004304407 | .004304262 |
| Tank normalized pressure RMS error [%] | .311612 | .311580 | .313211 |
| Tank pressure-slope ratio | 1.001101 | 1.001075 | 1.001748 |
| Tank wall-support / fluid-weight ratio | 1.001979 | 1.001988 | 1.002306 |
| Moving-square RMS speed [m/s] | .026672310 | .026671393 | .026673018 |
| Moving-square RMS density deviation [% rho0] | .04455045 | .04454990 | .04455224 |
| Moving-square near-wall relative normal RMS [m/s] | .02171705 | .02171733 | .02171736 |
| Moving-square terminal Fx, fluid on body | -.1020384 | -.1020797 | -.1020866 |

In the second half of the tank run, wall support averaged 1.0000406/1.0000402/1.0000518 times fluid weight respectively. The FP32-closure versus previous-closure RMS difference in the residual-speed time series is `1.18e-8` m/s. Against FP64 it is `2.85e-7` m/s; these are small relative to the common ~.0049 m/s residual. Pressure-error time-series differences are `9.64e-7` between closures and `2.30e-5` against FP64, in normalized units. FP32 pressure/slope differences exceed the very small temporal differences in this quiet tank; do not claim all precision effects are below timestep error.

For the moving case, second-half RMS differences from the matched FP64 run are:

| Quantity | FP32 versus FP64 | FP64 dt versus half dt |
|---|---:|---:|
| RMS-speed time series [m/s] | 9.11e-7 | 1.52e-4 |
| Density-RMS time series [rho0 units] | 3.94e-8 | 4.92e-6 |
| Near-wall normal-RMS time series [m/s] | 8.06e-7 | 2.78e-4 |
| Fx [force per depth] | 4.08e-5 | 2.10e-3 |
| Fy [force per depth] | 3.26e-5 | 4.38e-3 |
| Torque [moment per depth] | 1.20e-6 | 1.64e-4 |

Force and torque are assessed separately in their own units. The two FP32 closure versions have the same prescribed-pose errors: terminal translation error `1.45e-7` m and angle error `2.92e-6` rad. These accumulated FP32 integration effects are measurable; they are not a reason to silently promote every body operation to FP64.

All eight runs finish with unchanged density/speed/finite guards. Mass is exactly constant in the recorded diagnostic. Minimum sampled tank gap stays positive; moving-square minimum gaps stay above .00636. No sampled penetration occurs. These coarse, short controls give useful physical baselines; they do not certify spatial convergence, every geometry/closure, steady drag, energy conservation or long-horizon AD. Contact velocity impulse is still excluded from booked pressure/viscous loads.

![Controlled physical metrics](../../warpSPHDevelopment/core/experiments/native-controlled-walls/2026-11-11-r1/controlled-metrics.png)

## Cost and run integrity

Separate five eight-step windows at common initial/final snapshots exclude rendering, viewer, diagnostics and AD. Each process warms first; windows restore identical fluid and body inputs/time, then rebuild ordinary CSR and renew it normally. All samples/quartiles remain in `analysis.json`. CPU analysis/plotting occurs after the timing campaign. Shared desktop use and blocked order limit small-effect claims.

Median ms/step at the common final input:

| Case | Previous mixed closure / FP32 | FP32 continuity | FP64 |
|---|---:|---:|---:|
| Hydrostatic tank | 11.56 | 11.36 | 13.59 |
| Moving square | 12.33 | 12.05 | 16.67 |

The modest closure differences do not establish a general speedup. These physical fixtures have different particle counts/physics from the dam break, so their absolute costs are not a direct replacement for the earlier square-obstacle benchmark.

Behavior active-solver time / observer-inclusive wall time, seconds:

| Case | Previous FP32 | Current FP32 | FP64 | FP64 half dt |
|---|---:|---:|---:|---:|
| Tank | 12.13 / 13.21 | 12.02 / 13.10 | 13.74 / 14.82 | 27.45 / 28.64 |
| Moving square | 12.83 / 13.97 | 12.69 / 13.82 | 17.04 / 18.23 | 33.92 / 35.19 |

The corresponding active ms/step are numerically the first three solver-second entries (1,000 steps); half-dt values are 13.73 and 16.96 ms/step (2,000 steps). Compilation/warm-up precede behavior timing. No new C++ build or full-build improvement is claimed.

Every trajectory has streaming progress, active-solver watchdogs, VisPy video and viewer registration. All eight videos decode 101 frames; the primary FP32 final images and the comparison figure were visually checked. Registration IDs/endpoints, exact settings, source snapshots, raw fields/traces, temporal controls and SHA receipts are external. No prior frozen oracle/run is overwritten. The first analysis's mixed force/torque RMS was superseded by the separate-component metrics above; its script/log remain for audit.

The maintained operator and AD code is unchanged from `85b0e6a8`, whose 30 focused CUDA checks and installed no-Warp gates remain the local primal/VJP/JVP/lifecycle evidence. This experiment adds physical controls rather than rerunning or widening those derivative claims. Launch freedom, import freedom and installation without Warp remain separate qualifications.

## Continuing FP32 work

Use these balance, density, motion and load time series as the primary controlled trajectory comparisons for subsequent precision changes. Retain the dam break for behavior/stress/performance, without requiring particlewise endpoint coincidence after changing arithmetic. Scheduling-only changes can still use byte-identical trajectories as a strong regression check.

Continue operator by operator toward no FP64 operations in FP32 production execution, with only isolated justified FP64/dual-FP32 internals. Preserve independent local differences/transpose products, replay/rebuild/restart and existing raw-FP32 disk/box restrictions. Next remove inherited channel/closure promotions and qualify their controls; the remaining geometry/contact pipeline is still mixed precision.
