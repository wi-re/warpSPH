# Delta-SPH dam break against a square: boundary behavior and cost

11 November 2026. The requested previous baseline is the **older Warp analytic
implementation**. The primary comparison uses its polygon route and a common
Warp fluid backend/native frontend for particle, Warp analytic and native
analytic walls. Additional fully native fluid controls separate fluid-runtime
cost and rounding from boundary implementation. No numerical code, default,
force, filter, tolerance or precision guard was changed for this experiment.

[Evidence and raw settings](../../warpSPHDevelopment/core/experiments/delta-square-boundary-comparison/2026-11-11-r1/README.md)
· [full numerical/media analysis](../../warpSPHDevelopment/core/experiments/delta-square-boundary-comparison/2026-11-11-r1/analysis-r1/REPORT.md)
· [retained research](../../warpSPHDevelopment/core/research/native-backend/experiments/delta_square_boundary_comparison_20261111/README.md).

## Matched setup

Reuse the physical [I8 downstream square](native_baffle_ad_2026_11_10.md): tank
`[-1,1] × [-.5,.5]` m, water column `[-1,-.5] × [-.5,0]`, square side .2 m,
centre `(.25,-.4)` on the floor. The initial dry gap is .65 m. nx60 gives
900 cell-centred fluid samples, H/dx=30 and total fluid mass .25 at rho0=1.
This is a coarse exploratory control, not experimental or continuum validation.

Wendland C2, n_h=4, g=9.81, c0=31.32091952673165, fixed dt=.0003 and 2,000 steps
target t=.6 s are shared. Keep default delta-SPH artificial viscosity alpha=.01,
fourtakas2019 density diffusion delta=.1, active shifting without density/velocity
remapping, free-slip walls and symplectic Euler with two fresh RHS evaluations.
Analytic walls retain their hydrostatic closure; particle walls retain mDBC and
its existing extrapolation/contact rules. Those model differences are part of
the particle-versus-analytic comparison. No closure was tuned to match an image.

Within each precision all six initial fluid fields (positions, velocities,
densities, supports, masses and UIDs) match **bitwise** across treatments. Walls
use the same physical surfaces. Analytic scenes have 900 total particles.
The matched sampled control has six cell layers: 2,448 wall particles and 2,448
ghosts, giving 5,796 total. Saved masses and UID rosters remain exact.

The older Warp geometry sources are frozen from boundary main `51db93a`; current
canonical sources are pinned including their uncommitted edits. Both analytic
variants explicitly use polygons. The old default disk/box-table route is not
measured; its raw-FP32 full-channel accuracy remains unqualified and no cast or
fallback was used to evade that restriction. Native C++ libraries are the earlier
source-qualified complete Core and focused frontend subset; no full frontend
CUDA rebuild is claimed.

All trajectories are eager, without CUDA graph optimization or AD tapes. Video
uses VisPy with identical camera/speed range and live viewer registration. Each
has a 300 active-solver-second budget, excluding publisher waits, progress and
per-step density/speed/finite guards. GPU jobs are serial. These runs do not
measure derivative cost, graph throughput or large-problem scaling.

## Behavior

All analytic variants reach .6 s in both precisions. Native versus older Warp
analytic on the same fluid backend gives final relative L2 differences:

| Field | FP32 | FP64 |
|---|---:|---:|
| Position | 3.51% | 2.31e-11 |
| Velocity | 13.85% | 1.72e-10 |
| Density | 0.223% | 3.16e-12 |

The matched FP64 trajectory agrees extremely closely, consistent with unchanged
analytic wall formulas. FP32 endpoint sensitivity remains visible; FP64 agreement
does not prove that every remaining FP32 difference is harmless rounding or
qualify a long objective/gradient. The source precision/derivative limits remain.

The matched particle runs complete in FP64. In FP32, one fluid particle trips the
unchanged rho < .5 rho0 guard at .5814 s on the shared fluid runtime, and .5346 s
on the fully native runtime. At the shared-runtime stop, the final density
1st/99th percentiles are .9968/1.0050: this is a local outlier failure, not a bulk
density collapse. Earlier transient maxima exceed 2.5 rho0. Failures are retained.
The matched FP64 particle run's observed density range is .5326–2.1829 rho0.
Analytic ranges are approximately .8845–1.11 rho0 across these controls.

Independent saved-frame/terminal checks find no fluid inside the square or
outside the tank in the analytic runs. The particle runs have a single sampled
square penetrator; the matched FP64 maximum saved depth is about .00436 m
(.26 dx). The shared-runtime FP32 control also has one saved particle just
outside the tank. These are saved-frame checks, not every-step containment
certificates. All saved/terminal fields are finite and every selected source
video was fully decoded. Representative frames were visually inspected.

![Matched flow at t=.45 s](../../warpSPHDevelopment/core/experiments/delta-square-boundary-comparison/2026-11-11-r1/analysis-r1/flow-comparison.png)

[FP32 synchronized video](../../warpSPHDevelopment/core/experiments/delta-square-boundary-comparison/2026-11-11-r1/analysis-r1/comparison-float32.mp4)
· [FP64 synchronized video](../../warpSPHDevelopment/core/experiments/delta-square-boundary-comparison/2026-11-11-r1/analysis-r1/comparison-float64.mp4).
Order: particle / older Warp polygon / native polygon, common fluid runtime.
Failed footage is held only after an explicit stop banner; no later fluid state
is invented. The common-time snapshot above precedes all primary stops.

## Isolated cost

NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 610.43.02, 96 GB,
600 W limit. After behavior runs finished, separate fresh processes replayed
identical initial/.24/.42 s fluid fields. Five eight-step windows per phase
exclude compilation/warm-up, rendering/video, viewer, observation and export.
Each window starts with a fresh CSR and then ordinary scheme renewal. For this
autonomous fixed-wall case the replay clock is reset while physical fields are
held common. All repetitions, including a native FP32 timing outlier, are kept.

Median completed wall ms per step at the common .42 s post-impact input:

| Boundary/runtime | FP32 | FP64 |
|---|---:|---:|
| Particle walls / common Warp fluid | 15.06 | 27.45 |
| Older Warp polygons / common Warp fluid | 26.80 | 44.38 |
| Native polygons / common Warp fluid | 25.80 | 60.30 |
| Particle walls / native fluid | 9.37 | 15.08 |
| Native polygons / native fluid | 22.79 | 58.12 |

At this small eager workload the native analytic path is **not a whole-step
speed win over particles**. Against older Warp geometry, its FP32 median is
only 3.8% lower (a modest difference with variation); FP64 is 35.9% higher.
Reducing particle count alone does not determine cost. Timing quartiles and all
three phases are retained. CUDA event intervals include host launch gaps and
must not be interpreted as GPU busy time. No exclusive-device or generalized
performance ranking is claimed.

A separate two-step FP64 profile at identical inputs identifies real device cost:
native has 112 `edge_kernel<double,double>` launches totalling 85.38 ms; older
Warp has 28 fused edge/group launches totalling 33.08 ms. Kernel-event totals
across the profiled steps are 108.73 versus 55.03 ms. These use leaf GPU events,
not sums of inclusive operator/range times, and are diagnostic rather than timing
samples. The repeated native edge-family evaluation/launch pattern is a concrete
fusion target; it does not justify changing arithmetic or wall physics.

## Controls and next action

The first particle preflight retained a stale analytic body roster after template
reinitialization. It failed before trajectory start; the corrected harness binds
the newly sampled body/ghost roster. The failed source/log is retained.

An initial `ceil(support/dx)+1` wall-band rule selected six layers in FP32 but
five in FP64 because support is rounded. That FP64 five-layer control fails at
.4545 s. Matched main results use a declared six-layer band in both precisions;
this choice was pinned before its outcome. The earlier five-layer run remains
separate evidence of source-count/ghost-band sensitivity, not a discarded failure
or a promoted stabilizing default. Particle-wall physical fidelity needs a band,
resolution and timestep study; artificial-viscosity refinement also changes
nu with support unless a separate fixed-physical-viscosity control is declared.

Next, fuse/prepare native edge groups as a bounded operator task, retaining the
primal/VJP/JVP contracts, frozen common-input oracles and unchanged budgets.
Re-measure before claiming fast full-step integration. Existing IISPH/DFSPH and
then ACSPH consumer work remains on the plan. This experiment does not remove
I8 energy/work or long-gradient blockers and does not establish physical
superiority from a more orderly image or a completed endpoint.
