# FP32 native box no-penetration consumer

11 November 2026. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-impulse/2026-11-11-r1`.
Research: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_impulse_20261111/r1`.
Baseline frontend `f8711810`, boundaries `a9d09b5`; Core `02dfc282`, Integrators
`33df9b94`, Remote `531547ed` are unchanged. Prior
[aggregate/dtype audit](native_fp32_aggregate_2026_11_11.md) and
[live-bounds repair](native_live_bounds_cache_2026_11_11.md) remain frozen.

## Actual consumer and unchanged law

The native FP32 nonperiodic polygon-box no-penetration consumer now uses the
qualified provider distance/normal operator instead of promoting query/velocity
and evaluating the old FP64 Scene box expression. Contact-point position, rigid
wall velocity and the impulse remain FP32. All query, geometry/pose, velocity,
angular-rate and spacing controls stay attached. Other representations,
periodic/table routes and FP64 retain the legacy Scene contract.

The mDBC law is unchanged: for a covered near-wall query with `d < dx/4` and
closing relative normal velocity `vn < 0`, apply `-f vn n`, where
`f = 3 - 4 clamp(1/2 + d/dx, 1/4, 1)`. Wall velocity is evaluated at `x - d n`;
pinned velocity remains zero. The cap/reflection, opening/inactive policies,
Galilean behavior and stage timing are preserved. This impulse is still excluded
from booked pressure/viscous force/torque. No new force/filter/operator or guard
relaxation is introduced. This is a selected-branch first-order contract; changing
membership/nearest faces, higher derivatives and full aggregate graph capture
remain separate. Raw-FP32 disk/box-table accuracy restrictions are unchanged.

## Operator and trajectory qualification

Each precision passes **100 CUDA checks** (`WARP_IMPORTED False`) and **92 installed
CPU checks / eight CUDA-only skips**. Ordinary offline wheels are verified by
installed origins/source bytes in the environment with Warp physically absent.
Launch freedom, import freedom and no-Warp installation remain separate gates.

Strict FP32 audits cover primal, reverse/VJP and forward/JVP of both the impulse
formula and actual provider route. Independent all-FP64 original Scene geometry
and piecewise impulse formulas, separate directional differences and transpose
products cover nine input groups, including pinned walls. Face, cap, opening,
coverage and Galilean controls pass; changed input/flag formula replay passes.
Existing geometry replay/rebuild and bounds tape controls remain in the matrix.

The first helper implementation passed its actual active trajectories but failed
a strict JVP dtype control: Python `0.5` produced a CPU FP64 efficient-zero tangent.
The failed source/log are retained. FP32 constants and fixed spacing are now
cached typed tensors; tensor spacing stays attached. The legacy FP64 expression
retains its exact original scalar order. No derivative budget was changed.

Actual prescribed/dynamic active-impact tests now cover both explicit surfaces
and boxes with nonzero force/torque and three active contact rows. They retain
nine control groups (query/support, body pose/velocity/angular rate and geometry),
transpose products and independent all-FP64 differences from frozen rounded
fields/geometry/coefficients. Geometry control 5 deforms box lo/hi on the box route
and retains the original vertex deformation on the surface route. Load reaction
balance is unchanged. Complete dynamic restarts pass for both representations
and input/Morton storage, preserving every state, body and auxiliary history.
Direct FP32 active-impact/normal-pressure differences retain their documented
limitations; these checks do not qualify long physical objectives or higher AD.

## Full two-step costs and FP64 census

Same frozen final moving-square anchor, 960 particles, two accepted steps, eight
wall preparations and two impulse evaluations. Viscosity retains 16 per-body
box-distance calls; the impulse adds two global box-distance kernels. All 18
have zero counted double arithmetic. Profiler and dispatch ranges agree; source,
settings, inputs, library hashes and raw measurements are retained.

| Quantity | Previous | FP32 impulse |
|---|---:|---:|
| FP32→FP64 casts | 64 | 56 |
| FP64→FP32 casts | 114 | 120 |
| Total FP64-related casts | 178 | 176 |
| FP32→FP64 components converted | 99,856 | 88,336 |
| FP64→FP32 components converted | 34,816 | 30,992 |
| Total converted components | 134,672 | 119,328 |
| Actual FP64-output ATen arithmetic calls | 218 | 64 |
| Selection calls with actual FP64 tensor inputs | 50 | 0 |
| GPU launches | 2,438 | 2,250 |
| DADD+DMUL+DFMA executed thread instructions | 4,084,667 | 3,648,288 |

Downcast calls increase because two small geometry records enter the added global
box kernels; large shift downcasts and query/velocity promotions disappear.
Converted components fall 11.4%, counted double arithmetic 10.7%. All remaining
FP64-output ATen arithmetic in this fixture is load bookkeeping (64 calls).
This does not describe every frontend variant or the free-surface detector.

Current hardware DADD/DMUL/DFMA totals are 2,277,536 / 358,352 / 1,012,400. Torch
load kernels contribute 196,576 counted double arithmetic instructions; native
fluid sums 1,896,336, fixed topology 1,240,496, search coordinates 314,880. Those
three native families are now **94.6%** of the measured double arithmetic.
Counters measure predicated-on DADD/DMUL/DFMA thread instructions only, excluding
casts/comparisons/transcendentals. The dispatch census uses actual output tensor
dtypes, not the old double-labelled scalar-metadata predicate. Complete FP32
remains open; preserve the existing native precision fixes.

Four same-process ABBA rounds, 16 accepted steps/window on identical anchors,
without video/viewer/AD/compilation:

| Case / anchor | Previous ms/step | Current ms/step |
|---|---:|---:|
| Tank initial | 10.4455 | 10.2430 |
| Tank final | 10.6604 | 10.3092 |
| Moving initial | 10.1729 | 9.6628 |
| Moving final | 10.2208 | 9.6632 |

All paired final rounds improve: tank 1.80–2.86%, moving 3.76–6.07%. The median
ratio gives 3.3%/5.5%; different paired summaries are retained rather than hidden.
These small eager fixtures do not establish universal scaling or AD throughput.
General cold-build latency is unchanged: no C++/CUDA source/family was added.

## Controlled behavior

Six 1,000-step tank/moving-square trajectories reach t=0.25 with unchanged guards,
VisPy video, viewer registration, progress and watchdogs. Previous FP32 and current
FP64 initial/final/all saved snapshots match frozen oracles exactly, permitting
reuse of the original all-FP64 half-dt control. Tank metrics are unchanged.
Moving second-half density/Fx/Fy/torque RMS differences from previous FP32 are
3.48e-8 / 3.44e-5 / 2.44e-5 / 1.21e-6. Current FP32−FP64 differences are
2.04e-8 / 3.10e-5 / 2.74e-5 / 1.01e-6, against FP64 timestep effects
4.92e-6 / 2.10e-3 / 4.38e-3 / 1.64e-4. Mass/gaps/guards remain valid.
The tank's pre-existing FP32 precision floor remains above its smaller timestep
effect. Short coarse controls do not establish spatial convergence, universal
conservation, long-horizon AD or inverse-task conditioning. Sensitive free-surface
particlewise separation remains diagnostic rather than a precision rejection gate.

Next assess precision-preserving paired-FP32 native neighbor accumulation, one
operator at a time, with independent contracts and the existing precision fixes
retained. Topology/search predicates, load bookkeeping, normal-pressure projection,
contact/detector and broader consumers remain separately qualified work.
