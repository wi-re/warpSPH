# Typed native box rigid frames

Tensor-call census correction: the older profiler double-input predicate can
include Python scalar metadata on FP32 arithmetic. Use the [actual-dispatch dtype
census](native_fp32_aggregate_2026_11_11.md#corrected-dtype-census) for FP64-output
arithmetic counts; frozen conversion and hardware instruction counts are unchanged.

11 November 2026. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-frame/2026-11-11-r1`.
Research: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_frame_20261111/r1`.
Baseline: frontend `cd6f32a0`, boundaries `d5e4ae3`; unchanged Core `02dfc282`,
Integrators `33df9b94`, Remote `531547ed`. This follows
[FP32 box distance](native_fp32_box_distance_2026_11_11.md).

## Implementation and contracts

The native FP32, nonperiodic, polygon-box route now binds integrated center,
angle/captured cos-sin, velocity and angular rate in FP32, then shares a typed
rigid frame through fixed adjacency and wall preparation. Tensor query, support,
pose and box bounds stay attached. The frame evaluates relative/local coordinates,
`v + omega J r` and `a + alpha J r - omega omega r` with the same formulas and
stage timing. There is no changed force or integration law. Typed FP32 local
trigonometry is evaluated in FP32. Other representations, periodic provider
routes, table mode and FP64 preserve the existing provider precision policy.

`Scene.kinematics(x, dtype=...)` is explicit; its default retains FP64 semantics.
Its cache key now includes the requested dtype. Tensor controls preserve fresh
reverse/forward tapes; changing inputs invalidate the cache. Direct typed frame
fixtures also cover periodic nearest images, but this does not extend the typed
provider qualification to periodic geometry.

Fixed topology and contact retain their explicit FP64 contracts. Contact initially
rejected the new FP32 rotation with `Invalid contact dtype/device/stride`; an
attached small conversion at the contact interface repairs this. Failed logs are
retained. This is not an exemption declaring the complete path FP32. Native
fluid accumulators and topology/search precision fixes are unchanged. No C++/CUDA
source changed and no new native family/rebuild was required. General build cost
remains open. A method-placement edit error and its corrected gate are retained
separately from numerical failures.

Each precision passes **75 CUDA checks**, with `WARP_IMPORTED False`, and **70
installed CPU checks / five CUDA-only skips** in ordinary offline wheels with
Warp physically absent. Installed bytes/origins are verified. Launch freedom,
import freedom and no-Warp installation remain separate checks. New strict FP32
frame/binding primal, reverse and forward controls pass independent FP64 matrix
formula differences and transpose products, including nonzero linear/angular
acceleration, all seven input groups, mixed scalar constants and changed-input
CUDA graph replay. Existing actual box/surface trajectories, active impact,
complete restart/rebuild and contact products pass unchanged budgets. No
higher-order, torch.func or long-objective AD qualification follows.

## Two accepted steps at the same frozen moving-square anchor

Counts are actual tensor invocations, not scalar FLOPs. The trace still has eight
wall evaluations and 16 box-distance launches. All 2,045 runtime sources, drivers,
inputs, settings and binary hashes are retained.

| Quantity | Before | After |
|---|---:|---:|
| FP32→FP64 tensor casts | 176 | 144 |
| FP64→FP32 tensor casts | 260 | 152 |
| All FP64-related casts | 436 | 296 |
| FP32→FP64 components converted | 307,312 | 330,272 |
| FP64→FP32 components converted | 280,640 | 165,376 |
| All components converted | 587,952 | 495,648 |
| FP64 arithmetic/reduction tensor calls | 572 | 338 |
| FP64 comparison/clamp/selection calls | 116 | 76 |
| Leaf GPU launches | 2,696 | 2,556 |
| Profiled leaf GPU busy time, µs | 6,793.830 | 6,665.206 |
| DADD+DMUL+DFMA executed thread instructions | 4,872,715 | 4,278,075 |

Total casts fall 32.1%, converted components 15.7%, measured double arithmetic
instructions 12.2%. Promotions convert more components because topology/contact
and hydrostatic preparation still request expanded FP64 data from the new FP32
frame. Native box distance remains at zero counted double arithmetic.
Remaining counted double arithmetic: Torch 826,363; fluid sums 1,896,336;
fixed topology 1,240,496; search coordinates 314,880. These three native families
are now 80.7% of the measured double arithmetic. The instruction census covers
predicated-on DADD/DMUL/DFMA thread instructions only, excluding conversions,
comparisons and transcendentals. Remaining tensor math: preparation 48 calls,
loads 64 and other step work 226. The complete pipeline is still mixed.

## Controlled behavior and cost

The same six 1,000-step tank/moving-square trajectories reach t=0.25 with unchanged
inputs, closures, fresh stages, guards, mass and gap checks. VisPy videos, progress,
watchdogs and viewer registrations are retained; cost/counter windows omit those
observers. Previous FP32 and current FP64 match their frozen initial/final/all
101 snapshots byte-for-byte. Original all-FP64 half-dt controls remain reusable.
Tank residual-speed, pressure-error and density metrics have zero change. Moving
second-half density/load time-series RMS differences are:

| Metric | New−previous FP32 | New FP32−FP64 | FP64 dt−half-dt |
|---|---:|---:|---:|
| Density deviation / rho0 | 1.96425e-8 | 5.00129e-8 | 4.92389e-6 |
| Fx | 3.46816e-5 | 4.43226e-5 | 2.09508e-3 |
| Fy | 3.21134e-5 | 3.21457e-5 | 4.37825e-3 |
| Torque | 1.35228e-6 | 1.12383e-6 | 1.64202e-4 |

The tank's existing FP32 precision floor is still larger than its small measured
timestep effect; no spatial/long-horizon/conservation certificate follows. Loads
still exclude the contact velocity impulse. Sensitive free-surface endpoint
separation is not substituted for these controls.

Paired ABBA, four old/new/new/old rounds, 16 accepted steps/window on common anchors:

| Case / anchor | Old ms/step | New ms/step |
|---|---:|---:|
| Tank initial | 10.6849 | 10.5497 |
| Tank final | 10.6311 | 10.6195 |
| Moving initial | 10.4459 | 10.3539 |
| Moving final | 10.4520 | 10.2807 |

Tank final paired differences range −0.96% to +0.86%: no separate tank speed claim.
Moving final improves in all four pairs (0.72–1.67%), a small bounded effect.
Separate-process final moving medians are 10.5968→10.2547 ms (raw samples in
analysis.json); do not extrapolate to universal scaling or derivative throughput.

Next remove inherited FP64 aggregate-output/hydrostatic interface round trips,
qualifying each changed primal/VJP/JVP before cost tuning. Native reductions,
topology, contact and remaining frontend consumers retain explicit precision
work; no blanket accumulator cast is justified.
