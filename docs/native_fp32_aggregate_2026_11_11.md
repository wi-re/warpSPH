# Typed aggregate outputs, hydrostatic fields and cache ownership

11 November 2026. Final evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-aggregate/2026-11-11-r2`.
The adjacent R1 is an unqualified cache/profile control; preserve it.
Research drivers: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_aggregate_20261111/r{1,2}`.
Baseline: frontend `f7e2b010`, boundaries `a54fd0e`; Core `02dfc282`, Integrators
`33df9b94`, Remote `531547ed` are unchanged. Prior
[rigid-frame](native_fp32_rigid_frame_2026_11_11.md) and
[box-distance](native_fp32_box_distance_2026_11_11.md) checkpoints remain frozen.

## Implementation and independent contracts

The qualified native FP32, nonperiodic polygon-box provider now returns its native
contraction outputs in FP32 instead of promoting every output to FP64. The uniform
hydrostatic field uses the consumed frame precision for `rho0 * (g - a_wall)`.
Query, support, rigid pose, bounds, gravity, acceleration and tensor density
controls remain attached. The same geometry integrals, pressure/velocity closures,
fresh stages, guards and load accounting are used. FP64, explicit-surface,
periodic-provider and table routes retain their existing precision policies.
Raw-FP32 full-channel disk/box-table accuracy remains unsupported.

Normal-pressure projection keeps its original FP64 norm/zero guard. Fixed topology,
contact, remaining frontend work and fluid accumulation precision are separate
contracts; the complete pipeline is still mixed. Higher-order/torch.func and full
changing-bound aggregate capture are not qualified. No C++/CUDA source or compiler
flag changed; no new native family/build was needed. General build latency stays
open.

Each precision passes **81 CUDA checks** with `WARP_IMPORTED False` and **76
installed CPU checks / five CUDA-only skips**. Ordinary offline wheels are tested
with Warp physically absent and installed bytes/origins verified. Launch freedom,
import freedom and installation without Warp remain separate checks. New strict
FP32 local contraction and hydrostatic-field primal/VJP/JVP checks use independent
FP64 matrix/field formulas, separate directions and transpose products. Existing
query/support/pose/geometry trajectories, changed-input replay, rebuild, active
contact and complete restart gates retain their budgets.

The added actual normal-pressure box trajectory exposed direct FP32 central-difference failures: up to 8.13e-5 absolute error against the unchanged
`rtol=4e-3, atol=4e-5` budget. The frozen previous implementation fails similarly;
1e-2 / 3e-3 / 1e-3 step screens fail in different directions. These failed controls
and the exact failed fixture are retained, not hidden by a tolerance change.
An independent CPU all-FP64 process starts from identical rounded particle/body/
geometry fields, support, coefficients and control directions; its central
differences pass the same FP32-product budget. All-FP64 actual trajectory products
also pass their original tighter budget. This qualifies the declared common-input
first-order comparison, **not direct FP32 finite differences or long-objective AD**.
The independent normal reference inputs/outputs are retained in R2.

## Cache-lifetime failure and repair

R1's Torch trace and Nsight capture disagreed: 2,190 versus 2,314 kernel launches.
The trace had six wall evaluations (12 topology launches) instead of eight.
The identity-based wall cache did not retain every keyed tensor. A freed forcing
tensor's Python id could be reused, causing a false cache hit; the rigid-frame
cache had the analogous ownership gap for replaced body fields. R1's counts and
costs therefore do not establish a matched performance claim.

R2 keeps strong references to all keyed wall controls/representations and rigid
frame controls for the cache lifetime. New weak-reference lifetime tests fail on
the old code and pass after repair, also proving release on invalidation. AD and
capture still use fresh evaluations; no tape is cached across reverse/forward
calls. Both final profilers now agree on 2,438 kernels, eight wall evaluations,
16 topology/box-distance launches and the same two accepted steps. The repair
changes ownership, not stage semantics or a numerical formula.

## Corrected dtype census

The earlier profiler counter classifies arithmetic if **any input is labelled
`double`**. Python scalar operands may carry that label while the actual tensor
result and device kernel are FP32. It must not be called a count of FP64 arithmetic
execution. Prior raw censuses remain frozen; use the new actual-dispatch audit
for tensor computation dtypes. Conversion counts and hardware instruction counts
are unaffected by this definition correction.

Same frozen final moving-square anchor, 960 particles, two accepted steps:

| Quantity | Previous frame checkpoint | Typed aggregate + ownership repair |
|---|---:|---:|
| FP32→FP64 casts | 144 | 64 |
| FP64→FP32 casts | 152 | 114 |
| Total FP64-related casts | 296 | 178 |
| FP32→FP64 components converted | 330,272 | 99,856 |
| FP64→FP32 components converted | 165,376 | 34,816 |
| Total converted components | 495,648 | 134,672 |
| Arithmetic calls with actual FP64 tensor outputs | 268 | 218 |
| Arithmetic calls with actual FP32 tensor outputs | 718 | 768 |
| Selection calls with actual FP64 tensor inputs | 76 | 50 |
| Historical profiler double-labelled arithmetic calls | 338 | 320 |
| GPU launches | 2,556 | 2,438 |
| Profiled GPU busy time, µs | 6,653.786 | 6,363.849 |
| Executed DADD+DMUL+DFMA thread instructions | 4,278,075 | 4,084,667 |

Cast calls fall 39.9%, converted components 72.8%; measured double arithmetic
thread instructions fall 4.5%. Actual FP64-output tensor arithmetic falls by 50
calls. Preparation, kinematics, pressure, viscosity and distance have zero
FP64-output ATen arithmetic in this hydrostatic fixture. Remaining FP64-output
ATen calls are load bookkeeping (64) and other step work, including the old
no-penetration geometry path (154). Selection counts describe inputs, not SASS
arithmetic. Native arithmetic inside custom kernels is separate from ATen calls.

Hardware counters count predicated-on DADD/DMUL/DFMA executed thread instructions,
excluding casts/comparisons/transcendentals. Current DADD/DMUL/DFMA totals are
2,382,496 / 457,811 / 1,244,360. Torch contributes 632,955, native fluid sums
1,896,336, fixed topology 1,240,496, search coordinates 314,880; the last three are
84.5% of counted double arithmetic. Native box distance remains at zero. Preserve
Core precision fixes rather than casting these accumulators blindly to FP32.

Relative to the previous user checkpoint before this continuation, casts fall
436→178, converted components 587,952→134,672 and measured double arithmetic
4,872,715→4,084,667. The tensor-op definition correction does not alter those
conversion/hardware comparisons. The target remains no FP64 execution except
isolated justified special operations using FP64 or dual-FP32 arithmetic.

## Controlled behavior and isolated costs

Both R1 and R2 retain six 1,000-step tank/moving-square runs to t=0.25, unchanged
settings/guards, VisPy videos, viewer registrations, progress and watchdogs. The
same frozen rounded fields and original all-FP64 half-dt controls are used.
Previous FP32 and current FP64 initial/final/all saved snapshots match their
frozen oracles byte-for-byte. Current-versus-previous tank and moving density/load
metric differences are zero; final saved-state byte checks are retained separately.
The existing tank FP32 precision floor remains above its small timestep effect.
Moving FP32−FP64 density/Fx/Fy/torque RMS differences are 5.00e-8 / 4.43e-5 /
3.21e-5 / 1.12e-6, below their respective FP64 timestep effects. Loads still exclude
the contact velocity impulse. These short coarse fixtures do not certify spatial
convergence, long trajectories, general conservation or inverse-task gradients.

Same-process ABBA, four old/new/new/old rounds, 16 steps/window, no observer/video/
AD/compilation, final anchor medians: tank 10.4180→10.2672 ms; moving
10.2410→10.0297 ms. All paired final rounds improve (tank 0.96–1.91%, moving
1.35–2.20%). The small effect is fixture-specific. Separate-process medians give
tank 10.9214→10.7651 ms but moving 10.2967→10.3111 ms, so there is no universal
throughput claim. Raw windows, timings and failures are retained.

Next repair changed-bound body-OBB cache invalidation (a retained probe shows
hi changing 0.1→0.25 while cached hi stays 0.1), then connect the qualified FP32
box geometry to the existing no-penetration consumer. Complete each changed
operator's independent products and real trajectory controls before tuning.
