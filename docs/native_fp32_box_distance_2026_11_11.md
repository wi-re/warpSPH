# Native FP32 box distance, logical wall masks and full-path census

Tensor-call census correction: the older profiler double-input predicate can
include Python scalar metadata on FP32 arithmetic. Use the [actual-dispatch dtype
census](native_fp32_aggregate_2026_11_11.md#corrected-dtype-census) for FP64-output
arithmetic counts; frozen conversion and hardware instruction counts are unchanged.

11 November 2026. Qualified candidate: external evidence
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-distance/2026-11-11-r3`.
R1 and R2 are retained rejected controls in adjacent roots. Research drivers:
`/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_distance_20261111/r{1,2,3}`.
No push or main merge. This continues the
[production-viscosity census](native_fp32_viscosity_census_2026_11_11.md).

## Change and scope

The eight `bool -> float64` tensor casts in the prior two-step trace came from
`wall.near = (lam.sum(0) > 1e-9).to(F64)`. The mask now stays boolean. Its threshold
and existing multiplication consumers are unchanged; in particular, `0 * NaN`
still propagates NaN. Multiplication by a remaining FP64 field can still promote
the boolean internally: zero materialized mask casts does not mean no hardware
boolean-to-double conversion anywhere.

The native polygon provider now routes nonperiodic, box-only FP32 signed-distance
and normal evaluation to one lazy C++/CUDA family. Each query visits the selected
boxes, retaining the original BoxRep signed-distance formula, first winning
representation, face/tie policy, closest-point normal and `1e-12` normal threshold.
Exterior tank normals retain the existing inward nearest-face policy. This changes
execution and precision, not the physical closure. FP64, periodic scenes, explicit
surfaces and table mode retain their previous evaluator. The explicit raw-FP32
full-channel disk/box-table accuracy rejections remain in force.

Query, center, angle/captured cos-sin and both box bounds remain attached through
packing. A ten-lane FP32 local Jacobian supplies selected first-order VJP/JVP;
geometry reverse reductions use fixed per-representation Torch sums. Primal calls
do not allocate/evaluate the Jacobian. This is a fixed-membership/selected-branch
contract, not higher-order or torch.func qualification. Support remains live in
the surrounding moment/trajectory path; distance itself does not depend on support.

Box-to-polygon lowering previously converted bounds to Python floats. Live reverse
or dual bounds now produce fresh tensor vertices with fixed topology, and both
surface and frontend wall caches invalidate on changed bounds. Existing static
conditioned lowering is unchanged. Local distance CUDA graph replay qualifies
changed query, pose and bounds. Full aggregate capture with changing box bounds
is **not qualified**: static geometry capture requires a warmed matching surface,
and the existing free-slip host coverage check also limits whole-path capture.

## Independent qualification and retained failures

Final gates pass in each precision: **68 CUDA tests** and **64 installed CPU tests
with four CUDA-only skips**. They include the existing fixed-topology, fused
contraction, contact, active-impact, rebuild and complete restart checks, plus the
new distance, mask and box-bound controls. Actual short delta-SPH trajectories
cover query, support, translation, rotation and geometry directions on both
explicit-surface and box routes. Independent central differences and transpose
products retain the existing budgets; local FP32 products use the original
all-FP64 BoxRep formula at identical rounded inputs. Face/corner/nearest-body ties
and changed-input replay have explicit controls. Direct FP32 active-impact finite
differences retain their previously documented limitation; no tolerance was relaxed.

R1 used `hypotf`. Numerical/CUDA gates passed, but disassembling the actual host
libm implementation exposed internal double multiply/add/sqrt and conversions.
That violates the CPU precision target and is retained as a rejected control.
R2 replaced it with a scaled FP32 norm and passed its original 67 CUDA / 63 CPU
checks. An added subnormal derivative control then failed: reverse components
were `[0.53846157, 0.84615386]` versus `[0.53687549, 0.84366149]` in FP64, exceeding
the unchanged `rtol=4e-5, atol=4e-6` budget. Dividing by the rounded subnormal norm
lost direction accuracy. R3 computes the unit direction before the final scale
multiplication; the strengthened independent subnormal VJP/JVP/difference control
passes. The primal formula is unchanged from R2; all saved physical states match
R2 byte-for-byte. R1 also retains corrected graph/ABBA harness failures separately
from numerical failures.

The final installed CPU family has no `hypotf` dependency and no detected scalar,
packed or AVX double arithmetic/conversion instructions under the recorded
objdump patterns. Its raw disassembly and library hash are retained. CUDA
DADD/DMUL/DFMA counters are zero for all 16 primal box kernels in the real two-step
trace, and for the separate direct normal/subnormal reverse/JVP audit (two
BoxDual kernels, 16 total kernels). These three opcode metrics do not count every
possible conversion/comparison/transcendental instruction. FP32-only dispatch
checks and native source inspection separately cover the local tensor/operator
precision contract; no special double-precision exception is needed here.

CUDA launch freedom, import freedom and installation without Warp are separate
gates: native checks report `WARP_IMPORTED False`; ordinary offline wheels are
installed into the isolated environment where the Warp module/distribution is
absent, installed source bytes/origins are verified, and CPU gates pass there.
No Warp launch, import or installation claim is inferred solely from timing.

## Complete two-step census

Same frozen moving-square anchor, 960 particles, two accepted steps, two fresh
RHS evaluations/step plus wall preparation/finalization: eight wall evaluations
and 16 per-body distance calls. Previous code is frontend `262e8f6e` / boundaries
`8114a15`; Core `02dfc282`, Integrators `33df9b94`, Remote `531547ed` are unchanged.
All 2,045 runtime source files, drivers, rounded inputs, settings and library
hashes are pinned. Tensor calls below exclude metadata/alias wrappers and count
actual `_to_copy` conversions; they are not scalar FLOPs.

| Quantity / two accepted steps | Previous | Current |
|---|---:|---:|
| FP32 → FP64 tensor casts | 208 | 176 |
| FP64 → FP32 tensor casts | 196 | 260 |
| Boolean → FP64 materialized tensor casts | 8 | 0 |
| All FP64-related tensor casts | 412 | 436 |
| FP32 → FP64 scalar components converted | 353,392 | 307,312 |
| FP64 → FP32 scalar components converted | 311,232 | 280,640 |
| Boolean → FP64 scalar components converted | 7,680 | 0 |
| All scalar components converted through those casts | 672,304 | 587,952 |
| FP64 arithmetic/reduction tensor calls | 1,052 | 572 |
| FP64 comparison/clamp/selection tensor calls | 276 | 116 |
| Leaf GPU launches, all types | 3,488 | 2,696 |
| Profiled leaf GPU busy time, µs | 8,021.352 | 6,831.684 |

Total cast calls increase 5.8%, while converted components decrease 12.5%.
The new interface makes 80 tiny geometry-record downcasts (128 components across
16 eight-component records), replacing 16 full N×2 normal downcasts. Body fields
and captured rotations still enter through a double-precision binding. Signed
distance itself removes 480 FP64 arithmetic calls, 160 selection calls and all
32 query promotions. Do not describe the entire path as FP32 yet.

Nsight Compute independently measures executed predicated-on DADD/DMUL/DFMA
**thread instructions**, not tensor calls or all FP64 instructions:

| Measured arithmetic | Previous | Current |
|---|---:|---:|
| DADD + DMUL + DFMA | 6,305,911 | 4,872,715 |
| DADD + DMUL + 2×DFMA | 8,727,295 | 6,476,851 |

The first count falls 22.7% here, or 41.5% from the pre-pressure 8,333,161 baseline.
Current DADD/DMUL/DFMA counts are 2,519,888 / 748,691 / 1,604,136. Remaining sources:

| Family | Launches | Counted double arithmetic thread instructions |
|---|---:|---:|
| Torch | 2,516 | 1,421,003 |
| Native fluid neighbor accumulators | 12 | 1,896,336 |
| Native boundary fixed topology | 16 | 1,240,496 |
| Native search coordinates | 6 | 314,880 |
| Native box distance | 16 | 0 |
| Other native/boundary | 130 | 0 |

Native sums/topology/search now account for 70.8% of the counted double arithmetic.
Zero in the last row does not exclude double support-summary comparisons.
Remaining tensor arithmetic is primarily preparation (256 calls), other step
work (232), body-load bookkeeping (64), viscosity/lazy body velocity (12) and
explicit kinematics (8). Preserve Core's precision fixes: casting accumulators
blindly to FP32 is not justified by this census.

## Behavior and isolated cost

Six final 1,000-step trajectories reach t=0.25: hydrostatic tank (512 particles)
and a translating/rotating square in a closed filled tank (960), each with
previous FP32/current FP32/current FP64. Common rounded inputs, dx=1/32,
support=0.125, dt=0.00025, symplectic integration with fresh stages, existing
free-slip/hydrostatic closures and unchanged density/velocity guards are retained.
Moving-square half-side=0.125, initial angle=1/16, U=(1/16,0), omega=1/4, no gravity.
Loads book pressure/viscosity; contact velocity impulse remains excluded.

Progress, watchdogs, VisPy videos and viewer registrations are retained separately
from cost windows. Each video decodes to 101 frames at 800×704. Previous FP32 and
current FP64 initial/final/all 101 saved snapshots match the original frozen
controlled-study oracles byte-for-byte, permitting reuse of their FP64 half-dt
control. No free-surface endpoint separation is used as a rejection gate.

Second-half time-series RMS differences:

| Metric | Current−previous FP32 | Current FP32−FP64 | FP64 dt−half-dt |
|---|---:|---:|---:|
| Tank residual speed | 0 | 3.02318e-7 | 7.84093e-9 |
| Moving density deviation / rho0 | 7.64469e-9 | 6.21854e-8 | 4.92389e-6 |
| Moving Fx | 1.68126e-5 | 4.48257e-5 | 2.09508e-3 |
| Moving Fy | 1.38047e-5 | 3.37098e-5 | 4.37825e-3 |
| Moving torque | 5.14381e-7 | 8.94580e-7 | 1.64202e-4 |

Tank pressure-error difference is also zero. Its existing precision floor remains
larger than this timestep effect; do not claim timestep-level accuracy everywhere.
Mass remains stable, gaps positive and guards unchanged. These are short coarse
fixtures, not spatial convergence, long-objective AD or general conservation proof.

Same-process ABBA windows use four old/new/new/old rounds, 16 accepted steps/window,
identical initial/final anchors, and no video/viewer/AD/compilation. Median ms/step:

| Case / anchor | Previous | Current | Reduction |
|---|---:|---:|---:|
| Tank initial | 11.5140 | 10.5710 | 8.2% |
| Tank final | 11.6587 | 10.5939 | 9.1% |
| Moving initial | 12.1246 | 10.4971 | 13.4% |
| Moving final | 12.1672 | 10.5826 | 13.0% |

All four paired rounds improve: tank final 8.1–10.5%, moving final 12.5–14.3%.
Separate-process final medians corroborate direction: tank 11.5363→10.8781,
moving 12.2280→10.5335 ms; FP64 controls 13.6893/17.0664 ms. These small eager
fixtures establish a bounded gain, not universal scaling or derivative throughput.

## Build cost and next boundary

Only one lazy operator family (one host and one CUDA translation unit) is added;
existing focused Core/frontend libraries are reused with pinned hashes. The final
CUDA FP32 matrix took 34.84 s including the changed-family build; the warm FP64
matrix took 21.02 s. These are test-wall times, not isolated cold-build measurements.
General full-build latency remains open in the performance plan.

Next qualify typed body binding/kinematics and aggregate output interfaces, then
precision-preserving alternatives to native double accumulations/topology/search
with independent contracts. Keep the established Core precision corrections,
legacy table restrictions and unchanged budgets. Existing remaining consumers
precede ACSPH extension; its restored history/source-count particle-wall control
must be retained. No new force, filter, guard relaxation or numerical closure was
introduced in this iteration.
