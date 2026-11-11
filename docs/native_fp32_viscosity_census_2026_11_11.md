# FP32 analytic viscosity and full-step FP64 census

Tensor-call census correction: the older profiler double-input predicate can
include Python scalar metadata on FP32 arithmetic. Use the [actual-dispatch dtype
census](native_fp32_aggregate_2026_11_11.md#corrected-dtype-census) for FP64-output
arithmetic counts; frozen conversion and hardware instruction counts are unchanged.

11 November 2026. Owner: [native frontend plan](../NATIVE_FRONTEND_PORT_PLAN.md).
Previous: [pressure closure](native_fp32_pressure_2026_11_11.md).

The production delta-SPH mirror-viscosity closure now evaluates its local
arithmetic in FP32. Independent first-order products, replay, restart and the
[controlled tank/moving-square fixtures](native_controlled_wall_metrics_2026_11_11.md)
pass. Geometry, lazy body kinematics, reaction loads and finalization still
contain FP64; complete FP32 execution remains unfinished.

## Full-step denominator

These counts cover **two accepted moving-square steps**, 960 particles, two RHS
evaluations per step, including fluid and booked body-load closures. All columns
use the same frozen final input/pose/time. The instrumented pre-viscosity trace
reproduces the previous pressure trace's counts exactly.

| Measured work, two steps | Before pressure | After pressure | After viscosity |
|---|---:|---:|---:|
| FP32 → FP64 casts | 256 | 232 | 208 |
| FP64 → FP32 casts | 156 | 164 | 196 |
| Bool → FP64 casts | 8 | 8 | 8 |
| All tensor casts involving FP64 | **420** | **404** | **412** |
| FP64 arithmetic/reduction calls | **1,328** | **1,188** | **1,052** |
| FP64 comparison/clamp/selection calls | 324 | 276 | 276 |
| All leaf CUDA kernel launches | 3,528 | 3,480 | 3,488 |
| Executed FP64 DADD/DMUL/DFMA thread instructions | **8,333,161** | **6,868,215** | **6,305,911** |

Thus pressure's “24” was **24/256 = 9.4% of promotions**, and 16/420 = 3.8% of
all FP64-related casts after accounting for new downcasts. Pressure plus viscosity
remove 48/256 = 18.8% of promotions and 276/1,328 = 20.8% of FP64 arithmetic calls,
but only 8/420 = 1.9% of total FP64-related casts. Converting closures before the
geometry interface replaces promotions with additional channel downcasts.
The current per-step average is **104 promotions, 98 downcasts, 4 bool casts,
526 arithmetic/reduction calls and 138 selection calls**.

Converted elements, also two steps: FP32→FP64 **407,152→384,112→353,392**;
FP64→FP32 **219,072→257,472→311,232**; bool→FP64 **7,680** throughout.
The small body-control casts and full particle/channel casts are therefore
separately visible rather than treated as equal bandwidth costs.

The cast and call rows count runtime **tensor invocations**. The last row
counts executed hardware arithmetic instructions, detailed below. Actual casts use `aten::_to_copy`; `aten::to` includes no-op
wrappers and is excluded. Arithmetic includes elementwise math and reductions;
comparison/clamp/selection is separate. Views, indexing, allocations, copies,
stream bookkeeping and `rsub` aliases lowering to an already counted `sub` are
excluded from arithmetic. Summed leaf-kernel durations exclude nested inclusive
ranges. The coverage guard retains comparisons on incoming FP64 channels until the
geometry interface converts, which explains the unchanged 276 selection calls
after pressure. The census is a primal run; AD operation counts are a separate workload.
Host configuration preparation and native internal instructions are outside the
ATen arithmetic total.

### Remaining FP64 tensor arithmetic

Exclusive attribution in the new two-step trace:

| Region | FP64 arithmetic/reduction calls | FP32→FP64 casts |
|---|---:|---:|
| Signed-distance normals | 480 | 32 |
| Wall preparation / aggregate interface | 256 | 144 |
| Explicit body-kinematics call | 8 | 0 |
| Lazy body velocity first materialization inside viscosity | 12 | 0 |
| Reaction loads | 64 | 16 |
| Other integration/finalization work | 232 | 16 |
| **Total** | **1,052** | **208** |

Other integration/finalization work includes 180 arithmetic calls in finalization, 26 in update-step
work, 20 in symplectic update and 6 in the first RHS envelope. The changed local
mirror math adds no double arithmetic. Its actual call still triggers the lazy
`BodyKinematics.velocity` property and the separate signed-distance evaluator;
a strict FP32-input unit audit does not qualify those upstream operations.

### Measured device FP64 instructions, including native kernels

NVTX-filtered Nsight Compute passes measure exactly the same two accepted steps,
with matching kernel counts. Metrics are the predicated-on thread-instruction
sums for `DADD`, `DMUL` and `DFMA`. Current totals are **2,838,864 adds,
1,045,663 multiplies and 2,421,384 FMAs**: **6,305,911 instructions**. Counting
FMA as two add/multiply operations gives **8,727,295** (previous columns:
11,832,577 and 9,545,599). Thus pressure plus viscosity remove **24.3%** of the
measured FP64 arithmetic instructions. This includes hidden double work inside
native float kernels, which the ATen call count cannot expose.

| Current family, two steps | FP64 arithmetic instructions | Kernels executing these instructions |
|---|---:|---:|
| Torch operators | 2,854,199 | 908 |
| Fluid neighbour accumulations | 1,896,336 | 12 |
| Boundary fixed topology | 1,240,496 | 16 |
| Core search grid coordinates | 314,880 | 6 |
| Boundary edge/quadrature/reduce and fused contractions | 0 counted | 0 of 80 |
| Other native kernels | 0 counted | 0 of 50 |
| **Total** | **6,305,911** | **942** |

Native code therefore contributes **3,451,712 (54.7%)** of the remaining counted
FP64 instructions. The float-native fluid rows explicitly use `double total`
and `double local` accumulators in frontend `nt_density_products.h` and
`nt_surface.h`. These established reductions need their own precision-preserving
FP32/dual-FP32 qualification; do not discard the existing precision fixes by
simply changing accumulator types. The native topology uses double coordinates,
edge distances and winding predicates (`curvatureBoundaries/native/csrc/fixed.h`).
Core grid coordinates subtract/divide/floor in double even for float inputs
(`warpSPHCore/native/csrc/math/grid.h`).

Four additional Core support-summary kernels use double values/comparisons and
execute none of the three measured arithmetic opcodes. This fixture launches no
native boundary contact kernel; `native/csrc/contact.h` still uses double and
is exercised by separate active-impact gates. The 48 edge and 32 contraction
launches select float instantiations and execute none of the three double
arithmetic opcodes.

This is an actual dynamic arithmetic instruction census, not every FP64
instruction or an algorithmic FLOP count. It excludes conversion/comparison
instructions and separate transcendental opcodes. The cast table counts logical
tensor casts and converted elements; casts inside native kernels are outside
that table. All FP64-related traffic has not disappeared. No blanket double
geometry or fluid reduction has been accepted as a special-operation exception.
Hardware-counter runs are excluded from all performance measurements.

## Changed operator and contracts

Actual callers are `modules/deltaSPH/velocityDissipation.py` and
`analyticBoundary/stages.py::bookWallLoads`, both calling
`analyticBoundary/viscosity.py::computeWallViscosity`. The older exported
`wallTerms.wallViscousAcceleration` is not this consumer and is unchanged.

The local closure retains
`-2 (fac/8) wallMass laplacian relative / rho`, with free-slip projection
`relative = clamp_approach(dot(v-u,n)) n` and the existing signed-distance normal.
No-slip retains the full relative vector, and zero-velocity walls remain pinned.
The auxiliary Laplacian is scaled once by `P c/(C_l H²)` from the boundary
reference `docs/derivations/laplacian-wall.md`; this is a precision conversion,
not a new viscosity model or a replacement normal. Coverage rejection uses the incoming nonzero channel before FP32 rounding can
hide it. A candidate failed the uncovered `1e-300` channel rejection; that
failed guard control and its trajectories are retained separately in R1. The
corrected R2 keeps that rejection and allows an exactly zero channel; final R3
retains it while removing repeated fixed-coefficient launches.
Approach-only policy, body order, particle-kind mask and RHS/load timing remain.

FP32 velocities/density, normal/Laplacian/body-velocity inputs and coefficients
stay FP32 through local mirror math and body accumulation. Mixed geometry outputs
are cast at entry. Supplied tensor support stays attached through the inverse
square Laplacian factor and the artificial-viscosity coefficient; tensor packing
also stays attached. Existing fixed scheme settings/kernel coefficients and
stage support configuration remain configuration values. Query, pose and shape
controls continue through the existing differentiable geometry path. Fixed coefficients use one cached FP32 device constant, avoiding repeated
scalar launches; supplied tensor coefficients retain ordinary FP32 AD. The FP64
formula and saved physical controls remain unchanged.

Sixteen local cases cover fixed/live coefficients, sum/per-body, approach-only on/off and artificial/physical
viscosity, with independent density, velocity, normal, Laplacian, body velocity,
scalar support and packing directions plus a combined direction. A strict dtype
audit rejects any FP64 tensor in local primal/VJP/JVP. The independent reference
uses the original double mirror formula at exact rounded FP32 inputs. Existing
budgets remain primal `rtol=4e-6, atol=4e-8`, products `4e-5/4e-6`, independent
central differences `4e-3/4e-5`. A changed-input no-slip CUDA graph changes all
state/channel/scalar controls. Free-slip retains its pre-existing host coverage
check; that graph fixture does not establish graph capture of this guard.

**54 CUDA checks per precision pass**, including real query/support/vertex/pose
trajectories, active prescribed/dynamic contact, transpose products and complete
restarts. **51 installed CPU checks per precision pass, three CUDA-only skips**;
ordinary wheels are byte-checked in an environment where Warp's module and
distribution are absent. Native launch selection, import freedom and installation
remain separate checks. Direct FP32 active-impact differences retain their
previous limitation; independent all-FP64 references pass. No guards, tolerance,
legacy raw-FP32 disk/box restrictions or derivative scope were relaxed.

## Controlled physics and isolated cost

Six fresh 1,000-step trajectories reach t=0.25 with progress, watchdogs, VisPy
video (101 decoded frames each) and viewer registration. All retain finite fields,
mass, positive gaps and the original density/velocity guards. Previous FP32 and
current FP64 initial/final/all saved snapshots match their frozen oracles byte
for byte, permitting reuse of the frozen FP64 half-dt controls.

Tank residual-speed change from the previous closure is 1.12e-12 m/s RMS over
the second half; its pressure-error series is identical. Tank FP32–FP64 residual
speed difference is 3.02e-7 m/s, larger than the 7.84e-9 m/s FP64 timestep effect;
this pre-existing precision floor remains visible. Moving-square density RMS
change is 1.05e-8 rho0; the new FP32–FP64 difference is 5.89e-8 versus 4.92e-6
for the FP64 timestep control. Fx/Fy/torque differences from FP64 are
4.22e-5 / 3.50e-5 / 8.25e-7, versus timestep controls
2.10e-3 / 4.38e-3 / 1.64e-4. Loads exclude contact velocity impulses.
These short coarse controls establish no spatial convergence or long-objective AD.

Separate common-input cost windows use five repeats of eight steps per initial
and final anchor, with compilation, video, viewer and AD excluded. Final medians:

| Case | Previous mixed viscosity | FP32 viscosity | FP64 |
|---|---:|---:|---:|
| Tank | 11.586 ms | 11.526 ms | 13.593 ms |
| Moving square | 12.266 ms | 12.299 ms | 16.906 ms |

The untuned R2 candidate added 48 launches and a paired ~1–1.5% regression.
R3 caches the fixed coefficient, removing **40 launches/two steps** while keeping
live controls attached. An additional same-process ABBA control, four rounds of
16-step windows per initial/final anchor, resolves process-order variability.
Final paired medians are **11.555→11.522 ms** for the tank and
**12.079→12.095 ms** for the moving square. Moving final paired changes range
−0.05% to +0.73%; its initial changes range −0.21% to +0.89%. No general
throughput gain follows. The remaining eight extra launches relative to the old
viscosity follow the mixed channel entry casts. Two-step leaf GPU busy sums are
8.058→7.999 ms, with 3,480→3,488 launches. General build-time optimization remains
a separate task; this Python change requires no native source rebuild.

## Evidence and next action

Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-viscosity/2026-11-11-r3`.
Research: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_viscosity_20261111`.
They retain source hashes, exact controls, ordinary wheels, numerical logs,
profiles, cast-element counts, full stage attribution, media and reproduction
scripts. R1 retains the failed guard candidate; R2 retains the guard-preserving untuned
implementation, its paired regression and hardware baselines; R3 is final. All
three have byte-identical saved physical fields and final PNGs on these fixtures.
The earlier sealed pressure traces supply the first two tensor-census columns.
R2/R3 raw Nsight CSVs and exact commands supply the hardware instruction columns.

Next qualify FP32 signed-distance/normal evaluation and body-kinematics/output
interfaces, then remaining loads/finalization and topology/contact. Separately
qualify compensated FP32 replacements for the native double reductions. Each needs
independent primal/VJP/JVP, replay/rebuild/restart and controlled physical checks.
Keep complete-path counts beside scoped reductions so local progress cannot be
mistaken for complete FP32 execution.
