# Ordinary FP32 analytic body loads

12 November 2026. Follow-up to the [fluid pressure reduction](native_ordinary_pressure_2026_11_12.md).

`wallLoads` now computes reaction force `-m a` and torque `(x-center) × (-m a)`
with ordinary arithmetic and reductions in the promoted input dtype. The qualified
native polygon stage uses FP32 when all inputs are FP32. Wider live fields or body
centers promote the calculation; other geometry routes and other storage precisions
retain protected FP64 computation. No compensated accumulator was introduced.
Pressure and viscous loads remain separate. Body ownership, moment origin, fresh
stage timing and the exclusion of contact velocity impulses are unchanged.
Query positions, mass, acceleration and body centers stay live in reverse and
forward AD; acceleration carries the existing support/geometry derivatives.

Independent scalar equations, directional differences, VJP/JVP transpose products,
translation/moment-origin identities and changed-input CUDA capture pass. Existing
short live dynamic-body/contact trajectories, rebuild/replay and complete input/Morton
restart checks also pass. FP64 reaction assertions retain their existing precision;
FP32 checks compare the exact storage-dtype reduction and an independent FP64 moment
balance with a roundoff envelope. An obsolete requirement for an FP64 output tensor
was removed. Normal physical/AD budgets, runtime guards, Core precision fixes and
legacy raw-FP32 disk/box-table restrictions remain unchanged.

The selected 714-case gates pass: **688 FP32 / 711 FP64 on CUDA** (26 / 3
skips) and **668 / 691 installed CPU without Warp** (46 / 23 skips). The final
source also passes 19 focused CUDA load/impact/restart checks.

Two 1000-step controls use the same frozen rounded fields, hydrostatic tank and
prescribed moving square, with matched all-FP64 and half-timestep controls. All
density/speed/penetration guards pass, with zero mass drift. Moving load component
RMS changes by `4.21e-9` from the previous FP32 loads; current FP32 versus FP64 is
`2.44e-5`, compared with a `2.99e-3` FP64 timestep effect. Tank support ratio changes
by `5.76e-8`; its existing FP32 flow/pressure floor remains. Prescribed-body particle
fields reproduce the preceding trajectories; this is a reproduction check, not
an FP64 bitwise accuracy target. Dynamic bodies are qualified by the short AD and
restart controls, not by these prescribed long runs. All four new trajectories
have VisPy videos and viewer registrations; decoded frames were checked visually.

The common two-step moving-square fixture now has **zero FP64 Torch arithmetic**
and zero double instructions in load bookkeeping. Total double add/multiply/FMA
thread instructions decrease **1,751,952→1,555,376 (11.2%)**, with **2,250→2,222**
leaf kernels. Remaining counts: fixed topology **1,240,496**, search **314,880**;
scoped fluid rows also count zero. These hardware counts exclude conversions,
comparisons and transcendental instructions and count FMA as one instruction.

| Actual tensor conversions | Previous calls / components | Current calls / components |
|---|---:|---:|
| FP32→FP64 | 56 / 88,336 | 32 / 46,080 |
| FP64→FP32 | 120 / 30,992 | 120 / 30,992 |
| Total | 176 / 119,328 | 152 / 77,072 |

Actual bool→FP64 casts are zero. Python scalar metadata is excluded. Native
machine-level conversions are separate from these Torch tensor casts.

Matched full-stage GPU ABBA changes stay within about ±0.5%; this is **no demonstrated
whole-step speed gain**. At two bodies / 960 rows, isolated no-grad load calls
fall from **0.0498→0.0392 ms on CPU** and **0.0953→0.0748 ms on CUDA** (about
21%); VJP/JVP calls also improve. These are host-driven Torch operator timings,
not pure device-kernel throughput. Detailed measurements are in the evidence report. Observed solver
ms/step / total seconds: tank FP32 **10.617 / 11.738**, FP64 **13.818 / 14.918**;
moving FP32 **9.957 / 11.156**, FP64 **17.091 / 18.290**. These video trajectory
observations are separate from the isolated performance windows.

This change is Python-only. Existing native library hashes and all 219 installed
native source files are unchanged; no native rebuild is necessary. Offline wheel
installation, cache reuse, native execution and import freedom are checked
separately in the private environment without Warp. Full cold-build cost remains
open; the prior pressure-owner partition is retained.

Scope remains first-order selected fixed-topology consumers. This does not qualify
all closures/geometries, long inverse objectives or general higher-order/torch.func
AD. Next convert qualified topology/search work individually, preserving Core
precision fixes and documented predicate restrictions.

Detailed scripts, receipts, failed screening assertions, source/library hashes,
metrics and videos: [evidence report](/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-fp32-loads/2026-11-12-r1/REPORT.md).
