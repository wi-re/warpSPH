# FP32 native density/velocity parameter payload

12 November 2026. Qualified 2D native polygon-box delta-SPH route.

The density/velocity row used a shared `Parameters` struct with double-valued
rho0, c0, alpha, cs and nu, even for float tensors. Each pair narrowed the fields
before using them. The row now owns `DensityParameters<T>` constructed in the
host dispatch, so its device fields already have the tensor precision. The shared
velocity formula accepts either typed or legacy parameter records. No formula,
reduction schedule, wall closure, stage timing or control attachment changed.
This is a typed launch payload, not a cache of converted values.

Torch's scalar-list binding supplies host doubles. Five configuration scalars
still narrow explicitly at host ingress when constructing each FP32 launch
payload; this does not claim zero host configuration conversions. No double
parameter fields are copied into the FP32 density/velocity row. Kernel width
and normalization already use typed row fields. Other legacy operator records,
explicit wider inputs and Core precision fixes retain their declared policies.

| Same two-step moving-square fixture | Previous | Current |
|---|---:|---:|
| Actual FP32↔FP64 tensor casts | 0 | 0 |
| Fluid-row conversion thread instructions | 938,568 | 0 |
| Double add/multiply/FMA thread instructions | 0 | 0 |
| Profiler FP64 instruction class | 0 | 0 |
| Leaf launches | 2,070 | 2,070 |

Disassembly matches all **28** actually launched native kernel families. The
parameter change removes **10 static FP64→FP32 narrowing sites**. Remaining wide
sites are **10 data conversions + 15 additions** in the three pre-existing
nonfinite/overflow replay branches; their wider additions are not executed in
the controlled fixture. Source control flow returns from the ordinary finite
FP32 reduction before those branches. The complete measured fluid-row conversion
count is now zero. All other kernel-family conversion totals are unchanged.
The whole conversion class falls 82,602,680→81,664,112, including integer/float
width changes; that remaining total must not be labelled FP64 conversions.
Earlier source-typed geometry/search work removed all tensor precision casts
and the remaining 314,880 double arithmetic thread instructions. No wide source
cache was introduced. This qualifies the declared normal device/tensor path,
not every scheme, geometry, exceptional input, AD product or host operation.

Full CUDA primal/VJP/JVP, independent all-FP64 directional differences and
transpose products, selected trajectory replay, rebuild and complete restart:
**698 FP32 / 721 FP64 passed**, with unchanged 26 / 3 skips out of 724.
Installed CPU without Warp: **676 / 699 passed**, with unchanged 48 / 25 skips.
Launch freedom, import freedom and installation without Warp are separate
checks. No tolerance, nonfinite category, derivative restriction or runtime
guard changed. The existing exceptional row replay remains explicit. Other
dimensions' accumulation policies and legacy raw-FP32 disk/box-table limits are
unchanged. No paired arithmetic, stabilization, filter or force was added.

Four 1000-step hydrostatic/moving-square FP32/FP64 trajectories reproduce the
preceding fields and loads, retain zero mass drift and all density/velocity/
penetration guards. Both controls retain matched FP64 and half-dt comparisons;
existing FP32 error floors remain. All four VisPy videos decode 101 frames and
checkpoint images match. Reproduction is not an FP64 bitwise accuracy target.
FP32 cost medians at initial/final anchors are 10.10/9.98 ms tank and 9.41/9.44 ms
moving, versus 9.99/10.00 and 9.71/9.54 ms with previous payloads. These small,
mixed separate-process changes are not a broad speed claim. FP64 costs
13.66/13.54 and 16.87/16.91 ms. Performance windows were isolated from builds,
profiles and video; behavior runs retain progress, watchdogs and viewer output.

Only the delta diffusion owner changed: CPU compilation 13.60 s; CUDA 349.76 s,
plus 13.55 s CUDA-enabled host compilation. Its long compile remains a build-cost
target. Core/boundary sources and libraries are unchanged. The preceding shared
search-header change required 52 frontend rebuilds / 756.95 s; separate integer
key/check dependencies next. These are observed owner timings, not matched full
cold-build measurements. Full build/startup and larger-workload scaling remain.

Evidence: `warpSPHDevelopment/core/experiments/native-fp32-row-parameters/2026-11-12-r1`.
Research: `core/research/native-backend/experiments/native_fp32_row_parameters_20261112/r1`.
