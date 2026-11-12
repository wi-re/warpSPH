# FP32 box geometry at its source

12 November 2026. Qualified native nonperiodic polygon-box delta-SPH route.

`BoxRep`, `Body` and an explicit unconditioned `SurfaceRep` accept source
precision. The qualified FP32 case factories construct bounds, rigid fields and
box vertices directly in FP32. Previously the constructors forced FP64 and the
consumer converted them back. No conversion cache was added. Live bounds still
rebuild attached vertices; wider live bounds and angles preserve promotion.
Default FP64 constructors and other geometry precision policies remain intact.

| Same two-step moving-square fixture | Previous | Current |
|---|---:|---:|
| Actual FP32→FP64 tensor casts | 0 | 0 |
| Actual FP64→FP32 tensor calls / components | 88 / 272 | 0 / 0 |
| FP64-output ATen arithmetic | 0 | 0 |
| GPU leaf launches | 2,158 | 2,070 |
| Double add/multiply/FMA thread instructions | 314,880 | 314,880 |

All remaining counted double arithmetic is in Core search coordinates. These
hardware units exclude conversions, comparisons and transcendentals. Host Python
configuration scalars are separate from tensor/device arithmetic. This census
covers the selected steady-state fixture; it does not certify every API or route.
Cold typed box/body/topology construction also passes an actual tensor-dtype audit.
Search index construction and its double grid descriptor remain to be converted
at source, rather than hidden with cached conversions.

CUDA gates: **698 FP32 / 721 FP64 passed**, with 26 / 3 declared skips out of
724. Installed CPU without Warp: **676 / 699 passed**, with 48 / 25 skips.
These include unchanged independent all-FP64 directional differences, transpose
products, graph replay, rebuild and complete restart controls. Frozen reference
geometry is explicitly cast to the all-FP64 control dtype; no tolerance or runtime
guard changed. Native launch freedom, import freedom and no-Warp installation
remain separate checks. All 281 frontend/boundary native files are unchanged;
this Python source change adds no native rebuild requirement.

Four 1,000-step tank/moving-square controls reproduce the preceding fields and
loads, with zero mass drift and retained penetration/density/velocity guards.
Both precisions use the same inputs, closures and stage timing. All four VisPy
videos decode 101 frames and checkpoint images match. This reproduction is not
an FP64 bitwise accuracy requirement. Existing physical FP32 error floors remain.
Separate-process cost medians (initial/final anchors) are 9.97/9.93 ms tank and
9.50/9.30 ms moving FP32, versus 10.29/10.12 and 9.60/9.58 ms with old source
geometry. This small noisy comparison is not a broad throughput claim; FP64
controls cost 13.86/13.86 and 16.99/17.00 ms. Geometry launch removal is directly
measured; full build time and workload scaling remain separate work.

No wall law, stabilizing force/filter, paired arithmetic, precision guard or
legacy raw-FP32 disk/box-table restriction changed. Automatic selection excludes
periodic and non-box analytic scenes. First-order selected-topology scope and
existing aggregate capture/AD restrictions remain.

Frozen sources, wheel receipts, counters, physical controls and detailed report:
`warpSPHDevelopment/core/experiments/native-fp32-geometry-source/2026-11-12-r1`.
Research drivers: `core/research/native-backend/experiments/native_fp32_geometry_source_20261112/r1`.
