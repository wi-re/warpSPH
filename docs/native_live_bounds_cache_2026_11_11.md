# Live body bounds cache repair

11 November 2026. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-box-obb/2026-11-11-r1`.
Research: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_box_obb_20261111/r1`.
Baseline: frontend `12b80fc2`, boundaries `1cc5f44`; Core `02dfc282` and Integrators
`33df9b94` are unchanged. This follows the
[typed aggregate/ownership checkpoint](native_fp32_aggregate_2026_11_11.md).

`Body.obb()` keyed a BoxRep only by its object identity, so replacing or modifying
lo/hi could leave stale local bounds. A retained control changes hi from 0.1 to
0.25 and still receives cached hi=0.1. In an actual provider, a query newly within
support remained excluded even though the lowered polygon had rebuilt. Surface
bounds also lacked complete input ownership and fresh-tape handling.

The cache now tracks box bound identities/versions and solid policy, retains its
keyed representations/tensors, and replaces stale entries. Live box/surface
controls and capture compute fresh reductions; no prior tape or eager bounds are
baked into the new evaluation. Shape tensors remain attached. Static geometry
keeps a cache hit; local body bounds, formulas, precisions and stage timing are
unchanged. No C++/CUDA source, compiler flag or native build changed.

The old code fails seven focused CPU controls, with two CUDA-only skips. All seven
pass after repair. Final matrix: **90 CUDA passes per precision; 83 installed CPU
passes / seven CUDA-only skips per precision**, with native import/launch checks
and ordinary offline wheels in the environment where Warp is physically absent.
Installed source bytes/origins are verified. Independent FP32/FP64 primal,
reverse/VJP, forward/JVP, directional-difference and transpose checks cover box and
surface bounds, repeated tapes, version refresh and ownership/release. The actual
candidate update matches a freshly constructed provider exactly. Local changed
bound-buffer CUDA replay passes for both representations. Discrete winning-bound
changes and full aggregate capture with deforming geometry remain separate;
existing topology/recapture restrictions are not bypassed.

The six 1,000-step static-geometry tank/moving-square controls reach t=0.25 with
VisPy/viewer/progress/watchdogs and unchanged guards. Previous FP32/current FP64
match all frozen initial/final/saved snapshots; all reported current-versus-
previous physical metric differences are zero. Complete saved-field byte checks
are retained. The correction is exercised separately by changed-geometry tests;
unchanged static trajectories alone would not prove the repair.

Two-step execution counts are unchanged and independently cross-checked:

| Quantity | Previous | Repaired |
|---|---:|---:|
| FP64-related casts | 178 | 178 |
| Scalar components converted | 134,672 | 134,672 |
| Actual FP64-output ATen arithmetic calls | 218 | 218 |
| GPU launches | 2,438 | 2,438 |
| DADD+DMUL+DFMA executed thread instructions | 4,084,667 | 4,084,667 |

See the aggregate report for dtype-census definitions; double-labelled Python
scalar metadata is not counted as FP64 execution. Hardware arithmetic metrics
exclude conversions/comparisons/transcendentals. Complete FP32 remains open.

Four-round same-process ABBA, 16 accepted steps/window, no observer/video/AD/
compilation: final tank medians 10.4510→10.4478 ms, moving 10.4667→10.4421 ms.
Paired final changes range −0.33% to +0.79% (tank), −0.63% to +1.02% (moving);
initial moving medians rise 10.4209→10.4813 ms. Extra host cache checks have a small
cost within these windows; no speedup is claimed for this correctness repair.
Raw samples and separate-process controls are retained.

Next connect the qualified native FP32 box distance/normal path to the existing
no-penetration impulse, preserving its law, active/pinned policies and exclusion
from booked pressure/viscous loads. Complete active box prescribed/dynamic
products and full restart before tuning. Native sums/topology/search precision,
normal-pressure projection and broader consumers remain explicit later work.
