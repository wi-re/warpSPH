# Isolate real grid headers from frontend operators

12 November 2026. Build dependency change; formulas and numerical policy unchanged.

The frontend borrowed-grid helper included Core's full real grid descriptor just
to use integer keys and a scalar finite check. A precision edit therefore
invalidated 52 unrelated frontend objects. Core now exposes `math/gridKeys.h`
with an integer-only `GridShape` and the same uint32 prime/full int64 Cartesian
key formulas, plus `math/finite.h` with the unchanged typed finite predicate.
`math/grid.h` consumes both for native coordinate evaluation. The frontend uses
the lightweight helpers and integer shape without importing real bounds, width
or support storage. Its borrowed-grid rounding/wrapping contract is unchanged.

| Compiler dependency records across 107 frontend objects | Before | After |
|---|---:|---:|
| Depend on `math/grid.h` / `dataTypes/compactHash.h` | 52 | 0 |
| Depend on integer keys and typed finite helpers | via real header | 52 |

This removes frontend invalidation from future real-grid edits. Integer-key or
finite-predicate changes still correctly invalidate their users. The one-time
adoption rebuilt 52 owners in **767.16 s**; the preceding broad rebuild took
756.95 s. There is no full cold-build speedup claim. Core affected-owner rebuilds
took **1.47 s CPU / 6.78 s CUDA**. The monolithic diffusion CUDA owner still took
444.99 s with four concurrent compiles (349.76 s previously isolated); split
owner compilation and cold/startup cost remain open. These are observed owner
and dependency measurements, not a matched global build benchmark.

CPU and CUDA each pass the existing **1260-case standalone** neighbour oracle
plus collisions, periodic masks, reuse, sparse and underflow controls. Core
retained precision/reuse/chunk/restart checks pass **16 + one skip CPU / 17 CUDA**,
with one declared distributed case deselected per device. No distributed claim.
Full analytic primal/VJP/JVP, independent directional differences/transposes,
selected graph replay, rebuild and complete restart: **698 FP32 / 721 FP64 CUDA**,
with unchanged 26 / 3 skips out of 724. Installed CPU without Warp: **676 / 699**,
with unchanged 48 / 25 skips. Both new headers are present in the installed Core
wheel; all package origins and wheel bytes are checked. Native launch freedom,
import freedom and installation without Warp remain separate checks.

Four 1000-step tank/moving-square controls reproduce the previous FP32/FP64 fields
and loads; mass drift is zero and density/velocity/penetration guards remain.
All four VisPy videos decode 101 frames and checkpoint images match. The common
two-step fixture retains 2070 launches, zero tensor precision casts / FP64-output
ATen arithmetic, zero measured double arithmetic / FP64 instruction class and
zero fluid-row conversion instructions. The full 28-family native disassembly
retains the same 10 conversion + 15 addition sites only in explicit guarded
nonfinite/overflow replay. Ordinary FP32 paths, host scalar ingress, explicit
wider inputs, Core precision fixes and legacy raw-FP32 table restrictions keep
their previously qualified policies. No paired arithmetic, wall law or timestep
choice changed. No tolerance or derivative guard was relaxed.

Separate-process initial/final cost medians are 10.26/10.15 ms tank FP32 and
9.58/9.50 ms moving FP32, versus 10.04/10.02 and 9.82/9.94 ms before. Mixed small
changes are not a general runtime speed claim. FP64 controls cost 14.01/13.77 ms
and 16.96/17.00 ms. Performance windows are isolated from builds/profiles/video;
behavior runs retain progress, watchdogs and viewer registration.

Evidence: `warpSPHDevelopment/core/experiments/native-grid-header-scope/2026-11-12-r1`.
Research: `core/research/native-backend/experiments/native_grid_header_scope_20261112/r1`.
The remaining higher-precision replay/AD exceptions are explicit contracts; their
presence does not justify returning normal calculations to double precision.
Existing consumer extension work remains in the main native integration plan.
