# Source-typed native search for FP32 analytic delta-SPH

12 November 2026. Existing native nonperiodic polygon-box consumer; no wall-model change.

The compact index previously stored grid bounds/width and support maxima in
double even for float inputs. Its FP32 coordinate calculation consequently
widened positions. Grid real storage, CPU/CUDA support maxima, cell padding,
coordinate/wrapping arithmetic and integer-coordinate conversion now follow the
problem precision. No converted grid cache, paired floats or detached controls
were added. Exact membership still uses the existing scalar minimum-image
predicate and strict cutoff; sorted original IDs, collisions, sparse allocation,
underflow coarsening and conservative padding/support bounds remain.

The private retained-index descriptor is version 2: 13 exact int64 CPU values
plus eight real CPU values in the geometry dtype. It no longer allocates a
21-double descriptor. Whole checkpoints rebuild ordinary index storage; old
private descriptors must be rebuilt. Public C++ `SearchStatistics` retains its
legacy double-valued diagnostic return fields, widening two scalar statistics
only when exported. Search arithmetic does not consume that diagnostic output.
Host Python configuration scalars are separate from device/tensor arithmetic.

A redundant readiness-event wait on the producer stream prevented direct capture.
That stream now relies on FIFO ordering; cross-stream users retain the event
wait and storage recording. The selected replay test warms/builds/captures on one
caller-owned stream and updates query buffers. This is not arbitrary cross-stream
capture or changing-topology capture support.

| Common two-step moving-square fixture | Previous | Current |
|---|---:|---:|
| FP32↔FP64 tensor casts | 0 | 0 |
| FP64-output ATen arithmetic | 0 | 0 |
| Leaf CUDA launches | 2,070 | 2,070 |
| Double add/multiply/FMA thread instructions | 314,880 | 0 |
| Profiler FP64 instruction class | not collected | 0 |

Static disassembly finds no FP64 arithmetic, comparisons, conversions or
transcendentals in **19 FP32 search kernels**, including support reductions.
An additional audit matches all **28 native kernel families** actually launched.
It finds **20 possible FP64 conversion sites and 15 double additions** in three
density/velocity/pressure families. These are static sites, not executed totals:
normal density/velocity parameter fields are still stored as double in their row
payload, and existing guarded nonfinite/overflow replay remains wider. The next
bounded change is source-typed row parameters. Do not infer zero native
conversions from the zero arithmetic counter. The generic conversion counter is
82,602,680 thread instructions across integer/float widths; it is not an FP64
conversion count. The FP32 target is not yet complete.

CUDA primal/VJP/JVP/independent differences/transposes and selected real-trajectory
replay/rebuild/full restart gates pass **698 FP32 / 721 FP64**, with 26 / 3 skips
out of 724. Installed CPU without Warp passes **676 / 699**, with 48 / 25 skips.
Core precision/reuse tests pass 13 + one CUDA skip on CPU and 14 on CUDA. Three
additional chunk ownership/checkpoint/consumer tests pass on each device. Their
existing chunked-AD rejection is preserved. Standalone CPU and CUDA each pass the
existing 1,260-case all-pairs matrix plus reuse, collisions, sparse and underflow
controls. Normal tolerances/guards and Core quotient/spectrum precision fixes
are unchanged. Launch freedom, import freedom and no-Warp installation are
separate checks. No extended distributed or long inverse claim follows.

Four 1,000-step hydrostatic/moving-square controls reproduce the previous fields
and loads, retain zero mass drift and the density/velocity/penetration guards.
All four VisPy videos decode 101 frames; checkpoint images match. This is
reproduction evidence, not an FP64 bitwise accuracy requirement. FP32 cost medians
at initial/final anchors are 10.37/10.23 ms tank and 9.51/9.48 ms moving, versus
10.18/10.02 and 9.53/9.37 ms with previous search. Mixed small changes do not
establish a whole-step speed gain. FP64 costs 13.62/13.85 and 17.00/17.04 ms.

Core affected-owner rebuilds took 1.72 s CPU / 7.73 s CUDA in copied caches.
The shared grid header also invalidated **52 frontend objects**; that dependent
rebuild took **756.95 s**, including a 431.47 s diffusion unit. These are observed
incremental timings with some concurrent host compilation, not matched full cold
build measurements. The next build target is separating integer grid keys and
scalar checks from the real grid descriptor. Runtime and build cost remain
separate; full build/startup/scaling work remains open.

Evidence and exact sources/libraries/settings:
`warpSPHDevelopment/core/experiments/native-fp32-search-source/2026-11-12-r1`.
Research: `core/research/native-backend/experiments/native_fp32_search_source_20261112/r1`.
Legacy raw-FP32 disk/box-table limits and other geometry/derivative restrictions
are unchanged. No stabilization, force, filter or wall closure was introduced.
