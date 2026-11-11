# FP32 analytic wall preparation and precision audit

11 November 2026. Retain the bounded same-stage reuse change: matched fully native FP32 post-impact cost falls **17.53→15.44 ms/step** (11.9% less time). Both complete 2,000-step square trajectories remain byte-identical to their frozen native controls. This is a scheduling gain; the current FP32 analytic path is still mixed precision and does **not** meet the user's new FP32 execution target.

Research: `warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_boundary_20261111`. Evidence: `warpSPHDevelopment/core/experiments/native-fp32-boundary/2026-11-11-r1`, including source snapshots, committed baseline functions, raw timings/traces, failed harness controls, wheel checks, videos and receipts. Baseline frontend `bf83375b`, boundaries `60c2e92`, Core `02dfc28`, integrators `33df9b9`. No push or main merge.

## What changed

Delta-SPH already computes an analytic wall before free-surface detection. It now supplies that exact stage wall through the detector's existing argument instead of recomputing it after a fresh gravity tensor invalidates the correct cache. Fixed adjacency exposes its exact live kinematics frame; wall preparation reuses it, avoiding a second FP32-to-FP64 query copy and a false Scene-cache miss. Generic providers retain the original fallback.

Reuse is confined to one RHS evaluation. Live query positions, support, body pose/vertices and fields retain their graphs; independent RK stages and changed inputs obtain fresh evaluations. Formulas, channels, closures, search/contact, precision, time/stage/history semantics and numerical guards are unchanged. A maintained regression verifies shared wall/frame identity within each stage and distinct fresh walls across four live RHS evaluations.

## Matched cost and attribution

Same 900-fluid, 0.2-square obstacle case on RTX PRO 6000 Blackwell, fixed dt=.0003, two fresh RHS evaluations, native fluid/search/frontend/boundaries. Five eight-step windows per initial/.24/.42-second frozen input, fresh restoration/CSR construction, synchronized boundaries, warm libraries/plans, no AD/observer/video in timing. Before controls execute exact previous committed function bodies in their original module globals; class identity and unchanged native libraries remain identical. Raw samples and quartiles are retained in `analysis.json`. Blocked before/after order and shared desktop use limit small-effect claims.

| Frozen flow age | FP32 before | FP32 after | FP64 before | FP64 after |
|---|---:|---:|---:|---:|
| Initial | 17.21 | 16.10 | 19.02 | 16.76 |
| .24 s | 16.76 | 15.33 | 19.40 | 17.40 |
| .42 s | 17.53 | 15.44 | 21.64 | 19.29 |

Values are median wall ms/completed step. FP64 post-impact improves 10.9%; the post-change FP64 cost is 24.9% above FP32 on this fully native control. Earlier ~10% gaps involved common Warp fluid and different campaigns. Particle and older Warp walls were not rerun here; their prior comparisons remain frozen.

Separate two-step diagnostic profiles reduce fresh wall evaluations 14→10, kinematics calls 28→10, edge evaluations 28→20, and FP32 leaf GPU kernels 4,294→3,692. FP32 cumulative leaf kernel time falls 12.48→11.01 ms; FP64 falls 34.71→29.89 ms. These are device-busy sums under instrumentation, not uninstrumented step latency or exclusive timing. CPU preparation and thousands of launches hide much of the device precision gap. Inclusive profiler ranges are not added together. Synchronization calls remain 48 in each profile.

## What FP32 currently means, and the new target

User decision: **FP32 execution should contain no FP64 operations, except specific justified internal operations using FP64 or dual-FP32 arithmetic.** A blanket FP64 Scene/frontend is not an accepted implementation of that target. Keep this audit distinct from existing qualified mixed-precision results.

| Current operation | Current FP32-mode arithmetic | Evidence / next action |
|---|---|---|
| Fluid fields/bulk SPH; analytic edge integration and native wall contraction | FP32 | Existing protected/stable kernel and selected product controls remain applicable. |
| Scene vertices/body transforms, support/query preparation and fixed topology | FP64 | Current implementation contract, not proof every operation needs double. Audit predicates/conditioning separately from storage and transforms. |
| Native wall contraction output interface | Promotes FP32 channels to FP64 | Inherited interface; no necessity established by this study. Candidate for eliminating round trips. |
| Frontend continuity, pressure/viscous closures and body loads | FP64, then particle accelerations cast to FP32 | No blanket necessity established. Existing `1e-300` denominator guards cannot simply be copied into FP32: they underflow. Preserve formulas/guard purpose and qualify each precision-specific implementation independently. |
| Polygon contact/cone/directional extreme | FP64 | Current kernels and local AD hard-code double; angle/near-degeneracy sensitivity is documented. A proposed isolated exception needs measured justification and an explicit scope. |
| Legacy raw-FP32 disk/box tables | Rejected/unqualified | Existing restrictions remain; this polygon study does not waive them. |

Trace-derived actual conversion calls over two steps fall from **346→260 FP32-to-FP64** (545,570→401,522 elements), and **246→186 FP64-to-FP32** (257,738→200,042 elements). Counts are calls, not distinct tensors or runtime fractions. Total `_to_copy` counts also contain integer/bool conversions. The audit does not determine the minimum necessary number of conversions; no claim that every remaining promotion is required is justified.

Next implement a bounded genuinely FP32 wall operator, with independent matched all-FP64 controls and complete primal/VJP/JVP before another operator. Then propagate dtype through geometry/topology/contact, isolate justified special arithmetic, and audit complete eager/replay execution for unexpected FP64. Do not weaken accuracy budgets or existing unsupported-precision guards to reach a dtype count.

## Qualification and limits

Both precisions pass all 29 focused CUDA checks: independent directional differences and transpose products, live query/support/vertices/pose, active prescribed/dynamic impact, changed-input replay/rebuild, complete input/Morton restart and cache validity. Active-impact FP32 differences use independent all-FP64 CPU controls at identical rounded FP32 inputs; direct FP32 impact differences remain unresolved at the unchanged budgets. First order and selected topology/branches only.

Both real runs complete 2,000 steps to t=.6 s with unchanged density/velocity/finite guards. All 17 terminal tensor fields and every field in all 201 saved fluid states per precision match the original fully native frozen run byte-for-byte, including signed zeros. Active solver times are 31.15 s FP32 and 36.34 s FP64 (see exact summary for observer-separated timings). VisPy videos decode all 201 frames; final images were inspected. Viewer registration IDs/endpoints are retained. This preserves previous behavior, not physical validation or long-horizon AD; contact velocity impulse remains outside booked pressure/viscous body loads.

Ordinary offline wheels for both changed packages are verified by exact bytes and origins of all four installed packages with Warp module/distribution physically absent. Installed CPU gates pass 28 checks/one CUDA-only skip per precision. CUDA launch freedom, import freedom and installation without Warp are separate gates. No native C++ arithmetic or build-policy changes were made. Separate canonical/installed qualification caches avoid repeated path invalidation during this study; cold/full build cost remains open.
