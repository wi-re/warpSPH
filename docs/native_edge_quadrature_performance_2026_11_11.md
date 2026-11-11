# Cooperative native boundary quadrature

11 November 2026. Follow-up to the [term-parallel group checkpoint](native_edge_group_performance_2026_11_11.md), committed as frontend `3951e3f6` and boundaries `c12bab6`. The user requested committing that checkpoint and continuing analytic-boundary iteration.

[Evidence](../../warpSPHDevelopment/core/experiments/native-edge-quadrature/2026-11-11-r1/README.md) · [retained research](../../warpSPHDevelopment/core/research/native-backend/experiments/native_edge_quadrature_20261111/README.md). No push or numerical-model change.

## Measured target and implementation

A bounded group probe at the common .42 s square-obstacle input found that the stable high-degree tensile group dominated edge cost. For the tank's 1,800 slots/347 active edges, separate-group CUDA-event medians were approximately .305 ms for w2, .046 for cone, .190 for lw2 and .741 for w2p5. The obstacle's 1,800 slots/98 active edges gave .249/.044/.178/.617 ms. These diagnostic intervals include launch gaps and are not additive full-step attributions.

Parallelize quadrature contributions within each selected pair/term using one CUDA block; lane zero adds valid contributions in the existing side/panel/node order. Clenshaw profiles, weights, clipping, arithmetic/precision flags, channel reduction, normalization and selected-branch dual formulas are unchanged. All seven live query/support/endpoint seeds pass through shared storage; rigid pose remains attached through the existing Scene transformation. No force, filter, closure, timestep or stage-history change is introduced.

The scheduling candidate selects stable plans with at least 16 coefficients and 16 nodes, within a 512-contribution bound. Shared storage is at most 33,280 bytes per block for FP64 local duals. Larger valid quadratures retain the existing serial route, with a dedicated product fixture. CPU retains the existing per-group schedule. Plan constants alone are cached; live geometry is evaluated each call.

## Identical-input whole-step cost

Same RTX PRO 6000 Blackwell and original 900-fluid square case: fixed dt=.0003, two fresh RHS evaluations, unchanged analytic free-slip/hydrostatic, diffusion, contact and shifting rules. Initial/.24/.42 s snapshots are shared; the autonomous replay clock resets to zero while physical fields retain their flow age. Five eight-step windows per phase use fresh processes, CSR rebuild followed by ordinary renewal, CUDA synchronization at window boundaries and no observer/video/viewer/export/AD in timing. Compilation and warm-up are excluded.

The before control loads the archived c12bab6 fused library and exact committed Python adapters; all other boundary families use the byte-identical canonical sources. This avoids source-path rebuilds and preserves the actual prior implementation rather than timing a changed emulation. The library, adapters, sources and commands are pinned. All samples and quartiles remain in `analysis.json`; blocked order and desktop contention limit small-effect claims. No exclusive-device claim is made.

Median completed wall ms/step at the common .42 s post-impact input:

| Path | FP32 | FP64 |
|---|---:|---:|
| Committed group path / common Warp fluid | 21.26 | 30.19 |
| Cooperative quadrature / common Warp fluid | 21.25 | 23.47 |
| Cooperative quadrature / native fluid | 17.80 | 21.60 |

FP64 takes 22.3% less whole-step time than the committed group path on this input (1.29× speedup). FP32 is essentially unchanged; no FP32 whole-step gain is claimed. The fully native post-impact medians are 17.80/21.60 ms (FP32/FP64). The earlier pre-group FP64 path cost 61.23 ms and older Warp analytic 43.95 ms in the previous campaign; those are historical context rather than fresh controls in this experiment. Particle walls were not rerun.

![Matched whole-step costs](../../warpSPHDevelopment/core/experiments/native-edge-quadrature/2026-11-11-r1/cost-comparison.png)

A separate two-step FP64 profile contains 28 term launches/10.57 ms, 28 cooperative quadrature launches/3.04 ms and 28 reductions/.073 ms. Total leaf GPU kernel time is 34.82 ms across 3,970 kernels. The prior group profile had 25.27 ms edge/48.01 ms all-kernel totals across a slightly different observed call count (26 term/reduction pairs). Profiling is diagnostic; the uninstrumented matched windows above support the speed result. Inclusive ranges/operator times are not summed, and launch count alone is not the performance criterion.

## Primal, derivative and lifecycle evidence

Both complete 2,000-step square runs reach t=.6 s. All 17 terminal tensor fields and all six fluid fields in every one of 201 saved states per precision match the frozen original native trajectory **byte for byte**, including signed-zero representation. These also match the committed group checkpoint, which passed the same comparison. Guards, source/UID rosters and time/stage semantics are unchanged. VisPy videos fully decode 201 frames each, final frames and the timing figure are visually checked, and viewer run IDs/endpoints are retained.

Direct high-degree w2p5/w4p5 fixtures compare every native primal and local Jacobian byte with the serial route, then check independent per-control central differences and transpose products in FP32/FP64 at existing budgets. The full 26-check CUDA selection passes in each precision, including live pose/vertices/query/support/field controls, active contact, dynamic body loads, changed-input graph replay, rebuild and complete input/Morton restart. Final operator/Scene selection includes the large-quadrature guard and passes 20 checks in each precision.

The installed wheel is checked against exact bytes/origins of all four packages with Warp's module and distribution physically absent. Installed CPU qualification has 27 passes/one CUDA-only skip per precision, exercising direct candidate products, the unchanged CPU Scene path and restart. Native launch freedom, import freedom and no-Warp installation remain separately scoped; common-Warp-fluid comparisons deliberately retain Warp fluid launches.

Existing restrictions remain: raw-FP32 monomial derivatives and full-channel disk/box table accuracy are unqualified; first-order selected topology/branches only; torch.func/higher derivatives, topology changes, general geometry and long physical objectives remain separate. Active-impact FP32 differences use the independent all-FP64 control at identical rounded inputs; direct FP32 trajectory finite differences remain unresolved. Contact velocity impulse remains outside booked pressure/viscous body loads, so no full momentum/energy or inverse-design qualification follows.

## Decision and remaining work

Retain the cooperative CUDA scheduling within its bounded plan selection; retain CPU scheduling and all physical/default/precision guards. The FP64 result is a further gain; FP32 eager throughput needs separate work on remaining preparation, search, contraction and host/launch overhead. Pair-term global scratch still scales with problem size, and large-scene capacity/scaling, broader kernels, CUDA-graph throughput and derivative cost are unmeasured. Full build family scope and source-path invalidation remain open in the performance plan.

Continue bounded profiling/qualification before other consumer extensions; existing IISPH/DFSPH consumers precede ACSPH. Preserve the user's Focus block, frozen oracles and failed controls.
