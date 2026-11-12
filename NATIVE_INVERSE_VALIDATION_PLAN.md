# Native inverse simulation — status and blockers

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).
[Continuation guide](NATIVE_INVERSE_VALIDATION_HANDOFF.md).
Code is integrated in common local mains; no optimizer or worker is pending.

## Current evidence

| Study | Qualified | Unresolved / next requirement |
|---|---|---|
| I0–I3 CompSPH inverse tasks | Selected-branch public trajectories, independent position/mass/gamma directions, separate constrained synthetic recovery and scaling | Not unconstrained joint identification, automatic timestep AD or universal long-horizon gradients. |
| I6 gamma forward/reverse | Matched 200-update objectives/curves and held-out flow; FP64 scalar GN recovers in five updates | FP32 GN stalls near 1e−9; occupied-device timings are not idle-hardware rankings. |
| I4/I5 fixed/moving obstacle | Sampled-wall pose/checkpoint AD and bounded prescribed-motion work feasibility | Physical dissipation/maximum-placement optimization blocked; fixed placement before motion remains the order. |
| I7 obstacle recovery | Coarse FP64 recovery, early FP32 fitting and 8,100-fluid/H1,200 capacity | Fine BFGS stalls, GN reaches pose resolution, three full-trajectory criteria fail; native forward robustness/energy closure remain open. |
| I8 analytic square baffle | Fixed geometry, delayed-contact controls through 0.60 s, half-dt/finer/no-baffle controls; matched Warp/native analytic FP64 trajectories agree closely | Short polygon pose/contact AD is implemented. Square comparison retains FP32 endpoint sensitivity, local particle failures and band dependence. Long objectives and pressure/continuity/energy/refinement issues still prevent physical design claims. |
| I9 many-control adjoint | 144 controls, 16,384 particles/H8,192; 128 chunks replay bitwise; local actions and VJP/JVP products pass | Independent long directional differences fail about 100%; no optimization started. Stable aggregate values do not qualify the gradient. |
| I10 conditioning assessment | Literature and common-state diagnostics support conditioning/rounding/branch sensitivity as a hypothesis | Not a physical-chaos proof, universal AD-correctness claim or qualification of shadowing methods here. |
| I11 Quartz design | Proposed learned known-operator coefficients/limiting and pressure finite-iteration initialization | No training started. Trainability, physical behavior and resolution transfer take priority; no speedup target. Pin Quartz's actual dirty source before any integration. |

I9 capacity: forward 39.77 s, one JVP 158.34 s, adjoint 425.57 s and 9.55 GB
additional peak Torch allocation in a co-run observation. Half-dt score changes
−0.01169% while terminal velocity changes 6.270%. These do not establish useful
long gradients or continuum convergence. Independent checks, not orchestrator
exit status, determine scientific success.

## Immediate follow-up

User priority is [analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
The [first polygon slice](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_boundary_ad_2026_11_11.md) repairs I8's original fixed-topology, edge, contraction and contact rejections. Retain the
failed frozen preflight as historical evidence. Extend live query/support and rigid-pose
VJP/JVP first, then wall contractions, distance/normal/contact and shifting, then
real steps and integrated objectives. Do not detach geometry to bypass rejection.
Keep primal, reverse and forward validation together for each changed operator.

The I7 forward mismatch requires common-input native/Warp/independent comparisons
near the first amplification around steps 552–558, including topology, mDBC,
pressure/continuity, surface/contact and work terms. A mixed native-search/Warp
control has an unqualified int64/int32 adapter; do not treat it as a valid oracle.
For I9, establish a usable horizon/precision and independently checked derivatives
before long optimization. No tolerance widening, clipping or detached checkpoint
is an accepted repair. These scientific blockers remain after boundary AD work.

## Physical objectives and derivative semantics

Account for gravitational/internal/compressibility energy, viscous dissipation
and wall/actuator work. Low kinetic energy alone is not physical dissipation.
Constrain mass, overlap, gamma and motion so the optimizer cannot exploit defects.
Preserve actual timestep semantics, selected discrete branches and all continuous
state/history through exact replay. Root-initializer gradients are zero; finite
iterations have a different contract. Large implicit-pressure adjoints require
verified nullspaces, restrictions and transpose solves beyond the tiny adapter.

## Reports and reproduction

- [Inverse foundations](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_inverse_validation_2026_11_10.md),
  [gamma comparison](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_gamma_jvp_comparison_2026_11_10.md).
- [Obstacle study](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_obstacle_ad_2026_11_10.md),
  [analytic baffle](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_baffle_ad_2026_11_10.md).
- [Long adjoint](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_long_adjoint_2026_11_10.md),
  [sensitivity assessment](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_chaotic_sensitivity_2026_11_10.md),
  [Quartz proposals](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_quartz_solver_loop_design_2026_11_10.md).

Exact scripts, arguments, runtime/library pins, failed controls, video and sealed
receipts are linked from those reports and retained externally. Never overwrite
or rerun their finalizers. [Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior text at frontend Git `f3bbca40`.
