# Native polygon edge-group performance follow-up

11 November 2026. Bounded follow-up to the [square-obstacle comparison](delta_square_boundary_comparison_2026_11_11.md). Native execution alone did not make the old serial edge evaluator fast. The new path evaluates independent terms of all requested kernel groups in parallel, then reduces each channel in its existing edge-then-value order.

The exact-rational plan compiler, clipping predicates, integral formulas, first-order local duals and precision flags are retained. Continuous positions, support and vertices enter every evaluation directly; body pose reaches them through the existing live local transformation. There is no change to forces, wall closures, timestep, RHS count, contact, stopping guards or precision restrictions. Raw-FP32 monomial derivatives and legacy raw-FP32 disk/box table restrictions remain explicit. Plan preparation caches discrete constants only.

The implementation adds a lazy `fused_edge` C++/CUDA family and replaces the fixed-topology Scene's per-group loop. A separate term kernel and fixed-order reduction expose term-level parallelism; VJP/JVP use the same local analytic dual formulas and the existing selected-branch scatter/gather rules. First-order selected topology/branches remain the scope; higher derivatives, torch.func transforms, changing topology and long physical inverse objectives are not qualified.

[Evidence](../../warpSPHDevelopment/core/experiments/native-edge-groups/2026-11-11-r1/README.md) and [retained research](../../warpSPHDevelopment/core/research/native-backend/experiments/native_edge_groups_20261111/README.md) pin pre-change/current runtime sources, libraries, exact inputs, commands, settings, timings, profiles, videos and failed test collection controls. The prior square study remains sealed.

## CUDA cost

Repeat the original 900-fluid square case on the RTX PRO 6000 Blackwell, with
identical initial/.24/.42 s snapshots, dt=.0003 and two fresh RHS evaluations.
Five eight-step windows per phase run in fresh processes. Warm-up/compilation,
video, viewer, diagnostics, export and AD tapes are excluded. Each window resets
adjacency before ordinary renewal; scalar state and physical fields are common.
For these autonomous fixed walls the replay clock resets to zero while the
common physical fields retain their saved flow age.
Event intervals include launch gaps and are not GPU-busy times. Preserve every
sample, including roughly 50–54 ms FP32/FP64 outliers; blocked ordering and desktop
contention limit small-effect claims. No exclusive-device claim is made.

Median completed wall ms/step at the common .42 s input:

| Geometry / fluid runtime | FP32 | FP64 |
|---|---:|---:|
| Native before / common Warp fluid | 25.03 | 61.23 |
| Native after / common Warp fluid | 21.53 | 30.22 |
| Older Warp polygon / common Warp fluid | 26.82 | 43.95 |
| Native after / native fluid | 17.57 | 28.45 |

On this eager post-impact input, the native shared-fluid path is 2.03× faster
than before in FP64 (50.6% less time) and 14.0% lower in FP32. Compared with the
fresh older Warp analytic control, it takes 31.2% less time in FP64 and 19.7%
less in FP32. Fully native fluid gives 17.57/28.45 ms per step (FP32/FP64).
Initial/.24 s medians and quartiles are retained in `analysis.json`.

This repairs the demonstrated native-versus-Warp analytic slowdown for this
case. It does not establish an analytic-wall advantage over particle walls:
the prior fully native particle controls cost 9.37/15.08 ms per step, measured
in the earlier campaign rather than rerun here. Larger problems, other kernels,
graphs and derivative throughput require their own controls.

![Completed CUDA step costs](../../warpSPHDevelopment/core/experiments/native-edge-groups/2026-11-11-r1/cost-comparison.png)

The separate two-step FP64 profile has 26 term and 26 reduction launches,
25.27 ms total leaf edge-kernel time, and 48.01 ms across all 3,839 leaf GPU
kernels. The retained original profile at the identical input had 112 serial
native edge launches/85.38 ms and 108.73 ms across all leaf kernels. These
instrumented passes diagnose the work; the fresh uninstrumented windows above
support the speed comparison. Inclusive operator/range times are not summed.
The remaining term kernels dominate this new edge cost; small Torch/preparation
operations and wall/search/contraction overhead remain separate targets.

## CPU policy

The term-parallel candidate is independently tested on CPU but is **not the
production CPU dispatch**. One-thread post-impact FP32 medians changed from
90.23 to 92.71 ms, and FP64 from 87.26 to 90.58 ms, with all samples retained.
Extra geometry evaluation and scratch traffic did not earn a CPU speed benefit.
Keep the existing per-group CPU schedule, and enable this scheduling change on
CUDA. Candidate and final-policy source archives are both retained. The final
policy changes a device branch only; the measured CUDA evaluator is unchanged.

## Primal, AD and lifecycle controls

Both complete 2,000-step square runs reach t=.6 s. In **both** precisions all
17 final tensor fields and all six fluid fields in all 201 saved states match
the pre-change native runs byte for byte, including signed-zero representation.
Mass/UID, density/speed/finite guards, stage clocks and wall closures are retained.
VisPy videos decode all 201 frames each; final frames and the timing figure were
visually checked. Both trajectories register with the existing viewer daemon;
IDs/endpoints are retained in `viewer-runs.json`.

Single-group native evaluation remains an oracle for the fused channels.
Numerical controls include default/explicit Chebyshev/mixed routes, selected
channels, inactive slots, degenerate/empty edges, empty groups, seven local
geometry seeds, independent per-control central differences and transpose
products. Actual Scene and short production trajectories also exercise live
query/support, body position/angle/vertices, field controls, prescribed/dynamic
body velocities, nonzero contact and pressure/viscous load/torque. Rebuild,
changed-query/support/pose CUDA replay and complete input/Morton restarts remain
covered at the existing budgets. The active-impact FP32 contract still uses the
independent all-FP64 control at identical rounded inputs; direct FP32 finite
differences remain unqualified rather than being hidden by a relaxed tolerance.

The final installed wheel checks origins and bytes for all four packages, with
Warp's package and distribution physically absent. Native launch freedom,
no-Warp imports and no-Warp installation remain separate scoped evidence; the
shared-Warp-fluid comparison deliberately contains Warp fluid launches.

CUDA: 24 checks pass in each precision before the CPU scheduling decision;
17 operator/Scene checks pass again in each precision with the final policy.
Installed CPU: 24 pass and one CUDA-only check skips in each precision, including
the final wheel's direct fused-candidate products and unchanged CPU Scene path.
The initial test-import, installation auto-build selection and media-directory
filter failures are retained as corrected harness controls.

Booked body loads still exclude the contact velocity impulse, as in the existing
model. These checks do not establish full momentum/energy conservation or remove
the inverse-design energy/work and long-gradient blockers.

## Limits and next work

Scratch storage grows with pairs × active terms, with two scalar term arrays
and seven derivative lanes per array on the live path. Large-scene memory and
performance are not qualified here; bounded workspace/chunking needs its own
unchanged-primal/product controls. CPU multi-thread scaling is also unmeasured.
The new family remains lazy; this is not a fix or speed claim for the slow full
Core/frontend cold build. Broad family discovery, template cost and invalidation
remain in the performance plan.
The installed gate triggered a full 61-translation-unit CPU frontend rebuild
plus linking when source paths changed; its Ninja invocation ended at 75.75 s.
That recipe/log is retained separately from steady-state timings. Explicit CPU
build selection fixes the initial validation-harness auto-CUDA setup failure;
it is not a maintained dispatch or build-policy change.

Retain this CUDA change and the existing CPU schedule. Next reduce the remaining
measured analytic cost with the same primal/VJP/JVP gates and frozen controls;
qualify other existing consumers before ACSPH. The user's Focus block is unchanged.
No commit, push, new numerical default or physics stabilization was made.
