# Delta-SPH obstacle optimization: JVP, adjoints and scaling

10 November 2026 — I7 bounded qualification. The runnable fixed-placement task now compares reverse discrete adjoints, streaming native JVPs and scalar JVP Gauss–Newton. Controlled pose recovery succeeds, and execution fits 8,100 fluid / 24,228 total particles through 1,200 steps. Reliable full-contact inverse optimization and physical maximum-dissipation design remain blocked. No maintained package arithmetic, defaults or tolerances changed.

## Problem and derivative contract

This uses the actual public delta-SPH/mDBC scheme and package symplecticEuler with two fresh RHS evaluations, native search, fixed timesteps and the existing dam-break settings: unit height, width 2, fill ratio .5, fluid width .25, Wendland2, n_h=4, Mach target .1. A sampled free-slip circle of radius .12 rests on the floor. Its nominal sampling center is x=-.32; sampled COM can differ slightly. One live horizontal translation is optimized. Rest/ghost stencils are fixed per resolution, while continuous positions, normals, volumes and geometry dependencies remain live through the public operators.

The target is a native trajectory at a known pose, not a Warp reference gradient. Initial fluid fields and physical parameters remain fixed. Only fluid observations enter the residual:

```
x(theta) = -0.32 + 0.02 theta,  theta in [-2, 0.25]
r = concat(sqrt(m/M) (X-X*), sqrt(m/M) (V-V*)/sqrt(9.81),
           sqrt(m/M) (rho-rho*)/rho0)
L = 0.5 r^T r
```

Positions use the unit height as length scale. Wall coordinates and pose labels are excluded. Arithmetic is rounded in the selected dtype; the FP32 target is x=-0.3199999928474426. Pose errors below refer to that rounded target. This is a synthetic sampled rigid-pose inverse task, not continuum shape differentiation.

Reverse mode differentiates the finite timestep algorithm by backpropagation; JVP streams its forward tangent under no_grad and forms the loss gradient r dot J. Neither is an implicit converged-root or continuous-time contact adjoint. Neighbor membership, limiter/fallback/surface/contact/floor selections use selected branches. Each trial starts fresh search; timestep, retry/guard and optimizer decisions are controls. Existing singular/nonsmooth owner conventions are preserved. Frozen topology does not detach continuous geometry.

Checkpointed reverse uses chunks of 20, all 17 accepted Tensor fields, body poses and immutable discrete Verlet metadata, with independent output clones. Selected CPU/CUDA FP32/FP64 accepted fields match direct replay bitwise. JVP retains no reverse history. The guarded research loop does not support whole-trajectory CUDA graph capture; unchanged changed-input pose/operator graph gates remain separate inherited evidence.

## Optimization outcomes

Both modes use identical bounded scalar inverse-BFGS/Armijo settings and exact matched initial/target Tensor arrays. Gauss–Newton is a separate JVP-only optimizer using the complete residual column J^T J, with the same bounds and line-search validity checks. Declared loss goals are 1e-16 FP64 and 1e-12 FP32; none were relaxed.

| Case | Outcome | JVP / reverse optimization loop |
| --- | --- | --- |
| FP64, 400 fluid × 200 steps, t=.101 | Both recover x≈-.3200000000176113 in 11 derivative evaluations/10 accepted updates; loss≈8.45e-21. Maximum paired pose difference 6.66e-16 m. Held-out 300 step loss 1.06e-19. | 238.14 /597.16 s |
| FP32, 900 × 80 early steps, t=.0269 | Both reach the observation goal after 14 evaluations at ~48.49 um pose error. Loss 5.864e-13; 800 step held-out loss .001668. This does not establish accurate long-flow prediction. | 60.73 /125.15 s |
| FP32, 900 × 800, t=.269 | Both stall after 6 evaluations at wrong x=-.3331902623; loss .008414→.003615 while pose error increases. | 331.18 /673.22 s |
| FP32, 8100 × 1200, t=.1346, coarse estimate as start | Both BFGS runs stall after 5 evaluations at x=-.3196128011; loss .001885→.0005771, but pose error 48.49→387.19 um. | 496.37 /924.37 s |

Fine Gauss–Newton accepts one update, reducing loss to .00118477, then stops after 2 evaluations in 138.72 s. Its first J^T J is 7.1293e6; the next is 1.3725e5. Neighbouring representable FP32 poses give worse loss; further backtracking rounds to the same pose. Best pose error remains ~48.28 um. Status is `no_representable_step`, not convergence; the 100-update cap was not reached. More identical updates cannot resolve that line-search failure.

Loss reduction alone is not parameter recovery or a physical dissipation optimum. Matched derivative modes follow the same successful or failed BFGS paths to rounding; changing the AD mode did not cure these objectives.

## Derivative evidence and unmet criteria

CPU FP32/FP64 and CUDA FP32/FP64 selections pass weighted VJP/JVP checks and exact 17-field checkpoint replay. Representative errors: CPU loss/weighted products 1.20e-7 / 3.32e-7 FP32 and 1.12e-16 / 2.48e-16 FP64; CUDA 900 × 800 loss/weighted products 8.14e-6 / 1.81e-7 FP32 and 7.45e-15 / 1.85e-15 FP64. Fine 8100 × 1200 loss-gradient product error is 1.03e-6.

Independent FP64 full-field differences reach 5.15e-9 on CPU and 8.05e-8 in the smaller CUDA case. At 900 × 800, scalar loss differences pass at 4.47e-7 relative, but the full-column criterion 5e-6 is **not met**: best two-point error 9.45e-6, best fourth-order error 1.065e-5. Coarser differences cross branches; finer ones become noisy. At 2025 × 1200, final column norms are ~2.20e7 FP32/~1.01e10 FP64 and tested full FP64 differences do not resolve the final column. These trajectories have different rounded inputs/paths and are not direct precision oracles.

Saved growth states allow independent normalized public-timestep audits at steps 740 / 920 / 1060. All saved continuous directions plus pose are scaled together; fresh search is used. Best full-field errors are 7.03e-11 / 3.07e-10 / 2.61e-10. No inaccurate local differential was found in these three checks. This supports the local actions, not independent qualification of the entire retained trajectory column. Severe composition/branch/rounding sensitivity is supported by the observations; its responsible primal terms are not isolated.

`qualification-checks-r3.json` retains all 43 run-summary checks, six exact paired-input groups and local audits. Three long independent-difference controls remain failed criteria. The checker exits nonzero; there are no xfails or tolerance changes.

## Compute and memory

Repeated matched-state CUDA measurements use three samples after one warmup. Timings are synchronized wall time; memory is **additional peak Torch allocation**, not total device/process memory. Case/target creation, final best verification and recording are excluded; every-step research density/velocity guards and their host synchronizations are included.

| Repeated case | JVP seconds | Reverse seconds | JVP GB | Reverse GB | Reverse policy |
| --- | ---: | ---: | ---: | ---: | --- |
| FP32, 900 × 800 | 27.879 | 84.449 | .084 | 2.786 | checkpoint 20 |
| FP64, 400 × 200 | 18.118 | 46.581 | .085 | 12.580 | direct, no checkpoint |

FP32 ranges are 27.868–28.618 s JVP and 84.211–84.511 s reverse. FP64 direct ranges are 18.100–18.197 s and 46.522–46.630 s. JVP's advantage with one parameter persists without checkpointing. Sampled benchmark windows show no other active compute peer; desktop/between-sample activity is not excluded and no exclusive-device certificate is claimed. Other study phases did observe transient peer activity.

| FP32 capacity sample | Total particles | End time | JVP / reverse seconds | JVP / reverse GB |
| --- | ---: | ---: | ---: | ---: |
| 900 fluid × 400 steps | 5782 | .1346 | 14.33 /41.99 | .084 /2.376 |
| 2025 × 1200 | 9475 | .2692 | 42.05 /124.34 | .134 /5.221 |
| 3600 × 800 | 13778 | .1346 | 28.20 /83.11 | .190 /6.440 |
| 8100 × 1200 | 24228 | .1346 | 43.18 /128.79 | .342 /13.637 |

These are single capacity samples, not repeated rankings. At 900 fluid, JVP allocation stays near 84 MB at 400 / 800 steps; reverse grows with checkpoint/search state. Measured time tracks step count much more than particle count in this ladder (~35 ms/step JVP, ~105 ms/step reverse), indicating significant launch/host/guard overhead at these sizes. No kernel-count or broad tuning campaign was performed. JVP cost grows with independent design directions; this one-parameter result is not a general many-parameter ranking.

## Forward limits and reference control

| Native FP32 target | Stop | Unchanged guard |
| --- | --- | --- |
| 3600 fluid/13778 total, H1600 | step 1230, t=.2069756654 | rho_min=.4858349; vmax 7.2922 |
| 900 fluid, H1200 | step 1141, t=.3839987549 | rho_min=.4959541; vmax 8.2214 |

The long 8100 × 2400 target and fixed 900 × 1600 extension were not run after preceding failures. Shorter 8100 × 1200 capacity is a different, earlier physical window.

The full Warp 3600 × 1600 control completes its density/velocity guards, with minimum density .6747 and peak speed 15.38. This is not physical validation. Fourteen saved initial Tensor fields and dt match native exactly. Maximum velocity differences are 1.40e-9 at step 6 and 1.81e-5 at 480, then exceed 1e-3 at common step 558, t=.0938963; by 1200 the maximum is 8.16 m/s. A position jump appears by 576, t=.0969252. Late Warp agreement is not an independent equation oracle. Both videos show isolated fast/ejected particles around the obstacle/front; native density failure occurs in that developed flow.

The reference uses its supported Warp search/int32 route; native uses native search/int64, so ordering is a confound. An attempted mixed native-search/Warp-operator control raises an int64/int32 StateBundle interface error. That configuration remains unqualified here and was not repaired; it is not a physical failure. The complete Warp control has a fresh retained cache. All failed startup/control logs remain.

Before extending physical design, resolve or explicitly restrict the mixed-search adapter, then compare common-input native/Warp and independent FP64 equations near step 552→558: pressure/continuity, mDBC/fallback, surface and contact branches, and work accounting. Do not tune native values toward a late inaccurate reference. The inherited energy-closure defect remains; no physical maximum-dissipation or moving-obstacle optimization is qualified. Fixed placement stays before motion; ACSPH/dynGPUSPH production behavior and neural solver-loop work are outside this increment.

## Reproduction, gates and retained evidence

The research Git folder is `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_obstacle_ad_20261110`. Canonical launcher `native-obstacle-run-r2.py` owns the GPU lock, records argv/source/occupancy/stdout/exit status and rejects outputs inside these source checkouts. It delegates to self-contained native driver r11. Use NEW output names; exact historical replay uses each run's recorded command and frozen driver SHA.

```bash
/home/lu26029/miniconda3/envs/warp/bin/python \
  /home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_obstacle_ad_20261110/native-obstacle-run-r2.py \
  --device cuda --precision float64 --nx 40 --steps 200 \
  --action optimize --method jvp --iterations 40 \
  --output /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-obstacle-ad-20261110/example-recovery-NEW
```

Use `--method reverse --checkpoint 20` for the matched reverse algorithm, or `--action scale --precision float32 --nx 180 --steps 1200` for the tested capacity case. Exact tiny negative parameters use `--theta=<value>`. Explicit Core/frontend library flags and a read-only archive fallback avoid dependence on disposable caches. Increasing resolution changes dt; distinguish more steps from longer physical time.

Core 2054c77 and frontend package source b7664d42 are unchanged. Integrators 33df9b94, boundaries 5ac7bf1 and Remote 531547ed are unchanged; no boundaries worktree was needed. Pinned qualified native libraries were reused and SHA-verified against the old read-only receipt; no fresh native C++ build/reinstall is claimed. New native runs observe Warp not imported. Separate launch-free, import-blocked and real installed-without-Warp owner gates remain inherited unchanged-source evidence (including the earlier 52 passes/4 CPU graph skips), not interchangeable observations.

Runtime: Python 3.13.14, Torch 2.13.0+cu130, RTX PRO6000 Blackwell; Warp 1.17.0 is used only in the explicit reference control. Final provenance records package origins, source hashes, repository refs/status, native/ reference binaries and driver information. All own GPU runs were sequential under `/tmp/warpsph-gpu-coordination/gpu.lock`; peers were neither stopped nor messaged. All own queues/monitor are finished.

Seventeen Vispy/native-viewer videos fully decode 4153 frames. Initial/mid/final or failure-adjacent samples were inspected. Optimizer endpoints match saved states bitwise, including both fine reverse/JVP owners of the same pose; mass and stationary-wall positions remain exact. Repeated optimization/difference loops deliberately omit individual videos. Raw states, media, viewer IDs, failed controls, source/argv/runtime hashes, timings and PNG/PDF figures are retained outside the maintained checkouts.

New read-only receipt:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-obstacle-ad-20261110/qualification-r1`

Payload: 677 files /1,479,337,855 bytes. Manifest SHA-256:
`8f31cec8f189799cbbb0e75d6ea9716fc571e4ce1225e5363c8c44287113bb67`

Independent rehash confirms no missing/extra payload. Research source closure: `ac4504343a1f4f057559bf475972528b08e30d6d`. Originals remain. Never modify this receipt or rerun its writer/verifier. Old native-AD, inverse and gamma receipts/finalizers were untouched. Work is committed on isolated branches; no merge/push.
