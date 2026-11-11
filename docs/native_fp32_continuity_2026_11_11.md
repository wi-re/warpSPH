# First FP32 analytic-wall closure: continuity

11 November 2026. The free-slip wall-continuity closure now computes in FP32 when the particle state is FP32. Its direct primal, reverse and forward paths pass a strict audit forbidding FP64 tensors/operations for FP32 inputs, including zero and tiny integrated gradients. The complete analytic pipeline still has FP64 interfaces, geometry, contact and other closures; it does **not** yet meet the user's no-FP64 FP32 target. No blanket precision exception is granted.

Research: `warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_continuity_20261111`. Evidence: `warpSPHDevelopment/core/experiments/native-fp32-continuity/2026-11-11-r1`. Baseline frontend `7f77c741`, boundaries `66b59b5`, Core `02dfc28`, integrators `33df9b9`; dependency snapshots/libraries remain pinned by the sealed preparation study. Raw results, previous function, changed sources, strict-audit failure, incomplete harness control, wheels, videos and receipts are retained externally.

## Formula and precision contract

The previous reference is the committed `wallContinuity` free-slip mirror formula, body by body:

`2 rho ((v - v_wall) dot (G / |G|)) |G|`.

For a nonzero representable FP32 gradient, its magnitude exceeds the existing `1e-300` FP64 denominator floor; the expression is exactly `2 rho ((v - v_wall) dot G)` in real arithmetic. Its zero-gradient limit is zero. The new FP32 branch evaluates this direct expression without normalizing or squaring a tiny gradient. This removes the denominator operation instead of replacing its guard with a looser threshold. FP64 retains the exact previous implementation. No new force, closure, filtering or stage reuse is introduced.

Body/query/field controls remain attached through ordinary differentiable casts and Torch operations. Body ordering is unchanged. At the current mixed interface, `G` and wall velocity are converted to FP32 on entry; this is a temporary bridge, not complete removal of pipeline conversions. The direct operator's strict dtype audit uses genuine FP32 inputs and checks primal/VJP/JVP; it is not a claim about all upstream AD/geometry operations.

The first dtype audit caught Torch forward AD constructing a CPU double zero for a floating scalar multiplication. Computing `rho + rho` removes that scalar path while retaining exact binary doubling. The failed audit and source reconstruction are preserved. No dtype check or numerical budget was weakened.

## Local and lifecycle qualification

Independent all-FP64 controls retain the previous normal/magnitude formula at identical rounded FP32 inputs. Primal tolerances are rtol `4e-6`, atol `4e-8`; each density, velocity, integrated-gradient and body-velocity direction plus a combined direction passes central differences and transpose products at the existing selected product budgets. Zero gradients and gradients whose squared FP32 norms underflow are covered. No FP64 tensor is permitted inside the FP32-input primal, reverse or forward audit.

On the original real square-flow initial/.24/.42-second states, maximum absolute continuity differences from that FP64 formula are 0, `1.96e-7`, `2.49e-6`; the same direct-operator tolerances pass without adjustment. The last state's relative L2 difference is approximately `4.04e-8`.

Both precision configurations pass 30 focused CUDA checks, including live query/support/pose/vertices, actual short delta-SPH products, active prescribed/dynamic impact, changed-input graph replay, rebuild and complete input/Morton restart. Independent FP64 references remain separate from direct FP32 impact finite differences, which are still unresolved at their frozen budgets. Installed CPU checks pass 29/one CUDA-only skip per precision with all four wheel origins/bytes verified and Warp module/distribution physically absent. Native launch, import and installation freedom remain distinct gates.

## Real trajectory and cost controls

Same frozen 900-fluid square fixture, dt=.0003, 2,000 steps to t=.6 s, with unchanged density/speed/finite guards, VisPy video, progress/watchdog and viewer registration. FP32 active solver time is 30.97 s (15.48 ms/step); FP64 is 36.40 s (18.20 ms/step). These behavior timings include per-step synchronization and are separate from isolated cost windows. Both finish; sampled particles remain outside the solid and inside the tank. Videos decode all 201 frames; final frames were inspected.

FP64 matches all 17 terminal tensor fields and all saved fluid states byte-for-byte. FP32 changes positions, velocities and density; UID/mass/support remain exact. Relative terminal L2 differences from the mixed-precision baseline are **3.29% positions, 12.93% velocity, 0.361% density**. Across all saved frames, maximum component differences are .462 position, 4.62 velocity and .112 density. These substantial trajectory differences remain an unresolved sensitivity result; a passing local operator budget and visually similar jet do not establish harmless rounding, physical agreement or long-objective AD. No trajectory tolerance was relaxed or invented.

Five fresh eight-step windows per phase, identical saved inputs and the exact committed prior function, give median FP32 ms/step:

| Input age | Before | After |
|---|---:|---:|
| Initial | 15.41 | 14.81 |
| .24 s | 15.03 | 14.71 |
| .42 s | 15.06 | 14.85 |

The post-impact difference is only 1.3%, within the scale of cross-campaign variation. Do not claim a distinct throughput gain from this closure. The earlier scheduling change's 17.53→15.44 ms result is a separate matched study. No GPU profiling, compilation or observers overlap these timing windows; no exclusive-device or general speed claim is made.

## Next boundary

Retain the locally qualified FP32 continuity implementation and the unchanged FP64 control. Trace the FP32 trajectory separation on frozen short windows before attributing its cause or claiming long-run agreement. Continue the no-FP64 target through native output interfaces and remaining closures, then transforms/topology/contact, qualifying each operator's primal/VJP/JVP before proceeding. Any higher-precision/dual-FP32 internal exception needs explicit numerical evidence and narrow scope. Legacy raw-FP32 disk/box restrictions, first-order/selected-branch limits, contact-load exclusion and full-build/scaling work remain unchanged.
