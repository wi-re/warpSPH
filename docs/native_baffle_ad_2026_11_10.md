# Downstream square-baffle dissipation task

10 November 2026 — I8 forward checkpoint. User correction: replace the early circular pose-recovery demonstration with a square farther downstream, interacting with a developed dam-break surge. Integrated dissipation remains the intended design objective. Analytic walls remove the initial surface-sampling phase; fixed placement still precedes motion. The new forward setup and controls are implemented. Physical-dissipation optimization and native analytic-geometry AD are not yet qualified.

## Actual setup

The public native delta-SPH scheme and package symplecticEuler run two fresh RHS evaluations per accepted step. Exact analytic tank edges bound `[-1,1] × [-.5,.5]`. A `.5 × .5` fluid column occupies `[-1,-.5] × [-.5,0]`, sampled at cell centres. A square of side `.2` rests on the floor, nominal centre `(.25,-.4)`, with upstream face at `.15`. The nominal dry gap to the initial fluid front is `.65`. The baffle and tank are separate, non-overlapping analytic solids; there are no boundary/ghost particles. Both physical geometry and fluid volume stay fixed across resolutions.

The initial mass is `.25`, rest density 1, gravity 9.81, sound speed about 31.32, Wendland C2 with n_h=4. The existing free-slip, density-diffusion, artificial-viscosity and shifting settings are recorded rather than tuned. In particular: inviscid=True, alpha=.01, approachOnly=False, fourtakas2019 density diffusion with delta=.1, hydrostatic analytic pressure and active delta-SPH shifting without density/velocity remapping. This is an idealized numerical design case, not an experimentally validated water-impact result.

Geometry-only CPU FP32/FP64 checks at nx60/120 preserve the declared counts 900/3600, physical tank and column, and mass to the dtype's rounding. Horizontal poses `.249` and `.251` are applied continuously (actual rounded centres recorded), with all initial fluid positions, velocities, supports, masses and densities bitwise unchanged. I7 already translated a fixed sampled stencil continuously; analytic edges additionally remove dependence on that stencil's representation of the surface.

## Delayed impact and scale controls

All four final CUDA FP32 controls complete to `t=.6000611568973`; end-time differences are below 2e-15 s.

| Control | Fluid / total particles | Steps | Wall seconds / ms per step | Integrated viscous production |
|---|---:|---:|---:|---:|
| Square, nx60 | 900 / 900 | 1783 | 63.96 /35.87 | .03316375 |
| Square, nx60, half dt | 900 / 900 | 3566 | 72.41 /20.31 | .03490391 |
| Square, nx120 | 3600 / 3600 | 3566 | 70.59 /19.79 | .02700454 |
| No baffle, nx60 | 900 / 900 | 1783 | 30.30 /17.00 | .00593292 |

These are single recorded forward runs, including Vispy/viewer/diagnostics and host guard synchronization. They are not repeated performance rankings or AD measurements; no memory-overhead claim is made. Setup is excluded. GPU runs were sequential under `/tmp/warpsph-gpu-coordination/gpu.lock`, with occupancy retained and peers left alone. No exclusive-device certificate is claimed.

At nx60, baffle support interaction begins at step812/t=.2732752, and distance below one dx occurs at step856/t=.2880832. Distance below a fixed 1 cm occurs at step937/t=.3153434. Support and one-dx thresholds vary with resolution, so they must not be treated as identical physical contact criteria. The flow then rises along the upstream face and overtops; the fine run develops a taller jet. This is the intended later baffle interaction.

Every accepted-step density/speed guard passes: minima over the three baffle runs are .8827/.8801/.7758 rho0, maxima are 1.1463/1.0887/1.2806, and peak speeds are 9.16/10.03/10.57. Every-step floor and baffle gaps stay positive. Independent full decode checks 256 frames per final control (1024 total), finite saved states, exact constant mass, and no saved fluid outside the exact tank. Minimum saved tank gaps are .001100/.001611/.000992/.001262 m. Saved-frame containment is not an every-step certificate for all four tank walls. Representative initial/impact/final frames were visually inspected, and viewer IDs/endpoints are retained.

## Why an integrated statistic is promising, and what it does not establish

The research observer measures the unmodified production acceleration:

```
D_nu = integral -sum_i m_i v_i dot a_visc,i dt
D_rho = integral -sum_i m_i p(rho_i)/rho_i^2 rho_dot_diff,i dt
```

Midpoint production uses the second actual RHS. The target is not a known obstacle pose, and no wall coordinates enter a recovery loss. For stationary walls, their actuator work is zero. The viscosity term includes its analytic wall share; density-diffusion production is kept separate.

Halving dt changes D_nu by **5.25%**, while the final matched-ID velocity field changes by **39.2% relative L2**, positions by 10.8% and densities by .349%. This supports investigating the integrated quantity as a more stable observable. It is not a placement-gradient, chaos-removal or convergence certificate. The baseline baffle increases modeled viscous production by .02723083 over the no-baffle run (about 4.44% of initial energy).

Particle refinement changes D_nu by −18.57%. This retains the existing alpha, whose artificial-viscosity coefficient scales with support, so the two resolutions do not hold physical viscosity constant. A physical dissipation design must explicitly hold nu fixed using the existing physical-viscosity case parameter before interpreting refinement as convergence. No production default was changed to obtain these numbers.

## Energy contract remains a gate

Using the isothermal stored-density energy `K + G + U`, the baseline values at the end are:

| Quantity | Value |
|---|---:|
| Initial energy | .61312509 |
| Net stored energy removed | .05937594 |
| Modeled viscous production | .03316375 |
| Density-diffusion energy term | .16074820 |
| Pressure/continuity energy remainder | +.14253587 |
| Finalization energy change | −.00806570 |

A passive RHS/finalization observer now accounts for the actual energy change with a maximum integration-audit residual of 7.32e-5 (half dt 8.53e-6, finer 1.10e-4). This is an accounting result, not physical validation. The large positive pressure/continuity remainder and finite shifting/finalization change show why adding viscous and density terms cannot be called net physical dissipation. The old physical-energy blocker is not removed merely by changing to a square or analytic walls.

Next isolate fluid pressure/continuity, free-surface switching and wall-pressure contributions on common stage inputs, and distinguish declared nonconservative model work from an implementation defect. Keep density, containment and numerical-work controls alongside any optimized score. Do not optimize an unqualified energy defect or relax guards.

## Exact analytic AD scope boundary

The actual native AnalyticBoundary aggregate was exercised with a live horizontal body pose in CPU FP64 reverse mode and forward JVP mode. Both fail explicitly at:

```
warpSPHBoundaries.native.fixed.FixedIndex.evaluate
NotImplementedError: Native fixed topology derivatives are not implemented
```

This is missing supported functionality, not a numerical comparison failure. Inspection also finds explicit guards in native edge channels, fused wall contraction and contact actions. The baffle's native analytic adjoint optimization has **not** been run or qualified. Detaching continuous positions/pose to bypass these guards would produce an invalid gradient.

Required implementation order: allow primal-only discrete edge-membership/indicator controls while preserving live local query geometry; implement native edge query/support and rigid-pose products; propagate through fused aggregates/pressure/viscosity and relevant normal/contact/shifting dependencies; then qualify actual timesteps and D_nu trajectories in CPU/CUDA FP32/FP64. Freeze selected nonsmooth branches only, with independent differences and weighted products. Fixed dt, observation horizon and guard/optimizer decisions remain controls. Create a dedicated boundaries worktree from 5ac7bf1 only when changing that repository; this checkpoint required no boundaries source changes.

## Reproduction and provenance

Research folder:
`/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/native_baffle_ad_20261110`

Canonical `native-baffle-run-r4.py` delegates to `native-baffle-forward-r4.py`, owns the shared GPU lock and rejects reused or in-checkout output names. Use `--nx 60 --tend .6 --device cuda --precision float32`; add `--dt-scale .5`, `--nx 120`, or `--no-baffle` for the controls. `--setup-only` is a non-simulation geometry preflight. Build prerequisites and the exact temporary build-tool environment are recorded in README and each command JSON. Use NEW output names. `native-baffle-analysis-r2.py` performs independent read-only media/input/containment/statistics checks and writes to a NEW analysis directory.

Evidence root:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-baffle-ad-20261110`

Final forward runs end `t06-r4`; `analysis-r2` contains JSON, PNG/PDF setup/flow, dissipation and energy figures. `ad-preflight-cpu64-r1/result.json` retains exact unsupported traces. Fresh unchanged-boundaries CUDA libraries are copied and SHA-verified under `libraries-cuda-r1`, with source/build manifest. Core/frontend qualified libraries are reused with their original recorded hashes; no new Core/frontend C++ build is claimed. Native runs observe Warp not imported. Distinct launch-rejection and real installed-without-Warp gates for a new analytic AD capability remain future requirements, separate from that observation and inherited primal-owner gates.

Failed startup attempts are retained: missing Ninja, an immutable ParticleSet assignment, then stale clipping/remnant configuration metadata in the first fixed-geometry harness. These are harness failures, not physical or AD qualification. The corrected r4 asserts exact fluid counts and absence of sampled walls, rebuilds the clipping SDF consistently and preserves runtime configuration attributes via copy.copy. The earlier successful grid-aligned analytic run and its media remain exploratory evidence, separate from fixed-geometry controls.

Maintained package sources/defaults/tolerances are unchanged: Core2054c77, frontend package b7664d42 and boundaries5ac7bf1. All research and run artifacts are external; report/plan/handoff are the frontend changes. Earlier sealed receipts and finalizers were untouched. No merge or push.
