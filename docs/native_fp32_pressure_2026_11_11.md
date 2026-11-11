# FP32 analytic wall pressure

11 November 2026. Retain the FP32 pressure-acceleration closure. The pressure, switch, density and wall-moment arithmetic now stays FP32 for FP32 states, including the existing hydrostatic wall-pressure clamp. Independent local products, actual short trajectories, replay/rebuild/restart and the controlled tank/moving-square metrics pass within their declared scope. Whole-step cost changes by only ~0.5–1%; no general speedup is claimed.

The full pipeline is still mixed precision. The native aggregate currently supplies FP64 A/G arrays, converted to FP32 at this closure's entry. Viscosity, other consumers, output interfaces and geometry/contact still need conversion/qualification; this change grants no blanket FP64 exception.

Research: `warpSPHDevelopment/core/research/native-backend/experiments/native_fp32_pressure_20261111`, final scripts in `r2/`. Evidence: `warpSPHDevelopment/core/experiments/native-fp32-pressure/2026-11-11-r1` and `2026-11-11-r2`. Baseline frontend `8c0ea362`, boundaries `30a636e`, Core `02dfc28`, integrators `33df9b9`. Exact previous function, runtime/viewer sources, wheels, profiles, raw states, failed harnesses and receipts are retained. No push or main merge.

## Formula and precision contract

The committed reference and [archived formula reference](analytic_boundaries/oracle_docs/dfsph-validation.md#7-walls-must-not-pull-sticking-to-ceilings-and-walls-walldivergenceclamp-clampwallpressure) define:

`q = (A dot G) / max(G dot G, (1e-5 wallMass / h)^2)`;

for `q < 0`, `theta = clip(p_positive / (-q), 0, 1)`, otherwise theta=1;

`A_effective = A - (1-theta) q G`.

For representable nonzero FP32 q, the reference's `1e-300` offset-denominator floor is below its magnitude. Since `p_positive >= 0`, `(1-theta) q = min(q+p_positive,0)` when q<0. The FP32 branch uses that identity, retaining the explicit q<0 selection. `clamp_max(0)` retains the existing upper-clamp tie derivative; q=p_positive=0 keeps the reference's inactive derivative. The gradient-denominator threshold is unchanged. No wall force, pressure policy, sign switch, stabilization, stage timing or load booking is added or removed. FP64 retains the exact previous code.

Fixed configuration thresholds are prepared as before and rounded once into a cached FP32 device constant; no live query, field or body data is cached. Tensor scalar wallMass/h controls remain attached and compute their threshold in FP32. A squared threshold outside the finite normal FP32 range is explicitly unsupported: host configuration errors raise, and live tensor parameters use an asynchronous assertion. It is never replaced with zero, a weaker floor or a silent FP64 fallback. clamp=False continues to ignore that unused threshold.

The initial candidate rebuilt its fixed threshold using three tiny device arithmetic operations. The final candidate caches that constant. Both candidates' sources and controls remain separate; final runtime sources are pinned under r2. Configuration preparation is distinct from the no-FP64 **tensor arithmetic** contract, which is audited for primal, VJP and JVP.

## Primal, products and lifecycle

The maintained tests cover summed/per-body outputs, clamp on/off, positive/negative pressure, partial/inactive/full clipping, zero gradients, gradients below/above the denominator threshold, and exact selected clamp/threshold ties. They check independent pressure, sign, density, G, A, wallMass and h directions plus a combined direction against the original all-FP64 theta formula at identical rounded inputs. Tiny-gradient rows are explicitly scaled so weak wallMass/h derivatives cannot hide below the absolute product budget.

Primal rtol/atol remain `4e-6/4e-8`; transpose checks use `4e-5/4e-6`, directional differences `4e-3/4e-5`. No budget was relaxed. The strict FP32-input audit rejects FP64 tensors in primal, reverse and forward operations. A CUDA graph test changes pressure/clamp branches, density, G/A and live mass/support values; replay matches fresh eager output exactly and the independent FP64 reference within the fixed primal budget.

Final qualification: **36 focused CUDA checks per precision**, including actual short delta-SPH trajectory products, live query/support/vertices/pose, active prescribed/dynamic impact, Scene replay/rebuild, and complete input/Morton restart. The installed ordinary wheel passes **34 checks/two CUDA-only skips per precision** with all four package bytes/origins verified and Warp's module/distribution physically absent. Existing first-order/selected-branch restrictions remain; torch.func/higher derivatives and general topology changes are not qualified. Direct FP32 impact differences remain unresolved at their frozen budgets; matched rounded-input all-FP64 references remain separate.

## Controlled physical metrics

Use the [unchanged tank and moving-square definitions](native_controlled_wall_metrics_2026_11_11.md): 512/960 fluid particles, nx32, c0=32, H=4dx, dt=.00025, two fresh RHS evaluations, 1,000 steps to .25 s. All physical inputs, body controls, free-slip/hydrostatic conditions, diffusion, disabled shifting and guards are fixed. R2 additionally verifies that the production facade and load-booking stage actually call the selected current/frozen pressure function.

The old FP32 controls and current FP64 controls reproduce the original sealed physical study **byte-for-byte** in every stored fluid/body tensor and time over all 101 snapshots, initial and final states. This verifies the control and permits retaining that study's unchanged FP64 half-dt controls without rerunning them. Those controls are not new runs in this experiment. The caching refinement also leaves both candidate FP32 trajectories byte-identical in these fixtures.

Terminal values at .25 s:

| Metric | Previous pressure / FP32 | FP32 pressure | FP64 |
|---|---:|---:|---:|
| Tank RMS residual speed [m/s] | .004304407 | .004304673 | .004304262 |
| Tank normalized pressure RMS error [%] | .311580 | .312180 | .313211 |
| Tank wall support / fluid weight | 1.001988 | 1.001976 | 1.002306 |
| Moving-square RMS speed [m/s] | .026671393 | .026671605 | .026673018 |
| Moving-square RMS density deviation [% rho0] | .04454990 | .04454756 | .04455224 |
| Moving-square Fx, fluid on body | -.1020797 | -.1020522 | -.1020866 |

In the second-half time series, the closure change alters tank residual-speed RMS by `8.40e-8` m/s and normalized pressure-error RMS by `2.35e-6`. FP32 versus FP64 differences are `3.02e-7` m/s and `2.18e-5` respectively. Some quiet-tank precision effects exceed its very small temporal differences; these are not claimed to disappear below timestep error.

For the moving square, current FP32-versus-FP64 RMS differences in density deviation, Fx, Fy and torque are `5.31e-8`, `3.96e-5`, `2.71e-5`, `9.69e-7` in their respective units. Existing FP64 dt-versus-half-dt differences are `4.92e-6`, `2.10e-3`, `4.38e-3`, `1.64e-4`. Force and torque remain separate quantities. Prescribed pose errors are unchanged between the FP32 closures.

All six final trajectories complete with unchanged density/speed/finite guards, exact recorded mass, positive sampled tank gaps and no sampled obstacle penetration. Each has progress/watchdogs, VisPy video and viewer registration. The final launcher excludes publisher waits from its outer watchdog as well as its solver budget. Six initial-candidate trajectories are retained too. All twelve videos decode 101 frames; the final primary FP32 images and scientific figure were inspected.

![Controlled pressure metrics](../../warpSPHDevelopment/core/experiments/native-fp32-pressure/2026-11-11-r2/controlled-metrics.png)

These coarse short controls support keeping the closure, not universal spatial accuracy, steady drag, energy conservation or long-horizon AD. Dam-break particlewise divergence remains a stress diagnostic. The contact velocity impulse is still excluded from booked pressure/viscous body loads. Legacy raw-FP32 disk/box table and raw monomial derivative restrictions remain unchanged.

## Cost and dtype attribution

Final R2 timing occurs after all qualification is finished: five fresh eight-step windows per common initial/final snapshot, with identical fluid and body inputs/time, warm libraries/plans, fresh CSR then ordinary renewal, no AD/video/viewer/diagnostics. No compiler, test or analysis job overlaps those windows. R1 timings overlapped installed CPU qualification and are retained only as screening controls. Blocked ordering and shared desktop use still limit small-effect claims.

Median final-input ms/step:

| Case | Previous FP32 pressure | FP32 pressure | FP64 |
|---|---:|---:|---:|
| Tank | 11.44 | 11.38 | 13.61 |
| Moving square | 12.25 | 12.12 | 16.82 |

Differences are ~0.5% and ~1.1%; do not interpret them as a reliable general whole-step speedup. Final behavior solver/observer-inclusive wall times are 12.01/13.11 s before and 11.86/12.96 s after for the tank, 12.72/13.91 s before and 12.68/13.85 s after for the moving square. Corresponding active ms/step equal solver seconds for these 1,000-step runs. FP64 behavior times are 13.64/14.76 s and 17.04/18.26 s. Compilation/warm-up precede behavior timing; no C++ source/build policy or full-build gain is introduced.

Separate matched two-step moving-state profiles contain eight actual pressure calls. In that scope, FP32-to-FP64 conversions fall **24→0**. FP64-to-FP32 conversions change 8→16 because A/G still enter through the mixed aggregate interface. The new pressure scope contains no FP64 arithmetic; its remaining FP64-input operations are casts/copies. Whole-profile leaf kernels fall 3,528→3,480. Pressure-scoped cumulative kernel time is .362→.223 ms, whole-profile leaf GPU time 8.190→8.009 ms. These diagnostic busy-time sums are not whole-step latency; inclusive ranges are not summed and duplicate GPU annotation ranges are excluded.

Profiler path/duplicate-annotation harness failures and a scalar byte-view comparator failure are retained alongside corrected analyses. None was a product numerical failure. Native launch freedom, import freedom and installation without Warp remain separately scoped.

## Next operator

Continue with the remaining FP32 wall closures and native output interface, then transforms/topology/contact. Preserve the controlled physical metrics, live AD contracts and explicit guard domains. The small whole-step result reinforces the need to remove repeated preparation/conversions/launches across the complete path; naming a path native does not establish throughput. Keep broader schemes and ACSPH behind their own operator/closure qualification.
