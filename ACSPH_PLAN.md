# ACSPH — numerical baseline and next checks

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).
Execution/performance: [ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md).

## Current baseline

Local main includes native primal implementation and restored external-source
shift/remap counts and BDF history (`88f112d1` implementation/diagnostics).
The current comparison configuration is not a blanket default promotion.
Use its frozen runtime and resolved controls, not the generic source tree alone.

Original Lobovsky control: 320,000 fluid particles, dx 0.75 mm, support 3 mm,
BDF2/SSPRK3, physical nu 0.0001608375, velocity target −5.5 and pressure gate −4.5.
Retained controls include incremental compensated FP32 positions/stable periodic
differences, source cone, live coverage, validated cohesion, stable-ID trim,
source projection/PI/cache and soft/fresh position-only bounce 0.5. The adaptive
clock uses actual maximum **post-remap** fluid speed, an agreed deviation from
external dynGPUSPH. Independent clocks will produce trajectory drift.

“dynGPUSPH reference” means the external C++/CUDA solver; “Warp port” means
Warp/frontend execution; warpSPH's native backend is a separate implementation.
Compare actual physical viscosity, not an unclamped requested coefficient.

## Retained numerical results

Restored source counts/history complete original-IC Lobovsky at 2.000221 s /
11,093 steps with full residual targets and no caps/guards. Peak speed is
26.38 m/s and peak pressure 1.509 MPa. The earlier single-count/relabel path
fails near 1.6413 s; the user accepts the corrected final corner motion as a
descending bubble. Large peaks and sensitivity remain findings, not proof of
robustness in every configuration.

Seven-case native FP32 matched-viscosity row:

| Case | Endpoint s | Main result / retained caveat |
|---|---:|---|
| Hydrostatic | 4 | RMS 0.641 mm/s versus previous 3.035 / external 1.497; pressure-slope error +0.094%. |
| TGV | 5 | Velocity L2 0.452%; pressure L2 worsens 6.216→7.124%, external 2.991%. |
| Decaying vortices | 5 | Final KE +0.868% against nearby external endpoint. |
| Bounded vortices | 3 | Final KE +4.218% against nearby external endpoint. |
| Marrone | 2.45 | Peak 9.544 versus external 9.329 m/s; final KE −5.203%; first paired peak warning at 1.485 s. |
| Sloshing | 7 | Peak 3.779 versus external 3.796 m/s; final KE −5.137%; iteration warning at 2.381 s. |
| Wedge | 4 | Later caps 71→0; final RMS slightly worsens 1.190→1.273 mm/s, external 0.782. |

All endpoints complete, with 18 startup caps and 13 trimmed exits. No sampled
tank penetration was found in the four tank cases; this is the documented
sampling scope, not a universal containment guarantee. Complete states and
full-tail videos remain. External TGV video panels were redrawn from original
binary fields due to a live-plot inconsistency. A fresh combined FP64 run is
not established by old FP64 panels with different stopping tolerances.

## Next work and unresolved questions

Immediate user priority is [analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase),
including ACSPH; retain the particle-wall configuration as its control.
Remaining source-parity accuracy questions include pressure/energy differences,
TGV pressure error, wedge residual circulation and sensitivity near closing waves.
Trace source expressions, traversal, stages and history transfers before calling
a discrepancy a native defect. Common-state external-kernel checks did not show
a substantive pressure-closure, wall-lag or residual mismatch at the inspected
bursts; do not reopen those as established causes without new evidence.

After implementation qualification, the numerical campaign order remains:
performance without numerical changes → isolated compatibility repairs and their
combination → retained paper/consistency choices individually and together →
external-source additions individually and cumulatively. Use the
[44-choice provenance/retention ledger](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/CANDIDATE_CHANGES_OVERVIEW.md)
and [external deviations track](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/acsph/DYNGPUSPH_DEVIATIONS.md).
No new force, filter, operator or refresh schedule is authorized by a poor image.

## Screening and precision policy

Screen in FP32. Only a category that passes individually **and combined** gets
a full original-IC FP64 check. Start with equal −5.5/−4.5 targets; −8 is a separate
experiment. Include all-FP64 controls in numerical comparisons. Promoting a late
FP32 checkpoint is a local precision intervention, not an all-FP64 IC reference.

Capture the first flag and complete restart state. Peak-speed threshold is
`max(1.30 * paired_control_peak, paired_control_peak + 0.05 m/s)`; for independent
adaptive clocks predeclare a bracketing/time-window envelope. Iteration threshold
is `max(2 * control_iterations, control_iterations + 10)`, or a new cap outside the
control's corresponding startup/impact interval. Existing numerical/runtime
guards still stop the run. Qualified geometry-only widening may replay identical
inputs; no generic smaller-step recovery or relaxed guard earns a pass.

Record pressure extrema/quantiles and negative fractions, KE/momentum, penetration,
residuals/exits, iteration counts and costs, with VisPy video including the 1 s
transition and final tail. Distinguish significant trajectory change from blow-up.
Saved-state pathway changes can cause initial relaxation; test fresh ICs before
promoting an apparent restart benefit. No renewed overnight allocation is assumed;
the obsolete paused FP64 context was ended at the user's request.

## Sources and evidence

- [Paper equations/constants](docs/acsph/PAPER_EQUATIONS.md) are reference material,
  not runtime defaults. The candidate ledger records paper/source/local provenance.
- Latest row: `.tmp/acsph-newmark/native-primal-2026-11-09/source-counts-history-fluid-row-v48-2026-11-10/`.
- Original-IC result: `.tmp/acsph-newmark/native-primal-2026-11-09/source-path-fresh-ic-v46-2026-11-10/`.
- Earlier qualified oracle: `.tmp/acsph-newmark/coverage-continuation-r2-2026-11-07/`;
  preserve it. Reject the non-r2 continuation: copied namespace captured stale functions.
- [Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full pre-condensation plan is in Git at `f3bbca40`.
