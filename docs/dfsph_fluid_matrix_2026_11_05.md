# Plain DFSPH fluid row — 5 November 2026

Thirteen supported original-resolution/full-endpoint CUDA FP32 cells complete on
native core + frontend and fresh all-Warp (26 independent calls). This is plain
`df_np_cd`: divergence → nonpressure prediction → density projection → drift;
`dfsphShift` / VD+PS is excluded. The two rotating Couette slots remain unsupported.
All calls pass finite-state, positive fluid density/mass/support, unchanged masses,
particle-order, physical timestep-limit and actual-dispatch checks. No velocity
alarms occur. Projection budget caps are reported separately below; completion
does not establish convergence. Numerical settings and tolerances are unchanged.

The periodic and boxed controls are close: final energy retention changes by
+0.2892% for TGV, +0.0788% for periodic vortices and less than 0.0002% for
either boxed-vortex wall. Fitted shear viscosity changes by +0.00000255%.
Rest-state pressure slopes change by -0.3002% to +0.5786%; their independent
scores favor different backends in different cells.

Marrone final kinetic energy changes by -4.30% with particles and -9.22% with
analytic walls, versus whole-history relative L2 differences of 1.57% / 2.63%.
Sloshing final energy changes by -0.856% / -0.460%, versus history differences
of 2.64% / 3.18%. Sampled-wall sloshing pressure error is lower on native;
analytic-wall sloshing and analytic Marrone pressure errors are slightly higher.
These are derived-value observations, not proof of either an implementation
defect or harmless chaos. Detailed impact attribution is retained as NS-12.

The main solver-budget outlier is analytic hydrostatics: 1,777 native versus
60 Warp CD caps out of 4,000 steps, despite a lower native rest-state score.
Maximum CD residuals are 1.5125e-4 / 1.4875e-4 against the unchanged 1e-4 target.
NS-11 retains this separate numerical follow-up. There are no DF caps in any cell.
The subsequent [iteration investigation](dfsph_iteration_investigation_2026_11_05.md)
attributes the different cycling to a source-sign warm-start amplifier and the
finite solve budget. Common-input iteration counts match; unchanged-tolerance
ceiling controls remove all caps. The original results below remain unchanged.

## Established final-table criteria

Lower scores are better within each declared criterion. TGV/shear use analytical
energy-decay relative L2; vortex cases use energy loss (a retention proxy). Marrone
uses coarse Buchner pressure data; sloshing uses the SPHERIC full pressure trace
with matched 10 ms smoothing and timing included. Rest-state scores combine bulk
pressure-slope error and normalized speed. No combined quality score is inferred.

| Case | Wall | Historical Warp score [%] | Fresh Warp score [%] | Native score [%] | Native − fresh [pp] |
| --- | --- | ---: | ---: | ---: | ---: |
| tgv | periodic | 6.668779 | 6.692514 | 6.684217 | -0.00829653 |
| shearDecay | periodic | 0.008423057 | 0.008511372 | 0.00850989 | -1.481753e-06 |
| decayingVortices | periodic | 99.38123 | 99.38209 | 99.3816 | -0.0004868619 |
| boundedVortices | particles | 97.02558 | 97.02558 | 97.02559 | 5.356007e-06 |
| boundedVortices | analytic | 97.02213 | 97.02213 | 97.02213 | 7.941954e-07 |
| hydrostatic | particles | 0.3271765 | 0.3984183 | 0.3279212 | -0.07049715 |
| hydrostatic | analytic | 0.5586049 | 0.7170588 | 0.4432486 | -0.2738102 |
| englishWedge | particles | 0.5078051 | 0.5732814 | 0.2713525 | -0.3019289 |
| englishWedge | analytic | 0.8152413 | 0.5146389 | 1.096253 | 0.5816139 |
| marrone31 | particles | 40.69875 | 45.35647 | 45.29023 | -0.06624478 |
| marrone31 | analytic | 40.32908 | 46.42378 | 48.47032 | 2.046533 |
| sloshing | particles | 71.50126 | 80.32658 | 67.58535 | -12.74122 |
| sloshing | analytic | 71.64809 | 69.10377 | 70.56275 | 1.458984 |

## Derived-value differences and projection budgets

Percent change is `100*(native-Warp)/abs(Warp)` for the stated scalar, not a
particle error or an exact-match gate. DF/CD counts are accepted steps exhausting
a solver budget; counts are Warp/native in that order.

| Case | Wall | Derived metric | Fresh Warp | Native | Change [%] | DF caps W/N | CD caps W/N |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| tgv | periodic | energy_final_ratio | 0.6728022 | 0.6747479 | 0.2892068 | 0/0 | 0/0 |
| shearDecay | periodic | nu_effective_shear_fit | 0.01850386 | 0.01850386 | 2.548421e-06 | 0/0 | 0/0 |
| decayingVortices | periodic | energy_final_ratio | 0.006179139 | 0.006184007 | 0.07879122 | 0/0 | 0/0 |
| boundedVortices | particles | energy_final_ratio | 0.02974419 | 0.02974413 | -0.000180069 | 0/0 | 0/0 |
| boundedVortices | analytic | energy_final_ratio | 0.0297787 | 0.02977869 | -2.666991e-05 | 0/0 | 0/0 |
| hydrostatic | particles | matrixPressureSlopeRatio_tail_median | 1.003984 | 1.003279 | -0.07021739 | 0/0 | 16/20 |
| hydrostatic | analytic | matrixPressureSlopeRatio_tail_median | 1.007171 | 1.004432 | -0.2718608 | 0/0 | 60/1777 |
| englishWedge | particles | matrixPressureSlopeRatio_tail_median | 1.005733 | 1.002714 | -0.3002078 | 0/0 | 3/4 |
| englishWedge | analytic | matrixPressureSlopeRatio_tail_median | 1.005146 | 1.010963 | 0.578636 | 0/0 | 0/0 |
| marrone31 | particles | endpoint_fluidKineticEnergy | 0.4458296 | 0.4266783 | -4.295657 | 0/0 | 3/3 |
| marrone31 | analytic | endpoint_fluidKineticEnergy | 0.4416808 | 0.4009619 | -9.219079 | 0/0 | 1/1 |
| sloshing | particles | endpoint_fluidKineticEnergy | 0.01611799 | 0.01598 | -0.8560803 | 0/0 | 0/0 |
| sloshing | analytic | endpoint_fluidKineticEnergy | 0.01546566 | 0.01539459 | -0.4595206 | 0/0 | 0/0 |

## Controls and retained evidence

Both backends consume copied historical prepared fixtures with matching file hashes.
Initial positions, velocities, masses and supports match exactly in every pair;
recomputed density differs by at most 4.7684e-7. Stage pressure is audited
separately. Sampled sloshing wall positions have an identical shared round-trip
change of at most 2.9803e-8 on both backends; their endpoint positions match
exactly across backends. Preparation settling metadata is retained; sharing a
fixture does not establish a perfectly equilibrated initial state. Historical raw
series are preserved and hashed; historical differences include shared numerical
changes, so fresh Warp is the primary control for backend selection.

Numerical pins: frontend `c37471f`, core `3277efd`.
Frozen Git sources and exact native-library receipts are retained. Actual first
accepted-step dispatch is verified; the observer is removed afterward. Native
execution remains mixed, including Warp search and external boundary operations.
These diagnostic run wall times are not matched steady-state speedup measurements.
No CPU full-row, native AD or HIP runtime qualification is added.
The row uses source-default kernel policies without a process-wide lane override;
projection CUDA graphs are disabled on both backends, as in the retained harness.

The first queue supervisor received SIGTERM (143); its active simulation survived.
A detached supervisor waited for that worker and then ran the remaining cells,
preserving every result. No simulation was restarted or overwritten. Separate
coordinator logs and the interruption receipt retain the infrastructure event.

Research: `core/research/native-backend/experiments/frontend-operators/dfsph-fluid-matrix-20261105/`.
Evidence: `core/experiments/dfsph-fluid-matrix-20261105/` in the development workspace.
`qualification-receipt.json` and `analysis/backend-and-field-audit.json` retain
checks, field differences and projection iterations. `matrix-case-scores.csv`,
`row-summary.csv`, `curve-differences.csv` and `sloshing-peaks.csv` retain values.
`analysis/dfsph-summary.png` combines scores, derived changes and projection caps.
`analysis/dfsph-all-impact-curves.png` shows both wall representations against
historical/fresh Warp and the experimental pressure references.
