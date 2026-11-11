# Native frontend primal port: merge candidate, 5 November 2026

**Completion reassessment, 6 November 2026:** full operator-contract completion
is outstanding. The user requires each operator's reference-supported primal,
backward/VJP and JVP paths and tests before advancing. The historical candidate
assessment below covers native primals; it does not satisfy this completion gate.
The fused Owen lookup/update/clamp now passes its local derivative contracts;
Owen moments also pass their inherited first-order contract and add native JVP.
Grad-h omega also passes its native first-order VJP/JVP and full Newton-solve
checks. CRK force/work and other derivative gaps remain required work, visible in
[the progress tracker](../../warpSPHDevelopment/core/archives/plan-consolidation-20261111/frontend/NATIVE_FRONTEND_PORT_PLAN.md#progress-tracker).

Implementation checkpoint: **merge candidate for the documented native primal
routes** on `codex/native-frontend-operators`. This is not a claim that every
fluid/compressible scene or unsupported derivative/device combination is
qualified. The full fluid matrix remains a separate incomplete coverage ledger.

The subsequent numerical continuation now completes **142 supported compressible
cells across ten methods**, plus 13 cells for the explicit NonlocalThermal entropy
alternative. Unchanged operator rows retain their qualified source pins; all
affected PESPH rows and full CUDA FP64 Kidder controls use frontend `8c878ac` /
core `ec98cc0`. See [the completed matrix and matched performance](compressible_soundness_2026_11_05.md).
No operator tolerance was relaxed. Shared method repairs use independent
conservation, boost, range, quadrature and derivative controls rather than
historical trajectory equality. New reconstruction/default-policy changes are
deliberate and separately committed; saved explicit policies remain available.

SwiftLocal entropy remains experimental with a shared 9.55% closed Sedov energy
defect; the explicit alternative reduces it to 0.24345% and converges with smaller
timesteps. CPU meshless flux has a one-core regression despite strong gains in
the larger 18-core configuration. The added unrelaxed IISPH TGV timing window
is excluded because both backends become unstable and accepted clocks differ.
These limitations are explicit, not waived by finite outputs or small field
differences. HIP qualification is compile-only for all 62 paired GPU/execution
translation units; AMD execution and ROCm host/wheel linkage remain untested.

Core `f8b0f51` removes the measured 3D meshless CSR search regression without
changing any saved field. Final matched CPU/CUDA tables, all measured layouts
and execution scopes are in [the performance summary](native_frontend_performance_2026_11_05.md).
Fresh Mono/CD two-material spurious-flow differences remain an explicit NS-08
follow-up; their full endpoint attribution is not declared resolved.

The following screen results preserve the earlier implementation checkpoint.

Acceptance follows [case-level triage](native_backend_acceptance.md). Historical
maximum particle-field comparison flags remain diagnostics, not release verdicts.
The Warp reference is not an exact solution. Focused operator, conservation,
restart and production convergence tolerances have not been loosened.

| Finding | Repair / result |
| --- | --- |
| Native Sod PESPH-E/A cannot initialize | `229e7b0`: solve and check the same discrete pressure number-density constraint and derivative. Both variants now complete. |
| Native conductivity doubles the default heat exchange | `869c615`: apply the configured 0.5 multiplier after native reduction. Active fixtures and an independent coefficient/conservation oracle catch the old bug. |
| Monaghan 1D density-error metric +5.98% | After repair: -0.63% versus Warp. |
| Monaghan–CD 1D metric +3.01% | After repair: -0.44%. |
| Monaghan 2D metric +8.72% | After repair: +0.90%. |
| PESPH-E/A 1D failed before | After repair: completed; metric changes +0.00028% / -0.044%. |

All **30 screened native scenes complete** at original resolution and physical
endpoints, plus five fresh Warp PESPH controls. Actual first-interval dispatch,
finite/positive states, stable sources and zero alarms are verified for all 35
new calls. Other Warp references reuse the initial screen's unchanged numerical
code and exact physical input hashes. No matched performance claim is made.

The remaining non-wave error-metric changes are below 1.3%; the largest is
CRKSPH Sedov 2D at +1.28%. These are changes in reference-error metrics, not bulk
density differences. Wave percentage changes divide small errors: the largest
absolute velocity-L1-error change is 1.92e-6 at imposed amplitude 0.001.

Independent same-state pressure-force evidence supports retaining improved
native numerics: mean absolute native/oracle error is 4.16e-5 versus Warp's
1.28e-2, with substantially better force balance. Detailed periodic rounding
and remaining trajectory/formulation work is handed off as NS-07 in
[the separate stability track](numerical_sensitivity_followup.md).

Validation: focused support/coverage/PESPH selections pass 85 CPU and 85 CUDA
cases (10 skips each); Warp FP64 conservation/AD/restart/chunks pass 118 (12
skips); native FP64 primal passes 67 (12 skips). Active dissipation passes 90
each on CPU, CUDA FP32 and CUDA FP64. HIP gfx942 compilation passes for the
changed dissipation unit, compile-only. Native PESPH AD remains unsupported;
backend selectors remain explicit and SPH simulations retain mixed execution.

Reproduction sources/report are in external research
`experiments/frontend-operators/compressible-main-fixes-20261104/`.
Raw evidence, exact source archives/patch/binaries, failures, qualification
receipt, compact CSV/JSON and the inline plot are under external experiments
`native-compressible-conductivity-fix-20261104/`. Startup isolation and pressure
oracles additionally use `native-compressible-main-fixes-20261104-r2/` and
`native-monaghan-discrepancy-20261104/`. `resolved-run-protocol.json` clarifies
inherited initial-screen metadata without overwriting original receipts.
