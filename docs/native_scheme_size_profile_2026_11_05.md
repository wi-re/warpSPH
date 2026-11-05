# Native scheme size profile — 5 November 2026

A quick single-GPU CSR profile covers 16 method/policy selections at 4,096,
65,536 and 262,144 particles. All 48 cells complete and pass finite/positive
field, particle order, accepted clock and ordinary/profile IC checks.
Instrumented and ordinary endpoint fields match exactly in these short controls.
No production physics, tolerance, iteration-budget or source code changes.

RTX PRO 6000 Blackwell, four pinned host threads, eager execution, native core
and frontend operators plus explicit native neighborhoods. Gresho for compressible
methods, TGV for delta/projection. Wendland4, n_h=4, dt=1e-4; delta sound speed 10;
Sun shifting active. PESPH-A uses NonlocalThermal/ThermalEnergy. All FP32 except
the explicitly separate IISPH FP64 row (prior FP32 window unqualified). ACSPH
and the non-fluid wave PDE are outside this quick profile.

## Ordinary timestep medians

Integrator/layout time in ms, excluding setup, compilation and diagnostics.
These are one short 5-warmup + 10-accepted-step call per cell, not repeated
performance estimates or cross-method accuracy comparisons.

| Scheme | 4,096 | 65,536 | 262,144 | Largest aspect at 262K, instrumented |
| --- | ---: | ---: | ---: | --- |
| deltaSPH | 2.04 | 2.02 | 6.76 | Diffusion / switches (49%) |
| delta+ | 2.27 | 2.62 | 5.37 | Diffusion / switches (32%) |
| DFSPH | 2.31 | 2.37 | 6.62 | Pressure projection (75%) |
| Monaghan | 2.90 | 3.26 | 11.07 | Diffusion / switches (53%) |
| Monaghan-CD | 3.69 | 4.21 | 13.19 | Diffusion / switches (59%) |
| CompSPH | 2.59 | 2.73 | 5.46 | Forces / pair work (52%) |
| CRKSPH | 2.94 | 3.26 | 7.92 | Forces / pair work (60%) |
| PESPH-E | 5.71 | 6.50 | 14.85 | Diffusion / switches (65%) |
| PESPH-A | 6.04 | 6.74 | 15.18 | Diffusion / switches (64%) |
| GSPH | 2.62 | 2.64 | 6.77 | Forces / pair work (39%) |
| InutsukaGSPH | 2.77 | 2.74 | 5.60 | Neighborhood / support (33%) |
| MFM | 2.61 | 3.44 | 6.42 | Meshless geometry (56%) |
| MFV | 1.45 | 1.84 | 3.41 | Meshless geometry (50%) |
| DFSPH-predictor | 2.54 | 2.72 | 5.66 | Pressure projection (73%) |
| DFSPH-shift | 2.99 | 3.09 | 7.89 | Pressure projection (68%) |
| IISPH-FP64 | 1.82 | 13.47 | 51.43 | Pressure projection (73%) |

## Findings

Small/medium SPH steps change little between 4K and 64K, consistent with
substantial fixed launch/controller overhead. The Torch/Python label includes
Torch GPU work and host submission gaps; it is not a CPU-only measurement.

At 256K, delta pressure plus density/velocity diffusion account for about 80%
of its instrumented step. The two plain DFSPH solves account for 66%, with
projection geometry bringing the broader projection aspect to 75%. Monaghan
dissipation/switches account for 53–59%; PESPH dissipation 64–66%. CompSPH/CRK
forces and compatible pair work account for 52–60%, with support/correction
terms additional. MFM/MFV geometry costs 50–56%; reconstructed fluxes follow.
IISPH FP64 pressure projection costs 73% and viscosity 23%; this is not a matched
precision comparison with the FP32 rows.

Runner diagnostics and bookkeeping are a separate cost: at 256K, deltaSPH
has 6.76 ms integrator/layout versus 23.78 ms completed accepted-boundary interval;
plain DFSPH 6.62 versus 19.98 ms, and IISPH FP64 51.43 versus 100.46 ms. The timing
heatmap shows both metrics; integrator stage shares cannot explain time outside
that timer.

PESPH retains core Warp `_pinvKernel` twice per step, 20 measured launches per
profile. At 256K it costs about 0.027 ms (under 0.2% of instrumented step time),
inside dissipation. Both PESPH rows are therefore mixed; the other 42 size/method
cells have zero observed Warp launches. The helper is selected by the core
runtime-backend facade in `warpSPHCore/linalg/pinv.py`; native dense kernels
already exist in core `pinv/native`. A later dispatch repair should reuse them
while preserving Warp inline-helper and derivative contracts. No such repair
is folded into this measurement request.

## Measurement scope and provenance

Separate processes measure ordinary time and exclusive stage attribution.
Stage shares use the established core colors and engine hatching. Elapsed CUDA
stream time includes launch submission gaps and event overhead; it is not
kernel-active time. Instrumentation perturbation ranges from about −4% to +37%
in these short calls, so percentages identify broad costs rather than precise
unperturbed per-stage costs. Reported step medians come only from ordinary runs.

Initial owner gates missed composed DFSPH regions and meshless accepted-state
geometry. Benchmark-only wrappers now identify unchanged owner calls for twelve
refined profiles; initial evidence remains retained. All ordinary timings are
unchanged. No production profiling switch or numerical implementation changed.

Numerical frontend source 52d667c; core 77dd7a9; exact source archives and prebuilt
library SHA256s are pinned in the external protocol. Research sources are under
`core/research/native-backend/experiments/frontend-operators/native-scheme-profile-20261105/`.
Raw runs, logs, policies and figures are under external
`core/experiments/native-scheme-profile-20261105/`; selected figures/tables are
in `analysis-qualified/` (initial and superseded analyses remain available).
