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

## Resume here in the next session

This matrix is the retained baseline for subsequent optimization. Do not replace
its runs with new results; create a fresh study/output root for comparisons.
The numerical baseline is frontend `52d667c` / core `77dd7a9`; the matrix and
initial analysis handoff are committed in frontend `2e4021e`, research `8598bb4`.
The active branch is `codex/native-frontend-operators`, frontend worktree
`/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH`; paired core
worktree `/tmp/warpsph-native-frontend-core`. Read applicable AGENTS.md first.

Authoritative retained artifacts:

- Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-scheme-profile-20261105/`.
- Selected results: `analysis-qualified/summary.json`, `profile-table.csv`,
  `detailed-stages.csv`, `scheme-stage-shares.png`, `scheme-step-times.png`.
- Provenance/checks: `protocol.json`, `final-receipt.json`, `complete.json`,
  `complete-refined.json`, `paired-profile-validation.json`.
- Reproduction sources: `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend/experiments/frontend-operators/native-scheme-profile-20261105/`.
  `entry.py`/`run.py` own policies and commands; `entry_refined.py`/`run_refined.py`
  add the missing benchmark owner boundaries; `analyze.py` selects final results;
  `verify.py` checks exact ordinary/profile endpoints and resolved configuration.
  `python-wrapper.sh` preserves the environment launcher used for the campaign.
- Source archives and exact libraries remain in the sibling evidence study
  `native-neighborhood-20261105/retention/`, including `frontend-source.tar`,
  `core-cooperative-source.tar` and `warpsph_native_cooperative_stable_gpu.so`.
  The protocol records their paths/hashes. Its frozen source paths are under
  `/tmp`; restore from the retained archives if absent, checking hashes and
  preserving any existing directories. Raw results do not depend on `/tmp`.

The user's final question identified an important interpretation and optimization
follow-up: CRKSPH's blue bar combines adaptive support with neighbor search.
Most of its small-size Torch/Python cost is the existing Owen support controller,
not list construction. The measured support solve is:

| Mean ms per step | 4,096 | 65,536 | 262,144 |
| --- | ---: | ---: | ---: |
| Native moment/validity calls | 0.161 | 0.236 | 0.497 |
| Torch/Python support controller and submission gaps | 0.767 | 0.699 | 0.392 |

There are no list rebuilds in this CRK measured window. Native support moments
and Verlet validity run twice per step; the separate adjacency handoff costs
about 0.010 ms. The remaining controller uses Torch LUT search/interpolation,
FP64 table conversions, support arithmetic/clamps, reductions/convergence,
and the host-side validity decision. Relevant owners are
`modules/adaptiveSupport/optimalSupportOwen.py`, `owenLUT.py`, `stage.py` and
core `radiusSearch/native/nt_verlet.py`.

When optimization resumes, separate adaptive-support and search colors first;
then isolate/fuse the support LUT/update/reduction chain using existing native
moment outputs, retaining the numerical method, dtype behavior, validity and
continuation contracts. This is a follow-up candidate, not an implemented fix.
PESPH's residual core pseudoinverse dispatch is another small coverage follow-up.
The user has ended this session; no additional runs are pending or scheduled.
