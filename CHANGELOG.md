# Changelog

## 0.8.1 — 2026-12-27

- Add opt-in reflected boundaries for compressible flow with stationary
  walls, translating pistons, moving discs and isolated convex polygons.
  See the [paired examples and limitations](docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair).
- Add shared CRKSPH settings, driven gas turbulence and magnetic test cases.
- Pair with warpSPHCore 0.8.2 and optional warpSPHBoundaries 0.2.1 for
  analytic wall geometry. Sampled walls remain the default where supported.

## 0.8.0 — 2026-12-20

Coordinated source release with warpSPHCore, warpSPHIntegrators and
warpSPHPlotting 0.8.0.

- Keep integrator stage clocks on device and use accepted clock observations
  in the runner.
- Repair density-diffusion derivatives for the DualSPHysics DDT1, DDT2 and
  DDT2Full modes. Check plain scalar diffusion against independent particle sums.
- Assign unique particle IDs across both sides of Sod so native thermal
  checkpoints can restart.
- Consolidate frontend configuration, case and runner code. Retire superseded
  research drivers and retain the maintained reproduction entry points.
- Require PyTorch 2.10 or newer, with 0.8.0 minimums for the coordinated packages.

## 0.7.1 — 2026-11-03

Coordinated GitHub checkpoint with warpSPHCore and warpSPHIntegrators 0.7.1.

- Add opt-in fixed-count Morton particle layouts, persistent particle identity,
  UID-ordered exports and declared boundary/ghost/body/source adapters.
- Preserve accepted continuation, numerical histories and supported FD-JFNK
  inputs across layout changes; retain native solver and CUDA graph paths.
- Integrate eager whole-row chunked neighbours and replicated-state multi-GPU
  execution, native checkpoints, rank/partition changes and allocation recovery.
- Include the committed native incompressible solver, ACSPH, driven compressible
  flow and memory/lifetime improvements accumulated since the prior checkpoint.
- Require warpSPHCore>=0.7.1 and warpSPHIntegrators>=0.7.1.

Input ordering remains the default. Chunked execution retains documented eager
periodic support limits; native C++ backend development, population changes and
physical inlet/outlet models remain separate. See the particle-layout integration
report and individual numerical qualification records for supported scope.
