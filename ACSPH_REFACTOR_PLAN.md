# ACSPH — implementation and performance plan

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).
[Numerical baseline, screening and retained results](ACSPH_PLAN.md).

## Current implementation

The qualified private controls were consolidated into explicit experimental
modules, followed by native C++/CUDA primal execution and host integration.
Local main includes both precision work and native AD infrastructure. Frozen
oracles and run-specific controls remain the reproduction authority; generic
module defaults alone are insufficient. Latest source-count/history controls
and unresolved accuracy differences are owned by ACSPH_PLAN.md, not repeated here.

Retained native tuning uses stable candidate compaction and lossless int32
scratch neighbour IDs when counts fit; offsets remain wide and larger inputs
retain int64 IDs. It preserves candidate order/duplicates, physical support,
first-converged iteration, histories and coverage-widening behavior. Convergence
readbacks remain. Cold Warp-host interop initialization before capture fixed an
eager fallback; graph-controller existence alone is not evidence of replay.

## Performance evidence

| Measurement | Result | Scope |
|---|---|---|
| Full-resolution captured FP32 solve | Native about 92–95 ms; optimized Warp 120–121 ms; earlier uncompacted control 344 ms | Same fixed 320k-fluid input, natural eight-iteration exit. Historical checkpoint before later numerical repairs; not a full-case throughput claim. |
| Restored seven-case FP32 row | Runner total 10.39 min / 88.13 ms per accepted step, 7,077 steps | Different cases combined; not a matched speedup benchmark. |
| Original-IC restored-source run | 52.12 min / 281.89 ms per step | Includes video/diagnostics/checkpoint compression and shared-GPU activity; not an exclusive benchmark. |
| Shared reporting repair | Delta-plus sloshing 25.21→10.55 min with exact trajectory/field parity | Framework reporting improvement, not an ACSPH numerical or solve-speed measurement. |

The ≥3× active-cost target and roughly 20 min/full FP32 objective were goals,
not demonstrated current full-case rates. Keep warm solve, allocation/copy,
eager warmup, graph capture/replay, reductions/readback, setup, diagnostics and
output costs separate. Reuse current shared reporting and matched timer scopes.

## Next implementation work

Follow [fast analytic integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
For ACSPH, first map the existing paper/reference wall terms into moments,
surface/cone classification, pseudo-time pressure/velocity residuals, shift/remap
and BDF history. Keep the restored particle-wall path as the control. Complete
VJP/JVP contracts for each changed operator; the existing BDF/helper stand-in and
small solve adapter do not qualify full ACSPH spatial or analytic-wall AD.

Before accepting an execution optimization, compare identical complete inputs:
accepted particle and auxiliary state, every residual/history sample, iteration
exit, caps/trim guards and coverage repair. Include changed-input graphs,
non-default streams where supported, restart/history ownership and pathological
candidate coverage. Then use fresh IC trajectories to test accumulated behavior.
Do not obtain speed from looser stopping criteria, fewer physical stages,
changed neighbour multiplicity or altered wall/shift physics.

Use focused maintained tests and existing captured-solve/restart diagnostics;
reuse unchanged qualified evidence. Kernel parity alone does not establish long
trajectory equivalence. Measure exclusive GPU performance only after correctness.

## Evidence

Native primal/source audits, complete failure/restart states, rejected tuning,
profiles and videos remain under `.tmp/acsph-newmark/native-primal-2026-11-09/`.
Latest row and fresh-IC subdirectories are listed in [ACSPH_PLAN.md](ACSPH_PLAN.md).
Historical frozen source, arithmetic/trim receipts and r2 oracle remain intact.
The non-r2 stale-namespace runtime is rejected. [Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); original refactor
plan is available at frontend Git `f3bbca40`.
