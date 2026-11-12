# Linear solver ownership and contracts

`warpSPH.linalg` re-exports `warpSPHCore.linalg`. Shared iterative solvers and
small dense/pseudoinverse operations live in Core; scheme-specific pressure maps
and constraints remain with their numerical consumer. Integrator nonlinear solves
own their temporal residual and history.

A linear `matvec` must preserve its declared boundary closure. Pressure clamps,
nullspace projection, Dirichlet elimination and warm starts are part of the
consumer contract, not interchangeable solver implementation details.

## Convergence and execution

Relaxed Jacobi constraint statistics and a Krylov norm test
`||r|| <= atol + rtol ||b||` have different units and meanings. Preserve the
scheme's stopping statistic when changing a driver. Scheduled device checks may
freeze a converged iterate before the next host check; they must not replace the
actual residual test with a fixed budget. Report iteration caps and nonfinite
failures explicitly.

[Compute settings](../compute/README.md) control check scheduling and graph
selection. Graph capture requires compatible state/storage ownership and must be
qualified for the actual scheme. A captured fixed-shape map does not establish
changing-topology capture or native end-to-end execution.

## Derivatives

Solve-level derivatives require independent primal and transpose convergence
certification and declared nullspace/gauge handling. Clamping and capping are not
convergence certificates. Fixed-rank dense solves and singular/pseudoinverse
branches retain their own derivative restrictions. See the
[meshless and solve AD plan](../../NATIVE_MESHLESS_SOLVE_AD_PLAN.md),
[IISPH](../incompressible/IISPH.md) and [DFSPH](../incompressible/DFSPH.md).

Use `scripts/bench_solver_inventory.py` for isolated local measurements. Store its
output with external evidence or ignored reports, rather than appending timings
to this guide.
