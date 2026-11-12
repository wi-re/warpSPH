# Native meshless and solve AD — scope and extensions

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).
[Continuation guide](NATIVE_MESHLESS_SOLVE_AD_HANDOFF.md).
Code is integrated in the [common local-main baseline](NATIVE_FRONTEND_PORT_HANDOFF.md#baseline).

## Qualified scope

| Area | Contract | Limits |
|---|---|---|
| Godunov/Inutsuka | Repaired local VJP/JVP, scalar records and bounded floor/contact products; CPU/CUDA FP32/FP64 owner qualification | CUDA HLLC primals have disclosed rounding differences within existing tolerances; no bitwise claim for that route. |
| Actual MFM/MFV | Full-rank, single-population, fixed CSR, closure `none`, orders 1/2, W2/W4/W6/cubic/quintic/B7; geometry, reconstruction, limiter, flux and conserved time composition; prescribed tensor dt/gamma | Projected closure, deficient rank, chunked/distributed AD, automatic timestep selection, other kernels and higher derivatives unsupported. Prepared graph evidence assumes fixed rank. |
| Residual/solve AD | Core residual JVP/VJP/transpose, verified tangent/adjoint solves, nullspace/gauge/restriction contracts and separate finite-iteration AD | Root and transpose convergence must be independently certified; a cap is not convergence. Moving rank/nullspace and whole-implicit-solve capture unsupported. |
| Native IISPH adapter | Opt-in declared Dirichlet residual, real pressure/history/geometry dependencies and three composed steps | Small-system evidence is not general closed-domain or production clamped-Jacobi qualification. |
| ACSPH reuse | Actual BDF/incremental helpers in an isolated coupled spatial stand-in | Full production spatial, wall/contact/surface and analytic-boundary AD remain unqualified. |

Discrete membership, winding, limiter/floor/fallback/retry choices use their
selected branch. Continuous inputs to those choices remain attached. A converged
root has zero initializer derivative; finite-iteration differentiation retains
the initializer and actual algorithm. Closed pressure systems require verified
left/right nullspaces, compatibility and a consistent gauge, not an assumed
constant mode. Preserve true aliases, history ownership and checkpoint replay.

## Next work

Current priority is [fast analytic-boundary simulation AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase).
Complete each changed operator's primal, VJP and JVP contracts and validate
independent differences/products through real short trajectories. Do not detach
geometry or treat local derivatives as complete scheme support. Use
[the ACSPH residual integration design](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_acsph_ad_integration_path_2026_11_09.md)
when reaching its spatial/history coupling; epsilonV alone is not a full implicit
root certificate.

Large-system prepared/fused Krylov and uncontended GPU timing are separate open
performance tasks. Cached IISPH fields and explicit tiny-system LU are qualified;
default GMRES and production Jacobi settings remain unchanged. Matched profiles
show genuine GPU tape/wide-product cost as well as tiny-fixture/contention effects.
No physical optimization or new numerical default follows from these timings.

## Evidence

- [Qualification and exact limits](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_meshless_solve_ad_2026_11_09.md).
- [Timing audit](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ad_timing_audit_2026_11_10.md).
- Local merge and binary provenance (historical Git `warpSPH@582278b96686:docs/native_ad_local_merge_2026_11_10.md`).
- [Inverse-task conditioning/physical limits](NATIVE_INVERSE_VALIDATION_PLAN.md).

Separate launch/import/installed-no-Warp gates are retained. Immutable receipts
are under `warpSPHDevelopment/core/experiments/frontend-native-meshless-solve-ad-20261109/qualification-r1`
and `native-ad-timing-audit-20261110/r1`. Preserve sources, libraries and failed
controls; never rerun sealed finalizers. [Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior plans at
frontend Git `f3bbca40`. No implementation is changed by this condensation.
