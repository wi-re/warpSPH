# Native meshless and solve AD follow-up

Index: [PLANS.md](PLANS.md). Started 9 November 2026, separate from the completed
N0–N3/M4 port. [Fresh-session handoff](NATIVE_MESHLESS_SOLVE_AD_HANDOFF.md).
[Qualification and limits](docs/native_meshless_solve_ad_2026_11_09.md).

| Phase | State | Qualified result |
|---|---|---|
| A0 isolated baseline | Complete | Frontend 23de8c7c / Core c2b8aaf / boundaries 5ac7bf1 verified; dedicated paired codex/native-meshless-solve-ad worktrees. |
| A1 Godunov/Inutsuka | Qualified CPU/CUDA FP32/FP64 | Independent differential repairs in native and Warp, scalar-record snapshots, local kernel partials, floor/contact controls. Unchanged tolerances; CUDA HLLC rounding is disclosed separately from bitwise claims. |
| A2 actual meshless | Qualified supported scope | Actual full-rank fixed-CSR closure-none MFM/MFV, six smooth kernels, reconstruction/limiter/material/time/flux/conserved temporal composition. Native CUDA accumulator defect fixed; true aliases and changed-input prepared graphs pass. |
| A3 solve adjoints | Qualified supported scope | Residual/JVP/VJP/transpose actions, verified implicit roots and independent adjoint solves, distinct fixed-iteration AD, nullspaces/gauges/restrictions; real native IISPH Dirichlet residual and three composed steps. |
| A4 ACSPH reuse | Foundation and isolated feasibility qualified | Actual BDF/incremental helpers in a coupled spatial stand-in pass both products/devices/dtypes; concrete physical-residual/history/wall/contact/surface integration path. No production ACSPH changes or full spatial-wrapper port. |

## Contract and limits

Frozen discrete choices retain continuous geometry dependencies. Explicitly
unsupported: projected/deficient/chunked/distributed meshless AD, automatic
timestep selection, unqualified kernels, higher derivatives and whole-implicit-
solve capture. Implicit derivatives require a locally unique, sufficiently
converged declared residual and a verified transpose solve; finite algorithms
retain their own derivatives. Closed pressure nullspaces require validated bases
and compatibility, not an assumed constant mode.

Separate launch/import/real installed-no-Warp evidence gates pass. Fresh builds,
source/library provenance, failures-before-repair and bounded runtime/memory
measurements are retained in new external receipts. Earlier sealed archives and
finalizers are untouched. GPU work used the shared lock; peers were not stopped
or messaged. Original checkout changes, Focus, FP32 settings/defaults and
existing tolerances are preserved. No merge or push.

## Checkpoints

A0 registration preceded investigation (826ae6d2). A1 CPU increments e971849e /
e3a27b36 and Core 45fb9e8/504e56c established independent differential evidence.
A2 CPU increment frontend 683d1467 / Core b2aef22 enabled actual meshless paths.
A3 CPU increment frontend 3eafe23f / Core 8c65553 added the root foundation and
real pressure residual. Core 0ad1b0b fixes the independently diagnosed CUDA array
initialization and qualifies true aliases. Frontend a1949424 preserves the original Warp accumulator statements and adds
changed-input meshless capture and cold HLLC controls. Final qualification: Core 145 pass / 4 skips
CPU, 149 pass CUDA; complete frontend consumers 113 pass / 4 skips CPU, 117 pass CUDA per precision;
A1 complete owners 590/605 CPU, 602/617 CUDA. Details, exact logs and artifact
hashes live in the fresh-session handoff and qualification report.

No requested supported-scope implementation remains pending. Future projected
closure/automatic timestep/ACSPH spatial ports are explicit extensions, not
unreported partial completion of this follow-up.
