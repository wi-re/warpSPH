# Local integration of native AD — 10 November 2026

The user authorized merging the completed native AD work and its practical
follow-ups into the local main repositories. Core main fast-forwarded from
c2b8aaf to2054c77, followed by documentation closeout 02dfc282.
Frontend mergebfd56a39 combines existing ACSPH parent a271a5bf with AD branch1f97bd4e; a subsequent documentation commit records this verification closeout.
No push was requested or performed. Boundaries remains5ac7bf1; research remains
separately committed on codex/native-inverse-validation-20261110 at8441068.
Quartz and its unrelated uncommitted changes were not modified.

## Merge preservation

PLANS.md was the only overlapping file, with two content conflicts. Both sets
of decisions were retained along with the current ACSPH port link/status and
native AD/inverse follow-up rows. The Focus paragraph is byte-identical to the
pre-merge main. All 97 other paths changed by the independent main work retain
those exact bytes. All 37 AD package/test paths retain the qualified branch
bytes. No implementation conflict, numerical edit, tolerance or default change
was needed for integration. Historical no-merge and pending entries in the
imported plans are superseded by this closeout.

## Integration checks and binary provenance

Fresh CPU caches compile both merged packages; a fresh CUDA cache compiles Core.
Frontend CUDA checks load the previously qualified AD-owner binary pinned at
SHA256 aafec49744aca084951f0b15a7199267ffaa1e3cf5e89fda882fb8062ebdbb50,
with merged-main Python and the fresh Core CUDA binary. Those AD package/test
paths are unchanged by integration. This validates selected Python/AD integration
while inheriting the existing frontend C++ owner qualification; it is not a new
complete frontend CUDA compilation certificate. Source-file hashes/native-source
digests, build commands, logs, JUnit results and library hashes are external.
GPU work was sequential under /tmp/warpsph-gpu-coordination/gpu.lock. Occupancy
was inspected; existing processes were left alone. These are correctness checks,
not performance measurements or a new simulation campaign.

| Selection | Passed | Skipped |
|---|---:|---:|
| cpu-core | 156 | 5 |
| cpu-frontend-float32 | 43 | 3 |
| cpu-frontend-float64 | 43 | 3 |
| cpu-integration-ac-warp-owner | 19 | 0 |
| cuda-core | 161 | 0 |
| cuda-frontend-float32 | 46 | 0 |
| cuda-frontend-float64 | 46 | 0 |

Total: 514 passed, 11 skipped. Core tests parameterize FP32/FP64;
frontend AD tests run separate configured FP32/FP64 processes. Checks cover
independent conditioned Godunov/Inutsuka products, actual MFM/MFV geometry/flux
and temporal maps, residual/transpose solves, BDF/history feasibility, real
CompSPH position/mass/gamma trajectories, rigid pose/history, true aliases,
search lifecycle and changed-input CUDA graphs. The 19 ACSPH compatibility tests
are CPU fixtures and run once with their declared Warp backend.

Setup/selection failures and a cancelled redundant build are preserved: the first attempt lacked
Ninja on PATH (147 downstream build failures; no completed native build). The
corrected attempt used the existing /tmp/warpsph-build-tools toolchain. The
orchestrator also invoked Warp-owned ACSPH fixtures under forced native policy;
six fail on unavailable Warp exports/default expectations in the CPU invocation. Those same unchanged
fixtures pass 19/19 in their declared backend. The corresponding orchestrator
exit1 is not a passing scientific result; the table uses the individually
verified intended-owner child results. An optional full fresh frontend CUDA
rebuild was cancelled after 1405 s while assembling large unchanged units. Only
the verified descendants of this task's build wrapper were stopped; no peers
were stopped. Its partial test XML contains missing-library/build-interruption
failures and is not a numerical result. The r3 selected GPU checks instead use
the explicitly pinned qualified binary above. No xfail, test edit, tolerance
change or assertion that the cancelled fresh combined build passed.

The distinct earlier launch-free, import-free and real-installed-without-Warp
qualification gates remain separate inherited evidence for their supported AD
owners. This merge check does not assert a new installation gate or full ACSPH
spatial adjoint support. Old sealed receipts/finalizers were not altered or rerun.

Evidence: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-ad-local-merge-20261110/r1.

## Scope after integration

A1–A5 retain their qualified supported scope. I0–I3/I6 and bounded I4/I5/I7
results remain available. The I8 analytic-boundary AD/energy/stability blockers
and I9 independently failed long gradients remain explicit. I10 is a literature
assessment; I11 is a proposed Quartz design, with trainability and resolution
transfer ahead of performance. No neural training or statistical adjoint was
implemented by this merge. Large pressure solves/gauges/transpose scalability
and full production ACSPH spatial differentiation require further qualification.

Continue from the main-checkout NATIVE_MESHLESS_SOLVE_AD_HANDOFF.md and
NATIVE_INVERSE_VALIDATION_HANDOFF.md. The isolated branches retain the original
qualified development history for comparison.
