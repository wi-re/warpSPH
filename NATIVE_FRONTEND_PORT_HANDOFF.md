# Native frontend port: fresh-session handoff

Updated 7 November 2026. Start here, then consult the detailed
[port plan](NATIVE_FRONTEND_PORT_PLAN.md) and [plan index](PLANS.md).

## Test footprint — completed 7 November 2026

Completed: maintained [focused selections](docs/native_test_selection.md) collect
53 sum routine / 472 owner / 1,333 exhaustive and 39 polynomial routine /
91 owner / 179 exhaustive cases per device/precision. The reduced GPU FP64
sum routine passed **53/53**, zero skips, in 21.695 seconds. Exhaustive suites
were only collected, never executed. Prior archives remain unchanged.

Original task, retained for audit: the user explicitly required reducing tests run
on every check. **Do this before implementing Liu/MDBC or another operator.**
More than 26,000 tests per checkpoint is excessive. The polynomial checkpoint
alone repeated 12,597 CPU and 12,686 GPU core regression cases, in addition to
owner, reference-parity and frontend checks. These were explicit campaign
selections; do not assume they are the repository's default pytest selection.

1. Inspect suite parametrization, campaign selections and archived JUnit counts
   without executing the full suites. Identify repeated Cartesian products and
   repeated checks of unchanged owners. Start with
   `/tmp/run_covariance_explicit_final_r6.py` and
   `/tmp/run_polyfit_final_r1.py`; retained copies are in the evidence archives.
   `/tmp/run_sum_cpu_final_r2.py` already avoids the broad core regression when
   core sources are unchanged, but its owner/parity matrices also need review.
2. Establish a maintained, documented selection for routine edits: affected
   owner tests, representative primal/reverse/JVP contracts and only directly
   affected integration checks. Inspect dependencies before selecting tests.
   Keep finite-difference gradchecks and relevant capture/determinism/boundary
   regressions; avoid checking every independent axis in every combination.
3. Keep exhaustive kernel/support/dtype/device sweeps explicitly opt-in. Define
   when shared-kernel changes warrant a broader sweep. Reuse prior qualification
   when source and relevant dependencies are unchanged. Do not rerun every
   device and precision after documentation or matrix-only edits.
4. Provide concrete commands and collected counts for routine, owner-closeout
   and exhaustive selections. Run the reduced representative selection once,
   record its count/results and update this handoff/plan. Do not use an exhaustive
   run to validate the test-selection change itself. Aim for tens of routine
   checks where practical; explain any larger necessary owner selection.

Preserve useful regression cases and existing evidence. Do not reduce counts by
relaxing tolerances, concealing missing contracts or deleting meaningful coverage.
Capability badges describe the checks actually performed, not the size of a run.

## Checkpoint and next work

| Phase / substep | State | Result / next action |
| --- | --- | --- |
| Core density, interpolation, gradient, divergence, curl, Laplacian | Complete | Full reference-supported primal, ordinary reverse and directional-product contracts qualified. |
| Covariance and density position-HVP | Complete | Higher derivative, sparse/deterministic and capture contracts qualified. |
| CRK volume, moments and density preparation | Complete | Preparation-chain AD qualified; inherited full-factor capture limitation is explicit. |
| Polynomial moments / RHS | Complete | Assembly and product reverse qualified; full-fit capture inherits shared constructor/Torch limits. |
| General sum | Just completed | Field reverse, native dual/tangent reverse, source-gate semantics, six captures and accepted color-field dam-break controls pass. |
| Test selection | Complete | Maintained routine/owner/exhaustive runner, archived count audit, 53/53 representative GPU checks pass; see focused selection document. |
| Liu | Complete | FP64 CPU 77 + 3 CUDA skips / GPU 80; FP32 routine CPU 34 + 2 skips / GPU 36. First-order native reverse/JVP, conditioned solve, borrowed-grid and three capture checks pass. |
| MDBC | **NEXT** | Finish its no-penetration response reverse/JVP and affected boundary composition. |

**Foundations: 13/13 complete; zero native core partial rows.** The wider
frontend still has 41 rows missing native AD. See the categorized
[capability matrix](docs/operator_capabilities/index.html) for per-mode evidence.
The full phase table and later dependency order remain in the detailed plan.
Backward and VJP share a reverse capability; retain scalar-loss and weighted
cotangent checks. Keep inherited reference limitations distinct from new native
gaps, and report new gaps prominently. After each operator, send the phase table
with results and NEXT clearly marked. Mention alternate-platform support only
when its status changes.

## Use the existing worktrees

| Repository | Checkout | Branch / committed checkpoint before this handoff |
| --- | --- | --- |
| Frontend implementation | `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH` | `codex/native-frontend-operators`, `d7a021b` (tracker); implementation `f2ca31b` |
| Core implementation | `/tmp/warpsph-native-frontend-core` | `codex/native-frontend-operators`, `1ee8d54` |
| Research | `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend` | `666b993`, unchanged |
| Project entry / mirrored docs | `/home/lu26029/dev/warpSPH` | `main`; implementation is in the worktrees above |

The frontend receives an additional handoff commit after `d7a021b`; inspect
`git log -2` for its exact hash. Do not start operator edits in the main checkout,
create replacement worktrees, merge branches or reset existing work. Main has
unrelated gallery-script edits which this checkpoint leaves intact. Inspect
status on entry because another session may have made changes.

Read applicable repository instructions. Core `AGENTS.md` requires focused
owner/device selections, evidence outside the source tree, and
`python scripts/check_repository_layout.py` before core commits. Use targeted
staging. Disposable probes belong under `/tmp`; maintained test selectors and
regression tests belong in their owning repository.

## Runtime and evidence

The sandbox has no GPU access. Use the host `warp` conda environment via an
approved escalated command for GPU numerical work. Do not diagnose sandbox GPU
visibility as a system failure. Disk was freed after thousands of saved
trajectories were removed; check actual space before a substantial campaign.

Latest qualified runtime wrapper: `/tmp/warpsph-liu-python-r2.sh` (fresh-cache successor to the sum wrapper).
It selects the frontend/core worktree sources, native operators, GPU native
build, the `warp` Python and `/tmp/warpsph-liu-r2-build` extension cache.
Its retained copy is in the sum evidence archive. Frontend imports require the
supported Warp core backend plus native OPERATORS and
`warpSPHBootstrap.bootstrap(precision=...)`; setting the entire core BACKEND to
native before frontend import fails existing shared Warp helper declarations.
Follow the archived commands rather than inventing an import sequence.

Before editing/rebuilding C++/CUDA, clone a fresh extension cache and repoint the
wrapper. Never overwrite a shared library mapped by a running process. Wait for
exclusive GPU access for timing measurements; the user requested clean timings.

Evidence root:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/`

- `native-frontend-liu-ad-20261107-r1`: COMPLETE; implementation 6890829, focused final CPU/CUDA results, raw failures/probes, source hashes and runtime.
- `native-frontend-sum-ad-20261107-r1`: COMPLETE; receipt, compact evidence,
  reproduction commands, checkpoint, raw results and source/script snapshots.
- `native-core-polyfit-ad-20261107-r1`: COMPLETE; includes the broad core
  regression results to inspect when reducing test scope.
- `native-core-crk-density-ad-20261107-r1` and
  `native-core-crk-moments-ad-20261107-r1`: previous preparation checkpoints.

Preserve archives and failed-run evidence; do not overwrite completed runs.
Simulation badges qualify accepted primal controls, not simulation-level AD.

## Lightweight documentation / matrix checks

Run these from the **frontend implementation worktree**, only when relevant:

```sh
python scripts/build_operator_matrix.py --core /tmp/warpsph-native-frontend-core --check
python -m unittest discover -s tests -p test_operator_matrix.py
git diff --check
```

The standard-library matrix tests need no numerical imports. System Python has
no pytest; numerical tests use the runtime wrapper. The main matrix is a mirror;
its generator, maintained qualification metadata and tests live in the frontend
worktree. This handoff checkpoint requires no numerical suite rerun.
