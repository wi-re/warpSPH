# Frontend cleanup and maintenance

## Scope and stage order

On 18 December 2026, the user authorized Stage 1 with review before each
subsequent stage and separate plan, policy and implementation commits. The
user then directed merging `dev` into local `main` and continuing frontend
cleanup there. Stage 1 was verified on `codex/frontend-cleanup` from main at
`687eee16` and integrated alongside the `dev` research work. Preserve
unpublished work on its owning branches.

The audit identified 423 tracked files in `scripts/`, including 86 top-level
probes. The user identified script size as the main concern, with `src/`
secondary, and agreed to complete the SPHERIC Test Case 10 ownership migration.
Review scripts after ownership is clear and address verified correctness
issues before broad removals. The [audit and proposed gates](reports/frontend-audit-20261218/README.md#proposed-staged-validation)
identify preexisting edits and record the [bounded Taylor–Green runner
evidence](reports/frontend-audit-20261218/execution.md).

1. **Ownership and installed baseline.** Apply the [repository layout and
   transfer policy](docs/development-artifacts.md). Confirm the installed
   console command and Python runner outside the source checkout. State the
   supported dependency versions and check the declared Warp and native
   entry points independently. The audit found a Python floor mismatch, a
   missing default sloshing motion input in the wheel, and a native import
   that requires Warp.
2. **Scripts, correctness and configuration.** Verify live script consumers
   and specific rule violations. Address terminal failure status, disabled or
   ineffective free-surface detection, and tilted gravity before bulk removal.
   Verify the effective cylinder-wake settings and the exact-delta driver
   constraints in dam break and sloshing. Preserve published solver choices
   unless independently qualified.
3. **Execution and test contracts.** Qualify accepted-step status, CUDA
   replay, restart and exports on matched CPU/CUDA workloads. Keep the
   baseline and independent numerical checks and record timing scopes.
4. **Sloshing-tank benchmark and reviewed transfers.** Keep reusable
   forcing and its input interface in warpSPH, the protocol and comparisons in
   warpSPHCases, and full-resolution raw data and video with their provenance
   in external evidence. Follow the [Cases reproduction requirements](../warpSPHCases/docs/PAPER_REPRODUCTIONS.md)
   and the [sloshing-tank study](../warpSPHCases/reproductions/soutoiglesias2011/specialized/spheric10/README.md).
   Preserve the existing roll input until a fresh
   wheel can run the default case and the successor matches roll and
   resulting forcing. Verify Cases and frontend script consumers through
   Sensor 1 comparison output before retiring old paths. Review other
   transfers and removals individually.
5. **Scheme and operator cleanup.** Consolidate only after equivalent
   behavior and ownership are demonstrated. Keep independent oracles,
   physical models and fresh stage evaluations.
6. **Scripts and research infrastructure.** Inventory every remaining
   script and its consumers. Preserve independent references and supported
   commands. Archive historical workflows with their inputs and provenance,
   verify successors before transfer, and check retained run policies and
   public commands from a clean checkout.

For analytic walls, follow curvatureBoundaries' repository rules and its
[shared benchmark order](../curvatureBoundaries/PLAN.md#cleanup-before-further-solver-or-boundary-development).
The 14 December integrated boundary baseline was `5ec9f7c2`. Exposed free
surfaces require an active detector that the selected scheme uses. Preserve
cylinder support for the three-dimensional flow study, and keep element-only
and mixed-probe coverage distinct. Require a short admitted element-wall run
and restart before claiming installed element support.

### Stage 1 verification

- The frontend metadata now follows the Integrators Python 3.11 floor.
  Wheel resolution rejected target 3.10 and accepted 3.11. The executed
  source and wheel checks used Python 3.13.14.
- The isolated Warp wheel passed dependency checks, catalogue discovery
  and CPU Sod precision/override setup. The documented CUDA Taylor–Green
  run completed six steps in the source control with Boundaries and in
  the installed wheel without it. All 47 numeric HDF5 datasets were finite
  and exactly equal. The recorded times, positions, velocities and densities
  also matched the pre-cleanup trajectory. Both videos decoded six frames.
- The native wheel passed dependency checks, public imports, case help and
  Sod and Taylor–Green CPU setup with Warp, Plotting and Boundaries absent.
  Native kernel and trajectory qualification use the separate
  [native validation path](docs/native_installation.md).

The [Stage 1 evidence](reports/frontend-stage1-20261218/README.md)
records the original clean-source import findings. Stage 2 addressed the
retired cylinder-wake gallery import. Stage 4 verified installed
sloshing-tank motion and forcing parity.

### Worktree and storage cleanup before Stage 2

On 18 December 2026, the user approved reconciling the frontend's worktrees,
local branches, stashes and storage before Stage 2. Compare each checkpoint's
commits with local `main` and review worktree contents, consumers and evidence
before retiring it. Preserve unpublished commits, dirty work and run evidence
with their owners.

The [retirement review](reports/frontend-audit-20261218/worktree-retirement.md)
records six pruned stale registrations and ten retired clean checkouts.
Seven linked checkouts remain. `dev` holds uncommitted work, native AD has
external source consumers, and five have commits outside `main`.
The [branch reconciliation](reports/frontend-audit-20261218/branch-reconciliation.md)
records the retained checkpoints. The [local recovery bundle](reports/frontend-audit-20261218/recovery/README.md)
preserves branch and stash history and local changes. The [worktree recovery guide](reports/frontend-audit-20261218/recovery/linked-worktrees.md)
covers saved metadata and the additional reflog commit.

The complete chunked planner and meshless balance scratch trees retain about
44.4 GiB in the [external evidence archive](../warpSPHDevelopment/core/archives/frontend-worktrees-20261218/README.md).
Those bytes remain allocated on the same filesystem after retirement. The
[storage review](reports/frontend-audit-20261218/storage-post-merge.md)
records the evidence, shared file blocks and independently allocated cleanup
candidates.

### Stage 2 on local main

On 18 December 2026, the user authorized Stage 2 on local `main`. It reviewed
script consumers and corrected terminal status, exposed-liquid setup, tilted
gravity, Sun 2017 wake configuration and ACSPH exact-delta driver selection. The [Stage 2 evidence](reports/frontend-stage2-20261218/README.md)
records the configuration, physical and execution checks.

The sampled DFSPH and IISPH projection paths still lack a stage consumer for
the configured free-surface detector. Exposed configurations warn and remain
diagnostic. Whether either method needs explicit classification is an
[open projection research question](SCHEME_CLEANUP_PLAN.md#open-research-on-exposed-projection-flows).
Stage 4 records the individual script retirements and the sloshing-tank
benchmark transfer.

### Stage 3 verification

On 18 December 2026, the user authorized Stage 3 on local `main`. The
[Stage 3 evidence](reports/frontend-stage3-20261218/README.md) records the
accepted-step, CUDA replay, adaptive output and checkpoint controls, plus
the clean-archive verification. The [retained 32 MiB](reports/frontend-stage3-20261218/execution.md#pipelined-live-allocation)
was a cuBLAS workspace for the Taylor–Green pressure diagnostic. In the
[allocation check](reports/frontend-closeout-20261219/allocation.md), the
single-threaded stream pool reused 32 workspaces after reaching 1 GiB.
The runner leaves workspace management to PyTorch.

### Stage 4 verification on local main

On 18 December 2026, the user authorized Stage 4 on local `main` and
chose “sloshing-tank benchmark” for SPHERIC Test Case 10 in prose.

The [Stage 4 evidence](reports/frontend-stage4-20261218/README.md) records
the installed 20 kHz motion input, forcing parity, reproduced Sensor 1
comparisons and 29 individually reviewed script retirements. The
[benchmark archive](../warpSPHDevelopment/core/experiments/spheric-tc10/2026-12-18-legacy-benchmark/README.md)
preserves 28 original assets and a separately inventoried local PDF.
The [fixed-wall run archive](../warpSPHDevelopment/core/experiments/spheric-tc10/2026-12-15-fixed-walls/README.md)
retains both original 7-second trajectories and their pressure results.
The installed-wheel Cases demonstrations covered 0.05 seconds for both
wall types. The [historical script archive](../warpSPHDevelopment/core/experiments/frontend-script-retirements/2026-12-18/README.md)
and the [September launcher archive](../warpSPHDevelopment/core/experiments/spheric-tc10/2026-12-18-legacy-benchmark/frontend-script-retirement/README.md)
preserve retired workflows and their evidence.

### Stage 5 verification on local main

On 18 December 2026, the user directed continuation on local `main` after
Stage 4 review. The [Stage 5 evidence](reports/frontend-stage5-20261218/README.md)
records the external work correction for Monaghan, GSPH and Inutsuka GSPH,
including gradient checks through acceleration overrides. In the forced
Rayleigh–Taylor CUDA fixture, median stage time rose 1.85–2.46% for GSPH
and 1.27–1.37% for Inutsuka GSPH across two comparisons. DFSPH now shares
projection preparation while retaining each order's pressure history and
post-drift geometry. The sampled cases skip a discarded pass. The lazy API
preserves ordered names and owners. Flat restart identifies chunked files
before decoding them. Wave fields and damping use particle precision during
initialization. Sampling and wall rejection tests exercise the current interfaces.

Two pre-existing FP32 issues remain open. The DFSPH predictor's uniform
transport error exceeds the unchanged `2e-5` limit on CPU and CUDA.
Six CPU IISPH tests encounter nonfinite pressure during lattice relaxation
before they reach the checkpoint or stepping assertions. Both occur in
periodic fixtures, separate from the [exposed-surface research](SCHEME_CLEANUP_PLAN.md).

### Stage 6 on local main

On 19 December 2026, the user approved Stage 6 and deferred deeper source
changes. Review the accumulated local work before any further stage or push.

The [script review](reports/frontend-stage6-20261219/README.md) covers all
394 paths at `f6123213`. The [external archive](../warpSPHDevelopment/core/experiments/frontend-script-retirements/2026-12-19/README.md)
preserves 205 retired scripts, 68 scratchpad files and a campaign-only test.
The checkout retains 189 original script paths and one shared timeout helper.
Full sweeps and the updated research drivers use the existing runner and
viewer. Full sweeps require VisPy. The historical 1D wall comparison still
uses Matplotlib profiles.

The user requested a follow-up for the [zero gradients](reports/frontend-stage6-20261219/gradcheck-ddt.md)
in warpSPH's DDT1, DDT2 and DDT2Full. The [repair](reports/ddt-ad-20261219/README.md)
passes all 30 delta-SPH gradient checks and the targeted CPU and CUDA
derivative tests. DDT calls were faster on the test lattice. Ordinary
delta-SPH took about 5% longer on the FP64 32-lane grid path.

### Pre-push review

On 20 December 2026 the user authorized the remaining engineering checks
and final integrated review. Both 1D Sod samplers now assign unique IDs
across the entire state. All three [thermal restart cases](reports/frontend-closeout-20261219/thermal.md)
pass with the original checkpoint validation. The [plain-gradient test](reports/frontend-closeout-20261219/cancellation.md)
now checks signed particle sums on two irregular layouts. Measuring accuracy
as particle disorder varies remains a research question.

The [integrated review](reports/frontend-closeout-20261219/README.md)
covered 1,020 distinct tests. Three needed unavailable Spheral captures.
Both installed backends passed the Sod checks. Stage 7 remains deferred.

### Coordinated 0.8.0 release

On 20 December 2026 the user requested a dependency-first GitHub checkpoint,
synchronized versions and requirements, publication of eligible wheels and
a second push. Verified the first main branches at Core `631bae9`,
Integrators `ae6e47d`, Plotting `d0e3020` and warpSPH `f4b82a86`.
The Integrators and Plotting revisions used by the pre-push review are now
reachable on GitHub.

Published the four 0.8.0 wheels from Core `9ac5d9e`, Integrators `7565280`,
Plotting `811204a` and warpSPH `4622b59a`. Public downloads match the
[validated wheel hashes](reports/release-0.8.0/SHA256SUMS). Both
[installed stacks](reports/release-0.8.0/installed-stack.md) passed
dependency checks, CLI configuration and 1D Sod sampling in both precisions.
See the [installation guide](README.md#install) for the coordinated requirements.

On 20 December the user selected a Core-only 0.8.1 patch and GitHub fixes
for the release workflow failures. The original local installation checks
used Python 3.13 and missed a Core import error on Python 3.10 and 3.11.
Published [Core 0.8.1](https://pypi.org/project/warpSPHCore/0.8.1/) from
`16e463e` and verified the public wheel against the tested artifact.
The [installed checks](reports/release-0.8.0/actions/README.md) cover
Plotting on Python 3.10, the four wheels on 3.11 and both backends on 3.13.
The [Core](https://github.com/wi-re/warpSPHCore/actions/runs/50690955027)
and [Integrators](https://github.com/wi-re/warpSPHIntegrators/actions/runs/50692667955)
test suites passed with unchanged solver behavior and accuracy thresholds.
The Integrators follow-up at `151a5d9` uses a deterministic spatial probe
for the Rosenbrock gradient check. Integrators
[deployed its documentation](https://github.com/wi-re/warpSPHIntegrators/actions/runs/50692667949).
[Plotting](https://github.com/wi-re/warpSPHPlotting/actions/runs/50691854249)
and frontend source installs now require Core 0.8.1 or later.
Both original Plotting release workflows passed on rerun with the public
patch, including the [0.8.0 tag](https://github.com/wi-re/warpSPHPlotting/actions/runs/50672251483).

### Frontend ownership review

On 18 December 2026, the user deferred ownership of former Core benchmarks
and diagnostics to the frontend cleanup. The unmerged frontend checkpoint
`dcc202e3` retains the previous ownership transfer. Review these changes
individually using the [external ownership review](../warpSPHDevelopment/core/archives/frontend-ownership-review/README.md)
and the current [performance suite](benchmarks/performance/README.md).

- **B11, step timing and stage attribution.** warpSPH owns full simulator
  steps and stage costs. Use the maintained `steps` and `rhs` suites.
  Adapt UID-aligned accepted-state comparison and exclusive stage timing
  only for a named decision, with matched accepted clocks and a separate
  instrumentation cost check.
- **B12, live-case search.** warpSPH owns search behavior observed in a
  registered case. Use the maintained `search` and `steps` suites. Retrieve
  accepted-state and rebuild comparisons when a topology decision needs
  them. Keep isolated neighbor-search mechanisms and operator probes in Core.
- **B13, wave workloads and readbacks.** Retain wave-specific lane and tiled
  workload code at the checkpoint until a supported consumer needs it.
  Use `scripts/audit_case.py` for call attribution and Core's operator
  benchmarks for generic kernel and Krylov measurements. Require a named
  case and verify its graph and host-read behavior before promotion.

## Historical checks

The release record documents the 0.7.1 packaging checks. The 18 November
survey at `de1ad655` used a three-step CPU Sod rollout with 80 particles per
HDF5 frame, increasing frame times, finite positions and densities, and
exact final time agreement. At `de1ad655`, the former `boundaries` extra
pinned `9a144db54f3cad35faefa5bfb20731d167517a3d`. A fresh fetch failed.
The retained source at that revision passed four construction checks in
`tests/test_fluxbridgeBoundary.py`. Review the current element integration
against its supported source combination.

Follow unique changes in the native-operator, compressible-wall and PESPH
checkpoints to their owner and last reproducible result. Review individual
patches before integration. The PESPH report and checksum manifest are filed
under `core/experiments/pesph/checkpoint-bd512d7c/` in the external development
workspace.

[Plan index](PLANS.md) · [Release checkpoint](RELEASE_0_7_1_PLAN.md)
