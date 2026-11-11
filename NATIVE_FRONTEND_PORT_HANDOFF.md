# Native frontend port: fresh-session handoff

## Start from common local mains — 11 November 2026

Use the canonical checkouts below on **main**, then create new work branches
from those local mains for the analytic-boundary phase. No fetch or old worktree
merge is needed to recover the committed active work covered by this audit.

| Repository | Canonical checkout | Baseline |
|---|---|---|
| Frontend | `/home/lu26029/dev/warpSPH` | This documentation checkpoint; implementation `af2b91d1` |
| Core | `/home/lu26029/dev/warpSPHCore` | `02dfc282c48dd460b4257c6a082a1eaeb49e4b39` |
| Boundaries | `/home/lu26029/dev/curvatureBoundaries` | `b87cd8ea6a7e462de900811b5c3fa8ca76727a3f` |
| Integrators | `/home/lu26029/dev/warpSPHIntegrators` | `33df9b9418fdf2a9baf50ff4203d32f60bd971a1` |
| Plotting | `/home/lu26029/dev/warpSPHPlotting` | `05caeb3312051b38b3de08e13c3b4160aa8f6b68` |
| Remote | `/home/lu26029/dev/warpSPHRemote` | `531547ed611517ab83644ade26f489ea1735846e` |

**Correction:** Core precision checkpoint `c2b8aaf` is already an ancestor of
Core main. Its separate old worktree is not an outstanding integration dependency.
All checked-out active codex branch tips are contained in the audited current
integration lines. Frontend, boundaries and Remote mains were fast-forwarded;
no conflict resolution or numerical source modification was required.

Focused checks pass: 227 passed / one CUDA-only skip; Core layout guard passes.
[Evidence](../warpSPHDevelopment/core/experiments/common-integration-baseline/2026-11-11-r1/README.md)
includes the initial missing-Ninja setup failures and successful reruns. No GPU
campaign was launched. Historical dirty worktrees, notebooks and parked branches
remain intact. Do not import their stale reports or experimental code wholesale.

Next implement the [analytic-boundary integration and AD phase](NATIVE_FRONTEND_PORT_PLAN.md).
The source inventory below is historical; the main-checkout instructions above
supersede its branch selections.

## Coordinated source checkpoint — 11 November 2026

All eight checkouts were clean and their implementation changes already
committed when inspected. The revisions below pin the implementation baseline
before the subsequent plan-only checkpoint commits; use those exact revisions
for reproduction rather than moving branch names.

| Repository | Checkout | Branch | Implementation revision |
|---|---|---|---|
| Frontend | `/home/lu26029/dev/warpSPH` | `codex/native-matrix-overnight` | `c31c7259e16447e1c9dc5723660d0612d61ab710` |
| Core main | `/home/lu26029/dev/warpSPHCore` | `main` | `02dfc282c48dd460b4257c6a082a1eaeb49e4b39` |
| Boundaries | `/home/lu26029/dev/curvatureBoundaries` | `codex/native-cpp-cuda` | `59e16bfbe1765de2a49d8138ff038b1874cf09f3` |
| Integrators | `/home/lu26029/dev/warpSPHIntegrators` | `main` | `33df9b9418fdf2a9baf50ff4203d32f60bd971a1` |
| Plotting | `/home/lu26029/dev/warpSPHPlotting` | `main` | `05caeb3312051b38b3de08e13c3b4160aa8f6b68` |
| Remote/viewer | `/home/lu26029/dev/warpSPHRemote` | `codex/viewer-recording-jobs` | `531547ed611517ab83644ade26f489ea1735846e` |
| Native research | `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend` | `codex/native-inverse-validation-20261110` | `30b23ebebfc1a5e764f81872e166d39adede0f0e` |
| Separate Core precision worktree | `/home/lu26029/.codex/worktrees/stable-periodic-distance/warpSPHCore` | `codex/stable-periodic-distance` | `c2b8aafb737801a469e326174db8234bac002efe` |

The Core precision worktree is a separate committed line; this checkpoint does
not merge it into Core main. No push, release, integration merge or new GPU run
was performed. Existing frozen runtimes and retained matrix/reporting evidence
remain authoritative for their original comparisons.

Next: [fast analytic-boundary integration and AD](NATIVE_FRONTEND_PORT_PLAN.md#next-phase-fast-analytic-boundaries-across-schemes-and-ad--11-november-2026).
Primal consumers, missing scheme coupling and complete derivatives are separate
qualification requirements. Existing numerical limitations remain recorded below.

## Shared reporting polish qualified — 11 November 2026

Use implementation `4fe21526` and the [qualification report](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-reporting-polish-r1/SUMMARY.md).
The common Warp/native progress display no longer queries allocator history or
flushes caches; throttling starts after completed redraws. Frame-GC thresholds
remain intact with cheaper counter observation; final summaries distinguish
integration from other wall time and show Torch peaks once.

Delta-plus sloshing: **25.21 → 10.55 min** (2.39x), full 7 s / 70,000 steps.
Progress costs 0.818 s; peak allocated/reserved memory unchanged. CRKSPH KH:
44.34 → 44.38 s, same 2.5 s endpoint. All 70,001 sloshing and 10,205 KH non-timing
rows match; all initial/final fields match raw bytes. Zero Warp launches in the
native controls; all frozen sources unchanged outside the declared reporting
candidate. 81 checks pass / one sandbox CUDA skip. All jobs are closed and
research/evidence live outside maintained checkouts. No numerical defaults changed.

## Sloshing overhead profile complete — 11 November 2026

Read the [profile report](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-delta-sloshing-profile-r1/SUMMARY.md).
All jobs are closed. The full 7 s native FP32 run preserves every non-timing
trajectory value and initial/final particle field exactly; frozen sources stay
unchanged. Instrumented wall time is 30.17 min: progress 19.31 min, integration
7.31 min, diagnostics 2.80 min, everything else 0.75 min. Parent wall is 25.21 min;
redraw scheduling and instrumentation affect the total.

The shared progress formatter calls full CUDA allocator statistics twice per
redraw. PyTorch retains retired graph-pool entries: a deleted-graph microprobe
raises one scalar query from 0.040 ms to 36.68 ms at 6000 pools / 72,123 keys,
with zero allocated tensor bytes. Cache flushing is small in that probe.
That reporting repair is now implemented and qualified above. Historical wall
times retain their original reporting overhead; use the new baseline for future
comparisons.

## Targeted continuation complete — 11 November 2026

Start with the [final results](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-output-cost-subset-r1/SUMMARY.md).
All ten targeted controls and report rebuilds completed; both controllers are
closed. There are 28 qualified export-cost pairs and seven headless endpoints.
CRKSPH 3D Sedov costs 129.33 s with export versus 105.29 s without (+22.8%),
writing 23.15 GiB. Initial/final fields and 845 accepted steps match exactly.
Successful full exports were verified and discarded; compact evidence remains.

All six sharp/smooth KH cases reach 2.5 s. Delta-plus particle-wall sloshing reaches
7 s in 25.21 min with no guard firing, but density extrema 0.795–1.369 times rest
density remain accuracy-review evidence. Integrator timing accounts for 7.27 min;
the profile above explains the reporting cost within the other 17.94 min.
No additional simulation or profiling job is queued.

The broad sweep closed at 65 slots (55 completed, 10 unsupported); its 115
remaining original slots are cancelled. Do not restart that queue or the cancelled
warm-cache DFSPH repeat. The cold analytic DFSPH pair remains excluded. Corrected
compressible report manifests are derived copies; original inputs remain intact.
The frozen `6c321bb2` runtime, native libraries and numerical settings are unchanged;
all ten controls record zero Warp launch attempts. Retained evidence is about
2.19 GiB, separate from the untouched original 424 GiB bundle.

## Retained evidence — 11 November 2026

Start with the [matrix bundle](../warpSPHDevelopment/core/experiments/native-fluid-compressible-matrix/2026-11-11-matrix-and-followups/README.md).
It collects all six campaign/report folders, selected prior Warp controls,
videos, complete states and frozen sources. Original `.tmp` campaign paths now
resolve through compatibility symlinks. Read the bundle's `CLEANUP.md` before
freeing older output; selected controls are copied, not whole historical campaigns.
All campaign controllers remain closed. No numerical settings or results changed.

## Follow-up complete — 11 November 2026

The overnight controller is closed. Read NATIVE_FRONTEND_PORT_PLAN.md's top
section and `.tmp/native-matrix-followup-2026-11-11-r2/SUMMARY.md` first.
The prior MFV-slower interpretation is withdrawn: historical integrator timing
scope changed; matched full Sedov loops show native1.50x faster headless and
1.46x recorded. Current-source Warp/native accuracy controls differ0.173% for
CRK Gresho and0.729% for Inutsuka pressure equilibrium. Effective historical
preset differences are identified and restored individually; no default changed.
Michel native import and KH/Gresho reporting dependencies are repaired; five-step
startup checks pass, not full endpoints. Legacy FP32 disk-table accuracy remains
unsupported. Corrected final images are `.tmp/native-matrix-comparison-2026-11-11-r2/`.
Original frozen runs, failed probe setups and all complete states are retained.
All bounded follow-up jobs are complete. Future allocation is not assumed.


## Result images and comparison — 11 November 2026

CPU-only snapshot at 08:02 GMT is in
`/home/lu26029/dev/warpSPH/.tmp/native-matrix-comparison-2026-11-11-r1/`.
Read its README for measured speed/accuracy differences and source matching.
The campaign is still running; inspect live status before assuming final coverage.
Six Marrone physical-pressure scores are unavailable: raw probes read a different
quantity than the old Warp observer, especially VD+PS's shifting multiplier.
Do not report the raw 70–75x discrepancy as a physical-pressure regression.
Ten Gresho metrics are recovered offline from retained fields. Neither repair
changes the frozen runtime. Numerical next work is unchanged; the current
comparison does not authorize new model choices or tuned reruns.

## Active overnight survey — 11 November 2026

The user authorized immediate serial launch on the merged native stack. Current
campaign: `/home/lu26029/dev/warpSPH/.tmp/native-full-matrix-overnight-2026-11-11-r2/`.
Read its `status.json`, `completed.json`, README and frozen manifest first.
It has 255 declared cells, 222 runnable, with ten active hours and one hour per
cell. Preserve failures and pending cells; do not tune or retry them silently.
R1 setup attempts remain intact. The independent boundary selector is now
explicitly native; CUDA hydrostatic prefix and 68 harness tests pass. Numerical
settings and C++ binaries are unchanged. Full resolutions/endpoints retained.
The obsolete FP64 PID 979363 is closed by user request; start any future FP64
reference fresh. Storage cleanup recovered 830 GiB from two abandoned logs.
Frontend branch: `codex/native-matrix-overnight`; other local mains unchanged.
This section supersedes historical checkout/next-action instructions below.


**New user priority — 9 November:** ACSPH local work is integrated on main at
`d702dd35`. Native primal implementation `b2513c04` covers its retained execution controls;
both backends reach the seven fluid-row endpoints. The user rejects the native
dam-break late free surface; qualification is failed pending parity work. A native
CUDA dot/length contraction mismatch is repaired, but fresh runs and strict
comparisons retain failures; neighbor-order/cohesion sensitivity remains. Prior
performance timings precede this repair. Numerical pressure/trajectory limits and performance qualification are recorded at the top of
[ACSPH_REFACTOR_PLAN.md](ACSPH_REFACTOR_PLAN.md). Native eager/graph hydrostatic
and TGV histories/checkpoints match bitwise. Profiling/tuning comes before scheme
ablations; older ACSPH deferral text below is historical.

## Current checkpoint — locally merged (9 November 2026)

Current checkpoint (9 November): M4 CompSPH stabilization is qualified and integrated into local frontend, Core and boundaries mains. Source owner suites, full builds, three distinct runtime evidence gates, frozen branch controls and bitwise primals pass. The immutable r2 receipt is finalized. Godunov/Inutsuka AD remains deferred with later meshless work after merging; no performance branch was started.

User priority (9 November): repair and qualify the three CompSPH CUDA FP32 AD failures first, including the Warp reference pullbacks where needed. Preserve primal arithmetic, numerical defaults and tolerances. Godunov/Inutsuka AD repairs are deferred with later meshless work after merging; retain their four known CPU FP32 failures explicitly without making them a prerequisite for this CompSPH checkpoint. M1 periodic integration and M3 bounded range repairs remain qualified. No cross-session status messages are needed.

## Current status — 9 November 2026

Latest qualified implementation: Core `c2b8aaf`, frontend `97e14bf`, both on `codex/native-periodic-integration`. Range receipt `frontend-native-fp32-ranges-20261109-r1` is finalized and SHA-verified (1,494 files including final H5/checkpoint outputs); never rerun `/tmp/finalize-native-fp32-ranges-r1.py`.

Active integration branches: `codex/native-periodic-integration`, Core `e16abb4` and frontend `2737857`. M1 CPU and CUDA gates are qualified. The separate immutable CPU receipt is finalized; the CUDA receipt closes the combined checkpoint. M3 finite-range repairs are implemented and qualified in the paired checkouts. The strict merge-readiness AD gate remains open.

The declared N0–N3 native frontend matrix is qualified on CPU/CUDA FP32/FP64.
Kernel-launch freedom, source import freedom and real installation without Warp
have distinct evidence. The installed complete-run matrix has 49 passes and two
expected skips on both CPU precisions; CUDA FP32 has 49 passes, one skip and one
strict inherited checkpoint xfail; CUDA FP64 has 50 passes and one skip.
Installed mixed box/conditioned-triangle Scene components match the qualified
source outputs bitwise in both precisions, including actual changed-query/body
CUDA graph replay. Legacy full-channel tables remain non-blocking/deferred.

See [installed stack qualification](docs/native_installed_stack_2026_11_09.md).
The active N0–N3 sequence is closed for its declared source/native-JIT matrix.
First native use requires compiler/toolkit. Wider configuration/visualization
coverage and remaining geometry/AD research are separate. All ACSPH/dynGPUSPH,
meshless AD and solve adjoints remain deferred. Preserve inherited core pinv
patch/test and unrelated frontend entry edits. Integration is requested after merge-readiness qualification; no merge or push has been performed.
This section supersedes every historical NEXT below.

## Objective and first action

Continue the original general native port toward complete non-ACSPH simulation
execution. First eliminate Warp computation across complete supported runs;
then separate the native runtime from Warp imports and qualify installation
without Warp. Preserve Warp as the optional reference backend. Meshless AD and
solve-level adjoints come later; **all ACSPH and dynGPUSPH wrappers stay deferred**.

**Declared N0–N3 matrix qualified.** Read the installed report for exact
coverage, source/library provenance and the retained standard-checkpoint limit.

| Phase | Current state | Exit gate |
| --- | --- | --- |
| Operator AD checkpoint | Complete in inherited scope | Reuse existing qualification; do not reopen unchanged owners. |
| N0: whole-run audit | **Complete: bounded audit and repair** | Phase-by-phase evidence, bounded no-launch baseline, first blocker repaired or precisely reproduced. |
| N1: native full execution | **Qualified declared representative matrix** | Supported routes complete setup, steps, boundary/search/rebuild, diagnostics/output, graphs and restart with no Warp kernel execution. |
| N2: optional Warp runtime | **Qualified declared source matrix; inherited checkpoint limitation recorded** | Native import and complete runs with Warp imports blocked; optional Warp reference remains usable. |
| N3: packaging/stack closure | **Qualified declared CPU/CUDA32/64 source/native-JIT matrix** | Isolated installed native environments without Warp pass the representative configuration matrix, with inherited checkpoint xfail explicit. |
| M0: merge-readiness CompSPH AD | **Five CPU failures repaired; CUDA FP32 gate open** | Fresh full CPU FP32 863 pass/52 skip; FP64 899 pass/16 skip. CUDA force/heating FP32 541 pass/26 skip/3 inherited failures, exactly reproduced by pre-repair libraries; FP64 568 pass/2 skip. Core 40 AD and 6 standalone checks pass. Installed without Warp CPU 8 / CUDA 6 owner checks per precision. 5,400 primal tensors bitwise unchanged. [Repair and remaining blocker](docs/native_compsph_ad_stabilization_2026_11_09.md). |
| M1: periodic-distance integration | **Qualified declared CPU/CUDA geometry and runtime matrix** | Core `e16abb4`, frontend `2737857`, preserved source worktree. Warp CUDA 49 passes per precision; standalone native 10 passes; launch rejection 4 runs per precision; source import rejection 26; cold/final installed FP32 49 pass/one skip/strict inherited checkpoint xfail and FP64 50 pass/one skip. Three exact inherited CompSPH CUDA discrepancies retained; four broader Inutsuka CPU comparisons also reproduce before integration. [Integration and evidence](docs/native_periodic_integration_2026_11_09.md). No main merge. |
| M2: native FP32 stability screen | **Screen complete; production determinant repair qualified** | 488 native files and 20 generator/support inputs screened. Core `e52b1b7` repairs 2D FP32 renormalization determinant cancellation using FP32 FMA; CPU 3 pass/1 skip and CUDA 4 pass include AD and changed-matrix graphs; old-library regression fails. The screen confirmed quotient AD, acoustic Riemann and native spectrum range issues; their bounded repairs are qualified in M3. Unused small-pinv and legacy-edge issues lower priority. [Findings and scope](docs/native_fp32_stability_screen_2026_11_09.md). Bounded native helper repairs are qualified in M3; remaining general conditioning, Torch fallback and manual derivative ranges stay explicit. |
| M3: finite-range FP32 repairs | **Bounded repair qualified; CompSPH follow-up in M4** | Shared quotient AD, normalized acoustic weighting and large finite native spectrum scaling implemented. Maintained scalar Core/frontend C++/CUDA 12/2 pass; Core existing CPU 44 pass/one skip, CUDA 45 pass plus four new public cases per device. GPU Godunov/Inutsuka/dissipation 99 pass per precision; CPU four exact inherited Inutsuka failures retained. CompSPH profiles CPU 180 each; CUDA 177/180 with three exact inherited FP32 failures. Final installed no-Warp CPU 49 each, CUDA 49/50 with prior skips/strict checkpoint xfail. [Repair and limits](docs/native_fp32_range_repairs_2026_11_09.md). |
| M4: CompSPH CUDA FP32 pullback repair | **Qualified and integrated into local mains** | Final 592-case owner matrix: CPU 547/567 and CUDA 566/586 FP32/64 passes, no failures; explicit skips. Origin margin, frozen singular controls and 2,160 bitwise primal tensors qualified. Fresh full builds, separate source launch/import gates and installed-without-Warp owner/runtime matrices pass. Frontend source 0b71c03b, Core c2b8aaf and boundaries 5ac7bf1 merged locally. [Repair/scope](docs/native_compsph_pullback_repair_2026_11_09.md); immutable r2 receipt finalized/SHA-verified. Godunov/Inutsuka AD remains deferred. |
| Meshless AD / solve-level adjoints | Later | Separate capability projects; not prerequisites to native primal execution. |
| ACSPH / dynGPUSPH | Deferred | Preserve current implementation and limitations. |

## Checkouts and source provenance

* Frontend: `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH`,
  branch `codex/native-frontend-operators`. Reuse this checkout. This planning
  revision follows 91b22a3 (all-ACSPH deferral); inspect current HEAD on entry.
* Paired core: `/tmp/warpsph-native-frontend-core`, base HEAD 4be1b3c plus the
  qualified local `pinv.wrapper` dispatch patch. Preserve the working patch and
  its focused regression. Read its AGENTS.md before changing it. Make only core
  changes needed by the active runtime repair; do not substitute core main.
* Latest qualified frontend numerical implementation: 23c1e28, sampled-gravity
  AD; qualification ledger be9101b. Source package hashes are unchanged by the
  ACSPH deferral and this plan. Completed evidence lives under
  `/home/lu26029/dev/warpSPHDevelopment/core/experiments/`.
* Main checkout `/home/lu26029/dev/warpSPH` is not the implementation checkout.
  Preserve its modified `scripts/record_solver_gallery.py`,
  `scripts/render_solver_gallery.mjs`, and untracked
  `scripts/build_ai_fluids_advert.py`, `scripts/prepare_bow_shock_gallery.py`.
* Read frontend CLAUDE.md and the active plan. Keep the user's Focus line intact.
  Update the existing plan row; do not create a competing plan or worktree.

Integration is requested after merge-readiness qualification. No merge or push has been performed; no publication, deployment or remote run is requested. The
Isambard run stays stopped. Do not start a new chat automatically.

## What is complete, and what is not

Foundations 13/13 and the required differentiable SPH owners through all seven
projection maps have qualified reference-supported primal/reverse/JVP paths.
The 95-row matrix reports 0 required missing AD rows and 4 deferred ACSPH rows.
This is neither universal AD nor whole-stack native certification. Shared Torch
AD paths, unsupported meshless/workspace/manual-pair/diagnostic AD, discrete
neighbor membership, alpha CSR-only/grid restrictions and other inherited
limitations remain as documented. No entire-simulation AD claim.

The unfinished dynGPUSPH/JST experiments were removed from production sources,
tests and selection. Their archives are **unqualified**:
`native-frontend-dyngpu-deferred-20261108-r1` and
`native-frontend-acsph-deferred-20261108-r1`. Do not restore them or use their
compiled libraries as a qualified runtime. The latter contains scope-audit.json
proving unchanged qualified frontend/core implementation hashes and four
qualified production binaries after cleanup.

Existing periodic delta, delta+ and plain DFSPH tests reject Warp launches only
inside the RHS and cover native search, flat/chunk state and restart. Extend
that useful baseline instead of interpreting it as a Warp-free process. The
runner still unconditionally initializes Warp and uses Warp stream/host APIs;
legacy modules import decorators/types even with native numerical selectors.
Some visualization/diagnostic routes may execute kernels. Inventory actual
call paths rather than asserting that every import is numerical execution.

## Starting files and evidence

Read or inspect as needed, without rerunning entire prior campaigns:

* `tests/test_nativeNeighborhood.py`: RHS guard, periodic controls,
  CSR/chunk/restart and delta+ graph fixtures. Its existing progress=False tiny
  fixtures are historical; new direct simulation probes must follow current
  progress/video rules in CLAUDE.md.
* `tests/test_nativeBootstrap.py` and `src/warpSPHBootstrap.py`: first-import
  dtype/dimension lock, initWarp=False support. These existing bootstrap checks
  do not prove that importing the frontend or running a case avoids Warp.
* `src/warpSPH/runner/runner.py`: buildContext's Warp initialization; graph/output
  stream management; memory reporting and diagnostics. Also inspect
  `src/warpSPH/utils/cudaGraph.py` and runner initialization/configuration.
* `src/warpSPH/native`, `src/warpSPH/modules/boundaryConditions`,
  `src/warpSPH/modules/mdbc`, `src/warpSPH/boundary`, case registration and
  plotting/output integrations as they are reached by the selected fixture.
* Core `_backend.py`, type/configuration and native loader: BACKEND selects host
  runtime, OPERATORS selects numerical kernels. The operator campaign ran in
  Warp host runtime with native numerical selectors. Do not conflate them.
* `docs/native_neighborhood_2026_11_05.md`,
  `docs/native_frontend_operators.md`, `docs/native_backend_acceptance.md` and
  `docs/native_test_selection.md`: qualified subsets, failures, acceptance and
  focused checks. Older dated completion/gap counts are historical.
* `scripts/audit_case.py` and core callAudit: dispatch locations and host syncs.
  Audit timings include instrumentation and must not become speedup evidence.
* `scripts/packaging/native_config.py` and the package metadata when reaching
  N2/N3. Native-installed checks must not depend on `/tmp` wrappers or archives.

Recommended coverage order: one stable periodic SPH whole-run gate; then the
first dependent boundary/projection and corrected/compressible routes exposed
by the audit; eventually Godunov/PESPH, MFM/MFV and all declared supported
non-ACSPH families. Keep configuration-specific restrictions visible. The default
IISPH relaxation stress is a known shared divergent initialization/solve; do not
use it as a first baseline or change tolerances to force it through.

## Runtime, builds and verification

Python: `/home/lu26029/miniconda3/envs/warp/bin/python` (3.13).
Qualified local wrappers:
`/tmp/warpsph-sampledgravity-python-r1-cpu.sh` and
`/tmp/warpsph-sampledgravity-python-r1.sh` (CUDA).
They prepend frontend/core plus Integrators/Plotting source paths, set native
numerical operators and load CPU/GPU extension caches. **They retain the Warp
host runtime** unless explicitly overridden before first import. They are
conveniences, not the no-Warp installation gate.

* Before C++/CUDA changes, clone a qualified cache to a fresh uniquely named
  directory, excluding `lock` and probe directories, and create a corresponding
  wrapper. Never overwrite a library mapped in another process. Existing caches:
  `/tmp/warpsph-sampledgravity-r1-cpu-build` and
  `/tmp/warpsph-sampledgravity-r1-build`. Check CUDA object timestamps if Ninja
  misses header dependencies. Keep any affected rebuild within the fresh cache.
* Set precision/backend before import; use separate processes per runtime,
  device and precision. FP32/FP64 are the supported numerical gates. Recheck
  first-import locks when changing bootstrap or host types.
* Use the existing focused selector for directly affected operators and add
  small runtime/whole-run tests for each repair. New shared import/dispatch or
  build/loader changes warrant relevant downstream and installed smoke checks;
  they do not justify rerunning tens of thousands of unaffected AD cases.
* N1 must reject unexpected execution through wp.launch, recorded launch
  commands and capture/replay routes actually used by the fixture. Observe
  native dispatch too. Begin guarding before setup; include rebuild, resume and
  final diagnostics. N2 adds an early fresh-process Warp import blocker. Do not
  mock a fake Warp package, silently disable selected physics/output or allow
  fallback to make either gate pass.
* Every simulation streams progress=True and reports wall seconds and ms/step.
  Tiny bounded A/B loops may omit video with an explicit explanation; otherwise
  follow CLAUDE.md video/export rules. GPU runs sequentially; do not interfere
  with unrelated jobs. Use fresh uninstrumented controls for timings.
* Preserve global FP32 4e-5 / FP64 5e-10 focused operator tolerances, plus the
  existing explicitly narrow qualifications. Use case-level triage for long
  trajectory differences. Preserve numerical/physical settings, boundary and
  integrator semantics; retain failures instead of tuning the tests to pass.
* Archive each qualified increment in a new immutable experiments directory
  with source/runtime/library pins, exact test IDs/counts, raw failures, commands
  and timings. Update the phase/NEXT table and PLANS.md before/with its commit.

Documentation-only checks for this handoff:

```bash
python scripts/build_operator_matrix.py --core /tmp/warpsph-native-frontend-core --check
python -m unittest discover -s tests -p test_operator_matrix.py
git diff --check
```

The matrix currently has 11 standard-library checks. No numerical rerun is needed
for this plan/handoff-only revision. Follow the core's own staged-layout check
when core code is eventually committed. Keep successful checks bounded and stop
repeating them unless new changes or failures justify it.

## Later derivative work

Meshless AD is new capability work: start with fixed-topology geometry and
closure, then reconstruction/fluxes, rates and composed accepted steps. Use the
existing pure Torch paths plus independent equations as references.

For linear algebra, first define a differentiable converged solve boundary,
transpose operator actions and coefficient VJP/JVP. Native inference workspaces
can serve primal and transpose solves without acquiring autograd on every scratch
update. `LinearOperator` already supports an explicit adjoint action. Define
primal/adjoint convergence and residual accuracy, singularity/nullspace/gauge,
boundary and parameter-gradient contracts. Fixed-budget algorithm derivatives
require a different replay/unrolling contract; do not equate them with the
converged-system adjoint. No such derivative implementation is requested in N0–N3.


## Whole-run checkpoint — 8 November 2026

N0 is qualified; N1 has a maintained representative baseline. The periodic delta,
delta+ and DFSPH guards now enclose initialization, diagnostics, step/capture,
output and chunk checkpoint/resume, rejecting `wp.launch`, `launch_tiled`,
recorded `Launch.launch`, `capture_launch` and Warp capture entry. The bounded
chunk configurations agree bitwise with flat state and resumed state; the CUDA
delta+ requested-graph controller agrees bitwise with eager execution; actual
whole-step capture is established only by the stronger N1 fixture.

The first actual kernel escape was sampled-wall deltaSPH free-surface normal
setup: `renorm -> pinv.wrapper -> pinv2x2_warpBackend`. The facade ignored the
native numerical selector. A four-line paired-core repair routes it to the
existing native inverse, preserving the inherited neighbor gate, cutoff,
signed eigenvalues and derivative contracts. No numerical C++/CUDA source,
operator tolerance, integrator or physical default changed. Three strided,
low-count/singular/dimension dispatch controls pass in each context.

New whole-run tests observe native compiled dispatch and search, finite state,
positive fluid density, a bounded short-run energy budget, and the final HDF5
clock across Monaghan, CRKSPH, CompSPH, GSPH, InutsukaGSPH, PESPH, MFM/MFV and
sampled-wall deltaSPH/IISPH/DFSPH/predictor/shifting. Meshless search belongs to
its stage geometry; wall/ghost density positivity is not a fluid invariant.
CPU32 and CPU64 each pass 19 checks with one CUDA-graph skip; CUDA32 and CUDA64
each pass 20. Tiny repeated fixtures omit video explicitly and stream progress.
No long-flow accuracy or throughput claim; unrelated GPU work causes contention.
Original launch failure and fixture failures remain in the immutable receipt:
`native-frontend-whole-run-20261108-r1` (source/library pins, commands/wrappers,
exact selections via maintained parametrization, raw logs and patches).

The periodic audit completed through initial shuffling, accepted stages,
diagnostics and output; sampled-wall setup exposed the actual remaining kernel.
Host Warp initialization/streams/types/decorators are still present. A separate
fresh native-host import blocker stops in `warpSPHCore.util.support`; this is
import evidence, not a failed kernel-freedom check. No no-Warp installed claim.

**Current N1 expansion and blocker:** see the report linked at the top. Actual
CUDA graph capture/replay/rebuild/recapture and MFM/MFV chunk restart now qualify;
analytic-provider execution, N2 imports and N3 installation do not.

## Historical operator handoff — retained for audit

The material below describes earlier checkpoints. Its old NEXT statements and
remaining-gap counts do not override the active scope and phase order above.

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
| Foundations | Complete, 13/13 | All twelve core owners/preparation rows and general sum qualified; no broad rerun needed. |
| Test selection | Complete | Routine sum 53 / Liu 43 / MDBC 41. Maintained owner/exhaustive counts and concrete commands are in the focused selection document. |
| Liu | Complete | FP64 CPU 77 + 3 CUDA skips / GPU 80; latest FP32 routine CPU 41 + 2 skips / GPU 43. Independent equations, actual gradchecks, public MLS solve, grids and three captures pass. |
| MDBC | Complete | FP64 CPU 75 + 3 CUDA skips / GPU 78; FP32 routine CPU 39 + 2 skips / GPU 41. Six actual gradchecks/device, scalar/weighted reverse, native JVP, public impulse composition, metadata/alias/empty and three captures pass. |
| Reconstruction correction moment M | Complete | Covariance reuse; FP64 CPU 56 + 3 CUDA skips / GPU 59; FP32 routine CPU 24 + 2 skips / GPU 26. Corrected-gradient composition and three captures pass. |
| Reconstruction mean pair limiter | Complete | FP64 CPU 117 + 3 CUDA skips / GPU 120; FP32 routine CPU 26 + 5 skips / GPU 28 + 3 FP64-only skips. Six actual gradchecks/device, public gradient/Balsara composition, topology/empty/determinism and three captures pass. |
| Simplified Godunov consumer / reconstruction and Riemann star helpers | Complete | FP64 CPU 259 + 6 CUDA skips / GPU 265; FP32 routine CPU 57 + 6 skips / GPU 60 + 3 FP64 skips. Six gradchecks/device, six captures, grid route and accepted Sod stages qualify. |
| Shock signal speed | Complete | FP64 CPU 81 + 6 CUDA skips / GPU 87; FP32 routine CPU 30 + 6 skips / GPU 33 + 3 FP64 skips. Six gradchecks/device and captures, exact winner/replay scope, Cullen composition and accepted stages qualify. |
| Read–Hayfield maximum signal speed | Complete | FP64 CPU 75 + 6 CUDA skips / GPU 81; FP32 CPU 34 + 6 skips / GPU 37 + 3 FP64 skips. Six gradchecks/captures, grouped-grid winner semantics and accepted Read-Sod stages qualify. |
| Read–Hayfield entropy dissipation | Complete | FP64 CPU 128 + 6 CUDA skips / GPU 134; FP32 routine CPU 47 + 6 skips / GPU 50 + 3 FP64 skips. Six actual gradchecks/device and captures, full Read switch AD composition and accepted Read-Sod stages pass. |
| Delta density / scalar diffusion | Complete | FP64 CPU 200 + 6 CUDA skips / GPU 206; FP32 routine CPU 47 + 7 skips / GPU 50 + 4 FP64 skips. Eleven gradchecks/device, six captures, corrected-gradient composition and accepted dam-break stages qualify. |
| Delta viscosity / velocity diffusion | Complete | FP64 CPU 171 + 6 CUDA skips / GPU 177; FP32 routine CPU 68 + 8 skips / GPU 71 + 5 FP64 skips. Nine actual gradchecks/device, six captures, public feedback and accepted dam-break stages pass. |
| Thermal conductivity | Complete | FP64 CPU 315 + 6 CUDA skips / GPU 321; FP32 routine CPU 109 + 6 skips / GPU 112 + 3 FP64 skips. Nine actual gradchecks/device, six captures, fifteen laws, singular Riemann replay, energy feedback and accepted Sod stages qualify. |
| Artificial-viscosity acceleration | Complete | FP64 owner CPU365+6 CUDA skips/GPU371 plus ten extra CPU branch checks. FP32 routine CPU81+8 skips/GPU84+5 FP64 skips. Twelve gradchecks/device, six captures, velocity feedback and accepted Sod stages qualify. |
| Conjugate viscous heating | Complete | FP64 CPU368+6 CUDA skips/GPU374; FP32 routine CPU84+8 skips/GPU87+5 FP64 skips. Twelve gradchecks/device, six captures, unused-energy/overflow controls, feedback and accepted Sod stages qualify. |
| CompSPH force / gather predictor | Complete | FP64 unique CPU293+6 skips/GPU299; FP32 routine CPU75+8 skips/GPU78+5 skips. Twelve gradchecks/device, six captures, feedback and accepted Sod stages pass. |
| CompSPH standalone raw heating | Complete | FP64 CPU310+3 skips/GPU313; FP32 routine CPU77+7 skips/GPU79+5 skips. Twelve gradchecks/device, three captures and lane replay qualify. |
| CompSPH direct compatible returned work rate | Complete | FP64 CPU277+6 skips/GPU283; FP32 routine CPU75+9 skips/GPU79+5 skips. Twelve gradchecks/device, six captures and accepted trajectories pass. |
| Inutsuka Gaussian density and gradient | Complete | FP64 CPU120+6 skips/GPU126; FP32 routine CPU46+8 skips/GPU49+5 skips. Nine gradchecks/device, six captures and accepted Inutsuka stages pass. |
| Inutsuka reconstructed force / thermal work | Complete | FP64 CPU168+6 skips/GPU174; FP32 routine CPU50+8 skips/GPU53+5 skips. Nine gradchecks/device, six captures, reference grid policy and public composition pass. |
| PESPH pressure sums | Complete | FP64 CPU159+6 skips/GPU165; FP32 routine CPU37+8 skips/GPU40+5 skips. Nine gradchecks/device, six captures, both closures and accepted stages pass. |
| PESPH conservative force / thermal work | Complete | FP64 CPU187+6 skips/GPU193; FP32 routine CPU46+8 skips/GPU49+5 skips. Nine gradchecks/device, six captures, both closures, conservation and accepted stages pass. |
| PESPH shared pseudoinverse selector | Complete | Core062b009 routes tensor calls using OPERATORS; shared Torch AD/higher retained. |
| Barecasco raw cover | Complete | FP64 CPU131+6 skips/GPU137; FP32 routine74+8/77+5 skips. Nine gradchecks/device, six captures and accepted analytic-wall stages pass. |
| Nearest-surface inherited normal / distance | Complete | FP64 CPU132+6 skips/GPU138; FP32 routine plus two directed controls76+9/79+6 skips. Nine gradchecks/device, six captures and accepted Michel finalizations pass. |
| Two-pass Barecasco normal / count | Complete | FP64 CPU155+6 skips/GPU161; FP32 routine91+10/94+7 skips. Nine native gradchecks plus two repaired Warp gradchecks/device, six captures and accepted stages pass. |
| Sum unused apparent-volume replay | Complete |30 owner cases/context; two actual FP64 derivative checks/device, singular CUDA capture and undefined unused-quotient parity pass. |
| Surface mask dilation | Complete | FP64 CPU111+6 skips/GPU117; FP32 routine91+8/94+5 skips. Nine gradchecks/device, six capture patterns, frozen grid omissions and accepted expanded-mask stages pass. |
| Maximum-support follow-up | Complete | Frontend1f29268/core4be1b3c;100 frontend and69 core cases/context, both devices/precisions. Four actual gradchecks/device, two capture branch switches, exact NaN and signed-zero values. |
| Cone and raw Maronne counts | Complete | Frontend9ef089f;149 routine/193 owner. FP64 CPU189+4 skips/GPU193; FP32 CPU143+6/GPU147+2 skips. Two gradchecks/device, four captures/precision and accepted Maronne stages pass. Public threshold remains nondifferentiable. |
| Surface normalization guards | Complete | Frontend2c91c87;30 focused checks per device/precision; all compiled libraries unchanged. |
| Shifting characteristic velocity | Complete | Frontendfcb0547;82 owner/80 routine, three gradchecks/device, four captures/precision and accepted Michel stages. |
| Raw delta shift | Complete | Frontendb3fffbe;146 owner/140 routine, six gradchecks/device, four captures/precision and public restriction/cap composition. |
| Sampling delta shift | Complete | Frontendca6d851;178 owner/172 routine, six gradchecks/device, four captures/precision, public Michel AD composition and accepted stages. |
| Manual implicit pair values | Complete in inherited scope | Frontendfb158e3;75 checks/context and two primal captures/precision. Detached Warp public API and native AD guards documented; AD unsupported, not newly implemented. |
| Per-side pressure / work | Complete | Frontend1baccad;174 checks/context, six numerical gradchecks/device and four CUDA captures/precision. Work-factor Warp adjoint repaired without changing primal. |
| Surface-aware pressure | Complete | Frontend76567f8;202 checks/context, all six schemes, six numerical gradchecks/device, four CUDA captures/precision and accepted delta-SPH stages. |
| Incompressible alpha moment | Complete in inherited CSR scope | Frontend9aa0661;149 checks/context, six numerical gradchecks/device, two CSR captures/precision and accepted Band DFSPH stages. Grid restriction retained. |
| Wall position moment | Complete | Frontend773c58c;169 checks/context, six numerical gradchecks/device, four CSR/grid captures/precision, public Adami products and bounded accepted AC stages. |
| Projection wall-gradient sum | Complete | Frontend2195d45;154 checks/context, six numerical gradchecks/device, four captures/precision and accepted IISPH stages. Exact kind-1 filter and ignored directions retained. |
| Projection total gradient sum | Complete | Frontend426484d;162 checks/context, six numerical gradchecks/device including composition, four captures/precision and accepted IISPH stages. Global wall-field roles retained. |
| Projection density rate | Complete | Frontendd32e2e3;176 checks/context, six numerical gradchecks/device including composition, four captures/precision and accepted IISPH stages. CPU36-39% overhead versus Warp retained. |
| Projection pressure acceleration | Complete | Frontendcf9d956;179 checks/context, six numerical gradchecks/device including composition, four captures/precision and nonzero pressure-force IISPH stages. CPU overhead retained. |
| Projection pressure diagonal | Complete | Frontend4a612fc;173 checks/context, six numerical gradchecks/device including composition, four captures/precision and accepted IISPH stages. |
| Projection contact pressure diagonal | Complete | Frontend7d03bd7;228 checks/context, six numerical gradchecks/device including composition, four captures/precision and contact-Shepard IISPH stages. |
| Projection sampled gravity | Complete | Frontend23c1e28;172 checks/context, six numerical gradchecks/device including composition, four captures/precision and sampled-wall contact-Shepard IISPH stages. All seven projection maps now have first-order products. |
| All artificial compressibility / dynGPUSPH wrappers | **Deferred by user** | Skip all ACSPH for now; existing limitations retained. Wadsley retains inherited primal-only diagnostic scope. |

**Foundations13/13; zero native core partial rows; zero required frontend AD gaps. Four missing ACSPH rows are explicitly deferred (zero partial AD rows).** Native Liu/MDBC reverse matches the inherited first-order
scope; native JVP is an extension because Warp has no registration. No general
functional, higher-product or shared row-chunk AD claim. MDBC zero-seeded reverse
retains reference NaN/Inf categories at pathological inactive gates, while its
native JVP differentiates the inactive piecewise map as zero.

Implementation checkpoints: Liu **6890829**, MDBC **10b63c5**, correction moment
**2e10732**, mean pair limiter **2361c9b**, Godunov force/work **cfa54ff**, shock signal speed **12e650b**, Read–Hayfield maximum **590bed6**, entropy **fef88a9**, delta density **443d359**, delta viscosity **1a5ba94**, conductivity **6009626**, artificial viscosity **b8595f2**, conjugate heating **fedd4c0**, CompSPH force **f11e43c**, standalone heating **a87146f**, direct work **8cc1f32**, Gaussian density **5cd0924**, Inutsuka force/work **a6518b8**, PESPH sums **36a5388**, PESPH force **bf99fd4**. Mean-limiter evidence is
`native-frontend-reconstruction-phi-ad-20261107-r1`; its focused selection is
31 routine / 120 owner / 176 exhaustive (collected only). Completed evidence
archives retain final results, exact selections, source/library hashes, wrappers,
failed checks and probes. No earlier archive was overwritten. The active phase
table and recommended later dependency order are in the detailed plan. Send the
active phase table with results and NEXT after each operator step.

## Use the existing worktrees

| Repository | Checkout | Branch / committed checkpoint before this handoff |
| --- | --- | --- |
| Frontend implementation | `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH` | `codex/native-frontend-operators`, `25e5ac1` (dilation; Sum-volume38a53ce, periodic49d1e6f); subsequent tracker commit in `git log -2` |
| Core implementation | `/tmp/warpsph-native-frontend-core` | `codex/native-frontend-operators`, `ff72d93` |
| Research | `/home/lu26029/dev/warpSPHDevelopment/core/research/native-backend` | `666b993`, unchanged |
| Project entry / mirrored docs | `/home/lu26029/dev/warpSPH` | `main`; implementation is in the worktrees above |

Inspect `git log -2` for the exact subsequent tracker/handoff commit. Do not start operator edits in the main checkout,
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

Latest qualified runtime wrapper: `/tmp/warpsph-heating-python-r2.sh`.
It selects the frontend/core worktree sources, native operators, GPU native
build, the `warp` Python and `/tmp/warpsph-heating-r2-build` extension cache.
Its retained copy is in the heating evidence archive. Frontend imports require the
supported Warp core backend plus native OPERATORS and
`warpSPHBootstrap.bootstrap(precision=...)`; setting the entire core BACKEND to
native before frontend import fails existing shared Warp helper declarations.
Follow the archived commands rather than inventing an import sequence.

Before editing/rebuilding C++/CUDA, clone a fresh extension cache and repoint the
wrapper. Never overwrite a shared library mapped by a running process. Wait for
exclusive GPU access for timing measurements; the user requested clean timings.

Evidence root:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/`

- `native-frontend-delta-viscosity-ad-20261107-r1`: COMPLETE velocity diffusion; 76/177/207 selections, vector adjoint contraction, Morris reverse replay/finite selected JVP, final source/library pins, failed checks and dependent controls retained.
- `native-frontend-delta-density-ad-20261107-r1`: COMPLETE density/scalar diffusion; final source/library pins, 54/206/206 focused counts, explicit Wendland fix, 90-digit conditioned geometry bounds, failed checks and old-library regression retained.
- `native-frontend-rhentropy-ad-20261107-r2`: COMPLETE entropy operator and full Read switch toy AD composition; FP64 CPU128/GPU134, FP32 routine CPU47/GPU50, skips explicit in receipt. Direct-gradient Godunov controls pass. Rejected scalar-forward probes, initial setup/observer failures, and r1 metadata archive retained. Final JVP uses the bounded pair trace.
- `native-frontend-rhvmax-ad-20261107-r1`: COMPLETE maximum operator; entropy/full-switch composition subsequently qualified above. Source/library pins, first-cell NaN and dependent controls, initial fixture failure retained.
- `native-frontend-vsig-ad-20261107-r1`: COMPLETE; source/library pins, exact finite/nonfinite reverse/JVP scope, 90-digit alias bound, final runs, failures and capture-control probe.
- `native-frontend-gsph-ad-20261107-r1`: COMPLETE; Godunov force/work source/library pins, exact focused runs, failed probes and public accepted-stage control.
- `native-frontend-reconstruction-phi-ad-20261107-r1`: COMPLETE; native mean-limiter extension and public composition qualification.
- `native-frontend-reconstruction-matrix-ad-20261107-r1`: COMPLETE; qualified correction-moment dependency, focused final results and source pins.
- `native-frontend-mdbc-ad-20261107-r1`: COMPLETE; implementation 10b63c5, final focused results, source/library hashes, raw failures and wrappers. Also retains the expanded 43-case Liu FP32 routine follow-up.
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

## Active operator checkpoint — surface dilation complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Barecasco, periodic and Sum-volume follow-ups | Complete | Earlier operator-specific evidence retained; core remainsff72d93. |
| Surface mask dilation / repeated public sum | Complete | Implementation25e5ac1. FP64 CPU111+6 CUDA skips/GPU117; FP32 routine CPU91+8 skips/GPU94+5 FP64 skips. Nine actual FP64 reverse/forward gradchecks/device; six FP64 capture patterns. |
| Frozen geometry / execution | Complete | All15 kernels, six supports,15 directions, ignored/paired corrections, selected field JVP, singular reverse replay, per-cell groups, fixed/implicit grid omissions, sparse mixed widths, deterministic transpose and direct owned rows qualify. |
| Shared maximum-support correction | Complete for Sum/dilation | Warp NaN-aware maximum, backend signed-zero values and reverse tie routing are retained.21 directed cases/device/precision exercise both consumers; prior regular branches are unchanged. |
| Accepted expanded-mask consumer | Complete | Three accepted Sun-delta dam-break steps with two expansion passes per detection on both devices/precisions; nontrivial dispatch at every accepted RHS. Tiny A/B fixtures omit video. |
| Existing maximum-support callers | **NEXT audit** | Check other separately implemented maxima against the verified Warp contract, then close cone/Maronne counts before shifting. |

Evidence `native-frontend-surface-dilate-ad-20261108-r1`. Selection **99 routine /
117 owner /123 exhaustive collected only**. Each final unique union combines the
unchanged r2 regular campaign and21 distinct r3 maximum controls, exactly matching
the filtered manifests with no repeated IDs. Both source variants, library hashes,
wrappers, installed reference hash and failed probes are retained. No broad core or
completed Sum campaign was repeated. Fresh caches preceded C++ edits; no mapped
library was replaced.

Dilation is the linear sum of mask values over W_CRK>0, including self. The public
wrapper repeats that map without thresholding. Reverse preserves zero-adjoint
kernel and unused-volume replay; native classic forward differentiates only the
selected field sum. Shared literal helper extraction is also checked through Sum
at singular inputs. Maximum support keeps a lone non-NaN operand and preserves
Warp CPU/GPU signed-zero behavior; reverse ties/both-NaN route to reference.
Native reverse is detached first order. JVP reverse/nested forward, generic
functional/vmap, shared row-chunk AD/capture and simulation AD remain unclaimed.

Timing diagnostics include dispatch observation. Last two CPU steps measured about
362ms native versus341-343ms Warp, roughly6% overhead in this tiny sample. CUDA64
measured19.66ms versus20.52ms. Cold setup and the initial zero diagnostic row are
separated in the retained canonical timing summary; two-step observations support
no performance-improvement claim. No optimization or tolerance relaxation.

**21 grouped frontend AD gaps remain:21 missing, zero partial; core zero partial.**
Continue the maximum-support audit, then cone/Maronne, shifting, pressure,
incompressible moments, projection and artificial compressibility.

## Active operator checkpoint — maximum-support follow-up complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface dilation | Complete | Existing operator-specific owner, capture and accepted-stage evidence retained. |
| Shared and manual maximum supports | Complete | Frontend1f29268, core4be1b3c. Warp NaN-aware values, CPU/CUDA signed-zero behavior and taped maximum routing retained; explicit >= direction selection remains distinct. |
| Frontend qualification | Complete |100 cases in every tier. FP64 CPU98+2 CUDA skips/GPU100; FP32 CPU96+4 skips/GPU98+2 FP64 skips.15 affected entrypoints,21 Sum/dilation controls, two actual gradchecks/device and two capture branch switches. |
| Core qualification | Complete |69 bounded cases/context. FP64 CPU/CUDA69; FP32 CPU/CUDA67+2 FP64 skips. Eleven affected owners, two actual gradchecks/device and12 explicit product reverse comparisons. |
| Cache provenance | Complete | Copied Ninja entries with zero header dependencies left old CUDA objects. Failed r1 evidence retained; fresh r2 caches forced26 old target objects to rebuild. Earlier16 dilation libraries unchanged. No source/tolerance change used to repair cache failures. |
| Cone and raw Maronne counts | **NEXT** | Qualify primal, inherited reverse replay and native zero JVP. Public Maronne boolean threshold remains nondifferentiable, then proceed to shifting. |

Immutable evidence: `native-maximum-support-ad-20261108-r1`. Four actual FP64
reverse/forward gradchecks/device across the two repositories. Public Warp explicit
wrappers reject PartialSymmetric; supported Gather compositions independently
reconstruct its maximum value and explicit direction selector for density,
interpolation, gradient and Laplacian product reverses. Polynomial directions
include its independent query-support basis normalization. Numeric comparison
budgets remain FP32 4e-5 / FP64 5e-10. No broader higher-order, solver AD or new
performance claim. Existing accepted-stage evidence covers unchanged regular
states; no additional solver trajectory run for this branch follow-up.

**21 grouped frontend AD gaps remain:21 missing, zero partial; core zero partial.**
Continue cone/Maronne, shifting, pressure, incompressible moments, projection and
artificial compressibility. The user authorized continuing until a real blocker.

## Active operator checkpoint — cone/raw Maronne counts complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface dilation and maximum follow-up | Complete | Earlier evidence retained; core remains4be1b3c. |
| Cone and raw Maronne count primal / reverse / JVP | Complete | Frontend9ef089f. FP64 CPU189+4 CUDA skips/GPU193; FP32 routine CPU143+6 skips/GPU147+2 FP64 skips. |
| Discrete and inherited singular contracts | Complete | Finite VJP and selected JVP are zero; Warp unused direction, kernel and apparent-volume replay retains NaN categories. Frozen branch candidates, real/zero-winding bounds, optional corrections, aliases and global owned identity qualify. |
| Validation and consumers | Complete | Two actual gradchecks/device, four CUDA capture patterns/precision, normalized-cover/cone composition and three accepted raw-Maronne dam-break steps per device/precision. Public Maronne boolean threshold remains nondifferentiable. |
| Matrix and footprint | Complete |149 routine /193 owner /193 exhaustive collected only;193/149 exact unique qualification unions.95 logical rows;19 frontend AD gaps missing, zero partial; core zero partial. |
| Surface calibration guards, then shifting | **NEXT** | Check older surface adapters against shared finite-positive normalization validation, then resume shifting, pressure, incompressible moments, projection and artificial compressibility. |

Evidence: `native-frontend-surface-counts-ad-20261108-r1`. No model default,
three-dimensional tangent formula, derivative budget or higher-order scope changed.
Native classic JVP is the zero selected map, including nonfinite directions; Warp
has no registration. Raw count reverse retains the reference's zero-adjoint
singular arithmetic. Unsupported viscosity lattice calibration produces a zero
coefficient and is rejected by both public hosts. A separate injected valid
constant exercises its unused normalized-kernel replay; actual viscosity lattice
calibration is not claimed. Actual Wendland calibration passes.

Fresh caches preceded C++ edits. Dependency-only preprocessing and hashes prove
seven dependency-empty but already-qualified CUDA objects do not include the
changed surface header; fresh r2 caches reuse them. An overly broad r1 prebuild
was stopped only in its owned subtree. All diagnostics, source variants, failed
fixtures and hash-traced passing subsets are retained without duplicate IDs.

Dispatch-observed warm CPU steps measured340.56ms native versus324.41ms Warp in
FP64, and360.51ms versus327.67ms in FP32 (roughly5-10% overhead in this tiny sample).
CUDA measured13.85ms versus15.01ms and9.18ms versus10.10ms respectively. Cold first
steps and setup remain in the raw receipts. Tiny three-step A/Bs omit video and
stream progress; no throughput improvement or simulation AD claim.

**19 grouped frontend AD gaps remain:19 missing, zero partial; core zero partial.**
The user authorized continuing until a real blocker; continue the queued work.

## Active operator checkpoint — surface normalization guards complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through cone/raw Maronne counts | Complete | Earlier numerical evidence retained; core4be1b3c unchanged. |
| Surface host normalization guards | Complete | Frontend2c91c87; all six hosts reject zero/NaN/Inf coefficients as Warp.30 focused cases pass per CPU/CUDA FP32/FP64 context. Valid primal, scalar/weighted reverse and native JVP remain equivalent. |
| Build and matrix | Complete | Python-only correction; all qualified C++ libraries byte-identical.95 logical rows;19 frontend missing AD rows, zero partial; core zero partial. |
| Shifting characteristic velocity | **NEXT** | Port the strict selected winner, inherited zero-adjoint search replay and native JVP before raw/sample shifting, then pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-surface-normalization-guards-20261108-r1`.
Real singular viscosity calibration rejects at the host; valid injected1.37
controls preserve existing numerical behavior. No new gradcheck, capture,
simulation, higher-order or functional claim. Prior owner qualification remains
authoritative. The user authorized continuing until a real blocker.

## Active operator checkpoint — characteristic velocity complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through surface guards | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Michel characteristic velocity | Complete | Frontendfcb0547. FP64 CPU78+4 CUDA skips/GPU82; FP32 routine CPU73+7 skips/GPU77+3 FP64 skips. |
| Reverse and native JVP | Complete | Strict first positive winner; admitted loser zero-adjoint replay and saved quotient preserve singular categories. Three actual gradchecks/device; four CUDA captures/precision. Owned rows, grids, frozen omissions and public Michel velocity composition qualify. |
| Accepted stages | Complete | Three Michel-shifting dam-break finalizations/context, nonzero U_char and strict physical-state parity. Full shifting/solver AD remains outside this checkpoint. |
| Matrix and selection | Complete |80 routine /82 owner /82 exhaustive collected only;95 logical rows,18 frontend missing AD rows, zero partial; core zero partial. |
| Raw delta shift | **NEXT** | Port primal/scalar and weighted reverse/native JVP before sampling and implicit pair terms, then pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-shifting-velocity-ad-20261108-r1`.
Fresh caches preceded isolated C++ additions; shared headers and earlier library
hashes remain unchanged. Six calibration fixtures initially omitted required n_h;
corrected results replace only those failed IDs in the exact disjoint union.
All originals and stage timing variants remain retained. No tolerance relaxation.

Final A/B wall seconds (Warp/native): CPU64 2.868/2.672, CPU32 2.793/.302,
CUDA64 3.399/.250 and CUDA32 3.076/.113. Last-two-step means in ms:
CPU64 410.10/397.32, CPU32 121.89/29.42, CUDA64 18.56/18.46 and CUDA32 11.15/10.31.
Cold setup and substantial CPU variability (earlier native FP32 ~395ms) prevent
a throughput improvement claim. Tiny three-step A/Bs stream progress and omit
video; diagnostic dispatch observations are included in timing.

First-order Warp reverse is inherited; native classic JVP is an extension. No
functional/vmap, higher-product or shared row-chunk AD claim. The user authorized
continuing until a real blocker; continue raw shifting.

## Active operator checkpoint — raw delta shift complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Michel characteristic velocity | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Raw delta shift | Complete | Frontendb3fffbe. FP64 CPU142+4 CUDA skips/GPU146; FP32 routine CPU130+10 skips/GPU134+6 FP64 skips. |
| Reverse and native JVP | Complete | All15 kernel laws, six supports,15 directions and singular boundary/tensile arithmetic preserve inherited behavior. Six actual gradchecks/device; four CUDA captures/precision. Public surface restriction/lambda gate/cap composition passes. |
| Build provenance | Complete | Fresh caches; corrected registration-name mismatch before numerical execution. Source-hash-identical completed CUDA object reused, binding rebuilt. Earlier qualified libraries unchanged. |
| Matrix and selection | Complete |140 routine /146 owner /146 exhaustive collected only;95 logical rows,17 frontend missing AD rows, zero partial; core zero partial. |
| Sampling delta shift | **NEXT** | Port its spacing-derived W0, volume weighting, renormalization and unused reverse arithmetic before implicit pair terms, pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-raw-shift-ad-20261108-r1`.
The initial33 binding failures did not execute numerical products; all originals
remain retained. Final qualifications use exact disjoint unions, unchanged
FP32/FP64 tolerance budgets and no unrelated core sweep. Kernel values retain
their taped clamp/quotient path; gradients retain their custom regularized
Hessian. Separate corrected-value and corrected-gradient evaluations are kept.

No production computeDeltaShiftRawWarp consumer was found beyond exports/tests.
This checkpoint claims operator and public restriction/cap composition evidence,
not a simulation badge, solver AD or throughput improvement. Native classic JVP
extends first-order Warp reverse; no functional/vmap, higher-product or shared
row-chunk AD claim. Continue the authorized queue until a real blocker.

## Active operator checkpoint — sampling delta shift complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through characteristic velocity and raw shift | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Sampling delta shift | Complete | Frontendca6d851. FP64 CPU172+6 skips/GPU176+2; FP32 routine CPU162+10 skips/GPU164+8. |
| Reverse and native JVP | Complete | Spacing-derived W0, FP32 scalar ABI, volume/renormalization and unused reverse replay qualify. Six actual gradchecks/device; four CUDA captures/precision. |
| Consumers | Complete | Public single-iteration Michel reverse/JVP and three accepted production finalizations/context pass. No solver AD claim. |
| Matrix and selection | Complete |172 routine /178 owner /178 exhaustive collected only;95 logical rows,16 frontend missing AD rows, zero partial; core zero partial. |
| Implicit-shifting pair terms | **NEXT** | Audit the inherited public AD scope first: its hand-launched Warp path allocates detached edge outputs. Then continue pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-sample-shift-ad-20261108-r1`.
The native primal avoids a new tensor c_max readback. Both actual weight choices
retain the unused apparent-volume/density/controller reverse expressions.
Sampling directly evaluates W0's shape outside support, including Poly6.
CPU cohesion explicitly materializes a multiply before subtracting; the
near-zero spacing denominator exposed an otherwise-amplified FMA difference.
The private tape groups the reference custom gradient's matrix-vector and
support-dot pullbacks. A shared-template pragma and alias-buffer experiment
were discarded; a templated method resolves the CUDA nested-lambda failure.

Ordinary sampling fixtures use particle volumes of order1/N; masses inherited
from a force fixture put W0 at its pole. Original high-gain and failed numerical
fixtures are preserved. CPU FP32 shared3D position reductions and two pinned
high-gain controls use an independent90-digit equation and counted unsigned-path
absolute bounds. All other components retain4e-5 FP32 /5e-10 FP64. No global
tolerance relaxation or hidden failure deletion. Exact disjoint qualification
unions, source variants and four compiled libraries are archived.

Three-step wall seconds (Warp/native): CPU64 5.832/2.667, CPU32 2.706/2.730,
CUDA64 23.571/.136 and CUDA32 .517/.082. Last-two-step means in ms:
CPU64 384.14/388.94, CPU32 411.25/391.14, CUDA64 16.86/20.01 and CUDA32 10.37/10.94.
The tiny CUDA sample shows roughly19% FP64 and5% FP32 overhead; cold starts,
CPU variability and diagnostic dispatch observation remain in raw evidence.
No throughput improvement claim. Tiny A/Bs stream progress and omit video.

Native classic JVP extends inherited first-order Warp reverse. No general
functional/vmap, higher-product or shared row-chunk AD claim. Continue the
user-authorized queue until a real blocker.

## Active operator checkpoint — implicit pair scope audit complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through velocity/raw/sampling shift | Complete | Earlier evidence retained; core4be1b3c unchanged. |
| Manual implicit edge values | Complete in inherited scope | Frontendfb158e3;75 bounded checks/context. CPU73+2 capture skips/CUDA75 in both precisions. |
| Public AD scope | Corrected | Warp allocates detached Torch outputs with no bridge. Native reverse/forward guards remain explicit. AD cells now unsupported for both backends, not newly implemented. |
| Primal fix and consumers | Complete | Raw Quartic/Quintic origin Hessian cancellation now matches Warp.15 laws, origin/near-origin/cutoff, actual manual Hessian matvec, strided/duplicate/empty arrays and two primal captures/precision pass. |
| Matrix and selection | Complete |75 routine /75 owner /75 exhaustive collected only;95 logical rows,15 frontend missing AD rows, zero partial; core zero partial. This drop is a scope correction. |
| Per-side pressure force / conjugate work | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then surface-aware pressure, incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-implicit-pair-scope-20261108-r1`.
The public helper's K/J/H are manually evaluated derivative tensors, not a
registered derivative of its returned Torch values. Four geometry/support/bound
roles verify detached Warp outputs and explicit native guards for reverse and
classic forward mode. No new AD, gradcheck or solver-AD claim is made.

The primal correction uses the already-qualified raw spline/custom
kernel-gradient Hessian primitive, preserving inherited epsilon regularization
and cancellation rather than substituting a smooth-origin jet. Initial two
origin failures are retained. The actual production matvec excludes self pairs
and agrees with the qualified core operator in2D/3D. No numerical model default,
simulation or throughput claim changed. Fresh caches and affected-object
invalidation preceded C++ edits; earlier sampled-shift libraries remain identical.
Continue the authorized dependency queue.

## Active operator checkpoint — per-side pressure complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Per-side pressure / conjugate work | Complete | Frontend1baccad.174 owner checks/context: CPU64 170+4 skips, CPU32 164+10; CUDA64 174, CUDA32 168+6. |
| Reverse and native JVP | Complete | Six actual FP64 reverse/forward gradchecks/device; independent Wendland equations, scalar/weighted products, sixteen single-input masks/directions and conservation pass. |
| Warp work-factor repair | Complete | Original reverse lost the query pressure/density/Omega work-factor gradient. Isolated seeds and finite differences prove the defect. Multiply separately returned factor and reduction in the caller; primal arithmetic unchanged. |
| Consumers and capture | Complete | Omega off/on production Monaghan Sod, three accepted steps each/context, final states agree. Four CUDA primal/reverse/JVP captures/precision. |
| Matrix and selection | Complete |49 routine /174 owner /174 exhaustive collected only;95 logical rows,14 frontend missing AD rows, zero partial; core zero partial. |
| Surface-aware pressure | **NEXT** | Close all six pressure schemes and corrected gradients, then incompressible moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-per-side-pressure-ad-20261108-r1`.
All15 kernels, six support wrappers,15 direction masks, separate/alias populations,
singular factors, skipped/empty/self rows, periodic bounds, calibrated normalization,
CSR widths/strides/duplicates/determinism/topology, supplied/implicit grids and global
owned-row self identity qualify. Native work reduces the unscaled dot products before
multiplying the once-evaluated query factor. Global4e-5 FP32 /5e-10 FP64 budgets remain
unchanged. First-order products only; no general functional/vmap, higher, shared
row-chunk or solver-AD claim. No numerical-model default changed.

Original18 reverse mismatches and the isolated0/1/3/10-neighbor acceleration/work
finite-difference probe are retained. The initial CPU stage fixture selected Owen
support, whose unrelated LUT requests CUDA in a CPU-only build; its failed receipt is
retained. The final fixture explicitly selects the existing Monaghan support option.
Tiny A/Bs stream progress and omit video. Four compiled libraries and source hashes
are archived; earlier implicit-pair libraries remain identical.

Last-two-step means in ms, Warp/native, Omega off then on:

| Context | Omega off | Omega on | Wall seconds off/on, Warp/native |
| --- | --- | --- | --- |
| CPU64 |95.99/106.96 |116.92/122.37 |.428/.386; .406/.426 |
| CPU32 |94.98/108.44 |109.96/120.88 |.443/.393; .389/.423 |
| CUDA64 |10.82/6.28 |5.92/5.65 |24.902/.089; .029/.033 |
| CUDA32 |9.24/4.19 |4.72/4.20 |1.082/.078; .025/.023 |

CPU stage overhead is roughly5-14% in this tiny fixture. CUDA first-control wall
costs include cold compilation. No throughput improvement claim. Continue the
authorized dependency queue.

## Active operator checkpoint — surface-aware pressure complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting and per-side pressure | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Surface-aware pressure | Complete | Frontend76567f8.202 owner checks/context: CPU64 198+4 skips, CPU32 192+10; CUDA64 202, CUDA32 196+6. |
| Reverse and native JVP | Complete | All six pressure schemes, query-only Antuono gate, broadcast pressures, corrected/renormalized gradients, double row sum and final vector/density quotient qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, four CUDA captures/precision, two accepted delta-SPH A/Bs/context. |
| Matrix and selection | Complete |52 routine /202 owner /202 exhaustive collected only;95 logical rows,13 frontend missing AD rows, zero partial; core zero partial. |
| Incompressible alpha moments | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then wall moments, projection and artificial compressibility. |

Immutable evidence: `native-frontend-surface-pressure-ad-20261108-r1`.
All15 laws, six supports,15 directional predicates,45 kernel origin/near-origin/
cutoff interactions, optional volume/correction paths, aliases, query mask policy,
singular factors and final divisions, individual active inputs/directions, sparse
CSR widths/strides/duplicates/determinism/topology, supplied/implicit grids, owned
query corrections/fields, periodic bounds and calibrated normalization pass.
Inherited self and outside candidates remain admitted; gradient wrappers supply
their own support gates. Query-excluded rows still execute the final division.
Grad-h and query volume are unused, matching Warp. The final density pullback
contracts one vector dot divided by rho squared. Global4e-5 FP32 /5e-10 FP64
budgets remain unchanged, with no independent tolerance exceptions or failed
numerical receipts. Fresh caches preceded new translation units; earlier
per-side pressure libraries remain identical. Four compiled libraries archived.

Production delta-SPH pressure-gradient renormalization off/on A/Bs each take three
accepted steps and agree in final states. Tiny loops stream progress and omit video.
Last-two-step means in ms, Warp/native, renormalization off then on:

| Context | Off | On | Wall seconds off/on, Warp/native |
| --- | --- | --- | --- |
| CPU64 |408.32/412.84 |407.85/423.87 |8.045/2.734;2.676/2.750 |
| CPU32 |414.28/406.72 |406.98/418.34 |2.824/2.676;2.678/2.712 |
| CUDA64 |18.92/20.84 |18.69/20.34 |28.524/.181;.124/.147 |
| CUDA32 |10.51/10.86 |10.32/10.75 |2.654/.111;.102/.106 |

CUDA tiny-stage overhead is roughly8-10% FP64 and3-4% FP32. CPU comparisons
range from about2% faster to4% slower. Cold compilation dominates first-control
wall costs; no throughput improvement claim. Ordinary first-order reverse and
classic native JVP only; no higher/general functional/vmap, shared row-chunk or
solver-AD claim. No numerical-model default or core source changed. Continue the
authorized dependency queue.

## Active operator checkpoint — alpha moments complete in CSR scope, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through shifting and pressure forces | Complete in inherited scope | Earlier evidence retained; core4be1b3c unchanged. |
| Incompressible alpha moment | Complete in inherited CSR/owned scope | Frontend9aa0661.149 owner checks/context: CPU64 147+2 skips, CPU32 141+8; CUDA64 149, CUDA32 143+6. |
| Reverse and native JVP | Complete in CSR scope | Two-pass reverse of the row-squared gradient sum; static reaction zero-adjoint replay preserved, discarded static tangent omitted. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, two CSR CUDA captures/precision, three accepted opt-in Band DFSPH A/B steps/context. |
| Matrix and selection | Complete |46 routine /149 owner /149 exhaustive collected only;95 logical rows,12 frontend missing AD rows, zero partial AD rows; core zero partial. Native alpha primal remains partial for its explicit grid restriction. |
| Incompressible wall moment | **NEXT** | Close primal/scalar and weighted reverse/native JVP, then projection and artificial compressibility. |

Immutable evidence: `native-frontend-alpha-ad-20261108-r1`.
All15 laws, six supports,15 direction masks,45 kernel origin/near-origin/cutoff
interactions, separate/alias areas and masses, corrected and uncorrected gradients,
renormalization, static-fluid reaction predicates, zero/NaN masses/areas, empty/
excluded rows, individual inputs/directions, sparse CSR widths/strides/duplicates/
determinism/topology, owned corrected rows, periodic bounds and normalization pass.
Densities, correction volumes, grad-h and the legacy includeBoundaryReaction flag
remain unused, matching Warp. The static reaction arithmetic is still evaluated,
including its zero-adjoint nonfinite paths. Native ordinary JVP follows only the
selected map. Two scalar-output determinism fixtures initially used vector seeds;
correct seeds rerun successfully, with original failures retained. No numerical
failure or tolerance exception; global4e-5 FP32 /5e-10 FP64 unchanged.

Explicit native CSR/owned-row scope is retained. Warp's grid path squares each
cell's sum before accumulating; substituting a global square would change the
formula. Supplied compact grids and implicit search remain rejected. Native
primal stays partial in the inventory; reverse/JVP qualify the supported CSR
scope. No grid-policy expansion, shared row-chunk AD, higher/general functional/
vmap or solver-AD claim. No numerical-model default or core source changed.

The tiny production fixture selects the existing experimental Band DFSPH option
and observes actual alpha dispatch through three accepted steps. Final states
agree; this is dispatch/parity evidence, not model adoption. Progress is streamed,
video omitted. Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |4.314/1.778 |112.60/111.49 |
| CPU32 |3.757/1.774 |115.09/113.37 |
| CUDA64 |24.142/.105 |9.11/7.17 |
| CUDA32 |.469/.073 |6.91/4.35 |

Cold compilation/setup and first control steps bias wall/short-stage comparisons;
no throughput improvement claim. Fresh caches preceded each C++ revision;
the small row tape and pair trace are bounded independently of neighbor count.
Four compiled libraries, original prototype and exact disjoint receipt unions are
archived. GPU64 additionally passed18 inherited Cartesian primal checks, retained
raw and audited out of the149-case owner manifest to avoid repeating unchanged
wall coverage. Earlier surface-pressure libraries remain identical. Continue the
authorized dependency queue.

## Active operator checkpoint — wall moment complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through pressure forces and alpha | Complete in inherited scope | Earlier evidence retained; alpha's explicit grid restriction remains. Core4be1b3c unchanged. |
| Wall position moment | Complete | Frontend773c58c.169 checks/context: CPU64 165+4 skips, CPU32 159+10; CUDA64 169, CUDA32 163+6. |
| Reverse and native JVP | Complete | Literal volume/density arithmetic, corrected kernel values, minimum-image displacement, cell-group reductions and true supplied/implicit grids qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, public Adami wall-pressure reverse/JVP, four CUDA captures/precision and three accepted bounded AC steps/context. |
| Matrix and selection | Complete |50 routine /169 owner /169 exhaustive collected only;95 logical rows,11 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection wall-gradient sum | **NEXT** | Close per-operator primal/scalar and weighted reverse/native JVP, then remaining projection operators and artificial compressibility. |

Immutable evidence: `native-frontend-wall-moment-ad-20261108-r1`.
All15 kernels, six supports,15 masks,45 kernel boundaries, separate/alias
populations, apparent and explicit volumes, optional CRK, thirteen single-input
masks/directions, zero/NaN mass/density/support, self/empty/outside candidates,
sparse CSR widths/strides/duplicates/determinism/topology, owned query values,
periodic bounds, calibrated normalization and supplied/implicit grids pass.
`(m/rho)*rho` remains literal; finite cancellation is not simplified across its
singular derivatives. Renormalization, gradA/gradB, grad-h and query volume remain
unused, matching Warp. The public Adami composition includes already-qualified
common core gathers, plus the new wall moment. No higher/general functional/vmap,
shared row-chunk or solver-AD claim. Global4e-5 FP32 /5e-10 FP64 unchanged, no
numerical tolerance exception. No numerical-model default or core source changed.

The first generated CPU/CUDA sources retained an obsolete fragment and failed to
compile. The prototype and logs are preserved; the corrected source was built
in fresh R2 caches before numerical qualification. Earlier alpha libraries remain
identical. Four compiled libraries and exact disjoint receipt unions are archived.
The obsolete inherited wall forward-only assertion now verifies a finite native
position gradient; alpha's explicit grid guard remains tested.

Three-step AC hydrostatic-column A/Bs use four fixed pseudo-iterations each,
observe production wall-moment dispatch and agree in final states. CUDA graphs
are enabled on GPU. This bounded consumer fixture makes no pseudo-time convergence
or numerical-model adoption claim. Progress is streamed; tiny A/Bs omit video.
Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |5.985/4.068 |970.62/1016.00 |
| CPU32 initial |4.371/4.134 |596.92/1031.09 |
| CPU32 performance-only repeat |4.218/4.057 |966.94/1008.89 |
| CUDA64 |.898/.150 |28.50/31.57 |
| CUDA32 |.856/.114 |19.24/18.58 |

The initial CPU32 control varied from294 to900ms across its final two steps;
its single tiny repeat is retained separately, without replacing the original
or adding duplicate owner IDs. CPU64/warm-repeat CPU32 show about4-5% overhead,
CUDA64 about11% overhead and CUDA32 about3% lower time. Cold starts, small sample
and CPU variability prevent throughput improvement claims. Continue the
authorized dependency queue.

## Active operator checkpoint — projection wall gradient complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through pressure forces and incompressible moments | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection wall-gradient sum | Complete | Frontend2195d45.154 checks/context: CPU64 150+4 skips, CPU32 144+10; CUDA64 154, CUDA32 148+6. |
| Reverse and native JVP | Complete | Exactly kind-1 reference samples, all query kinds, ignored operation direction/rowStart semantics, literal custom gradient products and global rest-volume fields qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device, independent Wendland equations, four CSR/grid captures/precision and three accepted IISPH A/B steps/context. |
| Matrix and selection | Complete |50 routine /154 owner /154 exhaustive collected only;95 logical rows,10 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection total gradient sum | **NEXT** | Close the fluid sum plus global wall-gradient field, then other projection operators and artificial compressibility. |

Immutable evidence: `native-frontend-wall-gradient-ad-20261108-r1`.
All15 laws, six supports,15 ignored operation-direction choices, arbitrary
nonwall kinds, all query kinds,45 kernel origin/near-origin/cutoff cases,
separate/alias populations, unused masses/densities, eleven individual input
masks/directions, singular support/volume fields, live duplicate wall edges,
sparse CSR widths/strides/determinism/topology, oversized global-volume tails,
owned query geometry, periodic bounds, calibrated normalization and actual
supplied/implicit grid traversal pass. Self/outside candidates remain admitted;
raw kernel-gradient wrappers implement their support gates. The pullback groups
one matrix-vector product and one support dot per raw gradient, preserving
reference rounding and singular categories. Global4e-5 FP32 /5e-10 FP64
unchanged; no numerical tolerance exception.

Initial CPU64/CUDA64 production controls omitted the declared rowStart extra and
failed before comparison. Corrected harness-only reruns pass; failed receipts
and exact disjoint final owner unions are archived. No operator numerical case
failed. Fresh caches preceded new translation units; earlier wall-moment
libraries remain identical. Four compiled libraries and source hashes archived.
No core source or numerical-model default changed. First-order ordinary reverse
and classic native JVP only; no higher/general functional/vmap, shared row-chunk
or solver-AD claim.

Production IISPH dam-break A/Bs observe actual wall-gradient dispatch through
three accepted steps and agree in final states. Tiny loops stream progress and
omit video. Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |1.791/1.706 |78.23/83.33 |
| CPU32 |1.730/1.703 |79.63/82.21 |
| CUDA64 |3.123/.103 |6.82/5.11 |
| CUDA32 |.405/.092 |4.56/3.11 |

CPU tiny-stage overhead is about3-7%. Cold control compilation/initialization
biases CUDA and wall-time comparisons; no throughput improvement claim.
Continue the authorized dependency queue.

## Active operator checkpoint — total gradient sum complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection wall gradient | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection total gradient sum | Complete | Frontend426484d.162 checks/context: CPU64 158+4 skips, CPU32 152+10; CUDA64 162, CUDA32 156+6. |
| Reverse and native JVP | Complete | Exactly kind-0 fluid samples plus globally indexed wallGradient[i+rowStart], unfiltered query rows and ignored operation direction qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall-gradient cases. Independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |56 routine /162 owner /162 exhaustive collected only;95 logical rows,9 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection density rate | **NEXT** | Close continuity with global velocity/wall fields, then pressure acceleration/diagonals, sampled gravity and artificial compressibility. |

Immutable evidence: `native-frontend-gradient-sum-ad-20261108-r1`.
All15 laws, six supports,15 ignored direction settings, arbitrary reference/query
kinds,45 admitted origin/near-origin/cutoff controls, separate/alias populations,
unused masses/densities, twelve individual input masks/directions, singular
supports/volumes, live duplicate fluid edges, sparse CSR widths/strides/
determinism/topology, oversized global volume/wall fields, owned global offsets,
row-range overflow guard, periodic bounds, normalization and actual supplied/
implicit grids pass. The field addition preserves zero/NaN/Inf primal values
without introducing absent tangent dependencies. A wall field aliased to query
positions and actual composition with the qualified wall-gradient operator pass
ordinary reverse and native classic JVP. Three standalone/separate and three
composed/alias numerical gradchecks per device qualify all dimensions.

Global4e-5 FP32 /5e-10 FP64 unchanged; no tolerance exception, failed numerical
case or build failure. Fresh caches preceded new translation units; earlier
wall-gradient libraries remain identical. Four compiled libraries and exact
disjoint receipts archived. No core source, numerical-model default, higher/
general functional/vmap, shared row-chunk or solver-AD scope changed.

Three accepted IISPH dam-break A/B steps/context observe total-gradient dispatch
and agree in final states. Tiny loops stream progress and omit video. Wall
seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |5.084/1.698 |77.91/84.67 |
| CPU32 |1.810/1.741 |86.15/84.15 |
| CUDA64 |23.558/.080 |6.85/5.30 |
| CUDA32 |.428/.090 |4.66/3.35 |

CPU64 shows about9% tiny-stage overhead; CPU32 is about2% lower. Cold control
compilation/initialization biases CUDA and wall-time comparisons; no throughput
improvement claim. Continue the authorized dependency queue.

## Active operator checkpoint — projection density rate complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection gradient sums | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection density rate | Complete | Frontendd32e2e3.176 checks/context: CPU64 172+4 skips, CPU32 166+10; CUDA64 176, CUDA32 170+6. |
| Reverse and native JVP | Complete | Exact kind-0 query/reference gates, global velocity differences, wall dot, ignored operation direction and nonfinite active-direction semantics qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall-gradient cases; independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |62 routine /176 owner /176 exhaustive collected only;95 logical rows,8 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection pressure acceleration | **NEXT** | Close normalized pressure/density-ratio force and global wall channels, then diagonals, sampled gravity and artificial compressibility. |

Immutable evidence: `native-frontend-density-rate-ad-20261108-r1`.
All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
kernel origin/near-origin/cutoff controls, separate/alias populations, unused
masses/densities, thirteen individual inputs/directions, singular supports/
volumes/velocities/walls, excluded NaN query rows, isolated wall directions with
nonfinite velocity, velocity/reference-geometry and wall/query-position aliases,
live duplicate fluid edges, sparse CSR widths/strides/determinism/topology,
global tails/owned offsets/range-overflow guard, normalization, periodic bounds
and actual supplied/implicit grids pass. Pair custom gradients group Hessian and
support contractions; the row dot retains literal zero/nonfinite products and
omits absent tangent dependencies. Three standalone/separate and three composed/
alias numerical gradchecks per device qualify all dimensions.

Global4e-5 FP32 /5e-10 FP64 unchanged, with no tolerance exception or failed
operator numerical case. One copied mixed-product guard supplied a scalar-shaped
position tangent; corrected fixture rerun passes, with original failure retained
and audited out of the exact disjoint owner union. Fresh caches preceded new
translation units; earlier total-gradient libraries remain identical. Four
compiled libraries and sources archived. No core source, numerical-model default,
higher/general functional/vmap, shared row-chunk or solver-AD scope changed.

Three accepted IISPH dam-break A/B steps/context observe continuity dispatch and
agree in final states. Tiny loops stream progress and omit video. Wall seconds
Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| CPU64 |4.702/1.699 |59.67/81.21 |
| CPU32 |1.687/1.708 |59.93/83.11 |
| CUDA64 |23.372/.074 |8.04/6.38 |
| CUDA32 |.447/.080 |5.40/3.50 |

CPU stage overhead versus Warp is about36-39%, a measured limitation retained in
the evidence. Native stage time remains around the preceding all-native IISPH
checkpoints'81-85ms range; the isolated Warp continuity control is faster. Cold
CUDA controls and the tiny sample prevent throughput improvement claims.
Continue the authorized dependency queue.

## Active operator checkpoint — projection pressure acceleration complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection density rate | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection pressure acceleration | Complete | Frontendcf9d956.179 checks/context: CPU64 175+4 skips, CPU32 169+10; CUDA64 179, CUDA32 173+6. |
| Reverse and native JVP | Complete | Pair saved-scalar quotient and grouped query vector quotient retain literal density-ratio poles, global fields and exact fluid gates. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and nonzero pressure-force IISPH stages pass. |
| Matrix and selection | Complete |59 routine /179 owner /179 exhaustive collected only;95 logical rows,7 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection pressure diagonal | **NEXT** | Close pressure diagonal, contact diagonal, sampled gravity and artificial compressibility in order. |

Immutable evidence: `native-frontend-pressure-acceleration-ad-20261108-r1`.
All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, sixteen individual masks/directions, singular supports/volumes/global
pressure fields, excluded NaN queries, isolated inactive-force nonfinite fields,
vector field/query-position aliases, live duplicate fluid edges, CSR codecs/
strides/determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, periodic bounds and supplied/implicit grids pass. Final query
vector division groups its denominator pullback as dot(numerator,bar)/(den*den),
including underflow poles and zero adjoints; pair scalar division retains the
saved quotient. No tolerance exception: global4e-5 FP32/5e-10 FP64 unchanged.

The initial native JVP omitted the quotient's activity marker; fixed in fresh
R2 caches and requalified. The first integration fixture had identically zero
pressure and failed its nonzero-force assertion. The final fixture scales the
fluid cloud to0.85 about its centroid and exercises nonzero pressure force in
three accepted A/B steps/context, with matching final fields. This high-velocity
dispatch stress is not physical-method validation. Original failures, exact
receipt filters and strengthened isolated-field reruns remain archived. Tiny
loops stream progress and omit video. Four compiled libraries and sources are
retained; previous density-rate binaries and core source are unchanged. No model
default, higher/general functional/vmap, shared row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |1.782/1.718 |74.26/90.37 |
| cpu float32 |1.691/1.689 |68.95/88.69 |
| cuda float64 |23.579/0.110 |9.14/6.84 |
| cuda float32 |0.454/0.078 |5.91/3.83 |

Measured CPU overhead is retained as a limitation. Cold CUDA controls, differing
pressure iteration paths from the preceding zero-pressure fixture and the tiny
sample prevent throughput improvement claims. Continue the authorized queue.

## Active operator checkpoint — projection pressure diagonal complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection pressure acceleration | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection pressure diagonal | Complete | Frontend4a612fc.173 checks/context: CPU64 169+4 skips, CPU32 163+10; CUDA64 173, CUDA32 167+6. |
| Reverse and native JVP | Complete | Reconstructed row reduction, global self-volume/ratio/total-gradient nonlinear expression, saved scalar quotient and exact fluid gates qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and accepted IISPH stages pass. |
| Matrix and selection | Complete |57 routine /173 owner /173 exhaustive collected only;95 logical rows,6 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection contact pressure diagonal | **NEXT** | Close contact diagonal, sampled gravity and artificial compressibility in order. |

Immutable evidence: `native-frontend-pressure-diagonal-ad-20261108-r1`.
Reverse first reconstructs the primal sum of reference-volume-weighted squared
gradients, then differentiates the final expression with global self volume,
density ratio and total gradient before a second pair pass. JVP carries primal
and tangent reductions with explicit activity. The Warp reference already applies
the nonlinear factor outside the reduction; it remains unchanged.

All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, thirteen individual masks/directions, singular supports/volumes/global
fields, excluded NaN queries, isolated nonfinite reduction with only gradient
direction, gradient/query-position alias, live duplicate fluid edges, CSR codecs/
strides/determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, periodic bounds and supplied/implicit grids pass. Global4e-5
FP32/5e-10 FP64 unchanged, no tolerance exception or failed numerical case.

Three accepted IISPH A/B steps/context observe nonzero diagonal dispatch and
agree in final fields. Tiny loops stream progress and omit video. Four compiled
libraries and sources retained; previous pressure-acceleration binaries and core
source are unchanged. No model default, higher/general functional/vmap, shared
row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |5.070/1.699 |93.02/83.13 |
| cpu float32 |1.764/1.679 |79.96/84.64 |
| cuda float64 |23.353/0.088 |8.19/6.68 |
| cuda float32 |0.428/0.086 |4.91/3.53 |

Cold controls and tiny samples prevent throughput improvement claims; retained
native stage costs remain comparable to the preceding all-native fixture.
Continue the authorized queue.

## Active operator checkpoint — projection contact-pressure diagonal complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection pressure diagonal | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection contact-pressure diagonal | Complete | Frontend7d03bd7.228 checks/context: CPU64 224+4 skips, CPU32 218+10; CUDA64 228, CUDA32 222+6. |
| Reverse and native JVP | Complete | Independent gradient/contact periodic displacements, literal scalar interpolation and positive-denominator gates qualify with global owned field roles. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed wall/total-gradient cases; independent equations, four captures/precision and contact-Shepard IISPH stages pass. |
| Matrix and selection | Complete |69 routine /228 owner /228 exhaustive collected only;95 logical rows,5 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Projection sampled gravity | **NEXT** | Close sampled gravity, then the four artificial-compressibility rows in order. |

Immutable evidence: `native-frontend-contact-diagonal-ad-20261108-r1`.
The pair term multiplies reference volume, query-volume contact interpolation
and dot(kernelGradient,referenceWallGradient); the self term subtracts query
interpolation times dot(totalGradient,queryWallGradient). Kind-0 query/reference
and strict denominator>0 gates precede floating arithmetic; NaN/nonpositive
denominators exclude their terms. Query fields use i+rowStart and reference
indices remain global. Literal scalar kernel shapes, floor-norm derivatives,
support wrappers, saved scalar quotients and grouped gradient contractions
preserve the reference equations and first-order arithmetic.

All15 laws, six supports,15 ignored directions, arbitrary kinds,90 admitted
gradient/contact origin/near-origin/cutoff controls, separate/alias populations,
unused masses/densities, fifteen individual masks/directions, singular supports/
volumes/vector fields/denominators, excluded NaN queries and all-NaN fields behind
inactive denominator gates, mixed positive/excluded denominators, geometry/vector
field aliases, live duplicate fluid edges, CSR codecs/strides/determinism/
topology, global tails/owned offsets/range-overflow guard, normalization,
independent periodic windings and supplied/implicit grids pass. Global4e-5
FP32/5e-10 FP64 unchanged, no final tolerance exception. The initial CUDA32 viscosity near-origin
contact-position mismatch was traced to floating-point fusion in the dynamic scalar tape. A power
grouping prototype did not resolve it. A literal scalar reverse now matches
Warp bit-for-bit for unit and1e16/1e20/1e24 amplified probe seeds, including
the composed normalized scalar kernel. Fresh R3 caches and full requalification retain
the failed trial; the routine selection pins both gradient/contact viscosity
near-origin and adhesion cutoff regressions.

The initial contact-Shepard integration fixture lacked its required contour
provider and stopped during setup. The corrected existing analytic-wall fixture
provides that geometry; three accepted A/B steps/context observe nonzero contact
diagonal dispatch and agree in final fields. Analytic-wall IISPH remains an
experimental method; this gate qualifies backend dispatch and agreement. Failed
setup, both numerical trials, isolated probes and strengthened field/gate cases remain
archived. Tiny loops stream progress and omit video. Four compiled libraries and
sources retained; previous pressure-diagonal binaries and core source unchanged.
No model default, higher/general functional/vmap, shared row-chunk or solver-AD
claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |9.071/0.840 |15.85/14.07 |
| cpu float32 |6.400/0.807 |18.30/15.93 |
| cuda float64 |0.717/0.091 |12.14/9.59 |
| cuda float32 |24.522/0.085 |12.47/9.81 |

An initial CPU64 control measured about33% overhead; subsequent controls are
lower on both precisions and vary across repeats. The unchanged Wendland production formula and
this variation prevent attributing the difference to the viscosity AD repair.
Raw timings are retained. Cold controls and tiny samples prevent
throughput improvement claims. Compare
only matched analytic-wall contact-Shepard runs; the preceding sampled-wall
fixture used a different closure. Continue the authorized queue.

## Active operator checkpoint — projection sampled gravity complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through projection contact-pressure diagonal | Complete in inherited scope | Earlier evidence retained; alpha grid guard unchanged. Core4be1b3c unchanged. |
| Projection sampled gravity | Complete | Frontend23c1e28.172 checks/context: CPU64 168+4 skips, CPU32 162+10; CUDA64 172, CUDA32 166+6. |
| Reverse and native JVP | Complete | Exact kind-0 query/kind-1 solid gates, independent gradient and solid-contact periodic displacements, global owned contact/gravity fields and grouped gradient contractions qualify. |
| Numerical and consumer evidence | Complete | Six actual FP64 reverse/forward gradchecks/device include three composed geometry/contact/gravity cases; independent equations, public sampled boundary acceleration, four captures/precision and sampled-wall IISPH stages pass. |
| Matrix and selection | Complete |61 routine /172 owner /172 exhaustive collected only;95 logical rows,4 frontend missing AD rows, zero partial AD rows; core zero partial. |
| Artificial compressibility: dynGPUSPH operators | **NEXT** | Close dynGPUSPH operators, shifting, JST switch and residual in dependency order. |

Immutable evidence: `native-frontend-sampled-gravity-ad-20261108-r1`.
The known solid pressure extension is minus the sum of reference rest volume,
dot(queryGravity,minimum_image(referencePosition-queryContact)) and the kernel
gradient at queryPosition-referencePosition. The two periodic displacements carry
independent winding and bound derivatives. Query contact/gravity fields use
i+rowStart; volumes and reference geometry stay global. Query kind0 and reference
kind1 are literal gates, operation direction is ignored, and no self/radius skip
is added.

All15 laws, six supports,15 ignored directions, arbitrary kinds,45 admitted
origin/near-origin/cutoff controls, separate/alias populations, unused masses/
densities, thirteen individual masks/directions, singular supports/volumes/
contact/gravity fields, excluded NaN queries and no-solid all-NaN inputs,
geometry/vector aliases, live duplicate solid edges, CSR codecs/strides/
determinism/topology, global tails/owned offsets/range-overflow guard,
normalization, independent periodic windings and supplied/implicit grids pass.
Three standalone/separate and three shared-population contact/gravity kinematic
compositions pass actual reverse/forward gradcheck in every dimension. Public
sampled boundary-pressure acceleration uses its inherited Gather support.

All seven projection maps now have ordinary first-order reverse and native JVP
within the inherited scope. Their legacy forward-only check now requires finite,
nonzero aggregate position gradients. Two public-oracle fixture failures remain
archived: an incorrect KernelMean oracle for the Gather wrapper, then a missing
required kernel constructor argument. No numerical operator failure or tolerance
exception; global4e-5 FP32/5e-10 FP64 unchanged.

Three accepted sampled-wall contact-Shepard IISPH A/B steps/context observe
nonzero sampled-gravity dispatch and agree in final fields. Existing tank contour
geometry is supplied only for contact lookup; explicit particles representation
retains sampled wall quadrature. The runner's generic provider warning does not
change this test's representation. Tiny loops stream progress and omit video.
Four production binaries and sources retained; previous contact-diagonal
binaries and core source unchanged. No model default, higher/general functional/
vmap, shared row-chunk or solver-AD claim.

Wall seconds Warp/native and last-two-step means in ms:

| Context | Wall seconds | Last two steps ms |
| --- | --- | --- |
| cpu float64 |5.582/1.923 |159.98/152.66 |
| cpu float32 |2.009/1.897 |160.66/150.21 |
| cuda float64 |23.739/0.099 |11.63/10.04 |
| cuda float32 |0.629/0.081 |8.69/6.49 |

Cold controls and tiny samples prevent throughput improvement claims. Compare
only matched sampled-wall contact-Shepard controls; the previous analytic-wall
fixture used different quadrature. Continue the authorized queue.


### Qualified N2 periodic solver families — 9 November 2026

All8 compressible/meshless schemes now complete3steps→finalH5 in CPU/CUDA32/64
with fresh-process Warp import rejection and bitwise final state/time/energy
parity against native computation on Warp host types. tests/test_nativeImports.py
has20 positive CPU gates. Native declarations now belong to their real native
owners; optional reference kernels remain unchanged (72 definitions checked).
Core257c2d0 adds pure scalar argument exports. No C++ physics/default/tolerance
changes; no meshless/solve AD expansion. Report and evidence details:
docs/native_runtime_solver_families_2026_11_09.md.

NEXT within current N2: non-ACSPH sampled/modern analytic wall initialization
still eagerly imports the deferred ACSPH system through a wildcard. Narrow host
imports without porting ACSPH, then qualify walls, grid/rebuild, restart, 3D and
applicable graph ownership. N3 packaging/install remains pending and distinct.
Do not rerun completed archive/finalizer scripts; preserve original unrelated
Neighborhood/operator-capability edits. Legacy channel tables are non-blocking.


### Qualified N2 sampled walls — 9 November 2026

All5 supported delta/IISPH/DFSPH sampled-wall schemes complete3steps→finalH5
without Warp imports in CPU/CUDA32/64. All20 native/Warp-host runtime pairs are
bitwise equal (the computation is native in both). Pure scene initialization
avoids loading deferred ACSPH. Native owner metadata, default shifting/surface
owners and optional diagnostics/graph stream interop are separated; no option
was disabled. Cored288663 restores exact C2/C4/C6 reference host lattice factors
without changing C++ kernels, normalization settings or tolerances.22reference
owners/110definitions unchanged;1269/46skipFP64,502/13skipFP32,corehost7pass.
See docs/native_runtime_sampled_walls_2026_11_09.md. The finalizer and immutable
archive frontend-native-runtime-sampled-walls-20261109-r1 are already executed;
do not rerun them. Keep all unrelated entry edits unstaged/preserved.

NEXT N2: the actual modern analytic Scene still eagerly imports edge.warpbc and
legacy reference declarations; separate pure host/group/scene metadata and
optional reference kernels, then qualify polygon-provider import freedom.
Continue3D/grid/rebuild/restart/graph and N3installation. Legacy channel tables
remain non-blocking. All ACSPH and later meshless/solve AD remain deferred.


### Qualified N2 modern analytic provider — 9 November 2026

All5 analytic wall schemes complete3steps→finalH5 without Warp imports in
CPU/CUDA32/64, bitwise versus native computation on Warp host types (20pairs).
Boundary Scene/group metadata and optional reference declarations are separated;
13 reference kernel definitions unchanged. Independent periodic box/conditioned
triangle moments/contact/copy and actual mutable CUDA replay pass bothprecisions.
CPUreference56/7skipFP64 and21/4skipFP32; CPUimport2positive andCUDA2componentpairs.
No C++ numerical/default/tolerance or BoxRep m2 restriction change. Report:
docs/native_runtime_analytic_walls_2026_11_09.md and boundaries counterpart.
Archive/finalizer boundaries-native-scene-runtime-20261109-r1 already executed;
never rerun. Preserve the original unrelated entry edits.

NEXT N2: actual3D, grid/rebuild, checkpoint/restart and whole-step graph runtime
closure; then N3 installed execution without Warp. Component replay and prior
N1 launch checks do not substitute for these gates. Legacy tables non-blocking;
ACSPH/dynGPUSPH, meshless AD and solve adjoints remain deferred.


### Qualified N2 grid/lifecycle increment — 9 November 2026

The declared source-runtime matrix now covers complete 2D/3D periodic runs,
sampled and modern polygon analytic walls, fixed-support grids, changing grid
replay, whole-step graph recapture and checkpoint continuation without Warp
imports. Installation without Warp remains the separate N3 gate.

The first 3D PESPH startup blocker was the missing pure public compact-grid
builder. Its existing Torch geometry, sorting, collision buckets and descriptor
layout are preserved. Only the two key/hash launches select the existing native
C++ fixed_grid_keys operator. Pure grid helpers and fixed/graphed builders are
exported in the native namespace. Every descriptor field matches the Warp
reference exactly in dimensions 1/2/3, six support modes, hash lengths 1/7/4096,
empty roles and fixed layouts, in both precisions on CPU/CUDA. CUDA replay
changes positions and clones outputs before comparing a fresh eager rebuild.

Named native cases now import their selected owner. The 53-name builtin catalog
matches the full reference registry (52 modules), retains custom overrides and
keeps CLI help free of unrelated kernel owners. The reference Morton declaration
is optional; its kernel AST is unchanged. Native boundary/layout admission no
longer imports deferred ACSPH classes. Already-loaded ACSPH classes retain their
existing admission. Checkpoint identities admit the native scalar records with
the same keys/fields/values and strict undeclared-field rejection.

| Gate | CPU FP32 / FP64 | CUDA FP32 / FP64 |
| --- | --- | --- |
| Complete runtime base matrix | 34 passes + 2 skips each | 35 passes + 1 skip each |
| Supplemental support-grid / SPH checkpoint / body-pose checks | 15 passes each | 14 passes + 1 strict xfail / 15 passes |
| Exact dynamic/fixed grid layout | 2 precision tests, three runtime/operator combinations each | Both precisions, three combinations, actual changed-grid graph replay |
| Affected layout/continuation/reference contracts | 96 passes + 1 skip each | Source-runtime CUDA lifecycle checks above |
| Selected-case catalog | 2 passes | Same host metadata |

All eight periodic schemes run in 3D. Managed MFM/MFV checkpoint continuation
covers dimensions 2/3 and closure off/project with its bitwise contract. The
whole-step graph gate observes capture, replay and rebuild recapture, then exact
eager state equality. All complete-run fixtures check actual C++ dispatch,
accepted state/time, positive fluid density/support, energy bounds and final H5.

One standard Monaghan CUDA FP32 restart has an inherited alpha0s-history
limitation: 1/144 entries differs by 0.0009118517627939582. It reproduces exactly
on untouched frontend c161379 using the identical qualified native library and
Warp host runtime. The new regression is a strict expected failure only in that
configuration; CUDA FP64 and both CPU precisions pass. No tolerance was widened.
Standard PESPH restart intentionally refreshes finite-tolerance derived fields;
its existing policy is retained. The explicit liquid fixture startup dt matches
its maximum, so restart does not repeat a different startup step.

No C++ source, solver formula, numerical default or existing tolerance changed.
The source proof preserves the Morton kernel AST. Qualified unchanged libraries
were reused; a redundant frozen-path rebuild was stopped, then the affected
cache objects restored before final qualification. Library hashes are retained.
Fresh reference caches were used. Cold tiny loops stream progress, omit video
and retain wall/step timings in logs; these are correctness gates, not accepted
throughput measurements. Earlier matched 2D/3D boundary benchmarks remain the
performance evidence. Failed exploratory controls are preserved in the archive.

Next: remove unconditional Warp dependencies and qualify actual wheel installs
in isolated CPU/CUDA environments without Warp. Legacy full-channel tables,
ACSPH/dynGPUSPH, meshless AD and solve-level adjoints remain deferred.

Finalizer/archive frontend-native-runtime-grid-lifecycle-20261109-r1 executed; never rerun.


### Qualified N3 installed CPU — 9 November 2026

CPU installation without Warp is qualified in FP32/FP64: 49 passes and two
expected skips each, including complete 2D/3D periodic, sampled/modern analytic
walls, fixed-support grid, managed and standard checkpoints, body-pose restore,
final H5 and real installed CLI help. Both source/native-JIT wheels and their
native libraries are built fresh under isolated installed paths. The ordinary
offline pip resolver and pip check pass with 102 explicitly resolved shared
dependencies, no system site-packages/editables/source PYTHONPATH and no Warp
package. Import origins resolve inside the venv; actual C++ dispatch is observed.
CUDA installation is still compiling separately; this CPU gate does not certify it.

Archive/finalizer frontend-native-installed-cpu-20261109-r1 executed; never rerun.
Preserve the entry-state unrelated frontend edits and core pinv patch/test.

Installed mixed Scene components also pass CPU FP32/FP64: periodic boxes and
conditioned triangles, m1/explicit m2, contact/copy and preserved raw BoxRep m2
restriction. Every output matches the qualified source snapshots bitwise. The
maintained installation validator now includes this component probe. Evidence:
/tmp/native-stack-installed-scene-cpu-r1 (to be retained with the final N3 archive).
CUDA installation remains in its separate fresh build gate.


### Qualified N3 installed stack — 9 November 2026

The declared N0–N3 native frontend matrix is qualified on CPU/CUDA FP32/FP64.
Kernel-launch freedom, source import freedom and real installation without Warp
have distinct evidence. The installed complete-run matrix has 49 passes and two
expected skips on both CPU precisions; CUDA FP32 has 49 passes, one skip and one
strict inherited checkpoint xfail; CUDA FP64 has 50 passes and one skip.
Installed mixed box/conditioned-triangle Scene components match the qualified
source outputs bitwise in both precisions, including actual changed-query/body
CUDA graph replay. Legacy full-channel tables remain non-blocking/deferred.

Finalizer/archive frontend-native-installed-stack-20261109-r1 executed; never rerun.

## Merge-readiness priority — 2026-11-09

User requests investigating the five inherited FP32 CompSPH AD failures before integration, then bringing the current native checkpoint to a mergeable state and integrating current repositories before a separate performance branch. CPU performance is secondary; permeability coupling remains deferred. Preserve the qualified N0–N3 gates, existing numerical contracts and tolerances. First compare native/Warp products with independent equations at identical rounded inputs; baseline reproduction alone is not a diagnosis.


## CompSPH stabilization checkpoint — 2026-11-09

The original five CPU FP32 failures are repaired without changing primal values,
local scalar Jacobians, defaults or tolerances. CPU force reverse uses host-only
wide cotangent accumulation; FP32 inferred-volume heating differentiates the
cancelled mass-based expression, preserving explicit-volume and singular replay.
Full CPU force/heating/work/operator suites pass (863/899 FP32/FP64); CUDA owner
suites have 541 passes/3 inherited failures in FP32 and 568 passes in FP64.
Pre-repair CUDA libraries reproduce all three exact discrepancies. Core AD 40,
standalone 6 and real installed-no-Warp owner checks pass. 5,400 old/new primal
tensors match bitwise. Core repair commit `348fcbf`. See the
[stabilization report](docs/native_compsph_ad_stabilization_2026_11_09.md).

The raw DeltaSPH-viscosity force fixture has disjoint strict acceptance intervals
for Warp and the independent FP64 equation; native-only changes cannot satisfy
both. Keep this concrete reference-accuracy blocker visible. Do not suppress
failures, enlarge tolerances or promote rejected CUDA arithmetic experiments.

The user identified additional uncommitted stable periodic-distance work from
`/home/lu26029/.codex/worktrees/stable-periodic-distance/warpSPHCore` for integration.
Integrate it before final merge qualification. Its source was inspected and frozen read-only; it remains
unmodified and unmerged. The native branch already has an earlier distance
repair, so reconcile rather than overwrite. The source branch explicitly leaves
native CUDA, evolving consumers and frontend copies unqualified.

**NEXT:** M1 — combine that geometry repair with the current repositories, retain
separate AD/geometry attribution, qualify search preparation/cutoff membership,
periodic direct/prepared geometry, seam/AD/rebuild/checkpoint/short trajectories,
and recheck the three CUDA products. Keep complete-run launch freedom, source
import freedom and real installed-without-Warp execution separate. No final merge
or performance branch until the combined checkpoint passes its stated gates.
Permeability coupling, ACSPH/dynGPUSPH wrappers, meshless/solve AD remain deferred.

Evidence receipt: `frontend-compsph-ad-stabilization-20261109-r1`.


## Native FP32 source screen — 2026-11-09

User requested a quick source-wide pass for similar FP32 problems. Screened 488
Core/frontend/boundaries native files plus generated-arithmetic support. A
production 2D renormalization inverse loses determinant bits at ordinary unit
scale for anisotropic retained directions. Core `e52b1b7` repairs that subtraction
using two FP32 FMAs, preserving rank/neighbor/cutoff/eigenvalue/FP64 contracts.
The old library fails the new inverse regression; repaired CPU 3 pass/1 skip and
CUDA 4 pass include positive/indefinite matrices, VJP/JVP and changed-matrix 2D
graph replay. Sampled inverse error falls from 7.4e-4 to below 1e-7 without FP64
execution or tolerance changes. Conditioned-system residuals still have their
FP32 storage/error limits.

[Screen report](docs/native_fp32_stability_screen_2026_11_09.md) records confirmed
shared quotient-AD and acoustic-Riemann intermediate-range failures, unscaled
general symmetric spectrum risks, and lower-priority unused/legacy helpers.
These are bounded reproductions, not new complete simulation failures. Do not
rewrite literal-reference traces or all reductions globally. Existing three
CUDA FP32 CompSPH discrepancies remain open. Modern boundary protected arithmetic
was reviewed separately from deferred legacy monomial/table channels.

**NEXT remains M1:** integrate periodic geometry and current repositories, include
this determinant repair, qualify combined periodic/rebuild/trajectory/AD behavior
and the separate launch/import/installed-no-Warp gates before final merge.
The screen is complete; its confirmed quotient/Riemann/spectrum follow-up queue
remains explicit. No merge, performance run or simulation was performed.
Evidence: `frontend-native-fp32-screen-20261109-r1`; finalizer runs once.


### M1 CPU qualification — 2026-11-09

Reconciled stable-periodic-distance in paired `codex/native-periodic-integration`
branches, preserving native backend/import selection and the original source
worktree. First installed build exposed the CRK AD caller of a removed helper;
it now uses both original coordinates. Source operator checks then exposed 24
wrapped-bound derivative failures: Warp remainder omits period derivatives.
Explicit fixed-image Warp pullbacks restore bounds products while skipping
unused local bounds. CPU operator/grid/periodic AD checks now pass both precisions;
new source-import guards pass 26 frontend geometry checks, and complete source
launch rejection passes four representative runs per precision. Installed native
CPU without Warp passes 49 complete-run checks/2 skips per precision, plus Scene
checks, normal resolver and pip check. Seven standalone CPU checks pass; native
cutoff/grid-layout and coverage renewal checks pass. CUDA builds/checks continue.
Existing native runtime files in the installed build match the final sources;
the later Warp-only custom pullback is qualified separately on the Warp runtime.
NEXT: finish CUDA/direct-prepared geometry and all three distinct runtime gates,
retain a bounded M1 checkpoint, then repair the confirmed FP32 range issues.

Core M1 CPU checkpoint `e16abb4`; [integration report](docs/native_periodic_integration_2026_11_09.md) records 645/669 owner passes and final-wheel CPU gates. CUDA qualification remains in progress.

Immutable CPU receipt `frontend-native-periodic-integration-cpu-20261109-r1` finalized and SHA-verified; never rerun its finalizer. Final wheels pass the real no-Warp CPU matrix (49 pass/2 skip per precision). CUDA remains pending.


### M1 combined geometry/runtime closeout — 2026-11-09

Distance integration is qualified on both devices/precisions. CUDA Warp geometry,
search and repaired fixed-image bound products pass 49 checks per precision;
standalone native passes ten checks and expanded direct/prepared non-unit-span
geometry passes separately. Complete launch rejection passes four runs per
precision; source import rejection passes 26. Cold and final installed-no-Warp
CUDA matrices pass 49/50 checks in FP32/FP64, retaining the existing FP32 skip
and strict standard-checkpoint xfail; both Scene precisions pass. CPU results
and final-wheel provenance remain in the separate finalized CPU receipt.

The combined CUDA owner matrix has 650 pass/26 skip/three exact inherited
CompSPH failures in FP32, 677 pass/two skip in FP64. A broader follow-up also
reproduces four CPU FP32 Inutsuka reference-position VJP discrepancies with
identical errors in pre-distance, distance and range-candidate libraries.
Those remain failed; neither baseline reproduction nor closer FP64 agreement
waives the strict reference gate. No main merge or performance branch.

**NEXT: M3**, the bounded quotient/acoustic/native-spectrum range repairs.
Candidate sources and fresh CPU/GPU builds are isolated under
`/tmp/native-fp32-range-stage-r1` and `/tmp/native-fp32-range-cache-{cpu,gpu}-r1`.
Core scalar/direct and ordinary derivative checks pass both devices; frontend
CPU controls distinguish the inherited four failures, and GPU build/consumer
checks continue. The separate Torch spectral AD fallback has its own range
limits; do not claim extreme-scale AD from a native primal repair.

Immutable CUDA receipt finalized and SHA-verified (772 files); never rerun `/tmp/finalize-native-periodic-cuda-r1.py`.


### M3 finite-range closeout — 2026-11-09

Shared quotient AD, acoustic impedance weighting and native large-matrix spectral
scaling are repaired. Fresh complete CPU/CUDA libraries pass maintained scalar
and public 2D/3D inverse/graph checks; ordinary quotient/acoustic profiles remain
bitwise unchanged in both precisions. GPU frontend owners:99 passes each precision.
CPU owners retain four exact inherited Inutsuka failures (77/81 passes FP32/64,
18 skips each). CompSPH profiles:CPU 180 passes each precision; CUDA 177 passes with
three exact inherited FP32 failures,180 passes FP64. Real installed no-Warp wheels
pass CPU 49/two skips each precision, CUDA 49/one skip/strict inherited checkpoint
xfail FP32 and 50/one skip FP64. Source launch/import gates remain separately
qualified at M1; Python routing/runtime files are unchanged by M3.

Read [the range report](docs/native_fp32_range_repairs_2026_11_09.md) for the rare
local double JVP intermediate, retained tensor precision, native-primal versus
Torch-AD spectrum scope, manual quotient limits and exact failure controls.
Native pinv dispatch dependency is separately committed as Core `2268211` after
three passes per device/precision; its original source patch was preserved.

**NEXT: resolve the strict reference-accuracy merge blocker.** A raw CompSPH
component has disjoint Warp/independent FP64 intervals at the required tolerance;
a native-only result cannot satisfy both. Four CPU Inutsuka reference VJPs also
reproduce identically before distance and range changes. No failure was waived or tolerance increased; no main merge or performance
branch was performed.
Do not repeat already completed matrices without a relevant code/reference change.
ACSPH/dynGPUSPH, permeability coupling and meshless/solve AD remain deferred.

Evidence receipt: `frontend-native-fp32-ranges-20261109-r1`; finalize once and
never rerun the finalizer after success. Earlier periodic CPU/CUDA receipts and
`frontend-native-pinv-selection-20261109-r1` are finalized and immutable.

User steering, 9 November: M4 CompSPH first. Godunov/Inutsuka AD issues join meshless work after merging and are not a prerequisite to M4. Preserve their known failures and already qualified primal routes. Do not send cross-session progress messages.


### M4 implementation progress — 9 November

Pair/output decomposition locates the three CUDA FP32 errors inside smooth
inverse-radius force differentials, before neighbor reduction. A bounded
Wendland2/Monaghan–Gingold1983 and DeltaSPH-viscosity differential now recomputes
local values/Jacobians/cotangents in double while returning original FP32 primal
values and FP32 tensors. The original epsilon Hessian, fixed periodic image and
singular/cutoff/switch replay remain explicit. This is local AD working precision,
not an FP64 simulation default or a tolerance change. Both native and Warp are
repaired; independent Warp checks are added because reference agreement alone
hid the error.

The first CUDA candidate passes all 180 force/heating formulation checks. The
guarded candidate passes the complete CPU owner selection: 537 pass/33 skip FP32,
561 pass/9 skip FP64. Eighty-four CUDA backend/case controls with six reverse
seeds preserve pre-repair finite values and exact NaN/Inf categories. Final
maintained-source refactor, CUDA broad checks, fresh full extension builds and
installed-no-Warp changed-owner qualification continue. No final merge yet.
Scratch evidence uses `/tmp/compsph-m4-*`; final archival receipt pending.

M4 maintained source owner result: CPU FP32/FP64 546/567 passes (33/12
skips), CUDA FP32/FP64 553/574 passes (26/5 skips); zero failures in 579
cases per device/precision. The three inherited CompSPH CUDA FP32 failures
are repaired without tolerance changes. Independent Warp regressions reproduce
two old reference failures; the old CRK Warp result already lay within the
independent tolerance, while the native result missed it. The guarded candidate
also preserves 84 backend/case controls across six cotangent selections. Full
fresh CPU extension and normal installed-no-Warp changed-owner checks pass 14
checks per precision. Full CUDA build, runtime/import/launch closeout and final
receipt remain pending.

M4 guard refinement: a frozen 3D pair has FP32 q=1.00000008e−7 but wider
q=9.99999993e−8. The initial guard admitted a native wider Hessian on the
other side of the declared near-origin branch, changing position cotangents
by 1.39e6; frozen native/Warp baselines agree. Preserve that literal threshold
with an eight-machine-epsilon margin at both the absolute norm floor and
normalized origin threshold, as already done at the support cutoff. A new
independent FP32 declared-Hessian regression passes the original library and
fails the initial candidate. Initial complete fresh CPU/CUDA libraries are
frozen under `/tmp/compsph-m4-before-origin-margin-r5`; rebuild only dependent
units in those newly created caches, then qualify the final guarded sources
and installed wheels. The original three smooth CompSPH failures remain repaired.

### M4 final qualification — 9 November

The origin-threshold margin is qualified. The full 592-case owner suite passes
CPU 547/567 and CUDA 566/586 in FP32/64 with no failures and explicit skips.
Final full native builds reject Warp imports; wheel/source/native-input hashes
match. Separate source launch and import gates pass; installed without Warp
passes CPU 49/two skips per precision, CUDA 49/one skip/one unchanged strict
checkpoint xfail FP32 and 50/one skip FP64. Installed owner AD/graph checks pass
CPU 15/14 and CUDA 34/33 with their explicit skips. Original three CompSPH
failures are repaired; no tolerance or new xfail was introduced. Defined sparse
outputs and all gradients retain frozen singular/threshold classifications;
2,160 ordinary primal tensors are bitwise unchanged.

Current main integration is fast-forward-ready. The frontend's only divergent
main commit contained nine older metadata snapshots, reconciled with the newer
port snapshots in b6b274f0; all 283 old evidence run IDs are retained within 638.
No implementation changes came from that reconciliation and unrelated working
edits remain byte-identical. Next: local main integration, immutable receipt
finalization and documentation closeout. Godunov/Inutsuka AD stays deferred
with meshless work after merging; do not inform other sessions.

### M4 merged closeout — 9 November

Qualified frontend source `0b71c03b`, Core `c2b8aaf` and boundaries `5ac7bf1`
are integrated into their local main branches. Frontend metadata reconciliation
keeps the newer qualification snapshots and every old evidence run ID. All
unrelated contents and staging were checked before/after fast-forwarding; the
original periodic-distance worktree's 22 entry hashes are unchanged. No remote
push or performance branch. The existing native isolation worktrees remain.

Immutable receipt `frontend-compsph-pullback-repair-20261109-r2` is finalized:
3,802 files/2,263,181,981 bytes, manifest SHA-verified. Never rerun its finalizer.
The r1 directory is an unsealed failed administrative copy; its missing host
build-tool metadata failure is preserved in r2, alongside failed numerical
and guard controls. Final source/library/wheel consistency checks pass.
Launch freedom, source import freedom and installed execution without Warp
remain distinct receipts, including the unchanged strict checkpoint xfail.

The selected pre-merge CompSPH stabilization/integration work is complete.
Godunov/Inutsuka AD and later meshless work remain explicitly deferred; the four
known CPU FP32 failures were not hidden, waived or converted to xfails. Keep
ACSPH/dynGPUSPH wrappers, permeability coupling and meshless/solve-level adjoints
deferred. Performance work should start from the merged checkpoint in a later
isolated branch, preserving the user's Focus line and GPU coordination.
