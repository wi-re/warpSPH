# Native frontend port: fresh-session handoff

Updated 8 November 2026. Start here, then consult the detailed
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
| Surface mask dilation | **NEXT** | Close repeated linear mask sums, frozen admission and singular zero-adjoint replay, then cone/Maronne counts. Wadsley diagnostics retain inherited primal-only scope. |

**Foundations 13/13; zero native core partial rows; 22 grouped frontend rows still have incomplete native AD (22 missing, zero partial).** Native Liu/MDBC reverse matches the inherited first-order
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
| Frontend implementation | `/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH` | `codex/native-frontend-operators`, `49d1e6f` (periodic correction; Barecasco7a4aab1); subsequent tracker commit in `git log -2` |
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

## Active operator checkpoint — Barecasco normal and periodic correction complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through nearest-surface inheritance | Complete | Earlier operator-specific evidence retained. |
| Two-pass Barecasco normal / count | Complete | Implementation7a4aab1. FP64 CPU155+6 CUDA skips/GPU161; FP32 routine CPU91+10 skips/GPU94+7 skips. Nine native reverse/forward gradchecks plus two repaired Warp reverse gradchecks/device; six captures. |
| Reference identity-self repair | Complete | Finite identity self-direction adjoints are exactly zero in Warp/native. Original Warp3D reverse failed its own gradcheck; repaired result agrees with JVP/finite differences.96 frozen original primal comparisons are bitwise. |
| Shared periodic branch correction | Complete | Frontend49d1e6f / coreff72d93. Skip absent zero-winding bounds dependencies in22 frontend and five core headers.85 focused frontend and nine core checks pass on each device/precision; true multiple-wrap controls retained. |
| Accepted Barecasco consumer | Complete | Three accepted Sun-delta dam-break steps on both devices/precisions observe normal/count dispatch at every RHS evaluation. Tiny A/B fixtures omit video; no simulation AD claim. |
| Surface mask dilation | **NEXT** | Close the linear repeated neighbor-mask sum, frozen kernel/CRK gate, mask transpose/JVP and singular zero-adjoint replay; then cone/Maronne counts. |

Barecasco evidence: `native-frontend-barecasco-normal-ad-20261107-r1`.
Selection **101 routine /161 owner /173 exhaustive collected only**; final unique
unions exactly match their manifests. GPU64 uses159 passing owner cases plus two
distinct repaired-Warp checks, with the original failing receipt retained. Warp
CUDA atomic repeatability uses the existing5e-10 FP64 parity budget; numerical
Jacobian criteria and global tolerances are unchanged.

Barecasco preserves per-cell first-pass reduction, all15 kernel laws, six support
policies, corrected/uncorrected and renormalized/raw products, inclusive kernel
gates, clamped acos and PartialSymmetric maximum support. Reverse replays both
unused corrected-gradient passes, so their NaNs can affect geometry/corrections.
Native classic forward differentiates selected directions/normalization and gives
the discrete count tangent zero. Native reverse is detached first order; general
higher/functional, shared chunk AD/capture and simulation AD remain unclaimed.

Follow-up evidence: `native-periodic-branch-ad-20261108-r1`. An unwrapped minimum-
image branch reads no box bounds in Warp. Zero times a NaN cotangent or bound
direction must not manufacture that dependency. Directed failures were retained;
all28 frontend entrypoints and three shared core callers now pass bounded reverse,
classic-forward and multiple-wrap controls in FP32/FP64 on CPU/CUDA. Earlier owner
campaigns remain authoritative for unchanged operator arithmetic. Fresh isolated
r2 caches were created before the complete correction; no mapped library was
replaced. CPU tests use the CPU-only cache. Core layout checks and matrix checks pass.

**22 grouped frontend AD gaps remain:22 missing, zero partial; core zero partial.**
Continue dilation, cone/Maronne, shifting, pressure, incompressible moments,
projection and artificial compressibility in that dependency order.
