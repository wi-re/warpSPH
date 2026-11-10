# Native meshless and solve AD — fresh-session handoff

## Local-main integration — 10 November 2026

User authorized local merges. Core2054c77 is integrated into main, with plan
closeout02dfc282; frontend mergebfd56a39 combines ACSPH maina271a5bf and AD1f97bd4e.
This entry supersedes historical no-merge/no-authorization and worktree-only
status below. Current continuation roots: /home/lu26029/dev/warpSPH and
/home/lu26029/dev/warpSPHCore. No push. Focus and all independent ACSPH source
changes are preserved; boundaries/research/Quartz and old sealed archives unchanged.
CPU/CUDA FP32/FP64 intended-owner checks (fresh CPU/Core CUDA; pinned previously
qualified frontend CUDA binary with merged-main Python): 514pass/11skip;
see [merge closeout](docs/native_ad_local_merge_2026_11_10.md) for exact selections,
setup/unsupported-backend attempts and source/library provenance. No broader
AD scope or resolution/chaotic-gradient/physical-design qualification is inferred.
No neural training started. Earlier qualified results and blockers remain below.


Index: [PLANS.md](PLANS.md). [Plan](NATIVE_MESHLESS_SOLVE_AD_PLAN.md).
[Qualification, derivative semantics and overhead](docs/native_meshless_solve_ad_2026_11_09.md).

## Latest increment — 10 November 2026

[Timing audit and IISPH launch reduction](docs/native_ad_timing_audit_2026_11_10.md)
supersedes the interpretation of the earlier overhead table. Earlier correctness
qualification remains valid; its sealed receipt is unchanged. Source profiles
confirm that thousands of kernels belonged to the new opt-in eager GMRES solve.

Frontend 438dcbf5 caches fixed primal fields (default GMRES unchanged) and adds
explicit `linearSolver='dense'` for tiny systems, reusing LU for tangent/true
transpose adjoints with independent residual checks. AD residuals retain every
continuous dependency. Seven cases pass all source launch/import and fresh real
installed-no-Warp gates on CPU/CUDA FP32/FP64. Sampled default primals and both
products are bitwise before/after. New CUDA counts primal/VJP/JVP:
original 787/1689/1680; cached GMRES 711/1617/1613; explicit LU 121/414/260.
Dense storage is quadratic; large-system iterative fusion remains open.

Matched CPU-generated input hashes, warmup/sampling and separate profiles expose
real meshless tape and Inutsuka wide/certification costs. GPU peers remain active,
so absolute wall-time ratios and idle-device crossover are not qualified. No peers
were stopped or messaged. No simulation or production-solver behavior change.
Core source/libraries remain 0ad1b0b and the exact qualified binaries below.

Retained research source: independent native-backend Git 5afbfa6.
Separate evidence receipt: /home/lu26029/dev/warpSPHDevelopment/core/experiments/native-ad-timing-audit-20261110/r1.
Focused gate drivers/logs: /tmp/native-ad-iisph-gates-{cpu,cuda}-r2.* and
/tmp/native-ad-iisph-gates-installed-{cpu,cuda}-r1.*; each logs child outputs.
Fresh prefix: /tmp/native-ad-iisph-audit-installed-r1/environment.
Matched profiles: /tmp/native-ad-timing-audit-20261110-r1/ and
/tmp/native-ad-iisph-audit-{cpu,cuda}-{before-iisph,after,dense}-r1/.
Default product preservation: /tmp/native-ad-iisph-preparation-products-checked-r1.json.
All task workers are complete. No merge/push is authorized or performed.

## Current state — all requested phases qualified within explicit scope

This 9 November 2026 follow-up is separate from the completed N0–N3 native port.
This handoff supersedes all earlier working NEXT entries. No implementation or
qualification worker remains running. No merge or push was performed.

| Repository | Isolated worktree | Branch / baseline / latest code |
|---|---|---|
| Frontend | /home/lu26029/.codex/worktrees/native-meshless-solve-ad/warpSPH | codex/native-meshless-solve-ad / 23de8c7c / 438dcbf5 |
| Core | /home/lu26029/.codex/worktrees/native-meshless-solve-ad-core/warpSPHCore | codex/native-meshless-solve-ad / c2b8aaf / 0ad1b0b |

The 9 November receipt records frontend 682aba7e and Core 0ad1b0b.
The separately qualified 10 November IISPH increment is frontend 438dcbf5; its
own timing-audit receipt records the later documentation closeout HEAD. Boundaries remains 5ac7bf1; no worktree/change was necessary.
Integrators remains 33df9b9418fdf2a9baf50ff4203d32f60bd971a1. Original frontend
changes and its unrelated unresolved conflict are untouched. The user's Focus
line is byte-identical to 23de8c7c. Use `git -c filter.nbstripout.clean=cat`
for frontend status/diff: the baseline notebook filter gives false dirty reports.

## Implemented and qualified

A1 repairs native and Warp local pullbacks and cotangent cancellation, frozen
scalar-parameter records, bounded HLLC floor products, conditioned kernel
partials and selected reconstruction contacts. Independent identical-rounded-input
equations diagnose the inherited errors; no tolerance widening or xfail was used.
Exact inherited CPU FP32 nodes in test_nativeInutsukaAD.py are
`test_volume_interface_reconstruction_and_riemann_products[True-False-1-1-1]`,
`[True-False-1-1-4]`, `[True-False-2-1-1]`, `[True-False-2-1-4]`.
Final complete owners pass CPU 590 FP32 / 605 FP64 (27/12 skips), CUDA 602/617
(15/0 skips); one redundant FP64 subprocess is deselected. Eight affected shared
HLLC CompSPH consumers pass per precision/device; unchanged owners reuse baseline
evidence. CUDA non-HLLC sampled Warp primals are bitwise, while HLLC retains small
rounding differences within original tolerances. There is no CUDA HLLC bitwise
claim. The checked summary retains exact changed counts and tolerance fractions.

A2 differentiates actual native MFM/MFV public rates, geometry, reconstruction,
limiter, flux and conserved time composition, including continuous x/h/volume,
material gamma and prescribed tensor timestep. Full-rank fixed-CSR closure-none
orders 1/2 with W2/W4/W6/cubic/quintic/B7 are qualified. Core passes 145/4 CUDA
skips on CPU, 149 on CUDA; frontend consumers pass 113/4 skips CPU, 117 CUDA
per configured precision. Prepared fixed-rank changed-input graphs and true
aliases pass. All 288 sampled native primal tensors are bitwise on each device.
The final CUDA fix explicitly constructs nested AD array elements: the NVCC
aggregate initializer otherwise attaches velocity/pressure-gradient constants
to position leaf zero. Six independent constant-field cases fail before repair.

A3 adds reusable Core ResidualActions, implicitSolve, fixedIterations and
independently validated tangent/transpose solves. Explicit Jacobians, directional
differences, controlled unrolling, alias/control lifetimes, root/adjoint tolerance
sensitivity, distinct nullspaces, compatibility and gauge checks pass. A real
opt-in frontend native IISPH Dirichlet residual covers coefficient/RHS/geometry/
pressure/history dependencies and three composed steps. An unconverged forward
or adjoint solve raises; an iteration cap is not accepted as convergence.
Core solve tests pass 9/1 CUDA skip CPU and 10 CUDA; frontend real-solve tests
pass three per configured precision/device.

A4 qualifies an isolated coupled spatial stand-in using actual DualTimeProblem,
bdfSource and positionCoordinates, including BDF histories, incremental-position
precision, pressure gauge and compatibility multiplier. Both products pass
CPU/CUDA FP32/64. [Concrete ACSPH integration path](docs/native_acsph_ad_integration_path_2026_11_09.md)
identifies every physical residual block, history alias, wall/contact/surface
control and convergence requirement. Production ACSPH and its epsilonV stop
behavior are unchanged; this is not a full native spatial-wrapper port.

Unsupported cases are explicit: projected/deficient/chunked/distributed meshless
AD, automatic timestep selection, unqualified kernels, higher derivatives,
whole-implicit-solve capture and moving nullspace/rank contracts. Selected discrete
membership/limiter/fallback/floor/retry decisions are frozen; continuous geometry
is attached. Closed pressure systems require validated nullspaces/compatibility,
not a presumed constant gauge. Future extensions start by reading these limits;
no previously required supported-scope implementation remains pending.

## Reproduction and exact evidence

Python: /home/lu26029/miniconda3/envs/warp/bin/python. CPU hides CUDA and sets
OMP/OPENBLAS/MKL threads to 1. GPU workers acquire
/tmp/warpsph-gpu-coordination/gpu.lock and record occupancy before GPU use;
peer processes were never stopped or messaged. This work used operator/temporal
fixtures, not simulation campaigns. Sealed archives/finalizers are untouched.

The source driver /tmp/native-ad-entry.py selects paired source roots and logs
loaded library hashes. Use NATIVE_AD_CORE_CACHE / NATIVE_AD_FRONT_CACHE and
WARPSPHCORE_NATIVE_BUILD=cpu or gpu; set WARPSPH_TEST_DEVICE explicitly.
Complete final libraries:

| Device | Core cache | Frontend cache |
|---|---|---|
| CPU | /tmp/native-ad-a2-full-cache-cpu-r5 | /tmp/native-ad-a1-final-full-cache-cpu-r2 |
| CUDA | /tmp/native-ad-a2-full-cache-gpu-r4 | /tmp/native-ad-a1-a2-full-cache-gpu-r1 |

Each contains warpsph_{native,frontend}_stable_{cpu,gpu}/same-name.so.
Core CPU SHA256 a58055c2ed9e0b3b12d3bd62cd925f6029c5e113729e97dc38224205cb546979;
frontend CPU 0a12e9bd1d7d74799e5dd79b2fcfa3f27b2aff8bd6b50bedac61e6c249faae62.
Core CUDA f2a8acbbfc32ade08941b5cb9834f421cf2723337b8624e58c211c9eb6a9edce;
frontend CUDA aafec49744aca084951f0b15a7199267ffaa1e3cf5e89fda882fb8062ebdbb50.
Core fresh full CUDA build took 786 s, frontend 2557 s. All 234 frontend native
inputs and 59 transitive Core dependencies are identical to their frozen build;
the current Core has 235 inputs. Source manifests disambiguate older runner
filenames that were overwritten outside sealed receipts.

Key /tmp logs (copies retained externally):

- Final A1: native-ad-warp-update-cpu-{float32,float64}-r3.{log,xml};
  native-ad-final-warp-owners-gpu-{float32,float64}-r1.{log,xml}.
- CUDA Warp primal: native-ad-final-warp-primal-summary-checked-r1.json;
  native-ad-final-warp-primal-{godunov,inutsuka}-{float32,float64}-r1.pt.
- Core expanded: native-ad-final-source-expanded-core-cpu-r2.{log,xml};
  native-ad-final-gpu-current-expanded-core-r2.log (XML suffix is -r1).
- Final frontend meshless: native-ad-a2-expanded-frontend-cpu-*-r2.{log,xml};
  native-ad-expanded-gpu-frontend-*-r4.{log,xml}.
- CUDA MFM bitwise: native-ad-final-gpu-mfm-primal-{before,after}-r2.pt.
- Before-fix CUDA constants: native-ad-final-gpu-constant-before-r2.log
  (XML suffix -r1; six failures); native-ad-a2-number-array-init.* is the
  independent NVCC initializer probe, not a production library.
- Distinct source import/launch gates: native-ad-final-source-*-cpu-*-r1.*;
  native-ad-final-gpu-{imports,launches}-*-r2.*. Core expanded import and
  matching-precision launch gates are separate; see qualification report.
- Final normal installed gates: native-ad-current-installed-{cpu,gpu}-*-r1.*
  and native-ad-current-installed-{cpu,gpu}-provenance-r1.log.
- Overhead: native-ad-final-a2-overhead-cpu32-r1.json;
  native-ad-a1-timing-final-cpu32-*-r1.json; native-ad-a3-timing-cpu-*-r1.json;
  native-ad-final-gpu-overhead-*-r2.json.

Real offline normal install: /tmp/native-ad-final-installed-r2/environment,
Python -I, no Warp distribution, pip check and package-origin assertions.
Each precision passes 31/2 CUDA skips CPU, 33 CUDA. Fresh CPU JIT was performed
from the earlier installed-r1 source, whose 469 native inputs are byte-identical.
Final installed execution reuses only verified binaries. CUDA installed execution
is not represented as installed-source CUDA JIT. CPU installed-source SHA256:
Core b2768f4ab967953263fd28f4fc99e7db9701a4ecfaf7ea229b5ea32391fce51a;
frontend 70fef7a7790e0e50596e759ea8ab27a29413fcf8a3c0f21017ae305809ae6903.

## Retention and next-session action

Final SHA256-verified receipt:
/home/lu26029/dev/warpSPHDevelopment/core/experiments/frontend-native-meshless-solve-ad-20261109/qualification-r1.
It retains raw successes and failures, diagnostic scripts/rounded inputs, exact
qualified libraries, normal wheels, source/build provenance, maintained source
archives and final Git refs. Its scope manifest identifies final qualified logs;
other scratch probes do not acquire a qualification claim by being retained.
Earlier a1-cpu-r1, a1-cpu-r2, a2-cpu-r1 and a3-cpu-r1 receipts are immutable.

No merge/push is authorized. A new session should read the qualification report
and this handoff, verify refs/receipt, and implement only a newly requested
extension. Bounded runtime/memory measurements are in the report; GPU reverse
AD remains expensive and no broad optimization campaign was started.
