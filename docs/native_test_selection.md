# Native frontend: focused test selection

8 November 2026. Run in the existing frontend operator worktree. This is the
maintained checkpoint workflow, not a change to repository-wide pytest defaults.
No tests or tolerances were removed. Completed evidence remains authoritative
when an owner and its relevant dependencies are unchanged.

## Commands and collected counts

Use `R=/tmp/warpsph-sum-python-r2.sh` (or a fresh-cache successor when rebuilding).
The wrapper is a local runtime convenience, not a dependency of the selector.
Ordinary pytest and any correctly configured supported runtime also work.

```sh
export WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64
R=/tmp/warpsph-sum-python-r2.sh
bash "$R" scripts/testing/native_checks.py --owner sum --tier routine -q
bash "$R" scripts/testing/native_checks.py --owner sum --tier owner -q
# Only when explicitly qualifying the full kernel/support/dimension cross-product:
bash "$R" scripts/testing/native_checks.py --owner sum --tier exhaustive -q
# Inspect without executing; optionally preserve exact IDs outside the checkout:
bash "$R" scripts/testing/native_checks.py --owner sum --tier owner --collect-only -q --manifest /tmp/sum-owner.txt
```

| Selection (one device / precision process) | Routine | Owner closeout | Exhaustive, opt-in |
| --- | ---: | ---: | ---: |
| Sum owner + reference parity + accepted color-field integration | 53 | 472 | 1,333 |
| Core polynomial assembly + its legacy owner tests | 39 | 91 | 179 |
| Liu assembly + directly affected boundary/solve/grid checks | 43 | 80 | 116 |
| MDBC contact + directly affected boundary/impulse checks | 41 | 78 | 78 |
| Reconstruction correction moment + gradient composition | 26 | 59 | 65 |
| Mean pair limiter + public composition + affected dissipation primals | 31 | 120 | 176 |
| Godunov force/work + reconstruction/star helpers + affected primals/stages | 63 | 265 | 337 |
| Shock signal speed + Cullen composition/stages + affected primals | 36 | 87 | 93 |
| Read–Hayfield maximum + related primals / accepted stages | 40 | 81 | 81 |
| Read–Hayfield entropy + full switch AD / related primals and stages | 53 | 134 | 134 |
| Delta density/scalar diffusion + composition / accepted stages | 55 | 207 | 207 |
| Delta viscosity + public feedback / accepted stages | 77 | 178 | 208 |
| Thermal conductivity + energy feedback / accepted stages and shared primals | 115 | 321 | 361 |
| Artificial-viscosity acceleration + reconstruction / accepted stages | 89 | 371 | 416 |
| Conjugate heating + reconstruction / accepted stages and energy oracle | 92 | 374 | 419 |
| Barecasco normal/count + projection / accepted stages | 101 | 161 | 173 |
| Shared periodic branch regressions (28 frontend callers) | 85 | 85 | 85 |
| Shared maximum support (15 frontend callers and Sum/dilation controls) | 100 | 100 | 100 |
| Cone/raw Maronne counts | 149 | 193 | 193 |
| Sum unused-volume replay + affected existing contracts | 24 | 30 | 30 |
| Surface dilation + shared execution / accepted expanded-mask stages | 99 | 117 | 123 |

Counts include collected CUDA-only cases (CPU runs skip them) and precision
requirements. These are collected counts, not inferred pass counts. Collection
was FP64 CPU; GPU routine collected the same 53 and **53 passed, zero skips,
21.695 seconds**. That single representative numerical validation qualifies the
selection change; no owner or exhaustive numerical rerun was performed.

Core command, from `/tmp/warpsph-native-frontend-core`:

```sh
F=/home/lu26029/.codex/worktrees/native-frontend-operators/warpSPH
bash "$R" "$F/scripts/testing/native_checks.py" --layer core --owner polyfit --tier routine --suite torch --device cpu -q
# --tier owner or --tier exhaustive; --collect-only to inspect either.
```

Other core owners: density, interpolate, gradient, divergence, curl, laplacian,
covariance, density_block, crk_volume, crk_moments, crk_density. The seven
classical SPH owners include their explicit-product contracts; density pipeline
and polynomial tests include their owning compositions. Liu and MDBC now have
maintained selections and directly affected public compositions. Add directly affected
integration nodes to their owner map as dependencies are changed. Do not append
all previous owners simply because they were completed earlier.

## Selection semantics and escalation

Every function in the affected owner files remains represented, including
actual finite-difference gradchecks, scalar-loss and weighted cotangent checks,
JVP products, topology/metadata guards, determinism, sparse/strided/empty and
boundary tests, and GPU capture/replay. Routine uses a baseline and independent
axis variations (first/last, plus middle kernel/dtype); owner closeout uses a
deterministic covering selection of every level and every valid pair of levels.
Small Liu/MDBC boundary regressions found during qualification are retained in
full in routine runs (10 Liu cases, 9 MDBC cases), so axis covering cannot drop
the defect reproductions. The latest Liu FP32 routine passed CPU 41 + 2 CUDA
skips / GPU 43; MDBC FP32 routine passed CPU 39 + 2 CUDA skips / GPU 41.
The latter owner selection is larger than tens for sum because all kernel × singular separation
and kernel × dimension pairs still require checks. Full independent-axis
Cartesian interactions remain available under exhaustive. Exact node manifests
are deterministic in collection order and can be archived with results.

* An isolated adapter or module-kernel edit: run the affected routine owner on
  the development device/precision. Close the operator with its owner selection
  on CPU/CUDA in FP64 (actual gradchecks), plus focused FP32 owner checks for
  arithmetic-sensitive paths. Only changed numerical results earn new badges.
* Shared radial kernels, CRK correction, traversal, topology/transpose, AD
  primitives or public dispatch: include the directly dependent owner selections
  and their relevant capture/determinism/boundary checks. Run opt-in exhaustive
  sweeps for changed shared math/branch semantics or a release qualification.
  Select supported devices/precisions explicitly, in separate processes.
* Build/loader/ABI changes: add packaging/build smoke checks. Solve/controller
  changes: add full-rank/singular solve and affected accepted-step integration.
* Documentation or capability-matrix-only edits: generator `--check`, nine
  standard-library matrix unit tests and `git diff --check`; no numerical rerun.

For narrower iteration, normal pytest node IDs remain available. A collected
covering selection is not a universal mathematical coverage guarantee: add a
specific regression for a discovered coupled branch instead of relaxing a
comparison. Missing or changed contract files fail selection rather than
silently claiming coverage.

## Archived audit (no large suite executed)

`/tmp/run_covariance_explicit_final_r6.py` explicitly selected 29 regression
paths. `/tmp/run_polyfit_final_r1.py` imported that list and appended CRK moments,
CRK density, polynomial owners and an owned-row integration. The archived CPU
JUnit contains **13,107 collected / 12,597 passed / 510 skipped**; GPU contains
**13,195 collected / 12,686 passed / 509 skipped**. Together 25,283 passes checked
many unchanged owners. Largest CPU repetitions: corrected_remaining 3,348,
corrected_primal 1,908, laplacian_explicit 1,616, field_linearization 1,205.
The broad audit was campaign scope, not a pytest default.

`/tmp/run_sum_cpu_final_r2.py` already omitted the broad core regression but
repeated twelve frontend integration files in both precisions. Its reference
suite includes kernel × 3 dimensions × CRK flag × 8 separations, and kernel ×
dimension × rank, along with a separate all-kernel gradcheck. Native owner
checks separately span support × dimension × rank and dtype × packed shape.
The new sum map includes only its owner, reference contracts and accepted sum
simulation: core covariance/CRK/etc. retain their prior qualification when
unchanged. Shared changes trigger the dependency rule above.

Evidence: `native-frontend-test-selection-20261107-r1` under the external core
experiments root, containing the raw validation, node manifests, audit summaries,
source pins/hashes and selector snapshot. Earlier archives were read, preserved
and not rewritten. The core source checkpoint remains 1ee8d54.

Mean-limiter owner (`--owner reconstruction_phi`) qualifies native first-order
extensions; the public Warp diagnostic is unwrapped, and only a separate tape
around its actual pair kernel is a reverse control. Final FP64 CPU 117 + 3 CUDA
skips / GPU 120, FP32 routine CPU 26 + 5 skips / GPU 28 + 3 FP64-only skips.
Its 176-case exhaustive campaign was collected, not executed; the initial
isolated 120-case diagnostic smoke was retained. Evidence
`native-frontend-reconstruction-phi-ad-20261107-r1` includes all runs and pins.

Godunov (`--owner godunov`) qualifies the existing public force/work consumer,
not standalone fictitious reconstruction/Riemann APIs. The larger owner cover
includes all kernel × contact and solver × wave-branch pairs, explicit singular
categories, six true gradchecks, six CSR/grid captures and directly affected
legacy primals/stages. Smooth checks retain strict tolerances. Routine retains
named regressions for near-origin spline work coupling, zero outside-support
derivatives and inherited singular categories. FP64 owner CPU 259 + 6 CUDA skips /
GPU 265; FP32 routine CPU 57 + 6 skips / GPU 60 + 3 FP64-only skips. Evidence
`native-frontend-gsph-ad-20261107-r1`; 337-case exhaustive campaign collected only.

Signal speed (`--owner vsig`) has final FP64 CPU 81 + 6 CUDA skips / GPU 87,
FP32 routine CPU 30 + 6 skips / GPU 33 + 3 FP64-only skips. It retains a named
routine regression for eligible losing-NaN zero-adjoint replay and rejected
infinite geometry, explicitly separating native JVP selected-value calculus.
The 1D FP32 alias case also checks both backends against an independent 90-digit
VJP and component-wise gamma(32) positive path bounds; smooth tolerances stay
unchanged. Six captures and public Cullen AD/stage composition qualify. Fifteen
related grid/capture checks pass separately; fixed grid construction is frozen
before capture, with an unrelated retained-graph Torch failure probe archived.
Evidence `native-frontend-vsig-ad-20261107-r1`; exhaustive 93 collected only.

Read–Hayfield maximum (`--owner rhvmax`) is complete as an operator; the
shared source row is now complete after the entropy checkpoint below. FP64 CPU 75 + 6 CUDA
skips / GPU 81; FP32 routine CPU 34 + 6 skips / GPU 37 + 3 FP64-only skips.
Routine keeps all 12 first-found/fallback cases. Owner equals the collected
exhaustive set here because each test has at most two axes; no separate repeat
of that tier was performed. Shared-grid exposure adds one cell-group callback;
15 related captures/grid controls and the affected signal routine (CPU FP64 /
GPU FP32) pass. Evidence `native-frontend-rhvmax-ad-20261107-r1` retains the initial
alias-fixture failure and independent 90-digit cancellation controls.


Read–Hayfield entropy (`--owner rhentropy`) has final FP64 CPU 128 + 6 CUDA
skips / GPU 134; FP32 routine CPU 47 + 6 skips / GPU 50 + 3 FP64-only skips.
Routine retains all 16 early-continue/zero-factor controls. Owner covers all
current collected cases (at most two axes), with no separate exhaustive repeat.
Six actual gradchecks/device, individual forward directions and six captures
qualify the local trace-projected native JVP. Full Read target/relaxation/entropy
AD is a toy composition; accepted Read-Sod stages qualify primal integration.
The extracted reference-gradient helper retains 53 Godunov controls/device
(CPU skips six CUDA captures). Evidence `native-frontend-rhentropy-ad-20261107-r2`
retains rejected scalar-forward probes and initial setup/observer failures.
Use `/tmp/warpsph-rhentropy-python-r7.sh` for both CPU and CUDA: the accepted-stage
setup initializes CUDA support tables even for CPU simulations. No broad core or
previous owner campaigns were rerun.


Delta density (`--owner delta_density`) has final FP64 CPU 200 + 6 CUDA skips /
GPU 206; FP32 routine CPU 47 + 7 skips / GPU 50 + 4 FP64-only skips. Owner covers
all current cases (at most two independent axes); there was no separate
exhaustive repeat. Routine retains ten kernel-boundary category cases and two
closed-form small-distance Wendland primals. Eleven actual gradchecks/device,
six CSR/grid captures, corrected-gradient/scalar/scaled-density composition,
metadata/alias/determinism and accepted dam-break stages qualify. Explicit
Wendland first/second polynomials remove amplified FP32 radial-jet cancellation.
For conditioned 1D FP32 Wendland/Poly6 geometry, both backends and the independent
dense equation are checked against a 90-digit VJP with component-wise positive
arithmetic-path bounds; other components/fixtures retain ordinary tolerances.
The original library fails both small-distance primal regressions. Evidence
`native-frontend-delta-density-ad-20261107-r1` preserves failed checks and probes.
Use `/tmp/warpsph-deltadensity-python-r2.sh`; the 30 directly affected viscosity/
pressure primal checks per device are retained without broad owner reruns.


Delta viscosity (`--owner delta_viscosity`) has final FP64 CPU 171 + 6 CUDA
skips / GPU 177; FP32 routine CPU 68 + 8 skips / GPU 71 + 5 FP64-only skips.
Owner is a pairwise cover of the four physical/correction axes; exhaustive 207
was collected only. The 176-case main GPU run plus one final ignored-parameter
check exactly covers the owner manifest. Routine retains all 22 strict-clamp,
zero-factor and Morris controls plus ten kernel-boundary categories. Nine
actual gradchecks/device and six captures qualify ordinary reverse and native
selected-map JVP. Vector contraction before division and shared Morris scaling
preserve reference NaN/Inf categories; an overwritten singular ordinary term
can poison reverse while the selected Morris JVP is finite. Independent 90-digit
conditioned 1D geometry bounds extend the existing density oracle; other checks
retain ordinary tolerances. Fluid-only configured feedback is toy AD; accepted
dam-break stages are primal evidence. Density routines CPU51 +3 skips / FP32
GPU50 +4 skips and 18 pressure primals/device validate shared code without full
previous-owner reruns. Runtime `/tmp/warpsph-deltaviscosity-python-r2.sh`; evidence
`native-frontend-delta-viscosity-ad-20261107-r1` retains failures and exact coverage.


Conductivity (`--owner conductivity`) has final FP64 CPU 315 + 6 CUDA skips /
GPU 321; FP32 routine CPU 109 + 6 skips / GPU 112 + 3 FP64-only skips. CPU owner
numerics and accepted-stage checks run separately; their exact union equals the
321-case owner manifest. Nine actual gradchecks/device and six captures qualify.
Routine retains all 48 branch/zero-factor and ten kernel-boundary regressions;
361 exhaustive cases were collected only. Fifteen thermal laws, coefficient
policies, six Riemann solvers, optional/resident fields, pressure-gated query
energy, sparse/grid traversal and public energy feedback qualify. Finite positive
zero-jump star Jacobians cancel before thermal denominator scaling; other states
retain singular reverse replay. Ordinary tolerances remain unchanged.

Shared reconstructed Pi controls pass 35 primals/device. Delta density routine
CPU52+3 skips (FP64) and viscosity routine GPU72+5 FP64-only skips pass. Restoring
reference-mass metadata checks adds one maintained case to each delta owner;
the counts above are current, while previous archive results remain historical.
Use `/tmp/warpsph-conductivity-python-r4.sh` for both devices: accepted-stage
setup initializes existing CUDA LUTs even when the simulation device is CPU.
Evidence: `native-frontend-conductivity-ad-20261107-r2`.


Artificial-viscosity acceleration (`--owner dissipation_viscosity`) collects
89 routine /371 owner /416 exhaustive cases. The exhaustive suite was collected
only. FP64 owner coverage is CPU365+6 CUDA skips/GPU371; CPU runs also include ten
extra optional-field cases (375 actual passes+6 skips total). CUDA main and final
additional runs cover exactly the 371-case owner manifest. FP32 routine CPU81+8
skips/GPU84+5 FP64-only skips. Routine retains all24 Monaghan/zero-factor and five
kernel-boundary checks. Twelve actual gradchecks/device include three through
reconstructed thermodynamic states; six CSR/grid captures qualify. Fifteen Pi
laws, five velocity policies, seven limiters, Balsara factors, six Riemann solvers,
guarded/singular branches, public velocity feedback and accepted Sod stages
qualify. Shared scalar/vector contraction preserves reference reverse; inactive
Monaghan native JVP stays finite zero despite poisoned reverse.

Affected conductivity routine numerics pass FP64 CPU111+3 CUDA skips and FP32
GPU112+3 FP64 skips. Use `/tmp/warpsph-dissviscosity-python-r1.sh` for CPU/GPU
accepted-stage setup. Evidence:
`native-frontend-dissipation-viscosity-ad-20261107-r1`.


Conjugate heating (`--owner heating`) collects 92 routine /374 owner /419
exhaustive cases; exhaustive was collected only. FP64 CPU368+6 CUDA skips/GPU374;
FP32 routine CPU84+8 skips/GPU87+5 FP64-only skips. Exact unions of main, overflow
and accepted-stage runs equal the maintained manifests. Twelve actual gradchecks/
device include three reconstructed-state checks; six CSR/grid captures qualify.
Routine retains all24 Monaghan/zero-factor and five kernel-boundary regressions.
Fifteen laws, five velocity policies, seven limiters, Balsara factors and six
Riemann solvers qualify through the raw/reconstructed heating factors. Validated
energies have zero products even when NaN; an overflowing unused raw square
retains finite selected primal and velocity-only reverse/JVP. Public sound-speed/
energy feedback, three accepted Sod stages and the retained conjugate-energy
oracle pass. Twelve FP32 CUDA viscosity/conductivity AD alias checks pass in the
new shared library. Use `/tmp/warpsph-heating-python-r2.sh` for both devices.
Evidence: `native-frontend-heating-ad-20261107-r1`.


CompSPH force (`--owner comp_force`) collects83 routine /299 owner /315
exhaustive cases; exhaustive collected only. FP64 unique CPU293+6 CUDA skips/
GPU299; actual311 executions/device include12 repeats of strengthened singular
checks. FP32 routine unique CPU75+8 skips/GPU78+5 FP64 skips; actualCPU91
includes8 repeats. Exact unions are audited by archived `compforce-coverage.py`.
Twelve actual gradchecks/device, six retained/unretained captures, public feedback
and three accepted Sod stages pass. The inherited public API requires CSR.
Use `/tmp/warpsph-compforce-python-r1.sh`. Heavy GPU checks must run serially;
for FP32 run the routine with `-k 'not AdhesionKernel'`, then run the Adhesion
kernel test alone in a fresh process. Its conditioned support VJP evaluates an
independent90-digit arithmetic interval and a signed FP64 control. Mixed FP32/
FP64 Trace4096 allocations in a large process can exhaust CUDA memory. Failed
runs are retained, never counted as passes. Evidence:
`native-frontend-comp-force-ad-20261107-r1`. Standalone raw heating is NEXT.


CompSPH standalone heating (`--owner comp_heating`) collects84 routine /313
owner /341 exhaustive cases; exhaustive collected only. Final successful unions
match the manifests without repeats: FP64 CPU310+3 CUDA skips/GPU313; FP32
routine CPU77+7 skips/GPU79+5 FP64 skips. Twelve actual gradchecks/device include
Scatter aliases; three captures pass. Query-pressure reverse preserves the
reference contiguous lane slices, including empty lanes. Eight explicit CUDA
lane-policy and forward-snapshot checks pass. CPU retains one reference lane.
All supports, fifteen Pi laws, six Riemann solvers, unused/singular arithmetic,
public state/pressure feedback and owned-row primals qualify. Accepted-stage
coverage explicitly substitutes standalone Gather heating for the force
predictor in three Sod steps; the standard scheme invokes the combined
predictor. Four affected force AD samples/device pass. Exploratory prototype
runs and extra Riemann combinations remain archived separately, not included
in final counts. Use `/tmp/warpsph-compheat-python-r3.sh`. Heavy GPU numerical
checks remain serial. Evidence: `native-frontend-comp-heating-ad-20261107-r1`.
Direct compatible work is NEXT.


CompSPH direct work (`--owner comp_work`) collects84 routine /283 owner /286
exhaustive cases; exhaustive collected only. Successful unique unions are FP64
CPU277+6 CUDA skips/GPU283; FP32 routine CPU75+9 skips/GPU79+5 FP64 skips.
Twelve actual FP64 gradchecks/device, six reduced/overwrite captures, public
replay-rate feedback, three actual Sod steps and 1/2/4-owned-row two-step
trajectories pass. Two force/heating AD samples/device pass. The returned-rate
AD boundary excludes ancillary work-buffer writes, matching Warp/CRK.

GPU64 used a derived class-selected view of275 passing AD-file cases from a run
that then failed its simulation observer. The observer wrongly demanded dispatch
on zero-weight midpoint stages. The original failed JUnit and exact extraction
script/hash/provenance are retained; no execution is invented. Corrected
integration-only checks and added overwrite captures pass separately. GPU64
primary artifacts contain284 executions including the failed observer attempt;
the successful union has283 unique cases and no repeated successful cases.
CPU64 and both FP32 successful selections have no repeated cases. Earlier
prototypes remain separate raw evidence.

Use `/tmp/warpsph-compwork-python-r3.sh`. Serialize heavy GPU processes. Split
GPU owner AD tests from `-k 'accepted or shared_work'` and from the ancillary
overwrite capture checks. FP32 routine includes an inherited legacy control
with FP64 tensors: run with `-k 'not shared_work_retained'`, then execute that
single legacy case in a fresh process. Capture overwrite checks can also run in
a fresh process. Evidence: `native-frontend-comp-work-ad-20261107-r1`.
Production AD/graph/material routing and shared row-chunk AD/capture guards
remain unchanged. Inutsuka Gaussian density is NEXT.


Inutsuka Gaussian density (`--owner gaussian_density`) collects54 routine /126
owner /132 exhaustive cases. Exhaustive collected only. FP64 final CPU120+6
CUDA skips/GPU126; FP32 routine CPU46+8 skips/GPU49+5 FP64 skips. All final
selections exactly match the manifest with no repeats. Nine actual FP64
reverse/forward gradchecks/device, six CSR/grid captures, public width feedback,
reference Inutsuka-force reverse composition and three accepted Inutsuka Sod
steps pass. Two affected GSPH checks/device pass separately. Fixed/implicit grid
candidate policy matches Warp, including Gaussian-tail omissions.

Use `/tmp/warpsph-gaussdensity-python-r1.sh` with
`python scripts/testing/native_checks.py --owner gaussian_density --tier owner`
(add `--collect-only` for manifests/exhaustive). Serialize GPU processes. Evidence
`native-frontend-gaussian-density-ad-20261107-r2` retains earlier fixture failures
and probes; incomplete archive r1 remains unchanged after a packaging filename
error. The combined Inutsuka file row stays partial until force/work AD closes.


Inutsuka force/work (`--owner inutsuka`) collects58 routine /174 owner /321
exhaustive cases. Exhaustive collected only. FP64 CPU168+6 CUDA skips/GPU174;
FP32 routine CPU50+8 skips/GPU53+5 FP64 skips. Exact final manifests have no
repeats. Nine actual reverse/forward gradchecks/device, six CSR/grid captures,
public Gaussian/acceleration feedback and three accepted Inutsuka Sod steps pass.
Two Gaussian/GSPH dependency controls/device pass separately. The legacy mixed-CSR
derivative guard is now a positive public product test with fixed Warp ABI casts.

Use `/tmp/warpsph-inutsuka-python-r1.sh`; serialize GPU processes. CPU FP32
canonical 3D query-position reductions have an explicit local-pair contract and
gamma accumulation proof in `tests/_inutsuka_grid_reduction.py`. It applies only
to the conditioned unweighted query bar in the grid and ignored-kernel tests;
all isolated pair products must meet unchanged ordinary tolerances. The derived
budget must remain below5% of the affected aggregate. GPU32 and FP64 use the
ordinary full-output assertions. Failed probes and frozen matched-input FP64
diagnosis remain in `native-frontend-inutsuka-force-ad-20261107-r1`. General
higher/functional and shared chunk AD/capture remain unclaimed. PESPH is NEXT.


PESPH pressure sums (`--owner pesph_sums`) collect45 routine /165 owner /165
exhaustive-manifest cases. Owner and exhaustive manifests coincide for these
bounded axes; owner executed all165 and no separate exhaustive run occurred.
FP64 CPU159+6 CUDA skips/GPU165; FP32 routine CPU37+8 skips/GPU40+5 FP64 skips.
Nine actual FP64 gradchecks/device, six CSR/grid captures, both weight/pressure
closures, owned-row primal and three accepted pressure-entropy Sod steps pass.
The routine explicitly retains viscosity's near-origin support reverse and
adhesion's cutoff zero-adjoint checks without retaining all75 boundary pairs.

Use `/tmp/warpsph-pesphsums-python-r5-cpu.sh` for CPU AD with
`-k 'not accepted'`, then run `tests/test_nativePesphSumsSimulation.py` using
`/tmp/warpsph-pesphsums-python-r5.sh` for initialization LUTs. Use the GPU-enabled
wrapper for GPU owner/routine; serialize GPU processes. Each final union exactly
matches its manifest, with no repeated cases. CPU no-stage manifests are written
before pytest's `-k` filter, so use the JUnit IDs plus the stage-only receipt when
checking the executed union. Evidence: `native-frontend-pesph-sums-ad-20261107-r1`.
A private saved-quotient trace and reference normalization/accumulator ordering
preserve near-origin support bars; global tolerances are unchanged. Force/work
remains forward-only and is NEXT.


PESPH force/work (`--owner pesph_force`) collect54 routine /193 owner /193
exhaustive-manifest cases. These owner/exhaustive manifests coincide; owner ran
all193 without a separate exhaustive run. FP64 CPU187+6 CUDA skips/GPU193;
FP32 CPU46+8 skips/GPU49+5 FP64 skips. Nine actual gradchecks/device, six captures,
all75 boundary pairs, both pressure closures, conservation derivatives, exact
boosts, fixed-grid omissions, owned-row primal and three accepted entropy Sod
steps pass. Two directly affected pressure-sum controls/device pass separately.
Routine includes coincident quartic, near-origin viscosity and adhesion cutoff
regressions without the entire boundary Cartesian sweep.

Use `/tmp/warpsph-pesphforce-python-r3-cpu.sh` for CPU AD with
`-k 'not accepted'`, then use `/tmp/warpsph-pesphforce-python-r3.sh` for stage-only
CPU checks and all GPU checks. CPU manifests precede pytest's -k filter; use the
executed JUnit IDs plus stage receipts for exact unions. Final unions have no
repeats. All comparisons retain ordinary tolerances. Shared sum C++/quotient
sources are unchanged. Archive `native-frontend-pesph-force-ad-20261107-r1`
retains source/library/reference hashes, failures and caches. Shared pseudoinverse
selector is NEXT, then surfaces; general higher/functional and shared chunk
AD/capture remain unclaimed for the neighbor passes.


Pseudoinverse dispatch (`--layer core --owner pinv_dispatch`) collects CPU15 /GPU17
routine and CPU19 /GPU21 owner/exhaustive-manifest cases. Owner/exhaustive coincide;
all ran under owner without an extra exhaustive run. Native FP64 CPU19/GPU21 pass;
FP32 routine CPU12+3 skips/GPU14+3 skips. Four actual reverse/forward gradchecks and
gradgradchecks/device retain the shared Torch rule. Legacy Warp FP64 routine15/17
plus one distinct dim2 keyword case/device and native-only three controls/device
pass separately. Frontend `--owner pinv_dispatch` selects one accepted-stage test,
run on both devices/precisions with observed compiled inverse dispatch. Exact
filtered node IDs are now written in pytest_collection_finish after device/-k
filters, correcting the older pre-filter manifest behavior without changing test
selection. Archive native-frontend-pinv-dispatch-20261107-r1 pins both repositories.
Set warpSPHCore_PRECISION (not WARPSPH_TEST_PRECISION) for frontend precision.
Surface measures/normals are NEXT.


Surface raw cover (`--owner surface_cover`) collects82 routine /137 owner /143
exhaustive cases; exhaustive is collected only. FP64 CPU131+6 CUDA skips/GPU137;
FP32 routine CPU74+8 skips/GPU77+5 FP64 skips. Nine actual gradchecks/device and six
captures pass. All normalization-floor branches stay in routine because squaring
the floor underflows FP32. Final unions include one separately added zero-cover
reverse regression and one accepted-stage check, with exact manifests/no repeats.
Use r3 CPU-only wrapper for AD with -k 'not accepted'; GPU-enabled r3 wrapper for
CPU accepted stages and all GPU work. Three analytic-wall delta-SPH dam-break steps
observe the cover pass on both devices/precisions. Archive
native-frontend-surface-cover-ad-20261107-r1 retains exact unions and hashes.
Native reverse matches Warp floating arithmetic; native forward is the stable
selected normalization extension. Tiny radial forward checks use a closed-form
projection/floor oracle rather than a cancellation-dominated reverse transpose.
No tolerance relaxation. Nearest-surface inherited normal/distance is NEXT.


Nearest-surface inheritance (`--owner surface_nearest`) collects83 routine /138
owner /144 exhaustive cases; exhaustive is collected only. FP64 CPU132+6 CUDA
skips/GPU138; FP32 routine plus two directed dim2 composition controls CPU76+9
skips/GPU79+6 skips (85 unique/device). The extras are one dim2 projection comparison
and a skipped FP64 gradcheck. FP64 unions match owner; FP32 unions contain routine
plus exactly those two explicit cases, no repeats. Nine actual FP64 gradchecks/device
and six captures pass. All winner/mask/sentinel boundary regressions stay in routine.
CPU AD uses r2 CPU-only wrapper; accepted CPU finalization uses GPU-enabled r2.
Observer wraps WeaklyCompressibleSystem.finalize because Michel shifting executes
there, after RHS stages. Three accepted finalizations on both devices/precisions
require actual neighboring-surface inheritance. Reverse preserves NaN losing-candidate
zero-adjoint replay; native forward uses only the frozen winner. Ordinary tolerances
unchanged. Archive native-frontend-surface-nearest-ad-20261107-r1 pins counts/hashes.
Two-pass Barecasco normal is NEXT.


Barecasco normal/count (`--owner barecasco_normal`) collects101 routine /161 owner /
173 exhaustive cases; exhaustive is collected only. FP64 CPU155+6 CUDA skips/GPU161;
FP32 routine CPU91+10 skips/GPU94+7 FP64 skips. Exact unions contain no repeated
IDs. GPU64 combines159 passing owner cases and two distinct repaired-Warp checks;
the original failed reentrancy receipt remains raw. Nine actual native reverse/
forward gradchecks plus two repaired Warp reverse gradchecks/device and six captures
pass. CUDA Warp repeatability alone uses the existing5e-10 FP64 parity budget;
numerical Jacobian criteria are unchanged.96 original-reference primal comparisons
are bitwise; accepted Barecasco stages pass on both devices/precisions.

The follow-up `--owner periodic_replay` has85 cases in every tier (no Cartesian
expansion):28 actual frontend entrypoints times three periodic controls plus the
original singular Barecasco zero-seed regression. Every adapter stays in routine.
It passes in both precisions on CPU/CUDA. The separate core parity owner
`tests/parity/test_periodic_branch_contract.py --device cpu|cuda` has nine checks
per device/precision for shared density/gradient/polyfit paths. Use isolated
`/tmp/warpsph-periodicreplay-python-r2[-cpu].sh` or an equivalent configured runtime.
These narrow follow-ups supersede zero-winding geometry behavior in earlier
archives without repeating broad completed owner campaigns. Failed probes, first
partial guard, obsolete cancelled GPU build and invalid selector invocation are
retained in native-periodic-branch-ad-20261108-r1. No mapped libraries overwritten.


Unused-volume Sum follow-up (`--owner sum_volume`) collects24 routine /30 owner /
30 exhaustive (collected only). The four executed owner receipts match exactly:
FP64 CPU29+1 CUDA skip/GPU30; FP32 CPU27+3 skips/GPU28+2 FP64 skips. Two actual
FP64 derivative checks/device cover no-explicit-volume reverse/forward and the
existing full-state classic tangent reverse. Singular primal/reverse CUDA capture
passes in both precisions. New quotient/masking regressions remain in routine;
eight existing unread-state roles are all executed at closeout. Runtime wrappers
are surfacedilate-r1[-cpu], pinned in native-frontend-sum-volume-replay-20261108-r1.
The previous broad Sum kernel/field/simulation owner remains authoritative.


Surface dilation (`--owner surface_dilate`) collects99 routine /117 owner /123
exhaustive (collected only). FP64 final unique unions CPU111+6 CUDA skips/GPU117;
FP32 routine CPU91+8 skips/GPU94+5 FP64 skips. Regular r2 campaigns are combined
with21 distinct r3 NaN/signed-zero maximum controls per device/precision, with
exact manifest equality and no repeated IDs. Nine actual native FP64 reverse/
forward gradchecks/device include repeated public dilation. Six FP64 CUDA capture
patterns and representative FP32 captures pass. Fixed/implicit grid omissions,
per-cell sums, direct global owned rows and1/2/4-owned-row primal qualify.

Shared Sum kernel-zero replay extraction is checked through both consumers in
singular tests. Maximum-support regressions stay in routine; other operators use
separate implementations and are queued for audit. Three accepted Sun-delta
dam-break steps with two expansion passes per detection pass in each context.
Additional tiny timing-only runs are raw diagnostics, not duplicated qualification
IDs. Source variants/runtimes and canonical accepted-step timing summary are pinned
in native-frontend-surface-dilate-ad-20261108-r1. Tiny A/B fixtures omit video;
no simulation AD or performance-improvement claim.


Maximum-support follow-up (`--owner maximum_support`) retains100 routine /100
owner /100 exhaustive cases:75 directed checks over15 affected frontend entries,
21 Sum/dilation NaN/signed-zero controls,two actual FP64 gradchecks andtwo CUDA
capture branch switches. Dimensions rotate across owners; do not multiply the
selection by every independent axis. All tiers have identical exact manifests.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-maximum-python-r2.sh scripts/testing/native_checks.py --owner maximum_support --tier routine -q
warpSPHCore_PRECISION=float64 /tmp/warpsph-maximum-python-r2-cpu.sh -m pytest tests/parity/test_maximum_support_contract.py --device cpu -q
```

Run the core command from its checkout; it has69 cases (eleven affected owners,
two actual gradchecks,12 explicit product reverse compositions). FP32 skips the
two numerical derivative checks; CPU frontend additionally skips two captures.
Qualified CPU receipts are unique96+4 frontend /50+14+5 core unions; CUDA uses
one full selection per precision. Exact commands and libraries are pinned in
`native-maximum-support-ad-20261108-r1`; no broad completed owner suite repeated.

Copied Ninja caches require dependency checks, as well as omitting lock files.
`ninja -t deps <object>` reporting zero dependencies can leave an old object in
place after a header edit. Use a fresh cache and invalidate such old objects
before rebuilding; never overwrite a mapped library. This follow-up retained the
r1 failures and repaired26 old target objects in isolated r2 caches. Earlier16
dilation libraries remained unchanged. Numeric parity budgets are unchanged.


Cone/raw Maronne counts (`--owner surface_counts`) collect149 routine /193 owner /
193 exhaustive cases. The suite is deliberately bounded, with no cross-product
of law/support/direction/geometry axes. Routine retains every Maronne xi law and
integer direction predicate, representative unused cone metadata, all singular
replay/cutoff/normal-threshold cases, optional corrections/volumes, deliberate
grid omissions, periodic replay and four capture patterns. Owner additionally
retains every joint dimension/alias and sparse index-width contract. Exhaustive
was only collected and has the same bounded IDs as owner.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-surfacecounts-python-r2.sh scripts/testing/native_checks.py --owner surface_counts --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-surfacecounts-python-r2-cpu.sh scripts/testing/native_checks.py --owner surface_counts --tier routine -q
```

FP64 CPU189+4 CUDA skips/GPU193; FP32 routine CPU143+6 skips/GPU147+2 FP64 skips.
Two actual reverse/forward gradchecks/device and four captures/precision. Public
cone composition and three accepted Maronne stages pass; no solver AD claim.
Exact unique unions and derived-passing-subset provenance are in
`native-frontend-surface-counts-ad-20261108-r1`. No unchanged core sweep repeated.

Dependency-empty objects may be reused only with provenance: fresh r2 caches for
this surface-only edit retain seven exact maximum-qualified objects after CUDA
`-M` preprocessing proves they do not include the changed header and the qualified
library hash matches. Otherwise invalidate affected or unproven objects. The
initial overly broad prebuild was cancelled only within its owned subtree; older
caches and immutable evidence remain unchanged.

Surface normalization (`--owner surface_normalization`) collects30 routine /30
owner /30 exhaustive bounded checks:18 invalid coefficient rejections, six real
singular-viscosity lattice rejections and six valid-coefficient primal/reverse/JVP
controls.30/30 pass in every CPU/CUDA FP32/FP64 context. Python-only change;
unchanged C++ hashes and prior owner evidence avoid an unrelated numerical sweep.
Use the same surface-count wrappers above with this owner name.

Michel characteristic velocity (`--owner shifting_velocity`) collects80 routine /
82 owner /82 exhaustive cases. The owner is bounded: independent policy and
boundary axes rotate dimensions, with no full Cartesian expansion. Routine keeps
all new contracts and reduces only the two existing primal-only regression axes.
FP64 CPU78+4 CUDA skips/GPU82; FP32 routine CPU73+7 skips/GPU77+3 FP64-only skips.
Three actual gradchecks/device, four captures/precision and three accepted Michel
stages/context pass. Exhaustive was collected only. Source/receipt-exact disjoint
unions retain initial fixture failures and earlier timings in the immutable
`native-frontend-shifting-velocity-ad-20261108-r1` archive. No unchanged core sweep.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-uchar-python-r1.sh scripts/testing/native_checks.py --owner shifting_velocity --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-uchar-python-r1-cpu.sh scripts/testing/native_checks.py --owner shifting_velocity --tier routine -q
```

Raw delta shift (`--owner raw_shift`) collects140 routine /146 owner /146
exhaustive bounded cases. Routine retains all new contracts:45 interactions of
15 kernel laws with origin/near-origin/cutoff arithmetic, six numerical
gradchecks, sparse lifecycle/alias/owned-row controls, periodic products,
normalization, four captures and public restriction/cap composition. Other axes
rotate dimensions instead of multiplying a full Cartesian matrix. Routine
reduces only existing primal regression combinations. FP64 CPU142+4 CUDA skips /
GPU146; FP32 routine CPU130+10 skips/GPU134+6 FP64 skips. Exhaustive collected
only. Exact unions and initial non-numerical binding failures are retained in
`native-frontend-raw-shift-ad-20261108-r1`. No unchanged core regression rerun.
No production raw-entrypoint consumer was found, so no simulation claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-rawshift-python-r2.sh scripts/testing/native_checks.py --owner raw_shift --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-rawshift-python-r2-cpu.sh scripts/testing/native_checks.py --owner raw_shift --tier routine -q
```

Sampling delta shift (`--owner sample_shift`) collects172 routine /178 owner /
178 exhaustive bounded cases. Routine retains every new contract, including45
kernel/origin/near-origin/cutoff interactions,6 actual numerical gradchecks,
8 weight/volume unused-replay poles,15 directions,6 supports,4 captures and
public Michel composition. Existing primal combinations alone are reduced.
FP64 CPU172+6 skips/GPU176+2; FP32 routine CPU162+10/GPU164+8. Two pinned
CPU FP32 high-gain cases and CPU3D shared-position reductions use independent
90-digit unsigned-path bounds; every other component retains the global budget.
Finite differences and independent smooth equations use a spacing denominator
away from its pole; original fixtures/failures remain in the immutable
`native-frontend-sample-shift-ad-20261108-r1` archive. Exhaustive collected only;
no unchanged core sweep. Three accepted Michel finalizations/context qualify
primal dispatch, with progress and timings retained and video omitted for tiny
A/Bs. No solver AD or throughput improvement claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-sampleshift-python-r7.sh scripts/testing/native_checks.py --owner sample_shift --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-sampleshift-python-r7-cpu.sh scripts/testing/native_checks.py --owner sample_shift --tier routine -q
```

Manual implicit pair values (`--owner implicit_pairs_scope`) collect75 routine /
75 owner /75 exhaustive bounded checks. CPU73+2 CUDA skips/GPU75 in FP64/32.
All15 laws,45 raw origin/near-origin/cutoff interactions, four geometry/support/
bound reverse and forward guard roles, strided/duplicate/empty arrays, actual
manual matvec and two CUDA primal captures/precision qualify. Exhaustive was only
collected. `native-frontend-implicit-pair-scope-20261108-r1` retains original
origin failures and exact disjoint unions. This is a primal fix and public scope
audit: Warp returns detached K/J/H, and native rejects AD. No numerical reverse,
JVP, gradcheck, simulation or solver-AD claim; no unchanged core sweep.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-implicitpair-python-r1.sh scripts/testing/native_checks.py --owner implicit_pairs_scope --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-implicitpair-python-r1-cpu.sh scripts/testing/native_checks.py --owner implicit_pairs_scope --tier routine -q
```

Per-side pressure (`--owner per_side_pressure`) collects49 routine /174 owner /
174 exhaustive cases. The owner is a bounded branch/role selection; exhaustive
was only collected. Exact disjoint receipts qualify174/context: CPU64 170+4
skips/CPU32 164+10, CUDA64 174/CUDA32 168+6. All15 laws, six supports,15 masks,
45 origin/near-origin/cutoff interactions, sixteen individual input masks and
native directions, six actual FP64 gradchecks/device, four CUDA captures/precision
and two three-step production Monaghan A/Bs/context qualify. Archive
`native-frontend-per-side-pressure-ad-20261108-r1` preserves original Warp reverse
failures, isolated factor finite differences, failed Owen-LUT setup and final
explicit Monaghan support fixture. Strict global tolerances unchanged; no
unchanged core sweep. Tiny stage loops stream progress and omit video.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-perside-python-r1.sh scripts/testing/native_checks.py --owner per_side_pressure --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-perside-python-r1-cpu.sh scripts/testing/native_checks.py --owner per_side_pressure --tier routine -q
```

Surface-aware pressure (`--owner surface_pressure`) collects52 routine /202 owner /
202 exhaustive cases; exhaustive command only collected. Exact disjoint owner
receipts qualify CPU64 198+4 skips/CPU32 192+10, CUDA64 202/CUDA32 196+6. All six
pressure schemes and their query-mask/broadcast policies, all15 kernels, six
supports,15 direction masks,45 kernel boundaries, individual inputs/directions,
six actual FP64 gradchecks/device, four CUDA captures/precision and two accepted
three-step delta-SPH A/Bs/context qualify. Archive
`native-frontend-surface-pressure-ad-20261108-r1` preserves sources, four compiled
libraries, exact receipts and timings. No tolerance exception or unchanged core
sweep. Tiny production loops stream progress and omit video; measured CUDA
stage overhead8-10% FP64/3-4% FP32 is recorded, with no throughput claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-surfacepressure-python-r1.sh scripts/testing/native_checks.py --owner surface_pressure --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-surfacepressure-python-r1-cpu.sh scripts/testing/native_checks.py --owner surface_pressure --tier routine -q
```

Alpha (`--owner alpha`) collects46 routine /149 owner /149 exhaustive cases;
exhaustive command only collected. Exact disjoint receipts qualify CPU64 147+2
capture skips/CPU32 141+8, CUDA64 149/CUDA32 143+6. Six actual FP64 numerical
reverse/forward gradchecks/device, all15 laws, six supports,15 masks,45 kernel
boundaries, static zero-adjoint replay, individual inputs/directions, two CSR
CUDA captures/precision and three accepted opt-in Band DFSPH A/B steps/context
pass. Supplied/implicit grid guards retain inherited CSR scope. Archive
`native-frontend-alpha-ad-20261108-r1` preserves original wrong-shape test seeds,
corrected reruns, GPU64 extra18 passing Cartesian primal checks, exact owner
filters, sources, four compiled libraries and timings. Global tolerances unchanged;
no numerical exception or unchanged core sweep. Tiny simulations stream progress
and omit video; cold starts prevent throughput claims.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-alpha-python-r2.sh scripts/testing/native_checks.py --owner alpha --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-alpha-python-r2-cpu.sh scripts/testing/native_checks.py --owner alpha --tier routine -q
```

Wall moment (`--owner wall_moment`) collects50 routine /169 owner /169 exhaustive
cases; exhaustive command only collected. CPU64 165+4 skips/CPU32 159+10,
CUDA64 169/CUDA32 163+6 qualify via exact disjoint unions. Six actual FP64
gradchecks/device, all15 laws/six supports/15 masks,45 kernel boundaries, thirteen
individual inputs/directions, apparent/explicit density poles, public Adami
reverse/JVP composition, four CSR/grid CUDA captures/precision and three bounded
accepted AC steps/context pass. The AC fixture uses four fixed pseudo-iterations
and enables CUDA graphs on GPU; no convergence claim. Archive
`native-frontend-wall-moment-ad-20261108-r1` preserves failed source-generation
builds, original/corrected headers, four compiled libraries, all timings and the
one CPU32 performance-only repeat. Original timing and owner receipts are never
replaced. Strict global tolerances unchanged; no unchanged core sweep. Tiny
simulations stream progress and omit video. Measured4-5% CPU and11% CUDA64 stage
overhead is retained; no throughput improvement claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-wallmoment-python-r2.sh scripts/testing/native_checks.py --owner wall_moment --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-wallmoment-python-r2-cpu.sh scripts/testing/native_checks.py --owner wall_moment --tier routine -q
```

Projection wall gradient (`--owner wall_gradient`) collects50 routine /154 owner /
154 exhaustive cases; exhaustive command only collected. CPU64 150+4 skips /
CPU32 144+10, CUDA64 154/CUDA32 148+6 qualify via exact disjoint unions.
Six actual FP64 gradchecks/device, all15 laws/six supports/15 ignored directions,
45 kernel boundaries, eleven individual inputs/directions, exact kind-1 filter,
unused state masses/densities, live duplicate wall edges, oversized volume tails,
four CSR/grid captures/precision and three accepted IISPH A/B steps/context pass.
Archive `native-frontend-wall-gradient-ad-20261108-r1` retains the initial
missing-rowStart harness failures and corrected stage-only reruns, sources,
four compiled libraries and timing limits. No operator numerical failure,
tolerance exception or unchanged core sweep. Tiny simulations stream progress
and omit video;3-7% CPU stage overhead retained, no throughput improvement claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-wallgradient-python-r1.sh scripts/testing/native_checks.py --owner wall_gradient --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-wallgradient-python-r1-cpu.sh scripts/testing/native_checks.py --owner wall_gradient --tier routine -q
```

Projection total gradient (`--owner gradient_sum`) collects56 routine /162 owner /
162 exhaustive cases; exhaustive command only collected. CPU64 158+4 skips /
CPU32 152+10, CUDA64 162/CUDA32 156+6 qualify via exact disjoint unions. Six
actual FP64 gradchecks/device include three standalone/separate and three
composed/alias cases. All15 laws/six supports/15 ignored directions,45 kernel
boundaries, twelve individual inputs/directions, exact kind-0 selection, live
duplicate fluid edges, global wall aliases/tails/nonfinite values, owned offsets,
range validation, four CSR/grid captures/precision and three accepted IISPH A/B
steps/context pass. Archive `native-frontend-gradient-sum-ad-20261108-r1` retains
sources, four compiled libraries, all exact receipts and honest timing limits.
No failed numerical/build receipt, tolerance exception or unchanged core sweep.
Tiny simulations stream progress and omit video; roughly9% CPU64 stage overhead
retained, no throughput improvement claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-gradientsum-python-r1.sh scripts/testing/native_checks.py --owner gradient_sum --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-gradientsum-python-r1-cpu.sh scripts/testing/native_checks.py --owner gradient_sum --tier routine -q
```

Projection density rate (`--owner density_rate`) collects62 routine /176 owner /
176 exhaustive cases; exhaustive command only collected. CPU64 172+4 skips /
CPU32 166+10, CUDA64 176/CUDA32 170+6 qualify via exact disjoint unions. Six
actual FP64 gradchecks/device include three standalone/separate and three
composed/alias cases. All15 laws/six supports/15 ignored directions,45 kernel
boundaries, thirteen individual inputs/directions, fluid gates, global field
aliases/tails/poles, isolated nonfinite wall directions, four CSR/grid captures/
precision and three accepted IISPH A/B steps/context pass. Archive
`native-frontend-density-rate-ad-20261108-r1` retains the original wrong-shaped
guard tangent and corrected rerun, exact receipt filters, sources, four compiled
libraries and measured36-39% CPU stage overhead versus Warp. No operator numerical
failure, tolerance exception or unchanged core sweep. Tiny simulations stream
progress and omit video; no throughput improvement claim.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-densityrate-python-r1.sh scripts/testing/native_checks.py --owner density_rate --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-densityrate-python-r1-cpu.sh scripts/testing/native_checks.py --owner density_rate --tier routine -q
```

Projection pressure acceleration (`--owner pressure_acceleration`) collects59
routine /179 owner /179 exhaustive cases; exhaustive command only collected.
CPU64 175+4 skips/CPU32 169+10, CUDA64 179/CUDA32 173+6 qualify via exact disjoint
unions. Six numerical FP64 reverse/forward gradchecks/device include three
standalone/separate and three composed/alias wall/total-gradient cases. Grouped
vector quotient poles,45 kernel boundaries, sixteen individual directions,
global fields/aliases, four CSR/grid captures/precision and three accepted
nonzero pressure-force IISPH stages/context pass. Archive
`native-frontend-pressure-acceleration-ad-20261108-r1` preserves the initial
quotient-activity JVP failure, initial zero-force simulation assertion and final
compressed-cloud dispatch stress, sources and four compiled libraries. Global
tolerances unchanged; no physical-method or speedup claim. Tiny simulations
stream progress and omit video.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-pressureaccel-python-r2.sh scripts/testing/native_checks.py --owner pressure_acceleration --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-pressureaccel-python-r2-cpu.sh scripts/testing/native_checks.py --owner pressure_acceleration --tier routine -q
```

Projection pressure diagonal (`--owner pressure_diagonal`) collects57 routine /
173 owner /173 exhaustive cases; exhaustive command only collected. CPU64
169+4 skips/CPU32 163+10, CUDA64 173/CUDA32 167+6 pass. Six numerical FP64
reverse/forward gradchecks/device include three standalone/separate and three
composed/alias wall/total-gradient cases. Nonlinear row reduction and global
self-volume/ratio/gradient roles,45 kernel boundaries, thirteen individual
directions, global aliases and poles, four CSR/grid captures/precision and three
accepted IISPH stages/context qualify. Archive
`native-frontend-pressure-diagonal-ad-20261108-r1` retains sources, receipts,
timings and four compiled libraries. No numerical failure, tolerance exception
or unchanged core sweep. Tiny simulations stream progress and omit video;
cold controls preclude throughput claims.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-pressurediag-python-r1.sh scripts/testing/native_checks.py --owner pressure_diagonal --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-pressurediag-python-r1-cpu.sh scripts/testing/native_checks.py --owner pressure_diagonal --tier routine -q
```

Projection contact-pressure diagonal (`--owner contact_diagonal`) collects69
routine /228 owner /228 exhaustive cases; exhaustive command only collected.
CPU64 224+4 skips/CPU32 218+10, CUDA64 228/CUDA32 222+6 pass in complete final
owner reruns. Six numerical FP64 reverse/forward gradchecks/device include three
standalone/separate and three composed/alias wall/total-gradient cases. Both
periodic distances,90 kernel boundaries, fifteen individual directions, global
aliases and poles, strict positive-denominator gates, four CSR/grid captures/
precision and three accepted analytic-wall contact-Shepard IISPH stages/context
pass. Archive `native-frontend-contact-diagonal-ad-20261108-r1` retains the initial
missing-contour setup failure, corrected consumer and strengthened gate/field
checks, sources, timings and four compiled libraries. Global tolerances
unchanged; no physical-method adoption, solver-AD or throughput claim. Tiny
simulations stream progress and omit video.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-contactdiag-python-r3.sh scripts/testing/native_checks.py --owner contact_diagonal --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-contactdiag-python-r3-cpu.sh scripts/testing/native_checks.py --owner contact_diagonal --tier routine -q
```

Projection sampled gravity (`--owner sampled_gravity`) collects61 routine /
172 owner /172 exhaustive cases; exhaustive command only collected. CPU64
168+4 skips/CPU32 162+10, CUDA64 172/CUDA32 166+6 qualify by exact disjoint
unions. Six numerical FP64 reverse/forward gradchecks/device include three
standalone/separate and three composed geometry/contact/gravity alias cases.
Two independent periodic displacements,45 kernel boundaries, thirteen individual
directions, literal query/solid gates, global fields/aliases/poles, public sampled
boundary acceleration with Gather support, four CSR/grid captures/precision and
three accepted sampled-wall contact-Shepard IISPH stages/context pass. All seven
projection operators now pass finite, nonzero aggregate position gradients in
the legacy CSR codec check. Archive
`native-frontend-sampled-gravity-ad-20261108-r1` retains both public-oracle fixture
failures (support default and required kernel argument), corrected rerun,
contour-backed sampled-wall fixture, source, timings and four compiled production
libraries. Global tolerances unchanged; no numerical operator failure, model
adoption, solver-AD or throughput claim. Tiny simulations stream progress and
omit video.

```bash
WARPSPH_TEST_DEVICE=cuda warpSPHCore_PRECISION=float64 /tmp/warpsph-sampledgravity-python-r1.sh scripts/testing/native_checks.py --owner sampled_gravity --tier owner -q
WARPSPH_TEST_DEVICE=cpu warpSPHCore_PRECISION=float32 /tmp/warpsph-sampledgravity-python-r1-cpu.sh scripts/testing/native_checks.py --owner sampled_gravity --tier routine -q
```


Scope update, 8 November 2026: all ACSPH work is deferred by user, including
generic JST/residual and dynGPUSPH wrappers. No new ACSPH owner or routine
selection is installed. Existing debug/primal tests and implementation remain
unchanged; unfinished experiments are archived as unqualified. Previous
qualified owners and their reduced selections are retained.
