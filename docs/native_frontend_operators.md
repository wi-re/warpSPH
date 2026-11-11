# Native frontend operators

**Active continuation, 8 November 2026:** the operator checkpoint below is
complete in inherited scope; the general native simulation port is still active.
[N0 whole-run audit and first bounded repair](../NATIVE_FRONTEND_PORT_PLAN.md)
is NEXT, followed by complete native execution, an optional Warp runtime and
installed no-Warp qualification. Meshless AD and solve-level adjoints are later
work. All ACSPH remains deferred. See the
[fresh-session handoff](../NATIVE_FRONTEND_PORT_HANDOFF.md).

## Current port scope — 8 November 2026

**Operator checkpoint complete in inherited scope.** User direction: skip all ACSPH
for now. This includes generic JST switch/residual and dynGPUSPH debugging and
feature-matching wrappers. Their existing implementations and limitations remain
unchanged. The unfinished experiments are archived as unqualified and removed
from production sources/tests; no ACSPH AD completion is claimed.

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations | Complete |13/13; zero native core partial AD rows. |
| Frontend families through all seven projection maps | Complete in inherited scope | Qualified source, numerical checks and consumer evidence retained. |
| All artificial compressibility / dynGPUSPH wrappers | **Deferred by user** | Four missing native AD rows remain visible, outside current required work. |
| Required remaining native AD gaps | **0** | The next general-port step is N0 whole-run native execution; ACSPH stays deferred. |

The matrix preserves95 logical rows and all existing capability cells. It now
separates0 required native AD gaps from4 deferred gaps rather than labeling the
deferred work complete. Historical NEXT entries below are superseded by this
scope decision. Inherited alpha CSR/grid restrictions, manual implicit-pair and
Wadsley derivative limitations, earlier narrow precision qualifications, higher/
general functional/vmap restrictions and shared row-chunk/solver-AD limits remain
as documented. No model/default change, merge, deployment or new remote run.

Latest qualified operator source: frontend23c1e28 (sampled gravity), with its
ledger at be9101b; core4be1b3c unchanged. Abandoned evidence:
`native-frontend-dyngpu-deferred-20261108-r1` and
`native-frontend-acsph-deferred-20261108-r1`. Neither is a qualification receipt.

The earlier dated operator checkpoint entries below are retained as history.

This branch starts at frontend `00061ed` and core `2f9fc64`. Warp remains the
default. Set `WARPSPH_FRONTEND_OPERATORS=native` to select converted frontend
families independently of `WARPSPHCORE_OPERATORS=native`. These selectors still
select the converted numerical primals. All 100 audited frontend kernel
source definitions have native routes, but this alone does not certify an
entire solver as fully native: search factories, external boundaries, topology
setup and unsupported execution modes retain separate contracts. Report actual
dispatch and remaining Warp launches for each measured route. A native core
selection alone does not convert custom frontend kernels.

The [native neighborhood integration](native_neighborhood_2026_11_05.md) adds
`neighborBackend='native'` independently of numerical-operator selection. Native
flat/chunk search, validity/filtering, fixed-grid keys and restart provenance
are integrated without changing existing module defaults. CPU/CUDA periodic
delta/delta+/DFSPH controls have no Warp RHS launches; external boundaries and
other execution modes retain their separate scopes. The default IISPH relaxation
stress is not qualified by this new selection. The matched neighborhood-only
CSR/1/2/4-chunk measurements are complete: GPU CSR builds improve 2.28–2.34×;
steady CSR steps improve 6–10% on CPU and roughly 0–4% on CUDA. The retained
CPU CSR rebuild regression is up to 1.7%. Compatible in-place snapshots now
retain graph addresses; existing 120-step CompSPH/CRK eager/graph controls pass.

The [full Sun delta+ fluid row](delta_plus_fluid_matrix_2026_11_05.md) now
completes all eight supported original-resolution CUDA cases on native-both
and fresh all-Warp, with seven unsupported slots retained. All 16 calls pass
completion, finite-state, mass and dispatch checks. Established experimental
and analytical scores are reported separately from backend differences. The user
accepted this native row on 5 November: keep the implementation. Sloshing has a
lower experimental pressure-trace error and visually reduced late oscillations;
detailed impact attribution is retained as non-blocking NS-10 in the separate
numerical follow-up. This does not complete other methods' fluid rows or establish
that native is universally more accurate.

The [plain DFSPH full row](dfsph_fluid_matrix_2026_11_05.md) also completes:
13 supported CUDA cells on native-both and fresh all-Warp (26 calls), excluding
`dfsphShift` / VD+PS. Two rotating Couette slots remain unsupported. Completion,
finite fields, unchanged masses/order, physical timestep limits and dispatch pass.
Derived differences and solver-budget counts are reported separately: analytic
hydrostatics has 1,777 native / 60 Warp CD caps; analytic Marrone final energy
differs by -9.22%, versus a 2.63% energy-history L2 difference. NS-11/12 retain
numerical attribution; neither exact historical matching nor blanket convergence
is implied. No numerical source or tolerance change was made for this row.

## Qualified CRK force/work increment

Module-owned `native/sources.json` files feed core manifest discovery and its
stable-ABI JIT builder. Source wheels carry the C++/CUDA headers and translation
units. CPU uses core's Torch parallel scheduler; GPU uses Torch's current stream
and core cooperative CSR traversal. Force and compatible-work recomputation
share one templated pair formula, core CRK correction and radial kernels. The
coefficient solve reuses core's symmetric pseudoinverse. Expanded partitions and
retained-work/entropy reductions share the same entropy formula.

All limiter choices, beta policies, volume weighting, raw/one-sided heating,
material gamma rules and stage-half-velocity estimates retain their methods.
Material-density grid inputs rebuild native topology in input order; this has
additional search cost. Standalone raw heating reuses force physics. Numerical
families remain primal-only and reject reverse/JVP requests explicitly. The Warp
reference and its derivative routes remain available through explicit selection.
A direct material-table partition caller must supply its Torch `materialGammas`
alongside the Warp table; the production material runtime does this automatically.

RHS outputs stay in input order. Owned rows slice query fields together, keep
reference IDs global, and retain the existing communication/storage ownership.
No continuation, trial-state adoption or accepted-step finalization is changed.
Native edge offsets and flattened field/pair addresses are int64, independent of
int32/int64 particle IDs. Native calls impose no Warp array-extent guard. Per-row
counts retain the core int32 contract. A real allocation probe read one live
edge beyond 2^31 and wrote flattened work element 6,442,450,958 on CUDA in
FP32/FP64 (about 60.1 GB peak allocated). This qualifies wide addressing, not
billions of live-neighbor throughput.
The paired core fixes a cooperative lane increment overflow at INT32_MAX and
adds a focused UBSan boundary check. Index-width performance tuning is deferred.

CPU and CUDA tests cover independent force/heating equations, both precisions,
all dimensions, option branches, retained/recomputed work, momentum and energy,
CSR widths, empty/masked rows, nonzero prefixes, coincident/periodic ties,
accepted 1/2/4-chunk steps, replay and checkpoint continuation. Initial CUDA
qualification: 50 tests passed. CPU: 48 operator tests plus 44 stage/energy/restart
checks passed (two existing optional-reference skips; one Warp-only derivative
case excluded from explicit-native execution). New tests continue to expand this
record. HIP gfx942 compilation is compile-only; AMD execution is unavailable.
No speedup is claimed before matched measurements.

## Qualified delta / pressure increment

All eight density-diffusion choices, scalar-field diffusion, artificial/projected
viscosity, Morris shear viscosity, all six surface-aware pressure choices, and
per-side pressure/conjugate work have module-owned native implementations.
Corrections reuse core radial and CRK gradient definitions. Pointwise RHS assembly
and fluid masking use C++ primals; their existing reverse/JVP equations remain
Torch. Neighborhood derivatives reject explicitly. CPU/GPU array storage and
per-row masks retain their original roles; boundary hooks still run between RHS
assembly and final masking.

With the paired core B7 derivative fix (`4439499`), the combined operator suite
passes 105 tests on CPU (one CUDA-only skip) and 103 on CUDA (three accepted-step
cases tested separately). Stricter FP64 CPU parity: 102 passed, one CUDA-only
skip. CUDA core B7 derivative/metadata checks: 15 passed. Native-core plus native
frontend CRK accepted steps pass for 1/2/4 chunks. Delta lifecycle, checkpoint,
allocation-failure and stage checks pass 52 CPU / 33 CUDA cases, with existing
optional/reference skips and explicit neighborhood-AD exclusions. Per-side
pressure: eight CPU and eight CUDA checks pass. No tolerances were relaxed.

The existing CPU unrenormalized-cancellation fixture reports a ratio of about
0.222 against its 0.2 bound with **both Warp and native**. It remains a recorded
baseline failure. The initial CUDA random B7 fixture failed the new operator
bound; matching lane counts did not help. Forming B7 derivative polynomials
before factorial scaling resolved it without changing the numerical method or
bound. Failed logs are retained separately from the passing attempts.

GPU policies are fixed initial choices: eight lanes for CRK force/work,
material density, partitions, retained reductions and per-side pressure; 32
lanes for delta diffusion/pressure; pointwise updates and terms use core's
128-thread grid-stride launcher. These policies need measured qualification at
large sizes. CPU uses core's parallel scheduler. Public-call timings include
allocation/dispatch, and CUDA events include host submission gaps.

## Meshless geometry, reconstruction and updates

The frontend selects core meshless execution per geometry, independently of the
process backend. Geometry moments/gradients, closure/CG/multigrid, limiter,
canonical-pair Riemann flux and CFL reuse core native implementations. The core
flux now accepts reference-indexed gamma/material fields and a device timestep,
retaining two-sided caloric indices, contact-moving cross-material faces, retry
fallbacks, mass caps and face guards. Backend identity is part of geometry,
multigrid and captured-closure workspace caches. Workspace reassignment rejects
index/offset dtype changes rather than narrowing a wide CSR.

Conserved primitives and support/sound/entropy diagnostics have native pointwise
primals. Shared ideal-gas reverse/JVP equations remain Torch, including gamma
field derivatives; meshless geometry/rates retain their explicit forward-only
contract. Cached flat Verlet build/filter selects native search with native
geometry. Explicit external chunk factories keep their existing search backend.
RHS and restart/finalization protocols are unchanged.

CPU and CUDA material/reconstruction/conservation checks pass across dimensions,
including 1/2/4 chunks. FP64 CPU checks pass. The existing meshless accepted-step,
material-contact, retry, energy-budget and restart suites pass on CPU and CUDA.
Native core geometry/closure/graph checks pass on both devices. A CUDA graph test
changes gamma and timestep on device and matches fresh evaluation exactly.
A native geometry/rates/CFL/primitive dispatch test rejects any Warp launch.
HIP gfx942 compilation passes all nine frontend GPU translation units plus both
shared meshless units; this is compile-only coverage.

## Adaptive support and native owned work storage

Psi/gradient-norm moments, Monaghan omega, material-volume weighted/tabulated
Owen moments, lattice/shell calibration and Hermite gradient sampling now have
native CPU/CUDA implementations. Pair evaluations reuse core radial functions,
traversal, masking and independent CSR widths. Calibration keeps its existing
lattice extent, shell accumulation and configured sampling precision. Backend
identity is part of support-table caches. Neighborhood derivatives remain
explicitly unsupported by the native primals.

Primal checks pass on CPU/CUDA and FP64 CPU across all support modes, distinct
populations, masked/empty rows, normalization calibration, independent index/
offset widths, graph replay and caller streams. Existing Owen material/table
checks and accepted Monaghan/CRK stage/support checks pass without tolerance
changes. The FP64 table check exposed Warp tracing an inline `4/3` at FP32
precision; a named constant fixes the sphere-volume factor in the reference as
well. The failed attempt is retained. HIP gfx942 compilation passes both new support units; runtime is unqualified.

Native CRK owned work storage explicitly selects `ChunkedPairField`'s native
mode. It retains byte budgets, dedicated resident chunks, leases and ownership,
while removing the unnecessary flattened scalar-extent guard. Warp consumers
revalidate their own rule before allocation. The existing scalar J-list planner
bound remains on the bounded mixed search route; full native CSR has its wide
addressing route. CPU/CUDA owned-field checks and native 1/2/4-chunk accepted
CRK steps pass with `maxElementsPerEdge=1` and full vector byte accounting.

Frozen meshless checkpoint: frontend `6c348f3`, core `9b7df9a`. The MFV 256²
GPU campaign uses Gresho, Wendland4, n_h=4 and dt=1e-4 with the same warmup,
three repetitions and separate stage protocol. Saved conserved Q, material and
primitive fields pass every accepted-state comparison. Measured stage frames
contain native kernels and a Torch controller with no Warp launches on this
MFV route; other solver routes remain mixed. Mean accepted-step time
is 4.087 ms Warp / 1.787 ms native. The source archives and script hashes are
retained; the initial measurement attempt failed only when extracting the
meshless neighborhood metadata, and remains separate evidence. The maintained
benchmark now reads the active geometry and saves conserved state explicitly.

## Shifting and shared pair compatibility

Raw/sample delta shifts, characteristic velocity and implicit per-pair value,
gradient and Hessian now use module-owned CPU/CUDA primals. They reuse core
radial/CRK functions and traversal. The implicit solver retains its original
epsilon-regularized Hessian rather than substituting the analytic core Hessian.
Global row IDs remain explicit in chunked self tests. Sampling scalar ABI
conversions and controller-side CFL/Mach scaling remain unchanged.

Shared core `c9aee1c` evaluates the exact B7 central polynomial, preserving
vanishing derivatives without cancellation amplified by the regularized Hessian.
Reverse curvature has an independent check. Core `ffe752d` exposes the legacy
frontend gradient floor and periodic add/wrap/subtract order, and allows native
COO reconstruction with wide offsets in a Warp process. Analytic core kernel
primitives retain their own methods. Frontend `ea3c7f2` applies this policy to
previously converted pair families as well.

The combined converted-family suite passes 224 CUDA checks; FP64 CPU passes
218 with three device skips and three accepted-step cases tested separately.
Shifting itself passes 22 CPU/CUDA and 22 FP64 CPU primal checks. Existing
shifting convergence/comparison checks pass ten CPU and ten CUDA cases; eight
remaining fallback and matrix-free gradient/Hessian checks pass on CPU/CUDA.
One unchanged production-breakdown fixture fails with **both Warp and native**:
it requires BiCGStab to bail at zero jitter, but the primary converges in nine
Warp / ten native iterations on this host. The failed attempts remain evidence;
the assertion and numerical bounds are unchanged. Shared B7 native CUDA checks
pass 15 cases; explicit wide COO/meshless compatibility and reverse curvature
pass 15 CUDA checks. HIP gfx942 compilation passes all 13 frontend units plus
both shared meshless units, with no AMD runtime claim. Neighborhood AD remains
explicitly unsupported in these new primals.

Frozen meshless measurements also retain a CPU single-thread regression:
MFM 128² changes 319.02→462.57 ms/accepted step and MFV 174.89→275.89 ms.
Pair flux and reconstruction dominate it. Four-thread means are 531.27→200.38 ms
MFM and 300.19→156.79 ms MFV; slower native repetitions remain included.
MFM 256² CUDA changes 7.50→3.39 ms. These use the same frozen source pins and
matched accepted-state/stage protocol described above; width tuning is deferred.

## CompSPH and shared pair viscosity

CompSPH acceleration, gather predictor heating, configured-support standalone
heating and compatible work now share a native pair implementation. The current
mean-gradient pressure/viscosity force and distinct gather predictor are retained.
Grad-h, query CRK/matrix corrections, apparent volume, beta policies, masks,
explicit/fallback sound and pressure fields, and entropy split retain their roles.
Owned work explicitly uses native storage with full byte accounting. Inputs and
RHS outputs retain their particle order and accepted-stage/restart contracts.

A shared header implements all 15 Pi models and the six frontend star-state
solvers. Their wave speeds/floors differ from core's guarded meshless flux, so
they share frontend pair physics rather than substituting that flux model.
Core radial functions, CRK correction, scheduling and traversal remain reused.
The new primals reject neighborhood derivatives explicitly.

CompSPH primal, width, owned-row, retained/recomputed work, graph/stream and
1/2/4-chunk accepted-step checks pass CPU/CUDA and FP64 operator checks.
Existing expanded/recompute, replay, integrator and restart comparisons pass
14 CPU/CUDA cases, excluding one explicitly unsupported derivative fixture.
HIP gfx942 compilation passes all three CompSPH units, compile-only.

The initial random FP64 CUDA zero-momentum oracle failed at 4.55e-12 against
3e-12; the matched Warp residual is 4.55e-12 too. The query-support epsilon
in the velocity denominator breaks exact antisymmetry for unequal supports.
The maintained independent pair oracle includes this existing regularization,
with the same 3e-12 bound; original failed zero-residual probes are retained.
No physics correction, tolerance relaxation or backend-default change is made.

## General dissipation and pair reconstruction

Artificial-viscosity acceleration, its conjugate heating and thermal conduction
now use shared native Pi and reconstruction headers. All five pair-velocity
policies, seven ratio limiters, Balsara pair factors, limited density/pressure
states, six Riemann solvers and 15 viscosity/conduction models are covered.
The heating keeps one reconstructed and one raw velocity factor. Conduction
keeps raw velocities. Scalar, energy and velocity channels retain their roles;
row chunks use global reference fields and independently wide offsets/IDs.

The combined CompSPH/dissipation suites pass all 149 CUDA checks. FP64 CPU
passes 145 with one CUDA-only skip and three accepted-step cases tested
separately. Dissipation itself passes 85 CPU/CUDA checks, including an independent
two-particle signal-viscosity/heat equation. Its original zero-energy oracle
missed 3e-12 by 5.6e-15 in FP64 because the legacy Laplacian regularizer gives
a factor (r/(r+epsilon*h))². The retained method-aware oracle checks that exact
regularized residual at the unchanged bound; the failed attempt is retained.
No numerical method or tolerance was changed to force zero energy residual.

An enabled Riemann-reconstruction flag with another Pi model previously caused
Warp to read a one-element gradient placeholder as a particle field. Both
backends now guard that unused read with the Riemann model selection. HIP
gfx942 compilation passes the new rates unit and shared headers, compile-only.
Native neighborhood derivatives reject explicitly; Warp remains available.

## Shock matrices, maxima, entropy and Wadsley detector

The matrix moment, Monaghan signal maximum, Read/Hayfield maximum and entropy
rate, and both Wadsley kernels now use native CPU/CUDA implementations. They
reuse core radial/CRK functions and owned-row traversal. The matrix preserves
its frontend gradient floor and ignored grad-h slots. Strict first-winner,
empty/masked-row fallback, global self identity, and the Wadsley nearest-even
periodic convention retain their separate policies. Maxima and weighted means
keep row summation order; matrix/entropy GPU sums use 32 cooperative lanes.
Wadsley pointwise work uses the shared 128-thread launcher. No atomics or
host scalar reads are introduced in the detector route.

Sixteen family checks pass CPU/CUDA and FP64 CPU, with independent Wadsley
point/mean equations and core covariance comparisons where their policies agree.
Thirty-eight existing CPU shock/reconstruction/Monaghan energy checks pass with
native core/frontend selection. Twenty CUDA family/periodic/full-detector checks
pass, including the existing no-host-sync detector check. HIP gfx942 compilation
passes both new units, compile-only. Neighborhood derivatives reject explicitly.

## Realistic wide native force/work measurement

Frozen frontend `0f2ec9b` / core `ffe752d`, Warp 1.19, FP32, Wendland4, n_h=4,
Verlet=1.24, input order, gamma=1.4 and the isentropic smooth fixture: 128³
particles (2,097,152) and 1,017,118,720 live stored edges (degree 485).
All CSR/1/2/4 fixed row IDs and force/work outputs pass the unchanged 2e-4
qualification. Native full-CSR work is checked against Warp's supported bounded
2/4-chunk work. CSR and one-chunk vector capacity exceeds Warp's flattened
extent; the native one-chunk allocation holds 3,356,491,776 scalars and validates
3,051,356,160 live components. Recorded peak allocated memory is about 36.4 GB.

| Layout | Force Warp/native ms | Work Warp/native ms |
| --- | ---: | ---: |
| CSR | 184.00 / 53.82 | unsupported extent / 58.31 |
| 1 chunk | 184.36 / 54.03 | unsupported extent / 58.68 |
| 2 chunks | 185.79 / 54.13 | 150.37 / 58.81 |
| 4 chunks | 187.66 / 54.68 | 157.30 / 59.39 |

These are completed operator wall medians, seven repetitions of five calls after
warmup. Output allocations/public dispatch are included; retained vector buffers
are allocated in setup and reused. Actual observed calls are one native/Warp
force/work launch per row chunk, and zero Warp launches in each native call.
Warp scalar lanes=1 and native CRK lanes=8 remain pinned. Native one-chunk
storage declares one scalar per edge plus full vector bytes; shared Warp-safe
2/4-chunk controls declare three scalars. Owners, dedicated storage and leases
remain intact. The first campaign stopped at the Warp policy declaration guard
for two chunks; it is retained separately from this passing run.

## Source and prebuilt packaging checkpoint

Frontend packaging now follows core's scikit-build/CMake structure. Source/JIT
wheels include module manifests, all native headers/translation units and the
three bootstrap/config/CLI modules. Native builds consume those manifests and
installed core headers, use the stable Torch 2.10 ABI, and install a module-owned
library plus provenance. CPU architecture defaults to portable; CUDA/HIP targets
must be explicit. Shared core `0743b66` supplies reusable loading guards.

`WARPSPH_FRONTEND_NATIVE_LOAD=auto|prebuilt|jit` controls frontend loading
independently of core loading. Auto tries a matching library first; strict
prebuilt never compiles. Guards cover Torch/runtime/architecture, frontend
sources and the shared core source/header fingerprint. The existing
`WARPSPHCORE_NATIVE_BUILD=cpu|gpu|auto` selector remains shared for JIT/device
capability. Frontend/core operator selection remains separate from loading.

Installed portable CPU prebuilt qualification: 379 passed, four device skips.
Installed CUDA sm_120 prebuilt qualification: 389 passed. Both use an installed
paired core source wheel (core operators may JIT independently); the frontend
strict prebuilt selector is set. Installed source/JIT force/work oracle checks
pass. The compiler-bypass/dependency guard regression passes; twelve shared core
source/loading tests pass. Bounds are unchanged. HIP numerical units compile,
while an installed HIP wheel and AMD runtime remain unqualified.

```bash
# Source/JIT wheel: native compilation is deferred until explicit native use.
python -m build --wheel
# Portable CPU library (Torch and the paired core must be installed to build).
python -m build --wheel --no-isolation -Ccmake.define.WARPSPH_FRONTEND_BUILD_NATIVE=ON -Ccmake.define.WARPSPH_FRONTEND_NATIVE_BACKEND=cpu -Cwheel.platlib=true
# CUDA library: select the deployment architecture explicitly.
python -m build --wheel --no-isolation -Ccmake.define.WARPSPH_FRONTEND_BUILD_NATIVE=ON -Ccmake.define.WARPSPH_FRONTEND_NATIVE_BACKEND=cuda -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=120 -Cwheel.platlib=true
```

The host's Conda compiler wrapper initially failed a CMake linker probe with
GLIBC_PRIVATE references. Explicit `/usr/bin/gcc` and `/usr/bin/g++` compilers
built both passing wheels; the failed attempt remains retained evidence.

## First matched performance checkpoint

Frozen source pins: frontend `94be122`, core `c6d1ff4`; research campaign
`459d31f`. Core operators are native in both controls. Frontend selection is
varied; these remain mixed executions. Warp 1.19, FP32, input order, Wendland4,
n_h=4, fixed dt=1e-4 and delta sound speed=10 are pinned. Each row has three
uninstrumented fresh-process repetitions, five warmup and ten accepted steps,
plus separate exclusive stage attribution. Initial/every accepted/final saved
UID-ordered fields pass the maintained 2e-4 comparison and identical final time.
Compilation is excluded. CPU affinity is 0,1,4,5; GPU is RTX PRO 6000 Blackwell.

| Workload | Warp frontend mean ms/step | Native frontend mean ms/step |
| --- | ---: | ---: |
| CRKSPH 128², CPU 1 thread | 1447.02 | 905.49 |
| CRKSPH 128², CPU 4 threads | 1417.34 | 567.15 |
| deltaSPH 128², CPU 1 thread | 571.36 | 420.62 |
| deltaSPH 128², CPU 4 threads | 516.76 | 147.60 |
| CRKSPH 512², CUDA | 20.04 | 9.76 |
| deltaSPH 512², CUDA | 7.78 | 4.89 |

Slower first native CPU repetitions remain in these means and raw evidence.
Stage instrumentation increases runtime and is not used for speedup ratios.
Exclusive CRK GPU force cost changes 10.41→2.68 ms and work accumulation
3.54→1.46 ms. Delta density/velocity/pressure costs change 2.14/1.88/1.33→
1.25/1.00/0.77 ms. Dispatch records confirm the expected frontend native calls;
Warp support/validity kernels remain in this checkpoint.

Isolated completed CRK force+heating and compatible-store calls compare one
fixed CSR with identical 1/2/4-chunk row lists. On the 64³ CUDA isentropic
fixture (127,139,840 stored edges, degree 485), CSR force/store median wall
cost is 24.59/19.06 ms Warp and 6.74/7.14 ms native. Four chunks cost
7.23/7.64 ms native: about 7% chunk overhead, retained as a regression against
CSR. CPU 128² four-thread CSR force/store is 187.30/186.20 ms Warp and
17.92/20.35 ms native. Timings include outputs, allocation and public dispatch.
Policies are recorded in raw metadata; these are initial fixed policies.

The non-isentropic smooth-shear GPU fixture fails retained pair-vector parity
for six of 381 million components, across every layout; force outputs pass.
Its near-zero estimated pair-work sign makes the entropy split sensitive to
roundoff. It remains unqualified, with the failed bound unchanged. The separate
isentropic fixture passes the same bound; it does not replace that failure.
The first isolated chunk setup also exposed different search row orders;
retained fixed-list runs upload the same CSR order before timing.

## IISPH pressure maps and shared derivative precision

All seven IISPH pressure/wall/contact/gravity maps now use module-owned native
CPU/CUDA row interactions. They retain the fluid/wall masks, normalization,
contact interpolation denominator, global query identity and the original
post-sum order. The coupled diagonal matches an independent dense linear map.
Explicit tensor roles preserve global references under 1/2/4 owned chunks;
wide CSR offsets/IDs and unused prefixes are covered. New neighborhood
primals reject derivatives explicitly rather than executing Warp implicitly.

The 20 family checks pass CPU/CUDA and FP64 CPU. Existing chunked projection
checks pass 31 CPU and CUDA cases, including accepted stages, continuation,
restart and allocation-failure handling (five derivative cases excluded).
Projection/routing passes 153 CPU checks with ten existing skips and two
explicit derivative exclusions. A native-core-selected combined run passes
193 checks with one unchanged uniform-transport failure: max 2.2769e-5 against
2e-5. The identical residual occurs with Warp frontend kernels and in the
frozen pre-IISPH core/frontend control; the all-Warp control passes. This
pre-existing native-core precision limitation remains unqualified and recorded.

The conversion also exposed a separate FP32 dense-Jacobi failure, 5.44e-5
against 2e-5, from cancellation in native Wendland4's product-rule derivative.
Paired core `329eb4f` evaluates the same derivative polynomials in factored
form, preserving the complete RadialJet chain rule. All 16 dense-Jacobi CPU
cases now pass unchanged bounds. Core checks pass 21 CPU/21 CUDA kernel cases
and seven CUDA reverse-family cases; the converted frontend suite passes
405 CPU (four skips) and 409 CUDA checks. HIP gfx942 compilation passes the
projection unit and updated shared kernel headers, compile-only. Prior frozen
performance measurements keep their original math/source hashes.

## Incompressible wall moments and complete surface detection

Alpha and both wall-moment variants now use native row interactions. The wall
moment retains minimum-image displacement, apparent-volume/density weighting
and query CRK value correction. Alpha retains its separate squared gradient sum
and fluid-only pair-reaction sum. The historical grid alpha squares each cell's
partial sum separately: converting that path to one CSR sum would change its
method. Explicit native alpha therefore requires CSR/owned rows and rejects
that unqualified grid mode. The production DFSPH pressure-boundary route supplies
explicit rows. Twenty-six operator checks pass CPU/CUDA and FP64 CPU.

All ten surface decorators are converted: Barecasco cover/cone, two-pass detector,
dilation, Maronne and nearest-surface normal. Separate legacy distance floors,
Maronne packing ratio times kernel scale, unclamped detector acos, strict nearest
winner/ties and not-found/query-normal fallbacks are retained. Ordered scalar
GPU rows preserve strict branch selection; owned fields use global self indices.
Sixteen operator checks pass CPU/CUDA and FP64 CPU, including independent dense
cover/cone/dilation/nearest equations and 1/2/4 chunks. Twenty-four existing
wall-pressure and stage-mask CPU checks pass with native selection. New
neighborhood primals reject derivatives explicitly; no tolerance was relaxed.

## Godunov, Gaussian density and Inutsuka pair family

All three kernels now use native CPU/CUDA interactions. Shared native frontend
Riemann solvers, pair-ratio reconstruction and one-dimensional state increments
preserve the two distinct methods. Inutsuka retains truncated symmetric Gaussian
density/gradient, cubic/linear volume moments, sign fallback, interface clamp,
shock switch and the time-centered energy velocity. Simplified Godunov retains
its original per-side density force. Wide offsets, global self identity and
1/2/4 owned rows retain their roles. Explicit native calls require CSR/owned
rows; the legacy grid's candidate ranges for Gaussian tails are unqualified
and reject rather than silently dropping tail contributions.

Thirty-eight new operator checks pass CPU/CUDA, covering all six solvers,
all four state limiters, dimensions, order, Gaussian equation, width/prefix and
owned-row roles. Thirty existing CPU conservation/Sod checks pass, including
their strict FP64 child controls. An initial random Inutsuka probe incorrectly
paired a compact density with a Gaussian gradient and failed HLLC parity;
feeding a zero Gaussian density into live references also produced NaNs in
both controls. Both failed probes remain evidence. The maintained fixture
pairs the Gaussian density and its own gradient as required by the production
method, at unchanged bounds. Neighborhood derivatives reject explicitly.

## Material EOS and Morton key primals

Material EOS now has a native pointwise primal for all four authoritative
sources. Invalid IDs/densities and negative source behavior retain NaNs and
signed pressure as before. The existing Torch reverse/JVP path is preserved.
Morton keys now use native CPU/CUDA bit interleaving followed by stable Torch
sorting; continuation, permutation adoption and accepted-state finalization are
unchanged. Coordinates clamp before integer conversion to keep open-axis cells
bounded for finite coordinates outside the int32 intermediate range.

Thirteen new CPU/CUDA checks cover invalid material states, all four EOS sources,
independent 1/2/3D Morton interleaving and rejection of every Warp launch in
these selected primals. Existing EOS CUDA graph/current-stream checks pass.
Existing CPU primal layout/UID/restart checks pass; the frontend reverse-force
cases remain explicitly unsupported and are excluded from primal qualification.

## Large matched accepted-step measurement

Frozen frontend `7af0f9c` / core `cdac0f0`, research `6816c1c`, Warp 1.19, FP32,
Wendland4, n_h=4, input order, gamma=1.4, sound speed=1, dt ceiling=1e-4,
three-dimensional driven turbulence from rest. Each layout has three fresh
uninstrumented controls, five warmups, ten accepted steps, and a separate stage
profile. The adaptive case's actual accepted-time contract is retained.

| 128³ layout | Warp frontend mean ms/step | Native frontend mean ms/step |
| --- | ---: | ---: |
| Wide CSR | unsupported compatible-work extent | 389.61 |
| 1 chunk | unsupported compatible-work extent | 393.24 |
| 2 chunks | 935.56 | 391.39 |
| 4 chunks | 938.93 | 393.64 |

Every initial/accepted/final UID-ordered field in all 24 controls/profile runs
passes the maintained 2e-4 bound; the largest scaled error is 4.77e-7. This
also checks matched instrumented versus uninstrumented states. Candidate degree
is 515 in this trajectory (the separate fixed-list isentropic run has degree
485). Source archives, prebuilt binary hashes, physical settings, actual stage
dispatch, exclusive attribution and raw timings are retained in phase6 evidence.
These are mixed global solver routes. Compilation and snapshot export are
outside completed accepted-step timings. Prior source-pinned results are not
relabelled as post-Wendland4-factoring measurements.

## Pressure-volume SPH and prepared native dispatch

Both PESPH passes now use native CPU/CUDA traversal: the shared number/weighted/
mass sums and support derivatives, then conservative per-side pressure force
and conjugate work. Both entropy/energy variants retain their closure, grad-h,
self inclusion/exclusion and stage-local authoritative fields. The support
slope reuses the qualified adaptive-support implementation. Kinds/direction
remain intentionally ignored, matching the original pair model.

Existing independent dense sums, finite-difference support derivatives,
variational force, momentum/energy conservation, integrator lifecycle and
1/2/4-style bounded rows pass unchanged bounds on CPU/CUDA and FP64 CPU.
Eight flat/chunk/prepared cases pass bitwise on both devices. The first prepared
attempt failed because the shared launcher treated native output descriptors as
Warp dtypes. The paired core fix dispatches native records before Warp argument/
output conversion and creates Warp views only for actual Warp kernels; its
existing chunk/owned-field suite passes 73 CPU (one skip) and 76 CUDA checks.
Native neighborhood derivatives remain explicitly unsupported, with two
operator-autograd cases excluded. HIP gfx942 compilation passes, compile-only.

## Bounded utility and reconstruction diagnostics

Positive-kernel neighbor counts and scalar/vector/matrix sums now use native
rows. Distribution nearest distance/count and reconstruction mean-phi also use
bounded reductions; native diagnostics no longer expand or flatten pair arrays.
Query/reference masks, strict self identity and empty-row infinities retain their
policies. The pair limiter factor is shared with viscosity and Godunov instead
of introducing a third implementation. Full CSR and 1/2/4 chunks use wide
edge addressing and global reference fields. Integer counts remain exact.

Twenty-five family checks pass CPU/CUDA and FP64 CPU, including independent
nearest/count equations, ranks, corrections, masks and owned-row roles. The
shared viscosity/Godunov/utility matrix passes all 148 CUDA checks. An existing
Warp diagnostic passed Python float32 scalars to its FP64 signature; typed
scalar_t arguments fix that reference interface, with the original failure
retained. No tolerance changed. Neighborhood AD rejects explicitly.

Factored Wendland4 improves the frozen single-thread meshless measurements:
MFV native 275.89→206.72 ms versus Warp 175.09 ms; MFM 462.57→324.97 ms versus
Warp 319.23 ms. Remaining regressions are 18% MFV and 1.8% MFM. This one-file
patch experiment keeps the original phase3 source pair, physical settings,
compiler flags and policies, with the qualified W4 header from core `329eb4f`.
Three fresh controls per backend and separate stages pass every accepted-state
comparison at the unchanged 2e-4 bound. Raw failures and old timings remain.

## Liu ghost matrices and modified dynamic boundary shift

Both scalar/tiled alternatives now route through native CPU/CUDA interactions.
Liu retains independently supplied query positions, the reference-support kernel,
query correction prefix, apparent volumes, covariance orientation, shape of the
augmented linear system, and Shepard output taken from matrix[0,0]. Native
partial queries borrow the matching CSR/correction prefix. Automatic topology
uses scatter reach to cover the reference-support law.

Liu first-order AD is now complete (7 November): scalar/weighted native reverse
and native JVP cover observation/source geometry, source supports, mass/density
or supplied volumes, CRK coefficients and renormalization. Focused FP64 CPU
77 / GPU 80 pass, plus FP32 routine CPU 34 / GPU 36; CUDA skips apply only on
CPU. Six owner-covering actual reverse/forward gradchecks per device, the
conditioned public MLS solve, borrowed grids and three captures qualify.
Native adds JVP to the reference's detached first-reverse contract. General
functional transforms, higher products and shared row-chunk AD are not claimed.
See [the maintained focused selections](native_test_selection.md).

MDBC first-order AD is complete (7 November): FP64 CPU 75 / GPU 78 and
FP32 routine CPU 39 / GPU 41 pass, with CUDA-only skips on CPU. Six actual
reverse/forward gradchecks per device, exact contact clamp ties, all kernel
gates, signed/tilted reflection, public post-step impulse reverse, sparse and
aliased storage and three captures qualify. Reverse retains inherited nonfinite
zero-adjoint replay. Native adds a first-order JVP; at pathological inactive
gates its extension returns the piecewise zero tangent, while Warp has no JVP.
Absent unused densities are handled without native replay loads. No general
functional/higher or row-chunk AD claim is implied. The latest focused Liu
routine now retains all small boundary regressions: CPU 41 + 2 skips / GPU 43.

The no-penetration response retains signed wall gap, normalized ghost offset,
tilted-vector reflection, contact ramp and the post-sum contact average. An
initial native attempt missed that final average; the parity failure is retained.
Ten family checks pass CPU/CUDA and FP64 CPU, including independent dense Liu
and tilted-reflection equations and 1/2/4 chunks. Two additional partial-query /
wide-addressing checks pass CPU/CUDA; Warp controls use their configured ABI
before native independently selects int32/int64 widths. The 3D Warp reference
needed vec4/mat4 zero prototypes from output elements; its former compile
failure remains retained. Neighborhood AD rejects explicitly. HIP compilation
passes the numerical units, compile-only.

## Complete ACSPH residual and named reference family

The nonlinear JST sensor and fused divergence/pressure/viscosity/acoustic sums
now have native CPU/CUDA implementations for all six pressure policies and
applicable dimensions. The seven named 2D reference kernels also use native
rows: wall closures, moments, residual, surface fields/cone/vicinity, and external
shift/transport. They preserve source-cell stencils, strict branch policies,
wall tangential/normal velocities, prior/frozen channels, ghost exclusions,
nonlinear support-quality solve, separate dual-time clocks and the original
cohesion/collision/cap/pressure guards. Core SmallVector/SmallMatrix, radial
kernels, regularization and traversal are reused. Reference GPU rows preserve
ordered serial reductions; generic sums use 32 cooperative lanes.

Twenty-four new family checks pass CPU, CUDA and FP64 CPU. Existing named
reference checks pass 18 CPU/CUDA cases. The broader CPU primal stage, BDF,
conservation, shifting and motion checks pass 136 cases; FP64 focused checks
pass 56. Two cases remain outside that gate: native neighborhood adjoints reject
explicitly, and an unchanged wall/no-wall no-op check fails its 1e-6 bound with
both Warp and native frontend kernels over native core. That failure is retained;
no tolerance or wall method changed. Current-stream graph replay for generic
ACSPH, boundary and utility calls passes on CUDA with changed authoritative
inputs. All 29 frontend numerical GPU units plus both shared meshless units
compile for HIP gfx942; no AMD runtime or installed HIP wheel is claimed.

## Complete operator and installed-package qualification

The final numerical source pins are frontend `148551f` and core `1700e1c`.
The AST audit accounts for all 100 kernel definitions in 65 files and 179 Warp
function definitions in 76 files, including factories and non-`wp_` filenames.
The inventory retains source hashes and conservative reachable-helper edges.
The definitions retain explicit Warp reference routes; backend defaults are
unchanged. This is complete audited primal coverage, with explicit unsupported
neighborhood derivative and legacy-grid modes as documented above.

The complete operator/compatibility/launch suite passes 559 CPU cases with five
CUDA-only skips. CUDA passes all 564 cases in FP32 and all 564 in FP64. Installed
frontend/core portable CMake CPU wheels, both restricted to prebuilt loading,
pass the same 559 cases. The installed CMake CUDA frontend wheel paired with the
qualified core development-JIT GPU library snapshot passes all 564 FP32 cases
and 59 selected independent/dense/width FP64 oracles. That GPU core artifact is
not a separately built core CMake CUDA wheel. All binaries, source archives,
compiler flags and SHA-256 manifests are retained under `sources/complete-r14`
and `sources/core-portable-cpu-r15` in the external evidence directory.
HIP gfx942 compilation passes all 29 frontend and two shared meshless GPU units;
no AMD device was available, so HIP remains compile-only.

Prepared native public calls also pass real sparse CUDA allocations above 2^31
in both precisions without creating Warp tensor views. FP64 peak allocation is
60,129,564,672 bytes; the largest flattened work element is 6,442,450,958.
This sparse check is separate from the realistic 128³ fixed-list measurement:
1,017,118,720 live edges, mean degree 485 and identical isentropic W4 physics.
Final native CSR/1/2/4-chunk force medians are 53.17/53.25/53.59/53.94 ms;
compatible work costs 57.50/57.93/58.18/58.67 ms. Matched Warp force costs
183.60/184.25/185.52/187.21 ms; Warp work is extent-limited for CSR/one chunk
and costs 150.69/158.08 ms for two/four chunks. Seven five-call repetitions
exclude compilation and record actual dispatch and policies. All isentropic
force/work comparisons pass the unchanged bounds. The final non-isentropic
64³ rerun still fails the same six near-zero entropy-sign work components for
CSR and 1/2/4 chunks; it remains unqualified. The initial final-source probe's
incorrect one-chunk Warp storage declaration is also retained separately.

Matched final-source CPU accepted steps, with three fresh repetitions and
separate exclusive stage runs, pass every saved initial/accepted/final field
and exact final-time comparison at the existing 2e-4 bound. At 128², one-thread
median step costs (Warp → native, ms) are CRKSPH 1228.03 → 637.46, deltaSPH
346.62 → 338.67, MFM 319.41 → 330.84 and MFV 175.67 → 197.68. The two meshless
single-thread regressions remain recorded. Four-thread medians are respectively
1280.07 → 180.91, 328.97 → 89.24, 489.07 → 89.76 and 258.44 → 53.15.
Raw slower repetitions and means remain available; these medians are not claims
of uniform per-step latency. Search/controller execution and actual dispatch
remain separately attributed. Index-width performance tuning is deferred.

The final frozen-pair GPU accepted-step medians (Warp → native frontend, ms)
are CRKSPH 512² 20.046 → 8.729, deltaSPH 512² 7.731 → 4.878, MFM 256²
6.872 → 3.121 and MFV 256² 3.956 → 1.759. Three fresh repetitions and separate
exclusive stage runs pass every saved field at 2e-4 and exact final times;
maximum scaled field error is 2.30e-5. Actual stage dispatch observes no Warp
launches for MFM/MFV numerical steps with their Torch controller. CRK/delta
remain mixed because the selected legacy core Verlet cache validity interface
still launches `_validityReduce`/`_validityDecide`; their converted frontend
forces, work and moments dispatch native. This classification is retained in
individual result records and must not be replaced by selector-only claims.

A subsequent core audit also widens borrowed CSR lane increments, matching the
typed CSR fix. The original boundary fails UBSan; typed/borrowed CPU checks and
a minimal real CUDA boundary traversal pass after the correction. Frozen
performance and package artifacts above retain their original `1700e1c` pin.

## CPU thread control and refreshed package evidence

The later borrowed-CSR count-boundary fix is core `70276cf`. Refreshed frontend
CMake CPU/CUDA wheel dependency metadata matches it; the frontend CUDA shared
library is byte-identical to the earlier fully qualified artifact. The new
frozen source/binary pair (`sources/complete-r18`) records frontend `04125a4`
and core `70276cf`. Strict prebuilt CPU packages pass the complete suite in
both FP32 and FP64: 559 passed, five CUDA-only skips in each. The earlier
`complete-r14` artifacts and qualification are preserved separately.

A dedicated CPU repeat with builds and GPU work idle still showed four-thread
variation. Subsequent matched four-thread runs set OMP/MKL/OpenBLAS startup
thread limits to four before imports, retaining affinity 0/1/4/5 and the same
physical settings/source binaries. Isolated public native CRK calls observe
four participating CPU thread IDs; all three capped probes have process-CPU /
wall-time ratios about four. This measures participation, not per-instruction
profiling. It does not imply uniform latency in all solver families.

The preferred one-thread results are the dedicated quiet campaign. Median
Warp/native steps (ms) are CRKSPH 1228.21/636.55, deltaSPH 345.63/338.45,
MFM 318.83/331.58 and MFV 175.04/197.78. MFM/MFV regress by 4.0%/13.0%.
The capped four-thread campaign reports both median and mean across all raw
samples; three fresh repetitions and separate stage runs pass every saved
state at 2e-4 and exact final times:

| Scheme, 128² | Median Warp/native ms | Mean Warp/native ms |
| --- | ---: | ---: |
| CRKSPH | 1261.61 / 178.86 | 1245.75 / 191.83 |
| deltaSPH | 324.18 / 88.70 | 326.13 / 95.01 |
| MFM | 518.34 / 89.01 | 525.17 / 191.67 |
| MFV | 234.07 / 52.76 | 254.31 / 106.91 |

Meshless still has slow native run medians near 394 ms MFM and 211 ms MFV,
even with startup caps. All such runs remain included; the faster medians
must not be presented as a uniform speed guarantee. Earlier uncapped campaigns
and the incompatible CPU-only selector attempt against a GPU-capable artifact
remain separate evidence. The final native pair physics and all comparison
bounds are unchanged. Raw records live under `measurements/final-operators-*`
and `measurements/cpu-thread-participation-r18` in the evidence workspace.

## Final runtime gates and long TGV precision qualification

The refreshed `complete-r18` pair passes all 564 CUDA cases in each of FP32 and
FP64, in addition to 559 CPU cases (five device skips) in each precision. Both
devices pass 130 focused core corrected/geometry/product derivative checks after
the borrowed-CSR change. Real prepared wide allocations pass again in FP32 and
FP64. HIP also compiles both affected production derivative units: 29 frontend,
two shared meshless and two shared derivative GPU translation units are now
covered, compile-only. AMD runtime remains unqualified.

Fluid matrix replay retains historical outputs and physical declarations. Its
first TGV deltaSPH row has a historical step-cost regression (7.86 ms versus
3.60 ms). A same-source Warp-frontend/native-core control costs 9.44 ms, so the
frontend conversion improves that current route while the broader historical
regression remains. This is separate from the matched W4 speedups above. The
fresh ACSPH TGV row completes at 36.4 ms versus 518 ms historically; the first
attempt failed only because harness metadata assumed `diffusionParams` on
ACSPH. The maintained harness now reads ACSPH's own viscosity configuration;
no physical setting changed and the original error is preserved.

Long FP32 TGV fields do move. Native/Warp initialization can differ by 6.2e-5
in position after sampling. The actual W2 production route passes a ten-step
comparison at the original 2e-4 field bound and identical clocks. A separate
full t=5 replay from bitwise-identical saved accepted t=0 fields still fails
that bound: scaled errors are 2.28e-4 position, 4.69e-3 velocity and 5.08e-3
pressure. IDs, mass, support and clocks match. It remains unqualified for long
FP32 pointwise parity; bulk-energy agreement does not replace this failure.

The same identical-state experiment in FP64 reaches t=5 with a maximum scaled
field difference of 1.60e-11 and identical clocks/IDs. Its reference fields are
explicitly cast to FP64 before initial conditions, and derived topology/stage
caches are reset before integration. This supports precision sensitivity as the
explanation rather than an equation mismatch; it does not supersede the FP32
failure or relax its bound. Both full comparisons and the ten-step control are
retained under `matrix/fluid-tgv-*` in the external evidence workspace.
The final non-isentropic CRK rerun reports six mismatches in its first failing
bounded work block; the earlier full-array checkpoint counted six overall.
No complete mismatch count is inferred from the final short-circuiting check.

## Coverage ledger

The source audit finds **100 kernel decorators in 65 files**, plus 179 decorated
helpers across 76 files. It includes nested factories and files without `wp_`
names. The retained AST graph records source hashes, conservative transitive
helper matches and unresolved/core calls explicitly; it is not a claim of dynamic
reachability proof. The active force/work and meshless factories were reviewed
against their production call sites. All existing Warp definitions are retained.

The CRK, delta, meshless, support, shifting, CompSPH, dissipation, shock, IISPH, incompressible wall, surface, Godunov pointwise, PESPH, utility/diagnostic, boundary and ACSPH increments convert all 100 kernel source definitions through native
adapters (including scalar/tiled alternatives). The table counts definitions,
not instantiated kernels or API calls. Every table row now has a native numerical route. Explicitly unqualified
legacy grid modes and derivatives are listed above; source-definition coverage
is distinct from full execution-mode or solver qualification.

| Source under `src/warpSPH/` | Kernels | Converted custom family |
| --- | ---: | --- |
| `evaluation/layout.py` | 1 | Native Morton keys |
| `modules/adaptiveSupport/owenHermite.py` | 1 | Adaptive support |
| `modules/adaptiveSupport/wp_materialPsi.py` | 2 | Adaptive support |
| `modules/adaptiveSupport/wp_omega.py` | 1 | Adaptive support |
| `modules/adaptiveSupport/wp_psi.py` | 1 | Adaptive support |
| `modules/adaptiveSupport/wp_psi0.py` | 2 | Adaptive support |
| `modules/artificialCompressible/dyngpusphOperators.py` | 3 | ACSPH residual / named reference family |
| `modules/artificialCompressible/dyngpusphShifting.py` | 4 | ACSPH residual / named reference family |
| `modules/artificialCompressible/wp_jstSwitch.py` | 1 | ACSPH residual / named reference family |
| `modules/artificialCompressible/wp_residual.py` | 2 | ACSPH residual / named reference family |
| `modules/compSPH/accel.py` | 2 | CompSPH / shared pair viscosity |
| `modules/compSPH/balance.py` | 2 | CRK / compatible work |
| `modules/compSPH/dudt.py` | 2 | CompSPH / shared pair viscosity |
| `modules/compSPH/work.py` | 1 | CompSPH / shared pair viscosity |
| `modules/compSPH/workReduction.py` | 3 | CRK / compatible work |
| `modules/crk/accel.py` | 2 | CRK / compatible work |
| `modules/crk/dudt.py` | 2 | CRK / compatible work |
| `modules/crk/materialDensity.py` | 2 | CRK / compatible work |
| `modules/crk/terms.py` | 1 | CRK / compatible work |
| `modules/crk/work.py` | 2 | CRK / compatible work |
| `modules/deltaSPH/updates.py` | 2 | Delta / pressure |
| `modules/deltaSPH/wp_densityDelta.py` | 2 | Delta / pressure |
| `modules/deltaSPH/wp_viscosityDelta.py` | 2 | Delta / pressure |
| `modules/diagnostics/distribution.py` | 1 | Bounded distribution diagnostics |
| `modules/dissipation/wp_conductivity.py` | 1 | Dissipation / reconstruction |
| `modules/dissipation/wp_diffusion.py` | 1 | Dissipation / reconstruction |
| `modules/dissipation/wp_dissipation.py` | 1 | Dissipation / reconstruction |
| `modules/eos/conserved.py` | 1 | Meshless / core reuse |
| `modules/eos/materials.py` | 1 | Material EOS |
| `modules/godunov/wp_gsph.py` | 1 | Godunov / Inutsuka |
| `modules/godunov/wp_inutsuka.py` | 2 | Godunov / Inutsuka |
| `modules/iisph/wp_contactPressureDiagonal.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_densityRate.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_gradientSum.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_pressureAcceleration.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_pressureDiagonal.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_sampledGravity.py` | 1 | IISPH pressure family |
| `modules/iisph/wp_wallGradient.py` | 1 | IISPH pressure family |
| `modules/incompressible/wp_alpha.py` | 1 | Incompressible wall / diagonal |
| `modules/incompressible/wp_wallMoment.py` | 2 | Incompressible wall / diagonal |
| `modules/liu/wp_mat.py` | 2 | Liu ghost interpolation |
| `modules/mdbc/wp_nopenshift.py` | 2 | Modified dynamic boundary shift |
| `modules/meshless/flux.py` | 1 | Meshless / core reuse |
| `modules/meshless/primitives.py` | 1 | Meshless / core reuse |
| `modules/pesph/operators.py` | 2 | Pressure-volume SPH |
| `modules/pressure/wp_perSidePressure.py` | 1 | Delta / pressure |
| `modules/pressure/wp_surfaceAware.py` | 2 | Delta / pressure |
| `modules/reconstruction/diagnostics.py` | 1 | Bounded reconstruction diagnostics |
| `modules/reconstruction/meshless.py` | 1 | Meshless / core reuse |
| `modules/shifting/wp_deltaShiftRaw.py` | 2 | Shifting |
| `modules/shifting/wp_implicitShifting.py` | 1 | Shifting |
| `modules/shifting/wp_michelUChar.py` | 1 | Shifting |
| `modules/shockCapturing/ReadHayfield2012/kernels.py` | 2 | Shock detector family |
| `modules/shockCapturing/Wadsley2017/kernels.py` | 2 | Shock detector family |
| `modules/shockCapturing/wp_computeM.py` | 1 | Shock detector family |
| `modules/shockCapturing/wp_vsig.py` | 1 | Shock detector family |
| `modules/surfaceDetection/wp_barecasco.py` | 2 | Surface detection |
| `modules/surfaceDetection/wp_barecascoCone.py` | 2 | Surface detection |
| `modules/surfaceDetection/wp_barecascoCover.py` | 2 | Surface detection |
| `modules/surfaceDetection/wp_dilate.py` | 2 | Surface detection |
| `modules/surfaceDetection/wp_maronne.py` | 1 | Surface detection |
| `modules/surfaceDetection/wp_nearestSurfaceNormal.py` | 1 | Surface detection |
| `modules/util/wp_numNeighbors.py` | 2 | Bounded utility reductions |
| `modules/util/wp_sum.py` | 1 | Bounded utility reductions |
| `sample/wp_deltaShift.py` | 2 | Shifting |

## Reproduction and retained evidence

Run focused tests with the active frontend/core source roots on `PYTHONPATH`:

```bash
python -m pytest tests/test_nativeCRKOperators.py
WARPSPH_FRONTEND_OPERATORS=native python -m pytest tests/test_crkSharedWork.py -k 'not differentiable_external_force'
WARPSPH_TEST_DEVICE=cuda python -m pytest tests/test_nativeCRKOperators.py
```

The paired core benchmark accepts `--frontend-operators warp|native`; its stage
instrumenter includes `warpsph_frontend` completed calls in exclusive attribution.
Ordinary controls and instrumented steps remain separate. Reproduction campaign
sources live in the external research Git repository under
`experiments/frontend-operators`. Raw evidence, failed attempts, source/runtime
pins and compile logs live outside both source repositories at
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/native-frontend-operators-20261103`.
The Isambard run remains stopped and has not been accessed.

## Deadline handoff and physical matrix qualification

The authorized GPU session stopped at 08:00 UTC on 2026-11-04. The fluid matrix
was replayed in declared row order before compressible; no physical duration,
resolution, tolerance or alarm was shortened to increase coverage. Selected
fluid status counts are `{"completed": 32, "failed": 2, "pending": 45, "session-deadline": 1, "unsupported": 25}`; compressible counts are `{"pending": 142, "unsupported": 8}`.
The external `matrix/continuation-status-r18.json` lists every remaining row,
selected attempt, frozen compiled pair and source head. A budget-interrupted
row requires replay: partial diagnostics are not a restart checkpoint.

Completed execution is distinct from field parity. Among the completed fluid
rows, 2 pass the original 2e-4 endpoint gate, 27 fail and 3 lack a
comparable endpoint. 4 initial comparisons fail their unchanged gate.
Historical replays include broader source/runtime changes; these failures do
not replace same-source operator checks and must not be described as unchanged
results. All observed frontend numerical calls dispatch natively, while the
complete solvers remain mixed Warp/native. Timings and every failed attempt
remain in the external selected JSON/CSV and per-row evidence.

Hydrostatic particle-wall ACSPH stops at t=2.93729 before t=4 on the velocity
alarm. Its historical run also fails, but used a different 100x versus current
20x stop policy; this is not a matched failure-parity claim. Analytic-wall
Taylor-Couette deltaSPH becomes nonfinite at step 324, t=0.0648 before t=25.
Current matrix-harness Warp/frontend controls also fail (overflow/allocation
errors), whereas dedicated-runner all-Warp controls at original 00061ed/2f9fc64
and current frozen 04125a4/70276cf both pass 500 steps, with identical recorded
times, maximum velocities and minimum densities. This narrows investigation to
behavior exercised by the matrix harness; native full-row qualification is
still unresolved. No timestep, alarm, tolerance or numerical method was tuned
to bypass these failures. The original AC metadata error and successful retry
remain separately retained.

The Isambard run was not started or resumed. HIP coverage is compile-only;
long FP32 pointwise parity, non-isentropic CRK cancellation-sensitive work,
legacy unsupported grid modes and neighborhood AD retain the limits above.

## Time-resolved common-state TGV comparison — 2026-11-04

A fresh 256² CUDA FP32 replay records 325 accepted states from t=0 to t=5
for native frontend/native core, same-source Warp frontend/native core, and
original-checkpoint 00061ed/2f9fc64 all-Warp. All initial saved fields are
bitwise equal; all sampled clocks and UIDs match exactly. Each run takes 3,222
accepted steps. Recording costs are excluded from performance claims.

At t=5, native versus the same-source Warp control differs by 1.286e-7 in
relative total kinetic energy, 1.771e-5 in spatial velocity relative L2, and
1.803e-7 in shell-energy spectrum relative L1. UID velocity vector RMS is
4.542e-5 while the maximum component is 4.686e-3; 167/65,536 particles exceed
the unchanged 2e-4 component gate. Periodic position RMS is 2.766e-5 and the
maximum vector separation is 2.456e-3, about 0.100 particle spacings. Long FP32
pointwise parity remains unqualified despite close statistical agreement.

All three normalized final kinetic energies are approximately 0.8136754,
versus analytic exp(-0.2)=0.8187308; fits over t=0.2..5 give nu_eff=0.0103394
for prescribed nu=0.01. This shared decay bias is much larger than the backend
difference. Spectra use both velocity components on a common 128² periodic,
volume-weighted CIC grid with no window or empty-cell filling. Parseval
residual is at most 1.12e-16; 64²/128²/256² resolution checks are retained.
At t=5, relative L1 discrepancy within k>=8 is 0.0660%; that tail holds only
7.365e-6 of total grid kinetic energy.

Remote-rendered videos initially exposed a viewer metadata bug: stored
unwrapped positions were drawn because the 2D renderer ignored per-frame
periodic bounds. Remote commit 531547e fixes the renderer and service analysis
precedence; 135 viewer tests pass with one existing skip, plus type checks and
a production build. Corrected videos use identical periodic bounds, camera,
colors and timestamps. Earlier unwrapped videos remain failed rendering
evidence. Solver records and statistical analysis were not modified by the fix.

Evidence, recordings, videos, time-series CSVs and figures live outside Git at
`warpSPHDevelopment/remote/tgv-native-port-20261104/`; reproduction scripts are
research commit 0ead158 under `experiments/frontend-operators/tgv-remote-review-20261104`.
The Isambard run remains stopped.

## Historical derived scene metrics — 2026-11-04

The established fluid-matrix analyzer was rerun on independent copies of both
old and selected native diagnostic series. Thirty of the 32 completed native
rows have completed, matching old endpoints; four wedge pairs retain their
changed-initial-field qualification. All 60 paired summaries reproduce the
retained metrics without disagreements. Original input hashes are unchanged.
The report contains 577 scalar comparisons and 21 fully observed pressure
estimator/impact-window comparisons, using the existing tail, fit, extrema,
roundoff-endpoint exclusion and 10 ms smoothing definitions.

Shear fitted viscosity changes by less than 4.85e-6 percent. Delta/Sun vortex
energy ratios change by less than 0.085 percent, while ACSPH decaying vortices
changes by -4.29 percent. Hydrostatic pressure-slope ratios change by -0.219 to
+0.0863 percent across the nine comparable rows. Impact diagnostics move more:
Marrone final kinetic energy changes by -7.28 to +6.41 percent, sloshing by
+0.901 to +9.76 percent, and matched smoothed sloshing Sensor-1 pressure peaks
by -11.3 to +25.9 percent, with peak-time shifts up to 70 ms.

IISPH particle-wall pressure jitter rises from 4.407e-5 to 0.01430, and DFSPH
predictor analytic-wall jitter from 4.972e-5 to 0.01536 simulation pressure
units, approximately 0.584 and 0.625 percent of their respective new tail mean
pressures. DFSPH particle-wall CD caps increase from 16 to 1,528. These remain
recorded behavior differences despite close mean pressure slopes. Both sides
retain zero recorded mass drift for every paired row.

This historical comparison includes wider source/runtime changes and mixed
execution; it does not isolate frontend attribution or supersede pointwise
failures. Unfinished old/native rows have no final-metric parity claim. No
completed native compressible trajectories exist in the preceding sweep, so
its 142 pending and eight unsupported rows remain explicit. No new simulation,
method/tolerance change, or Isambard continuation was needed for this analysis.
External evidence is under
`warpSPHDevelopment/core/experiments/native-frontend-derived-20261104/`, including
`REPORT.md`, searchable `comparison.html`, paired CSVs, source hashes and figures.
Reproduction scripts are retained in research commit `3e88705` under
`experiments/frontend-operators/derived-scene-metrics-20261104`.

## Marrone backend isolation — 2026-11-04

Three CUDA FP32 deltaSPH particle-wall controls use the same frozen
04125a4/70276cf pair and bitwise-identical accepted initial fields. All reach
t=2.45 in 18,328 accepted steps with 18,329 identical diagnostic clocks and
zero mass drift. All-Warp exactly reproduces the historical endpoint fields;
both-native exactly reproduces the preceding native endpoint. Core-only
selects native core operators with a Warp frontend; native selections retain
Warp search/control paths and mixed-execution qualification.

Final fluid kinetic energies are 0.4031878904 all-Warp, 0.4157875799 core-only
(+3.125 percent), and 0.4170806763 both-native (+3.446 percent). Whole-run
maximum penetration depths are 0.223544, 0.155842 and 0.702262 particle spacings.
Only both-native crosses the half-spacing count threshold, first at t=2.3873504;
the next saved state identifies UID 2037 at the upper-left corner. Endpoint
energy changes are not an additive attribution: transient energy differences
are larger and the trajectories separate.

The first traced core intermediates differ inside English2025 wall-density
stage 03: Shepard sums M and Sq differ by at most 2.384e-7 at t=0, but cancel
in the uniform-density ratio. At the first half-step, the ratio produces a
2.384e-7 wall-density difference, a 5.336e-4 cloned-pressure difference, and
a maximum fluid pressure-acceleration difference of 0.005485 near the floor.
The first accepted velocity difference is 7.332e-7, already present before
the no-penetration impulse in finalization. Core-only first exceeds 0.01 percent
energy difference at t=0.810488 and one percent at t=1.372737.

The first frontend intermediate difference is density diffusion at t=0,
5.588e-9; its first accepted velocity difference is 1.455e-10 versus core-only.
Both-native first exceeds one percent energy difference versus all-Warp at
t=1.445725. Initial surface classifications match. Large initial normal changes
occur only on bulk rows with nearly zero gradients; maximum normal difference
on the expanded surface mask is 3.086e-6.

Separate eager five-step traces reproduce every accepted particle field of
the corresponding full controls bit-for-bit. Full-run graph policy is unchanged;
both-native uses the existing eager fallback for a variable-sized native radius
query. No tolerance, timestep, method, or contact arithmetic was changed.
Original pointwise failures remain explicit. This localizes an initial
roundoff-amplification path, without proving a unique cause for all late drift.
Evidence, stage/UID histories and scientific figures are retained externally at
`warpSPHDevelopment/core/experiments/marrone-backend-isolation-20261104/`.
Reproduction scripts are retained in research commit `7ebde9d`, under
`experiments/frontend-operators/marrone-backend-isolation-20261104`.
The Isambard run remains stopped.

## Kind masks and Liu observation queries — 2026-11-04

The all-Warp Marrone control above is a fresh simulation, not reused historical
output. A subsequent same-state audit found no kind-filter discrepancy in the
tested core or Liu paths. CPU and CUDA each pass 240 mixed-kind core cases
(all 15 directions, interpolation/density/gradient/covariance, Gather and
SuperSymmetric support, native int32/int64 CSR) plus six saved-state checks.
Changing excluded reference masses, densities and values by large finite
factors has exactly zero effect; rejected core query rows remain exactly zero.

Liu deliberately accepts every observation query in both Warp and native code;
its coordinates need not match the physical particle prefix. Its reference
iterator still applies the direction mask. Sixty synthetic cases per device
cover all directions, compacted independent observation positions, both native
CSR widths, and explicit volumes/renormalization. Forbidden-kind right-hand-side
contributions are exactly zero, poisoned excluded fields leave all four outputs
bitwise unchanged, and integer neighbor counts match Warp. The maintained
boundary suite adds a regression for this distinction and passes all 15 tests
on CPU and CUDA with existing tolerances.

At Marrone's initial and first half-step states, all 5,184 Liu ghost-query counts
and diagnostic full-fit acceptance masks agree exactly; 1,128 fits are accepted.
The CUDA full density-fit value differs by at most 1.431e-6 initially and
3.457e-6 at the half-step, with gradient differences up to 2.026e-4. These are
diagnostic fits: the actual English2025 wall stage consumes only Liu's exact
integer count and computes density from the separate core Shepard sums. The
observed initial divergence therefore remains in allowed-fluid arithmetic,
without establishing the cause of every later difference. This audit does not
qualify all frontend families, derivatives, chunk routes or HIP.

Raw results, logs, source/binary hashes and the audit report are retained at
`warpSPHDevelopment/core/experiments/native-kind-mask-audit-20261104/`;
reproduction scripts are under the matching `experiments/frontend-operators/`
directory in the external research repository, commit `e2cbd9b`. Numerical implementation,
backend defaults and failure tolerances are unchanged. Isambard remains stopped.

## Marrone interpolation isolation — 2026-11-04

The cumulative core ablation was stopped at the user's request after native
interpolation alone changed final fluid kinetic energy by -5.6741 percent.
Completed additions of covariance and gradient leave the transported fields
and energy bitwise identical to interpolation-only; auxiliary normals differ.
The all-four run was intentionally interrupted, and the other individual full
controls were not started. No automatic continuation is scheduled.

Fresh five-step call-site probes localize the first accepted difference to
English2025 wall-density interpolation: making only its SuperSymmetric gathers
native produces the same maximum fluid velocity difference, 7.3321e-7 at step 1.
Making only the Gather wall-velocity interpolation native produces 1.1369e-13
at step 1, with density, pressure and position exact through all five steps.
This identifies first onset; it does not attribute the entire late trajectory
to one call site.

A matched all-Warp control changes only core interpolation from the original
32-lane reduction to eight lanes. Every other operator and frontend policy is
unchanged, and actual dispatch contains zero native calls. All three controls
use identical accepted initial fields and reach t=2.45 in 18,328 steps with
18,329 identical clocks:

| Interpolation | Final fluid KE | Endpoint change | Energy-curve relative L2 | Max transient change |
|---|---:|---:|---:|---:|
| Warp, 32 lanes | 0.4031878904 | reference | reference | reference |
| Native, 8 lanes | 0.3803107249 | -5.6741% | 1.1870% | 14.5376% |
| Warp, 8 lanes | 0.3845350106 | -4.6263% | 2.2526% | 11.4285% |

All retain zero mass drift and no half-spacing penetration alarm. The original
Warp control reproduces the preceding fresh control's endpoint fields and
every accepted-step energy bitwise. Numerical methods and tolerances are
unchanged; the measured late differences remain explicit.

Isolated interpolation uses the original all-Warp initial and half-step states,
with 86,711 allowed fluid-to-ghost edges. At the half-step, native and Warp
single-edge M terms differ by at most 2.9802e-8 on 1,349 edges; unit/precomputed
volume controls retain those changed edges. FP64 reduction of the FP32 pair
terms leaves normalized-density differences at most 2.6080e-8, compared with
2.3842e-7 for full FP32 sums. Changing Warp's lane policy alone produces the
same 2.3842e-7 maximum normalized-density change. Both FP32 results have similar
local errors against an FP64 evaluation of identical promoted input values.

This supports wall-normalization/EOS amplification of FP32 arithmetic and
reduction differences. It does not identify a unique compiler instruction,
define a statistical uncertainty envelope, prove all native details correct,
or qualify Marrone as passing. No numerical implementation was changed.
The study adds CUDA FP32 primal evidence with isolated FP64 diagnostics, with
no new CPU/HIP/derivative/chunk or performance claim.

Reports, raw histories, figures, source/binary hashes and the stopped queue
status are retained under `warpSPHDevelopment/core/experiments/` in
`marrone-core-ablation-20261104/` and
`marrone-interpolation-investigation-20261104/`. Reproduction sources live in
the matching external native-backend research directories, commit `e700a45`.
Isambard remains stopped.


## Marrone lane mechanics and conditioning — 2026-11-04

A focused audit of the actual production Warp interpolation loop finds exact
CSR edge ownership for 2/4/8/16/32 lanes on the original initial and half-step
states: every allowed edge once, excluded kinds never visited, and exact row
counts/reference-index checksums. Captured production per-lane partials match
the public operator bitwise. Independent host FP32 reduction trees reproduce
all 36 state/policy/field totals, including serial execution. All 3,600 eager
repeat calls are deterministic. A separate 1,600-replay live-input graph audit
covers Warp serial/8/32 and native 8 with one-ULP position/density perturbations;
every replay matches eager output bitwise. These CSR checks found no race,
stale input or neighbor-partition error; other traversal routes remain outside
this focused qualification.

The demonstrated early problem is cancellation in English2025 wall pressure:
separate FP32 sums M=sum(w) and S=sum(w*rho), both near one, form
Pg=c0^2*(S/M-rho0), whose true density perturbation is near 1e-7. A real ghost
row at the first half step has identical rounded M for Warp8/32, but rounded S
produces density perturbations 0 and 2.3842e-7 respectively, versus 7.5324e-8
from an independent analytic FP64 reference. Its density-derived pressure
contributions are 0 and 5.3364e-4, versus 1.6859e-4. This is not total wall
pressure. Serial summation has comparable or larger errors; it is not an
accuracy reference.

An experiment-only centered form accumulates sum(w*(rho-rho0)) and retains
that small signal through pressure formation. Entirely FP32 pressure error
falls from about 4–5e-4 to below 1e-9 at this state; adding back rho0 still
quantizes stored FP32 density. In five-step controls changing only wall-density
interpolation among Warp32, Warp8 and native, centered fluid x/v/rho/P are
bitwise identical throughout. Hydrostatic extension, trust gates and other
operator policies are unchanged. No production implementation was modified.

Full all-Warp centered controls still differ materially. Warp8 changes all
core interpolation, including wall velocity, matching the previous full policy
control. Both reach t=2.45 in 18,328 steps, with identical initial fields and
18,329 clocks, zero mass drift and no half-spacing penetration alarms. Actual
native calls and full-run graph replays are zero; graphs were checked separately.

| Wall-density expression | Final KE, Warp32 | Final KE, Warp8 | Endpoint difference | Energy-curve relative L2 | Largest transient difference |
|---|---:|---:|---:|---:|---:|
| Existing | 0.4031878904 | 0.3845350106 | -4.6263% | 2.2526% | 11.4285% |
| Centered diagnostic | 0.4226322363 | 0.4285645508 | +1.4037% | 1.9703% | 18.4266% |

The smaller endpoint gap does not qualify a fix: the maximum transient gap
worsens, and the centered reference trajectory itself changes. The original
numerical differences remain explicit, with no tolerance waiver.

Two existing hard switches can amplify perturbations. English2025's integer
neighbor trust changes from zero at four to full at five, even when the new
neighbor contributes negligible weight. The no-penetration operator uses strict
contact cutoffs and averages finite corrections over integer accepted contacts.
A controlled call to that unchanged production Warp operator changes accepted
contacts from one to two for a 1.1642e-10 position increment, jumping its averaged
y velocity correction by 0.05. The original full Warp8/32 active correction
counts first differ near t=0.62735, before energy differs by 0.01% at t=0.76731.
This is a demonstrated amplification mechanism and a tracing target, not a
reconstruction of the historical event or a unique explanation of all late drift.

Report, figures, partials, states, setup failures, source/binary receipts and
counterfactual regressions are retained externally under
`warpSPHDevelopment/core/experiments/marrone-lane-mechanics-20261104/`.
Reproduction sources are in the matching external research directory, commit
`73a4c45`. This adds CUDA FP32 primal/graph evidence and one CPU
elementwise gate example; no new CPU solver, HIP, derivative, chunk, wide-offset
or performance qualification is claimed. The broad ablation and Isambard remain
stopped.

## Global one-lane Marrone and broader conditioning audit — 2026-11-04

A fresh all-Warp control sets `WARPSPHCORE_NEIGHBOR_LANES=1` globally before
import and asserts the override remains one at every observed Warp launch.
This applies to all core and frontend neighbor operators, including Liu,
surface detection, diffusion, pressure and contact. Actual dispatch selects
their serial kernels with zero native calls. The original English2025 algebra,
initial fixture, physical parameters and integrator are retained; no centered
intervention is used. Torch/library reductions and search/scan primitives
retain their normal parallel implementations. The launch receipt includes
graph capture, not device replays; the full-step `graph_replays` counter does
not describe separately cached RHS graphs.

The new run and historical record have bitwise-identical initial fields,
18,329 identical accepted clocks, 18,328 steps and t=2.45. The preceding fresh
Warp32 control reproduces the actual historical energy history and endpoint
particle fields bitwise. The historical lane policy is not inferred from that
match; the reproducing fresh control has a verified 32-lane policy.

| Metric | Historical | Global one lane |
|---|---:|---:|
| Final fluid kinetic energy | 0.4031878904 | 0.4212362972 |
| Peak speed | 8.78358 | 11.26918 |
| Minimum fluid density, all times | 0.833733 | 0.885935 |
| Maximum fluid density, all times | 1.170158 | 1.127366 |
| Maximum penetration / spacing | 0.223544 | 0.150824 |
| Half-spacing penetration alarms | 0 | 0 |
| Relative mass drift | 0 | 0 |

The endpoint energy change is +4.4764%, full energy-curve relative L2 is
1.8047%, and maximum transient relative change is 14.7615% at t=2.026153.
First 1% energy difference occurs at t=1.351214. Peak speed increases about
28.3%; lower density/penetration excursions do not establish greater accuracy.
Original pointwise differences remain explicit. One lane is another distinct
trajectory, not a numerical accuracy reference. The maintained final-table
analyzer runs unchanged on copies of historical and new evidence.

The broader source audit records 64 `laneSum` call sites in 34 files and a
source-hashed ledger covering ten families. Additional Torch/native/atomic
reduction candidates are recorded separately. Risks include normalized wall
pressure, signed force/diffusion sums, fitted matrices and CRK Schur complements,
meshless total-minus-kinetic energy, normalized normals, slope ratios and hard
support/contact/limiter decisions. Static risks in inactive families are not
reported as active Marrone failures. Early fluid renormalization matrices are
full rank with condition number at most 2.316; the active isothermal EOS lacks
the inactive stiff-Tait power-minus-one cancellation.

Same-state CUDA probes independently sum production FP32 single-edge pressure,
Fourtakas diffusion and continuity terms in FP64 on the CPU. Warp32 replays
match the recorded stages bitwise. At the half step, serial versus Warp32
relative L2 accumulation errors are 2.39e-7 versus 4.20e-8 for pressure and
3.16e-7 versus 1.91e-7 for raw density diffusion. These are small absolute
errors, with strongly cancelling components; this reference isolates reduction
order and does not independently validate FP32 pair physics. Serial summation
is not consistently more accurate. The global one-lane control already changes
initial fluid pressure acceleration by 9.54e-7 with identical pressure inputs,
so its onset includes pathways beyond the earlier wall-density-only conversion.

External evidence is under
`warpSPHDevelopment/core/experiments/marrone-one-lane-and-conditioning-20261104/`:
report, figures, UID histories, derived metrics, launch receipts, source/binary
hashes and preserved diagnostic failures. Reproduction sources are committed
in the matching external research directory, commit `7129392`.
No production numerics or tolerances changed. There is no new CPU solver, HIP,
derivative, restart, wide-offset, chunk or performance qualification. The broad
native ablation and Isambard remain stopped.

## Numerical robustness implementation — 2026-11-04

English2025 now gathers density minus rest density and retains that perturbation
through trust weighting and pressure formation. Its epsilon, neighbor trust,
hydrostatic extension and boundary fallback are unchanged. Both core backends
consume the same centered field and shared Torch boundary map. Stiff-Tait and
Murnaghan use a shared `log1p`/`expm1` expression near rest, retaining the original
power continuation away from rest and for nonpositive density. Molteni diffusion
forms `(rho_j-rho_i)/rho_i` before division in both Warp and native.

Frontend pressure, density diffusion and velocity diffusion retain configured
pair precision and output dtype but accumulate local and lane-tree sums in
FP64 on both CPU and CUDA/HIP. The native implementation reuses core's existing
accumulator/traversal abstractions; no core source changes are required. This
reduces accumulation loss without promising exact FP64 sums or identical late
trajectories. Contact gates, surface switches, integrator storage and derivative
backend admission remain unchanged.

Initial qualification passes existing CUDA operator parity (55 cases), CPU
operator/boundary/algebra checks (73 cases before the added momentum checks),
and CUDA boundary/algebra checks (18 cases). Added tests cover nonunit rest
density, tiny regularized weights, trust/hydrostatic behavior, near-rest EOS
values/derivatives and FP32 cancellation against independently summed pair
terms. The exact cancellation regression explicitly concerns FP32 terms widened
to FP64; applying an exact-sum assertion to FP64 terms failed the deliberately
extreme cancellation stress, retained as an accumulation limitation. Ordinary
FP64 operator/algebra/derivative checks pass (66 cases, four FP32-only skips).
The changed native diffusion and its sibling update translation units compile
for HIP gfx942; this is compile-only coverage. Full matched trajectories,
completed-call cost measurements and final evidence follow in the qualification
record; no full-run improvement is claimed from these local checks alone.

The next chain audit found a second loss after the centered wall map: converting
its cloned pressure to FP32 total density and then reconstructing pressure in
the bulk EOS loses up to 1.32e-4 on the saved half-step, including 25 nonzero
values rounded to zero. English2025 can now return an optional RHS-local density
perturbation; delta/Sun carry it into the shared EOS without adding persistent
particle fields or integrator memory. The default density-only API is retained.
Density Dirichlet cases retain the stored-density EOS path so prescribed density
remains authoritative. No-neighbor/nonfinite fallbacks, background pressure,
nonunit rest density and EOS choice are preserved. Independent CPU handoff,
scatter-identity, boundary and restart checks pass; GPU/full-run qualification
is recorded separately.

A separate contact audit found an actual energy-injection bug in both backends:
`abs(signed_gap)` made the correction factor negative for sufficiently deep
penetration. A controlled static-wall example increased kinetic energy by 44%
and 4x. Warp and native now use signed distance in the existing ramp. Outside
contacts retain their original behavior; penetrated contacts continue at full
reflection. The correction factor stays in [0,2], so a single static-wall
reflection cannot add relative kinetic energy; averaging accepted corrections
preserves that bound for a common wall velocity. CPU tests cover tilted/moving
walls and tangential preservation. This is an intentional correction of the
penetrated-side contact continuation, separate from precision-only changes;
strict contact eligibility and integer averaging remain unchanged.

### Completed trajectory qualification and energy accounting

The common Marrone fixture was rerun through four FP32 selections and two FP64
controls, all to t=2.45 in 18,328 accepted steps. Execution keeps the qualified
core snapshot `70276cf` fixed; the paired core checkout remains unchanged at
`996b605`. The old frontend control is the immutable `04125a4` snapshot. Native
operator selections retain Warp search/validity and Torch control; these are
mixed executions. Every run retains source archives, runtime/library hashes,
kernel policies and actual dispatch receipts. Initial particle fields match
the original fixture (exactly promoted for FP64), fluid mass drift is zero,
and each full FP32 run reproduces its own eager first five accepted states
bitwise.

The first increment alone did **not** resolve trajectory sensitivity: its
native-core endpoint kinetic energy differed by about 12.7% from its Warp
control. Those full results are retained. After the pressure handoff/contact
increment, final FP32 fluid kinetic energies are 0.4135003884 (Warp32),
0.4339407968 (native core), 0.4497994680 (both native), and 0.3997022416 (one
Warp lane globally): +4.94%, +8.78%, and -3.34% relative to Warp32. Late
particle-field comparisons still fail the original scaled 2e-4 gate where
recorded. No tolerance was relaxed. FP64 Warp/native-both endpoint energies
are 0.4208382780/0.4269409132 (+1.45%); the energy-history relative L2 difference
is 0.399%, with a maximum transient relative difference of 5.25%. This is
evidence of reduced sensitivity, not proof of global backend agreement.

Local checks distinguish the repaired mechanisms from those remaining limits.
At the retained initial/half-step states, pressure sensitivity to 1 versus 32
lanes falls from 1.14e-5/1.26e-5 to 8.02e-15/7.63e-17; density diffusion is
bitwise lane-invariant for those states. Pressure is not universally bitwise
invariant. Pair-term references sum each backend's configured-precision raw
terms in host FP64 before normalization: they isolate accumulation error,
without independently validating pair physics. The wall pressure round-trip
RMS falls from 6.98e-5 to 3.06e-9 on the retained half-step. Bulk FP32 total
density still quantizes near-rest pressure: at this sound speed, the density
ULPs below/above rho0 map to about 1.33e-4/2.67e-4 pressure increments. Hard
trust/support/contact switches and stored-state quantization remain; no
particular remaining mechanism is established as the cause of every late
difference.

The energy percentages above concern **kinetic energy**, not a closed
total-energy conservation residual. DeltaSPH evolves position, velocity and
density without a thermal internal-energy equation. Its saved mechanical
diagnostic is K + gravitational V + barotropic compression C, where the
configured isothermal EOS gives
`C = sum(m*c0^2*(log(rho/rho0) + rho0/rho - 1))`.
With potential zero at the initial bed mid-gap, initial mechanical energy is
2.11870474. Final FP32 Warp32/native-core/native-both/Warp1 values are
1.43399684/1.48195979/1.40470011/1.33490931. Native-both has 8.78% more K but
2.04% less stored mechanical energy than Warp32, partly through a lower
gravitational potential. Net mechanical losses are 32.32%/30.05%/33.70%/36.99%.
FP64 native-both differs from Warp by -0.29% in stored mechanical energy.

These losses are not established numerical conservation errors: artificial
viscosity remains active even in this case's `inviscid` mode, and density
diffusion alters the mechanical budget. Their accumulated work, boundary work,
exact discrete contact work and integration defect were not recorded. Density
diffusion is not assumed to be a nonnegative sink in every configuration.
Stored pressure can refer to a preceding RHS stage, so compression energy is
computed from accepted density rather than cached pressure. A small initial
mechanical overshoot (about 0.022%) is retained. The contact repair establishes
a local relative-energy bound; summation accuracy and momentum balance alone
do not establish whole-system energy conservation or compatible pressure work.
Partial contact corrections can dissipate normal kinetic energy; the local
bound is not an assertion of elastic energy conservation at every gap.

Final explicit-native CUDA qualification passes 119 tests with one existing
skip, including boundary/operator, launch-contract and chunk/restart checks.
Final FP64 CPU conditioning/boundary checks pass 42 tests with four FP32-only
accumulation skips; expanded FP64 operator/AD checks previously passed 66 with
four such skips. An explicit-native CPU chunk selection passes 18 tests.
These selections overlap and are not added together. Failed probes, the
overbroad FP64 exact-summation assertion, architecture setup errors and the
corrected epsilon-aware contact reference are retained. Existing tolerances
and native derivative admission remain unchanged. Changed delta/update and
contact translation units compile for HIP gfx942; AMD runtime is unqualified.

Matched-build isolated calls retain performance costs as well as numerical
improvements: native GPU pressure/diffusion medians increase 1.24%/6.42%, CPU
native 2.42%/2.64%, and CPU Warp diffusion 10.87% in that measurement window.
Unmatched prebuilt-versus-JIT observations are excluded from that comparison.
The separate accepted-step matrix uses the core's maintained benchmark, matched
old/current compiler flags and physical settings, CPU64² at one/four threads,
CUDA128², actual CSR/1/2/4-chunk routes, three fresh-process repeats and five
warm plus twenty timed steps. Compilation is excluded; separate exclusive
frontend stage profiles verify actual mixed dispatch. Complete timings,
original field gates and repeat ranges are retained with the evidence.
All 144 timed runs and 12 separate profiles complete without process failure.
There are 72 pressure-field gate failures, split equally between old and final
runs; the other compared fields pass. Their maximum pressure difference is
2.66809e-4, consistent with one total-density ULP. Accepted-step native CUDA
cost changes range from approximately 0% to +2.58% across storage routes.
The four-thread CPU one-chunk native route has a reproducible existing
throughput cliff: old/final medians 77.06/80.98 ms versus CSR 19.57/19.91 ms.
Its cause is not established here and is retained as a separate performance
target, alongside the measured +5.08% change in that route.

Evidence, plots, maintained final-table reanalysis and the full qualification
report are under
`warpSPHDevelopment/core/experiments/frontend-robustness-20261104/`.
Reproduction scripts and the report are retained in the corresponding
`core/research/native-backend/experiments/frontend-operators/` directory,
research commit `d7a522d`.
No core infrastructure or index-width tuning was required. Isambard and the
earlier cumulative core ablation remain stopped.

## Qualification versus numerical sensitivity, 4 November 2026

Native correctness and usability are the active priority. The separate
[numerical sensitivity follow-up](numerical_sensitivity_followup.md) records
shared conditioning, pressure-work formulation and historical ACSPH findings,
with stable issue identifiers and retained evidence for later resumption.
These observations do not qualify native implementation differences or waive
existing tolerances. Identical-state FP32 CRK pair differences still require
classification in the primary track; FP64 agreement alone does not close them.
Historical ACSPH trajectories are contextual evidence, not a main parity target.

The periodic investigation completed 53 target runs and 23 maintained
fluid/control reanalyses. Original field gates remain: 2,047 of 5,773 sampled
checkpoint/field comparisons fail. This is not 53 run-level failures or a
blanket supported-solver qualification. Gresho/contact cases are reduced
resolution/prefix diagnostics. The follow-up document and full external report
preserve the scopes, statistical comparisons and numerical mechanisms.

Direct qualification evidence from that study is narrower: six FP32 CPU, six
FP64 CPU and six CUDA analytic pressure/continuity work tests pass without
changed tolerances. Observer-on/off five-step Warp and native controls retain
all saved fields bitwise. Source and binary receipts match. MFM/MFV core-only
controls issue no native numerical calls in the observed first interval and
are duplicate controls; observed native calls over one interval do not certify
a fully native whole solver. No new HIP runtime or performance claim is made.

The numerical source is unchanged by that investigation; the maintained
regression is `1958a32`, documentation `7bbd564`, and retained research
`badbca7`. Raw evidence remains under
`warpSPHDevelopment/core/experiments/periodic-energy-isolation-20261104/`.
Future native failures must be resolved or explicitly recorded with their
supported-route implications in this ledger, even when sensitivity amplifies
them. Isambard remains stopped.

## Main correctness and usability qualification, 4 November 2026

The resumed primary track found a real CRK implementation error. In
`nt_accel_pair.h`, the reverse periodic displacement was evaluated with the
forward radius for its kernel and normalization floor. FP32 directional radii
can differ: 804 of 2,176 live edges on the captured second wave RHS do so.
`61969fb` uses the independently computed reverse radius. Force, raw heating,
retained pair terms and recomputed compatible work share this repair.
No numerical method, material/kind rule, tolerance or lane policy changed.

An independent Wendland derivative regression fails old native in 1D/2D/3D
while Warp passes. Repaired CPU/CUDA FP32/FP64 runs pass. A separate host
long-double CRK/B7 equation oracle on actual captured operands separates
directional FP32 geometry from pair arithmetic. Second-RHS CPU force
difference versus Warp falls from 3.53813e-4 to 1.52588e-5; repaired CUDA gives
1.90735e-5. Native pressure-sum error versus the independent oracle falls from
3.74549e-4 to 4.02220e-5, compared with Warp 4.76852e-5. Repaired live pair,
force and heating arrays pass their existing 3e-5 relative-plus-absolute gates.
This does not assert an absolute-only 3e-5 bound on cancellation-prone net
pressure sums. NS-02 now distinguishes this implementation repair from the
deferred shared conditioning research.

All six fresh canonical wave controls (CPU/CUDA × Warp/native-core/native-both)
start with bitwise identical primary fields, complete 893 accepted steps to
t=1 and pass the unchanged scaled 2e-4 endpoint field gate. Warp and native-core
velocity errors reproduce their previous results exactly. Native-both
normalized velocity L1 changes from 0.00745399 to 0.00651233 on CPU and from
0.00647652 to 0.00638622 on CUDA. Endpoint improvement supports the diagnosis;
the independent pair regression establishes the repair.

The broad CUDA audit exposed three graph failures: sampled-wall Liu
interpolation and CompSPH/CRKSPH adaptive support discarded a supplied compact
grid, then attempted variable-sized radius search inside capture. `1fdf3a7`
borrows fixed/eager grid tables with the core's generic row executor,
reductions and hash/key functions. Hash collisions, unsorted eager buckets,
short periodic axes, original reference IDs and kind filtering are preserved.
The new traversal uses int64 pointer/index/launch arithmetic. Borrowed grid
metadata keeps its established int32 format, without imposing it on native
CSR or changing owned-row storage. No particle-edge list is materialized.

English2025 ghost-count interpolation borrows the existing physical CSR rows
when no Warp grid is available. Only selected row offsets/counts are gathered;
global J storage remains shared. Uncorrected Liu observations now admit empty
reference populations and more queries than reference particles. Supplied
corrections must cover the observation rows. `baec36d` explicitly retains
reference-mass derivative rejection under the forward-only contract.
The sampled-wall inner RHS and whole-step graph routes pass, as does the
40-step bitwise graph/eager state and diagnostics comparison.

The expanded FP32 audit passes **724 CPU tests with 18 skips, and 742 CUDA
tests without skips**. The final addressing edit passes the affected 110-case
CUDA selection; FP64 support/Liu/grid checks pass 104 CPU cases with two skips
and 106 CUDA cases. The final derivative-guard follow-up passes the complete
boundary family on each device. These selections overlap. CRK family checks
separately pass 53/one skip CPU and 54 CUDA in both precisions. Real chunk,
allocation-recovery and restart checks pass. `ef9d46f` repairs obsolete test
hooks that missed native launches or patched the old allocation helper; their
numerical, ordering, bounded-storage and recovery assertions remain intact.
Four explicit Warp lane-policy tests are not native execution qualification.

The matched CRK performance campaign completes 48 uninstrumented timing runs,
16 isolated completed force-call measurements and eight separate exclusive
stage profiles. It uses three fresh-process repeats, five warm and twenty
timed accepted steps, CPU64²/one thread, CUDA128², matching physical/compiler
settings and actual CSR/1/2/4-chunk storage. All initial/endpoint field gates
and clocks pass. Compilation is excluded and actual dispatch is verified.
Complete runner interval median changes are CPU +0.03% to +0.33%, CUDA -0.05%
to +1.22%; repeat ranges overlap. The CUDA four-chunk +1.22% observation is
retained. Separate isolated fixed-grid calls remove redundant search: CUDA
support 0.43361→0.03757 ms, Liu 0.46792→0.05165 ms; CPU support 9.105→7.875 ms,
Liu 1.439→1.381 ms. These isolated gains are not whole-solver speedup claims.

Changed CRK, support and Liu GPU translation units compile for HIP gfx942;
AMD runtime remains unqualified. Profiles still show mixed execution because
support/list validity kernels dispatch Warp. Other frontend grid consumers
need graph qualification as supported scenes reach them. Full-resolution
fluid/compressible matrix coverage remains incomplete, including the
analytic-wall TaylorCouette matrix-versus-dedicated-runner discrepancy whose
native-only causation has not been established. Unsupported derivative and
topology routes retain explicit limits. Index-width performance tuning remains
separate. Neither close statistics nor shared sensitivity waives a native gap.

Full report, original failures, superseded analyses, exact source archives,
old/fixed/final native binaries, SHA receipts, raw timings and updated figures:
`warpSPHDevelopment/core/experiments/native-main-qualification-20261104/`.
Reproduction code and report are retained in the external research repository,
`experiments/frontend-operators/main-qualification-20261104/`, commit `dd42106`.
The execution core remains `70276cf` (production sources identical to paired
`996b605`); separate profiles use the latter's corrected tiled-launch stage
attribution. No core production edit was needed. Isambard remains stopped.

## Subsequent runtime and wide-address qualification, 4 November

The TaylorCouette failure above is superseded by a reproduced graph-storage
defect and repairs `e95c1b8` / `096d306`. With a host-float timestep hook the
runner uses inner RHS graphs rather than a whole-step graph. Pipelined wall
diagnostics replace `rigidBody.load`; the RHS graph retained its address but
did not retain the tensor. Replaying after its allocator storage was recycled
could corrupt unrelated state. Both Warp and native controls reached this
route. A lifetime probe demonstrates the missing owner independently of the
simulation; this is not evidence of physical sensitivity or a kind-mask error.

RHS graphs now declare, retain and restore external wall-load outputs. Legacy
three-argument graph reconstruction is upgraded on first use, and replay
records retained storage on the caller's CUDA stream. Existing state/update
graph validation stays in place. The repair does not disable capture or change
the numerical equations. New tests cover diagnostics, legacy reconstruction,
storage lifetime and a non-default replay stream.

Six fresh nx96, 500-step controls compare pipelined and sequential output for
all-Warp, native-core/Warp-frontend and native-both execution. All reach t=0.1
with enabled inner RHS graphs and 1,002 replays. All saved particle checkpoints
are bitwise identical within each pair; time, profile, velocity and density
diagnostics match exactly. Inner torque retains the existing 1e-12 relative
contract. Across backends, all 37 saved checkpoints pass the original scaled
2e-4 field gate. At t=0.1, native-both versus all-Warp maximum position and
velocity differences are 2.09e-7 and 1.25e-6; native-core-only differences are
2.38e-7 and 1.09e-6. Initial fields are bitwise identical across selectors.
Fresh native-both and all-Warp controls also complete the unchanged full
125,000-step, t=25 physical row without alarms, each with 250,002 enabled RHS
replays. Initial fields and accepted clocks match. The original full endpoint
field gate still fails: maximum UID position/velocity differences are
0.174623 / 0.137648; density differs by 0.001323. Final profile amplitude,
fluid kinetic energy and inner/outer torque magnitudes differ by +0.248%,
+0.456%, +0.625% / +0.448%. The runtime failure is resolved; long endpoint
parity remains an explicit limit, with its research follow-up recorded as
NS-05. These functional runs are not matched performance measurements.

The supplied-CSR route now admits reference extents above INT32_MAX in paired
core `7ae2692`. Automatic search retains its explicit global-reference limit,
and per-row counts remain int32. Shared maximum reductions keep their winning
reference index in int64; frontend `4391090` removes the characteristic-speed
winner's narrowing cast. Before the cast repair, an actual high-reference
fixture incorrectly returned 0.5 instead of 2.0 despite correct interpolation.
No int32-versus-int64 tuning or ownership/storage-policy change is included.

CPU sparse mappings and CUDA virtual-memory mappings exercise reference
2,147,483,650 and edge offset 2,147,483,655, including 3D vector/tensor field
products beyond uint32 range. Interpolation and gradients are bitwise equal
to equivalent compact layouts. Characteristic-speed reductions select the
correct high-ID winner and retain FluidToFluid filtering. The CUDA 3D case
maps 38 MiB physically, reserves about 200 GiB virtually, and allocates less
than 15 KiB extra Torch storage. Actual core/frontend native dispatch and
borrowed-buffer cleanup are checked. These are addressing and bounded-storage
checks, not a billion-particle solver or search throughput claim.

Expanded selections pass 729 CPU tests with 18 skips and 748 CUDA tests with
four CPU-only skips. Core CSR/public-adjoint/chunk checks pass 2,152 CPU cases
and 2,603 CUDA cases (20 skips); standalone CTest passes all five targets.
These overlapping selections do not qualify every API at a wide extent.
Both shifting GPU translation units compile for HIP gfx942; AMD execution
remains unqualified. Bootstrap follow-ups `dd57b79` / paired core `e14cc90`
recognize dynamic dimensions and Torch precision correctly, preserving the
first-import precision lock on both backends in both precisions (four frontend
subprocess checks plus two core policy checks).

A dedicated 48-run isolated characteristic-speed benchmark follows both full
functional controls. Three alternating fresh-process repeats compare the
before/wide libraries with matching compiler settings: CPU64²/one thread,
CUDA128²/eight lanes, periodic TGV velocities, Wendland2 Gather, support 4/nx,
49 neighbors per row, actual CSR/1/2/4 chunks. Five warm calls precede seven
samples of ten completed public calls; compilation, topology construction,
dispatch observation and validation are excluded. Inputs and outputs match
exactly across versions/repeats/layouts; native dispatch is verified. Median
wall-cost changes are CPU -0.39% to +0.27%, CUDA -0.34% to +0.88%, with raw
repeat ranges retained. CUDA CSR's +0.88% and CPU four-chunk +0.27% observations
remain in the record. This measures the mandatory winner-width repair's cost,
not integer-width tuning, whole-solver gains or wide-population throughput.

The frontend still imports the Warp host/decorator API on legacy routes even
when both numerical operator selectors are native. Do not equate those
selectors with a Warp-free process or whole-solver native execution. Other
grid consumers, the full fluid/compressible matrix and unsupported derivatives
retain their previous qualification limits. Shared formulation research stays
in the separate numerical-sensitivity track.

Retained evidence: `core/experiments/native-taylor-entry-qualification-20261104*`,
`native-taylor-matrix-qualification-20261104*`, and
`native-wide-csr-addressing-20261104` under `warpSPHDevelopment`. The external
research repository retains scripts in
`experiments/frontend-operators/taylor-graph-output-ownership-20261104/` and
`wide-csr-addressing-20261104/`. Failed setup, overstrict experimental assertions
and superseded attempts remain labeled alongside the qualified results.

### Next full fluid rows and controlled-step limits

The unchanged nx128 analytic hydrostatic DFSPH-shift and IISPH rows now complete
4,000 accepted steps to t=4 with both native-both and fresh all-Warp controls.
They use copied original shared fixtures, frozen frontend `dd57b79` / paired
core `e14cc90`, and explicit retained native binaries. Primary initial fields,
accepted clocks, particle identities and original physical settings match.
Initial density recomputation passes the original field bound. Actual first
interval dispatch remains mixed (core search and external boundary kernels
still use Warp); this is not fully native execution certification.

Both full endpoint field gates fail. DFSPH shift has maximum position/velocity
differences 0.237418 / 0.209299 and density difference 0.121908. Its final
RMS-speed/kinetic-energy differences are +0.0878% / +0.1757%, but minimum density
differs by -5.648%. Both hit the density-projection cap on 3,996/4,000 steps.
IISPH has maximum position/velocity differences 0.0007905 / 0.0013291 and density
difference 0.018995; RMS speed/kinetic energy differ by -0.2549% / -0.5092%.
Pressure-iteration caps occur on 71 native / 60 Warp steps. Completion is not
convergence or a numerical-parity pass; all failures and cap counts are retained.

Twelve fresh identical-state accepted-step calls isolate two failed short
gates. The first shifting discrepancy comes from the sign-dependent warm-start
rule: a 2.98e-8 density-rate difference changes 271 near-zero source signs and
pressure guesses by up to 2.14594. A diagnostic control using only Warp's first
rate, then native calls, reduces velocity difference 0.0323157→3.92e-8 and
passes the same step gate. The late IISPH pressure difference instead follows
a 2.384e-7 particle-density difference; replacing only that diagnostic sum
reduces pressure difference 0.00165337→3.34e-6 and restores its step gate.
Independent long-double row equations do not establish a native pair-equation
defect in either sample; native maximum/mean errors are smaller than Warp's in
the captured examples. The original failed gates remain failed.

The causal probes preserve the Warp reference chain and normal integrator
finalization, and do not change production selection, equations, tolerances or
lane policies. This newly identified shared-formulation follow-up is NS-06 in
the separate sensitivity document. These controls bound the sampled native
implementation differences; they do not explain every long-trajectory error
or complete the remaining fluid/compressible matrix.

Raw states, primitive captures, independent oracles and versioned controls:
`warpSPHDevelopment/core/experiments/native-projection-*20261104*`.
Research sources/report: `experiments/frontend-operators/projection-matrix-qualification-20261104/`.

## Bounded fresh compressible screen, 4 November 2026

A 26.8-minute CUDA screen completes 30 fresh all-Warp controls and 28/30
native controls, with unchanged original physical rows and tolerances.
Twelve comparable endpoint field gates pass and sixteen fail. Native 1D Sod
PESPH-E/A fail their initialization support constraint; a synchronous recheck
localizes PESPH-E to the initial refresh with `solveSupport=False`. Monaghan
Sod density-error metrics differ by +5.98% (1D) / +8.72% (2D). CRKSPH passes
both Sod field gates; its 2D Sedov density-error metric differs by +1.28%.
These are unresolved main-track failures, not established shared-formulation
sensitivity. No numerical production code changed during this screen.

The [short compressible results](native_compressible_screen_2026_11_04.md)
contain the five-case completion/gate table, close aggregate results,
conservation limits, dispatch scope and retained evidence/research paths.
The full matrix remains incomplete; the historical deadline counts above
are unchanged historical records, not this new screen's counts.

### PESPH initialization repaired after the short screen

The native-core Sod failure was a mismatch between the discrete number-density
sum used by the support solve and the pressure sum used to check its constraint.
Their FP32 periodic geometry arithmetic differs. Native core plus Warp frontend
also fails, while Warp core plus native frontend succeeds; Warp/native pressure
sums agree on the failing input. PESPH now supplies its own existing pressure
number density and support derivative to the Newton solve, with the same
calibration removal as the closing guard. The equation, iteration budget,
convergence threshold, neighbor validation and backend selectors are unchanged.

Both original full 1D Sod PESPH variants complete on fresh Warp, native-core and
native-both controls. Native-both density-error metric differences are +1.959%
(PESPH-E) / +1.952% (PESPH-A); no exact-trajectory verdict is inferred. Maximum
startup residual falls from 2.114e-5 to 3.725e-7 at the unchanged 1e-5 threshold.
CPU and CUDA focused selections each pass 85 tests (10 skips); Warp FP64 passes
118 (12 skips), including conservation/AD/restart/chunks; native FP64 primal
passes 67 (12 skips, 3 deselected). Native PESPH AD remains explicitly unsupported.
An initial unfiltered native nested AD test rejects that unsupported request;
an initial campaign observer failed on a missing `_lib` directory after warmup.
Both failures are retained, separate from successful frozen-source controls.
Evidence: `native-compressible-main-fixes-20261104-r2` in the external workspace.

### Native conductivity coefficient repaired

The large Monaghan discrepancies expose a direct implementation defect: the
native conduction accumulator omitted `DiffusionParameters.thermalConductivity`.
The standard host uses 0.5, so native exchanged twice the configured heat. On
400 identical frontend calls, viscosity/heating differed by at most 4.43e-7 /
2.82e-7 scaled, while conductivity differed by a factor of two from the first
call. The new shared CPU/CUDA/HIP accumulator applies the coefficient after
row reduction, as Warp does, without an additional tensor launch.

The previous dissipation fixture left Warp-struct conductivity at zero, making
its conductivity comparisons inactive. The fixture now sets it to one. A
separate two-particle analytical heat-exchange/conservation oracle covers
0, 0.25, 0.5, 1 and 2; it demonstrably fails the old implementation at 0.5.
All 90 active dissipation tests pass on CPU, CUDA FP32 and CUDA FP64 with their
existing tolerances. The changed GPU unit compiles for HIP gfx942; no AMD
runtime qualification is inferred. The original scene subset is being rerun
with this repair; the short screen's differences remain retained evidence.

### Current merge-candidate checkpoint, 5 November 2026

Both main-track implementation defects above are repaired and committed. The
repaired subset completes all 30 native scenes, with five fresh Warp PESPH
controls; actual dispatch, positive/finite states, stable sources and zero
alarms are verified. Matched-input conductivity discrepancy falls from 2x to
3.79e-7 scaled. Monaghan Sod density-error changes fall from +5.98% / +8.72%
to -0.63% / +0.90% (1D / 2D). PESPH-E/A complete with +0.00028% / -0.044%
changes. The remaining maximum non-wave error-metric change is CRKSPH Sedov
2D at +1.28%, kept on the follow-up track rather than classified by the old
trajectory maximum-field gate.

See [the concise merge-candidate scope](native_frontend_merge_candidate_2026_11_05.md)
and [acceptance/triage criteria](native_backend_acceptance.md). The documented
primal implementation is a merge candidate; the full scene matrix and declared
unsupported APIs/devices remain incomplete coverage, not implicit qualifications.

## Owen controller continuation — 5 November 2026

The next pointwise increment now fuses ordinary lattice/shell Owen lookup,
relaxation and support clamping in one module-owned CPU/CUDA/HIP operation.
Native support moments feed it directly. The reference lookup remains available
through the Warp frontend selection; custom/Hermite and verbose controllers
retain their existing Torch composition. Backend defaults are unchanged.

The binary search preserves right-biased ties and endpoint clamping. Lookup
arithmetic is FP64, rounded through the moment dtype and then support dtype.
Cached FP64 columns track public table identity and mutation versions; inference
tables are not cached. Global min/max, convergence freezing, peak-support
coverage, grid-outgrown flags and retry/history policy remain in Python.
At this historical checkpoint native reverse/JVP requests rejected explicitly.
The [6 November local derivative closure](../../warpSPHDevelopment/core/archives/plan-consolidation-20261111/frontend/NATIVE_FRONTEND_PORT_PLAN.md#fused-owen-derivative-closure--6-november-2026)
supersedes this restriction for the fused lookup/update/clamp, with native
first-order row products, Torch shared-input reductions and explicit analytic
higher-order/legacy batched rules. Support-moment and grad-h omega first-order AD closure now pass too, including
full support-solve derivative checks. CRK force/work remains open.

Focused FP32 CUDA qualification passes 106 cases, covering the new controller,
support operators, clamps, CRK energy/work and checkpoint continuation. The
selected FP64 CPU suite passes with expected device/reference skips. The new
oracle also exercises all FP32/FP64 moment/support dtype combinations, ties,
out-of-range and nonfinite moments, empty arrays and table mutation. Caller
stream/graph replay and complete multi-iteration CRK steps pass. The existing
peak-coverage regression now intercepts the shared controller update hook, so
its grow-then-shrink/renewal invariant also exercises native routing. All three
adaptive-support GPU units compile for HIP gfx942; this is compile-only coverage.

Matched 4,096-particle CRK controls (two repetitions, 10 warmup + 40 accepted
steps, fixed native moments/forces/search) show +0.07% median step change with
one CPU thread and -0.39% with four threads. The one-thread paired changes range
from -0.57% to +0.72%; no CPU speedup is established. An unrelated GPU simulation
was active during these CPU calls. Initial states/order/clocks match; final
fields pass the existing 3e-6 / 3e-7 bounds. No tolerance changed.

The clean-GPU comparison is complete: three ordinary repetitions per size,
10 warmup + 40 measured accepted steps per call, alternating reference/native
order. Both sides select native moments, forces and neighborhoods; only the
pointwise controller changes. The numerical implementation is frontend
`844be8b`, paired numerical core `77dd7a9`; core plot checkpoint `d1a44e8` adds
separate `Adaptive support` and `Neighbor search` categories. CPU calls used
the same numerical sources before the checkpoint; source patches and exact
libraries are retained independently. Existing profile results are preserved.

| Particles | Reference controller [ms] | Fused controller [ms] | Step-time reduction |
| --- | ---: | ---: | ---: |
| 4,096 | 2.857 | 2.518 | 11.8% |
| 65,536 | 3.084 | 2.674 | 13.3% |
| 262,144 | 8.028 | 7.909 | 1.5% |

Values are medians of three ordinary integrator/layout step medians, not total
runner wall time. Paired reductions span 9.5–14.5%, 6.4–14.9%, and 1.5–2.2%
respectively; keep the raw variation rather than treating these as precise
cross-workload speedups. No concurrent CPU benchmark campaign ran during GPU
timing; each GPU call waited for an empty compute-process list before launch.

All 16 native/reference pairs pass unchanged 3e-6 / 3e-7 field bounds, exact
initial states, particle order and accepted clocks. All six ordinary/profile
initial and final state comparisons are bit-identical. Natural list rebuilds
at measured step IDs 32 (64K) and 16/33/49 (256K) match on both controllers.
They produce 81/83 support calls rather than the steady-window assumption of
80; actual existing dispatch counts match, and the fused update runs once per
support moment call. No Warp launches occur in either profile. The initial
fixed-count validator failure is a corrected analysis assumption, with raw
runs unchanged. Per-step samples and separate rebuild classifications are kept.

The four existing full CRK eager/graph and out-of-list recovery checks also
pass after timing, including bit-identical graph/eager fields. Support-region
Torch/Python elapsed costs fall from 0.822/0.685/0.441 to
0.421/0.382/0.208 ms at the three sizes. These separately instrumented stream
intervals include submission gaps and are not kernel-active time. Global
reductions and continuation policy still use Torch/Python; fusion of those
reductions remains a later measured increment.

Fresh evidence is under external `core/experiments/native-owen-controller-20261105-r1/`;
reproduction sources are in the research repository under
`experiments/frontend-operators/owen-controller-20261105/`. Read
`analysis-final.json`, `profile-and-rebuild-checks.json`, `checkpoint-receipt.json`
and the protocol for results, exact sources/libraries and scope. No full
trajectory collection was added by this timing campaign.


## Thermal-conductivity native products, 7 November 2026

Thermal conductivity now has native first-order scalar/weighted reverse and
classic-forward products through geometry, energies, velocities, density/volume,
optional sound/alpha/pressure and query CRK/renormalization. The inherited query
energy gate follows explicit query pressure. Unused volume fallback and auxiliary
mu arithmetic retain their reference zero-adjoint reverse replay; selected-map
native forward products remain finite where appropriate. Disabled conductivity
retains its detached early zero return.

At finite positive zero-jump Riemann states, bounded native star-pressure
Jacobians cancel before the tiny thermal denominator amplifies roundoff. Other
states keep full reverse replay. Six singular and zero-jump solver controls
pass ordinary tolerances. All fifteen laws, kernels/supports, policy interactions,
normalization/direction, aliases, sparse/strided deterministic products, metadata/
version guards, empty populations, nine actual gradchecks/device and six captures
qualify. FP64 CPU315+6 CUDA skips/GPU321; FP32 routine CPU109+6 skips/GPU112+3
FP64-only skips. Public energy-feedback AD and three accepted conductivity-isolated
Sod stages pass. Reconstructed Pi primals and affected delta metadata/routes pass.
General functional/higher products, shared row-chunk AD/capture and simulation AD
are not inferred. Artificial-viscosity acceleration and conjugate heating remain
open. See `native-frontend-conductivity-ad-20261107-r2` and the active port tracker.


## Artificial-viscosity acceleration native products, 7 November 2026

Artificial-viscosity acceleration now has native first-order scalar/weighted
reverse and classic-forward products through corrected geometry, all fifteen Pi
laws, five pair-velocity policies, seven limiters, Balsara factors and reconstructed
Riemann states. Shared volume/Pi and normal-speed scalars preserve vector
pullback contraction. Unused volume fallback and overwritten Monaghan arithmetic
retain reference zero-adjoint reverse replay; inactive native selected-map JVP
remains finite zero where reverse is poisoned.

Independent raw/linear equations, twelve actual gradchecks/device (including
three reconstructed-state checks), six captures, all kernels/supports, optional
fields, guarded/singular branches, sparse/strided deterministic products, masks/
calibration, aliases, lifecycle guards and empty populations qualify. FP64 owner
CPU365+6 CUDA skips/GPU371; ten additional CPU optional-field checks pass. FP32
routine CPU81+8 skips/GPU84+5 FP64 skips. Public velocity feedback and three
accepted viscosity-isolated Sod stages pass, as do affected conductivity
routines. Conjugate heating AD remains open. General functional/higher products,
shared row-chunk AD/capture and simulation AD are not inferred. Evidence:
`native-frontend-dissipation-viscosity-ad-20261107-r1`.


## Conjugate viscous heating native products, 7 November 2026

Conjugate heating now has native first-order scalar/weighted reverse and
classic-forward products through all fifteen Pi laws, five velocity policies,
seven limiters, Balsara factors and reconstructed Riemann states. It preserves
one raw and one reconstructed normal-speed factor. The literal raw square is
evaluated before the reconstructed branch overwrites it; unused inverse distance
also retains its reverse replay. The overflow fixture qualifies finite selected
primal and velocity-only products, without claiming finite extreme-scale
geometry derivatives. Energy inputs are validated/version-tracked but remain
unused, including NaN energies with zero energy products.

Independent raw/linear equations, twelve actual gradchecks/device, six captures,
all kernels/supports, aliases, sparse/strided deterministic products, lifecycle/
metadata guards, empty populations and guarded/singular branches qualify. FP64
CPU368+6 CUDA skips/GPU374; FP32 routine CPU84+8 skips/GPU87+5 FP64-only skips.
Public heating/sound-speed/energy feedback, three accepted heating-isolated Sod
stages and the existing two-particle conjugate-energy oracle pass. Twelve FP32
CUDA viscosity/conductivity AD alias controls pass in the shared library. No
higher/functional, shared row-chunk AD/capture or simulation AD claim is inferred.
Evidence: `native-frontend-heating-ad-20261107-r1`.


## Native CompSPH products — CompSPH force/predictor complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through conjugate heating | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| CompSPH force / gather predictor | Complete | FP64 unique CPU293+6 CUDA skips/GPU299; FP32 routine CPU75+8 skips/GPU78+5 FP64 skips. Twelve actual gradchecks/device and six retained/unretained captures pass. |
| Physical / singular contracts | Complete | Mean force and gather predictor, both Pi density corrections, unused volume fallback and mandatory unused energies preserve reference behavior. Fifteen laws, six singular Riemann solvers, all kernels/supports and correction roles qualify. |
| Composition / affected consumers | Complete | Public force/predictor feedback, three accepted Sod stages, direct-work replay and owned-chunk primal controls pass. |
| CompSPH standalone raw heating | **NEXT** | Close its configured-support gradient, reverse and JVP; direct compatible work follows. |

Implementation **f11e43c**, evidence `native-frontend-comp-force-ad-20261107-r1`.
Selection **83 routine /299 owner /315 exhaustive**; exhaustive collected only.
Successful run unions exactly match the final manifests. FP64 actually executes
311 cases/device including12 repeated strengthened singular checks. FP32 CPU
executes91 cases including8 repeats; GPU executes83 unique cases.

One cancelling FP32 Adhesion reference-support VJP needs an independent90-digit
arithmetic interval, checked against the signed FP64 result and a dropped-gradient
negative control. Global ordinary tolerances are unchanged. The archive retains
the frozen failing fixture and probes. CUDA Trace4096 allocations exhausted
memory in concurrent probes and a mixed-precision process; serial isolated
Adhesion and remaining routine pass. Run heavy GPU checks serially and keep
that conditioned test in a fresh process. No unrelated GPU process was stopped.

Supplied CSR adjacency is inherited; no implicit-grid route is claimed. Energies
and reference CRK are validated/saved but unread. Retained unwritten pair slots
and unretained scratch remain uninitialized primal with zero derivative products.
Native reverse is detached first-order, and classic-forward differentiates the
selected map. General higher/functional products, shared row-chunk AD/capture,
standalone raw-heating/direct-work AD and simulation AD are not inferred.

**29 grouped frontend rows still have incomplete native AD:29 missing, zero
partial.** Continue remaining CompSPH consumers one operator at a time.


## Native CompSPH standalone heating — CompSPH standalone heating complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH force/predictor | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| CompSPH standalone raw heating | Complete | FP64 CPU310+3 CUDA skips/GPU313; FP32 routine CPU77+7 skips/GPU79+5 FP64 skips. Twelve actual gradchecks/device and three captures pass. |
| Configured supports / pressure ownership | Complete | All six supports, fifteen Pi laws and six Riemann solvers qualify. Per-reference-lane query-pressure reverse preserves empty-lane singular replay; eight explicit CUDA lane/snapshot checks pass. |
| Composition / affected consumers | Complete | Public state adapter, pressure feedback, Gather predictor equality, three substituted-predictor Sod stages and owned-row primals pass. Four force AD samples/device pass. |
| CompSPH direct compatible work | **NEXT** | Close direct recomputed work products, keeping mutable work accumulation and final reduction contracts explicit. |

Implementation **a87146f**, evidence `native-frontend-comp-heating-ad-20261107-r1`.
Selection **84 routine /313 owner /341 exhaustive**; exhaustive collected only.
Final successful unions exactly match the manifests, with no repeated cases.
Exploratory r1/r2 selections, extra Riemann probes and failed singular checks are
retained separately and are not counted as final selection results.

Query pressure is evaluated outside each reference lane's neighbor loop. CPU
uses one lane; CUDA inherits the original operator's default32 or explicit
process override. Native pair traces accumulate pressure bars by the same
contiguous slices, then reverse every lane aggregate, including empty lanes.
The forward snapshot freezes this policy through backward and capture. A row-only
prototype passed CPU but missed CUDA NaNs from empty-lane zero adjoints. Both
prototypes, independent minimal Warp probes and final source/library hashes are
archived. Smooth formulas and ordinary tolerances are unchanged.

Mandatory energies and reference CRK remain unread. Finite reference Omega has
zero products, but its unused pressure expression retains singular reverse
categories. Supplied CSR adjacency is inherited. Twelve actual FP64 numerical
checks include Scatter aliases. Three accepted Sod stages explicitly substitute
standalone Gather heating for the combined force predictor; the standard scheme
uses the combined predictor. Native reverse is detached first-order, and classic
forward is a selected-map extension. General higher/functional products, shared
row-chunk AD/capture, direct-work AD and simulation AD are not inferred.

**28 grouped frontend rows still have incomplete native AD:28 missing, zero
partial.** Continue CompSPH direct compatible work next.


## Native CompSPH direct work — CompSPH direct work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH standalone heating | Complete | Prior archives retained; core unchanged at 1ee8d54. |
| CompSPH direct compatible returned work rate | Complete | FP64 CPU277+6 CUDA skips/GPU283; FP32 routine CPU75+9 skips/GPU79+5 FP64 skips. Twelve actual gradchecks/device and six captures pass. |
| Storage / partition / pressure roles | Complete | Caller-owned overwrite/add semantics and ancillary AD boundary, entropy branches, zero/signed factors, singular replay, row offsets, ignored kind masks and synthesized-Pi pressure roles qualify. |
| Composition / trajectories | Complete | Public replay-rate feedback, three actual Sod steps, 1/2/4-owned-row two-step trajectories and two affected force/heating AD samples/device pass. |
| Godunov / Inutsuka Gaussian density | **NEXT** | Close the density helper before Inutsuka reconstructed force/work. Simplified GSPH is already qualified. |

Implementation **8cc1f32**, evidence `native-frontend-comp-work-ad-20261107-r1`.
Selection **84 routine /283 owner /286 exhaustive**; exhaustive collected only.
Successful unions exactly match the manifests with no repeated successful cases.
The GPU64 source artifacts contain284 executions:283 unique passes and one failed
observer attempt. That observer incorrectly required dispatch at zero-weight
midpoint stages; both backends skipped the same stages. The original JUnit is
retained. A derived, class-selected JUnit copies its275 passing AD-file results,
with source hash and transformation/provenance; it is not a new execution and
does not turn the failed observer into a pass. Corrected integration-only checks
and subsequently added overwrite captures have separate receipts.

The returned rate supports detached first-order reverse and native classic
forward. Nonreducing rate is zero; pair-buffer writes retain the inherited
ancillary AD boundary, matching Warp/CRK. Six captures check reduced rates and
actual ancillary overwrites. Query pressure always enters force, reference
force pressure follows the explicit-Pi flag, and entropy partition always reads
both pressure tensors. All fifteen Pi laws, six solvers, corrected geometry,
zero/signed factors and both reduced/unreduced singular reverse categories pass.
Ordinary tolerances are unchanged.

Production AD/material/graph routing guards remain unchanged. Owned trajectories
use the production eager explicit-pressure route; shared row-chunk AD/capture,
general higher/functional products and simulation AD are not claimed. The
private legacy `_launch` compatibility path remains forward-only. FP32 routines
include one inherited legacy control that constructs FP64 tensors; it runs in a
fresh GPU process, with other heavy GPU checks serialized.

**27 grouped frontend rows still have incomplete native AD:27 missing, zero
partial.** CompSPH consumers are closed in their qualified first-order scope;
continue Inutsuka, then PESPH and the later dependency order.


## Native Inutsuka Gaussian density — Inutsuka Gaussian density complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through CompSPH direct work | Complete | Prior archives retained; core unchanged at 1ee8d54. |
| Inutsuka Gaussian density and gradient | Complete | FP64 CPU120+6 CUDA skips/GPU126; FP32 routine CPU46+8 skips/GPU49+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Gaussian policies and composition | Complete | Default/provided widths, strict cutoffs, singular replay, fixed/implicit grid candidates, public width feedback and reverse through reference Inutsuka force qualify. Three actual Inutsuka Sod steps and two affected GSPH checks/device pass. |
| Inutsuka reconstructed force / thermal work | **NEXT** | Close native reverse and JVP and review the remaining explicit-CSR primal restriction. |

Implementation **5cd0924**, evidence `native-frontend-gaussian-density-ad-20261107-r2`.
Selection **54 routine /126 owner /132 exhaustive**; exhaustive collected only.
Each final owner/routine run equals its manifest, with no repeated cases. Earlier
fixture failures and the matching singular contraction probe remain separate raw
evidence. Archive r1 is an incomplete packaging attempt (wrong source filename),
retained unchanged; r2 is the complete receipt. No numerical rerun was needed.

The Gaussian helper supports detached first-order reverse and native classic
forward. Fixed supplied/implicit grids preserve the reference candidate pool:
particles beyond physical support may contribute, while Gaussian tails outside
the candidate pool remain omitted. Native code does not widen the search.
No general higher/functional, shared chunk AD/capture or simulation AD claim.
Ordinary tolerances are unchanged. The Inutsuka source-file capability row is
partial because its reconstructed force/work still requires native AD.

**27 grouped frontend rows still have incomplete native AD:26 missing, one
partial.** Continue Inutsuka force/work, then PESPH and the later dependency order.


## Native Inutsuka force/work — Inutsuka force/work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through Inutsuka Gaussian density | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| Inutsuka reconstructed force / thermal work | Complete | FP64 CPU168+6 CUDA skips/GPU174; FP32 routine CPU50+8 skips/GPU53+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Volume / interface / reconstruction | Complete | Linear/cubic moments, derivative-sign fallback, clamp, three state limiters, six solvers, shock branches, singular/zero replay, aliases and global self identity qualify. |
| Grid / composition / trajectories | Complete | Fixed/implicit reference candidates and tail omissions qualify; public CSR restriction removed. Density/gradient and first-pass acceleration feedback, three accepted Inutsuka Sod steps and owned-row primal controls pass. |
| PESPH | **NEXT** | Close pressure-entropy field and force/work products one operator at a time. |

Implementation **a6518b8**, evidence `native-frontend-inutsuka-force-ad-20261107-r1`.
Selection **58 routine /174 owner /321 exhaustive**; exhaustive collected only.
Each final selection exactly equals its manifest, with no repeated cases. Two
affected Gaussian/GSPH AD controls per device pass separately. The three-step
numerical A/B fixtures omit video. Full owner wall times: CPU11.551s/GPU60.929s;
these include setup/reference compilation and are not solver performance claims.

One CPU FP32 canonical 3D nonalias query-position reduction is conditioned:
native -4.7674866, Warp -4.7681351, matched frozen-input FP64 -4.7676298658631.
It appears with CSR/ignored kernels and fixed/implicit grids. The maintained
oracle isolates every pair and requires the unchanged 4e-5 local VJP contract,
then reconstructs both full bars within gamma_n sum(abs(pair bars)). Its final
budget sums the original local budgets and accumulation bounds, and must stay
below5% of the affected bar. All other comparisons retain ordinary tolerances.
No global tolerance or numerical algorithm changed. Failed comparisons,
fixture corrections, matching probes, input snapshot and caches are retained.

Native detached first-order reverse and classic-forward products qualify.
Public order-two PairRatio rejection and shared chunk AD/capture restrictions
remain inherited. No general higher/functional or simulation AD claim. The
private legacy primal entry is not an AD interface. Supplied/implicit grids
preserve the reference candidate pool rather than widening Gaussian-tail reach.

**26 grouped frontend rows still have incomplete native AD:26 missing, zero
partial.** Godunov/Inutsuka is closed in its qualified first-order scope;
continue PESPH, then surfaces, shifting, pressure and the later dependency order.


## Native PESPH pressure sums — PESPH pressure sums complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through Godunov/Inutsuka | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| PESPH pressure sums | Complete | FP64 CPU159+6 CUDA skips/GPU165; FP32 routine CPU37+8 skips/GPU40+5 FP64 skips. Nine actual gradchecks/device and six CSR/grid captures pass. |
| Support derivatives / scalar arithmetic | Complete | All five outputs, kernel laws/boundaries, signed/singular replay and symmetric-wrapper overflow qualify. Private quotient and accumulator ordering reproduce the near-origin viscosity bar with unchanged tolerances. |
| Closure / grids / trajectories | Complete | Both authoritative weight/pressure variants, fixed/implicit candidate pools, 1/2/4-owned-row primal and three accepted pressure-entropy Sod steps pass. |
| PESPH conservative force / thermal work | **NEXT** | Close reverse/JVP and audit supplied-grid ownership; pressure-sum evidence is retained. |

Implementation **36a5388**, evidence `native-frontend-pesph-sums-ad-20261107-r1`.
Selection **45 routine /165 owner /165 exhaustive-manifest** cases. For these
bounded axes owner and exhaustive manifests coincide: all165 cases were run
under owner. There was no separate exhaustive run or additional coverage.
Final per-device unions exactly match their manifests without repeated cases.
CPU AD uses the CPU-only r5 cache; accepted CPU stages use the GPU-enabled r5
wrapper for initialization LUTs. Both library sets and sources are hashed.

The support derivative is differentiated as written, including clamp/pow paths.
Warp's saved-quotient division pullback and its normalization/output-accumulator
order matter at the viscosity pole. A private trace preserves them, leaving
qualified shared pair AD unchanged. Near-origin, zero-adjoint and isolated-output
checks pass in both precisions/devices. Symmetric support modes retain observable
h+h and W+W overflow. No tolerance change or numerical exception was introduced.
Earlier build failures, partial runs and exact shape provenance are retained.

Pressure-sum native reverse is detached first-order; classic forward is a native
extension. Both thermodynamic closures and actual accepted Sod stages qualify;
the tiny three-step A/B fixtures omit video. Owned rows qualify primal only.
No general higher/functional, shared chunk AD/capture or simulation AD claim.
Conservative force/work remains native forward-only and is the next operator.

**26 grouped frontend rows still have incomplete native AD:25 missing, one
partial.** The combined PESPH source row remains partial until force/work closes.


## Native PESPH force/work — PESPH force/work complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Earlier operators through PESPH pressure sums | Complete | Prior evidence retained; core unchanged at 1ee8d54. |
| PESPH conservative force / thermal work | Complete | FP64 CPU187+6 CUDA skips/GPU193; FP32 routine CPU46+8 skips/GPU49+5 FP64 skips. Nine actual gradchecks/device and six captures pass. |
| Geometry / coefficients / conservation | Complete | Reference custom Hessian/support products, grouped vector pullbacks, scalar quotient trace, kernel boundaries, singular/zero replay, conservation derivatives and exact bulk-frame invariance qualify. |
| Grids / closure / trajectories | Complete | Supplied/implicit candidate pools, both authoritative pressure closures, global self IDs, 1/2/4-owned-row primal and three accepted entropy Sod steps pass. Two affected sum controls/device pass. |
| PESPH shared pseudoinverse selector | **NEXT** | The frontend re-exports core linalg; core linalg/pinv.py still selects using BACKEND only. Route the existing qualified native dense API under OPERATORS=native before surfaces. |

Implementation **bf99fd4**, evidence `native-frontend-pesph-force-ad-20261107-r1`.
Selection **54 routine /193 owner /193 exhaustive-manifest** cases. Owner and
exhaustive manifests coincide for these bounded axes: all193 ran under owner;
no separate exhaustive run or additional coverage is claimed. Final per-device
unions exactly match manifests without repeats. CPU AD uses the isolated CPU-only
r3 cache; accepted CPU stages use GPU-enabled r3 for initialization LUTs. Both
library sets, reference shape provenance and sources are hashed.

Vector reverse preserves reference dot/matrix-vector ordering; a small private
coefficient trace preserves saved-quotient division. Primal gradients and custom
products retain reference near-origin spline residuals and rounded support terms.
All75 boundary pairs pass, including coincident/near-origin singular replay.
Ordinary tolerances remain unchanged, with no exceptions. Earlier build, fixture
and rounding failures are retained as raw evidence.

Both pressure-energy and pressure-entropy closures, adaptive and nonadaptive,
include the qualified pressure-sum pass. Conservation derivatives, exact boosts,
fixed-grid omissions and three actual accepted Sod steps pass. The tiny numerical
A/B fixtures omit video. Eager owned rows qualify primal only; shared chunk
AD/capture, general higher/functional and simulation AD remain unclaimed. The
private legacy pesph_rows entry remains a primal interface.

**25 grouped frontend rows still have incomplete native AD:25 missing, zero
partial.** Both PESPH neighbor passes are closed in qualified first-order scope.
The older shared pseudoinverse-dispatch queue item remains real: reconstruction
imports frontend linalg, which re-exports core linalg/pinv.py, and that module
currently ignores OPERATORS=native when BACKEND=warp. Close this selector next,
retaining its existing Torch AD/higher contract, then continue surfaces.


## Native shared pseudoinverse selector — pseudoinverse selector complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH neighbor passes | Complete | Prior operator evidence retained. |
| Shared pseudoinverse tensor selector | Complete | Core062b009, frontendcda8301: native tensor primals follow OPERATORS; inline helpers follow BACKEND. Hybrid M/V and native-only matrix/values keywords retained. |
| Primal / reverse / JVP / higher | Complete | FP64 native CPU19/GPU21; FP32 routine CPU12+3 skips/GPU14+3 skips. Four actual reverse/forward gradchecks and gradgradchecks/device retain the shared Torch rule. No compiled AD claim. |
| Compatibility / execution / accepted stages | Complete | Warp routine15/17 plus distinct keyword case/device; native-only three controls/device. Current-stream/capture and no-host-sync pass. Three corrected PESPH steps pass on CPU/CUDA in both precisions with observed compiled dispatch. |
| Surface measures / normals | **NEXT** | Qualify differentiable measures and normals; classify discrete detection, coverage and dilation before surface-aware consumers. |

Evidence `native-frontend-pinv-dispatch-20261107-r1` pins both repositories,
source/library hashes, isolated wrappers, exact filtered manifests and all raw
failures. Owner/exhaustive manifests coincide (CPU19/GPU21); all cases ran under
owner, with no separate exhaustive repeat. Warp/native-only control contexts are
reported separately. Frontend accepted-stage checks use MonotoneLimited corrected
reconstruction and require compiled inverse calls in every accepted step. They
qualify primal dispatch only; tiny A/B fixtures omit video.

Tensor dtype follows native float32/64 input; Warp primal retains process dtype.
Active reverse/JVP and supported higher derivatives retain the shared Torch
selected-spectral rule, including nonzero discarded eigenvalues. This selector
repair changes execution wiring, not matrix AD capability states. No tolerances
were changed. Superseded fixtures and stage invocations with an ignored precision
environment variable are retained; final stage receipts use warpSPHCore_PRECISION.

**25 grouped frontend AD gaps remain:25 missing, zero partial; core zero partial.**
Continue surfaces, shifting, pressure, incompressible moments, projection and AC.


## Native surface cover — surface cover complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH and pseudoinverse selector | Complete | Prior evidence retained; core remains062b009. |
| Barecasco raw geometric cover | Complete | Frontend28c4d30. FP64 CPU131+6 CUDA skips/GPU137; FP32 routine CPU74+8 skips/GPU77+5 FP64 skips. Nine actual gradchecks/device and six captures pass. |
| Geometry / execution / normal composition | Complete | Inclusive support/kind/self gates, unused corrections/calibration, grouped reverse rounding, stable forward floor, aliases, sparse strides, supplied/implicit grid omissions, direct global rows, lifecycle guards and normalized/zero-cover reverse qualify. |
| Accepted analytic-wall consumer | Complete | Three actual delta-SPH dam-break steps pass on CPU/CUDA in both precisions; every accepted step observes cover dispatch. |
| Nearest-surface inherited normal and distance | **NEXT** | Close strict first-winner distance/gather products, masks/sentinels and fixed grids. Then two-pass Barecasco normals and discrete detector/dilation classification. |

Evidence `native-frontend-surface-cover-ad-20261107-r1`. Selection **82 routine /
137 owner /143 exhaustive collected only**. Final per-device/precision unions
match filtered manifests exactly without repeats. CPU AD uses the isolated r3
CPU cache; CPU stages use GPU-enabled r3 for initialization LUTs. Both library
sets, reference sources, failures and runtime wrappers are retained.

Native reverse retains Warp vector/scalar division ordering and CPU product
rounding, including tiny radial cancellation and its amplification at a zero-cover
normalization floor. Native classic forward uses the stable selected normalization
Jacobian, avoiding FP32 underflow from squaring the1e-30 floor. At pathological
radial tiny-distance seeds it is checked against an independent projection/floor
oracle, rather than the floating reverse transpose; Warp has no registered JVP.
Independent reverse equations qualify2D/3D, while1D sign-map reverse keeps inherited
floating residuals. Strict native/Warp comparisons keep ordinary tolerances.

All kernel-law tests use an explicit finite ignored normalization because four
reference host calibration evaluators cannot call their Warp laws; a real Wendland
calibration check also passes. Full normalized composition, fixed-grid candidate
omissions, 1/2/4-owned-row primal and actual analytic-wall stages pass. Tiny A/B
fixtures omit video. Shared chunk AD/capture, general higher/functional and
simulation AD remain unclaimed.

**24 grouped frontend AD gaps remain:24 missing, zero partial; core zero partial.**
Other surface operators retain their existing states until individually qualified.


## Native nearest-surface inheritance — nearest-surface inheritance complete, 7 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through PESPH, selector and surface raw cover | Complete | Prior evidence retained; core remains062b009. |
| Nearest-surface normal / distance | Complete | Frontend5c6b898. FP64 CPU132+6 CUDA skips/GPU138; FP32 routine plus two directed composition controls CPU76+9 skips/GPU79+6 skips. Nine gradchecks/device and six captures pass. |
| Winners / masks / execution | Complete | First ties, surface override, finite sentinel, self/support/kind gates, NaN zero-adjoint search replay, aliases/defaults, sparse strides, fixed/implicit grids and omissions, direct global rows and lifecycle guards qualify. |
| Michel consumer / accepted finalization | Complete | Decay/projection composition and three accepted Michel-shifting dam-break finalizations pass on both devices/precisions; every finalization dispatches and actual neighboring-surface inheritance is required. |
| Two-pass Barecasco normal | **NEXT** | Close normalized first-pass products and classify the count output before the remaining discrete detector/coverage/dilation contracts. |

Evidence `native-frontend-surface-nearest-ad-20261107-r1`. Selection **83 routine /
138 owner /144 exhaustive collected only**. FP64 unique unions match owner
exactly. FP32 ran the routine plus two distinct dim2 composition controls/device
(one comparison and one FP64-only gradcheck skip),85 unique cases/device with no
repeated IDs. These extras are explicitly listed in the archive. CPU AD uses the
isolated CPU-only r2 cache; accepted CPU finalizations use GPU-enabled r2 for LUTs.

Reverse matches Warp's zero-adjoint replay of eligible argmin candidates: even a
NaN losing candidate can contaminate geometry. Native classic forward differentiates
the frozen winning distance and gathered/own/fallback normal instead. Own surface
normals precede kind filtering; strict first minimum below1e30 wins; no neighbor
returns the finite1e30 sentinel and query normal. All ordinary tolerances are
unchanged. Nine actual numerical checks/device include decay/projection composition.

The accepted simulation uses ColorField detection with LambdaGrad normals, which
supply the lambda required by Michel projection. The observer wraps accepted-step
finalization, where shifting actually executes, and verifies genuine neighboring
surface inheritance. Earlier invalid normal-source and RHS-only observer fixtures
are retained raw. Tiny A/B fixtures omit video. Shared chunk AD/capture, general
higher/functional and simulation AD remain unclaimed.

**23 grouped frontend AD gaps remain:23 missing, zero partial; core zero partial.**
Continue two-pass Barecasco normals, then remaining surface decisions and dilation.


## Native Barecasco normal and periodic products — Barecasco normal and periodic correction complete, 8 November 2026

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


## Sum unused-volume replay follow-up — shared sum-volume replay complete, 8 November 2026

| Phase / operator | State | Result / next action |
| --- | --- | --- |
| Foundations through Barecasco and periodic branch correction | Complete | Prior operator-specific evidence retained; core remainsff72d93. |
| Sum unused apparent-volume reverse | Complete | Implementation38a53ce. FP64 CPU29+1 CUDA skip/GPU30; FP32 CPU27+3 skips/GPU28+2 FP64 skips. Two actual FP64 derivative checks/device and singular primal/reverse CUDA capture pass. |
| Surface dilation | **NEXT / active** | Use the qualified zero-adjoint volume replay with frozen kernel admission, mask transpose/JVP and supplied cell candidate pools. Then cone/Maronne counts. |

Evidence `native-frontend-sum-volume-replay-20261108-r1`. Selection **24 routine /
30 owner /30 exhaustive collected only**. Each numerical selection matches its
owner manifest exactly with no repeated IDs. The30 cases include the new directed
replay owner and directly affected existing alias, tangent-reverse and eight
unread-state controls; broad completed campaigns were not repeated.

Warp computes unused apparentVolume=mj/rhoj before the discrete kernel gate. With
no explicit volume, its zero-adjoint division replay can poison physical mass or
density bars at zero density,0/0, NaN/Inf mass or NaN density. Native now preserves
that replay through reference-owned CSC rows, including duplicates and aliases.
Either explicit volume side omits the division; excluded/empty pairs never execute
it. The selected native forward remains the admitted field-direction sum. Primal
gates, ordinary finite derivatives, tolerances and existing higher-order scope
are unchanged. Fresh r1 CPU/GPU caches were isolated before C++ edits. Earlier
kernel/field/capture and accepted color-field evidence remain authoritative.

**22 grouped frontend AD gaps remain:22 missing, zero partial; core zero partial.**
Continue the grid-aware dilation adapter, then cone/Maronne, shifting and pressure.


## Surface dilation — surface dilation complete, 8 November 2026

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
