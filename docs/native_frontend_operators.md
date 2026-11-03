# Native frontend operators

This branch starts at frontend `00061ed` and core `2f9fc64`. Warp remains the
default. Set `WARPSPH_FRONTEND_OPERATORS=native` to select converted frontend
families independently of `WARPSPHCORE_OPERATORS=native`. These selectors still
produce **mixed simulations** until the coverage table is closed. A native core
selection alone does not convert custom frontend kernels.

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
counts retain the core int32 contract; no billion-edge allocation is claimed.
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

## Coverage ledger

The source audit finds **100 kernel decorators in 65 files**, plus 179 decorated
helpers across 76 files. It includes nested factories and files without `wp_`
names. The retained AST graph records source hashes, conservative transitive
helper matches and unresolved/core calls explicitly; it is not a claim of dynamic
reachability proof. The active force/work and meshless factories were reviewed
against their production call sites. All existing Warp definitions are retained.

The CRK and delta increments convert 23 kernel source definitions through native
adapters (including scalar/tiled alternatives). The table counts definitions,
not instantiated kernels or API calls. Other rows remain Warp pending conversion;
several wrappers already dispatch standard numerical work to native core when
selected, which is distinct from converting their custom kernels.

| Source under `src/warpSPH/` | Kernels | Converted custom family |
| --- | ---: | --- |
| `evaluation/layout.py` | 1 | Pending |
| `modules/adaptiveSupport/owenHermite.py` | 1 | Pending |
| `modules/adaptiveSupport/wp_materialPsi.py` | 2 | Pending |
| `modules/adaptiveSupport/wp_omega.py` | 1 | Pending |
| `modules/adaptiveSupport/wp_psi.py` | 1 | Pending |
| `modules/adaptiveSupport/wp_psi0.py` | 2 | Pending |
| `modules/artificialCompressible/dyngpusphOperators.py` | 3 | Pending |
| `modules/artificialCompressible/dyngpusphShifting.py` | 4 | Pending |
| `modules/artificialCompressible/wp_jstSwitch.py` | 1 | Pending |
| `modules/artificialCompressible/wp_residual.py` | 2 | Pending |
| `modules/compSPH/accel.py` | 2 | Pending |
| `modules/compSPH/balance.py` | 2 | CRK / compatible work |
| `modules/compSPH/dudt.py` | 2 | Pending |
| `modules/compSPH/work.py` | 1 | Pending |
| `modules/compSPH/workReduction.py` | 3 | CRK / compatible work |
| `modules/crk/accel.py` | 2 | CRK / compatible work |
| `modules/crk/dudt.py` | 2 | CRK / compatible work |
| `modules/crk/materialDensity.py` | 2 | CRK / compatible work |
| `modules/crk/terms.py` | 1 | CRK / compatible work |
| `modules/crk/work.py` | 2 | CRK / compatible work |
| `modules/deltaSPH/updates.py` | 2 | Delta / pressure |
| `modules/deltaSPH/wp_densityDelta.py` | 2 | Delta / pressure |
| `modules/deltaSPH/wp_viscosityDelta.py` | 2 | Delta / pressure |
| `modules/diagnostics/distribution.py` | 1 | Pending |
| `modules/dissipation/wp_conductivity.py` | 1 | Pending |
| `modules/dissipation/wp_diffusion.py` | 1 | Pending |
| `modules/dissipation/wp_dissipation.py` | 1 | Pending |
| `modules/eos/conserved.py` | 1 | Pending |
| `modules/eos/materials.py` | 1 | Pending |
| `modules/godunov/wp_gsph.py` | 1 | Pending |
| `modules/godunov/wp_inutsuka.py` | 2 | Pending |
| `modules/iisph/wp_contactPressureDiagonal.py` | 1 | Pending |
| `modules/iisph/wp_densityRate.py` | 1 | Pending |
| `modules/iisph/wp_gradientSum.py` | 1 | Pending |
| `modules/iisph/wp_pressureAcceleration.py` | 1 | Pending |
| `modules/iisph/wp_pressureDiagonal.py` | 1 | Pending |
| `modules/iisph/wp_sampledGravity.py` | 1 | Pending |
| `modules/iisph/wp_wallGradient.py` | 1 | Pending |
| `modules/incompressible/wp_alpha.py` | 1 | Pending |
| `modules/incompressible/wp_wallMoment.py` | 2 | Pending |
| `modules/liu/wp_mat.py` | 2 | Pending |
| `modules/mdbc/wp_nopenshift.py` | 2 | Pending |
| `modules/meshless/flux.py` | 1 | Pending |
| `modules/meshless/primitives.py` | 1 | Pending |
| `modules/pesph/operators.py` | 2 | Pending |
| `modules/pressure/wp_perSidePressure.py` | 1 | Delta / pressure |
| `modules/pressure/wp_surfaceAware.py` | 2 | Delta / pressure |
| `modules/reconstruction/diagnostics.py` | 1 | Pending |
| `modules/reconstruction/meshless.py` | 1 | Pending |
| `modules/shifting/wp_deltaShiftRaw.py` | 2 | Pending |
| `modules/shifting/wp_implicitShifting.py` | 1 | Pending |
| `modules/shifting/wp_michelUChar.py` | 1 | Pending |
| `modules/shockCapturing/ReadHayfield2012/kernels.py` | 2 | Pending |
| `modules/shockCapturing/Wadsley2017/kernels.py` | 2 | Pending |
| `modules/shockCapturing/wp_computeM.py` | 1 | Pending |
| `modules/shockCapturing/wp_vsig.py` | 1 | Pending |
| `modules/surfaceDetection/wp_barecasco.py` | 2 | Pending |
| `modules/surfaceDetection/wp_barecascoCone.py` | 2 | Pending |
| `modules/surfaceDetection/wp_barecascoCover.py` | 2 | Pending |
| `modules/surfaceDetection/wp_dilate.py` | 2 | Pending |
| `modules/surfaceDetection/wp_maronne.py` | 1 | Pending |
| `modules/surfaceDetection/wp_nearestSurfaceNormal.py` | 1 | Pending |
| `modules/util/wp_numNeighbors.py` | 2 | Pending |
| `modules/util/wp_sum.py` | 1 | Pending |
| `sample/wp_deltaShift.py` | 2 | Pending |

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
