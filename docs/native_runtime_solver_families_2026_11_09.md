# Native runtime solver families — 9 November 2026

The actual periodic run now completes initialization, three accepted Gresho
steps, diagnostics and final H5 output without any Warp import for Monaghan,
CompSPH, CRKSPH, PESPH, GSPH, InutsukaGSPH, MFM and MFV. CPU/CUDA FP32/FP64
native-runtime final tensors, identities, accepted time and energy trajectory
match the existing native-computation/Warp-host controls bitwise (32 pairs).

This qualifies bounded N2 runtime execution. N1 launch rejection remains its own
gate; N3 installation without Warp is still pending. The control here uses native
numerical kernels, so it does not measure native versus Warp-kernel throughput.

## Implementation and preservation

Sixteen owner splits keep optional Warp declarations outside native imports.
Native metadata uses existing real C++ handlers and the same extra roles and
output shapes. Shared meshless/conserved primals, compatible-energy reductions,
Godunov/PESPH/signal/matrix and CRK force/terms/work use those actual owners.
CRK factors now select the existing backend-dispatched core package exports.
Core257c2d0 exports the existing pure differentiable scalar helper. Reference
compatibility aliases are preserved. No C++ numerical code, tolerance, default,
model, integrator or existing AD admission policy changed. All72 retained
reference definitions compare equal as ASTs to the pre-change owners.

## Qualification and retained failures

- Maintained native import suite:20 passed, including16 complete CPU run pairs
  and four namespace/support gates.
- Sequential CUDA run matrix under the shared GPU lock:16 complete pairs,
  both precisions, native import rejection and exact final output parity.
- Affected reference/primal selection:265 passed,16 device skips.
- CRK/compatible-energy primal and AD FP64:1072 passed,27 device/precision skips.
- Same FP32 selection:1031 passed,63 skips, five existing numerical failures.
  All five reproduce exactly on untouched frontenda01bf33: Comp force raw10 and
  omega3; Comp heating raw3, renorm3 and omega3. Each mismatch count, maximum
  absolute error and maximum relative error is identical. Tolerances remain
  unchanged. These retained controls limit any claim that this broad suite is
  universally green; they do not invalidate the positive bounded run pairs.
- Core pure host/scalar contracts:5 passed; layout check passed.

Build caches originate in the preceding fresh native-execution increment:
CPU /tmp/native-frontend-no-warp-run-r1-cpu and CUDA
/tmp/boundaries-native-provider-polygon-r1-cuda32. No native source changed, so
unchanged libraries are reused and hashed in the archive; optional reference
kernel caches for these checks are fresh. FP64 and FP32 use the same compiled
native arithmetic library with runtime dtype dispatch.

Tiny validation loops intentionally omit video, retain progress and check the
same energy budget4e-5. Native CUDA wall times range 0.618–1.268s;
last-two-step means range 1.83–16.72ms. Startup, diagnostics and
tiny samples prevent throughput claims. CPU paired subprocess validation takes
131s including bootstrap and import checks; no accepted performance timing was
run. Prior matched2D/3D boundary comparisons remain the performance evidence.

## Remaining work

Next actual N2 blocker is a shared initializer wildcard import that reaches the
deferred ACSPH system and optional shifting declarations on non-ACSPH wall runs.
Narrow host dependencies, then qualify sampled/modern analytic walls, grid and
rebuild, checkpoint/restart, 3D and applicable graph execution. Legacy full
channel tables are non-blocking. All ACSPH/dynGPUSPH, meshless AD and solve-level
adjoints remain deferred. Installed execution without Warp is unqualified.

Evidence: /home/lu26029/dev/warpSPHDevelopment/core/experiments/
frontend-native-runtime-solver-families-20261109-r1. This contains source pins,
source/diff snapshots, all positive run states, controls, failed audits, costs,
XML results and library hashes. Do not rerun the finalizer or overwrite the run.
