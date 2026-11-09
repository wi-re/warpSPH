# Native sampled-wall runtime execution — 9 November 2026

DeltaSPH, IISPH and all three supported DFSPH compositions now complete the
three-step sampled-wall dam-break fixture without importing Warp in CPU/CUDA
FP32/FP64. Every final physical/identity tensor, accepted time and kinetic-energy
trajectory equals the native-computation/Warp-host control bitwise (20 pairs).
Final H5 output is inspected. Default surface detection, shifting, startup
steps and diagnostics are preserved; no model option was disabled.

## Repairs

- Narrow shared initializer imports so an unrelated non-ACSPH state does not
  load the deferred ACSPH system. Already selected optional states retain their
  type admission and pressure initialization behavior.
- Separate22 existing native owners from optional Warp reference declarations:
  Liu/mDBC, delta diffusion/assembly, projection, surface, shared reductions and
  sampled shifting. Preserve public exports, dynamic patching and scalar flags.
- Native diagnostics/capture use Torch streams directly; selected Warp runtime
  retains its ordered ScopedStream interop. Capture/rebuild execution itself
  remains a separate pending native-runtime qualification.
- Cored288663 preserves the reference host Python arithmetic boundaries of
  C2/C4/C6 lattice calibration. The previous native host path evaluated an FP64
  device radial kernel even under FP32, changing the mass factor by an ulp
  (observed mass difference3.73e-9). Exact host factors now match in1D–3D and both
  precisions. Device C++ arithmetic and normalization settings are unchanged.

No tolerance, physical default, kernel equation, integrator or AD admission
policy changed.22 moved reference owners contain110 AST-identical definitions.
The barecasco overloaded definitions are compared individually. The stale
surface forward-only assertion also fails on untoucheda01bf33; only that obsolete
assertion was removed, preserving independent dedicated AD suites.

## Evidence gates

- Maintained complete CPU runtime pairs:10passed.
- Sequential CUDA runtime pairs under the shared GPU lock:10passed.
- Existing FP64 owner/primal/AD/lifecycle selection:1269passed,46skipped.
- Existing FP32 owner/primal/AD selection:502passed,13skipped.
- Core pure host/scalar/setup contracts:7passed; layout check passed.
- Exact direct host radial probes for C2/C4/C6 and both precisions pass.
- Earlier failures are retained: initializer/ref imports, an incomplete native
  declaration, missing host import, the audit's invalid boundary-row positivity
  assertion, NumPy diagnostic check, CPU lattice-factor mismatch, CUDA stream
  import and the untouched-source stale surface test.

Native-library caches are the preceding fresh CPU/CUDA execution caches
(/tmp/native-frontend-no-warp-run-r1-cpu and
/tmp/boundaries-native-provider-polygon-r1-cuda32). Reference caches are fresh;
C++ sources are unchanged and library hashes retained. These are native-compute
runtime comparisons, not Warp-kernel throughput benchmarks. Native CUDA walls
range 1.192–1.518s and last-two-step means3.07–11.45ms; tiny cold runs
with diagnostics prevent throughput claims. CPU complete-pair checks take65s
including subprocess startup. Tiny loops omit video, retain progress and final
state/output checks. Inactive diagnostic NaNs remain their existing semantics;
physical tensors are finite and fluid density/support are positive.

## Remaining scope

N1 launch freedom and this bounded N2 import freedom are distinct from N3
installation without Warp. The current analytic Scene still imports legacy
Warp owners before reaching the modern native polygon provider. Separate its
host metadata/reference ownership next, then qualify3D, grid/rebuild,
checkpoint/restart and applicable graphs. The legacy full-channel table is
non-blocking. ACSPH/dynGPUSPH, meshless AD and solve adjoints remain deferred.

Immutable evidence: /home/lu26029/dev/warpSPHDevelopment/core/experiments/
frontend-native-runtime-sampled-walls-20261109-r1. Includes source/diff pins,
positive/failed controls, final states/output, costs, XML and source/library
proofs. Do not rerun its finalizer or overwrite its contents.
