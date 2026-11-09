# Native runtime import separation — 9 November 2026

This is a bounded N2 increment. Native bootstrap, public namespace/configuration
loading and `warpSPH.runner` import succeed in fresh FP32/FP64 processes that
raise on every attempted Warp import. This does not qualify complete native-only
simulation execution or installation without Warp (N3).

The native namespace resolves existing owners on demand. The maintained probe
checks all 347 public entries (334 distinct names), the package export inventories,
zero-initialized diffusion/CRK records, factory values and exact host assignment
values against the Warp runtime. The Warp runtime keeps its original scalar
classes and `wp.struct` decorator. Host assignments retain Python precision;
conversion stays in the existing operator parameter packing. Bootstrap, quiet
logging, memory reporting and optional stream scopes honor the selected runtime.
Scheme factories load their own drivers. Optional sampling and finalization
helpers load execution code only when selected. Unused Warp imports are removed.

The paired core now exports its existing tensor-only CompactHashMap class from
both runtimes (9d5d051); its preexisting renormalization inverse repair remains
untouched/uncommitted. No frontend/core C++ arithmetic or operator contract changed.

Material EOS resource ownership is separated: native setup owns the existing
device gamma tensor and native count metadata; Warp setup retains its real Warp
table and reference kernel in `_warp_materials.py`. A nonempty native metadata
object preserves the existing material-ID selection marker in CompSPH callers.
Native and explicitly selected Warp EOS execution retain their existing formulas.

Qualification so far:

- 2 fresh-process import/configuration/API gates, covering FP32/FP64.
- 4 existing bootstrap precision-lock checks, both runtime selections/precisions.
- 1 paired-core blocked-import grid-descriptor identity/constructor check; repository layout check passes.
- Native FP32 and FP64 material EOS: 12 passed / 6 CUDA-only skips per precision with Warp imports rejected; analytical thermodynamics, invalid IDs, cache invalidation, reverse/forward derivatives.
- Explicit Warp EOS reference plus import gates: 16 passed / 6 CUDA-only skips.
- Complete native computation with the established Warp host/type runtime: 23 passed / 1 CUDA-only skip, covering all maintained complete CPU routes, final output and meshless chunk/restart. This remains a launch gate, distinct from the import gate.

The actual import-rejected periodic Gresho run now reaches Monaghan driver
selection and first stops at adaptiveSupport/wp_omega.py importing Warp. Split
that operator's reference declaration from its already-qualified native owner,
then continue with the next actual dependency. No complete no-Warp simulation
or installed stack claim is made. All ACSPH/dynGPUSPH wrappers, meshless AD and
solve adjoints remain deferred. Legacy full-channel tables remain non-blocking.

Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/frontend-native-runtime-imports-20261109-r1`.
The archive retains commands/probes, failed intermediate audits and source pins.
