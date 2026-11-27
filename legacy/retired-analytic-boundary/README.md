# Retired analytic boundary-provider backend

These implementations and their tests are historical source, outside installed
package discovery. They preserve the old Scene/native/table backend and its
operator/AD definitions; they are not supported imports or fallback execution.
No compatibility bridge loads them.

Current `modules/analyticBoundary/` hooks consume the canonical Warp FluxBridge
wall. An old provider object, old `wallRepresentation='analytic'`, an unknown
wall selector or an unconnected FluxBridge case raises before legacy execution.
The current fixed C2 tank path is explicit; particle boundaries remain their
separate physical model. Unsupported features do not select particle walls,
omit boundaries or use this archive. Native particle/fluid implementations in
warpSPH and Core are separate and remain intact.

Mixed native-particle tests keep their particle coverage active. The retired
analytic-provider cases and old instrumentation remain here. Core/Integrator
implementation source and Git branches were not changed by this retirement.
