# Compressible walls — current plan

Updated 11 November 2026. Index: [PLANS.md](PLANS.md).

## Existing support and limitation

Particle-wall support exists for Monaghan, CompSPH and CRKSPH. Closed gas,
1D piston push/withdraw, shock reflection and Woodward–Colella controls were
completed; flat 2D walls hold in the recorded cases. Forward-step and bow-shock
cases have run. **Curved-wall stagnation gives way under approximately 10×
compression**; see [OPEN_PROBLEMS.md](OPEN_PROBLEMS.md) §19.
This remains a failure to investigate, not an accepted curved-wall boundary.

The implementation is `src/warpSPH/modules/compressibleWall/`, with schemes in
`src/warpSPH/schemes/compressible/` and cases/examples under `compressibleWalls/`.
The near-wall support-volume clamp is wall-only; do not silently change general
support policy. Earlier plan statements that no compressible scheme reads wall
rows described the pre-implementation survey and are obsolete.

## Next: analytic geometry and AD

User requests [fast analytic integration across schemes](NATIVE_FRONTEND_PORT_PLAN.md#next-phase),
including compressible wall cases such as bow shocks. The runner currently
rejects analytic-wall representations for compressible schemes. Reusing a fast
geometry integral is only part of the work: audit each actual SPH/CRK/meshless
consumer and establish its density/support, pressure or Riemann flux, EOS and
energy/thermal wall conditions from published and applicable reference code.
The old memory-only Spheral description is not a verified source contract.

Start with stationary impermeable planar walls; qualify moving-wall work after
that, then curved stagnation. Keep current particle-wall and exact/mirror
controls. Complete primal, VJP and JVP contracts per changed operator, with live
query/support and geometry/pose. Do not apply incompressible pressure extrapolation
to shocks by assumption or add an unreferenced stabilizing force/filter.

| Check | What it establishes |
|---|---|
| Uniform closed gas | Rest-state preservation, density/support and EOS consistency. |
| Planar shock reflection | Correct wall-normal momentum and reflected shock against exact/mirror control; positivity and penetration. |
| Piston push/withdraw | Shock/rarefaction response and energy including prescribed wall work. |
| Curved-wall bow shock | Stagnation pressure, stand-off/shock shape, penetration and resolution/timestep sensitivity, including the existing failure regime. |

Use actual physical viscosity/dissipation settings and matched initial states.
Measure mass, energy/work and wall-normal momentum as well as field errors and
cost. A stationary wall does no physical mechanical work; energy consistency
must be checked with each scheme's formulation. A successful endpoint is not a
conservation/accuracy certificate.

## Integration details to preserve

Wall density and internal energy must yield EOS-consistent pressure. Strong-shock
extrapolation may overshoot; any limiter/closure needs source justification and
its own control. Include boundary contributions in CRK moments and adaptive
support where the selected formulation requires them. Preserve prescribed body
velocity in wall interactions, keep wall rows out of fluid updates, and audit
stage-time wall pose/velocity rather than silently changing its schedule.
Automatic timestep-selection AD and moving topology need explicit contracts.

Screen the selected coupled path in FP32, then use FP64 comparison controls.
Use progress, guards and VisPy/viewer output for substantial cases. Keep exact
sources/settings and diagnostics externally; full checkpoints only when needed
for restart or failure analysis. Do not rerun the whole matrix before the first
bounded consumer is qualified.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); pre-condensation text at frontend Git `f3bbca40` preserves the
particle-wall development, controls, cautions and earlier failed approaches.
