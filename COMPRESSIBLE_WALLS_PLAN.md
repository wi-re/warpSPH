# Compressible walls — current plan

Updated 21 December 2026. Index: [PLANS.md](PLANS.md).

## Existing support and limitation

Monaghan, CompSPH, CRKSPH and GSPH call the sampled wall closure. Closed gas,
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

## CRKSPH analytic wall review

On 21 December 2026 the user requested work on separate branches in
warpSPH and curvatureBoundaries, starting in 1D where feasible. Keep
Godunov for later and leave MFM and MFV out of this pass. Follow the
boundary repository's active plan and review stops on both branches.

The [wall model](docs/crk-analytic-wall-model.md) and
[pressure compatibility analysis](docs/crk-pressure-compatibility.md)
are ready for review. A local correction can preserve constant pressure
on the nominal geometric lattice. Exact affine balance with the same
trace and volumes would require changes across every interior section.
The sampled controls also show that the signed fit can reverse the
incoming velocity. On 21 December the user agreed to prioritize
constant-pressure equilibrium, conservative traction and compatible
work while preserving the interior CRK force. Measure affine errors.
The [local rest calculation](docs/crk-rest-local.md) balances the
nominal geometric lattice with five adjusted pairs at each wall.
At prescribed uniform pressure the apparent volumes leave a section
mismatch. With the frozen ideal gas pressure update the total load
balances, while gas-only rows beyond the endpoint still accelerate. On 21 December the user excluded changing the fluid
discretization from wall treatment. Preserve the existing CRK volume,
density and interior pressure laws. On 21 December the user requested a joint weak-form
comparison with δ-SPH. Compare support completion, conservative
traction and pressure work, including the effect of different gas and
force traces on the registered reflection states. Measure equilibrium
error and keep the sampled control. Geometric fluid volumes are a separate research
question. Keep the current admission checks and sampled
controls. Require the shared Warp primal path for later integration.
Native and derivative work remain deferred.

Check the stationary adiabatic wall before piston work and then curved
stagnation. Verify each change against the published equations and
applicable reference code. Do not assume an incompressible pressure
extrapolation or introduce an unreferenced stabilizer.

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
