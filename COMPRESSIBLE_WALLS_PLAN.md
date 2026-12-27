# Compressible walls — current plan

Updated 27 December 2026. Index: [PLANS.md](PLANS.md).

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

## Analytic wall extensions

**Integration, 27 December.** The user requested merging through dev into
main across the three repositories. Keep reflected walls opt-in and sampled
defaults unchanged. The [paired cases](docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair)
show the supported geometries. Containment, narrow gaps, FP32 side torque
and exact wedge restart agreement remain open.

**Matched volume trial, 26 December.** The approved 2D reflected CRKSPH
trial uses the existing apparent area for force, reaction and work.
Against the density-area control at a466f109, observed outer-box exits
disappeared in the Sod runs but obstacle penetration increased. Moving
disc work closes. The CUDA FP32 bow-shock side torque fails its resolved
signal check. Keep sampled defaults. See the [wall model](docs/crk-analytic-wall-model.md#polygon-obstacles)
and the paired boundary checkout's measurements and videos in `results/crk-sidewalls-20261226/matched.md`.

**Merge criterion, 26 December.** The user selected 2D polygon obstacles
and deferred 3D. All seven reflected schemes finished the wedge. CRKSPH
also ran a pentagon with sampled and reflected walls. The solver checks
the placed convex loop before search. The tighter donor scan preserves
the recorded wedge trajectory. Containment, cost and inverse donors in
thin passages remain open. Keep obstacles isolated.

On 26 December the user requested CompSPH, Monaghan and PESPH first,
then Godunov SPH, MFM and finally MFV. This supersedes the original
deferral. Keep gas reconstruction, pressure, support and energy laws
with their owners. Use existing element adjacencies and body reactions.
Compare smooth compression with the exact solution, then shock and
moving-disc cases. Check work, containment and positivity before
considering any production recommendation. Keep sampled defaults.

The four additional SPH schemes ran the three registered examples on
CUDA. The [shared derivation](docs/crk-analytic-wall-model.md#other-compressible-sph-consumers)
and [pressure-energy sums](docs/pesph.md#reflected-analytic-walls) describe
the implemented physics. The paired curvatureBoundaries checkout holds
the measurements under `results/compressible-walls-20261226/comparison.md`.
Disc crossings occurred on every scheme. Monaghan and PESPH also finished
the shock case with gas centres outside the box. Keep containment open.

On 26 December the user authorized geometry changes in a separate linked
Core worktree. [MFM and MFV](docs/meshless.md#reflected-analytic-walls)
now complete the raw moments and gas slopes, retain the prescribed wall
motion and apply impermeable pressure work to the conserved state.
Both orders ran on CUDA. Geometry reuse now restores the requested
wall placement after another stage moves shared elements. Repeating both
moving-disc runs preserved all saved gas fields.

[Track E](COMPRESSIBLE_SPH_PLAN.md#track-e--mfm--mfv-migrating-from-warpsphcore-into-the-frontend)
records the wall-free shock investigation. At a flat wall, neighbouring
rows still have opposing transverse accelerations in uniform gas. Keep
the wall-area mismatch and containment open independently of the
gas-only error. See `results/meshless-dynamics-20261226/comparison.md`
and `results/meshless-walls-20261226/comparison.md` in curvatureBoundaries.

## CRKSPH analytic wall review

**Scope confirmed 25 December.** Evaluate analytic walls with the
existing CRKSPH gas laws everywhere. Keep the volume, density, EOS,
gas-pair pressure and compatible work laws fixed. Exclude proximity
switches and replacement fluid discretizations. If a matched control
shares a problem, report that evidence and isolate any additional
wall error. Repairing the fluid scheme is outside this investigation.

**Signed contact, 25 December.** Continue the same reflected geometry
through contact. Preserve the real gas motion, physical support and
traction. Measure penetration independently of numerical validity.
Leave a possible analogue of noPenShift for later evaluation.

**Applications, 26 December.** The user requested broader applications
including a compressing cylinder. Check axial piston compression against
uniform isentropic flow, a Sod shock incident on a fixed cylinder, and
a translating cylinder approaching an end wall with lateral escape.
Use the existing sampled and reflected models. Track energy, wall work,
clearance and resolved flow separately. A rigid disc cannot shrink.

**Current result.** The registered cylinderCompression case finished
a 2:1 piston stroke with both wall treatments. In sodCylinder the
reflected side-wall penetration reaches 0.45 initial spacings before
impact at both resolutions. The finer sampled control failed after
gas crossed the channel walls. The moving-disc squeeze agrees closely
on displaced gas mass but shows a rear pressure difference. Keep
sampled defaults. Resolve early side-wall motion and check pressure
refinement before qualification. See the boundary checkout's
`docs/derivations/crk-applications.md` and
`results/crk-applications-20261226/comparison.md`.

**Curvature comparison, 26 December.** The user suggested a triangular
wedge. Its exterior corner has no unique single-face reflection and a
wedge the size of the disc would mix face regions at the observed support.
Use the flat Sedov faces as a separate loading check. See the paired
boundary checkout's `docs/derivations/crk-wake-work.md` and
`results/crk-wake-20261226/forces.md`.

**Wall crossing.** A real gas particle centre passes from the gas side
or the surface into the solid. Use the physical surface at the same
time as the particle for both sampled and analytic walls. The signed
gap is positive in gas. Zero is contact. A change from a nonnegative
gap to a negative gap is a crossing. Kernel overlap alone is normal.
For Sedov use `min(1 - abs(x), 1 - abs(y))`. For the disc use
`norm(x - centre(t)) - radius`. Count each penetrating gas particle
once per check. Report the first observed negative gap, particle ID,
time and depth separately for trial stages and accepted states.
A rejected midpoint is a trial penetration. Discrete observations
alone do not establish the exact crossing time.

On 21 December 2026 the user requested work on separate branches in
warpSPH and curvatureBoundaries, starting in 1D where feasible. The
26 December direction above supersedes the initial deferral. Follow the
boundary repository's active plan on both branches. On 22 December the
user directed that separate worktrees and dedicated experimental branches
continue clear follow-ups after each review, including investigating failures.

On 21 December the user agreed to prioritize constant-pressure
equilibrium, conservative traction and compatible work, measure
affine errors and exclude changes to the fluid discretization.
Preserve the existing volume, density and interior pressure laws.
The [pressure compatibility analysis](docs/crk-pressure-compatibility.md)
and [local rest calculation](docs/crk-rest-local.md) identify the
limitations of a wall correction at fixed interior stress.

The joint [weak pressure comparison](docs/crk-analytic-wall-model.md#what-survives-the-weak-pressure-and-work-comparison)
motivated the 1D continuation requested on 21 December. The
[adaptive replay](docs/crk-analytic-wall-model.md#adaptive-support-from-the-incident-gas)
favors the incident gas count for the support solve. Force
concentration during recession and a residual at rest remain.

The [live 1D experiment](docs/crk-analytic-wall-model.md#live-stationary-intervals)
approved on 21 December is complete on the separate branches. Both
registered columns retain positive states, containment and compatible
energy. The stationary box loses equilibrium and the reflected shock
has a local pressure overshoot. Keep sampled defaults. The initial
density error comes mainly through the gas apparent volumes. Repulsive
endpoint forces alone cannot restore equilibrium at the measured state.
See `curvatureBoundaries/results/crk-rest-20261222/README.md` for the
bounds and `curvatureBoundaries/results/crk-live-20261221/README.md`
for the coupled runs.

The [reflected gas experiment](docs/crk-analytic-wall-model.md#reflected-gas-at-stationary-intervals)
approved on 22 December is complete on the two stationary controls.
It brings rest drift near sampled levels and retains compatible work.
Force concentration increases and the late shock overshoot tracks
the initial particle mass jump. See
`curvatureBoundaries/results/crk-reflected-20261222/README.md`.

The approved [1D piston experiment](docs/crk-analytic-wall-model.md#translating-interval-piston)
closes against signed work in both directions. Small startup gaps,
load concentration and local entropy decreases limit the result.
Keep sampled defaults. See `curvatureBoundaries/results/crk-piston-20261222/README.md`.

On 23 December the user requested the [2D reflected wall experiment](docs/crk-analytic-wall-model.md#reflected-walls-in-two-dimensions).
Use the present Fluxbridge disc and directed-edge terms. The registered
Mach-three disc crosses the gas at the first midpoint. In the Sedov
box, centres cross near shock arrival and subsequently return to the
gas side. Work closes but the continuous traction weights leave a
discrete force residual. Keep containment and
shock qualification open. A [contact analysis](docs/crk-analytic-wall-model.md#what-would-be-needed-at-first-contact)
records the kinematic and work constraints. No impact model is active.
See `curvatureBoundaries/results/crk-bow-20261222/README.md`.
Native and derivative work remain deferred.

On 25 December the user chose to derive the missing wall load from
the existing CRK pair force before considering any impact law.
The pressure derivation gives a local force and work construction on
an aligned strip. The registered bow shock has a constant-pressure
gas torque around the disc. Its gas volumes also exclude exact affine
balance everywhere with physical pressure traction. Pressure alone
cannot change the first midpoint drift. Keep equilibrium, compatible
work and containment open, with the interior force and sampled
defaults unchanged. See the paired boundary checkout's
`docs/derivations/crk-planar-compatibility.md` and
`results/crk-pressure-20261225/README.md`.

On 25 December the user preferred one gas law throughout. Exclude
changes of gas treatment triggered by distance to a wall. The 1D
simplex projection can drop a finite wall share at a support crossing.
The paired boundary derivation `docs/derivations/crk-support-crossings.md`
checks both piston directions and shock reflection. Continuity remains
open. Preserve the sampled defaults.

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
