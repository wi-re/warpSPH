# Meshless case initialization and boundaries

MFM and MFV integrate `Q = (m, m v, E)` with density `m / V`, where `V` is the
number-volume partition returned by `MeshlessWarp`. The active integrator is
`ConservedLagrangian`: MFM defaults to SSPRK and MFV to Hancock. The usual SPH
primitive-field boundary hooks do not update this conserved state.

## Reflected analytic walls

Use the [matching Warp builds](../README.md#install) of Core, warpSPH and warpSPHBoundaries.
Select `--scheme MFM` or `--scheme MFV` with `--wallRepresentation reflected`.
The registered examples include `closedBox`, `piston`, `shockReflection`,
`cylinderCompression`, `sodCylinder` and `bowShock`. Use single-gas B7,
nonperiodic geometry, free slip, constant translating bodies, `closure=none`
and the standard time scheme for each method. The sampled cases keep their
existing defaults. The reflected cases use no sampled wall particles.
For a fixed wedge select `sodCylinder --obstacleShape polygon`. Use the
[finite-edge share](crk-analytic-wall-model.md#polygon-obstacles) for $J$
in the geometry and slope sums below. Pressure uses the actual edges.

### Geometry and reconstruction

The gas discretization uses the matrix gradient and conservative pair
construction of [Hopkins (2015), equations 12–19](https://arxiv.org/pdf/1409.7395#page=6).
The reflected continuation and physical traction below are experimental.
There is no Spheral meshless wall reference in the paired implementation.

For each stage, use the [existing slip charts](crk-analytic-wall-model.md#reflected-walls-in-two-dimensions).
For image displacement $d=x_{j'}-x_i$ and positive image measure $J$,
let $w=J W(d,h_i)$. Add $w$, $w d d^T$ and the positive-weight count
to Core's raw number sum, second moment and count, respectively.
`MeshlessWarp.build` calls `complete_moments` once before it computes
$V_i=1/\omega_i$ and the conditioned inverse $E_i^{-1}$. The initialization
preserves each original gas cell's mass and total energy. Consequently a
truncated or off-phase initial lattice can have a pressure offset at startup.
Use $\rho_i=m_i/V_i$ everywhere, including after MFV mass exchange.

For gas order 2 the scalar gradient increment is
$E_i^{-1}\sum_{j'} w(f_j-f_i)d$ for pressure and density.
The velocity increment is
$\sum_{j'}w(v_{j'}-v_i)d^T E_i^{-1}$ with
$v_{j'}=v_j-2n[(v_j-U_b)\cdot n]$ at a plane.
The right-angle chart composes reflections. The disc chart uses its own
normal and area measure. The normal equations then use the same weights
on both sides. Apply Core's deficient-row policy and the ordinary gas
limiter. For order 1 omit slopes. Images enter no advective gas flux.
The 2D search includes signed image reach while the physical kernel still
uses $h_i$. A change in position, support or prescribed pose invalidates
reuse of the endpoint geometry.

### Conserved wall source

At a free-slip impermeable face, $(v_* - U_b)\cdot n=0$. In the lab
frame, moving-face mass and advective momentum fluxes vanish and the
pressure power is $p_* U_b\cdot n$. With $F_{ib}$ the gas force, add

$$
 \dot Q_i^{\,b}=(0,F_{ib},F_{ib}\cdot U_b),\qquad R_b=-\sum_i F_{ib}.
$$

The interval projection uses the real gas faces' unit-pressure force
$-\sum_j A_{ij}$ and normalizes shares to a unit endpoint area. The planar
law uses $F_{ib}=-2V_i p^*_{ib}G_{ib}$, with $G_{ib}$ the integrated kernel
gradient pointing into the solid. Both use the
[shared incident pressure](crk-analytic-wall-model.md#other-compressible-sph-consumers).
The wall trace uses stage primitives even with order-2 gas reconstruction.
Hancock predicts the gas faces only. These choices give no second-order
accuracy guarantee at the wall.

MFM takes two SSPRK evaluations at the start and end poses with weights
$(1/2,1/2)$. MFV uses the single Hancock rate, including the usual limited
mass exchange on real gas faces. For constant $U_b$, the accepted work
is $-\Delta t\sum_b U_b\cdot\sum_s b_s R_b^s$. Measure it against the
change in total conserved energy. The accepted pressure channel stores
the weighted body reaction. Per-element loads belong to their individual
stages. A stationary face supplies impulse and zero energy.

A specular partner doubles the normal approach speed $a>0$. The usual
$2C h_i/v_{\rm sig}$ gives $C h_i/(c_i+a)$ for this pair. Take the smaller
of that and the gas timestep before the existing Courant length rescaling.
The prescribed poses advance on the conserved integrator's stage clock.

### Validation scope

Use `scripts/probe_crkWallControl.py` with trajectory storage. The interval
probe exports `weightedReaction` for these methods. MFV planar recordings
carry `gasMass` on every saved frame. Compare the initial closed box, signed
piston work, axial isentropic flow, stationary cylinder shock and moving disc
using the paired curvatureBoundaries application reports. A conserved mass
budget tests the flux. Measure signed centre clearance independently.
Outer wall and disc penetrations remain open, including on flat faces.

## Pressure equilibrium (`hydrostatic`)

This case is a periodic dense square or ellipse at uniform pressure, without
gravity. Both meshless methods have a native regular-lattice initializer. Cell
masses carry the requested density jump, supports come from the number density,
and thermal energy is `P V / (gamma - 1)` using the first RHS's actual geometry.
This prevents the initial primitive refresh from introducing a pressure jump.
No SPH mass-weighted support adaptation or CRK density renormalization is used.
No equilibrium correction is applied during evolution.

Both the common-gamma case and the `twoGas` variant (gamma 1.4 and 5/3) are
supported. `advectedEllipse` combines two material EOS entries, an elliptical
inclusion and a common translation. Each particle's gamma is used consistently
for initial energy, primitive refresh, sound speeds, prediction and Riemann
states. The scalar-gamma path remains available without a material table.

Material IDs denote pure fluids. MFM retains zero mass flux everywhere. MFV
uses a contact-moving, zero-mass-flux face between different material IDs, while
retaining its mass exchange within each fluid. Pair momentum and pressure work
remain antisymmetric; each material's total mass is conserved up to arithmetic
roundoff. This is an immiscible-material interface treatment, not a mixed-species
EOS or a species-mixing model. Negative thermal energy on the explicit material
path remains visible rather than being repaired by a pressure floor.

`closure=none` remains the general default; the graph projection is not required
to balance this regular contact.

The separate gravity-driven `hydrostaticColumn` tank is still outside meshless
support. It requires gravity in the conserved momentum and energy sources,
consistent source prediction/reconstruction, wall face fluxes and free-surface
pressure treatment. Adding its case name to the meshless scheme list would not
supply those numerical operators.

## Noh

The native periodic 1D Noh setup already runs with both methods. Use float64 for
the cold inflow: subtracting kinetic from total energy in float32 can lose the
small thermal energy and yield nonpositive internal energies even when the
shock-density metric looks accurate. The matrix uses the same explicit
`uAmbient=1e-8` and float64 for all Noh methods. Exactly cold runs remain possible,
but positive thermal energy is not a meaningful invariant for their unshocked gas.

`outerBoundary=open` is supported for MFM/MFV with `closure=none`. The native
cell-centred initial particles, masses and IDs are retained, and the execution
domain becomes nonperiodic. Exterior quadrature particles complete the number
volumes and supply the analytical incoming density, velocity and thermal
energy at every temporal stage. Their positions follow the incoming streams;
they are not integrated, exported or counted as physical fluid particles.
Resolved configurations with `periodic=false` reproduce the same initial lattice.

This is an analytic Lagrangian inflow reservoir, labeled as such in exported
`boundaryTreatment` metadata. It differs from the SPH open-edge route, which
only removes periodic seam interactions. The physical domain has finite
Lagrangian mass: stop before the shock reaches its material edge,
`t < (L/2)/(1+v_s)`. The default L=2 and t=0.6 satisfy this limit; the setup
rejects longer requests unless L is enlarged. This route does not implement
ongoing particle injection at a fixed Eulerian boundary.

The reservoir supplies exterior pressure work and, for MFV, numerical mass and
energy exchange. Full-fluid energy is therefore not an exact closed-system
invariant. The native periodic route remains available for retained comparisons.

## Planar Kidder

The meshless sampler uses physical shell masses and a number-density support.
The first and last `band` particles follow the analytical Lagrangian trajectory.
At every RHS stage their positions are prescribed before geometry construction;
then momentum and thermal energy are prescribed on that geometry. The accepted
state repeats this operation after temporal combination. Boundary particle
masses stay fixed in MFM and MFV; MFV interior particles may exchange mass.
The remaining interior evolves through the ordinary reconstructed Riemann flux.

The prescribed bands are external reservoirs: they supply momentum and work,
so the complete shell's total energy is not a closed-system invariant. Near the
exposed ends, number-volume deficiency means `m/V` differs from analytical
boundary density; comparisons exclude the driven bands, as in the SPH case.
Use sufficiently wide bands to keep this edge error outside the fluid interior.
The native controls (`n_h=4`, `band=10`) provide this buffer.

Only `dim=1` and `closure=none` are supported for this route. A global zero-face-
sum projection on a graph with exposed ends cannot represent the prescribed
boundary pressures. Cylindrical/spherical shells need their own sampling and
geometric terms. The timestep uses the meshless signal-speed dispatcher, rather
than the SPH acoustic timestep previously attached to Kidder.

Examples (run from an environment with the sibling packages installed):

```bash
warpsph-run hydrostatic --scheme MFM --nx 100 --tLimit 7
warpsph-run hydrostatic --scheme MFV --nx 100 --tLimit 7
warpsph-run noh --scheme MFM --nx 256 --precision float64
warpsph-run kidder --scheme MFV --nx 200 --precision float64
```

Versioned examples for the unequal-gamma contact and open-edge inflow:

```bash
warpsph-run --config examples/configuration/hydrostaticMeshless.yaml
warpsph-run --config examples/configuration/nohMeshlessOpen.yaml
```

Override `--scheme MFM` or `--scheme MFV` to compare the methods. The open Noh
example chooses float64 before imports; its configured reservoir is retained
when rerunning a saved nonperiodic configuration.

## Prescribed thermal state in driven bands

`DrivenParticles` retains its trajectory and `(velocity, pressure)` primitive
callback. Passing an additional `specificInternalEnergy(time, positions)`
callback instead prescribes u, forms `E=m*u+KE`, and lets pressure follow the
fresh geometric volume. The primitive callback may return `(velocity, None)`
in this mode. u must be finite and positive. It is a driven fluid reservoir,
not an impermeable conducting-wall or physical heat-diffusion model.

The prescribed initial state is applied before the first diagnostic. Accepted
projections accumulate `state.boundaryProjectionBudget` (FP64 thermal and
kinetic energy changes); stage calls do not advance it. The counter records
projection exchanges, not all reservoir flux or mechanical-reaction work.
[CPU controls and limits](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/thermal_state_qualification_2026-10-27.md).
