# Configuring simulations

The version-1 configuration contract is shared by Python, YAML/JSON and CLI
validation. Parameter metadata supplies types, documentation, units, constraints,
groups and dependencies for future clients. It lives with the solver and cases;
the browser and warpSPHCases do not maintain another copy of solver defaults.

The strict contract covers all 16 cases in the compressible family, the
14 magnetic benchmark families, `tgv-wc` and `randomFlow`. See the [case catalogue](configuration/README.md) for
case references, physical variants and supported solver combinations. TGV and
random flow include deltaSPH, sun2017DeltaSPH and artificialCompressible (ACSPH).
Other families retain their Python/flat-CaseSpec interfaces pending migration;
unsupported versioned case/solver combinations fail explicitly.

## Run, inspect and validate

From the repository root, in the normal warpSPH environment:

```bash
# Configure and validate: no particle sampling or timesteps.
python -m warpSPHRun --config examples/configuration/sod.yaml --checkConfig \
  --saveResolvedConfig /tmp/sod-setup.json

# CLI values override file values. This actually runs a short case.
python -m warpSPHRun --config examples/configuration/sod.yaml --nx 80 --nSteps 2

# The analogous weakly compressible configuration.
python -m warpSPHRun --config examples/configuration/tgv-wc.yaml --checkConfig

# Discover parameters for the chosen solver, and generate reference Markdown.
python -m warpSPHRun sod --scheme CRKSPH --describeConfig /tmp/sod-schema.json
python -m warpSPHRun tgv-wc --parameterReference /tmp/tgv-parameters.md

# Discover ready and unmigrated cases without sampling particles.
python -m warpSPHRun --configurationCatalogue /tmp/case-catalogue.json
```

Checking imports the runtime and configures the domain and solver. It is not a
pure file lint: it may initialize Warp/CUDA, but does not build a particle system,
compile a timestep, launch a simulation or write a trajectory. Some settings,
including the final timestep and sound speed, are derived during particle setup;
the check output identifies its stage so those preliminary values are not
mistaken for the final initialized configuration.

The CLI reads precision from the configuration before importing warpSPHCore.
An explicit `--precision` overrides it. JSON and YAML use the same strict types:
booleans are not integers, strings are not automatically converted to numbers,
non-finite numbers and unknown fields are rejected. With PyYAML, write scientific
notation as `1.0e-3`, not `1e-3` (which YAML 1.1 reads as a string).

## Magnetic benchmarks

Choose the [magnetic case and preset](mhd_scaffolding.md#running-a-magnetic-case)
together. A preset sets the geometry, resolution, kernel and release clock.
For example, this document selects the 2D Orszag–Tang benchmark.

```yaml
schemaVersion: 1
case: spmhdOrszagTang
variant: ot32
solver:
  scheme: SPMHD
```

The CLI selects FP64 by default for magnetic cases. Use the Warp backend
with CUDA. Select a different preset to change resolution. Use
`simulation.nSteps` or `simulation.tLimit` to stop early.

## Shared CRKSPH settings

Set `solver.commonDefaults` to true for the same CRKSPH numerics across
compressible cases. For example, this complete run document uses the
registered physical inputs for Sod.

```yaml
schemaVersion: 1
case: sod
simulation:
  nx: 256
solver:
  scheme: CRKSPH
  commonDefaults: true
```

Use the same solver block for `linearWave`, `drivenTurbulence` or a new
CRKSPH case. Change physical inputs, resolution, geometry, boundary conditions
and output settings as needed. The equivalent Python selection is
`RunConfiguration('sod', solver={'scheme': 'CRKSPH', 'commonDefaults': True})`.
Use `.prepare()` to inspect the resolved settings without advancing time.

The shared setup uses B7, a compact radius target of four particle spacings,
kernel-mean symmetric pair support, one Owen lattice update per stage,
fresh explicit midpoint stages and adaptive CFL 0.15. It keeps
the native CRKSPH density, limiter, viscosity and compatible work policies.
The runner recomputes the initial step after the case sets up the physical
state and updates it after each accepted step. Case-specific physical
limits, including the driven box's forcing and cooling constraints, remain
active. Time bounds such as `maxDt` use the units of the problem.

For a cold inflow, sound speed alone can permit two particles to cross in
one step. The common clock also limits relative motion. For compact support
radius `R` and velocity `v`, the extra upper bound is
`CFL * min(R) / (n_h * norm(max(v) - min(v)))`, using componentwise
velocity extrema. Uniform translation cancels. The global bound can restrict
distant particles with no interacting pair between them. Use the run settings
`simulation.minDt` and `simulation.maxDt` to bound the step. Set `minDt`
small enough to resolve both signals. If both signals vanish, the clock
uses `maxDt` subject to the usual growth cap. The runtime configuration
defaults to `dtGrowthFactor = 1.1`. The run document does not expose
that field.

The common profile uses the raw midpoint energy predictor unless the run
explicitly requests `solver.crkEnergyPredictor: compatible`. Both use native
compatible pair work for the final update. Reported pressure, entropy and
sound speed use the accepted internal energy and stored density. These
diagnostics alone cannot establish that the intermediate stages were positive.
Other conflicting numerical overrides raise an error. Use a versioned document
or explicit runner keyword arguments to distinguish a requested value from
a legacy `CaseSpec` default. The runner checks the solver again after
sampling. Existing runs without this opt-in retain their case settings.
Configuration checks establish which method runs. Physical accuracy still
requires resolution and problem-specific validation.

For small perturbations use a common FP64 reference across the comparison.
The [example document](../examples/configuration/commonCRKSPH.yaml) sets
`simulation.precision` before the CLI initializes the runtime. With Python,
call `warpSPHBootstrap.bootstrap(precision='float64')` before importing
warpSPH. The shared option does not change precision in a running process.
A wave of amplitude 10⁻⁶ on a unit background can lose its phase and
amplitude in FP32 even when total energy is conserved.

## Cold converging flow

The [Noh example](../examples/configuration/nohCompatibleCRKSPH.yaml)
selects the existing compatible pair-work predictor for the midpoint as well.
It uses the periodic one-dimensional case with a small positive specific
internal energy of 10⁻⁸. The predictor is experimental and requires fresh
midpoint stages. The driven source model currently requires the raw predictor.

```sh
python -m warpSPHRun --config examples/configuration/nohCompatibleCRKSPH.yaml
```

## Equal-spacing two-gas contact

The [two-gas contact example](../examples/configuration/twoGasContactCRKSPH.yaml)
uses CRKSPH with `crkDensityPolicy: sameMaterial` and `crkEvolution: summation`.
Both gases start at rest with pressure 1, densities 1 and 0.25, and the same
particle spacing. The density sum uses neighbors of the same material.
The example selects its numerical settings explicitly because the common
preset fixes the legacy density policy.

```bash
python -m warpSPHRun --config examples/configuration/twoGasContactCRKSPH.yaml
```

At nx 128 and 256 through t = 0.02, the equal-spacing test kept the peak
pressure error below 5 × 10⁻⁷ and the peak spurious speed below 10⁻¹⁵.
With `equalMass: true`, the same policy left local pressure and speed errors
of about 0.355 and 0.0765 at both resolutions. The spacing jump left large
local pressure forces even in a frozen control at uniform pressure, so the
stationary equilibrium result is specific to equal spacing. These are two
different particle layouts for the same continuum discontinuity. For a
solver comparison, export one layout and initialize both solvers from the
same particles, including masses, material labels and support radii. Score
the peak errors against pressure 1 and velocity 0 on the same region and
time interval. A similar large error in another code still fails this test.

## Document structure

```yaml
schemaVersion: 1
case: sod
variant: classic
simulation:
  nx: 400
  precision: float32
  tLimit: 0.15
params:
  left_rho: 1.0
  right_pressure: 0.1
solver:
  scheme: CompSPH
  diffusionParams:
    K: 0.5
```

- `simulation`: the common CaseSpec controls: sampling/discretization, integration,
  timestep, runtime and output. Existing field spellings are retained. Parameters
  with different semantics are not collapsed into a universal `alpha`.
- `params`: physical, geometry and initialization parameters declared by the case,
  plus its existing convenience controls. Descriptions and groups make their
  role explicit. Nullable values mean inheritance only where the descriptor says
  so. For WCSPH, `inviscid` chooses artificial (`alpha`) versus physical (`nu`)
  viscosity; non-default inactive controls in legacy files are diagnosed by
  `--checkConfig`, and explicitly inactive controls in versioned documents fail.
- `solver`: a scheme name and a curated hierarchy of numerical overrides using
  actual solver paths. CompSPH/CRKSPH/Monaghan expose artificial-viscosity and
  conductivity settings; WCSPH exposes its density-diffusion controls; Godunov
  and meshless solvers expose their own reconstruction/Riemann/time controls.
  ACSPH exposes a separate `acParams` block for pseudo-time stepping and
  convergence; it does not inherit WCSPH's density-diffusion block.
- `variant`: a named physical or initialization recipe declared by the case.
  Sod provides `default`, `classic` and `smoothed`; TGV provides `default`,
  `analytic-pressure` and `no-shifting`. These do not reinterpret the existing
  warpSPHCases run labels such as `demo` or `reference`.

Defaults are sourced from CaseSpec, the case's existing defaults/params and the
solver config builders. Descriptors contain no independent copies of those
values. Precedence is common defaults → case defaults → named variant → document
values → CLI flags. Numerical overrides are applied **after** `configureScheme`
and before solver validation and particle construction. A case hook cannot
silently replace an explicit numerical override.

The initial Sod layout is still the original mirrored periodic box. Its `L=2`,
`dim=1` and periodicity are constrained accordingly; arbitrary diaphragm positions
are not advertised as editable until sampling and reference evaluation support
them. The `sod2d` and `sod3d` contracts describe the existing fixed-length
periodic slabs, including transverse sampling and equal-mass controls.

## Execution reporting

The resolved configuration's `execution` section distinguishes the requested
policy, the choice after automatic particle-limit selection, and whole-step
graph admission. For example, `requested: auto`, `selected: graph`, and an
export-related `wholeStep.blockedReason` mean the size policy selected a
graph but the selected output required ordinary stage data. Setup-only
checks have no observed replay or accepted-step outcome.

When a whole-step graph is admitted, `replayLaunches` counts executed replay
attempts and `acceptedReplays` counts only replay results that passed the
runner's acceptance checks. A rebuild retry or eager parity mismatch can
increase `fallbacks` without increasing `acceptedReplays`. A watchdog or
alarm can reject a replay result even when graph validation succeeded.
Right-hand-side graph calls and validated ACSPH pseudo-time replay are
reported separately. Their presence does not establish whole-step replay.
The RHS counts cover its current graph instance. The runner reports whether
the selected path enables integrator status assessment in addition to its
clock, speed and watchdog checks.

Synchronous timing uses CUDA events or a CPU integration wall-clock bracket.
Pipelined timing spans launch through completion and includes overlapped
output work from the preceding step. Compare timings within the same scope.
The run completion output and `--saveResolvedConfig` report observed counts.
An existing automatically written `resolvedConfiguration.json` is updated on
completion with the actual execution section.

## ACSPH outer time integration

Selecting `artificialCompressible` with the outer integration method omitted
uses `forwardEuler`. An explicit choice can be `forwardEuler` or
`explicitEuler`. The dual-time step already computes the complete increment
for one real timestep. Both admitted drivers evaluate it once and apply the
full increment. The inner pseudo-time Runge–Kutta stages remain controlled by
`solver.acParams.rkStages`. [Paper equations and implementation mapping](acsph/PAPER_EQUATIONS.md)

Choices explicitly supplied in a versioned document, flat CLI flag or file,
or as `run(..., integrationScheme=...)` are validated at setup. A prebuilt
legacy `CaseSpec` represents a complete set of values and cannot distinguish
an omitted field from a value equal to its default. If its outer driver
equals a generic or case default, setup can inherit the ACSPH default and
reports that substitution. An incompatible nondefault is rejected.
Dam break and sloshing still use the Python and flat configuration interfaces.
The resolved manifest's `integrator` identifies the actual outer driver.

## Base delta-SPH midpoint and sampled walls

With `deltaSPH` and `symplecticEuler` (the two-stage midpoint variant),
the default uses the velocity of the position drift, $\bar v=(v_n+v_{n+1})/2$.
The fluid density update is
$\rho_{n+1}=\rho_n+\Delta t[-\rho_m\,\mathrm{div}_{x_m}(\bar v)+D_m]$,
where $D_m$ is the configured density diffusion supplied to the corrector.
Setting `timeCentredContinuity=false` uses the predictor velocity
$v_m=v_n+\Delta t\,a_n/2$ in the divergence.

At a sampled free-slip wall, continuity uses the material wall velocity $u_b$.
Viscosity uses $v_g-2[(v_g-u_b)\cdot n]n$, where $v_g$ is the velocity
interpolated from fluid at the ghost point and $n$ is the unit wall normal.
For a stationary flat wall this preserves tangential velocity and reverses
normal velocity. An explicit wall-velocity Dirichlet condition still takes precedence on its prescribed rows. The base artificial-viscosity coefficient uses
$\alpha c_0 H/2$, where $H$ is the compact support radius.

In a run configuration, either scheme accepts `solver.fluid.eosType` set to
`isoThermal` for $p=c_0^2(\rho-\rho_0)$ or `stiffTait` for the power law
below. Both add the configured background pressure. Selecting the pressure
law leaves the separately selected density diffusion and its hydrostatic
correction in place.

### Comparing base delta-SPH with the DualSPHysics scheme inside warpSPH

For fixed support and the same kernel, both use Core's kernel gradient and periodic displacement. With the midpoint integrator and shifting off they share the fluid half-step predictor, full velocity update and trapezoidal position update. For the accepted density, base delta-SPH applies the drift-based additive update above. The DualSPHysics scheme uses the predictor velocity in the midpoint density rate and the rational corrector below.

| Operator | Base delta-SPH defaults | DualSPHysics scheme defaults |
|---|---|---|
| Fluid pressure | Linear isothermal EOS. The Antuono pressure pair uses $p_j-p_i$ when $p_i<0$ in the interior and $p_i+p_j$ otherwise. | Tait EOS, $p_i+p_j$, plus the tensile term below for the cubic spline. |
| Density diffusion | Fourtakas density difference with a linear hydrostatic correction, summed over fluid neighbours. | Mode 1 density ratio, summed over eligible fluid and mDBC wall neighbours, with the separate sweep conditions below. |
| Artificial viscosity | For ordinary particle volumes the mass weight is $m_j\rho_0/\rho_j$. The denominator is $r^2+10^{-14}H^2$. The approaching-pair clamp is optional and off in the default configuration. | The mass weight is $m_j$. The denominator is $r^2+0.01h^2$. Only approaching pairs contribute. A separate factor can scale wall viscosity. Both use $h=H/2$. |
| Physical viscosity | The default projected operator acts along the pair separation. An optional Morris operator uses the full relative velocity. | The laminar operator uses the full relative velocity and the density weighting below. |
| Sampled wall density | The default English pressure reconstruction evaluates the ghost and wall state at each force stage. | Original mDBC fits at the predictor and advances wall density through the corrector with a rest-density floor. DBC and mDBC2 are separate choices. |
| Sampled free-slip wall velocity | Material velocity in continuity. Viscosity reflects the fluid velocity normal to the wall about its material motion. | With mDBC2, material velocity in continuity. Viscosity uses the tangential projection at wet ghosts, with the dry-ghost rule below. |
| Post-step corrections | Particle shifting and the wall contact impulse default on. | Both default off. Enabling either routes through the existing warpSPH implementation. |

For ordinary particle volumes, the published δ-SPH artificial-viscosity
acceleration contains $\rho_0 V_j/\rho_i=m_j\rho_0/(\rho_j\rho_i)$.
The Sun 2017 preset implements this density weight. Base delta-SPH uses
$\bar\rho_{ij}=(\rho_i+\rho_j)/2$ in place of $\rho_i$. Multiplication
by $m_i$ then gives unequal opposite force magnitudes at unequal densities,
even with identical smoothing lengths and antisymmetric kernel gradients.
For such a pair $|F_{ij}|/|F_{ji}|=\rho_i/\rho_j$ in the base scheme.
[Marrone et al., Eq. (5)](https://www.sciencedirect.com/science/article/pii/S0045782510003725) · [Sun et al., Eq. (1)](https://doi.org/10.1016/j.cma.2016.10.028)

## DualSPHysics reference scheme

On a case that supports the reference scheme, select it with
`solver.scheme: DualSPHysics`. The scheme uses the
single-phase fixed-resolution formulation of DualSPHysics 5.4.355.
Its default pressure law is $p=(\rho_0 c_0^2/\gamma)[(\rho/\rho_0)^\gamma-1]$, with $\gamma=7$ and zero background pressure. The compact support is $H=2h$. Write $r=x_i-x_j$ in the periodic minimum image, $u=v_i-v_j$, $G=\nabla_i W_{ij}$ and $E=r\cdot r+0.01h^2$.

**Pressure.** For a sampled pair the acceleration is
$$
a^p_{ij}=-m_j\left[\frac{p_i+p_j}{\rho_i\rho_j}+T_{ij}\right]G .
$$
For Wendland C2, $T_{ij}=0$. For the cubic spline the stock tensile correction is
$$
T_{ij}=\left[\frac{W(|r|)}{W(2h/3)}\right]^4
\left[C(p_i)\frac{p_i}{\rho_i^2}+C(p_j)\frac{p_j}{\rho_j^2}\right],\qquad
C(p)=\begin{cases}0.01&p>0,\\-0.2&p\le0.\end{cases}
$$
The same coefficient enters the equal and opposite sampled-wall pressure load.

**Viscosity.** With $\bar\rho=(\rho_i+\rho_j)/2$, the two single-phase laws in DualSPHysics 5.4.355 are
$$
a^{\mathrm{art}}_{ij}=m_j\alpha c_0 h\frac{\min(0,u\cdot r)}{\bar\rho E}G,
\qquad
a^{\mathrm{lam}}_{ij}=4\nu m_j\frac{r\cdot G}{(\rho_i+\rho_j)E}u .
$$
The artificial term acts on approaching particles. The laminar term dissipates relative tangential velocity as well. The named scheme selects these using `diffusionParams.inviscid`, with `inviscidAlpha` or the kinematic viscosity `viscidNu` (m²/s). `viscoBoundFactor` multiplies contributions from a physical wall neighbour and defaults to one. Both laws and the pressure pair admit $10^{-18}\,\mathrm{m^2}\le |r|^2\le H^2$. The point gradients still use Core's kernel coefficients.

**Density diffusion.** The fixed-support default selects mode 1. For fluid particle $i$ beside an original mDBC wall, its contribution is
$$
D_i=\delta Hc_0\sum_{j\in F_i\cup B_i}m_j\left(\frac{\rho_i}{\rho_j}-1\right)\frac{r\cdot G}{E}.
$$
Here $F_i$ contains fluid neighbours, $B_i$ contains physical boundary particles, and $\delta$ is dimensionless. With DBC, an eligible physical boundary neighbour marks the mode-1 sum for cancellation if the boundary sweep writes its result. Mode 0 disables density diffusion. Modes 2 and 3 apply the following hydrostatic correction on fluid pairs:
$$
\Delta\rho_H=\rho_0\left[\left(1+\frac{\gamma |g_z|r_z}{c_0^2}\right)^{1/\gamma}-1\right],\qquad
D_{ij}=-\delta H c_0\frac{m_j}{\rho_j}(\rho_j-\rho_i-\Delta\rho_H)\frac{r\cdot G}{E}.
$$
The vertical coordinate $z$ is the second stored coordinate in a planar tank. In mode 2 an eligible physical wall neighbour likewise marks the whole sum for cancellation if the boundary sweep writes. Mode 3 keeps the fluid sum next to a wall. These options are `dualsphysicsNone`, `dualsphysicsDDT1`, `dualsphysicsDDT2` and `dualsphysicsDDT2Full`, respectively. The named scheme follows the 5.4.355 CPU solver on both Warp devices. For each fluid particle, the reference evaluates the fluid neighbours and wall neighbours in separate sweeps. A sweep writes its diffusion sum or its wall cancellation when any of the following holds: shifting is enabled, its continuity rate is nonzero, its pressure plus viscosity acceleration has a nonzero component, or its maximum positive $u\cdot r/E$ exceeds zero. External acceleration is added later. If neither sweep writes, the diffusion rate is zero. Native DualSPHysics GPU tests the combined sweeps once. These conditions can give different results on the same particles.

**Original mDBC and DBC walls.** The named sampled-wall preset uses original mDBC (`SlipMode=1`). On the predictor it fits fluid density and gradient at the ghost site $g$ and extrapolates $\widehat\rho_b=\rho_g+(x_b-x_g)\cdot\nabla\rho_g$. At $|\det A|<10^{-3}$ it uses a Shepard average when the kernel sum is positive and $\rho_0$ otherwise. A zero ghost offset keeps the entering density. DBC uses the entering wall density directly. Each stage computes the wall continuity rate from fluid neighbours and the prescribed physical wall velocity:
$$
R_b=\sum_{j\in F_b}m_j\frac{\rho_b}{\rho_j}(v_b-v_j)\cdot\nabla_b W_{bj}.
$$
The half-step wall density is $\max(\rho_0,\widehat\rho_b+\Delta t R_b^n/2)$. The final density is $\max(\rho_0,\widehat\rho_b(1+q_b/2)/(1-q_b/2))$, where $q_b=\Delta t R_b^m/\rho_b^m$. Original mDBC fits once per step. Select `dualsphysicsDBC` for DBC. For mDBC2 walls, continuity uses the physical wall velocity $u_b$ at each force stage. With $T=I-nn^T$, the viscous reference velocity is $T v_g$ for a submerged free-slip ghost and $T(2u_b-v_g)$ for a submerged no-slip ghost, where $v_g=\sum_j (m_j/\rho_j)W_{gj}v_j / \sum_j (m_j/\rho_j)W_{gj}$ for a submerged ghost. The submergence test is $-\sum_j(m_j/\rho_j)(x_g-x_j)\cdot\nabla_g W_{gj}>0$. At a dry ghost the projection uses the wall motion. A zero wall-to-ghost offset has no normal and keeps the physical velocity. DualSPHysics CPU skips its tangent write on that row. The mDBC2 density fit, inactive-wall mass and accepted wall density still differ. Shifting and the separate no-penetration correction are opt-in.

The scheme selects the shared symplectic predictor and corrector. With
$R=\dot\rho$ the complete continuity and diffusion rate, $a$ the total
acceleration, and $m$ the predicted midpoint, the unshifted fluid update is

$$
(x_m,v_m,\rho_m)=(x_n,v_n,\rho_n)+\tfrac12\Delta t\,(v_n,a_n,R_n),
\qquad
v_{n+1}=v_n+\Delta t\,a_m,\qquad
x_{n+1}=x_n+\tfrac12\Delta t\,(v_n+v_{n+1}).
$$

The accepted fluid density is
$\rho_{n+1}=\rho_n(1+q/2)/(1-q/2)$ with $q=\Delta t\,R_m/\rho_m$.
The runner selects this stepper through the scheme registration, including
on cases with a different default integrator. In the earlier Re = 10 channel comparison,
the integrated near-wall transverse pressure work over 8–10 s is
9.347 µJ/kg, compared with 0.3855 µJ/kg from DualSPHysics.
[Operator qualification and remaining stages](../DUALSPHYSICS_PLAN.md)

### Analytic no-slip walls in the periodic cylinder array

The analytic comparison uses warpSPH's existing mirror boundary with the
selected fluid scheme. DualSPHysics 5.4 itself uses sampled walls. For a
stationary disc let $\Omega_b$ be the part of its area inside particle $i$'s
support, $G_b=\int_{\Omega_b}\nabla_iW\,dA$ and
$I_b=\int_{\Omega_b}-W'(r)/r\,dA$. The wall contributions at each force
evaluation are

$$
\dot\rho_i^{\,b}=2\rho_i v_i\cdot G_b,\qquad
a_i^{p,b}=-\frac{2p_i}{\rho_i}G_b,\qquad
a_i^{\nu,b}=-4\nu I_b v_i .
$$

Mirroring gives $p_b=p_i$, $\rho_b=\rho_i$ and $v_b=-v_i$. Thus the wall
factor $\rho_i/\rho_b-1$ in mode 1 vanishes pointwise. The fluid sweep
still computes mode 1 with its original write condition. An extrapolated
wall pressure cannot use this argument. The analytic viscous term uses
the Morris integral, without the sampled pair's $0.01h^2$ regularization.
The DualSPHysics fluid pairs retain the laminar equation above even when
the element viscosity is Morris. The measured comparison therefore tests
the whole wall model, including its density and velocity extensions.

## Sun 2017 cylinder wake

The `cylinderWake` case with `sun2017DeltaSPH` defaults to Wendland C2,
Runge–Kutta 4, frozen diffusion across its stages, and acoustic CFL 1.5.
Explicitly selecting `symplecticEuler` uses the local alternative with fresh
diffusion at each stage. Use `deltaSPH` for independently configurable kernel,
integrator and CFL. The Sun preset applies to the sampled periodic wake. Its
geometry differs from the open-boundary cylinder in the paper. [Sun et al. (2017)](https://doi.org/10.1016/j.cma.2016.10.028)

Use `params.targetDt` for the startup seed. An explicit `simulation.dt`
conflicts with this case's initialization. If `soundSpeed` is omitted, the
case derives the sound speed from the seed and the initialized flow. Adaptive
timing then applies the Sun timestep constraints and growth limits. Set
`adaptiveDt=false` to keep the startup timestep. Prescribing `soundSpeed`
selects the historical fixed-step mode with `targetDt` as the actual step.
An explicit adaptive request conflicts with that mode. The resolved
`timestepPolicy` records the sound-speed mode, target and effective
adaptivity, and the initialized simulation configuration records the actual
timestep. Fixed steps can exceed the paper's acoustic bound.

## Structured and derived case parameters

Descriptors support typed vectors and arrays of objects. For example,
[Woodward–Colella](../examples/configuration/woodward.yaml) declares contiguous
`regions` with `begin`, `end`, `pressure` and `density`. Nested validation reports
the failing path, such as `params.regions[0].pressure`. Random-flow obstacle
placement uses a two-component `obstacleOffset` vector, with shape names sourced
from the existing geometry presets.

Some existing parameters are derived or legacy placeholders rather than useful
editable controls. Kidder derives its geometry index `nu=dim` and
`gamma=1+2/dim`; conflicting explicit values fail. Its integration duration and
Sedov's duration are derived during initialization. Unused compatibility fields
are documented as read-only/deprecated. Defaults keep their original behavior;
the contract does not silently offer a slider for an ignored quantity.

## Python

```python
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')

from warpSPH.runner import RunConfiguration, resolvedConfiguration

config = RunConfiguration.load('examples/configuration/sod.yaml')
ctx = config.prepare()                 # configuration only, no particle sampling
setup = resolvedConfiguration(ctx)
result = config.run()                  # normal runner, no visualization dependency
actual = resolvedConfiguration(result.ctx)
```

Python construction has the same checks as file loading:

```python
config = RunConfiguration('sod', variant='classic',
    simulation={'nx': 80, 'nSteps': 2},
    solver={'scheme': 'CRKSPH', 'diffusionParams': {'K': 0.5}})
config.save('/tmp/my-sod.yaml')
```

Bootstrap remains explicit in Python because scalar precision is locked at the
first heavy import. The existing `run(case, ...)`, CaseSpec, case hooks and flat
configuration files remain usable. Existing arbitrary case-specific experiments
are not silently subjected to a partly migrated schema; opt into the strict
contract through RunConfiguration or a versioned file.

## Mach 0.1 Gresho vortex with CRKSPH

The [Gresho Python example](../examples/configuration/greshoCRKSPH.py)
reproduces the 64² FP64 Spheral parameter control in warpSPH. It uses
QuinticSpline, a support radius target of 4.53 particle spacings, CFL 0.25,
and the native fresh midpoint stages. The CRK viscosity test uses kernel
scale 3.0 and one-sided work, with the monotone pair-velocity clamp disabled.
The case adds a uniform pressure offset to reach nominal Mach 0.1, rebuilds
the thermodynamic state, and recomputes the acoustic timestep from the new
sound speed.

From the repository root in the `warp` environment:

```bash
PYTHONPATH=src:scripts python examples/configuration/greshoCRKSPH.py --check-only
PYTHONPATH=src:scripts python examples/configuration/greshoCRKSPH.py --output reports/gresho-crksph
```

The first command samples particles on CPU and reports the initial Mach number
and timestep. The GPU run publishes accepted steps to the viewer and writes
VisPy video and state checkpoints under the output directory. Use `--nx`
to change resolution and give each run a new output directory.

For an independent reference run, import the same initial particle arrays
and verify the physical support radii after converting to inverse smoothing
tensors. The matched quintic has extent 3 in Spheral coordinates, hence
`H = (3 / R) I` for compact radius `R`. The example retains warpSPH's
native partition of compatible pair work and raw midpoint predictor.

Compare each run to the steady analytic solution at the same physical
times, using the actual particle radii. Check the radial and tangential
velocity errors, kinetic energy and positivity separately. Recompute
pressure from accepted density and internal energy. For this low-Mach
case, normalize its RMS error by the pressure variation that supports
the vortex, `3 + 4 ln(2) − 5` (about 0.773). Normalization by the large
background pressure hides damage to the balance. A complete trajectory
or an accurate total energy alone does not establish a steady vortex.

## Reproducibility and discovery

`--saveResolvedConfig` writes the requested versioned document, effective
CaseSpec, actual simulation/solver configurations, package versions, source Git
revisions and dirty flags when available. The manifest states whether it came
from the check stage or a fully initialized run. Recorded/plot-producing runs
using the new contract also write `resolvedConfiguration.json` alongside the
existing `caseSpec.json` and `config.json`. A manifest is evidence, not an input
document: reload its `requested` object, or use the saved CaseSpec for legacy
replay. Uncommitted source changes require their own saved patch; a dirty flag
alone does not preserve those changes.

Setup rejects a disabled detector when the registered geometry contains
exposed liquid. A periodic search wrapper or disabled particle shifting does
not remove that requirement. The resolved manifest's `surfaceDetection`
section records whether detection is required and enabled. The
`stage-detector-configured` status identifies the built-in stages that can
evaluate the detector. A configuration check does not sample particles or
verify the resulting classifications. `projection-unqualified` identifies
DFSPH and IISPH diagnostics whose current projection stage does not call
the configured detector. Setup warns on these exposed cases.

`configurationSchema(case, scheme)` returns JSON Schema with `x-group`, `x-units`,
`x-applies-when`, `x-applies-when-any`, `x-derived-from` and
`x-supported-schemes` annotations, plus standard `readOnly`/`deprecated` flags. Structural/type/bounds
checks are represented in the schema. Cross-parameter and actual solver checks
are authoritative in RunConfiguration.resolve/prepare; JSON Schema alone is
not a guarantee that a numerical configuration is suitable or stable.

The [generated case references](configuration/README.md) cover each migrated
case's default solver, with a separate ACSPH TGV reference. Regenerate a reference
using `--parameterReference` after editing descriptors.

To migrate another case, add complete `parameterDefinitions`, constrain any
fixed `simulationParameters`, declare `supportedSchemes` and optional `variants`
and `validateConfiguration`. Reuse descriptors from `cases/common/parameters.py`
when meaning and units agree. Add formulation-specific controls to
`solverParameters` only when that solver consumes them. Compare defaults and a
short configured run against the existing Python path before enabling the case.

## Using existing warpSPHCases recipes

`RunConfiguration.fromOverrides(case, overrides)` converts sparse runner keyword
arguments through the same strict validation. It accepts the existing
`RunEntry.caseSpecOverrides()` representation. Recipe labels such as `reference`
are kept separate from the core case's physical `variant`; no recipe catalogue
or numerical default is copied into the solver.

The optional bridge example requires an installed `warpSPHCases` package:

```bash
python examples/configuration/case_recipes.py --root ../warpSPHCases \
  --page sod --run CompSPH__default__nx400 --output /tmp/sod-recipe.yaml
python -m warpSPHRun --config /tmp/sod-recipe.yaml --checkConfig

# Audit every public recipe; unmigrated cases are reported as skipped.
python examples/configuration/case_recipes.py --root ../warpSPHCases \
  --audit --output /tmp/recipe-audit.json
```

These commands export/validate recipes without changing warpSPHCases. Its regular
runner has not been switched over, and the daemon/browser do not yet consume the
schema. This contract is the prerequisite for those integrations.

To exercise all ready case defaults through versioned files in separate processes:

```bash
python examples/configuration/check_catalogue.py --steps 5 --nx 64 \
  --outputRoot ../warpSPHDevelopment/core/my-new-config-smoke
```

Use a fresh output directory. Omitting `--steps` checks setup without constructing
particles; positive values run the normal solver. These are smoke checks, not
resolution/convergence or physical benchmark validation.
