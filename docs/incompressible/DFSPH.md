# DFSPH constraints, operators and integration

`dfsph` is the native DFSPH scheme, built on IISPH's rest-volume operators,
exact diagonal and static boundary coupling. Select it with `--scheme dfsph`.
`dfsphPredictor` and `dfsphShift` select the other native compositions. Legacy
runtime paths are retired; see [migration and policy differences](MIGRATION.md). See
[IISPH.md](IISPH.md) for the shared spatial API and boundary restrictions.

The native default now includes the reference weak-factor cutoff and the
selected 0.9ρ₀ sampling-recovery gate in all three DFSPH orderings. Matched
particle/analytic-wall tests recover bulk dynamics and remove the persistent
sparse surface layer. Pressure transients, packing, containment and broader
qualification remain open. See [Sampling recovery](SAMPLING_RECOVERY.md) for
the current rule, configuration, common initialization and curated evidence.

The investigations below retain their experiment-time defaults and failures,
including the period when the gate was opt-in. They are a chronological
record; the linked guide defines the current shared policy.

The velocity-divergence projection is independently responsible for pressure
response: it must remove compressive velocity modes while retaining
solenoidal motion, without the density stage. A small correction in a coupled
run is not a qualification of this property. The periodic Fourier-mode
regression exercises that standalone response, momentum conservation and
density/timestep units. Diagnostic TGV runs with density correction removed
isolate the density-stage distortion; they still accumulate density drift and
do not qualify a divergence-only production scheme. Tightening the divergence
threshold alone does not resolve the coupled signed-pressure failure.

## Configuration and state

`IncompressibleSPHConfig.dfsph.density` and `.divergence` hold independent
`DFSPHProjectionConfig` policies. Both default to relaxation .3 and a cap of
100 iterations. Density requires at least 2 iterations and defaults to .01
percent error; divergence requires at least 1 and defaults to .1 percent,
converted to a rate threshold by dividing by dt. Clamped solves use the
compression-only residual; signed solves use its absolute mean. The statistic
belongs to the input iterate, as in the reference implementation.

Static boundary representation, self/contact-Shepard pressure and gravity
extension use `schemeConfig.iisph`'s boundary settings. Its standalone IISPH
iteration policy does not control DFSPH. Periodic TGV and shear-wave cases
select signed pressure in both native DFSPH stages. Lattice relaxation uses
the same native density policy and one-time mass calibration as the timestep.

`DFSPHState` stores physical density pressure in `pressures`, physical divergence
pressure in `divergencePressures`, and independent `densityPressureImpulse`
(`p_rho*dt²`) and `divergencePressureImpulse` (`p_div*dt`) histories. These
declared state fields clone, finalize and checkpoint with the particle state.
Rigid-body particle-state reconstruction preserves them for both sampled
and empty-mask analytic bodies.
Warm starts use half the previous impulse divided by the current stage's time
factor; compression gating applies when pressure is clamped. There are no
borrowed numerical caps on a differently normalized pressure. `warmStart=False`
disables both seeds. Sound speeds retain their original meaning.

`deficiencyGuard=True` implements the literal reference rule for clamped
divergence: below 7 neighbours in 2D / 20 in 3D, suppress the seed and error
statistic, but retain the raw source and pressure update. Signed solves do not
apply that free-surface rule. Both projections additionally disable pressure
unknowns whose base rest-volume factor denominator is at most
`dfsph.weakFactorThreshold` (default1e-5, in inverse simulation length squared).
The cutoff is applied before density-ratio and timestep scaling, excludes the
contact-interpolation diagonal contribution, and zeroes seeds and every update
on disabled rows. The remaining operator/diagonal and residual statistic are
unchanged. Setting the threshold to0 restores the historical exact-zero-only
policy. Convert the threshold when changing coordinate units; it is not a
universal dimensionless constant.


### Historical pre-cutoff defect: deficient-neighbourhood pressure spikes

The 26 October consistency replay stops at 0.818580 s: fluid UID478 reaches
DF pressure 100,007,768 Pa, and maximum fluid speed reaches 135.864 m/s.
An observer replay now reproduces the initial/final tensors and physical/solver
histories bitwise and captures the exact failing stage. UID478 first enters
two wall samples at the kernel fringe, with no other fluid neighbour. Its
assembled diagonal is -2.564641e-11 (basis-column check agrees bitwise), and a
source of only -3.282894e-6/s generates pressure 1.000078e8 at relaxation .25.
Previous ten captured stages had exactly zero diagonal, source and pressure.

The explosive kick is transmitted through **contact-Shepard wall pressure**:
UID478 contributes contact pressure 12,524.997 Pa at UID119, producing a
136.791 m/s kick. Keeping only UID478 pressure reproduces that entire kick;
removing its contact interpolation makes its kick on UID119 exactly zero.
The fluid particles are outside each other's direct support. UID119 has no
other fluid neighbour either, but wall samples raise its count to31, so the
count-based deficiency guard does not flag it. This is not a stale-adjacency
or incorrectly assembled diagonal explanation.

The compression-only mean error hides the expansion kick. Forcing100 sweeps
reduces the reported error to0.0008348/s while increasing the maximum kick to
547.167 m/s. A returned-iterate compression statistic alone is insufficient.

The paper (Section3.2, after Eq.11) explicitly clamps the mass-weighted
factor denominator below1e-6. Pinned SPlisHSPlasH instead disables the inverse
factor when its rest-volume denominator is<=1e-5, in scalar and AVX paths.
The pre-cutoff native exact-zero-only validity test omitted this protection.
On the identical frozen stage, a translated paper floor reduces UID478
pressure to82.157 Pa and its remote kick to0.0001124 m/s; the reference cutoff
sets both to zero. The largest remaining correction is0.119771 m/s elsewhere.
At100 sweeps the floor still accumulates pressure8215.619 Pa and a0.01124 m/s
remote kick; the cutoff keeps this pressure and remote kick zero. A floor used
only in the Jacobi denominator changes the preconditioner, not the exact
system or its fully converged pressure mode. These frozen-stage results
establish remedy candidates, not qualified production regularization. Mass/rest-volume thresholds require density-unit
conversion, and both need explicit length/resolution scaling.

User requirement: isolated or deficient particles must not acquire explosive
pressure corrections or transmit explosive kicks. This remains a solver
robustness blocker for a wider comparison sweep. Next validate a bounded
weak-factor policy against sparse wall contacts, bulk compression and
hydrostatic support, with units/resolution checks. The user subsequently authorized the reference-style cutoff; it is now
implemented in both native projections. The full GPU FP32 same-IC replay
completes2.45s/5628steps without the pressure explosion (vmax7.097 m/s).
It is bitwise identical to the pre-cutoff run through0.81826003s. Integrated
kinetic energy is99.14% of Delta-SPH, but pressure error remains42.245%
versus28.209% Delta and32.705% Sun;up to4simultaneous wall penetrations remain.
142focused checks pass with12CUDA-only skips; input/runtime/video audit1/1
passes. See the [cutoff replay](../../.tmp/dfsph-cutoff-dambreak-2026-10-26/README.md).
The cutoff does not impose zero pressure on every deficient row. Exact
snapshots, reference code, counterfactuals,
video and assertions are in the
[failure investigation](../../.tmp/dfsph-deficiency-investigation-2026-10-26/README.md).


### Persistent layer / sampling recovery

Saved cutoff dam-break data show a separate DF free-surface defect: particles
can remain near their isolated C4 self-density0.178974935rho0 while travelling
above the bulk. UID1438 stays between0.178978 and0.179076rho0 over1.918–2.45s,
moving0.740m horizontally but only0.037m downward. Its endpoint CDpressure
and CDacceleration are zero; reconstructed DFpressure acceleration is47.315
m/s² upward, almost entirely from its own DFpressure. Its factor denominator
0.007871 is787times the cutoff, so this is not a disabled-factor drift problem.

Its nearest neighbour is3.385dx away (support4dx), and its non-self kernel
contribution is only0.0001015rho0 despite10 counted neighbours. Sparse paths
through other almost self-density particles transmit pressure to bulk across
3.6–3.9dx links. This can support several loose layers before ordinary spacing
is restored. The raw divergence constraint resists the positive C(v) required
to recover summation density as returning particles acquire neighbours. That
sampling recovery is distinct from physical compression of a fully sampled
fluid, but the present rate constraint treats both as compression to remove.

The frozen endpoint force attribution uses exact saved pressures/densities
and reconstructs pre-drift positions with FP32 roundoff. Selected rows have
zero wall gradient, so the demonstrated mechanism does not require wall
pressure interpolation. It supports the user's explanation of re-merging
failure; no corrected policy or sloshing force attribution is qualified yet.
The user-requested native dam break now also reproduces the symptom:
cubic2dx completes2.45s, while UID719 stays near its own0.454485rho0
self-density for0.53s and travels0.478m over the bulk. It has one other
fluid neighbour and positive DFpressure/upward force, with CDpressure0.
Selected native gap is1.91dx versus local3.89dx, both near their support edge.
The declared native cubic4dx control fails at0.007s during density projection
with unmodified.5relaxation. Inputs match; kernel/boundary/viscosity differences
remain explicit. See the [native comparison](../../.tmp/dfsph-native-dambreak-2026-10-26/README.md).

The next discriminating control is re-entry into a quiet free surface, with
sampling restoration and bulk divergence measured separately. No change to
mass, density fields or factor cutoff was made for this diagnostic. See
[surface-layer evidence](../../.tmp/dfsph-surface-layer-2026-10-26/README.md).

The .3 relaxation is a native DFSPH choice, not an alteration of standalone
IISPH. On a periodic lattice at n_h=4, independent dense C/F algebra and actual
kernel products give largest Jacobi eigenvalues 5.6700 (C2) and 4.2737 (C4),
so the stability limits `2/lambda_max` are .3527 and .4680. The reference .5
exceeds both limits. At n_h=2.57 the measured limits are .7827 and .9008.
These measurements motivate .3 for the default support 4; they do not prove
stability for arbitrary kernels, larger supports or boundary geometries.

## Reference identities

The applicable reference is SPlisHSPlasH, local commit
`eccce86155776f6ac52d5080b1f720a52bf29450`, particularly
[TimeStepDFSPH.cpp](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/eccce86155776f6ac52d5080b1f720a52bf29450/SPlisHSPlasH/DFSPH/TimeStepDFSPH.cpp)
and its header (both warm-start macros enabled). This is a pinned source audit,
not a claim about every released build. The scalar implementation is at lines
1106–1450; its AVX counterparts must also be considered when comparing unequal
particle volumes.

The published method is Bender & Koschier, *Divergence-Free SPH for
Incompressible and Viscous Fluids*, TVCG 2017, Sections 3.1–3.3, Algorithms
1–3, Eqs. 9–12. A local author PDF is
`literature/bender2017_divergence-free-sph-viscous.pdf`.
Section 3.3 explicitly permits combining IISPH's density solver with the
divergence solver. The authors' density solver allows reuse of their factor;
the two constraints do not require unrelated spatial discretizations.

## What the incompressibility term solves

Use the native IISPH convention: `V_i=m_i/rho0`, `s_i=rho_i/rho0`,
`q_i=p_i/rho0`, `g_ij=grad_i W_ij`. For static self-pressure walls, define

```
G_i       = sum_solid_b V_b g_ib  (or the solid gradient integral)
S_i       = sum_fluid_j V_j g_ij + G_i
C(v)_i    = sum_fluid_j V_j (v_i-v_j).g_ij + G_i.v_i
F(q)_i    = -S_i q_i/s_i^2 - sum_fluid_j V_j q_j/s_j^2 g_ij
A(q)      = C(F(q))
diag(A)_i = -(|S_i|^2 + V_i sum_fluid_j V_j |g_ij|^2)/s_i^2
```

`C` is the normalized density-change rate, positive for compression; it is
the negative of the approximate velocity divergence, with units 1/time.
Nonfluid pressure-acceleration rows are zero. Static walls contribute to
`S_i` but have no neighbour back-reaction square. Contact Shepard pressure
adds a linear term to `F` and a corresponding contribution to the exact
diagonal; it must be included in both, as native IISPH already does.

At fixed positions, density projection solves

```
v* = v + dt a_nonpressure
dt^2 A(q_rho) = 1-s-dt C(v*)
v_rho = v* + dt F(q_rho)
```

For the contact/gravity wall extension, native IISPH separates the known
acceleration `a_wall` from the linear map. Its density source also contains
`-dt^2 C(a_wall)`, and the final pressure acceleration includes `a_wall`.
This separation preserves a linear pressure operator.

Divergence projection instead solves

```
dt A(q_div) = -C(v_enter)
v_projected = v_enter + dt F(q_div)
```

There is no `1-s` term: this stage corrects the density-change rate, not
existing density error. These equalities describe the fixed-geometry systems;
nonnegative pressure and excluded rows turn the actual free-surface solve
into a constrained correction. The density and divergence pressure fields
are separate multipliers.

Particle regularization is a separate numerical role. Cornelis et al.,
[*An Optimized Source Term Formulation for Incompressible SPH*](https://www.animation.rwth-aachen.de/publication/0559/),
use velocity divergence for the physical pressure response, then use a
density-invariance solve to shift sample positions. Their Eq. 17 resamples
the velocity as `v(x+deltaX) = v(x) + grad(v) deltaX`; the position correction
does not become an additional `deltaX/dt` momentum impulse. The local VD+PS
route implements that shift/resample distinction in
`modules/shifting/projection.py`, with its own legacy sources and case gates.
Native DFSPH currently applies its density correction to velocity instead.
Converting that stage into a position shift would be a VD+PS-style variant
requiring independent qualification. Directional particle stretching also
occurs under exact Lagrangian advection, so sampling anisotropy and error in
the physical velocity field must be measured separately.

This explains why native IISPH is a suitable basis: reuse `C`, `F`, their
boundary terms, the exact diagonal, and Core's stationary driver; change the
source, timestep scaling and solve policy explicitly. Calling the current
`solveIISPH` twice would retain the density source, wall forcing and stopping
policy in the divergence stage and would implement the wrong constraint.

## How the SPlisHSPlasH carrier relates to native IISPH

For one phase, interpret the effective carrier used by the reference force as
`chi_i=q_i/s_i^2`. This specifies the algebraic mapping; upstream names it
`pressure_rho2`, which should not be copied as a declaration of physical units.
Its force is `-sum_fluid V_j(chi_i+chi_j)g_ij-G_i chi_i`.
Thus it has the same self-wall force as native IISPH after changing unknowns.
For equal fluid rest volumes, its positive stiffness denominator

```
K_i = |S_i|^2 + sum_fluid_j |V_j g_ij|^2
```

equals `-diag(A)_i*s_i^2`. For unequal rest volumes, the native exact term
`V_i sum_j V_j|g_ij|^2` differs from `sum_j V_j^2|g_ij|^2`. The reference
scalar continuity and operator routines also explicitly assume equal fluid
volumes, multiplying a fluid sum by `V_i`; the AVX routines use `V_j`.
Equal-volume, single-phase parity is the appropriate first comparison.
Contact pressure interpolation and analytic hydrostatic closures are separate
boundary models, not part of this equivalence. The reference's small-value
force cutoffs also lie outside the exact linear algebra above.

## Position in the integration chain

| Route | Ordered operations |
|---|---|
| Paper Algorithm 1 | Nonpressure forces and predictor; density solve; velocity correction; position drift; rebuild neighbours/density/factor; divergence solve; final velocity correction |
| Pinned SPlisHSPlasH `step()` | Neighbours/boundary maps/density/factor; divergence solve and velocity correction; nonpressure forces; timestep-size update; nonpressure velocity kick; density solve and velocity correction; position drift |
| Local `dfsphReference_step()` | Neighbours/density; configured boundary/filter processing; nonpressure forces and kick; density solve/kick; drift; rebuild neighbours/density; divergence solve/kick |
| Native `iisph_step()` | Neighbours/density/Dirichlet data; nonpressure forces; one density pressure solve; return derivatives; standard semi-implicit Euler kicks velocity then drifts positions |
| Native `dfsph_step()` | Neighbours/density/Dirichlet data; shared native pressure geometry; divergence projection/kick; nonpressure forces on corrected velocity; density projection; update BCs; one nonpressure+density kick and position drift |

The local reference's CD/drift/DF order agrees with the paper. Moving DF to
the next step's beginning gives the reference-code phase convention. In an
uninterrupted fixed-step loop with matching inputs and no intervening velocity
changes, these are cyclic placements of the same sequence, not evidence that
one is incorrect. Startup, output/checkpoint velocity phase, boundary/filter
processing between stages, and variable-step warm starts/stopping still differ.
The paper's geometry after drift may serve the following density solve;
SPlisHSPlasH shares the precomputed factor between its two same-geometry solves.
Do not reuse coefficients across a position change.

Adaptive-step parity needs a further source-level qualification: this pinned
`step()` captures `h` before calling `Simulation::updateTimeStepSize()`, then
uses that captured value for the nonpressure kick, position drift and clock.
`pressureSolve()` reads the TimeManager value again after the update.
`Simulation.cpp` lines 401–498 and `TimeManager::setTimeStepSize()` confirm that
CFL selection can change the value immediately. Thus the pinned code can use
different timestep values inside one step. This is a source observation, not
a measured adaptive-run failure; start reference parity with fixed dt and
define one explicit dt contract for the new local path.

Both native and legacy DFSPH use the package `ProjectedStep` full-map driver and suppress
ordinary state updates. Native IISPH uses a normal derivative system with
`semiImplicitEuler`. Merely adding divergence acceleration to that one IISPH
RHS would miss the velocity phase and force-evaluation ordering. A native
DFSPH stage map uses the package's kick/drift primitives, and the driver
evaluates that map once without integrating its diagnostic update again.
Neither solve is a
post-integrator particle shift or a velocity resampling operation.

## Differences in the current local reference

| Choice | Pinned SPlisHSPlasH | Local `dfsphReference` |
|---|---|---|
| Continuity weights | Rest volumes `m/rho0`; scalar equal-volume assumption | Apparent fluid volumes `m/rho`; scatter/difference density-rate wrapper |
| Diagonal/preconditioner | Fluid back-reaction squares plus total-gradient square | Includes sampled static-wall squares; approximate factor for the composed physical-pressure operator |
| Relaxation | 0.5 | Hardcoded 0.3, independently of solver-config relaxation |
| Weak factors | Disable factor if denominator <= 1e-5 | Floor denominator magnitude at 1e-8, then invert |
| Stored fields | Separate density/divergence carriers scaled by `dt^2`/`dt` | Physical density pressure in `pressures`; divergence pressure in `soundspeeds`; full raw carry by default |
| Damped warm start | Half capped scaled carrier; active-compression gate | Optional module switch, off by default; same numeric caps applied to different pressure units |
| Density threshold | `rho0*0.01*maxErrorPercent`, default percent 0.01 | Absolute error tolerance 5e-4 by default |
| Divergence threshold | `rho0*0.01*maxErrorVPercent/dt`, default percent 0.1 | Absolute rate-error tolerance 2.5e-3 by default, no percent or `1/dt` conversion |
| Iterations | CD min 2, DF min 1; each max 100 by default | CD/DF at least configured minima (both 2 by default); silently raises caps below 100 to 100 |
| Sampled walls | Static self-pressure term, boundary volumes | Temporarily replaces wall state with Akinci data and automatically changes scale 1 to 2 |
| Analytic walls | Density/volume-map boundary branches | Legacy mirrored/hydrostatic force, potentially affine/nonlinear; separate analytic factor correction |

Both use pressure floors and a compression-only residual statistic, but native
IISPH's pressure-active signed stopping statistic is different again. Neither
statistic is a residual norm. A new DFSPH stage must select its statistic and
units explicitly rather than inherit IISPH's stopping rule. Capped carrier
values cannot be transferred between `chi`, `q` and physical `p` without
conversion, especially when `rho0` or density ratios differ.

### Low-neighbour guard: literal source behaviour

The reference setup at lines 411–455 copies the stored density-change rate
into a local `densityAdv`, clamps it and zeroes that local variable below
7 neighbours in 2D / 20 in 3D. That affects the warm-start gate/initial guess.
It does **not** write the clamped value back into simulation data. Iteration
at lines 665–697 uses the original stored source. The guard zeroes the error
statistic, but the pressure update still runs with that original source.

Local `modules/incompressible/reference.py` instead zeroes the source on
deficient rows, in addition to suppressing warm starts and the statistic.
That is a real port difference; its docstring's claim of literal source-guard
agreement is inaccurate. Neither version pins the deficient pressure iterate
throughout the solve. The optional local free-surface gauge does pin pressure
and is another, distinct policy. These choices require separate measurements;
the upstream comments alone do not establish which should be adopted.

## Other incompressible paths

- `omniIncompressible`: nonpressure predictor, divergence then density at the
  same geometry, one combined kick/drift. This puts divergence after the
  nonpressure predictor, unlike the pinned DFSPH code. It uses the omni
  discretization/policies, fixed three divergence sweeps, optional viscosity,
  signed divergence pressure and a floor-clipped signed density statistic.
- `divergenceFree`: a VD+PS/omni hybrid returning an ordinary RHS. Gravity's
  automatic policy may apply density correction to velocity; otherwise
  finalization uses a position shift and velocity resampling. It is not a
  second spelling of DFSPH.
- `band2018pb`: one extended density solve with fluid and selected boundary
  pressure unknowns, plus local regularization/gauge choices. Its wall-pressure
  system is distinct from static self pressure or contact interpolation.
- Compact CG is an optional projection/operator choice in the omni family;
  replacing Jacobi with CG alone does not add DFSPH's two-constraint schedule.

## Implementation and acceptance gates

Native DFSPH shares `computeIISPHProjectionGeometry` with standalone IISPH;
the latter's equations, policies and defaults are preserved. Density and
divergence sources, policies, histories and diagnostics are distinct. The
homogeneous divergence correction excludes known hydrostatic acceleration;
the density stage includes it in both the source and the applied acceleration.

The implemented placement is reference-start divergence, including an initial
projection of the supplied velocity. Output velocities have undergone the
density correction and drift; their next divergence projection occurs at the
next step's start. Both constraints use the same pre-drift geometry. Static
bodies and fixed common support remain required; analytic solid integrals
currently support 2D. There is no legacy band-volume scaling, mDBC velocity
extension, XSPH filter, VD+PS shift or velocity resampling in this path.

Validation requirements and limits:

1. Fixed-state `C`, `F`, exact basis-column diagonal and Jacobi iterates against
   independent algebra; equal-volume parity with the pinned reference after
   converting pressure variables, including deficient/free-surface rows.
2. Density-unit and changing-timestep invariance of velocity corrections and
   warm starts; separate pressure-floor and stopping-statistic checks.
3. One-step trace of force evaluation, both projections, drift and coefficient
   rebuilding; checkpoint/output phase and pressure-load geometry checks.
4. Matched calibrated periodic compression/expansion and vortex/shear cases;
   hydrostatic columns, disordered sampled/analytic walls, dam break and
   sloshing. Measure density and divergence errors separately, pressure,
   energy/dissipation, wall penetration/reaction, timestep/resolution sensitivity,
   iteration counts, wall time and ms/step. Preserve videos and failure evidence.

Source/algebra agreement establishes the operator relationship; it does not
establish long-time stability, dissipation or GPU performance.

## Opt-in comparison compositions

`dfsph.ordering` selects `df_np_cd`(default), `np_df_cd`, or `np_df_shift`.
The predictor-first alternatives reuse the same native C/F/diagonal and
independent projection histories. The shift composition rebuilds geometry
following drift, solves the density constraint with zero predictor velocity,
shifts positions and resamples velocity with its difference gradient. Its
physical pressure is the divergence pressure; the density multiplier is
auxiliary. Known wall-gravity acceleration enters the physical predictor
once and is absent from the positional solve. Periodic coordinates wrap
before rebuilding shifted geometry. These alternatives are exposed for
comparison; the standard DF-first production default is unchanged.

See [the prepared matrix](../fluid_matrix/README.md) for shared initial states,
explicit periodic source policy and accuracy/cost qualification.

## Follow-up: periodic conditioning and coupled wall pressures

The [27 October TGV investigation](../../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/incompressible/TGV_2026-10-27.md) reproduces the IISPH
stop, separates divergence tolerance from near-lattice sampling, and measures
pressure work and viscous loss. Improved capped controls remain unqualified.

The opt-in [native pressure-boundary experiment](PRESSURE_BOUNDARIES.md)
extends Band's volume-centric fluid/solid pressure unknowns to both DFSPH
constraints and all three native compositions. It is a distinct sampled-wall
model with unresolved wall-pressure conditioning and flow dissipation; it
does not replace the default native IISPH self/contact operators.
