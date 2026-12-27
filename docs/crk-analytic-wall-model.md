# CRKSPH at an impermeable analytic wall

Derivation for review, based on warpSPH `745cef1c`, warpSPHCore `16e463e`
and Spheral `116c71f2e`. The first model is a single ideal gas in a 1D
interval with reflecting ends. It separates the pressure flux through a
physical wall, reconstruction of its gas-side state, and the behavior of
the truncated CRK stencil. The [live 1D experiment](#live-stationary-intervals) is opt-in
on the separate CRK branches. The homogeneous continuation loses
equilibrium in the stationary box. [Reflected gas](#reflected-gas-at-stationary-intervals)
substantially reduces this drift. The [moving piston](#translating-interval-piston)
also checks the signed work on the gas. The [2D trial](#reflected-walls-in-two-dimensions)
checks a moving disc and a fixed box. Keep sampled walls as the default.

## Run a sampled and analytic pair

Use a Warp environment with the matching warpSPH, warpSPHCore and
warpSPHBoundaries checkouts. From the warpSPH checkout, run the same
registered case twice. Set `boundary` to the
curvatureBoundaries checkout. This example records the triangular wedge.

```bash
mkdir -p "${boundary:?Set boundary to the curvatureBoundaries checkout}/results"
out=$(mktemp -d "$boundary/results/warpsph-walls.XXXXXX")
echo "$out"
for wall in sampled reflected; do
    mkdir -p "$out/$wall"
    python scripts/probe_crkWallControl.py sodCylinder --obstacleShape polygon \
        --scheme CRKSPH --supportMode KernelMeanSymmetric --wallRepresentation "$wall" \
        --device cuda:0 --precision float32 --execution eager --plot --video \
        --plotBackend vispy --no-asyncPlot --no-show --progress --plotInterval 12 \
        --velocityAlarmPlotInterval 1 --stallProgress 0.001 --stallDtSteps 200 \
        --store --storeMode trajectory --exportInterval 0.003 --exportRoot "$out/$wall" \
        --saveResolvedConfig "$out/$wall/resolved.json" || break
done
```

The probe uses the registered runner and adds diagnostics. Look under
each export root for the video and trajectory. For ordinary interactive
use, `python -m warpSPHRun` accepts the same case and wall options.
The following choices replace `sodCylinder --obstacleShape polygon` in
the loop. Each row uses the same gas solver on both walls. These cases
currently use the ordinary CLI. The separate `--checkConfig` validator
requires a parameter migration they have not completed.

| Case and options | What to watch |
|---|---|
| `closedBox` | Spurious motion in gas initially at rest |
| `piston --pistonSpeed 1 --tLimit 0.12` or `piston --pistonSpeed -0.5 --tLimit 0.12` | Compression and withdrawal, including the sign of mechanical work |
| `shockReflection --tLimit 0.42` | Reflected shock position and pressure plateau |
| `cylinderCompression` | A 1D gas column compressed to half length, with exact pressure and work |
| `sodCylinder` | Shock splitting around a fixed disc |
| `sodCylinder --obstacleShape polygon` | Shock splitting at a wedge tip and motion near the corners |
| `bowShock --nx 120 --L 1.2 --height 0.6 --startX 0.32 --radius 0.16 --mach 0.6 --tLimit 1.08` | Gas squeezed between a moving disc and the end wall |
| `sedovWalls` | A 2D blast hitting the box sides and corners |

To try a pentagon, pass `sodCylinder --config pentagon.json` with this
file. Vertices are counter-clockwise offsets from the obstacle centre
in units of its radius. Keep the convex obstacle isolated from the box.

```json
{"params":{"obstacleShape":"polygon","obstacleVertices":[[-1,0],[-0.25,-0.9],[0.9,-0.66],[1,0.6],[-0.3,0.96]]}}
```

### Follow the integration

1. [The case builders](../src/warpSPH/cases/compressibleWalls/common.py)
   create wall particles for `sampled`. The reflected path attaches
   interval endpoints in 1D. In 2D [sodCylinder](../src/warpSPH/cases/compressibleWalls/sodCylinder.py)
   attaches an oriented box and obstacle. [bowShock](../src/warpSPH/cases/compressibleWalls/bowShock.py)
   also sets the disc velocity.
2. [Stage preparation](../src/warpSPH/modules/compressibleStage.py)
   uses the [sampled wall closure](../src/warpSPH/modules/compressibleWall/wall.py)
   or the [element geometry and search](../src/warpSPH/modules/compressibleWall/crkIncident.py).
   Core finds real gas neighbours. The boundary library supplies the
   analytic geometry and reflected positions. Reflected donors fill
   missing support without adding evolved particles.
3. [The CRKSPH step](../src/warpSPH/schemes/compressible/crkSPH.py)
   uses the completed sums and applies [wall pressure, reaction and work](../src/warpSPH/modules/compressibleWall/crkTraction.py).
   The 2D experimental traction uses the same fitted gas area everywhere.

These are demonstrations. Gas centres can enter the obstacle, especially
at a sharp corner. The default Mach-three bow shock is a more severe
test than the squeeze above. The sampled-only forward step, shock
cylinder and Woodward–Colella examples do not expose the same switch.

## Other compressible SPH consumers

The opt-in setting on the experimental branch is
`--wallRepresentation reflected --supportMode KernelMeanSymmetric`.
For conserved MFM and MFV rates see [meshless walls](meshless.md#reflected-analytic-walls).
Use `--scheme CompSPH`, `Monaghan`, `PESPH` (pressure-energy), `GSPH` or
`CRKSPH`. The Gaussian convolution of Inutsuka GSPH is outside
this B7 implementation. The shared interface admits a single ideal gas,
constant wall translation, free slip and nonperiodic geometry. For PESPH
use eager execution. Sampled defaults remain in place on the schemes
that support them.

This is an experimental boundary prescription. The underlying gas pair
laws retain their published or solver-specific choices. In particular,
GSPH still reconstructs and solves gas Riemann problems on real pairs.
Reconstructed slopes and dissipation operate on the gas adjacency. No
image receives an integrated state. No particle switches EOS when a
wall enters or leaves support.

### Which sums change

Write $j'$ for a reflected donor, $J$ for its positive image measure,
$\mathbf U$ for the wall velocity and $\mathbf n$ for a unit normal.
For a single slip reflection set
$\mathbf v_{j'}=\mathbf v_j-2\mathbf n[(\mathbf v_j-\mathbf U)\cdot\mathbf n]$.
At a rectangular container corner apply both reflections. Use the current $h_j$
and mass $m_j$ of the donor, with $J=1$ on a container plane. Convex obstacles use the
[finite-edge share](#polygon-obstacles) as $J$. The disc uses the
[radial map](#reflected-walls-in-two-dimensions). The solid-side terms
complete the Owen sums and the support-volume clamp wherever they apply.

For CompSPH, Monaghan and GSPH the extra density and continuity terms are

$$
 \Delta\rho_i=\sum_{j'} J m_j W_{ij'},\qquad
 \Delta\dot\rho_i=\sum_{j'} J m_j (\mathbf v_i-\mathbf v_{j'})
 \cdot\frac{\nabla_i W_{ij'}(h_i)+\nabla_i W_{ij'}(h_j)}{2}.
$$

CompSPH gathers density. Monaghan and GSPH use the configured gather
or kernel mean. Continuity follows the
existing symmetric difference divergence, in which the query density
cancels. These expressions use one unweighted lattice Owen iteration
without grad-h. [PESPH](pesph.md#reflected-analytic-walls) has its own
number-density constraint, pressure weights, derivatives and volume.
CRK uses the corrected scatter sums derived below.

### Pressure, load and energy

In 1D each scheme evaluates its own constant unit-pressure force on real
gas pairs to supply the [face projection](#normalized-force-and-work).
For ordinary SPH this retains the density and kernel coefficients. For
GSPH the equilibrium Riemann problem with zero velocity and equal
pressure has unit star pressure even for unequal densities. For PESPH
the volume coefficients are held at the stage state. The resulting
nonnegative weights sum to one per face. The shared wall-frame pressure
solve then supplies the physical load. The 2D rule instead uses the
integrated kernel gradient directly, with no discrete face normalization.

With $\mathbf F_{ib}$ the force on gas row $i$ from body $b$, momentum
and energy conservation require
$\mathbf R_b=-\sum_i\mathbf F_{ib}$ and
$\dot E_i|_b=\mathbf U_b\cdot\mathbf F_{ib}$. Subtracting kinetic power
gives $m_i\dot u_i|_b=(\mathbf U_b-\mathbf v_i)\cdot\mathbf F_{ib}$.
CompSPH uses compatible work. PESPH advances total energy. Monaghan
and GSPH evolve both internal and total energy. In explicit midpoint,
their change in reconstructed kinetic plus thermal energy differs from
the change in the separately integrated total energy by

$$
 \sum_i m_i(\mathbf v_i^{n+1}-\mathbf v_i^n)\cdot
 \left[\frac{\mathbf v_i^{n+1}+\mathbf v_i^n}{2}-\mathbf v_i^{\rm pred}\right].
$$

This follows from factoring the difference of squares. It applies with
fixed masses, no additional sources and conservative gas pairs. A
sudden piston start resolves this difference even in double precision.
The registered push and withdrawal tests check the two budgets
separately. Closing a work budget alone does not imply impermeability
or convergence of the pressure profile.

## CRK-specific review

**Review finding.** The most promising 1D calculation supplies the
missing solid measure to all three CRK sums and keeps the physical
traction separate. A gas-only endpoint correction cannot recover
rest outside its support. Signed pressure weights can reverse a
unanimous approach during reflection. The [pressure compatibility
analysis](crk-pressure-compatibility.md) identifies which conditions
a local correction can meet.

## What survives the weak pressure and work comparison

Use the outward normal $n$ and normalize forces by the prescribed
wall pressure times area. For the linear response to uniform pressure,
let $d_i$ be the outward gas force on each row reaching the face.
A distribution $b_i$ of the inward wall load leaves residual $d_i-b_i$.
The sum of the demands equals the interior cut force. Imposing
$\sum b_i=1$ fixes the residual sum on that patch. Rows outside the
patch retain their errors. This same restriction limits hydrostatic
balance on the periodic δ-SPH floor, where gravity also enters the
required load. A local wall can distribute that mismatch. It cannot
alter the force through a remote cut.

Three independent constraints guide the next comparison.

1. **Complete the support before distributing pressure.** In the
   frozen uniform box, inserting the analytic solid contributions in
   the kernel count, differentiated fit and legacy density ratio brings
   the peak density bias from 27.05% to 0.686%. The gas formulas are
   unchanged. The diagnostic supplies uniform number density, mass
   and volume at the configured initial spacing. Projecting the
   unit-pressure demands onto unit sum gives positive weights there.
   Applying them unchanged after the EOS update leaves peak row force
   0.490% of the prescribed load. A positive kernel split leaves 2.014%.
   The pressure trace is still a separate source of error. Inferring it
   from the positive gas mean raises the total load by 0.6775%.
2. **Match approach and force.** Let $a_r$ be the gas approach used by
   the reflected pressure solve and $a_t$ the approach contracted with
   the incremental force weights. The mechanical power removed per
   unit area by the pressure increment is $(p^*-p_r)a_t$. Since the
   increment follows the sign of $a_r$, nonnegative removal for all
   velocities requires identical normalized fixed linear weights.
   Repulsive loads on every row down to vacuum further require the base
   pressure distribution to match these weights. Nonnegative weights
   preserve unanimous direction. These conditions allow the pressure
   and density estimators to be considered separately. Accepted impulse
   work and positivity of the resulting internal energies still need
   their own tests.
3. **Measure concentration.** Among nonnegative weights summing to one,
   $b_i=\max(0,d_i-\tau)$ with $\tau$ set by the sum minimizes both the
   largest and the total absolute force residual. On the dense saved
   reflection states with a gas-only fit, 1,988 of 2,118 faces require
   a single row to carry the full load to attain that peak minimum.
   With sampled donors in the volume and fit, none do. Both controls
   use only gas pressure pairs for the demand. This does not test a
   variable-support analytic solid continuation.

Keep the signed direct split below as a diagnostic. It fails the
approach and repulsive contact requirements when used as a general
closure. The [adaptive continuation study](#adaptive-support-from-the-incident-gas)
tests what happens when the missing measure follows the gas.

The boundary repository on the same branch contains the derivations
in `docs/derivations/`. See `weak-traction-review.md` for the patch and
work constraints, `floor-weak-balance.md` for the gravity comparison,
`crk-wall-options.md` for the closed box, `crk-shock-weights.md` for
the concentration bound and `crk-reflection-trace.md` for the power
calculation. The saved-state measurements are under
`results/crk-weak-20261221/` there.

## Adaptive support from the incident gas

The local count is the leading candidate for an isolated planar wall
in one dimension. Estimate the solid source support $H_b$ once at
the start of a stage by averaging incident supports $H_j$ with weights
$W(b-x_j,H_j)$. Form $g_j=W(b-x_j,H_b)$. For half of the face kernel
occupied by gas, use

$$
 n_b=2\sum_j g_j,\quad
 m_b=\frac{\sum_j m_jg_j}{\sum_j g_j},\quad
 V_b=1/n_b,\quad \rho_b=m_bn_b .
$$

Reflect the mean gas velocity about the prescribed wall velocity.
Freeze this tuple for the evaluation, including any retries of the
support solve. Independent gas masses avoid a circular dependence
on the density being estimated. This construction assumes a
resolved positive scatter and gather trace. It supplies no closure
for vacuum or two competing walls in one support.

For each trial $H_i$, add $n_b H_i^2\int_{S_b}|\partial_x W_i|$
before the Owen lookup. At the updated radius add
$\rho_b\int_{S_b}W_i$ to the mass-density gather for the wall bound.
At the retained radius add $n_b\int_{S_b}W_i$ to the number sum before
inversion. The scatter uses the independent source radius $H_b$ and
includes the derivative of the displacement basis. If $Q_{ib}$ is
the integral of the corrected shape over the solid, add $m_b Q_{ib}$
and $V_b Q_{ib}$ to the legacy numerator and denominator before division.
The solid contribution to the difference velocity gradient uses
$(2w_b-\bar v_b-v_i)\partial_x Q_{ib}$.

These are local continuous extensions of the inputs to the existing
particle laws. The published [CRKSPH formulation](https://arxiv.org/pdf/1605.00725)
motivates the reproducing moments and conservative pressure pairs.
Spheral's [smoothing scale](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/SmoothingScale/SPHSmoothingScale.cc#L192-L272)
uses discrete node moments, and its
[planar reflection](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Boundary/ReflectingBoundary.cc)
uses image nodes. The homogeneous solid trace and its combination with
warpSPH's one-iteration lattice update are local modeling proposals.

The replay retained the same registered gas states across four choices
of number density. In the dense FP32 reflection control the count
had the smallest maximum support discrepancy from discrete reflection
on both sides. The largest was 3.16%. The support-scale alternative
$4/H_b$ had a lower mean peak unit-pressure residual, but reached a
12.55% radius discrepancy at the compressed wall. Neither model
required one particle to carry the whole load in the saved states.
The count still put 98.98% on one row during recession. The stationary
box retained a peak error of 0.502% of the physical load after the
ideal-gas update. The replay reinitializes every measurement from an
archived state. It cannot demonstrate long-time rest or shock accuracy.

## Live stationary intervals

The two registered columns use `--wallRepresentation intervals` to
replace the sampled layers with fixed bodies occupying the same solid
length. The first endpoint faces the gas. The second fixes the solid
extent and the sign $n$ pointing out of the gas. Unit area makes pressure
and the magnitude of the endpoint load numerically equal. Positions,
kernel normalization and integration measure are one-dimensional.

At each fresh RHS, [incident reconstruction](../src/warpSPH/modules/compressibleWall/crkIncident.py)
uses the two directed intervals and the gas input to that stage. The
one-iteration lattice update bounds the trial support by four times the
incoming maximum. The face support is a convex mean and the subsequent
mass bound can only shrink the trial. Use this common upper bound for
candidate coverage. A gather uses the live gas support. Scatter clips
each candidate at $H_b$ even when the gather misses it. The half-kernel
count assumes a positive incident sum and $0<H_b\leq$ the distance between
faces. A missing trace, an incident query inside the solid or an invalid
normalization raises device status. There is no model for detachment
into an unresolved void.

The [solid terms](../src/warpSPH/modules/crk/analytic.py) enter the
[Owen statistics](../src/warpSPH/modules/adaptiveSupport/optimalSupportOwen.py),
[mass bound](../src/warpSPH/modules/compressibleWall/supportClamp.py),
volume, raw moments, density ratio and velocity difference as derived
above. The two Owen additions are $n_b H_i I_0$ and $n_b H_i^2 U$.
Core supplies the gas interpolation sums and raw moments. The existing
fit retains its discrete gas neighbor count. The reconstructed solid
contributes no pressure pairs. The [Owen lookup](../src/warpSPH/modules/adaptiveSupport/owenLUT.py)
interpolates internally in FP64 even for FP32 inputs. This inherited
dependency leaves full FP32 qualification open.

### Normalized force and work

[Traction](../src/warpSPH/modules/compressibleWall/crkTraction.py) uses
one extra evaluation of the existing gas acceleration at unit pressure,
zero velocity and zero reconstruction gradient. For donors with gas-side
gap in $[0,H_i)$, put $d_i=n m_i a_i^{(1)}$, $z_i=d_i-\max_j d_j$.
The Euclidean projection onto the nonnegative unit simplex has
$w_i=(z_i-\tau)_+$ by stationarity with one sum constraint. Solve
$\sum_i w_i=1$ locally. Start at $\tau=-1$, where the maximum alone
contributes one. For $A=\{i:z_i>\tau\}$, update

$$
 \tau'=\frac{\sum_{i\in A} z_i-1}{|A|}.
$$

While the sum is at least one, $\tau'\ge\tau$. Removing terms that
become nonpositive can only increase the new sum above its linear
prediction of one. The active set therefore only shrinks. A stable
count confirms convergence. With $k$ donors, at most $k-1$ removals
and two checks are needed. Use $\max(\tau,\tau')$ in floating point
to prevent rounding from readmitting a donor. Divide by the actual
final sum for both the approach and the force.

With $b_i=w_i/\sum w_j$, pass $\sum b_i n v_i$ and the $g_j$-weighted
gas means of pressure and density to the existing
[reflecting Riemann solve](../src/warpSPH/modules/compressibleWall/wall.py).
Each gas force is $-n p^* b_i$. The body receives $n p^*$ through the
pressure channel. This gives the sign and incremental work properties
above. The stage heating rate is $-v_i a_{i,w}$. For accepted RK
weights $\beta_s$, [compatible work](../src/warpSPH/modules/compSPH/pairWork.py)
adds the specific energy increment

$$
 \Delta u_{i,w}=-\Delta t\,\frac{v_i^{n+1}+v_i^n}{2}
                    \sum_s\beta_s a_{i,w}^{(s)} .
$$

The mean velocity includes **all** impulses, since multiplication by
the total velocity change gives the exact kinetic energy difference.
The same identity holds on the conservative repeat of a step. The
accumulator holds one weighted acceleration per gas row for the attempt.
Stationary boundaries do zero net mechanical work.

The two face reductions scan the existing particle CSR by face. Each pass
visits the column and stores only face scalars. This is an experiment
for two faces. Its cost cannot be extrapolated to a surface mesh. The
registered runs retained positive states, containment and compatible
energy. The reflected plateau was close to the exact state, with a
persistent local pressure overshoot. Rest drift persisted under timestep
halving. Neither exact rest nor general hydrostatic balance follows from
normalizing the face force. See `docs/derivations/crk-live.md` and
`results/crk-live-20261221/README.md` in curvatureBoundaries.

## Reflected gas at stationary intervals

The approved alternative for `closedBox` and `shockReflection` is
`--wallRepresentation reflected`. At face $b$, the image of donor $j$
lies at $2b-x_j$. It retains its gas mass, volume and support, and
its normal velocity changes sign. For two gas points on the same side,
$|x_i+x_j-2b|$ is at least $|x_i-x_j|$. The current gas search
therefore covers every contributing image, including the self image.
The directed interval still fixes the physical face and available depth.

[Gather](../src/warpSPH/modules/crk/reflected.py) uses the query
radius for Owen, the mass bound and the inverse apparent volume.
[Scatter](../src/warpSPH/modules/crk/reflectedScatter.py) uses each
donor radius for the moments and their derivatives, legacy density
and velocity gradient. Each active image counts in the fit. Its
position is held fixed under the spatial derivative. The derivative
of the reflected donor's trajectory is a different quantity. The
[stage](../src/warpSPH/modules/compressibleStage.py) packs the final
Core gas views once after the support solve. The trial Owen search
can use its own grid. The reflected terms require no extra particle
list or persistent gas workspace.

The face radius still sets the pressure and density trace. The
[normalized force and work](#normalized-force-and-work) are unchanged.
Images supply discrete missing gas data and exert no additional
pressure force. This differs from both a continuous solid integral
and evolving a ghost roster with gas pressure pairs. The full
derivation and the independent fixed-basis check are in
`curvatureBoundaries/docs/derivations/crk-reflected-live.md`.

The box drift falls close to sampled levels. The shock plateau
remains accurate, with more concentrated endpoint forces and a
persistent local overshoot at the initial particle mass jump.
Neither result establishes exact hydrostatic balance. See
`curvatureBoundaries/results/crk-reflected-20261222/README.md`
for the matched timestep, resolution and execution checks.

## Translating interval piston

The registered [piston](../src/warpSPH/cases/compressibleWalls/piston.py)
also accepts `--wallRepresentation reflected`. Both endpoints use
the existing body rates and stage poses. The column contains gas rows
only. A donor reflected across the moving face at $b$ has position
$2b-x_j$ and velocity $2w-v_j$. The latter follows by differentiation
along the donor trajectory. The spatial fit still holds each image
fixed. [Traction](../src/warpSPH/modules/compressibleWall/crkTraction.py)
uses the projected shares for both the normal approach relative to $w$
and the pressure force. The pressure and density trace and the Riemann
solve are unchanged. Images have no independent momentum equation.

For the left piston the pressure reaction on the body is negative.
The gas receives power $-w R_L$, positive during a push and negative
during withdrawal. The fixed right endpoint also contributes impulse.
[PairWork](../src/warpSPH/modules/compSPH/pairWork.py) accumulates
the specific power beside the wall acceleration for the current
attempt. This adds one scalar per gas row, four or eight bytes,
and no per-image history. Both ordinary and replayed compatible
updates use the [accepted velocity average](#compatible-mechanical-work).
The [solver](../src/warpSPH/schemes/compressible/crkSPH.py)
also includes the instantaneous thermal rate in its predictor.

The midpoint tests compare the stage face and accepted pose at different
times, check the signed loads and compare gas energy changes with the
work of the recorded reaction. On the registered CUDA columns the
measured work closes in both directions. The initial gap to the nearest
gas row during compression becomes small and the withdrawal load can
concentrate on one row. See `curvatureBoundaries/docs/derivations/crk-piston.md`
for the independent exact states and the limits of this comparison.

## Circular wall feasibility

The registered [bow shock](../src/warpSPH/cases/compressibleWalls/bowShock.py)
defaults to sampled walls. Its static setup demonstrates why a direct
port of the 1D mirror needs more work. Two actual gas pairs outside
the common support have radial images inside it. A fresh Core Verlet
list contains both. For the initial support-to-radius ratio of 0.26,
coverage of all such images can consume up to 27.06% of the default
Verlet margin. The ordinary gas list validity check need not reserve
that margin during reuse. The adaptive trial grid is a separate check.

For a donor at distance $d$ outside radius $R$ the radial image map
has tangential derivative $(R-d)/(R+d)$. It changes the area and
tangential speed of a moving image. Free-slip reflection of a gas
field preserves tangential speed. A curved continuation must specify
which data represent an area measure, which are gas field values
and how the support and volume sums use each.

The [pressure test](../tests/test_compressibleWallState.py) covers
five angles of incidence on the uniform initial gas. Maple integrates
the exact same pointwise pressure law over the entire circumference.
This supplies a force and work reference before the gas develops
a nonuniform trace. It leaves the evolving arc pressure and gas-row
load distribution open. The derivation, exact witnesses and commands
are in `curvatureBoundaries/docs/derivations/crk-disc-reach.md`.
See `curvatureBoundaries/results/crk-disc-20261222/README.md` for
the paired CUDA and Maple checks.

## Polygon obstacles

Use the linked Warp builds and the registered
[Sod shock case](../src/warpSPH/cases/compressibleWalls/sodCylinder.py).
These two commands use identical gas data and a stationary triangular wedge.

```sh
python -m warpSPHRun sodCylinder --obstacleShape polygon --scheme CRKSPH --supportMode KernelMeanSymmetric --wallRepresentation sampled
python -m warpSPHRun sodCylinder --obstacleShape polygon --scheme CRKSPH --supportMode KernelMeanSymmetric --wallRepresentation reflected
```

The default obstacle stays circular. With `--obstacleShape polygon` the
default vertices are $(-1,0),(1,-1),(1,1)$, scaled by $0.075L$ and
translated by $(0.625L,0)$. Supply a different loop through a CaseSpec
file with `--config`, for example

```json
{"params": {"obstacleShape": "polygon", "obstacleVertices": [[-1, 0], [0, -1], [1, 0], [0, 1]]}}
```

Give distinct vertices once, in counter-clockwise order. Reflection
requires a strictly convex loop inside the box. It uses the same B7
consumer settings as the disc. PESPH, MFM and MFV require reflected
walls. The case reports `minObstacleGap` and `inObstacle` separately
from `outsideBox`. A negative gap means the centre of a gas particle
is inside the physical obstacle.

The runner validates the placed chart before the first step, including
restored poses. Meshless initialization checks it before constructing
the first gas geometry. The shape check excludes overlaps. A thin gap
can still put the inverse donor of one reflection inside the other
solid. Keep obstacles isolated. Clearance above twice the largest live
support plus twice the largest penetration suffices for that condition
and is not a runtime threshold. A real gas pair may span the wedge tip.

The box and obstacle share one group of directed edges. Only the box
gets double reflections. For an interior point with depth $m$, give
each edge a share proportional to $\max(0, 2m-r_e)$, where $r_e$
is the distance to the finite segment. Normalize the shares at the
image point, or at the donor if it crossed the surface. Apply that
factor once to the reflected volume. Analytic pressure still integrates
each finite edge directly. For maximum trial support $H$ and penetration
$P$ the element reach is $3H+2P$. The real-pair reach is computed by
Fluxbridge at each endpoint. See `docs/derivations/crk-planar-live.md`
and Maple 128 in curvatureBoundaries for the derivation and exact cases.

## Reflected walls in two dimensions

The registered [bow shock](../src/warpSPH/cases/compressibleWalls/bowShock.py)
and [Sedov box](../src/warpSPH/cases/compressibleWalls/sedovWalls.py)
accept `--scheme CRKSPH --supportMode KernelMeanSymmetric --wallRepresentation reflected`.
Both still default to sampled walls. The registered gas rows are unchanged.
The existing rigid roster places four clockwise directed edges around the
gas and, for the bow shock, one translating disc. The experiment requires
nonperiodic B7, one lattice Owen update, the support clamp, legacy density,
and compatible CRK work. It assumes separated boundaries and excludes spin.

A real donor supplies an image for each adjacent face, one double reflection
at a right-angle corner, or a radial image across the circle. The
signed maps apply to both sides of each surface. Core builds and validates
the same particle list with that radius, including through CUDA replay.
The gas and image kernels keep their physical supports. The absolute area
Jacobian multiplies each missing donor measure once. The velocity reflection
reverses relative normal velocity and preserves relative tangential velocity.
For the disc, this velocity differs from the derivative of the moving image
position. The solver uses the image only for support, clamping, the CRK fit,
density and velocity gradient.

Each query uses the existing mirror pressure solve in the frame of each
wall element. With $G$ the integrated kernel gradient pointing into the solid,
the experimental CRK force is $-2V_i p^*G$. The element receives the
opposite force and its moment. The energy update includes prescribed
translation work. The factor two comes from an ideal half-space kernel.
This local experiment lacks the 1D face projection's discrete normalization.

The 26 December trial supplies the existing stage apparent area $V_i$
at every 2D reflected CRK interaction. The previous coefficient
$m_i/\rho_i$ remains the control and the coefficient for other schemes
using the same surface operation. The mirror solve still uses the
incident density and the gas pressure law is unchanged. This choice
retains the query factor from Frontiere et al. (2017), equation 38,
and [Spheral's gas force](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/CRKSPH/CRKSPH.cc#L294-L380).
The analytic wall closure is a local experiment. Exact discrete
balance does not follow from using a common area. The registered
wedge test checks the bottom reaction and torque using Maple 129's
independent finite-edge integral and reflected lattice sum.

At zero gap the face map reverses signed normal position continuously.
A crossed donor still contributes to every supported image sum. For
the radial map the Jacobian tends to one from either side. Its normal
remains undefined at the centre. A signed gap below zero is a physical
crossing and remains visible to the case diagnostics. There is no
projection, shift or change of the gas pressure law at that event.

Before particle-to-element search, Fluxbridge measures the maximum
penetration P over all placed bodies and gas centres. The single Owen
update permits a physical support up to four times the incoming
maximum. Pad the element reach by 2P for a crossed corner. Use the
signed gas reach for the Owen grid, the Core pair list and its reuse
decisions at stage and integrated poses. The grid can grow and repeat
a step through the existing coverage decision. A larger search grid preserves
the physical limit on the Owen update. The extra device scalar is
consumed in the same step check. An uncovered retry is a search
failure. It cannot supply a valid accepted state.

The [planar regression](../tests/test_crkPlanarWall.py) checks both
sides of contact, moving-wall impulse and compatible work. The registered
Mach-three case crosses nine gas rows in the first midpoint. Checking
numerical validity separately lets the run measure subsequent motion.
The search derivation and comparison are in the paired boundary checkout
at `docs/derivations/crk-planar-live.md` and
`results/crk-signed-20261225/README.md`.

### Matching the periodic blast control

For the early-time comparison use the periodic `sedov` case with
`dim=2`, `nx=101`, `L=2`, the same B7 kernel, deposition, integrator
and support policy as `sedovWalls`. The default
[`supportVolumeClamp="walls"`](../src/warpSPH/modules/compressibleWall/supportClamp.py)
applies the bound to **all gas rows** in a wall case. It skips the
bound in the periodic case. To compare equivalent interior updates
set `ctx.config.supportVolumeClamp = "always"` in the periodic
control after its normal scheme configuration. Leave the live
defaults alone. Stop at `goalRadius=0.42` for the pre-impact check.
Compare the same step numbers and verify their times. Quote maxima
separately from integrated energies. The two precisions already
diverge in peak density and speed on the periodic control, so
differences between the two wall impact times alone do not isolate
a geometric error. The measured crossings still reject containment.

## What would be needed at first contact

This is a kinematic check on a possible next experiment. The implemented
2D branch has no collision impulse. The first midpoint crossing cannot
be prevented by changing the magnitude of the initial pressure force alone.
The first gas predictor is $x_{1/2}=x_0+\tfrac12\Delta t\,v_0$.
The prescribed wall travels independently. Both `bowShock` and
`sedovWalls` can therefore request a pressure evaluation inside a solid.

For an isolated force-free drift, write $n$ into the gas, $d$ for the gap
and $w=(v^--U)\cdot n$ for relative normal speed. A plane is reached
after $\tau=d/(-w)$ for $w<0$. For a translating disc solve
$|x_0-C_0+\tau(v^--U)|^2=R^2$ for the first incoming root and use
the radial normal there. With zero restitution, the impulse that
removes only the remaining inward motion is $J=-mw n$. It leaves
tangential velocity unchanged and gives the body impulse $-J$.
There is no event impulse for separating motion. During the drift
the change to position at elapsed time $s$ would be
$(s-\tau)_+J/m$. An endpoint velocity change alone cannot supply
that displacement at either the midpoint or endpoint.

The event's gas kinetic increment is
$J\cdot(v^-+v^+)/2=U\cdot J-mw^2/2$. For an adiabatic wall the
corresponding gas heat would be $mw^2/2$. Both the impulse and
this thermal conversion must use the **residual** normal approach
after any pre-contact pressure evolution. Using the original incident
speed again would duplicate part of the Riemann stopping impulse.
Combining a separate event heat with a smooth-force work calculation
using the whole-step mean velocity can also count cross terms twice.
A coupled implementation would have to specify the event position,
pressure on each subinterval and compatible work for each increment.
The existing [mDBC no-penetration correction](../src/warpSPH/modules/mdbc/corrections.py)
is a useful reference for a later stabilization experiment. Its impulse
option changes velocity. Its finalize option also reconstructs position.
A CRK experiment would need to measure the extra impulse and work,
the changes to volume and density after displacement, and the effect
on convergence under time refinement. Do not target a fixed fraction
of the original cell spacing. Compression can change both the current
particle spacing and the support. Keep the unshifted signed trajectory
as the control and distinguish a centre crossing from support overlap.

### Reproducing the fixed-box comparison

Use `scripts/probe_crkWallControl.py sedovWalls` with
`--scheme CRKSPH --supportMode KernelMeanSymmetric --device cuda:0 --precision float32`,
`--execution eager --plot --video --plotBackend vispy --no-asyncPlot --no-show --progress`,
`--no-store --plotInterval 40 --velocityAlarmPlotInterval 1 --stallProgress 0.001 --stallDtSteps 200`.
Run each of `--wallRepresentation sampled` and `--wallRepresentation reflected`
in its own `--exportRoot DIR`, with `--saveResolvedConfig DIR/resolved.json`.
Use the paired boundary script `scripts/report_crk_live.py DIR` for
the impulse and energy checks. See the run log for early termination.
The last available record can precede the configured end time.

The probe records only diagnostics. At each accepted state it records
the closest gas row, UID and signed gap. For Sedov it reconstructs the
next explicit midpoint from the accepted velocity. The final prediction
is outside the run. The fixed-wall reaction comes from pressure loads
on the analytic edges or from directed gas-to-wall pairs in the sampled
midpoint work buffer. On these pairs the work fraction is one, and
the midpoint has the only nonzero RK weight. Therefore multiplying
the stored vector by minus the gas mass yields the total sampled reaction,
including viscosity. Project onto the outward sampled wall normal,
diagonal at a corner. The net vector checks momentum. The normal sum
resolves loading on opposing walls that would otherwise cancel.

## The surface term in CRKSPH

Use `n` pointing out of the gas into the solid, `w` the prescribed
velocity of the wall at the surface, and `dS` the physical surface
measure. Define `U = (v, e)`, where `e = u + |v|²/2` is specific total
energy. Use the CRK paper's **stress-flux convention**
`ρ DU/Dt = ∇·F`, with `F = (−pI, −pv)` for an ideal inviscid gas.
Pressure pushes the gas along `−n`. Let `ψ_j(x)` be a gas
interpolant, with `Σ_j ψ_j = 1` throughout the integration domain and on
its trace. Let `F_h = Σ_j ψ_j F_j`. At this point the basis and all
spatial integrals are exact. The mass-lumped left-hand side
`m_i dU_i/dt` uses the paper's Eq. 28 approximation. Equations 24–38
give the following derivation. [Frontiere, Raskin & Owen (2017), §3.1](https://arxiv.org/pdf/1605.00725#page=6)

For a physical gas domain Ω, define

$$
C_{ij} = \int_\Omega \psi_i\nabla\psi_j\,dV,\qquad
S_{ij} = \int_{\partial\Omega}\psi_i\psi_j n\,dS,\qquad
D_{ij}=C_{ij}-C_{ji}.
$$

Integration by parts gives `C_ij = S_ij − C_ji`, with the plus sign on
the outward boundary term. The partition of unity gives
`Σ_j C_ij = 0`. Averaging the strong projection
`Σ_j F_j C_ij` with its integrated-by-parts form, and adding the
zero obtained by substituting `F_i` for `F_j`, gives Eq. 33.

$$
m_i\dot U_i
= \tfrac12\sum_j (F_i+F_j) D_{ij}
 + \underbrace{\tfrac12\int_{\partial\Omega}
                 \psi_i(F_i+F_h)n\,dS}_{T_i^{\rm trace}}.
$$

The volume term is antisymmetric in a pair. The surface integrand
`S_ij` is symmetric in the labels. Summing the trace term over rows
gives `∫ F_h n dS`. For a constant state, writing
`a_i = ∫ ψ_i n dS`, the exact row sum is
`Σ_j D_ij = −a_i`. The volume term is then `−F_i a_i` and the trace is
`F_i a_i`. Periodic faces cancel in the periodic chart. The terms below
concern physical wall faces.

### Replacing the flux

For an impermeable adiabatic free-slip wall the gas-side interfacial
normal velocity relative to the wall is zero. In a control volume moving
with the wall, the advective mass, momentum and total-energy terms carry
the factor `(v*−w)·n = 0`. In the stress-flux convention the applied
flux into the gas is

$$
f^* = F^*n = \left(-p^* n,\,-p^* w\cdot n\right),
\qquad f^*_{\rm mass}=0.
$$

There are two distinct discrete equations to consider.

1. Replace the physical flux in the weak equation underlying the strong
   projection, while retaining its volume discretization. The
   mass-lumped correction to the old right-hand side is
   `∫ ψ_i (f* − F_h n) dS`. Hence the complete term paired with
   `½ Σ_j (F_i+F_j)D_ij` is

   $$
   T_i^{\rm weak}
      = \int_{\partial\Omega}\psi_i f^*\,dS
         + \tfrac12\int_{\partial\Omega}\psi_i(F_i-F_h)n\,dS.
   $$

   The second term sums to zero over the gas rows. It redistributes
   momentum and energy in the boundary stencil, so its row-energy
   contribution need not equal the local wall power of its row force.
   The equation recovers the unmodified projection when `f*=F_h n`.

2. Prescribe the physical numerical flux as the entire boundary term of
   the split scheme, `T_i = ∫ ψ_i f* dS`. The summed flux is also
   `∫ f* dS`. At a constant state respecting the wall, both equations
   agree. Away from that state this is a separate discretization, whose
   row force and wall power are conjugate at each surface location.
   It provides a simple comparison for the endpoint residual below.

The factor of one half in Eq. 33 applies to the **two** interior traces
in `T_i^trace`. Substituting `f*` just for `F_h n` in that average
would give total `½ ∫ (F_h n+f*) dS`, which generally changes the
prescribed flux. Adding a full wall flux to `T_i^trace` would count both
fluxes. The physical choice of `p*` and the row distribution must both
be checked.

### What collocation changes

In the default product-volume pair rule from Eq. 38, the implemented
vector in the pressure force is

$$
D^{\rm col}_{ij}
= V_iV_j\big[\nabla_i W^R_{ij}-\nabla_j W^R_{ji}\big].
$$

The corresponding force is `−½(P_i+P_j)D_ij^col`. The actual pair helper computes
each corrected gradient with its source radius, using neighbor and reverse
query corrections, and includes the corresponding limited viscous
pressure term. A symmetric eligible pair set and consistent pair
coefficients are required to retain global cancellation. The public
`KernelMeanSymmetric` CRK configuration and the `Scatter` setting
for building RK factors play different roles. `Gather` in a case's
general support mode does not make those RK factor sums query-supported.
[warpSPH pair rule](../src/warpSPH/modules/crk/_warp_accel.py) · [CRK step and support warning](../src/warpSPH/schemes/compressible/crkSPH.py)

The row identity for exact $D$ need not survive the one-point volume
approximation in $D^{\rm col}$. With the direct numerical flux,
a positive constant pressure $p_0$ at rest has a momentum residual

$$
R_i^{(0)}=-p_0\left(\sum_jD^{\rm col}_{ij}+a_i\right)
$$

even with exact wall integration and an exact reproducing basis. An
occupied support moment or a one-sided corrected gradient with zero
constant response does not imply this identity for the antisymmetric
operator. Measure the two contributions separately and report the
absolute residual relative to the local pressure load scale. A nonzero
residual can also occur with both wall terms outside the support, for
example on unequal-volume or disordered stencils. An endpoint cannot
supply a traction to a nonincident row.

For an affine manufactured pressure `P(x)=P_i+g·(x−x_i)`, with matching
wall pressure and the constant identity satisfied, the direct flux also
requires the following tensor identity to yield the collocated force
`−V_i g`.

$$
\tfrac12\sum_j D^{\rm col}_{ij}(x_j-x_i)^\mathsf{T}
 + \int_{\partial\Omega}\psi_i n(x-x_i)^\mathsf{T}\,dS
 = V_i I.
$$

For exact $D$ and a linearly reproducing basis, integration by parts
gives
`Σ_j D_ij (x_j−x_i)^T = 2(∫ ψ_i dV) I − ∫ ψ_i n(x−x_i)^T dS`.
Thus the direct flux difference from the exact projected affine
gradient includes half the boundary moment, even before collocation.
The weak replacement carries the half-moment correction when
`F*=F_h n`. This manufactured derivative is a consistency diagnostic,
independent of a hydrostatic or flowing model. It does not imply that
the direct route is affine-exact at a physical wall. The CRK paper
reports a consistency loss for the antisymmetrized interior force as
well. [Frontiere, Raskin & Owen, Appendix B](https://arxiv.org/pdf/1605.00725#page=48)

For example, in the unit interval, interpolants $3/2-5x/2$ and
$-1/2+5x/2$ reproduce points at $1/5$ and $3/5$, with integrated
volumes $1/4$ and $3/4$. For $P=1+2x$ the direct split gives forces
$(0,-2)$ and the weak form gives the exact projected forces
$(-1/2,-3/2)$. Both sum to the same applied endpoint traction. This
checks the row difference in exact arithmetic, independently of an
SPH case or kernel.

Both local balance and endpoint normalization matter. In 1D for an
isolated left-wall stencil, forcing row balance by replacing each weight
with `−Σ_j D_ij^col / n_left` need not produce weights that sum to one,
and need not give positive or compactly supported values.
A section sum in a long uniform lattice makes the distinction explicit.
Write `Δx` for the spacing, `V` for the common apparent particle
length, and `g_k = ∂_i W^R_ij` for an interior pair at source offset
`k Δx > 0`. A cut far from both walls has exactly `k` pairs crossing it
at each positive offset. Pair antisymmetry collapses the cumulative row
sum left of the cut to `2V² Σ_{k>0} k g_k`. Interior linear gradient
reproduction gives `2VΔx Σ_{k>0} k g_k = 1`, so the cumulative row sum is `V/Δx`. Even in this favorable lattice example, replacing
the endpoint weights by the row sums would give the wrong total force
if `V ≠ Δx`. Endpoint normalization does not cure a row-balance
error. This study calls for measuring each residual against the
established particle stencil before choosing any change to that stencil.

### A rest state that fails locally

For the nominal `closedBox` lattice at its configured resolution,
freeze the initial supports at four spacings and take the exact
geometric gas volumes $V=\Delta x=m/\rho$. For this diagnostic both
surface choices agree. At the left end the bulk and surface forces on
the second gas row are $+0.35271415$ and $-0.36937638$ in units of
pressure times cross section. Their difference from balance is
$-0.01666223$. The fifth row has a smaller residual of $-0.00001425$
and receives no direct wall force. Neighbours in its bulk force still
have truncated fits. Each end balances exactly when summed to an
interior cut.

These values follow from an exact differentiation of the normalized
B7 interpolant in `curvatureBoundaries/maple/79_crk_rest_balance.mpl`.
They isolate a spatial error under idealized volumes. They do not
measure the sampled solver or include its Owen iteration. Fitting
another common wall pressure cannot balance rows outside the support.

## Candidate 1D endpoint model

Take Ω = `(x_L,x_R)`. The endpoints have normals `−1,+1`. The
codimension-one measure is counting measure (equivalently a tube of unit
cross section). Start on frozen registered-case snapshots with their
actual wall locations, gas particle centers, masses, kernel and effective
supports. The initial diagnostic assumes static ends, one material,
the existing product volume and interior limited dissipation, and zero
wall heat flux. Retain the configured adaptive controls in solver
comparisons. `NoScheme` skips the iterative support solve, while the
sampled CRK caller still applies its separate clamp when configured to
do so. It does not by itself match supports in the two representations.
[Support dispatch](../src/warpSPH/modules/adaptiveSupport/optimalSupport.py) ·
[Sampled support clamp](../src/warpSPH/modules/compressibleWall/supportClamp.py)

For the first check, use the **gas-only** source volumes and supports
in the RK partition. At a query point $x$, let
$r_j=x-x_j$, $\omega_j=V_jW(r_j,H_j)$ and
$M_k=\sum_j\omega_j r_j^k$ for $k=0,1,2$. For a nonsingular
weighted affine fit,

$$
B=-M_1/M_2,\qquad
A=(M_0-M_1^2/M_2)^{-1},\qquad
\psi_j(x)=\omega_j A(1+B r_j).
$$

The moments give `Σ_j ψ_j=1` and `Σ_j ψ_j x_j=x`. The endpoint $b$
uses these formulas at $x_b$, with `ω_i = 0` when $|x_b-x_i| \ge H_i$.
Distinct source locations with positive weights are required for
`M_0 M_2 − M_1² > 0`. A singular or empty stencil cannot supply this
trace. Check the scale and conditioning of the same moment solve
used in the bulk. A fallback correction that drops reproduction must
be accounted for in the consistency checks. Core's
`crk/crk_wrapper.py` exposes a distinct `referenceState` for the
gas population. Internally the moment operation takes
`referenceParticles` and `referenceVolumes` separately.
The wrapper estimates its own reference volumes and, when passed a
distinct population, may build a separate reference grid. That behavior
needs checking against the typed wall interaction lifetime and the same
live gas volumes used in its bulk force. Including continuum solid basis
weight in the RK normalization would remove the unit partition over gas
rows central to the surface derivation.

Even at a well-conditioned endpoint, first-order consistency generally
requires signed $\psi_i(x_b)$ because a convex combination of points strictly
inside an interval cannot have their endpoint as barycenter. For the
direct split diagnostic use `α_ib=ψ_i(x_b)` to distribute wall force,
so that the force and power on gas row $i$ from endpoint $b$ are

$$
f_{ib}=-\alpha_{ib} p_b^* n_b,\qquad q_{ib}=f_{ib} w_b.
$$

The endpoint traction is exactly `−p_b* n_b` after summation when the
weights sum to one, including in a constant state. This row-distribution
choice can assign a force pointing out of the gas to rows with negative
weights. The sign is a modeling issue for penetration, rarefaction and
positive energy. Choosing convex distribution instead would change
the first moment of the traction and would require recomputing the
constant/affine residuals. No endpoint pressure model by itself resolves
this tradeoff.

Use a distinct, admissible gas state for the Riemann solve. A concrete
first-order model to check is a single common endpoint state formed
by a normalized, nonnegative kernel blend of actual gas primitive
states.

$$
\theta_{ib}=\omega_i(x_b)/M_0(x_b),\qquad
(\rho_b,p_b,v_b)=\sum_i\theta_{ib}(\rho_i,p_i,v_i).
$$

For positive incident density and pressure and nonempty support the
blend is positive, preserves constants and is first-order accurate for
resolved smooth data. In particular, for a Lipschitz field, the error is
bounded by its Lipschitz constant times the largest distance of a
contributing source from the endpoint. The blend does not recover a
shock trace until the incident data resolve the corresponding state. An affine-exact signed extrapolation
of primitive variables can violate the EOS domain and warrants separate
analysis. For a continuous one-sided B7 fit the signed extrapolation
can already reach zero pressure at a worst-case contrast of 5.36477.
The derivation and its limits are in
`curvatureBoundaries/docs/derivations/crk-endpoint-trace.md`.
This bound supplies no particle threshold. The convex gas-state model and signed traction distribution
have separate roles. An empty stencil supplies neither and must register
as a failure of the modeled domain.

Use the existing ideal-gas wall Riemann pressure law with
`a=(v_b−w_b)n_b` positive for approach. For valid gas data,
`c=√(γp_b/ρ_b)`, `A_R=2/((γ+1)ρ_b)` and
`B_R=(γ−1)p_b/(γ+1)`. The reflected shock branch solves
`(p*−p_b)√(A_R/(p*+B_R))=a`. The recession branch is
`p*=p_b[max(0,1+(γ−1)a/(2c))]^(2γ/(γ−1))`.
At rest `p*=p_b`. Recession can reach zero-traction vacuum.
Compression is already present in this flux. The model uses this one
pressure and the same wall velocity for its force and power, with the
existing interior CRK dissipation still active. An additional wall
artificial pressure would require a different derivation and control.
The sampled helper computes the same local Riemann law for wall-row
state preparation using device Torch tensors. A reusable interaction-local
Warp entry to that particular law, with the same domain and policy,
remains to be established.
[Sampled wall pressure law](../src/warpSPH/modules/compressibleWall/wall.py) ·
[Gas-law checks](../tests/test_compressibleWallState.py)

### Volume, density and limited reconstruction

The default preparation calls the stage support solver, builds/reuses the
particle adjacency, applies the sampled support clamp, evaluates CRK
factors/density, and repeats the factors after sampled wall-state
updates. On the Warp path, Core computes apparent volume from unweighted
query-supported kernel sums, computes moments and their gradients from
source-supported volume-weighted sums, and evaluates the legacy
mass-over-volume density using the corrected source-supported kernel.
In the units of the 1D model $V_i$ has length units, and its
thermodynamic density is the ratio

$$
\rho_i^{\rm legacy}
 = \frac{\sum_j m_j V_j W^R_{ij}}{\sum_j V_j^2 W^R_{ij}}.
$$

Thus `m_j/V_j=ρ_0` for all contributing $j$ suffices for constant
density, subject to a resolved denominator. A wall force evaluation
does not define those volumes or that ratio. The velocity-gradient
operator uses Scatter, CRK factors and apparent volumes to form both
the continuity diagnostic and the limiter input. A gas-only one-sided
fit is the candidate for the frozen gradient diagnostic, with separate
checks of constant and affine fields.
Sampled momentum and energy partition remain the independent legacy
control. [CRK factors](../src/warpSPH/modules/crk/terms.py) ·
[Shared compressible stage preparation](../src/warpSPH/modules/compressibleStage.py)

For an apparent-volume candidate on a frozen support snapshot, let
`N_i = Σ_j W(x_i−x_j,H_i)` and
`λ_i = ∫_(solid) W(x_i−y,H_i)dy`. The continuum identity for a
locally uniform gas number density is `N_i ≃ (1−λ_i)n_i`, which
motivates `V_i=(1−λ_i)/N_i` with positive gas occupancy and a
resolved kernel sum. In 1D `λ_i` is a finite piecewise
kernel antiderivative from the support-clipped intervals outside the
ends, with dimensionless output. Its query gradient is
$G_i=\sum_b W(x_i-x_b,H_i)n_b$, by taking the solid outward normal to
be $-n_b$. This uses an uncorrected kernel and has inverse-length
units. The dimensionless trace vector $a_i=\sum_b\psi_i(x_b)n_b$
contains wall-point correction factors and the source volume. It is
a separate quantity even at fixed support. The particle sum and continuum
occupancy generally have different lattice errors, so this model need
not give the geometric length `Δx` or a constant legacy density on
the sampled rest lattice. Compare these quantities explicitly against
the matched full lattice, exact reflecting image control and the
registered physical state. A separate pure geometry moment would not
establish a thermodynamic closure. A precomputed volume input exists
in warpSPH's CRK factors. Whether this volume model qualifies is open.

The gas-only RK partition can use each source support at its live value. A proposal to replace the support, density or
gradient contributions of a virtual source medium by an analytic
integral would additionally need a specified extension $H(y)$, density,
and, where used, velocity and its derivatives. With Scatter, frozen
query support does not integrate variable $H(y)$. The current
`numberDensitySums` entry in stage support serves the corresponding
constraint on particle lists and does not complete the Owen `ψ_0` or
the graph path. The Owen statistic, every support iteration and its
bounds, the final volume and density, and the accepted configuration
all need a common model before an adaptive wall trajectory qualifies.
[Adaptive support entry](../src/warpSPH/modules/adaptiveSupport/stage.py)

## Compatible mechanical work

The continuous specific internal-energy rate from the direct endpoint
model is

$$
m_i \dot u_i|_{\rm wall}
 = \sum_b \big(q_{ib}-v_i\cdot f_{ib}\big)
 = \sum_b f_{ib}\cdot(w_b-v_i).
$$

Use the same force in momentum, energy and the reaction. On a static
wall the wall's external power is zero. For example, compression
into a stationary left endpoint gives an inward gas force and positive
instantaneous internal-energy production for an approaching row with
positive weight. On a translating left piston the same inward force
has positive external power if the piston moves into the gas.
The body reaction is `−Σ_i f_ib`. In higher dimensions its torque
uses the surface point as the moment arm and the same traction under
the integral. If the weak replacement is chosen instead, the remainder
in $T_i^{\rm weak}$ requires its own conjugate row energy rate
$T_i^{E,\rm rem}-v_i\cdot T_i^{p,\rm rem}$ with zero **total**
external energy contribution from this internal redistribution.

For an accepted fixed-mass Runge–Kutta step with weights $b_s$ and
timestep `Δt`, define

$$
U_i^p=\Delta t\sum_s b_s\sum_b f_{ib}^{(s)},\qquad
U_i^E=\Delta t\sum_s b_s\sum_b
  f_{ib}^{(s)}\cdot w_b^{(s)},\qquad
\bar v_i=(v_i^n+v_i^{n+1})/2.
$$

Here $U_i^p$ denotes wall impulse and $U_i^E$ is external wall work.
The exact finite-step update associated with this impulse is

$$
m_i\Delta u_i|_{\rm wall}=U_i^E-\bar v_i\cdot U_i^p .
$$

The kinetic-energy difference is
$K_i^{n+1}-K_i^n=\bar v_i\cdot m_i(v_i^{n+1}-v_i^n)$.
The velocity average uses the accepted increment from all impulses. Using an average built from the wall impulse alone misses the
cross terms in kinetic energy. A stage velocity generally differs
from the required accepted velocity average. Other force
and contact/Dirichlet impulses, if present, require their own work
accounting. For a gas pair, the corresponding total thermal work
from an impulse $I_{ij}=-I_{ji}$ is
`(v̄_j−v̄_i)·I_ij`, with complementary shares. Summation then
gives the accepted gas energy change $\sum_i U_i^E$ for the closed
gas plus a prescribed wall, with no other energy transfers.
[Frontiere, Raskin & Owen, §3.3](https://arxiv.org/pdf/1605.00725#page=11)

The instantaneous wall energy rate belongs in the predictor and the
finite-step identity belongs in the accepted compatible update. In
current warpSPH, `CompSPHSystem.finalize` overwrites the predicted
energy from `PairWork.energyIncrement`. Its weighted bulk sum uses the
accepted velocity average, and can rerun the step when stage pair
lists differ. Sampled walls force the fluid to take the fluid–wall
share and suppress the reservoir-row update. A sampled
`wall is None` test alone does not establish that the faster
recomputed fluid pair path accounts for an analytic wall. The endpoint
identity only needs weighted row impulse and work for an attempt, since
the same `v̄_i` contracts all its stages. There is no need to store
every query–endpoint pair or every stage just for energy. The reflected endpoint path supplies these quantities through
the stage update and the existing attempt-local pair work. Shifting all gas and wall velocities by the
same constant leaves $U_i^E-\bar v_i\cdot U_i^p$ invariant and adds
the expected frame-dependent impulse work to $U_i^E$. A replay or rejection must discard and
recompute attempt work and produce the same accepted loads. The
endpoint incidence can be reduced in each stage if the accepted row
and body ownership is preserved.
[Pair-work lifetime](../src/warpSPH/modules/compSPH/pairWork.py) ·
[Compatible finalization](../src/warpSPH/systems/compSPH.py) ·
[Expanded/recomputed routing](../src/warpSPH/modules/crk/storage.py)

No energy-conservation identity guarantees per-row positivity.
With signed weights, even approaching gas can get a negative row
thermal increment. With positive weights and acceleration into the
gas, an explicit finite-step $\bar v_i$ can still move past the wall
velocity, or a physically withdrawing wall can cool the gas. As a
one-row example, a static wall with impulse $I$ gives
$\Delta u=-v^n I/m-I^2/(2m^2)$. An approaching row with $v^n<0$
and $I>0$ heats for $0<I<-2mv^n$ and cools for larger impulses.
For the positive-pressure gas controls, check positive density and
thermal energy at each EOS evaluation and in the accepted state.
Positivity of `p*` alone gives no such bound. Any timestep restriction
or energy repartition would need a physical derivation and evidence
on the configured cases, including severe compression and withdrawal.
An unaccounted energy floor changes the budget. No acceptance is implied
by global pressure balance or a globally conservative work ledger.

## Primal evidence and open dependencies

- Start at the registered `closedBox` resolution (`nx=200`).
  Record the configured B7 profile, particle spacing, wall positions,
  mass, pressure, gamma, timestep policy and effective support. The
  registered default scheme is Monaghan and the general support mode is
  Gather. Use deliberate, matched CRK configurations with its documented
  symmetric mode for the comparison. Freeze snapshots for the initial diagnostics and compare solver
  trajectories using their configured Owen support. Compare
  exact single-endpoint traction and sign as well as both-end total
  force, per-row pressure residuals, density/EOS residuals, linear
  reconstruction and minimum clearance. A zero total force across
  equal-pressure endpoints can hide an incorrect factor or sign at
  each end. Use independent Maple evaluations on the representable inputs
  for the B7 occupancy or any analytic moments, signed weights and
  row contractions. [Registered case](../src/warpSPH/cases/compressibleWalls/closedBox.py)
- Test the existing `shockReflection` case (`nx=400`) at its wall
  position against its Rankine–Hugoniot states and reflected-front
  trajectory, with matched sampled/mirror controls using the same
  kernel, support settings and timestep policy. Carry the test through
  the reflected shock and report individual impulses, pressure
  plateaus, min `ρ,u,p`, entropy through the shock, energy residual
  and any penetration. Validate the stationary closure before its
  moving-wall work on the registered `piston` case (`nx=400`), whose
  exact compression/withdrawal solution supplies wave speeds and face
  states. The `woodwardColellaWalls` CRKSPH case (`nx=1032`) is a
  later strong reflected-interaction check. It uses B7 and different
  pressure regions. Record its effective support and retain the configured controls. [Reflection](../src/warpSPH/cases/compressibleWalls/shockReflection.py) ·
  [Piston](../src/warpSPH/cases/compressibleWalls/piston.py) ·
  [Blast waves](../src/warpSPH/cases/compressibleWalls/woodwardColellaWalls.py)
- A planar image reference mirrors every incident source about the
  endpoint, preserves scalar gas variables, mass and support, and
  reverses normal velocity relative to the wall. CRK vector/tensor
  fields and RK coefficients transform under reflection. Spheral's
  implementation uses planar ghost reflection and compatible pair
  accelerations. Those are reference pathways for discrete symmetry
  and work accounting. They do not implement the analytic endpoint
  flux above. [Spheral reflection](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Boundary/ReflectingBoundary.cc) ·
  [Spheral CRKSPH pair forces](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/CRKSPH/CRKSPH.cc) ·
  [Compatible thermal-energy policy](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Hydro/SpecificThermalEnergyPolicy.cc)
- [Runner admission](../src/warpSPH/runner/runner.py) on this branch
  covers a 1D column between two interval bodies and the experimental
  2D box with an optional translating disc. Both require gas-only rows,
  nonperiodic B7 with symmetric kernel means, one
  unweighted lattice Owen update, the volume bound, legacy summation
  density and compatible CRK work. The [admission checks](../src/warpSPH/modules/compressibleWall/crkIncident.py)
  list the remaining configuration restrictions. The sampled path
  remains available. Only reflected gas supports prescribed translation
  at constant velocity. Accelerated or spinning bodies, other geometries
  and mixed sampled and element rosters have no analytic CRK closure here.

A later GSPH wall can use the same sign convention and physical flux.
Its reconstruction, pair Riemann star velocities, volume/continuity
closure and accepted energy update need their own derivation. The existing sampled GSPH
path prepares a wall row before pair solves. Applying the wall
interfacial pressure as a new flux would require accounting for that
existing shock response. [GSPH step](../src/warpSPH/schemes/compressible/gsph.py)

## Reproducing the sampled controls

[The control driver](../scripts/probe_crkWallControl.py) uses the
registered cases and their normal command-line parser. It replaces
their profile plots with the existing 1D VisPy display copy. The
extra coordinate exists only for rendering. The case initializer,
evolution and diagnostic functions stay in place.

From this checkout, set `out` to a fresh results directory under
`curvatureBoundaries/results/`. Run these bounded controls sequentially
in the Warp environment with CUDA. Keep the video, progress and
watchdog options. The flags explicitly select CRKSPH and its symmetric
support mode. The reflection run stops after reflection, before the
left rarefaction can reach the reflected front.

```bash
set -euo pipefail
export WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp
run_crk_wall_control() {
    local name=$1 precision=$2 dest=$3 cadence=$4
    shift 4
    mkdir -p "$dest"
    python -u scripts/probe_crkWallControl.py "$name" --device cuda:0 \
        --precision "$precision" --scheme CRKSPH --supportMode KernelMeanSymmetric \
        --plot --video --plotBackend vispy --no-asyncPlot --no-show --progress \
        --velocityAlarmPlotInterval 1 --stallProgress 0.001 --stallDtSteps 200 \
        --exportRoot "$dest" --store --storeMode trajectory --exportInterval "$cadence" \
        --saveResolvedConfig "$dest/resolved.json" "$@" 2>&1 | stdbuf -oL tr '\r' '\n' | \
        tee "$dest/run.log" >(grep -E --line-buffered 'VELOCITY ALARM|stopping|stops the run|non-finite|Traceback' > "$dest/alarms.log" || true)
}
for precision in float32 float64; do
    run_crk_wall_control closedBox "$precision" "$out/rest/$precision" 0.01
    run_crk_wall_control shockReflection "$precision" "$out/reflection/$precision" 0.01 --tLimit 0.42
done
run_crk_wall_control shockReflection float32 "$out/dense32" 1e-8 --tLimit 0.32
```

For the dense export, check that the saved step numbers cover every
accepted step before interpreting consecutive states. The trajectory
contains the evolved gas fields and supports. The sampled control has no exported
wall impulse. The boundary repository's
`docs/derivations/crk-reflection-trace.md` describes replay of the
incident gas fits on these states. Its one-sided signed extrapolation
can turn compression into recession even when pressure and density
are both positive.

## Reproducing the live experiment

Use the same shell function, a fresh `out` and the matching boundary
checkout in `boundary`. Use the same Core precision throughout each
process. The test `tests/test_crkIntervalWall.py` exercises a standalone
stage, including the signed reactions and the gas power balance.

```bash
for precision in float32 float64; do
    rest="$out/dense-closedBox-$precision-2"
    shock="$out/dense-shockReflection-$precision-0.42"
    run_crk_wall_control closedBox "$precision" "$rest" 1e-8 --wallRepresentation intervals
    run_crk_wall_control shockReflection "$precision" "$shock" 1e-8 --wallRepresentation intervals --tLimit 0.42
    for folder in "$rest" "$shock"; do
        python "$boundary/scripts/report_crk_live.py" "$folder" > "$folder/measure.json"
    done
done
```

For the timestep check use FP64 with `--cflFactor 0.15`, stopping the box at
`--tLimit 0.05` and reflection at `--tLimit 0.42`. For the separate graph
check replace the storage flags with `--no-store --execution graph` and
inspect the replay and fallback counts in `resolved.json`. The dense
trajectory exports gas masses at solver precision, the weighted wall
acceleration and the last stage's signed body forces. The latter equal
the weighted forces for the registered midpoint tableau $(0,1)$ only
in this comparison. The report uses the first saved step as its origin.

For the reflected comparison rerun the two dense commands with
`--wallRepresentation reflected` and a fresh output directory.
Repeat the FP64 shock separately with `--cflFactor 0.15` and with
`--nx 800 --wallLayers 32`. Doubling both counts keeps the faces
at $\pm0.92$. The report checks the initially heavier particle
adjacent to the shock, the maximum on directly loaded rows and
the column thermal energy above the exact reflected pressure at
the measured densities. Use the same graph flags as above with
storage off.


## Reproducing the piston comparison

Use the same `run_crk_wall_control` function and a fresh results folder.
Set `boundary` to the paired curvatureBoundaries checkout. Run each
report with this solver checkout on the import path. It needs a dense
trajectory and the completed runner log.

```bash
piston_control() {
    local precision=$1 speed=$2 model=$3 tag=$4 end=$5
    local folder="$out/$tag-$model-$speed-$precision"
    shift 5
    run_crk_wall_control piston "$precision" "$folder" 1e-8 \
        --pistonSpeed "$speed" --wallRepresentation "$model" --tLimit "$end" "$@"
    python "$boundary/scripts/report_crk_piston.py" "$folder" > "$folder/measure.json"
}
for precision in float32 float64; do
    for speed in 1 -1; do
        for model in sampled reflected; do
            piston_control "$precision" "$speed" "$model" dense 0.6
        done
    done
done
for speed in 1 -1; do
    piston_control float64 "$speed" reflected half 0.6 --cflFactor 0.15
done
piston_control float64 1 reflected fine 0.6 --nx 800 --wallLayers 32
piston_control float64 -1 reflected fine 0.61 --nx 800 --wallLayers 32
```

Withdrawal reserves the piston travel and four empty cells. At twice
the resolution a horizon of 0.61 preserves the initial face at −0.30
and the original gas mass. Compare at the actual saved times. For
graph execution use the no-storage flags above and omit the archive
report. The graph run checks execution and the case diagnostics only.
