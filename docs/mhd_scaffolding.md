# MHD scaffolding and implementation contracts

The [SPMHD investigation](../SPMHD_PLAN.md) owns the experimental particle
formulation and its validation gates. The [driven turbulence plan](../DRIVEN_TURBULENCE_PLAN.md)
owns magnetic extensions to meshless fluxes and forcing. Both can use the
[independent continuum references](../scripts/_mhdReference.py).

## Running the periodic SPMHD examples

Use a checkout install of this branch, the Warp backend, VisPy and ffmpeg.
From the repository root, set precision before the first import. For a headless
machine prefix each movie command with `xvfb-run -a`. Choose fresh output
directories. The scripts deliberately refuse to mix old and new frames.

```sh
export warpSPHCore_PRECISION=float64
python -m pytest examples/spmhd tests/test_mhdReference.py
python examples/spmhd/periodic.py alfven --nx 64 --export-root reports/alfven
python examples/spmhd/periodic.py divergence --sigma 0.2 --export-root reports/clean
python examples/spmhd/periodic.py sound --dt-max 0.0018 --export-root reports/acoustic
python examples/spmhd/periodic.py guide --dt-max 0.0018 --xi 0.5 --export-root reports/guide
```

For the full acceptance check, run four companion controls and pass all eight
directories in the order below. Each argument names a directory with a saved
metrics file. The checker verifies the case settings, endpoint times and
numerical targets. The uncorrected and full-correction guide-field cases are
diagnostics and are deliberately excluded from this acceptance set.

```sh
python examples/spmhd/periodic.py alfven --nx 32 --export-root reports/coarse
python examples/spmhd/periodic.py alfven --dt-max 0.00225007640465 --export-root reports/half
python examples/spmhd/periodic.py divergence --export-root reports/off
python examples/spmhd/periodic.py divergence --sigma 0 --export-root reports/wave
python examples/spmhd/validate.py reports/coarse reports/alfven reports/half reports/off \
    reports/wave reports/clean reports/acoustic reports/guide
```

These short CPU controls use the Integrators RK4 driver directly, like the
experimental acoustic core. They are outside the registered solver roster.
Each emits step, time, timestep and maximum speed, a VisPy movie and
`metrics.json` with initial and final budgets. Runtime covers the stepping
loop including progress and drawing, excluding setup and final encoding.
Use `--dt-max` to lower the CFL ceiling. The solver recomputes the bound
on the initial and every accepted state. A captured CUDA derivative on a
known valid neighbor list is a separate test from whole-step GPU replay.

| Unit periodic box, rho = P = mu = 1, gamma = 5/3 | Comparison |
| --- | --- |
| `alfven` | B = (1, 0.1 cos(2πx), 0.1 sin(2πx)), v = (0, −By, −Bz). At one crossing compare both transverse components with the exact wave. Separate relative RMS error, signed phase offset and amplitude ratio. |
| `divergence` | Bx = 0.01 sin(4πx), other fields at rest. Compare omitted `--sigma`, zero and 0.2 at half a sound crossing. The deliberately non-solenoidal seed exercises the coupled equations. Check both divergence estimators and the cleaning reservoir. |
| `sound`, `guide` | Initially vx = 0.001 sin(8πx), Bx = 0 or 4. Compare velocity at particle labels with the linear standing wave after half a period. Vary `--xi` between 0, 0.5 and 1 on the magnetized case. Check the smallest signed neighboring gap in units of dx. |

### Discrete equations and scope

The [sampler](../src/warpSPH/sample/spmhd.py) uses the Core lattice factor
once on mass with the raw cubic spline, common compact radius R = 4 dx and
smoothing length h = R/2. Positions have d components. Velocity and magnetic
field have three. Only the first d components advect positions. The
[state](../src/warpSPH/systems/spmhd.py) stages x, v, thermal u, q = B/rho
and phi = psi/c_h. Summation density and B = rho q are refreshed at each
stage and at the accepted positions. The [scheme](../src/warpSPH/schemes/experimental/spmhd.py)
combines the ideal gas EOS with [particle operators](../src/warpSPH/modules/spmhd/operators.py).
For fixed h, write G_ij = grad_i W_ij and L_i = sum_j m_j (v_j − v_i) ⊗ G_ij / rho_i.

- Dq/Dt = L q and Du/Dt = −P trace(L)/rho. Only spatial columns enter L q.
- S = B ⊗ B / mu − (P + |B|²/(2 mu)) I. Acceleration is
  sum_j m_j (S_i/rho_i² + S_j/rho_j²) G_ij.
- Optional tensile subtraction adds −xi q D_sym(B)/mu, where D_sym(B)
  is rho_i times the same symmetric sum with B dotted into G. This changes
  momentum and mechanical work. The default coefficient is zero.
- Difference divergence D(B) = sum_j m_j (B_j − B_i) · G_ij / rho_i drives
  cleaning. Dphi/Dt = −c_h D(B) − phi trace(L)/2 − sigma c_h phi/h.
  The companion term in Dq/Dt is −sum_j m_j (psi_i/rho_i² + psi_j/rho_j²) G_ij.
  The [speed bound](../src/warpSPH/modules/timestep/spmhd.py) uses
  c_h² = gamma P/rho + |B|²/(mu rho) and limits the damping rate as well.
- Total specific energy is u + |v|²/2 + (|B|² + phi²)/(2 mu rho).
  Damping removes sigma c_h phi²/(h mu rho) per unit mass per unit time.
  No compensating heat is added. The entropy proxy is mass-averaged P/rho^gamma.
  Divergence RMS is volume weighted and dimensional. Signed means alone can
  hide large local errors.

See [Tricco (2023), eqs. 16, 36 and 39](https://arxiv.org/abs/2311.13666)
and [Tricco, Price & Bate (2016), §§2.3–2.5](https://arxiv.org/abs/1607.02394).

### Oblique propagation

The [oblique sampler](../src/warpSPH/sample/spmhdOblique.py) rotates the
linearized ideal MHD eigenproblem in [Stone et al. (2008), Appendix A
and §8.6](https://arxiv.org/abs/0804.0402) into a periodic square. This
local test uses k = 2π(1,2), n = k/|k| and a transverse unit vector t with
components 0.6 along the in-plane tangent and 0.8 along z. With rho = P = 1,
Bn = Bt = sqrt(8 mu), beta = 1/8. For a right-moving mode of speed c,
continuity and induction give vn = c δrho and δBt = (Bt vn − Bn vt)/c.
Substitution into the two momentum equations gives

```text
c² [vn] = [ gamma + Bt²/mu    −Bn Bt/mu ] [vn]
   [vt]   [ −Bn Bt/mu          Bn²/mu   ] [vt].
```

Use the small or large eigenvalue for the slow or fast family. Displace
equal masses longitudinally to seed δrho = 0.001 cos(k·x) to first order.
Set pressure from the measured density via P = rho^gamma, and normalize
the prescribed magnetic field by that same density. The linear reference
uses current particle positions. The fit includes a constant, a sine and
a cosine, retaining the sign of the slow-mode transverse field. The mode
diagnostic projects pressure and transverse field onto the two polarizations.
It estimates what the measured initial seed alone would produce under linear
evolution. The stored longitudinal velocity alone cannot separate all four
propagation directions at later times.

```sh
python examples/spmhd/oblique.py fast --nx 32 --xi 0.5 --export-root reports/fast32
python examples/spmhd/oblique.py fast --nx 64 --xi 0.5 --export-root reports/fast64
python examples/spmhd/validate_oblique.py reports/fast32 reports/fast64
python examples/spmhd/oblique.py slow --nx 64 --xi 0.5 --export-root reports/slow64
python examples/spmhd/oblique_modes.py reports/slow64
python examples/spmhd/oblique_stage.py --nx 32 64 --xi 0.5
```

The stage diagnostic evaluates the initial derivative without advancing time.
Using adiabatic work, it infers dρ/dt = ρ² (du/dt)/P and reconstructs
dB/dt = ρ (dq/dt) + q (dρ/dt). It compares with the linear prediction
for the measured seed. Both velocity projections are available at this stage,
so the diagnostic separates forward and backward polarizations. Complex pairs
give cosine and negative sine coefficients. Modal rates are in units of
|k| c δrho.

Use a second run with half the fine run's `firstDt` as `--dt-max` for the
optional `--half-dt` directory in the oblique checker. The slow mode at
64² is a known failure. An uncorrected slow wave can trigger the velocity
alarm while conserving total energy.

### Artificial viscosity and resistivity

The [pair operator](../src/warpSPH/modules/spmhd/dissipation.py) implements
a fixed-support variant of [Price & Monaghan (2005), eqs. 27–38](https://arxiv.org/abs/astro-ph/0509083)
and [Tricco & Price (2013), eqs. 4 and 6](https://arxiv.org/abs/1309.5437).
Both coefficients default to zero in the scheme. The local signal speed
uses the arithmetic mean c̄ of the perpendicular fast bounds. Set
e = (x_i − x_j)/|x_i − x_j| with periodic wrapping, w = max(0, −v_ij·e),
ρ̄ = (rho_i + rho_j)/2 and R = −m_j G_ij·e/ρ̄. For each noncoincident pair,

- A = αV R (c̄ + 2w) w contributes A e to acceleration and A w/2 to Du/Dt.
  Viscosity acts only on approaching radial motion.
- K = αB R c̄/ρ̄ contributes K (B_j − B_i) to Dq/Dt and
  K |B_j − B_i|²/(2 mu) to Du/Dt, including separating pairs.
  This smooths all field components.

The mass-weighted pair sums return the lost kinetic and magnetic energy
to heat. This identity excludes tensile subtraction and cleaning damping.
For frozen density and signal speed, twice the larger of
sum_j αV R (c̄ + 4w) and sum_j rho_i K bounds the two damping rates.
The timestep uses the maximum over particles alongside the existing
wave and cleaning limits. Enabled terms need a current Verlet list.
The constant coefficients are experimental and specify no physical
diffusivity. To measure damping, repeat the Alfvén example with a common
`--dt-max 0.0015`, adding `--alpha-viscosity 1` or `--alpha-resistivity 1`
separately.

### Brio–Wu shock tube

The [sampler](../src/warpSPH/sample/brioWuSPMHD.py) uses the left/right
states (rho, P, By) = (1, 1, 1) and (0.125, 0.1, −1) with Bx = 0.75,
gamma = 2, mu = 1 and zero initial velocity. The jump is at x = 0.
A second transition at the periodic seam ±1 keeps the measured interval
[−0.5, 0.5] clear of that wave fan at t = 0.1. Check both outer plateaus.
Unlike the equal-mass variable-resolution setup in [Price & Monaghan II,
§6.2](https://arxiv.org/abs/astro-ph/0310790), this test uses 2 nx equally
spaced particles of unequal mass and common h. Set u and q using the actual
density sum to preserve the specified P and B near both jumps.

```sh
python examples/spmhd/brio_wu.py --nx 128 --dt-max 0.00025 --export-root reports/tube
```

The example selects xi = 1, sigma = 0.2 and both coefficients = 1 for a
stress test. Use `--no-cleaning` to remove the cleaning subsystem.
Set both coefficients to zero for the comparison without pair dissipation,
then enable viscosity alone, then both. The script saves the sorted final
profile in `profile.npz`. It measures the minimum signed spacing in original
particle order throughout the trajectory, before sorting.

For a numerical comparator, build [Athena++ at 5756e631](https://github.com/PrincetonUniversity/athena/tree/5756e631ad52016aa6b8a27995c7cd955963a145)
with `python configure.py -b --prob=shock_tube --flux=hlld` and `make`.
Use the stock [Brio–Wu input](https://github.com/PrincetonUniversity/athena/blob/5756e631ad52016aa6b8a27995c7cd955963a145/inputs/mhd/athinput.bw)
with `mesh/nx1=4096 output1/data_format=%24.16e`. Supply the single-block
primitive table at t = 0.1. Alternatively pass a uniform cell-centered NPZ
with scalar `time` and vectors `x, rho, vx, vy, p, Bx, By`. The comparison
interpolates the particle solution to the reference grid. These commands
reproduce the **known particle-order failure** despite small mean errors.

```sh
ref=/path/to/Brio-Wu.block0.out1.00040.tab
python examples/spmhd/brio_wu.py --nx 128 --dt-max 0.00025 --reference "$ref" --export-root reports/bw128
python examples/spmhd/brio_wu.py --nx 256 --dt-max 0.000125 --reference "$ref" --export-root reports/bw256
python examples/spmhd/brio_wu.py --nx 128 --dt-max 0.000125 --reference "$ref" --export-root reports/bw128half
python examples/spmhd/validate_brio_wu.py reports/bw128 reports/bw256 --half-dt reports/bw128half
```

These are periodic experimental controls. Adaptive h, magnetic boundaries,
restart, physical resistivity and external sources remain open. Neither the
shock tube nor the oblique slow wave qualifies the solver for production.

## Existing core and integration constraints

The local audit found hydro MFM/MFV infrastructure for moving geometry,
reconstruction, pair fluxes, conserved staging, source work and restart. These are useful
foundations, but do not automatically provide MHD support for any scheme.

In particular, [MeshlessSystem.conserved_velocity](../src/warpSPH/systems/meshless.py),
[temporal callbacks](../src/warpSPH/modules/meshless/temporal.py), sources and
primitive readers interpret Q[:,1:-1] as momentum and Q[:,-1] as total energy.
Appending magnetic columns would corrupt those interpretations. Before integration,
choose explicit field ownership/layout and replace such positional assumptions
with named accessors. The offline oracle arrays do not establish the production
checkpoint or conserved-vector ABI.

Separate spatial dimension from vector components: planar MHD controls should
retain all three velocity and magnetic components (2.5D), with no z derivative.
The current hydro vector types follow spatial dimension, so this needs a kernel,
reconstruction, source, boundary and output audit. Two-component magnetic fields
alone cannot represent the circularly polarized wave supplied here. A 2D test
also does not establish a 3D turbulent dynamo or saturation result.

The meshless branch starts with MFM/MFV. Other SPH schemes need their
own consistent induction, magnetic stress, energy/entropy updates and stability
analysis; their working thermal/source adapters are not magnetic adapters.

## Reference units and quantities

The oracles take explicit magnetic permeability mu. In physical units use mu_0;
in a declared normalized system mu=1 is valid. Keep that choice in every input
manifest/checkpoint. E_B=|B|²/(2 mu), v_A=|B|/sqrt(mu rho), and
E_total=rho u+rho |v|²/2+E_B. Thermal pressure remains (gamma-1)rho u; recover u
by subtracting both kinetic and magnetic energy from total energy. A cooling
adapter must use that thermal u, not magnetic-plus-thermal specific energy.
These conventions agree with the [PHARE dimensional MHD equations](https://phare.readthedocs.io/en/latest/theory/mhd.html).

Magnetic diffusivity eta_m has units L²/time. Electrical resistivity has different
units and equals mu eta_m for constant scalar properties; Joule heat per volume
is eta_m |curl B|²/mu. For controlled dissipative cases declare nu and eta_m:
Rm=U L/eta_m and Pm=nu/eta_m, with explicit U,L conventions. Ideal MHD with
numerical dissipation does not prescribe physical Rm or Pm. Thermal diffusivity
conventions are in the [thermal scaffolding](thermal_transport_scaffolding.md).

## Implemented independent references

| Reference | What it measures now | Later solver control |
|---|---|---|
| Magnetic energy and exact finite field increment | E_B and delta E_B=(B+delta B/2) dot delta B/mu | Energy recovery and external magnetic injection at fixed volume |
| Directional slow/Alfvén/fast wave speeds | Hydro, parallel, perpendicular and rotational limits | Characteristic speeds and MHD timestep inputs |
| Circularly polarized Alfvén wave | Exact finite-amplitude ideal solution, including bulk drift and both directions | Phase/amplitude error, dissipation, boosted and oblique propagation |
| Periodic vector-potential mode | Divergence-free field/source shape, zero mean and prescribed advection | Induction-only advection and magnetic-driving source tests |
| Resistive force-free circular mode | Exponential decay and uniform Joule heating with constant total energy | Explicit resistivity, heating and diffusion timestep controls |
| Divergence summary | Dimensional RMS, declared-scale RMS/max and signed integral | Named discrete divergence diagnostics; signed cancellation cannot hide local errors |

The Alfvén reference is cross-checked against the setup in
[Athena++ cpaw.cpp](https://github.com/PrincetonUniversity/athena/blob/main/src/pgen/cpaw.cpp).
The resistive oracle is a Cartesian helical specialization of the force-free
logic documented by [PLUTO's linear force-free test](https://plutocode.ph.unito.it/Doxygen/Test_Problems/_m_h_d_2_resistive___m_h_d_2_linear___force___free_2init_8c.html):
B=(0,a cos(kx),a sin(kx)), curl B=-k B, a=A exp(-eta_m k²t).
Here |B| and Joule heating are spatially uniform, so uniform thermal pressure
rises without a Lorentz force or pressure gradient. This particular adiabatic
periodic solution avoids the spatially varying heating caveat of more general
force-free profiles. It is an analytic reference, not a PLUTO run comparison.

The vector-potential mode uses A_z=A sin(kx x) sin(ky y), B=curl A. Prescribed
advection solves the induction subproblem, but a generic such field is not a
mechanical equilibrium. Freeze mechanics for that operator control, or define
a suitable coupled test. Using its shape as a time-dependent source is a local
reference construction, not a selected magnetic turbulence driving prescription. Analytic solenoidality
does not guarantee zero divergence under a later particle/flux discretization.

## Contracts for the remaining components

| Component | Concrete implementation/qualification contract |
|---|---|
| State and geometry | Choose authoritative magnetic representation; derive B at every fresh geometry/stage. Test changing volume and MFV mass exchange, not just fixed-volume conversion. |
| Reconstruction and flux | Reconstruct all components; select a contact-resolving MHD Riemann method compatible with MFM face motion. Test uniform states, rotations, pair antisymmetry and hydro recovery. |
| Divergence control | Choose the cleaning/constraint method with its own evolved variables, dimensions and energy accounting. Qualify transport and damping of seeded divergence, with the actual force/flux divergence estimator identified. |
| Time integration | Stage magnetic and any cleaning fields with native fresh evaluations. Include fast waves, cleaning speed and explicit resistive stability bounds; preserve replay/rejection semantics. |
| Magnetic sources | Separate induction source, mechanical force work, imposed-field changes, cleaning exchange and resistive heating. Record supplied energy using the accepted temporal quadrature. |
| Restart and output | Save magnetic/cleaning authoritative fields, mu/normalization, representation/version, all source state and counters. Compare uninterrupted and checkpoint-resumed controls. Reject incompatible checkpoints explicitly. |
| Boundaries | Begin periodic. Then define normal/tangential B, tangential electric field, velocity and cleaning-state conditions consistently; record boundary Poynting flux. Thermal fixed-u bands do not supply these. |
| Diagnostics | Magnetic/kinetic/thermal energies, minimum thermal u/P, field flux/mean, named divergence measures, spectra and transfers. Log any energy/pressure corrections; positivity floors cannot masquerade as conservation. |
| Performance and HPC | Measure bytes/particle, neighbor storage, added stage/gradient/cleaning scratch and restart size; then eager/graph behavior. Existing hydro VRAM/timing does not establish MHD capacity on either local GPU or GH200. |

For the first MFM/MFV candidate, [Hopkins and Raives §§2.2–2.2.3](https://arxiv.org/html/1505.02783#S2.SS2)
evolve volume-integrated B and a cleaning scalar, use an MHD contact-resolving
solver, and replace acoustic signal speeds by fast magnetosonic speeds. Their
MFM discussion warns against imposing zero mass flux with a simpler approximate
solver that omits the contact. Their divergence terms are tied to the discrete
flux divergence; a generic gradient diagnostic is not interchangeable. This is
a formulation to evaluate, not an adopted local algorithm. The local Spheral
src search found no matching MHD/Alfvén/Dedner implementation for comparison.

## Magnetic driving and magnetoconvection

First extend periodic mechanically forced turbulence to an initial seed/mean B.
That establishes an MHD-driven flow without simultaneously inventing a magnetic
energy source. A later externally driven induction source should be solenoidal
by construction and have an explicit physical mechanism, correlation time,
normalization, mean-flux policy and power budget. The exact finite-increment
energy reference includes a quadratic term: B dot delta B alone misses energy
injected into initially zero field. It is a fixed-volume source identity; volume
change and coupled force/flux work require additional accounting. Do not label
an arbitrary acceleration as magnetic driving. MRI, shearing boxes and boundary
current injection each need separate equations and boundary controls.

Magnetoconvection joins two prerequisites: qualified thermal convection and
qualified MHD. Specify field orientation, gravity/stratification, nu, conductivity,
heat capacities, eta_m and magnetic/velocity/thermal boundary conditions. Choose
dimensionless definitions for that compressible setup before assigning control
numbers or onset targets. An imposed-field Chandrasekhar number needs declared
reference density, length and transport conventions; it is not automatically
an onset law for a stratified compressible layer.

Define perfectly conducting, imposed vertical-field and insulating/exterior
magnetic boundaries as distinct problems. A conducting wall constrains the
wall-frame tangential electric field; its normal field/flux depends on the
physical setup and initial flux, rather than a universal reflection rule.
An insulating exterior can require a matched potential field. Athena++ likewise
[warns that its reflecting magnetic boundary assumes zero normal face field](https://github.com/PrincetonUniversity/athena/wiki/Boundary-Conditions).
No universal magnetic wall adapter is added here.

Next coupled controls: zero-field recovery of thermal convection; uniform imposed
field on a stable conductive layer; field-orientation and magnetic suppression/
modification of convection; separate face heat and Poynting fluxes and the full
energy budget. Low magnetic Reynolds cases and fully evolving induction must be
named separately if both are supported. Chaotic magnetoconvection comes later.

## Independent reference checks

[tests/test_mhdReference.py](../tests/test_mhdReference.py): 26 CPU checks pass.
The final combined MHD/thermal reference suite passes all 48 checks in 0.16 s
pytest execution (runtime startup excluded). Independent continuum flux
assembly and finite differences test the full ideal-MHD wave residual. Other
checks cover force-free balance, resistive diffusion, Joule heating, exact finite
magnetic energy changes, wave-speed limits/rotation, periodic advection, mean-flux/source-energy balance, local
versus signed divergence and invalid inputs. No GPU, simulation steps or video.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
WARP_CACHE_PATH=/tmp/warpsph-warp-cache \
/home/lu26029/miniconda3/envs/warp/bin/python -m pytest -o addopts= -q \
    tests/test_mhdReference.py
```

The references alone qualify no solver. See the [SPMHD plan](../SPMHD_PLAN.md)
for the measured scope of the particle controls. The separate meshless effort
still requires magnetic state, geometry, energy and zero-field recovery before
waves, divergence controls and shocks.
