# Magnetic benchmarks and implementation contracts

The [SPMHD investigation](../SPMHD_PLAN.md) records the particle
formulation and its validation gates. The [driven turbulence plan](../DRIVEN_TURBULENCE_PLAN.md)
owns magnetic extensions to meshless fluxes and forcing. Both can use the
[independent continuum references](../scripts/_mhdReference.py).

## Running a magnetic case

The normal runner supports `SPMHD` for the named NDSPMHD v2.1 and Phantom
v1.0 benchmarks. Use the Warp backend on a CUDA device with graph conditionals
(CUDA 12.4+). The CLI defaults to FP64 for magnetic cases. For Python, call
`warpSPHBootstrap.bootstrap(precision='float64')` before importing warpSPH.
A preset supplies the particle spacing, geometry, kernel, release switches,
Courant factor and output times together. Use `--help` on each case to list
the available presets.

```bash
warpsph-run spmhdOrszagTang --preset ot32 --plot --video --no-show --progress \
    --exportRoot reports/spmhd/normal --velocityAlarmPlotInterval 1 --stallProgress 1e-3
warpsph-run spmhdShockTube --preset mshk1 --plot --video --no-show --progress \
    --exportRoot reports/spmhd/normal --velocityAlarmPlotInterval 1 --stallProgress 1e-3
warpsph-run spmhdPhantomWave --preset fast22 --plot --video --no-show --progress \
    --exportRoot reports/spmhd/normal --velocityAlarmPlotInterval 1 --stallProgress 1e-3
```

| Case | Example preset | Physical problem |
|---|---|---|
| `spmhdShockTube` | `mshk1`, `mshk3`, `mshk7` | Brio–Wu, Ryu–Jones and Tóth |
| `spmhdBrioWu2d` | `mshk1-2d` | Planar shock with fixed strips |
| `spmhdAlfven` | `wave16`, `munstable` | Oblique Alfvén waves |
| `spmhdOrszagTang` | `ot32` | Periodic vortex |
| `spmhdRotor` | `mrotor` | Magnetic braking |
| `spmhdBlast` | `blast32` | Magnetized blast |
| `spmhdCurrentLoop` | `jadvect` | Field advection |
| `spmhdCurrentSheet` | `sheet32` | Double current sheet |
| `spmhdLayer` | `kh32` | Kelvin–Helmholtz instability |
| `spmhdContact` | `contact32` | Pressure-balanced contact |
| `spmhdEquilibrium` | `eq1-ordered-f6` | Tensile stability |
| `spmhdOhmic` | `ohmic16-high` | Ohmic diffusion |
| `spmhdPhantomWave` | `fast22`, `slow22`, `alfven16` | Three-dimensional periodic waves |
| `spmhdSeed` | `seed16` | Longitudinal divergence and cleaning |

The [case declarations](../src/warpSPH/cases/magnetic/spmhd.py) also
support `run(importCase('spmhdOrszagTang'), params={'preset': 'ot32'}, ...)`
with `importCase` from `warpSPH.cases` and `run` from `warpSPH.runner`.
A versioned run document selects the same preset as its `variant`.
Use `--nSteps` for a short prefix. The first NDSPMHD iteration has zero
elapsed time. Phantom advances immediately. The release clock determines
the frame schedule and the runner includes a final frame at an early stop.
The default magnetic movie runs at eight frames per second. Use
`--videoFps` to change playback speed and `--videoGif` to request a GIF.

The panels show density, physical B components, retained force divergence
and the native cleaning scalar. The [checkout viewer adapter](../scripts/_runWatch.py)
publishes `magneticField`, `divB`, `cleaning` and pressure on requested snapshots.
Use `--store --storeMode trajectory` to keep graph replay while exporting
the native `field` and `cleaning` arrays. For `imhd=1` multiply `field`
by density to get B. Velocity and B always have three components.
Full stage exports use eager stepping. They retain the incoming derivative
and evaluated endpoint, omitting the transient neighbor workspace.
The runner reads the release clock and safety reductions together once
per accepted step. When plotting, the render thread transfers the display
columns together before VisPy filters particles for each panel. Restart, reordered particles and
a different integrator are outside the supported release path.

For timing, distinguish the first accepted step from steady integration.
With video enabled, the runner waits for the VisPy scene and its first
frame before entering the step loop. Each run creates a new canvas. The
[1D renderer](../src/warpSPH/cases/common/profileVispy.py) groups labels by
style so ticks can share glyphs. The 2D and 3D scenes use the particle
renderer in warpSPHPlotting. The runner's CUDA integration events omit
plot setup, viewer registration, graph capture and video encoding. Those
costs are included in whole-run elapsed time measured around the viewer
adapter. For NDSPMHD the first accepted step is the zero-time bootstrap.

To compare with a release, [run_cuda.py](../examples/spmhd/run_cuda.py)
attaches a full-history recorder and the native viewer to these same
cases. It writes the numeric histories and a copy of the runner movie
beside the normal export directory. The recorder uses bounded batches
on the device and retains one host row per step. Ordinary cases omit
this recorder. The specialized one-step replay tools are diagnostics
for restoring independent reference states.

## Support and reference limits

The supported entry point is a registered case with a preset from its own
family. Start from the prescribed particle order and use the release
leapfrog and adaptive clock. Eager and graph execution share the stage
equations. The optional plotting-library startup optimization is independent
of the solver. CPU and native-backend evolution, restart, particle reordering
and arbitrary 3D initial conditions are outside this scope.

The [verification record](../SPMHD_PLAN.md#cuda-benchmark-integration-27-december-2026)
distinguishes short graph and eager checks for all presets from full FP64
trajectory comparisons. In the 35-run comparison, `eq1-ordered-f6`, `jadvect`
and `ohmic16-off` missed the raw force timestep tolerance. That bound never
selected an interval in these runs. The planar Brio–Wu preset `mshk1-2d`
also missed state and rate tolerances. Use it as a diagnostic case.
Changing the Courant factor or cleaning controls changes the reference
problem unless the comparison uses the same settings.

### Running the regression tests

From the repository root, use the normal test suite for the operator, clock,
graph and runner contracts. Run each precision in a fresh process.

```bash
python -m pytest -q tests/test_spmhd_*.py
warpSPHCore_PRECISION=float64 python -m pytest -q tests/test_spmhd_*.py
```

The [external comparison tools](../examples/spmhd/) and their validation
tests remain separate. They cover reference input preparation, output
readers and physical diagnostics. Run their tests explicitly with
`warpSPHCore_PRECISION=float64 python -m pytest -q examples/spmhd`.

## Warp CUDA particle solver

The [registered magnetic scheme](../src/warpSPH/schemes/magnetic/spmhd.py)
assembles the numerical operators for all three dimensions. Warp kernels
specialize on the Core scalar type. Release comparisons require FP64.

- [Configuration](../src/warpSPH/configurations/spmhd.py) contains
  physical and numerical controls. [Presets](../src/warpSPH/configurations/spmhdPresets.py)
  choose the benchmark constants and domain.
- [Sampling](../src/warpSPH/sample/spmhd.py) fills primitive data on
  CUDA. [State, update and system](../src/warpSPH/systems/spmhd.py) use
  the base particle classes and tagged fields. Positions have D
  components. Velocity and magnetic field always have three.
- [Neighbors](../src/warpSPH/modules/spmhd/neighbors.py) uses the Core
  resident compact hash, Core cell queries and minimum-image geometry.
  Fixed-capacity directed rows contain the union of supports. A short
  terminal cell can require an extra cell across a periodic seam.
  Reflected indices encode a physical parent and an image side. They
  must go through the scheme's pair geometry before indexing the state.
- [Initialization](../src/warpSPH/initializers/spmhd.py) allocates the
  system, solves the primitive density, converts B when the deck evolves
  B/ρ and evaluates startup derivatives. Both density status words
  survive the second solve.
- The [stage equations](../src/warpSPH/schemes/magnetic/spmhd.py)
  call [solveStageSupport](../src/warpSPH/modules/adaptiveSupport/stage.py)
  and return the update, adjacency and stage state. The stage callback
  never advances time or overwrites the retained input derivative.
- [Density moments](../src/warpSPH/modules/density/moments.py) share
  their reduction with the [PESPH pressure
  sums](../src/warpSPH/modules/pesph/_warp_operators.py). Core spline
  values and radial derivatives fill the release's table at startup.
  The [deck-specific pair](../src/warpSPH/modules/spmhd/density.py)
  interpolates in squared radius, handles virtual images and accumulates
  continuity with the release's velocity convention. The ordinary
  analytic density gather assumes direct particle indices and cannot
  interpret a reflected slot.
- The [resident Monaghan solve](../src/warpSPH/modules/adaptiveSupport/residentMonaghan.py)
  uses the density residual m/(h/η)^D − ρ and shares the smoothing-length
  Jacobian with the existing Ω operator. The eager Monaghan iteration
  uses h − h(ρ), different clipping and a host convergence decision.
  The resident path keeps the accepted h and density from the same
  sweep, uses a device while loop and exposes convergence and capacity
  failures to the device stop condition. The release controls the
  ±20% bound, isolated-row fallback and partial-row ψ reset.
- [Pair laws](../src/warpSPH/modules/spmhd/pair_rates.py) supply the
  [rate gather](../src/warpSPH/modules/spmhd/rates.py). They share
  ideal-gas pressure and sound speed, per-side pressure weighting and
  the raw pair velocity with the hydro operators. The magnetic stress,
  induction, cleaning and release dissipation coefficients belong here.
- The [registered step](../src/warpSPH/schemes/magnetic/spmhd.py) invokes the
  synchronized `leapFrog` driver from `warpSPHIntegrators`. Shared
  position and tagged component updates perform the drift and
  trapezoidal correction. The system's `preprocess` hook predicts
  velocity and evolved quantities before the endpoint evaluation.
  Its `finalize` hook keeps the summed density and applies the deck's h
  choice and [boundary rules](../src/warpSPH/modules/spmhd/boundaries.py).
  The [timestep module](../src/warpSPH/modules/timestep/spmhd.py) consumes
  the accepted time and determines the next CFL and output limits.
- For the full synchronized step the driver passes `borrowStageFields`.
  Shared tagged arithmetic rebinds the advanced tensors. The stage can
  therefore borrow immutable input fields until it needs writable
  storage. Support, density and Ω have private stage buffers. Fixed
  strips also need a private mass array and boundary values. The shared
  finalize hook transfers the three copied fields. Acceptance publishes
  changes into the persistent graph inputs. Ordinary stage construction
  still isolates all arrays for direct right-hand-side calls.
- The registry warns about supplying `priorStep` to synchronized
  leapfrog. Its generic order analysis assumes an endpoint force
  evaluated with the old velocity. These decks predict velocity before
  that evaluation and retain the resulting rates as NDSPMHD does.
  No temporal order is inferred from agreement with the executable.
- [Resident graph capture](../src/warpSPH/utils/cudaGraph.py) uses
  Torch's graph pool for integrator temporaries and registers the
  capture with Warp for device conditionals. A stopped trajectory skips
  queued steps. The usual speculative Verlet replay requires a host
  decision on whether to retry. Here the grid is rebuilt on device and
  status failures stop advancement. The [verification
  exporter](../examples/spmhd/cuda_history.py) reads a bounded block of
  snapshots outside the solver. Full adaptive trajectories are forward-only.
- The SPMHD neighbor, density and particle-rate modules share a CUDA
  launch size of 64 threads per block. Each thread visits one particle’s
  neighbors in the same order. The shared grid builder, tiled reductions
  and integration driver keep their own launch policies.

Use the monitored CLI below to run whole trajectories. The [matrix
driver](../examples/spmhd/matrix_cuda.py) can also score multiple
cases with previously captured original references. It exits nonzero
after reporting every failed release comparison.

## Matching Phantom v1.0 on periodic 3D waves

The 3D prescription targets [Phantom v1.0-20180313](https://github.com/danieljprice/phantom/tree/v1.0-20180313)
at c0631f3, built with `SETUP=alfven`, global timesteps, M6 and GNU
Fortran double precision. The [example inputs](https://github.com/danieljprice/phantom-examples/tree/586e55d4acb6810d4cd2e9c01d6881cd35b0f70c/mhd)
predate that executable. Their error tables do not identify the exact
producer. The independent comparison target is the pinned executable.
Use the paper and analytic solution for the physical accuracy assessment.

| Cases | Lattice | Periods | Density tolerance | Maximum viscosity, conductivity, resistivity |
| --- | --- | ---: | ---: | --- |
| `fast16` | 16 × 10 × 9 | 1 | 1e−8 | 1, 1, 1 |
| `fast22` | 22 × 12 × 12 | 1 | 1e−8 | 0, 0, 0 |
| `fast32` | 32 × 18 × 18 | 1 | 1e−4 | 1, 1, 1 |
| `slow16`, `slow22`, `slow32` | As above | 1 | 1e−4 | 1, 1, 1 |
| `alfven16`, `alfven22`, `alfven32` | As above | 5 | 1e−4 | 1, 1, 1 |

The [sampler](../src/warpSPH/sample/spmhd_phantom.py) constructs the
close-packed lattice in a periodic 3 × 1.5 × 1.5 box. It uses the release
stretch quadrature for the magnetosonic waves. Their density perturbation
is 1e−4, their phase speeds are 2 and 0.5, and the background field is
(1, 1.5, 0). The archived nonlinear Alfvén case lacks its setup. Reconstruct
the oblique orientation in [Price et al. (2018), §5.6.1](https://arxiv.org/abs/1702.03930)
using e₁ = (1, 2, 2)/3, e₂ = (−2, 1, 0)/√5 and e₃ = e₁ × e₂.
Velocity and the magnetic perturbation both equal
0.1 [sin(φ) e₂ + cos(φ) e₃] at unit density with pressure 0.1.
The analytic phase is 2π (x·e₁ + 1.5 + t). Equal signs imply propagation
toward −e₁. The [wave diagnostics](../examples/spmhd/phantom_alfven.py)
use subperiod samples to check the sign and distinguish amplitude from
phase drift. Score the rotated B₂ at one period for the archive and at
five for Figure 26. The Figure 27 caption names a velocity component.
Retain magnetic and velocity scores separately.

### Three-dimensional stage and timestep

Follow the density constraint and grad-h correction in equations 9–13,
the shock switch in equations 46–54, the predictor and corrector in
equations 65–71 and the magnetic operators in §2.10 of Price et al.
The [pinned density loop](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/dens.F90)
evaluates the sum at the last Newton iterate, then stores h = (m/ρ)^(1/3).
Core's quintic polynomial uses r/support. The 3D kernel rescales to
r/h and uses the release's π constant and 1/(120π) normalization.
A single Core grid per stage suffices. The bounded version gathers an
ordered superset once using the configured maximum support. Density,
the viscosity gradient and the pair force each check their own current
support. Capacity or support violations set device status and stop replay.
The exact-row variant is available through `build(config, boundedCandidates=False)`.

The switch uses the final sampled h for the corrected velocity and
acceleration gradients and its h² factor. The projected h is retained
for the force and the next prediction. The unbounded collector covers
both radii at this stage. The pinned fast16 and fast22 h tolerances
are below FP32 machine epsilon and fail to converge on this device.
The matched driver requires FP64 and never raises a deck tolerance.

The [pair laws](../src/warpSPH/modules/spmhd/pair_rates.py) implement the
per-side fast-wave viscosity with quadratic β = 2, pressure-jump
conductivity, resistivity with transverse relative speed, and the
plasma-β-dependent tensile correction. The evolved variables are B/ρ
and ψ/cₕ. Cleaning uses the difference divergence and its conjugate
gradient. The [force](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/force.F90)
also forms the symmetric divergence for tensile subtraction. Both are
recorded directly. The density pass reports an additional estimate with
intermediate neighbor h values. Its mixed cell order is absent from the
Warp solver. The validator preserves this discrepancy separately.

Startup evaluates derivatives twice before raising the viscosity coefficient
to the local target. The [viscosity predictor](../src/warpSPH/modules/spmhd/viscosity.py)
uses immediate growth and implicit decay with the predicted sound speed.
The [shared leapfrog](../src/warpSPH/schemes/magnetic/spmhd.py) starts with a positive
interval here. The [position adapter](../src/warpSPH/systems/spmhd.py)
uses the release's [half velocity kick](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/step_leapfrog.F90#L167-L191)
before the [position drift](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/step_leapfrog.F90#L484-L492).
The shared position update adds Δt (v + ½ Δt a) to x. NDSPMHD instead
adds Δt v and then ½ Δt² a separately. These expressions are algebraically
equivalent. Their different rounding can change which FP32 reciprocal
support correction the next density solve saves. The prior derivative
in the stage file retains the original velocity.

The release stores reciprocal Ω, div v and the switch
coefficients in FP32 even in its double build. The velocity criterion in
[step_leapfrog.F90](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/step_leapfrog.F90)
divides the maximum squared velocity correction by the RMS speed.
The device clock applies its error limit and clips to the release output
schedule. A correction requiring another force iteration stops the
restricted wave path. These decks use a single correction.

### Reproduce the comparisons

From this checkout, use the repository environment with the local
`src` and `examples/spmhd` first on the Python path. Use the archive
whose SHA256 is `f5b027a271a55f89e7b27165082d7f02c0f0c09d7213b042933e4fb36be1ece9`.
Set `STOCK`, `TRACE` and `SETUP` to three fresh source trees unpacked from
the pinned release. Its tarball SHA256 is
`0a465ddb0fb68a775e6344a993d946c87fd27f8dbd51b554d5c68e864f47239a`.
The nonlinear setup branch leaves vwave undefined when printing and
generating the output schedule. In the setup-only tree assign
`vwave = Bzero(1)/sqrt(rhozero)` after setting Bzero to (1, 0, 0).
The runner restores the archived runtime schedule before evolution.
The traced copy adds read-only stream output. The stock and traced
binaries must agree on all public payloads excluding the identification
record with its timestamp.

```sh
export PYTHONPATH="$PWD/src:$PWD/examples/spmhd:$PYTHONPATH"
export warpSPHCore_PRECISION=float64 OMP_NUM_THREADS=1
make -C "$STOCK" SYSTEM=gfortran SETUP=alfven
make -C "$STOCK" SYSTEM=gfortran SETUP=alfven setup
make -C "$SETUP" SYSTEM=gfortran SETUP=alfven setup
python examples/spmhd/phantom_trace.py "$TRACE"
make -C "$TRACE" SYSTEM=gfortran SETUP=alfven
root=reports/spmhd/new-wave-comparison
cases="fast16 slow16 fast22 slow22 fast32 slow32 alfven16 alfven22 alfven32"
python -u examples/spmhd/run_phantom_reference.py --archive "$ARCHIVE" \
    --phantom-source "$STOCK" --instrumented "$TRACE/bin/phantom" \
    --alfven-setup "$SETUP/bin/phantomsetup" --exportRoot "$root/ref" --evolve --case $cases
failed=0
for case in $cases; do
    python -u examples/spmhd/run_cuda.py --case "$case" --exportRoot "$root/$case" || exit 1
    python examples/spmhd/validate_phantom.py --case "$case" --cuda "$root/$case" \
        --reference "$root/ref/$case/instrumented" --stock "$root/ref/$case/stock" \
        --output "$root/$case/comparison.json" || failed=1
done
test "$failed" = 0
```

Use Xvfb when there is no display. The [validator](../examples/spmhd/validate_phantom.py)
exits nonzero for any failed gate and retains the JSON. It checks native
states and rates by particle label, minimum-image positions, accepted
times, output indices, positivity and endpoint errors. It compares the
cached field in a full dump to the predicted B/ρ times the new density.
The corrected B/ρ is assessed against the accepted stream. Intermediate
small dumps store positions and h at reduced precision. To isolate a
failed trajectory, use [one-step replay](../examples/spmhd/replay_phantom.py)
with the same `--case`, `--reference` and `--stock`, and a fresh `--exportRoot`.
Each transition starts from the corresponding external state, time,
retained rates and switch coefficients. Replay cannot qualify an
independent trajectory that missed a gate.

### Seeded magnetic divergence

The `seed16` and `seed32` cases isolate the cleaning pair on the uniform
periodic lattice used by the Alfvén examples. They use a **local initial
condition** and the unchanged Phantom v1.0 evolution executable. This is a
test of [Tricco, Price & Bate (2016), equations 14–21](https://arxiv.org/abs/1607.02394)
with a small longitudinal perturbation. It has no archived error table.

Start with ρ = 1, p = 0.6, γ = 5/3, v = (0, 0, 0.1) and φ = ψ/cₕ = 0.
The uniform transverse drift keeps the velocity correction criterion
well defined without advecting the wave in x. Set Bₓ = A sin(k(x+1.5))
with A = 10⁻⁴, k = 2π/3 and By = Bz = 0. Disable artificial viscosity,
conductivity and resistivity, including the quadratic viscosity term.
Use the release M6 kernel, hfact = 1, tolh = 10⁻⁴ and overcleanfac = 1.
The nominal density fixes the particle mass. The setup stores h = Δx
in FP32 and the first density solve determines the initial evolved ρ.

| Mode | Warp control | Phantom psidecayfac | Action |
| --- | --- | --- | --- |
| off | Omit `--cleanSigma` | 0 | Leave φ at zero, omit the cleaning clock |
| wave | `--cleanSigma 0` | 10⁻³⁰ | Keep the hyperbolic pair active |
| damped | `--cleanSigma 1` | 1 | Propagate and dissipate |

The [pinned force loop](https://github.com/danieljprice/phantom/blob/v1.0-20180313/src/main/force.F90#L2308-L2322)
requires a positive psidecayfac to compute both the scalar rate and the
cleaning timestep. The wave-only reference uses a positive value whose
decay exponent is below 4 × 10⁻²⁹ over this interval. Warp uses exactly
zero damping in that case. With cleaning active, apply the release bound
0.5 C_cour h/(cₕ+ε). The trace records the difference divergence outside
the switch, including when φ is disabled. The stored force limits also
include two inactive markers. Phantom assigns 10²⁹ after scaling and
Warp assigns 10⁶ before multiplying by C_force. The comparison preserves
both raw limits and reports the inactive flags and finite pairs separately.

For this weak field cₕ ≈ 1. Linearizing about the uniform background gives
Bₓ = b(t) sin(k(x+1.5)) and φ = f(t) cos(k(x+1.5)), with
b′ = k f and f′ = −k b − (σ/h) f. At zero damping the amplitudes are
A cos(kt) and −A sin(kt). The [mode diagnostics](../examples/spmhd/seed_metrics.py)
use the initial volume-weighted h for each analytic solution and fit the
signed coefficients from every accepted state. The two damped decks
are overdamped. Their slow decay rate approaches k²h/σ as h decreases.
A fixed dimensionless σ therefore changes the physical decay rate when
resolution changes.

For the undamped case, freeze the initial positions, volume weights and
cleaning speed. Let L = cₕD where D is the difference divergence. The
conjugate pair gives B″ = −L*L B. Estimate the phase speed of this mode
from ‖L B₀‖/(k √(2 E_B₀)), using the m/ρ inner product. This Rayleigh
estimate is exact for a single eigenmode of the frozen operator. Compare
it to the speed from the unwrapped phase of (b, −f) at each timestep.
Particle deformation and other MHD terms are outside this estimate.

Normalize magnetic energy, scalar energy and integrated damping by the
initial magnetic energy. The accepted-state loss uses trapezoidal
quadrature of Σᵢ(mᵢ/ρᵢ) σ cₕᵢ φᵢ²/hᵢ. Include the change in kinetic
and thermal energy in the balance. The transfer estimate from the retained
force divergence combines predictor rates and accepted fields, so it is
reported separately. Near a field node, use RMS divergence normalized
by kA/√2 to avoid dividing by a nearly zero local field.

Use the same `STOCK`, `TRACE`, `ARCHIVE` and Python environment as above.
Rebuild the recorder from a fresh tree using the current
`phantom_trace.py` so it also records the disabled case. Set `SEED` to a
fourth fresh copy of the release. The [setup patch](../examples/spmhd/patch_phantom_seed.py)
checks the source hash and changes only the initial condition generator.
Run in Bash with a display or Xvfb. Each reference and CUDA trajectory
writes a video and a timed record. Use a fresh output root.

```sh
set -e
python examples/spmhd/patch_phantom_seed.py "$SEED"
make -C "$SEED" SYSTEM=gfortran SETUP=alfven setup
root=reports/spmhd/new-seed-comparison
for n in 16 32; do
    for c in 3 15; do
        for mode in off wave damped; do
            row="${n}_${mode}_${c}"
            python -u examples/spmhd/run_phantom_reference.py --evolve \
                --archive "$ARCHIVE" --phantom-source "$STOCK" \
                --instrumented "$TRACE/bin/phantom" --seed-setup "$SEED/bin/phantomsetup" \
                --case "seed$n" --seed-mode "$mode" --courant ".$c" \
                --exportRoot "$root/ref/$row"
        done
    done
done
python -u examples/spmhd/seed_matrix.py --references "$root/ref" --exportRoot "$root/warp"
```

The [matrix driver](../examples/spmhd/seed_matrix.py) accepts `--nx 16`,
`--mode wave` and `--courant .15` to restrict the selection. Use
`--score-only` to check an existing CUDA export. Each row keeps the
original wave gates and requires peak absolute Bₓ and φ discrepancies
below 10⁻¹¹. Every stock and instrumented run must agree on all 21 full
public payloads. The analytic solution diagnoses numerical dispersion and
damping independently of these executable comparisons.

## Matching NDSPMHD v2.1 on Brio–Wu

This CUDA FP64 benchmark targets the May 2015 release and
`MHD/test1-1.5Dbriowu-shock/mshk1.in`. Its companion `.shk` file defines
the two far states. [Price (2012)](https://arxiv.org/abs/1012.1885)
describes the numerical method and the initial code release. The executable
and input files pin the later implementation choices. In particular, the
paper's Figure 14 uses a 2D quintic calculation. The example here uses one
spatial coordinate, planar velocity and magnetic fields, and the cubic spline.
The example follows the release input controls.

### Running the comparison

Use the repository environment with GNU Make, gfortran, VisPy and ffmpeg.
The reference reader expects little-endian gfortran records with four-byte
record markers and eight-byte real values. Use a fresh directory for each
case. Select the current checkout before importing warpSPH. Prefix GUI
commands with `xvfb-run -a` on a headless Linux machine.

```sh
export warpSPHCore_PRECISION=float64 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=reports/spmhd/nd21-local
mkdir -p "$out"
url=https://github.com/danieljprice/ndspmhd/releases/download/v2.1
for file in ndspmhd-v2.1.tar.gz ndspmhd-examples-v2.1.tar.gz
do
    curl -fL "$url/$file" -o "$out/$file"
done
variant=mshk1
ref="$out/$variant/ref"
port="$out/$variant/warp"
xvfb-run -a python -u examples/spmhd/nd21_reference.py \
    --case "$variant" --archives "$out" --exportRoot "$ref"
xvfb-run -a python -u examples/spmhd/run_cuda.py \
    --case "$variant" --exportRoot "$port"
python examples/spmhd/validate_nd21.py "$ref" "$port"
python examples/spmhd/nd21_plot.py "$ref" "$port" "$out/$variant/comparison.png"
```

The [reference driver](../examples/spmhd/nd21_reference.py) checks both
archive SHA-256 digests before extraction. It builds and runs the unmodified
Fortran target, then a separate copy with read-only tracing. All eleven
binary dumps must agree byte for byte, including ghost rows. The trace
records physical particles after initialization and each accepted step.
Its dt is the **next** step size. The first loop iteration has dt = 0.
The [warpSPH driver](../examples/spmhd/run_cuda.py) takes no reference
state or time schedule as input. Each trajectory produces a movie, dumps
and timing data. Allow about 0.5 GB for the nominal pair and about 3 GB
for a sweep.

Repeat with `coarse`, `fine` and `half-courant` to double the requested
spacing, halve it or halve the Courant factor separately. Both drivers
take the same case argument. The [validator](../examples/spmhd/validate_nd21.py)
checks those inputs, the physical rows in the dumps, the output step
numbers, every accepted state and retained rate, and the clock history.
It writes `comparison.json` in the candidate directory and returns nonzero
on a missed gate. Densities, gas pressure, both velocities, transverse
field and thermal energy are interpolated without alignment to 4096 cell
centres on [−0.45, 0.45]. Spatial errors are divided by the full reference
particle range of each field. Particle-index errors and absolute maxima
are also recorded. The [static comparison plot](../examples/spmhd/nd21_plot.py)
requires Matplotlib. Both the validator and the plot accept the optional
argument `--athena reference.npz` for an independent grid comparison.
Include scalar `gamma=2` and `mu=1` alongside the primitive arrays and time.

### Release choices and code ownership

* The [sampler](../src/warpSPH/sample/spmhd.py) matches `setup_shockND.f90`.
  The nominal separation 0.000705 sets extended faces at ±0.50423.
  Filling the two halves yields 715 and 89 particles. Each mass equals
  the fitted left spacing. Initial u and By jump sharply. Density summation
  changes the pressure near the interface while preserving the assigned u.
* The [density operator](../src/warpSPH/modules/spmhd/density.py)
  uses Core's union of supports, reflected ghost rows and the release's
  4000 intervals in squared kernel radius. The independently tabulated
  radial derivative and decimal normalization matter for parity. The
  Newton iteration uses h = 1.2 m/ρ with tolerance 1e−4 and retains the
  h at which the converged sum was evaluated. `gradh` in a dump is 1/Ω.
* The [pair operator](../src/warpSPH/modules/spmhd/rates.py) matches
  `ratesND_mhd.f90`. It evolves thermal energy and B directly. The global
  stress subtraction is the larger of 0.75 and the maximum of B²/2 − P.
  Its kinetic work has no paired thermal source. Viscosity acts on approach
  with a floor of 0.1. Conductivity and resistivity use coefficients 1 and
  0.5 in either direction. The magnetic signal is mean fast speed plus
  absolute normal velocity jump. This differs from the example in
  [Price (2012), Eq. 138](https://arxiv.org/pdf/1012.1885#page=35).
* The [state](../src/warpSPH/systems/spmhd.py) distinguishes accepted
  values from retained predictor rates. The [leapfrog step](../src/warpSPH/schemes/magnetic/spmhd.py)
  predicts a full step, evaluates one fresh set of rates and corrects
  velocity, field, u, h and viscosity by the trapezoidal rule. Density
  stays at the predictor sum. The [clock](../src/warpSPH/modules/timestep/spmhd.py)
  uses the release force and Courant constraints and clips to each
  scheduled output. The AV limit is recorded separately.

For uncleaned 2D NDSPMHD runs, the [validator](../examples/spmhd/validate_nd21_2d.py)
reports the strict raw clock test alongside the effect on the proposed
interval. It excludes the zero-duration bootstrap and the unused final
proposal when counting decisions. `forceShortensStep` counts reductions
relative to the minimum of the Courant bound and time to the next dump.
`peakSelectedDtError` compares the reconstructed three-way minimum with
the actual interval. A large raw force-clock difference can occur when
the residual acceleration is close to zero, even with identical selected
intervals.


## Matching the Ryu–Jones and Tóth inflow tubes

Use the Brio–Wu installation and archive commands above. These are the
two supplied cubic-spline inflow decks in the same release. The states
come from the literal decimal entries of the `.shk` files. Their physical
counterparts are [Ryu & Jones, Figs. 2a and 1a](https://arxiv.org/pdf/astro-ph/9404074#page=24).
The name Tóth follows the example directory. This test is aligned in 1D.
It cannot demonstrate multidimensional divergence control.

| Case | End and dump spacing | γ | Nominal dx and Courant factor | Evolved field | Resistivity |
|---|---|---|---|---|---|
| `mshk3` | 0.2, 0.01 | 1.666667 | 0.001485, 0.3 | B | Switch, floor 0 |
| `mshk7` | 0.08, 0.005 | 1.66666667 | 0.005, 0.2 | B/ρ | Constant 0.75 |

In [the sampler](../src/warpSPH/sample/spmhd.py) the physical domain
extends past ±0.5 by the inflow travel distance and six nominal spacings.
Each buffer has three fixed particles at nominal resolution. Their
positions follow the closest interior row while their velocities remain
prescribed. [Density iteration](../src/warpSPH/modules/adaptiveSupport/residentMonaghan.py)
copies the parent density, h and Ω. For `ihvar=3` the Tóth corrector keeps
the iterated h. The [registered step](../src/warpSPH/schemes/magnetic/spmhd.py)
also copies boundary primitives and rates at scheduled writes. Changing
the dump interval can therefore change the integration.

The [pair law](../src/warpSPH/modules/spmhd/rates.py) uses all three
components. Write q = B/ρ and X = ρ dq/dt for the common induction sum,
including resistivity. The native rate is X/ρ for `imhd=1` and X + q dρ/dt
for `imhd=11`. Direct B uses the differentiable continuity rate where q
uses the newly summed density for field reconstruction. The discrete
updates need not give the same jump. The state stores the native variable
in `field`. Use `state.magneticField(config)`, `state.pressure(config)`
and `state.totalSpecificEnergy(config)` for physical quantities.

In Ryu–Jones the release drives αB toward its floor at 0.1 times the
fast-speed upper bound divided by h. Its source is
(2 − αB) max(|curl B|, 10 |div B|)/√ρ, using the mean corrected pair
gradient. The alternative `imagforce=5` keeps pressure and magnetic
pressure symmetric and replaces only the anisotropic stress including
its global offset. Its pair contribution per neighbour mass is
`(Bⱼ Bₓⱼ − Bᵢ Bₓᵢ) n (gᵢ + gⱼ)/(2ρᵢρⱼ)`, with normal n and corrected
radial gradients g. It vanishes for constant fields but retains the
same sign on pair reversal. Track transverse momentum and energy
independently. See [Price & Monaghan III, §4.2](https://academic.oup.com/mnras/article/364/2/384/1032730)
and the released `ratesND_mhd.f90` implementation.

### Reproducing the inflow comparison

The two drivers above also accept `mshk3` and `mshk7`. Append
`-coarse`, `-fine` or `-half-courant` for one resolution or timestep
control. A final `-morris` changes only `imagforce=2` to 5 in Ryu–Jones.
A final `-direct` changes only `imhd=1` to 11 in Tóth. For example,
compare `mshk7-fine` with `mshk7-fine-direct`. Both executables advance
their own clocks. All trajectory scores include physical and native
fields. Only direct evolution has the additional constant-Bₓ check.
For moving boundaries the net ideal impulse is t(Tₗ − Tᵣ) and the
work is t(Tₗ·vₗ − Tᵣ·vᵣ), where T = (P + B²/2)eₓ − Bₓ B in μ = 1
units. Use the residual after subtracting this work from ΔE.

For the complete matrix set `out` to a fresh directory with the two
release archives, as above, and set `athena` to the absolute path of the
[HLLD binary](https://github.com/PrincetonUniversity/athena/tree/5756e631ad52016aa6b8a27995c7cd955963a145)
built with `python configure.py -b --prob=shock_tube --flux=hlld` and
`make`. Allow 30 GB for two Fortran builds per setting, trajectories,
independent grid data and videos. Run the short fixtures serially.

```sh
set -eu
ex=examples/spmhd
splash=https://raw.githubusercontent.com/danieljprice/splash
old=7dcd4001a5e45149da3c91c399a56b91ccddfa9f
rev=af35ff1e5e520101f79c72253d5c4998b5665163
mkdir -p "$out/splash"
curl -fL "$splash/$old/src/exact_mhdshock.f90" -o "$out/table.f90"
for f in cubicsolve.f90 nonlinsolve.f90 exact_mhdshock.f90
do
    curl -fL "$splash/$rev/src/$f" -o "$out/splash/$f"
done
for tube in mshk3 mshk7
do
    base="$out/$tube"
    if [ "$tube" = mshk3 ]; then change=-morris; else change=-direct; fi
    for scale in '' -coarse -fine -half-courant
    do
        for suffix in '' "$change"
        do
            variant="$tube$scale$suffix"
            folder="$out/$variant"
            xvfb-run -a python -u "$ex/nd21_reference.py" \
                --case "$variant" --archives "$out" --exportRoot "$folder/ref"
            if [ "$variant" = "$tube" ]; then
                deck="$base/ref/release/$tube.shk"
                python "$ex/nd21_exact.py" --case "$tube" --deck "$deck" \
                    --source "$out/table.f90" --output "$base/splash.npz"
                python "$ex/nd21_riemann.py" --case "$tube" --deck "$deck" \
                    --sourceRoot "$out/splash" --output "$base/riemann.npz"
                xvfb-run -a python -u "$ex/nd21_athena.py" --case "$tube" \
                    --releaseRoot "$base/ref/release" --executable "$athena" --exportRoot "$base/athena"
            fi
            xvfb-run -a python -u "$ex/run_cuda.py" --case "$variant" --exportRoot "$folder/warp"
            python "$ex/validate_nd21.py" "$folder/ref" "$folder/warp" --athena "$base/athena/reference.npz"
            python "$ex/nd21_plot.py" "$folder/ref" "$folder/warp" "$folder/comparison.png" \
                --athena "$base/athena/reference.npz"
        done
    done
done
python "$ex/nd21_controls.py" "$out"
```

[The historical SPLASH table](../examples/spmhd/nd21_exact.py)
retains rounded coordinates and a discontinuity in place of a slow fan.
[The modern solver](../examples/spmhd/nd21_riemann.py) takes the actual
deck states, verifies its source hashes, then checks the entropy condition,
jump fluxes, integrated balances and the Tóth rarefaction. The residual
tolerance is 1e−9. [The control comparison](../examples/spmhd/nd21_controls.py)
writes `physical.json` and `controls.png`. It interpolates to 4096 fixed
interior points, extending the Ryu–Jones interval to ±0.49 to include
the seventh wave. The original ±0.45 checks remain in each
`comparison.json`. For Tóth the [fast-shock diagnostic](../examples/spmhd/nd21_jump.py)
averages downstream states at |x| from 0.18 to 0.30 and upstream states
from 0.43 to 0.49. It derives shock speed from the mass jump to measure
transverse induction and momentum balances. A separate linear fit to
the half-density contour in the last five dumps tests mass independently.


## Double current sheet

[Gardiner & Stone (2005), §5.5 and Eq. 82](https://arxiv.org/pdf/astro-ph/0501557#page=36)
place two reversals in a periodic square [0,2]². Take ρ = 1, P = 0.1
and μ = 1. Set By = −1 on 0.5 ≤ x ≤ 1.5 and +1 elsewhere, and
vx = 0.1 sin(πy). All other components vanish. The initial total
pressure is 0.6 and the upstream plasma β is 0.2. The paper uses
256² cells and reports the evolution to t = 4. This is an ideal MHD
test of numerical dissipation. There is no prescribed physical η.

The [release adapter](../examples/spmhd/nd21_sheet_setup.py) changes
the rotor setup routine and preserves its solver. Use the periodic
hexagonal fill, equal masses, the second startup pressure assignment,
γ = 1.66666667, cubic kernel, h factor 1.2, h tolerance 0.001, direct
summation density, variable h mode 2, force 6 and B/ρ. The viscosity
switch is 2 with floor 0.1, β viscosity is 2, and fixed artificial
conductivity and resistivity are both 1. Cleaning is off. The
[Warp sampler](../src/warpSPH/sample/spmhd_sheet.py) shares the uniform
lattice and allocation with the blast, then sets the field and velocity
on the device. These are the original paper's initial conditions with
NDSPMHD numerical settings. Neither the published finite-volume solver
nor NDSPMHD ships this particular combined deck.

| Particle case | Controlled change |
|---|---|
| `sheet32`, `sheet64`, `sheet128`, `sheet256` | N columns with spacing 2/N. Measure every 0.1 through t = 0.5. |
| `sheet64-half` | Halve Courant from 0.3 to 0.15. |
| `sheet64-noar` | Set the fixed artificial resistivity to zero. |
| `sheet32-long`, `sheet64-long`, `sheet128-long` | Output every 0.5 through t = 4 at the nominal settings. |
| `sheet64-long-noar`, `sheet128-long-noar` | Repeat the long 64- and 128-column controls without artificial resistivity. |
| `sheet64-long-noar-half` | Halve Courant for the long 64-column run without artificial resistivity. |

The [Athena++ initializer](../examples/spmhd/athena_sheet.cpp) assigns
the staggered fields and conserved state on the same domain. The
independent 128² and 256² grids use VL2, second-order reconstruction,
HLLD and constrained transport. The paper used a CTU scheme. Check
the actual initial primitives and lower faces, and measure divergence
from the CT flux difference with physical spacing 2/N. Retain actual
output times and interpolation brackets. The final output in each run
lands directly at its requested endpoint.

The [sheet diagnostics](../examples/spmhd/sheet_metrics.py) integrate
positive and negative parts of By over area divided by the box height.
Use particle area m/ρ, or cell area for the grid. Opposite polarity
on an initially tagged particle can also arise from rotation. Compare
the measured field with a kinematic control obtained by prescribing
the initial velocity for all time. It advects x by 0.1 t sin(πy)
and induces Bx = 0.1 π t cos(πy) By. The actual MHD velocity evolves.

Deposit both fields on a common periodic 32² mesh with the existing
volume-weighted cloud-in-cell operator. Reconstruct the zero-mean
potential Az from the least-squares projection onto
(Bx, By) = (∂y Az, −∂x Az) with periodic Fourier derivatives. On
native CT faces use corner-to-face difference symbols instead. Check
the residual, the removed mean field and the sampled kinematic control.
For each y, take the minimum on the left half and the maximum on the
right. Their ranges over y indicate variation along each sheet. Missing
cells or extrema at the search boundary leave the corresponding
measurement undefined. Neither this range nor the lost unsigned flux
by itself establishes a reconnection rate.

A reversal can make |B| very small. Alongside the ordinary normalized
divergence, `sheetDivergence` reports h |div B| divided by the upstream
field of one, both at the peak local ratio and at its own maximum.
The plots use this upstream scale. The accepted-state energy and signed
momentum checks use corrected velocities, thermal energy and B/ρ.
Between public dumps, v2.1's evolution log can still hold predictor
values for the latter two quantities. Its relative momentum change
also divides by a nearly vanishing initial net momentum.

### Reproducing the sheet comparisons

Build the [pinned Athena++ tree](https://github.com/PrincetonUniversity/athena/tree/5756e631ad52016aa6b8a27995c7cd955963a145)
in a clean directory named by `tree`. In the FP64 environment, set
`archives` to the pinned NDSPMHD archives as above.

```bash
ex=examples/spmhd
out=reports/spmhd/sheet-repeat
cp "$ex/athena_sheet.cpp" "$tree/src/pgen/warpsph_sheet.cpp"
(cd "$tree" && python configure.py --prob=warpsph_sheet -b --flux=hlld && make -j8)
reuse=()
for c in sheet{32,64,128,256} sheet64-{half,noar} sheet{32,64,128}-long sheet{64,128}-long-noar sheet64-long-noar-half; do
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" --archives "$archives" \
        --exportRoot "$out/reference/$c" "${reuse[@]}"
    reuse=(--reuseBuild "$out/reference/sheet32")
done
for n in 128 256; do
    for c in sheet64 sheet64-long; do
        xvfb-run -a python -u "$ex/nd21_2d_athena.py" --case "$c" --nx "$n" \
            --executable "$tree/bin/athena" --exportRoot "$out/grid/$n/$c"
    done
done
xvfb-run -a python -u "$ex/sheet_matrix.py" --references "$out/reference" \
    --exportRoot "$out/cuda" --athena "$out/grid/128" "$out/grid/256" --replayFailures
```

The [matrix driver](../examples/spmhd/sheet_matrix.py) accepts
`--cases` for subsets, `--scoreOnly` for saved histories and
`--analysis-nx` to change only the common potential reconstruction.
Retain the original comparisons before rescoring with another mesh.

### Comparing conservative stress on the sheet

The stress controls use two existing NDSPMHD formulations without
altering the density, induction or internal energy equations. Compare
`imagforce=6` with `imagforce=2`. Force 6 applies the field-aligned
source correction described under [tensile instability](#tensile-instability-and-uniform-field-controls).
Force 2 follows the uniform stress subtraction of
[Phillips & Monaghan (1985), §3](https://adsabs.harvard.edu/pdf/1985MNRAS.216..883P#page=6)
and [Price (2012), §8.1, Eq. 127](https://arxiv.org/pdf/1012.1885#page=32)
with the scalar specialization in v2.1 `ratesND_mhd.f90`.

For this zero-background-field setup the existing
[device reduction](../src/warpSPH/modules/spmhd/rates.py) finds
c = max(0, maxᵢ (|Bᵢ|²/2 − Pᵢ)) at each rate evaluation. Both sides
of the [pair force](../src/warpSPH/modules/spmhd/pair_rates.py) use
the same shifted stress B ⊗ B − (P + |B|²/2 + c) I. Momentum cancels
pairwise. At startup c ≈ 0.4. The thermal equation uses the original
pressure, so the discrete offset contributes power c dV/dt to the
physical energy, where V = Σᵢ mᵢ/ρᵢ. Evaluate c and the volume rate
on the same predictor state as the acceleration. The offset varies
with time, so c times the net volume change is generally insufficient.

Use the same `ex`, `archives` and grid directories as in the sheet
commands. The `--stress` group adds five runs. Three force-6 partners
are already in the ordinary matrix. Each `-f2` deck changes only
`imagforce` relative to its named partner.

```bash
stress=reports/spmhd/sheet-stress-repeat
cases=(sheet32-long-noar sheet64-long-f2 sheet64-long-noar-f2
       sheet64-long-noar-half-f2 sheet32-long-noar-f2)
for c in "${cases[@]}"; do
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" --archives "$archives" \
        --reuseBuild "$out/reference/sheet32" --exportRoot "$stress/reference/$c"
done
xvfb-run -a python -u "$ex/sheet_matrix.py" --stress --references "$stress/reference" \
    --exportRoot "$stress/cuda" --athena "$out/grid/128" "$out/grid/256" --replayFailures
```

## Explicit Ohmic diffusion

The [force-free controls](../examples/spmhd/nd21_ohmic_setup.py) start
from the v2.1 `mstable` Alfvén lattice. Retain the circular transverse
field, remove the guide field and both velocity amplitudes, and keep
the 30° direction, wavelength 1, ρ₀ = 1 and P₀ = 0.1. The configuration
value `ohmicEta=None` leaves other decks unchanged. Zero selects the
helix with `iresist=0`, so the original dormant `etamhd=0.8` has no
effect. Positive values select explicit `iresist=1`. Retain the archived
quintic kernel, smoothing length iteration, force 6, viscosity, B/ρ,
γ = 1.66666667 and time integrator. Artificial conductivity, artificial
resistivity and cleaning remain off. This control uses constant magnetic
diffusivity in code units with μ = 1.

The continuum equation is ∂B/∂t = η∇²B at zero velocity and ∇·B = 0.
With θ = 2π(x cos 30° + y sin 30°) and e perpendicular to the wave
in the plane, B = A(t)(e sin θ + ẑ cos θ) is a curl eigenfield.
Thus J × B = 0 and heating is spatially uniform. For k = 2π,
A = 0.1 exp(−ηk²t) and Δu = (0.1² − A²)/(2ρ₀). The
[offline diagnostic](../examples/spmhd/ohmic_metrics.py) uses the
[analytic reference](../scripts/_mhdReference.py) at the current
coordinates. It reports a second heat error using measured initial
densities to expose quadrature effects. The fitted effective diffusivity
comes from amplitude decay. The transfer residual uses the observed
thermal gain minus magnetic loss, including any motion.

The [pair operator](../src/warpSPH/modules/spmhd/pair_rates.py) uses
the Brookshaw Laplacian discussed in [Price (2012), §6](https://arxiv.org/pdf/1012.1885).
For ΔB = Bᵢ − Bⱼ, separation r, and corrected radial kernel derivatives
Fᵢ, Fⱼ evaluated with each side's h, v2.1 `ratesND_mhd.f90` lines
2097–2117 give

- dBᵢ/dt += 2η mⱼ Fᵢ ΔB / (ρⱼ r)
- duᵢ/dt −= η mⱼ (Fᵢ + Fⱼ) |ΔB|² / (2ρᵢρⱼ r).

The existing gather converts the induction rate to the evolved B/ρ
variable. Summing both particles' thermal and magnetic rates at fixed
density leaves η mᵢmⱼ (Fᵢ − Fⱼ)(|Bᵢ|² − |Bⱼ|²)/(ρᵢρⱼ r).
The [pair tests](../tests/test_spmhd_ohmic.py) cover cancellation
and unequal-gradient residuals. This release-specific choice differs
from using two conjugate curl operators as in [Phantom](https://doi.org/10.1017/pasa.2018.25).
There is no corresponding Spheral operator in the surveyed checkout.

The release puts η/h² inside the maximum with |a|/h and then takes
the reciprocal square root (lines 598–599 and 795). The resistive part
therefore scales as h/√η. Keep it for the reference comparison only.
It does not ensure the parabolic h²/η scaling. Report the maximum
η Δt / min(h)² over actual outgoing steps and compare half Courant.
Raw force proposals remain in the clock gate even for a nearly
force-free state where they are many orders above the accepted step.

### Reproducing the diffusion comparison

Use the same FP64 environment and pinned release archives as for the
other NDSPMHD cases. The three resolutions have 16, 32 and 64 columns.
Off, low and high select η = 0, 0.001 and 0.003. Output is every 0.1
through t = 2. Half runs use Courant 0.15 instead of 0.3.

```bash
ex=examples/spmhd
out=reports/spmhd/ohmic-repeat
reuse=()
for c in ohmic{16,32,64}-{off,low,high} ohmic{32,64}-high-half; do
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" --archives "$archives" \
        --exportRoot "$out/reference/$c" "${reuse[@]}"
    reuse=(--reuseBuild "$out/reference/ohmic16-off")
done
xvfb-run -a python -u "$ex/ohmic_matrix.py" --references "$out/reference" \
    --exportRoot "$out/cuda" --replayFailures
```

The [matrix driver](../examples/spmhd/ohmic_matrix.py) returns a
nonzero exit status for any strict failure after writing the comparisons.
Use `--cases` to select cases and `--scoreOnly` to rescore them.

## Magnetic pressure balance and shear layers

The [layer cases](../examples/spmhd/nd21_2d_reference.py) turn on
`imhd=1` in NDSPMHD v2.1 `HYDRO/test6-2Dkhinstability/kh.in`. The
shipped input is hydrodynamic even though its setup assigns Bx = 0.5.
The nominal magnetic input retains the Fortran setup byte for byte.
[Price (2008), Eq. 41](https://arxiv.org/pdf/0709.2772#page=19)
specifies the mode-six perturbation. The horizontal velocities have
opposite signs in the release compared with the description in that
paper. Use the release values, +0.5 outside |y| < 0.25 and −0.5 inside.
The corresponding densities are 1 and 2, gas pressure is 2.5 and
γ = 1.66666667. The two interfaces have opposite transverse perturbations
of peak 0.025 in strips of half-width 0.025. The initial square is
periodic with unit side length and centered at zero.

[Warp sampling](../src/warpSPH/sample/spmhd_layer.py) fills three
hexagonal regions in release order. The release imposes periodicity
after the fill, so retain the integer row counts even when odd. Equal
mass comes from the lower strip. The total discrete mass can differ
from 1.5. The same two density passes as the rotor case reimpose the
assigned gas pressures. The second pass leaves small pressure changes.

| Controls | Difference from the magnetic input |
|---|---|
| `kh32`, `kh64`, `kh96`, `kh256` | Outer spacing 1/N. Only 256 uses the original spacing. All stop at six output intervals, t ≈ 0.21. |
| `-weak`, `-strong` | At N = 32, 64 or 96 change only Bx to 0.05 or 1. |
| `-unseeded` | At N = 96, remove the transverse seed at each field strength. |
| `kh64-half`, `kh64-av2` | Separately halve the Courant factor or select viscosity source 2. |
| `contact32`, `contact64`, `contact96` | Keep both densities, remove velocities, prescribe (P, Bx) = (1.5, 1.5) inside and (2.5, 0.5) outside. |
| `contact64-half`, `contact{32,64,96}-nocond` | Halve the Courant factor or turn off artificial thermal conductivity. |

For the static tangential discontinuity the normal field and normal
velocity vanish, and P + B²/2 = 2.625 on both sides. The ideal solution
remains stationary. The release uses a gas-pressure jump in the
conductivity signal, so this equilibrium still drives artificial heat
transfer. [Contact diagnostics](../examples/spmhd/layer_metrics.py)
include area-weighted errors in total pressure, velocity and acceleration,
10–90% thickness in binned density and the displacement and spread of
the two initially adjacent particle rows. Nonunique or unsupported
crossings remain missing. A negative projected gap signals overlap in
y and does not establish particle crossings at fixed x.

The [viscosity rate](../src/warpSPH/modules/spmhd/rates.py) follows
`ratesND_mhd.f90` lines 701–706. The [Morris & Monaghan (1997)](https://doi.org/10.1006/jcph.1997.5690)
source uses compression C = max(ρ̇/ρ, 0). In the release, multiply C
by log(4)/log[(γ + 1)/(γ − 1)] in both modes, and by (2 − α) only
for `iavlim=2`. Both use the release decay speed, floor and integrator
cap. The local Spheral implementation at 116c71f2e uses separate linear
and quadratic multipliers, velocity divergence and saturation in its
hydrodynamic switch. It does not supply the matched magnetic operator.

The [mode diagnostic](../examples/spmhd/layer_metrics.py) adapts
[McNally et al. (2012), Eqs. 14–17](https://arxiv.org/pdf/1111.1764#page=4).
For each interface, weight vy exp[ik(x + 0.5)] by (m/ρ) exp(−k|y−y₀|)
on its half of the box with k = 12π. Multiply the normalized complex
mean by two. Reverse the upper seed sign before combining interfaces.
Report the modulus, phase, median pairwise log slope, and transverse
kinetic energy independently. This finite window includes the seed
transient. The projection can miss displaced layers and other modes.

### Reproducing the interface comparisons

Use the pinned releases and FP64 environment above. In a fresh
[Athena++ 5756e631 checkout](https://github.com/PrincetonUniversity/athena/tree/5756e631ad52016aa6b8a27995c7cd955963a145),
apply [the setup patch](../examples/spmhd/athena_kh.patch) with
`git apply`, then run `python3 configure.py --prob=kh -b --flux=hlld`
and `make`. This replaces the random perturbations in problem 1 with
the two deterministic strips. The evolution remains second-order VL2,
HLLD and constrained transport. Set `athena` to the resulting binary.
The grid reader checks the patched source, initial data and face fields.

```bash
set -eu
ex=examples/spmhd
out=reports/spmhd/layers-local
for group in base weak strong contact unseeded; do
    case "$group" in
        base) cases=(kh32 kh64 kh96 kh256 kh64-half kh64-av2) ;;
        contact) cases=(contact{32,64,96} contact64-half contact{32,64,96}-nocond) ;;
        unseeded) cases=(kh96-unseeded kh96-weak-unseeded kh96-strong-unseeded) ;;
        *) cases=(kh32-$group kh64-$group kh96-$group) ;;
    esac
    reuse=()
    for c in "${cases[@]}"; do
        xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" --archives "$archives" \
            --exportRoot "$out/reference/$c" "${reuse[@]}"
        if [[ "$group" != unseeded ]]; then reuse=(--reuseBuild "$out/reference/${cases[0]}"); fi
    done
done
for n in 128 256; do
    for c in kh64 kh64-weak kh64-strong; do
        xvfb-run -a python -u "$ex/nd21_2d_athena.py" --case "$c" --nx "$n" \
            --executable "$athena" --exportRoot "$out/grid/$n/$c"
    done
done
xvfb-run -a python -u "$ex/layer_matrix.py" --references "$out/reference" \
    --exportRoot "$out/cuda" --replayFailures --athena "$out/grid/128" "$out/grid/256"
```

For smaller subsets select `--cases` in the [matrix driver](../examples/spmhd/layer_matrix.py).
Use `--scoreOnly` to repeat offline comparisons. The grid histories
interpolate primitives to the scheduled intermediate times and retain
the original brackets. Both endpoints are sampled directly. Grid
comparisons apply only to seeded shear. The unseeded cases provide
a separate check on spurious transverse motion.

## Periodic magnetic blast

The [Tricco & Price (2012) §5.4.1 setup](https://www.cs.mun.ca/~tstricco/papers/TriccoPrice2012.pdf#page=14)
puts stationary gas of density one in a periodic unit square. Use γ = 1.4,
B = (10, 0, 0) in μ = 1 units and pressure 100 for r < 0.125, one
outside. Center the square at the origin. The ambient plasma β is 0.02.
The paper uses 512 × 590 particles and plots t = 0.03. These controls
stop earlier at t = 0.02 and compare a specified uncleaned executable.

* The [setup adapter](../examples/spmhd/nd21_blast_setup.py) replaces
  just the rotor initialization in NDSPMHD v2.1. The rotor input supplies
  the cubic kernel, h factor 1.2, h tolerance 0.001, induction of B/ρ,
  force 6, fixed artificial resistivity and conductivity coefficients of
  one, and viscosity switch 2. The deck changes γ, spacing, output and
  end times, and the Courant factor for the half-step control.
* The [Warp sampler](../src/warpSPH/sample/spmhd_blast.py) positions the
  particles independently using the common close-packed lattice. The
  [initializer](../src/warpSPH/initializers/spmhd.py) accepts a particle
  pressure tensor in the existing rotor startup path. Each solver resets
  u = P/[(γ − 1)ρ] after its first density sum. The next density iteration
  can shift the absolute pressure slightly. The discontinuity remains
  a 100-fold jump. The production solver roster and defaults are unchanged.
* [Athena++](https://github.com/PrincetonUniversity/athena/blob/5756e631ad52016aa6b8a27995c7cd955963a145/src/pgen/blast.cpp)
  uses the stock sharp blast, Cartesian periodic mesh, second-order VL2,
  HLLD, constrained transport and Courant factor 0.3. The reader reconstructs
  divergence as the sum of the forward differences of the two lower face
  fields over the cell width. This differs from SPH divergence on particles.

Use the FP64 environment, pinned ND archives and viewer setup above.
For the grid comparison build the pinned Athena++ revision in its own
tree with `python3 configure.py --prob=blast -b --flux=hlld` and
`make`, then set `athena` to the resulting absolute executable path.

```bash
set -eu
ex=examples/spmhd
out=reports/spmhd/blast-local
reuse=()
for c in blast32 blast64 blast64-half blast128; do
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --archives "$archives" \
        --case "$c" --exportRoot "$out/reference/$c" "${reuse[@]}"
    reuse=(--reuseBuild "$out/reference/blast32")
done
for nx in 256 512; do
    xvfb-run -a python -u "$ex/nd21_2d_athena.py" --case blast --nx "$nx" \
        --executable "$athena" --exportRoot "$out/grid/$nx"
done
xvfb-run -a python -u "$ex/blast_matrix.py" --references "$out/reference" \
    --exportRoot "$out/cuda" --replayFailures \
    --athena "$out/grid/256/reference.npz" "$out/grid/512/reference.npz"
```

Omit `--athena` for an executable-only comparison, or add `--scoreOnly`
to rescore saved histories. The [matrix driver](../examples/spmhd/blast_matrix.py)
uses the independent planar history checks. It also measures the starting
thermal energy above the ambient baseline and compares primitive fields
at the final time with the existing periodic grid diagnostics. Each
`comparison.json` keeps the two comparisons separate.

[Directional radii](../examples/spmhd/blast_metrics.py) use the outer
P = 1.1 contour within 12° of each signed field axis and its normals.
Radial bins start at the edge of the initial hot region and have the
nominal particle spacing, also used for the paired grid. Average by
volume, linearly interpolate between supported bin centers, and divide
the mean parallel radius by the mean perpendicular radius. The contour
can track a weak leading disturbance ahead of dense gas. Its anisotropy
need not describe the hot interior. Half and double pressure excess and
double bin width give a sensitivity interval at this aperture. Missing
or censored fronts remain explicit. The grid endpoint is sampled directly,
with no time interpolation or shock registration.

## NDSPMHD artificial resistivity

The [Warp rate operator](../src/warpSPH/modules/spmhd/rates.py) supports
`iavlimB` 0–3 in the 1D tubes and periodic 2D cases. The fixed-x slab
retains fixed resistivity. The Phantom options are unchanged. The
controls all use `iresist=0`, so they measure artificial dissipation.
They do not implement a prescribed physical magnetic diffusivity.

[Price & Monaghan (2005), §5.2, Eqs. 42–43](https://arxiv.org/pdf/astro-ph/0509083#page=7)
evolve a separate resistivity coefficient with a source proportional
to the larger of the curl and divergence magnitudes. In NDSPMHD v2.1,
`ratesND_mhd.f90` lines 695–745 instead give the divergence ten times
the weight and provide three source options. These controls implement
the executable. The normalized field-gradient switch in
[Tricco & Price (2013), Eqs. 8–10](https://arxiv.org/pdf/1309.5437#page=2)
is a different prescription.

With μ = 1, let S = max(|curl B|, 10 |div B|)/√ρ and
C = max((dρ/dt)/ρ, 0). Use the mean corrected pair gradient for the
curl and divergence. Each switched coefficient obeys
dαB/dt = (αB,min − αB) D + Q, with
D = avdecayconst √(cₛ² + B²/ρ)/h. The archived leapfrog caps αB
at one in both predictor and corrector. It does not clip it at the floor.

| Control suffix | iavlimB | αB,min | Evolution |
|---|---:|---:|---|
| `-ar-off` | 0 | 0 | Constant zero |
| `-ar-fixed` | 0 | 0.5 | Constant Brio–Wu value |
| `-ar-s1` | 1 | 0 | Q = S |
| `-ar-s2` | 2 | 0 | Q = S (2 − αB) |
| `-ar-s3` | 3 | 0 | Q = √(C (2 − αB) S) |

At zero compression the last source is zero. Tiny positive compression
can cause a measurable rate even for an essentially incompressible wave.
The [offline diagnostic](../examples/spmhd/resistivity_metrics.py)
uses the original curl and divergence and each solver's measured initial
density rate to test this effect without altering the evolution.

The [pair dissipation](../src/warpSPH/modules/spmhd/pair_rates.py) uses
the arithmetic mean of switched coefficients with the same induction,
thermal work and signal speed as the fixed branch. The resistive speed
is the mean directional fast speed plus the magnitude of the projected
relative velocity. [Pair tests](../tests/test_spmhd_resistivity.py)
check the cancellation of magnetic work against heat at fixed density.
Whole-trajectory thermal and entropy changes include all operators.

### Reproducing the resistivity matrix

Use the FP64 environment and pinned archives from the Brio–Wu instructions.
The following Bash commands build each setup once per recorder choice.
`--reuseBuild` checks the original executable in its example directory
and the frozen sources before copying binaries. Every solver invocation
uses a fresh case directory.

```bash
set -eu
out=reports/spmhd/resistivity-local
for base in mstable jadvect mshk3; do
    driver=examples/spmhd/nd21_2d_reference.py
    modes=(off fixed s1 s2 s3)
    case "$base" in
        mstable) modes+=(s2-half s3-half s2-coarse s3-coarse) ;;
        jadvect) modes+=(s2-half s3-half) ;;
        mshk3) driver=examples/spmhd/nd21_reference.py ;;
    esac
    reuse=()
    for mode in "${modes[@]}"; do
        c="$base-ar-$mode"
        xvfb-run -a python -u "$driver" --archives "$archives" --case "$c" \
            --exportRoot "$out/reference/$c" "${reuse[@]}"
        reuse=(--reuseBuild "$out/reference/$base-ar-off")
    done
done
xvfb-run -a python -u examples/spmhd/resistivity_matrix.py \
    --references "$out/reference" --exportRoot "$out/cuda" --replayFailures
```

The [matrix driver](../examples/spmhd/resistivity_matrix.py) runs all
21 cases serially. Select a subset with `--cases` or re-evaluate with
`--scoreOnly`. Use fresh directories for new trajectories and replays.
The command exits nonzero after reporting all strict mismatches. Read
each `comparison.json` for accepted clocks, raw proposals, budgets,
histories and coefficient diagnostics. `--replayFailures` additionally
tests every transition from its own reference input.

The wave uses five periods, the current loop one crossing and the shock
t = 0.2. Original settings correspond to `mstable-ar-off`, the first
crossing of `jadvect` in `jadvect-ar-off`, and `mshk3-ar-s2`.
The original `jadvect` case still runs ten crossings. The supplementary
`-half` suffix halves the Courant factor and `-coarse` doubles the wave
spacing. Assess the wave by complex fundamental amplitude and phase,
and the loop by magnetic energy, field RMS error, divergence and leakage
beyond its initial radius in the advecting frame.

Ryu–Jones widths use 10% and 90% crossings between measured adjacent
plateaus. The seven front speeds and eight target states come from the
[checked SPLASH calculation](../examples/spmhd/nd21_riemann.py).
The transverse field is projected along the ideal field jump. The scorer
rejects an unresolved plateau, a missing crossing or a quantity with no
ideal jump by leaving its width null. Boundary work and impulse use the
moving interval as in the inflow comparison.

## Rotor, current loop and planar Brio–Wu

Use the same v2.1 archives and CUDA FP64 environment as the line tests.
The [planar reference driver](../examples/spmhd/nd21_2d_reference.py)
builds a pristine executable and a read-only recorder for each case. The
[validator](../examples/spmhd/validate_nd21_2d.py) requires identical
public dumps from both builds. The CUDA example constructs its particles
independently. The separate replay tool tests individual transitions from
saved reference inputs.

| CLI case | Release input under MHD | Geometry and field | Scoring time |
| --- | --- | --- | --- |
| `mrotor` | `test5-2Dmhdrotor/mrotor.in` | Periodic square, equal-mass disk and ambient gas, B/ρ, force 6 | 0 to 0.15 every 0.01 |
| `jadvect` | `test7-2Dcurrent-loop-advection/jadvect.in` | Periodic 2 × 1 rectangle, direct B, force 2, switched conductivity | 0 to 10 every 0.1 |
| `mshk1-2d` | `test1.1-2Dbriowu-shock/mshk1.in` and `mshk1.shk` | Fixed x strips, periodic y, direct B, force 2, γ = 2 | 0 to 0.08 every 0.01 |

Set `archives` to the directory containing the two release tarballs. Use a
fresh `out` directory. Check that `warpSPH.__file__` resolves to this
checkout, especially with an editable installation in another worktree.
The rotor alone needs about 20 GiB for the two histories and recorder.
Full histories are offline validation artifacts. The example registers
the viewer, exports VisPy frames and prints accepted-step progress.

```sh
set -eu
ex=examples/spmhd
out=reports/spmhd/planar-local
failed=0
for c in mrotor jadvect mshk1-2d
do
    dir="$out/$c"
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" \
        --archives "$archives" --exportRoot "$dir/ref"
    xvfb-run -a python -u "$ex/run_cuda.py" --case "$c" --exportRoot "$dir/warp"
    if ! python "$ex/validate_nd21_2d.py" "$dir/ref" "$dir/warp"; then
        test -s "$dir/warp/comparison.json" || exit 1
        failed=1
    fi
    python -u "$ex/replay_cuda.py" --case "$c" --reference "$dir/ref" \
        --output "$dir/replay.json"
    stack=vstack
    if [ "$c" = mrotor ]; then stack=hstack; fi
    ffmpeg -loglevel error -i "$dir/ref/release/output.mp4" -i "$dir/warp/output.mp4" \
        -filter_complex "$stack=inputs=2" -pix_fmt yuv420p "$dir/matched.mp4"
done
python "$ex/nd21_rotor_metrics.py" "$out/mrotor/ref/release" "$out/mrotor/warp"
exit "$failed"
```

The script keeps the scores and videos for every completed case and
exits nonzero if any strict comparison fails. Both fresh movies use
eight frames per second with one frame per common output.

### Case-specific conventions

- **Rotor.** The [sampler](../src/warpSPH/sample/spmhd_rotor.py) clips
  two close-packed lattices at radius 0.1. The setup calls the normal
  conversion and derivative evaluation once before resetting pressure
  to unity. Restore physical B, reseed h from the updated density and
  repeat ordinary initialization. The reference disk leaves its third
  velocity component unwritten. The reference driver requests fresh
  glibc mappings with `MALLOC_MMAP_THRESHOLD_=1` on the two child
  processes. It still checks every dump byte. Warp sets that component
  to zero. Follow the initial disk labels for angular momentum and
  mass-weighted RMS widths. Angular momentum about the box center is a
  diagnostic in a periodic square.
- **Current loop.** The [sampler](../src/warpSPH/sample/spmhd_loop.py)
  sets uniform velocity (2, 1) and tangential B of magnitude 0.001 inside
  radius 0.3. Both magnetic and thermal dissipation floors are zero.
  `iavlimu=1` evolves the thermal coefficient. [Price (2008), Eqs. 29
  and 33–37](https://arxiv.org/pdf/0709.2772) gives the pressure signal
  and Laplacian source. The v2.1 `ratesND_mhd.f90` implementation omits
  the factor two in Eq. 29, divides by √u above machine epsilon and uses
  the local fast-speed bound for decay. The [Warp rates](../src/warpSPH/modules/spmhd/rates.py)
  reproduce those choices. Use the [loop diagnostics](../examples/spmhd/nd21_loop_scores.py)
  for displacement, field decay and volume-weighted RMS of h div B
  divided by RMS field strength. The generic local ratio can become
  enormous where the loop is surrounded by zero field.
- **Planar Brio–Wu.** The cubic input ends at 0.08. The example README
  mentions a plot at 0.1. The [sampler](../src/warpSPH/sample/spmhd_brio2d.py)
  assigns fixed particles to the nearest mobile particle in unwrapped
  coordinates. The fixed strips drift with their parents and retain
  their own velocities. Force 2 subtracts the isotropic stress offset
  along the full separation direction. The Fortran periodic images of
  fixed rows receive the incoming viscosity before direct fixed rows
  copy their predicted parents. The stage borrows that coefficient for
  cross-seam interactions. Clear fixed-row divergence between outputs
  and mirror it at output. The [edge control](../examples/spmhd/nd21_brio2d_edge.py)
  changes one initial x coordinate by one binary64 spacing.

The strict comparison checks all raw timestep limits, including inactive
ones. Inspect `trajectory.dt`, `trajectory.dtForce`, `minForceToCourant`
and `forceBelowCourant` separately. Independent trajectory errors,
restored-step errors and physical diagnostics answer different questions.

### Checking the release stepper on CUDA states

For `jadvect` and `mshk1-2d`, the [reverse replay](../examples/spmhd/nd21_reverse.py)
uses the original v2.1 stepper on the independent CUDA trajectory. Use
the same archives and completed output directories as above. The input
and recorded histories require several GiB of disk space each.

```sh
for c in jadvect mshk1-2d
do
    dir="$out/$c"
    xvfb-run -a python -u "$ex/nd21_reverse.py" --case "$c" \
        --archives "$archives" --reference "$dir/ref" \
        --candidate "$dir/warp" --exportRoot "$dir/reverse-check"
done
dir="$out/mshk1-2d"
xvfb-run -a python -u "$ex/nd21_brio2d_edge.py" --keep-parents \
    --archives "$archives" --release "$dir/ref/release" \
    --exportRoot "$dir/perturb-after-assignment"
```

The diagnostic build reads the recorder's field order before each time
advance. It must reproduce its own complete accepted history and all
public dumps byte for byte before it reads any CUDA states. The release
initialization is separate. Each subsequent output row is the result of
one Fortran step from the previous CUDA row. The driver writes the
largest error and location per field in `scores.json`. The independent
trajectory validator retains responsibility for strict pass/fail checks.

The shock control moves the x coordinate of Fortran particle 17878 by one
binary64 spacing toward positive infinity. With `--keep-parents` this
happens immediately after `set_fixedbound` and the control saves the
original parent labels. The original setup-time perturbation precedes
parent selection and can change which mobile particle a fixed row
follows. When the step counts differ, compare common physical outputs.

## Periodic multidimensional NDSPMHD

The periodic solver uses two coordinates and three components of velocity
and magnetic field. Run both cases through the same CUDA driver as the
shock tubes. Both register the native viewer adapter.

| Released setting | `mstable` | `morstang` |
|---|---|---|
| Physics | Oblique circularly polarized Alfvén wave | Orszag–Tang vortex |
| Lattice | 32 × 64 staggered, 30° wave | 128 × 128 mirrored square |
| Kernel, smoothing length | Quintic, iterated h | Cubic, corrected h |
| Induction variable | B/ρ | B |
| Conductivity, resistivity | 0, 0 | 1, 0.1 |
| End time, dump interval | 5, 0.1 | 1, 0.01 |

Both decks use `h = 1.2 √(m/ρ)`, switched viscosity with floor 0.1,
thermal energy and the complete magnetic divergence force subtraction
(`imagforce=6`). The [density module](../src/warpSPH/modules/spmhd/density.py)
uses the Core periodic union of supports, the release's 4000-interval
tables in squared radius and separate grad-h corrections. The maximum
support must fit inside half the shorter box length. Native `state.field`
stores the evolved variable. Obtain the physical field with
`state.magneticField(config)`. Only the first two components of velocity
move the particles. The leapfrog retains the rates at the predictor.
Particle order is stable through periodic wraps.

### Magnetic divergence and cleaning

Let Gᵢ be ∇ᵢWᵢⱼ(hᵢ)/Ωᵢ. The [rates and diagnostics](../src/warpSPH/modules/spmhd/rates.py)
distinguish three estimators, each with units of field per length.

- The release diagnostic is −Σⱼ mⱼ (Bᵢ−Bⱼ)·(Gᵢ+Gⱼ)/(2ρᵢ).
- Constrained cleaning uses Dᵢ = −Σⱼ mⱼ (Bᵢ−Bⱼ)·Gᵢ/ρᵢ.
- The tensile correction subtracts Bᵢ Dˢᵢ/ρᵢ, where
  Dˢᵢ = ρᵢ Σⱼ mⱼ (Bᵢ·Gᵢ/ρᵢ² + Bⱼ·Gⱼ/ρⱼ²).
  See [Price (2012), Eq. 129](https://arxiv.org/abs/1012.1885).
  This term can change momentum even in a periodic box.

The original `idivbzero=2` setting advances ψ and computes a separate
gradient. The selected `stepND_leapfrog_mhd.f90` never applies that
gradient to induction. The partial density sweep also resets native ψ
on visited rows. Retain this flag only for release comparison.

The independent option `cleanSigma=0.3` implements the conjugate pair
from [Tricco, Price & Bate (2016), Eqs. 14, 17, 18 and 21](https://arxiv.org/abs/1607.02394).
This is a local model extension on the verified release dynamics.
It is mutually exclusive with the native ψ switch. With μ = 1, use
cₕ² = cₛ² + B²/ρ and evolve φ = ψ/cₕ in the scalar state slot.

- Dφ/Dt = −cₕ Dᵢ + φ (Dρ/Dt)/(2ρ) − σ cₕ φ/h.
- The physical induction correction is
  −ρᵢ Σⱼ mⱼ (ψᵢ Gᵢ/ρᵢ² + ψⱼ Gⱼ/ρⱼ²).
  Divide by ρᵢ for the B/ρ formulation.
- The additional Courant bound uses minᵢ hᵢ/(cₕᵢ max(1,σ)).
  The conjugate terms exchange energy with Σ m φ²/(2ρ).
  Damping removes Σ m σ cₕ φ²/(ρ h) per unit time without heating.
  The reported damping integral uses trapezoidal quadrature of retained
  predictor rates. The scalar energy in the budget uses accepted states.

### Tensile instability and uniform-field controls

The two NDSPMHD v2.1 `test4-2.5Dalfvenwave` inputs share the wave
above, including `imhd=1` and M6. The original `munstable.in` uses
`imagforce=3` through t = 3. The original `mstable.in` uses force 6
through t = 5. Compare the first 31 common snapshots. The physical
reference is the circular wave of [Price & Monaghan (2005), §7.3](https://academic.oup.com/mnras/article/364/2/384/1032730).
[Price (2012), §8 and Fig. 12](https://arxiv.org/abs/1012.1885)
discusses tensile clumping and Eq. 129 gives the source correction.

For the actual pair law see `ratesND_mhd.f90` in the pinned release
and [the Warp pair operator](../src/warpSPH/modules/spmhd/pair_rates.py).
With the gradients defined above, the anisotropic terms in the acceleration are

- Force 3 adds Σⱼ mⱼ [Bᵢ (Bⱼ·Gᵢ) + Bⱼ (Bᵢ·Gⱼ)] / (ρᵢ ρⱼ).
- Force 6 adds Σⱼ mⱼ [Bᵢ (Bᵢ·Gᵢ)/ρᵢ² + Bⱼ (Bⱼ·Gⱼ)/ρⱼ²]
  and subtracts Bᵢ Dˢᵢ/ρᵢ.

Both share the isotropic pressure terms and induction law. Force 3
conserves momentum pairwise. Switching to force 6 changes both the
field projections and the source correction, so this comparison cannot
isolate the effect of subtraction. The larger search allocation for
`munstable` accommodates the growth of h in rarefied regions.

The [local setup modification](../examples/spmhd/nd21_tensile_setup.py)
sets ρ = 1, v = 0, B = (1,0,0) and P = β/2 before the standard density
solve. The three nominal longitudinal pressures P − B²/2 are −0.45, 0
and 4.5. Either keep the periodic 32 × 64 lattice or displace each
zero-based column j by 0.01 psep (−1)ʲ along x. Repeat both force laws
through t = 0.3 with 0.01 output spacing. The two `-half` cases reduce
the Courant coefficient from 0.3 to 0.15. Output clipping can reduce the
actual timestep in both runs.

Use the FP64 environment and archives below. Choose a new output directory.
The first equilibrium build can serve the remaining controls because the
archived switches and the two setup parameters are read at runtime.

```sh
set -eu
out=reports/spmhd/tensile-local
for c in munstable mstable eq01-perturbed-f3 eq01-perturbed-f6 \
    eq01-ordered-f3 eq01-ordered-f6 eq1-ordered-f3 eq1-ordered-f6 \
    eq1-perturbed-f3 eq1-perturbed-f6 eq10-ordered-f3 eq10-ordered-f6 \
    eq10-perturbed-f3 eq10-perturbed-f6 eq01-perturbed-f3-half eq01-perturbed-f6-half
do
    set --
    case "$c" in
        munstable|mstable|eq01-perturbed-f3) ;;
        *) set -- --reuseEquilibrium "$out/reference/eq01-perturbed-f3" ;;
    esac
    xvfb-run -a python examples/spmhd/nd21_2d_reference.py --archives "$archives" \
        --case "$c" --exportRoot "$out/reference/$c" "$@"
done
xvfb-run -a python examples/spmhd/nd21_2d_reference.py --archives "$archives" \
    --case munstable --perturbVelocity --exportRoot "$out/ulp"
xvfb-run -a python examples/spmhd/tensile_matrix.py --references "$out/reference" \
    --exportRoot "$out/cuda" --replayFailures --velocityControl "$out/ulp"
```

The optional velocity control moves both in-plane velocities one binary64
step away from zero in the Fortran setup. The scorer verifies the initial
change and reports mean density and periodic position errors against the
unmodified wave. A single control provides no statistical acceptance bound.

The matrix exits with a failure after scoring all cases if any strict
gate fails. Use `--scoreOnly` without `--replayFailures` to recheck saved
runs. The [offline diagnostics](../examples/spmhd/tensile_metrics.py)
measure the fraction with one or two other particles inside 0.5 psep
using periodic distances. Onsets are bracketed by outputs. This is a
geometric measure, insufficient by itself to identify the mechanism.
Inspect field-parallel acceleration, neighbor statistics, staggered-mode
growth, entropy, momentum and energy together. Seed displacement is a
change in units of 0.01 psep. Add one for the total signed amplitude on
perturbed lattices. Retained predictor accelerations and interval
accelerations from accepted velocities are recorded separately.

### Reproducing the multidimensional comparison

Use the two release archives, FP64 environment and headless prerequisites
from the Brio–Wu instructions. Set `archives` to their directory and
`athena` to the unmodified [Athena++ build](https://github.com/PrincetonUniversity/athena/tree/5756e631ad52016aa6b8a27995c7cd955963a145)
configured with `python3 configure.py --prob=orszag_tang -b --flux=hlld`
and `make`. Use a fresh output root with space for full histories.
The largest case saves two histories of about 3.6 GiB each plus the
instrumented binary stream and public dumps. The viewer registers the long
128² particle trajectory on startup and writes its non-secret receipt.

```sh
set -eu
out=reports/spmhd/nd21-periodic-local
ex=examples/spmhd
for c in wave16 mstable wave32-half wave64-period ot16 ot32 ot32-psi ot32-half ot64-early ot64 morstang
do
    dir="$out/$c"
    xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case "$c" \
        --archives "$archives" --exportRoot "$dir/ref"
    xvfb-run -a python -u "$ex/run_cuda.py" --case "$c" --exportRoot "$dir/warp"
    if ! python "$ex/validate_nd21_2d.py" "$dir/ref" "$dir/warp"; then
        # Keep the failed long-trajectory result and run its diagnostics.
        test "$c" = morstang && test -s "$dir/warp/comparison.json" || exit 1
    fi
done
for c in ot16 ot32 ot32-half ot64
do
    dir="$out/$c"
    xvfb-run -a python -u "$ex/run_cuda.py" --case "$c" --cleanSigma 0.3 \
        --exportRoot "$dir/constrained"
    python "$ex/validate_nd21_2d.py" "$dir/ref" "$dir/constrained"
done
xvfb-run -a python -u "$ex/nd21_2d_athena.py" --nx 128 \
    --executable "$athena" --exportRoot "$out/athena"
python "$ex/nd21_2d_scores.py" "$out" --athena "$out/athena/reference.npz"
python "$ex/nd21_2d_plot.py" "$out"
dir="$out/morstang"
xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case morstang \
    --perturbVelocity --archives "$archives" --exportRoot "$dir/ulp"
python "$ex/nd21_2d_sensitivity.py" "$dir"
python -u "$ex/replay_cuda.py" --reference "$dir/ref" \
    --output "$dir/replay-all.json"
```

The [reference driver](../examples/spmhd/nd21_2d_reference.py) compares
the original and traced Fortran builds byte for byte, including periodic
images. The [validator](../examples/spmhd/validate_nd21_2d.py) compares
only real particles, with minimum-image position differences and identical
output step indices. Active cleaning intentionally changes the trajectory.
It is tested against common initial conditions and separate physical scores.

The full vortex can fail strict pointwise comparison after many steps.
Keep its failed gates in the result. The [replay](../examples/spmhd/replay_cuda.py)
restores the accepted state, retained predictor rates, clock and output
index from each reference row before taking exactly one new step. It
tests the local update independently of accumulated trajectory error.
Add `--signed-output "$dir/signed.json"` to the replay command to
separate startup, zero-time bootstrap and physical updates. The
[streaming statistics](../examples/spmhd/signed_replay.py) use GPU
minus reference, with signed minimum-image displacements for positions.
Particle fields pool every label and step equally. Clocks contribute
once per step. The multiplicative projection is Σ(reference × error)
divided by Σ(reference²). A zero reference norm has no defined
projection. Signed means can cancel across particles or times.
The [sensitivity control](../examples/spmhd/nd21_2d_sensitivity.py)
uses a separate Fortran build. It shifts each initial in-plane velocity
component away from zero by one binary64 spacing, verifies the change
on the initial dump and compares both runs with the unmodified reference.

### Checking vortex sensitivity

Keep the strict result in `warp/comparison.json`. The optional control
pair below selects an independent late-time check for the nominal 128²
vortex. All other matrix cases keep their original criteria. Use the
same pinned release archives, the `ref` and `ulp` folders above and a
fresh export destination. Eight controls require about 7 GiB of storage
with raw dumps and movies. The control build changes only the initial velocity assignment.
The unmodified executable remains the reference.

```sh
xvfb-run -a python -u "$ex/nd21_2d_reference.py" --case morstang \
    --archives "$archives" --ensemble --exportRoot "$out/ensemble"
python "$ex/nd21_2d_spectra.py" --reference "$dir/ref" --candidate "$dir/warp" \
    --ensemble "$out/ensemble" --holdout "$dir/ulp" --output "$dir/spectra.json"
python "$ex/nd21_2d_envelope.py" --reference "$dir/ref" --candidate "$dir/warp" \
    --ensemble "$out/ensemble" --holdout "$dir/ulp" --replay "$dir/replay-all.json" \
    --output "$dir/envelope.json"
```

To include this check in a fresh [matrix](../examples/spmhd/matrix_cuda.py)
run, pass both `--vortexEnsemble "$out/ensemble"` and
`--vortexHoldout "$dir/ulp"` with `morstang`. The driver also runs the
910 isolated CUDA transitions and saves `replay.json` and `envelope.json`
under `morstang/`. Omit both options to use the ordinary strict mode. Each mode returns a nonzero status if any selected check fails.

The [scorer](../examples/spmhd/nd21_2d_envelope.py) checks the initial
dump against the actual one-spacing displacement of every in-plane
velocity. PCG64 seeds 1 through 8 select the direction independently per
particle and component, without enforcing reflections. The outward-only
control preserves reflections and is excluded from calibration.
Every distance is measured from the unmodified release. Use identical
public times. For the GPU run also check output step indices, the strict
startup, thermodynamic positivity and every restored transition with
the original clock and field tolerances.

For each of density, pressure and the in-plane velocity and magnetic
components, deposit volume-weighted primitive means on the existing
8 × 8 cloud-in-cell grid. Divide the mean absolute cell difference by
the initial reference grid RMS for the corresponding field. Separately
measure mass-weighted RMS particle displacement from original labels
with the unit-box minimum image. For each of these seven time series,
use both the trapezoidal time mean and sampled maximum over the 51
dumps from t = 0.5 through 1. The limits are the largest corresponding
summaries observed among the eight seeds. Both the holdout and GPU
trajectory must satisfy all 14 inclusive limits. These are empirical
checks with no simultaneous confidence guarantee. Leave-one-out scores
expose sensitivity to individual controls.

The endpoint diagnostic log(D(b)/D(a))/(b − a) measures finite-time
growth of a nonzero pair separation D. It is undefined at zero.
Perturbed trajectories sample particular directions and include
roundoff at subsequent steps. A maximal Lyapunov exponent would
require a separate tangent-space analysis.

The [spectral diagnostic](../examples/spmhd/nd21_2d_spectra.py) reuses
the same deposition and [spectra2D](../src/warpSPH/utils/turbulence.py).
It reports shell sums of velocity and magnetic fluctuations and relative
density power for 32² and 64² grids. Compare the sum of absolute shell
differences divided by the sum of reference power for 1 ≤ k ≤ N/4.
Velocity power uses volume-weighted velocity and omits density weighting.
These filter-dependent measurements do not set the acceptance limits.

For the [Alfvén test](https://academic.oup.com/mnras/article/364/2/384/1032730)
use n = (cos 30°, sin 30°). The positive velocity and magnetic perturbations
travel along −n, with phase θ = 2π(n·x + t). Compare
(Bz + i B⊥) exp(−iθ)/0.1 against 1 and repeat with velocity. Report RMS,
the modulus and angle of the mean complex mode and the scatter about it.
No phase shift is fitted.

For [Orszag–Tang scores](../examples/spmhd/nd21_2d_scores.py), evaluate
the periodic grid at the particles by bilinear interpolation and report
volume-weighted absolute errors. Also deposit both solutions onto an
8 × 8 grid by cloud-in-cell volume weighting. The comparison at t=0.5
uses an exact output time. Earlier times use recorded interpolation
brackets. The unmodified [Athena++ generator](https://github.com/PrincetonUniversity/athena/blob/5756e631ad52016aa6b8a27995c7cd955963a145/src/pgen/orszag_tang.cpp)
has a relative initial density offset of about 2e−9 from the release
constants and face-averaged fields. Its cell-centred divergence image is
distinct from the face-based constrained-transport constraint. Static
plots require SciPy and Matplotlib. Videos use VisPy.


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
