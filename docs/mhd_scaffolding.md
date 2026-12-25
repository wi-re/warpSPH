# MHD scaffolding and implementation contracts

The [SPMHD investigation](../SPMHD_PLAN.md) owns the experimental particle
formulation and its validation gates. The [driven turbulence plan](../DRIVEN_TURBULENCE_PLAN.md)
owns magnetic extensions to meshless fluxes and forcing. Both can use the
[independent continuum references](../scripts/_mhdReference.py).

## Matching NDSPMHD v2.1 on Brio–Wu

This isolated CPU FP64 benchmark targets the May 2015 release and
`MHD/test1-1.5Dbriowu-shock/mshk1.in`. Its companion `.shk` file defines
the two far states. [Price (2012)](https://arxiv.org/abs/1012.1885)
describes the numerical method and the initial code release. The executable
and input files pin the later implementation choices. In particular, the
paper's Figure 14 uses a 2D quintic calculation. The example here uses one
spatial coordinate, planar velocity and magnetic fields, and the cubic spline.
Keep it separate from the 2004 reproduction below.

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
xvfb-run -a python -u examples/spmhd/nd21_brio_wu.py \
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
The [warpSPH driver](../examples/spmhd/nd21_brio_wu.py) takes no reference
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
argument `--athena reference.npz` for an [independent comparison](#briowu-shock-tube).
Include scalar `gamma=2` and `mu=1` alongside the primitive arrays and time.

### Release choices and code ownership

* The [sampler](../src/warpSPH/sample/nd21.py) matches `setup_shockND.f90`.
  The nominal separation 0.000705 sets extended faces at ±0.50423.
  Filling the two halves yields 715 and 89 particles. Each mass equals
  the fitted left spacing. Initial u and By jump sharply. Density summation
  changes the pressure near the interface while preserving the assigned u.
* The [density operator](../src/warpSPH/modules/spmhd/nd21_density.py)
  uses Core's union of supports, reflected ghost rows and the release's
  4000 intervals in squared kernel radius. The independently tabulated
  radial derivative and decimal normalization matter for parity. The
  Newton iteration uses h = 1.2 m/ρ with tolerance 1e−4 and retains the
  h at which the converged sum was evaluated. `gradh` in a dump is 1/Ω.
* The [pair operator](../src/warpSPH/modules/spmhd/nd21.py) matches
  `ratesND_mhd.f90`. It evolves thermal energy and B directly. The global
  stress subtraction is the larger of 0.75 and the maximum of B²/2 − P.
  Its kinetic work has no paired thermal source. Viscosity acts on approach
  with a floor of 0.1. Conductivity and resistivity use coefficients 1 and
  0.5 in either direction. The magnetic signal is mean fast speed plus
  absolute normal velocity jump. This differs from the example in
  [Price (2012), Eq. 138](https://arxiv.org/pdf/1012.1885#page=35).
* The [state](../src/warpSPH/systems/nd21.py) distinguishes accepted
  values from retained predictor rates. The [leapfrog step](../src/warpSPH/schemes/experimental/nd21.py)
  predicts a full step, evaluates one fresh set of rates and corrects
  velocity, field, u, h and viscosity by the trapezoidal rule. Density
  stays at the predictor sum. The [clock](../src/warpSPH/modules/timestep/nd21.py)
  uses the release force and Courant constraints and clips to each
  scheduled output. The AV limit is recorded separately.

This fixture makes no claim about production performance, multidimensional
divergence cleaning or other NDSPMHD options. No registered scheme changes.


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

In [the sampler](../src/warpSPH/sample/nd21.py) the physical domain
extends past ±0.5 by the inflow travel distance and six nominal spacings.
Each buffer has three fixed particles at nominal resolution. Their
positions follow the closest interior row while their velocities remain
prescribed. [Density iteration](../src/warpSPH/modules/spmhd/nd21_density.py)
copies the parent density, h and Ω. For `ihvar=3` the Tóth corrector keeps
the iterated h. The [release stepper](../src/warpSPH/schemes/experimental/nd21.py)
also copies boundary primitives and rates at scheduled writes. Changing
the dump interval can therefore change the integration.

The [pair law](../src/warpSPH/modules/spmhd/nd21.py) uses all three
components. Write q = B/ρ and X = ρ dq/dt for the common induction sum,
including resistivity. The native rate is X/ρ for `imhd=1` and X + q dρ/dt
for `imhd=11`. Direct B uses the differentiable continuity rate where q
uses the newly summed density for field reconstruction. The discrete
updates need not give the same jump. The state stores the native variable
in `bx, by, bz`. Use `state.magneticField(config)`, `state.pressure(config)`
and `state.totalSpecificEnergy(config)` for physical quantities. The
legacy `p` and `specificEnergy` shortcuts assume the Brio–Wu deck.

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
            xvfb-run -a python -u "$ex/nd21_brio_wu.py" --case "$variant" --exportRoot "$folder/warp"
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


## Periodic multidimensional NDSPMHD

The shared [periodic solver](../src/warpSPH/schemes/experimental/nd21_2d.py)
uses two coordinates and three components of velocity and magnetic field.
It is an experimental CPU FP64 implementation in the MHD worktree. A
[configuration](../src/warpSPH/systems/nd21_2d.py) is paired with an
[independent sampler](../src/warpSPH/sample/nd21_2d.py). Use
`sampleND21(name, config)`, then `initializeND21(state, config)` and
`nd21Step(system, config)`. The example driver handles clocks, progress,
watchdogs, rendering, full histories and the long-run viewer adapter.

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
(`imagforce=6`). The [density module](../src/warpSPH/modules/spmhd/nd21_2d_density.py)
uses the Core periodic union of supports, the release's 4000-interval
tables in squared radius and separate grad-h corrections. The maximum
support must fit inside half the shorter box length. Native `state.b`
stores the evolved variable. Obtain the physical field with
`state.magneticField(config)`. Only the first two components of velocity
move the particles. The leapfrog retains the rates at the predictor.
Particle order is stable through periodic wraps.

### Magnetic divergence and cleaning

Let Gᵢ be ∇ᵢWᵢⱼ(hᵢ)/Ωᵢ. The [rates and diagnostics](../src/warpSPH/modules/spmhd/nd21_2d.py)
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
    xvfb-run -a python -u "$ex/nd21_2d.py" --case "$c" --exportRoot "$dir/warp"
    if ! python "$ex/validate_nd21_2d.py" "$dir/ref" "$dir/warp"; then
        # Keep the failed long-trajectory result and run its diagnostics.
        test "$c" = morstang && test -s "$dir/warp/comparison.json" || exit 1
    fi
done
for c in ot16 ot32 ot32-half ot64
do
    dir="$out/$c"
    xvfb-run -a python -u "$ex/nd21_2d.py" --case "$c" --cleanSigma 0.3 \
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
python -u "$ex/nd21_2d_replay.py" --case morstang --reference "$dir/ref" \
    --allSteps --output "$dir/replay-all.json"
```

The [reference driver](../examples/spmhd/nd21_2d_reference.py) compares
the original and traced Fortran builds byte for byte, including periodic
images. The [validator](../examples/spmhd/validate_nd21_2d.py) compares
only real particles, with minimum-image position differences and identical
output step indices. Active cleaning intentionally changes the trajectory.
It is tested against common initial conditions and separate physical scores.

The full vortex can fail strict pointwise comparison after many steps.
Keep its failed gates in the result. The [replay](../examples/spmhd/nd21_2d_replay.py)
restores the accepted state, retained predictor rates, clock and output
index from each reference row before taking exactly one new step. It
tests the local update independently of accumulated trajectory error.
The [sensitivity control](../examples/spmhd/nd21_2d_sensitivity.py)
uses a separate Fortran build. It shifts each initial in-plane velocity
component away from zero by one binary64 spacing, verifies the change
on the initial dump and compares both runs with the unmodified reference.
These diagnostics do not change the long-run pass criteria.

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


## Reproducing Price & Monaghan I

The [Paper I shock tube driver](../examples/spmhd/pm04_brio_wu.py) isolates the
method described in [Price & Monaghan (2004), §§3–7, Figures 2 and 3](https://doi.org/10.1111/j.1365-2966.2004.07345.x).
It runs in FP64 on the CPU. This historical one-dimensional method predates
the [Phantom formulation](https://arxiv.org/abs/1702.03930). It has no grad-h
correction, independent resistivity switch, divergence cleaning or normal
force subtraction. Its fixed normal field makes it unsuitable for assessing
multidimensional divergence control. The registered solvers are unchanged.

Use a checkout install with VisPy and ffmpeg. Only the offline extraction
step needs pypdf and NumPy and it can run in another environment. Obtain
the exact [arXiv vector PDF](https://arxiv.org/pdf/astro-ph/0310789).
The extractor checks its SHA-256 and reads the paths on pages 9 and 10. Use a
fresh directory for each trajectory. In a headless environment use
`xvfb-run -a` as shown here.

```sh
export warpSPHCore_PRECISION=float64
out=reports/spmhd/pm04-local
mkdir -p "$out"
curl -fL https://arxiv.org/pdf/astro-ph/0310789 -o "$out/paper.pdf"
python examples/spmhd/pm04_figure.py "$out/paper.pdf" "$out/figure.npz"
python examples/spmhd/pm04_figure.py "$out/paper.pdf" "$out/figure3.npz" --figure 3
xvfb-run -a python -u examples/spmhd/pm04_brio_wu.py \
    --figure "$out/figure.npz" --exportRoot "$out/nominal"
python examples/spmhd/validate_pm04.py "$out/nominal" "$out/figure.npz"
```

The archive selects the case. To run the Figure 3 switch-on shock with
the published settings, substitute `figure3.npz` and a fresh output directory.
The Figure 2 run misses the [declared profile gates](../SPMHD_PLAN.md#paper-i-reproduction-gates-declared-before-trajectories).
Figure 3 loses particle ordering before t = 0.15. A stopped run saves
`aborted_metrics.json` and `stopped.npz`. The validator returns nonzero on
a stopped run, a missed criterion or a mismatched setup.

Each completed movie overlays the paper's particle markers on its last
frame. The extractor calibrates the six panels with the major ticks and
finds 804 markers per field in Figure 2 and 800 in Figure 3. The separate
solid curves are Balsara's numerical solution and the
[Ryu & Jones switch-on solution](https://arxiv.org/pdf/astro-ph/9404074#page=20),
respectively. Comparison uses linear interpolation at 4096 cell centres
over [−0.45, 0.45]. Vertical reference segments are right-continuous.
The script reports mean and maximum absolute errors and, for equal counts,
same-index errors. The nominal profile gates divide by each published
marker range. Original x quantization is about 0.00036. The plotted data
cannot resolve sub-pixel differences.

### Running the diagnostic controls

Use `--halfCourant` or `--quarterCourant` for C = 0.4 or 0.2. The baseline
uses the printed d = ΔR/2 in (66), where ΔR is the nominal right spacing.
`--wideStart` uses d = ΔR and keeps the centred recurrence (67).
Alternatively `--midpointPlacement` changes only the recurrence, which
then misses (67) near the transition. The [later author setup](https://github.com/danieljprice/ndspmhd/blob/2795d57843ea5d7451187723c0f7e68b7084469e/src/setup_shock1DND_mhd2.f90#L152-L194)
motivates these separate controls. Its logistic branch uses the wider
scale, although that revision disables smoothing.

For example, run the Figure 3 control at three resolutions in sequence.
Use 402, 804 and 1608 with `figure.npz` and fresh directories for Figure 2.
The right face determines the actual particle count.

```sh
for n in 400 800 1600
do
    xvfb-run -a python -u examples/spmhd/pm04_brio_wu.py \
        --figure "$out/figure3.npz" --wideStart --halfCourant \
        --n "$n" --exportRoot "$out/switch-$n" || break
done
python examples/spmhd/validate_pm04.py "$out/switch-800" "$out/figure3.npz" \
    --diagnostic --refinement "$out/switch-400" "$out/switch-1600"
```

`--diagnostic` scores controls separately from a published setup.
`--refinement` also checks the physical budgets at each resolution and
requires decreasing mean absolute errors against the solid curve for
all six fields. Figure 3 accepts `--dissipation floor-0.1` or
`--dissipation constant-0.5` to isolate changes in K at fixed β = 1.
The validator measures the 90–10% width of the last downward By jump
and the standard deviation on [0.27, 0.32]. A broad shock can encroach on
this interval. Missing or ambiguous crossings leave the width undefined.

Run `python examples/spmhd/pm04_stability.py` for the frozen uniform
plateau analysis. It compares predicted and measured alternating-mode
forces, reports the actual right-hand spacing alternation and scans the
Fourier modes of the midpoint history update. The compression gate depends
on the perturbation direction. Projected growth estimates diagnose a
specific excitation and cannot certify nonlinear stability.

### Equation choices and source checks

* The [sampler](../src/warpSPH/sample/pm04.py) uses the logistic profile
  (66) for density, thermal energy and transverse field. The left spacing
  inferred from Figure 2 is 0.0007, with γ = 2 and Bx = 0.75. Figure 3
  uses 0.00075, γ = 5/3 and Bx = 1. Both start at rest with left
  (ρ, P, By) = (1, 1, 1). The right states are (0.125, 0.1, −1) and
  (0.2, 0.1, 0). Seed the first two positions half a spacing from the
  face and one spacing apart. Equation (67) sets each two-particle span.
  Use equal mass, initial h = 1.5 m/ρ, support 2h and μ = 1. Fix six
  particles per end.
* The [state](../src/warpSPH/systems/pm04.py) carries total specific
  energy, three-component velocity and field, density, smoothing radius
  and the single switch K. The [pair operator](../src/warpSPH/modules/spmhd/pm04.py)
  integrates (15), (17), (19) and (22), using the Core cubic spline and
  the mean of the two kernel values and derivatives (26–27). The x-only
  artificial stress (52–54) uses ε = 0.8 and exponent 5. The denominator
  in (53) averages both kernels evaluated at their own Δp/h = 2/3. The
  paper leaves that unequal-h detail implicit.
* Equations (46–51) give β = 1, decay coefficient 0.1, minimum K = 0.05
  and source multiplier log(4)/log((γ + 1)/(γ − 1)). Start K at its minimum. Apply the
  full relative-velocity dissipation (68–72) on approaching pairs. The
  final sentence of §7.1.4 reverses the sign stated in (60). With the
  radius directed from b to a, approach means a negative dot product.
* The magnetic term printed in (71) uses the normal component. For
  constant Bx it would contribute no energy exchange while (40) still
  diffuses transverse B. Use the transverse magnetic energy difference
  from (35) divided by twice μ times the mean density. Paired with (40),
  this gives the nonnegative magnetic heating of (37). See also
  [Price's thesis, §4.5.1](https://users.monash.edu/~dprice/pubs/thesis/price_PhD.pdf#page=108)
  and [NDSPMHD's transverse contribution](https://github.com/danieljprice/ndspmhd/blob/2795d57843ea5d7451187723c0f7e68b7084469e/src/ratesND_mhd.f90#L1310-L1445).
  The later code differs in switch and signal choices. Those choices have
  not been imported here.
* The [stepper](../src/warpSPH/schemes/experimental/pm04.py) evolves h
  with (25), predicts with the previous midpoint slope, then uses one
  fresh midpoint evaluation per corrector (55–58). Bootstrap the missing
  first slope at the initial state. The [Courant calculation](../src/warpSPH/modules/timestep/pm04.py)
  uses live accepted pairs, C = 0.8 and the endpoint cap. Core owns the
  neighbour lists. This exact history rule is local to Paper I and does
  not change any Butcher integrator or CRKSPH stage.
* The energy budget measures the mass sum of (54) on moving particles and
  the negative mass sum of the omitted fixed-end energy rates. Likewise
  the impulse is the negative of the omitted momentum update. Both use
  the same midpoint as the step. A small residual checks discrete
  accounting. The total physical energy can still change. The entropy
  diagnostic is the mass sum of log(P/ρ^γ).

## Running the periodic SPMHD examples

Use a checkout install of this branch, the Warp backend, VisPy and ffmpeg.
If a shared Python environment has an editable install from another
worktree, check `python -c 'import warpSPH; print(warpSPH.__file__)'`
first. The path must point into the checkout containing the examples.
From the repository root, set precision before the first import. For a headless
machine prefix each movie command with `xvfb-run -a`. Choose fresh output
directories. The scripts deliberately refuse to mix old and new frames.

| Question | Example | Check after the run |
| --- | --- | --- |
| Does the ideal solver propagate a transverse wave and damp a divergence seed? | [Periodic line](../examples/spmhd/periodic.py) | [Matched eight-run suite](../examples/spmhd/validate.py) |
| Can a prescribed background field support low-beta waves? | [Oblique fast and slow waves](#oblique-propagation) | [Amplitude, phase, drift and device parity](../examples/spmhd/validate_oblique.py) |
| Does a rotating equilibrium survive transport? | [Compact vortex](#transported-magnetic-vortex) | [Profile, volume and energy checks](../examples/spmhd/validate_vortex.py) |
| Do particles retain order across a shock fan? | [Brio–Wu tube](#briowu-shock-tube) | [Reference errors and minimum signed gap](../examples/spmhd/validate_brio_wu.py) |

The validators return a nonzero exit code on missed thresholds. Some
commands below deliberately reproduce failure controls. The
[plan](../SPMHD_PLAN.md) lists the expected results by formulation and
resolution.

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

By default these short CPU controls use the Integrators RK4 driver directly, like the
experimental acoustic core. They are outside the registered solver roster.
Each emits step, time, timestep and maximum speed, a VisPy movie and
`metrics.json` with initial and final budgets. Runtime covers the stepping
loop including progress and drawing, excluding setup and final encoding.
Use `--dt-max` to lower the CFL ceiling. The solver recomputes the bound
on the initial and every accepted state. The two-dimensional examples also support whole-step CUDA replay.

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

### Equilibrium reference and energy

A uniform background stress has zero continuum divergence. Its symmetric
particle sum need not vanish when particles move off a lattice. The
[initial force comparison](../examples/spmhd/oblique_stage.py) holds
positions and densities fixed and splits pressure, magnetic pressure,
tension and monopole subtraction into the displaced uniform background
and perturbation contributions. It also compares a constant tensor shift
and geometric weights at that instant. Use `--aligned-stiffness` for an
independent centered displacement derivative along a guide field.

[Price & Monaghan III §4.1](https://arxiv.org/abs/astro-ph/0509083)
discuss subtraction of a constant magnetic dyad. The following experimental
variant instead pairs the existing induction and thermal work with a
modified energy. Prescribe spatially and temporally constant P₀ and B₀.
Let b = B − B₀ and define the specific energy and stress by

```text
e' = |v|²/2 + u + P₀/rho + (|b|² + phi²)/(2 mu rho)
S' = b ⊗ B / mu − [P − P₀ + b·(B − b/2)/mu] I.
```

To check the pairing, use Dρ/Dt = −ρ trace(L) and DB/Dt = L B − B trace(L)
for ideal motion. Differentiating u + P₀/ρ + |b|²/(2 mu ρ) gives S':L/ρ.
The symmetric stress sum cancels that work in the mass-weighted kinetic
energy rate. For uniform references the continuum divergence differs from
the original by −B₀ div(B)/mu, which vanishes for a solenoidal field.
The dyad is generally asymmetric. Linear momentum is paired, but no
angular-momentum guarantee follows. Discrete physical and modified energies
can drift differently. Always compare both, including the cleaning reservoir
and damping loss when present. Zero references recover the original equations.

Use `--reference-stress magnetic` for the prescribed uniform field,
`gas` for P₀ = 1, `full` for both and `none` for the baseline. The experiment
requires xi = 0 with a nonzero reference. Reference values are fixed from
the problem definition before stepping. Do not estimate B₀ or P₀ from a
moving distribution. Removing the entire pressure background can weaken
restoring forces at short wavelengths. This option is for controlled
equilibria with a known background.

```sh
python examples/spmhd/oblique.py slow --nx 64 --reference-stress magnetic --cuda-graph --export-root reports/mag64
python examples/spmhd/oblique.py slow --nx 128 --reference-stress magnetic --cuda-graph --export-root reports/mag128
python examples/spmhd/validate_oblique.py reports/mag64 reports/mag128
```

The optional CUDA path uses the repository's
[GraphedIntegratorStep](../src/warpSPH/utils/cudaGraph.py). Each attempted
replay covers four fresh RK4 stages and the accepted-state density refresh.
The live device timestep, extrema and finite-state flag share the deferred
Verlet decision read. A stale list causes a discarded replay and eager
retry. The first valid replay is compared bitwise to the eager step. Check
`cudaGraph` counts and capture cost, including fallback steps. To compare
a CUDA directory against a matched CPU run, pass the CUDA directory first
to `validate_oblique.py` with `--compare-cpu CPU_DIRECTORY`. Use a fixed
model throughout a capture.

### Transported magnetic vortex

The [vortex sampler](../src/warpSPH/sample/spmhdVortex.py) uses the radial
balance of [Balsara, §VI](https://arxiv.org/abs/astro-ph/0308249). The paper's
Gaussian is replaced by compact rotation on a periodic unit square.
Measure (x,y) from the moving center with minimum-image wrapping and put

```text
w = A max(1 − r²/R², 0)⁴ (−y, x, 0)
B = w,   v = (boost, 0, 0) + w,   P = 1 − |B|²/2.
```

Here rho = mu = 1 and gamma = 5/3. The peak speed is 0.2 at R/3 with R = 0.3.
The divergence of w is zero, pressure plus magnetic pressure is constant,
and tension supplies the centripetal acceleration. The initial profile
therefore translates without changing shape. The reference at t = 1 uses
the current positions. The velocity and field errors are volume-weighted
RMS relative to the exact swirl and field, after removing the imposed
boost. Both divergence diagnostics use half the kernel support and the
continuum peak field so the normalization is finite outside the vortex.

```sh
python examples/spmhd/vortex.py --nx 64 --cuda-graph --export-root reports/v64
python examples/spmhd/vortex.py --nx 128 --cuda-graph --export-root reports/v128
python examples/spmhd/vortex.py --nx 64 --cuda-graph --verlet-scale 2 --export-root reports/wider
python examples/spmhd/validate_vortex.py reports/v64 reports/v128 --buffer reports/wider
```

The unmodified scheme is a failure control. Repeat both resolutions with
`--reference-stress gas` or `--fixed-volume` and fresh directories.
For independent time and frame checks pass `--dt-max` equal to half the
fine run's `firstDt`, then run a separate `--boost 0` case with the
original cap. Supply these directories to the validator with `--half-dt`
and `--rest`. Omit `--cuda-graph` throughout for CPU. Use the same
kernel in a resolution comparison. In 2D `--kernel wendland2` uses
7(1−q)⁴(1+4q)/(πH²) inside the compact radius H = 4 dx, q = r/H.
The standard-deviation widths differ at equal support (Dehnen & Aly,
Table 1). Each kernel gets its own lattice mass calibration.

Each saved vortex sample also reports a spectrum of the velocity error
on the **initial particle labels**. Subtract the exact velocity at current
positions, restore original UID order and transform on the original square
lattice. `labelHighErrorFraction` is the share of squared error at radial
wavenumber ≥ nx/4 cycles per box. This corresponds to at most four initial
spacings. `labelHighErrorRMS` and `labelSmoothErrorRMS` are absolute
amplitudes with equal mass weights. The two Nyquist axes and checkerboard
are individual bins within the high band for even nx. The Parseval residual
compares total spectral power to the mean squared error in particle space.
These label coordinates follow the fluid. They do not measure a physical
wavelength on the deformed cloud.

### Fixed-volume experiment

This local extension of the [variational SPH work pairing](https://arxiv.org/abs/astro-ph/0310790)
is restricted to ideal periodic motion. In ordinary summation SPH, subtracting
constant pressure P₀ from the force changes the conserved energy by
P₀ Σm/ρ. Test whether a constant volume sum avoids that cost.
With raw summation density rᵢ, raw volumes wᵢ = mᵢ/rᵢ and prescribed mean
density `volumeDensity`, set V* = Σm / volumeDensity. Define

```text
a = Σw / V*,    ρᵢ = a rᵢ,    Vᵢ = wᵢ / a,    <f> = Σwᵢ fᵢ / Σw.
```

Recompute a at every stage and on the accepted state. Use mean density
one for the vortex to preserve its initial calibrated volume. The raw
velocity gradient L is the mass-weighted difference sum divided by rᵢ.
Write d = trace(L), D = d − <d>, M = |B|²/(2 mu). Then

```text
ρ̇ = −ρ D,     u̇ = −P D/ρ,     q̇ = L q − <d> q,
Ḃ = L B − d B,               S_eff = S + <P − M> I.
```

The physical field derivative is unchanged at fixed geometry and B.
Differentiating the internal and magnetic energies gives the global rate
Σ Vᵢ [Sᵢ:Lᵢ + (Pᵢ − Mᵢ)<d>] = Σ Vᵢ S_eff,ᵢ:Lᵢ. Multiply the symmetric
acceleration evaluated with normalized densities by a to cancel this
work, since L has the raw density denominator. Pair momentum and ideal
entropy are retained. This nonlocal constraint does not impose a
partition of unity near each particle or eliminate divergence error.
The mean field, both divergence estimates, volume sum and physical energy
remain separate checks. This mode cannot be combined with a prescribed
stress reference, tensile subtraction, cleaning or dissipation.

For a partial constraint, `--volume-exponent 0.96` sets χ = 0.96.
Replace a by (Σw / V*)^χ and multiply both mean subtractions by χ.
Thus ΣV = (Σw)^(1−χ) (V*)^χ. Differentiating this scale gives the
same induction cancellation and physical work pairing. Only the full
constraint (χ = 1) conserves the volume sum by construction. Omit all
three switches for the baseline.

To check the fine-resolution trend, add a matched 256² directory via
`--refined` to the 64² and 128² vortex comparison. To test the local
lattice mechanism separately, run the static FP64 diagnostic.

```sh
python examples/spmhd/vortex_lattice.py --nx 64 128 256 --output reports/nyquist.jsonl
```

It samples the two axial Nyquist modes and the checkerboard, each with two
in-plane displacements. At exact alternating parity, the odd gradient
cancels in the first-order density and induction sums. For a uniform
unit-density patch with peak field along x, the restoring matrix is

    K = −S_eff D,     D = 2 Σ_j m_j [1 − cos(k·r_ij)] Hessian(W_ij).

The code compares an independent radial Hessian sum with the measured
change of the actual stage force. A negative eigenvalue of K predicts
exponential growth of that frozen mode. The pressure offset is taken from
the full vortex at startup. These samples do not test intermediate angles,
a deformed lattice, the full spectrum or stability of the evolving vortex.
For the distinction between attractive stress and kernel pairing see
[Dehnen & Aly](https://arxiv.org/abs/1204.2471).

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

Set `--resistivity-signal transverse` to replace c̄ **only in K** with
|(v_i − v_j) × e|. The same signal enters the heat and frozen damping
bound. This is the signal from [Price et al., eq. 185](https://users.monash.edu.au/~dprice/pubs/preprints/phantom-accepted.pdf#page=23).
The local operator retains 1/ρ̄² to isolate this change. The Phantom form
in [Wurster et al., eq. 7](https://arxiv.org/abs/1706.07721) instead
averages two density-weighted gradients. The transverse signal reduces
dissipation in smooth flow but vanishes for a stationary magnetic jump
and for purely normal relative motion. `fast` selects the original signal.

### Artificial thermal conductivity

Set `--alpha-conductivity 1` on the tube to add [Price (2008), eqs.
28–33](https://arxiv.org/abs/0709.2772). The default is zero. The existing
[conductivity operator](../src/warpSPH/modules/dissipation/wp_conductivity.py)
uses the current stage's gas pressure. Up to the shared denominator
regularizations the contribution to Du_i/Dt is

    sum_j αU R sqrt(|P_i − P_j|/ρ̄) (u_j − u_i).

The wrapper doubles the public coefficient to cancel the shared operator's
factor of 1/2. This exchange conserves mass-weighted thermal energy on
reciprocal lists. It leaves acceleration and induction unchanged at fixed
state. Include twice the row sum of the positive coefficients above in
the frozen timestep bound. This bound drops the positive regularizations
and does not bound derivatives of the signal speed. The three damping
row sums are reduced on device.

The switch responds to **gas** pressure. It can transfer heat even when a
magnetic jump balances the gas pressure and total pressure is uniform.
A test of a purely hydrodynamic contact cannot rule out this failure mode.
There is no physical heat diffusivity or field-aligned transport here.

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

The example selects xi = 1, sigma = 0.2, unit viscosity and resistivity,
and zero artificial thermal conductivity. Use `--no-cleaning` to remove
the cleaning subsystem. Set viscosity and resistivity to zero to remove
pair dissipation, then enable viscosity alone, then both. The script saves the sorted final
profile in `profile.npz`. It measures the minimum signed spacing in original
particle order throughout the trajectory, before sorting.

The tube records `firstOrderViolation` and `minimumGap` with the initial
particle IDs and masses, positions relative to both transitions, and a
four-particle neighborhood. The first violation includes the preceding
accepted sample and all tied pairs. The event is bracketed between accepted
states. A sorted profile alone cannot identify a crossing.

Pass `--save-crossing` to write `crossing.npz` in the export directory
if a crossing occurs. It contains all particles at the **preceding**
accepted step, the simultaneous crossing labels and the model inputs.
Use the same precision for the offline force comparison.

```sh
python examples/spmhd/brio_wu.py --nx 512 --dt-max 0.0000625 --alpha-conductivity 1 \
    --resistivity-signal transverse --save-crossing --export-root reports/first-crossing
python examples/spmhd/brio_wu_crossing.py reports/first-crossing/crossing.npz
```

For a kernel sensitivity check, `--kernel wendland2` selects Core's
one-dimensional Wendland C2 instead of `cubic`. Both use R = 4 dx and
the same timestep conventions. The variance and lattice calibration
differ. For q = |r|/R < 1 the C2 weight is 5 (1−q)³ (1+3q)/(4R),
as in [Dehnen & Aly, Table 1](https://arxiv.org/abs/1204.2471) and
Spheral's `WendlandC2KernelInline.hh`. Its 1D mass factor at this R
is 1024/1025. The validator rejects mismatched kernels or signals.

To separate support sampling from time resolution, the tube accepts
`--support-dx` (default 4). A [joint-limit](https://arxiv.org/abs/1410.4222)
control uses R/dx = 4 sqrt(nx/256). At nx = 512 pass
`--support-dx 5.656854249492381` and compare with the 256 run using
`validate_brio_wu.py COARSE FINE --sqrt-support`. The option enforces
successive doublings along that path. The ordinary validator requires
matching support in dx. Check the minimum over **all** signed gaps as
well as the first two light particles near the central and periodic jumps.
The closing pair can change when support changes.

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

To probe heat exchange at the contact, add `--alpha-conductivity 1`
and optionally `--resistivity-signal transverse` to each run. Repeat with
`--nx 512 --dt-max 0.0000625` and compare 256 with 512 as well. The first
crossing can occur after the 256 run ends in units of the initial spacing.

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
