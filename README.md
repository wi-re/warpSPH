# warpSPH

*(formerly `compressibleSPH`; the SPH core previously hosted at this URL now lives at
[`wi-re/warpSPHCore`](https://github.com/wi-re/warpSPHCore))*

![](examples/compressible/14-triplePoint/outputs/14-Triple_Point_equal_mass.gif)

A GPU-oriented Python package for Smoothed Particle Hydrodynamics experiments,
built on [NVIDIA Warp](https://github.com/NVIDIA/warp) and PyTorch. The solver families share the runner and numerical infrastructure.

| family | schemes | typical cases |
|---|---|---|
| compressible SPH | `Monaghan`, `CompSPH`, `CRKSPH`, `PESPH`, `GSPH` | shock tubes, moving pistons, blast waves, flow around obstacles |
| meshless finite mass and volume | `MFM`, `MFV` | gas dynamics, experimental reflected walls |
| magnetic benchmarks (Warp CUDA) | `SPMHD` | [shock tubes, Orszag–Tang, current sheets and periodic waves](docs/mhd_scaffolding.md#running-a-magnetic-case) |
| weakly compressible | `deltaSPH` | free surfaces, dam breaks, channel flow |
| incompressible | `dfsph`, `dfsphPredictor`, `dfsphShift`, `iisph` | Taylor-Green, decaying turbulence |

Everything a run needs — configuration, geometry, the step loop, export,
plotting, video encoding — is shared, so a *case* is only the physics that
distinguishes it: how the geometry is built, what the initial conditions are,
and what to measure.

**This repository is the frontend.** The kernels, neighbour search and data
types live in [`warpSPHCore`](https://github.com/wi-re/warpSPHCore), the time
integrators in [`warpSPHIntegrators`](https://github.com/wi-re/warpSPHIntegrators),
and the visualisation in [`warpSPHPlotting`](https://github.com/wi-re/warpSPHPlotting).

## New in 0.8.1

- **Compressible walls.** Sampled walls remain the default where supported.
  Selected ideal-gas cases can opt into free-slip reflected walls
  for 1D intervals and selected 2D boxes, discs and convex polygon obstacles.
  The experimental path covers CRKSPH, CompSPH, Monaghan, PESPH, GSPH, MFM
  and MFV. Moving pistons exchange energy with the gas through wall work.
  Gas particles can still cross curved surfaces and corners. Use isolated
  obstacles with room for reflected neighbors. [Cases, scheme requirements and a sampled/reflected wedge example](docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair)
- **Conservative reproducing kernel SPH (CRKSPH).** Corrected kernels
  account for irregular particle spacing. Compatible work couples the
  momentum and internal energy updates. Set `solver.commonDefaults: true` for shared
  support settings, fresh midpoint stages and an adaptive step limited by acoustic
  and relative-motion signals. [Configuration and Sod example](docs/CONFIGURATION.md#shared-crksph-settings)
- **Analytic element walls.** The optional `warpSPHBoundaries` package evaluates
  interactions for planar triangle area meshes, polygon edges and discs.
  Selected δ⁺-SPH operators use the shared rigid-body roster and report wall
  loads. The periodic cylinder array offers a sampled/element comparison.
  Free-surface and wake qualification remain open.
  [Boundary interface](https://github.com/wi-re/warpSPHBoundaries/blob/37f54306ee8db6e9ae5dfc37f92c864f6bbbaa96/docs/discretization-interface.md) · [Cylinder-array case](src/warpSPH/cases/wallBounded/stokesArray.py)
- **SPMHD benchmarks on Warp CUDA.** Registered NDSPMHD and Phantom presets
  cover magnetic shock tubes, Orszag–Tang, current sheets and periodic
  waves. [Presets and supported runtime](docs/mhd_scaffolding.md#running-a-magnetic-case)
- **Driven 2D compressible turbulence.** The periodic ideal-gas case uses
  reproducible Fourier forcing and supports finite-time thermal relaxation
  or adiabatic flow. Validation covers developing flow. Stationary
  statistics remain open. [Configuration and validation scope](docs/driven_turbulence.md)

---

## Contents

- [Install](#install) · [Try a shock hitting a wedge](#try-a-shock-hitting-a-wedge)
- [Container images and optional Remote companion](containers/README.md)
- [Staged Isambard Slurm checks and SSH retrieval](scripts/isambard/README.md)
- [Quick start](#quick-start)
- [Running cases](#running-cases) — the CLI, config files, output, plots, reports,
  [watching a run](#watching-a-run) (velocity alarm, stall watchdogs)
- [The cases](#the-cases) — what ships, and which example each came from
- [Writing a case](#writing-a-case)
- [From Python and notebooks](#from-python-and-notebooks)
- [Configuration reference](#configuration-reference)
- [Package layout](#package-layout)
- [Tests](#tests)
- [Classic-fluid comparison baseline](docs/fluid_matrix/README.md) — preserved
  eight-scheme results, rankings, failure evidence and raw-data archive
- [Compressible comparison matrix](docs/compressible_matrix/README.md) — fixed-resolution
  case/method selection, retained attempts, parameter trials and quality/cost figures
- [Driven 2D compressible turbulence](docs/driven_turbulence.md) — Fourier OU forcing,
  explicit finite-time thermal relaxation and developing-flow validation
- [Driven compressible turbulence roadmap](DRIVEN_TURBULENCE_PLAN.md) —
  2D setup studies, local/HPC feasibility, thermal convection and later MHD
- [Contributing](CONTRIBUTING.md) — dev setup, nbstripout, what to run before committing
- [Plans](PLANS.md) — which plan is active, priorities, per-plan progress markers
- [Gallery](#gallery)
- [Precision, and other things that bite](#precision-and-other-things-that-bite)

---

## Install

The stack requires Python 3.11 or newer and PyTorch 2.10 or newer.
Use the source revisions below for the new wall capabilities.

For warpSPH 0.8.1, put the checkouts under a common parent, activate the
Python environment and install from that directory.

| Dependency checkout | Source revision |
| --- | --- |
| [warpSPHCore](https://github.com/wi-re/warpSPHCore) | `710d0a3b72296733f191e8e377f3d692d2d47519` |
| [warpSPHIntegrators](https://github.com/wi-re/warpSPHIntegrators) | `151a5d95f9a23a2cd9f7591de46eee7de5193bf1` |
| [warpSPHPlotting](https://github.com/wi-re/warpSPHPlotting) | `d491b4fa91e56db6cded35e5eaaa4e0cfd4cd3d9` |
| [warpSPHBoundaries](https://github.com/wi-re/warpSPHBoundaries) for optional element walls (0.2.1) | `37f54306ee8db6e9ae5dfc37f92c864f6bbbaa96` |

```bash
python -m pip install -e "./warpSPHCore[warp]" -e ./warpSPHIntegrators \
    -e ./warpSPHPlotting -e "./warpSPH[warp]"
# Include this optional package for analytic walls and the reflected wedge below.
python -m pip install -e ./warpSPHBoundaries
```

For development, use `./warpSPH[warp,dev]` for the frontend argument in the same
command. See the [contributor setup](CONTRIBUTING.md#setting-up), [native installation
and qualification](docs/native_installation.md), or [container build
instructions](containers/README.md) for the corresponding workflows.

### Try a shock hitting a wedge

From the warpSPH checkout, compare the same initial gas and triangular
obstacle with sampled particles and reflected analytic walls. These short
CUDA runs check setup and stepping. Follow the [paired demo](docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair)
to run through impact and record both videos.

```bash
for wall in sampled reflected; do
    python -m warpSPHRun sodCylinder --scheme CRKSPH --obstacleShape polygon \
        --wallRepresentation "$wall" --supportMode KernelMeanSymmetric \
        --device cuda:0 --precision float32 --nSteps 2 --no-plot --no-video
done
```

### Verify an installation

Build and install local wheels in a fresh environment outside the checkout.
Set `stack` to the directory containing the matching release checkouts.

```bash
stack=/absolute/path/to/warp-sph-stack
verify_dir=$(mktemp -d)
python3.13 -m venv "$verify_dir/venv"
source "$verify_dir/venv/bin/activate"
unset PYTHONPATH
cd "$verify_dir"
python -m pip install "$stack/warpSPHCore[warp]" "$stack/warpSPHIntegrators" \
    "$stack/warpSPHPlotting" "$stack/warpSPH[warp]"
python -m pip check
```

For element-wall setup, install the optional pinned wheel from local source
with `python -m pip install "$stack/warpSPHBoundaries"` and rerun
`python -m pip check`. Element support depends on the selected scheme and roster.

Check the catalogue and the default and overridden precision in the copied
[Sod configuration](examples/configuration/sod.yaml) without stepping.

```bash
cp "$stack/warpSPH/examples/configuration/sod.yaml" ./sod.yaml
warpsph-run --configurationCatalogue case-catalogue.json
warpsph-run --config ./sod.yaml --device cpu --checkConfig --saveResolvedConfig sod-resolved.json
warpsph-run --config ./sod.yaml --device cpu --checkConfig --precision float64 --nx 80 \
    --saveResolvedConfig sod-override.json
```

The resolved files should show FP32 with nx 400 and FP64 with nx 80,
respectively, including the locked Core precision.

On a CUDA host with VisPy and `ffmpeg`, exercise the installed runner and HDF5
export with this deterministic six-step periodic Taylor–Green fixture.

```bash
out=$(mktemp -d)
warpsph-run tgv-wc --device cuda:0 --precision float32 --nx 16 --nSteps 6 \
    --tLimit 0.006 --targetDt 0.001 --shuffleIters 0 --plot --video --plotBackend vispy \
    --plotInterval 1 --no-show --progress --store --storeMode trajectory \
    --exportInterval 0.001 --velocityAlarmPlotInterval 1 --stallProgress 0.001 \
    --exportRoot "$out"
```

Check for 256 particles at six increasing frame times through about 0.006 s,
finite fields in `trajectory.h5` and a VisPy video. These checks cover the named
CPU setup and CUDA trajectory. The installed `sloshingTank` case includes the
prescribed motion for the sloshing-tank benchmark (SPHERIC Test Case 10).
`warpsph-run sloshingTank` uses it by default. See the
[sloshing-tank example](examples/sloshingTank/README.md) for motion overrides,
Sensor 1 diagnostics and comparison with the measured record.

## Quick start

```bash
warpsph-run --help                   # list registered cases and exit successfully
warpsph-run sod --help               # options for the Sod shock tube
warpsph-run kelvinHelmholtz --help     # options for Kelvin–Helmholtz
```

Use `--help` for listing: the bare command also prints the catalogue but
returns status 2 because no case was supplied. The [monitored quick
verification](#verify-an-installation) shows the normal simulation command.

Example scripts such as [Kelvin–Helmholtz](examples/compressible/12-kelvin-helmholtz.py)
pin the settings used by their notebooks. A simulation reports its effective
setup before stepping, followed by the result:

```
------------------------------------------------------------------------------
  warpSPH | kelvinHelmholtz
  Kelvin-Helmholtz instability (2D), compressible SPH.
------------------------------------------------------------------------------
  scheme      CRKSPH (CompressibleSPHScheme) | solver crkSPH_step
  device      cuda:0 (NVIDIA GeForce RTX 3090) | float32
  particles   65,536 | dim 2 | nx 256
  domain      [0, 0] to [1, 1]  periodic
  kernel      B7 | n_h 4 | targetNeighbors 50.3
  integrator  rungeKutta2 | support KernelMeanSymmetric
  timestep    dt 0.000389 | adaptive, cfl 0.3
  duration    10,282 steps to t = 4
  output      export/12-kelvinHelmholtz
              frames every 1 steps (vispy)
------------------------------------------------------------------------------
```

---

## Running cases

All 16 compressible-family cases, Taylor–Green WCSPH/ACSPH and random flow
support the versioned YAML/JSON configuration interface: documented case parameters, solver-specific numerical
overrides, validation without stepping, and resolved run manifests. See
[Configuring simulations](docs/CONFIGURATION.md) and the runnable files in
[`examples/configuration/`](examples/configuration). Existing Python calls,
flat `CaseSpec` files and case flags remain supported.

A case is run through a shared runner rather than per-script boilerplate. Every
flag below is a field of `CaseSpec`, so a run is fully described by a file as
well as by a command line.

### The CLI

```bash
warpsph-run <case> [flags]                  # the console script
python -m warpSPH.cases.compressible.sod [flags]         # the same case, as a module
python examples/compressible/01-sod/sod_1d.py [flags]
```

`warpsph-run` with no case name lists everything with its description, and
`warpsph-run <case> --help` describes every flag at that case's own defaults —
including, for the enum-valued ones (`--kernel`, `--supportMode`,
`--gradientMode`, `--laplacianMode`, `--samplingScheme`, `--integrationScheme`),
the accepted values read straight off the enums. Every boolean flag has a
`--no-` twin, listed beside it, so a `true` in a config file stays overridable
from the command line.

`warpsph-run --precision float64 ...` works because the CLI selects the precision
*before* `warpSPH` is imported. The other two entry points import `warpSPH`
first and are stuck with whatever is already active — see
[Precision](#precision-and-other-things-that-bite).

### Comparing solvers

`--scheme` picks the solver, so the same case can be run against every scheme in
its family and the results compared directly:

```bash
for solver in Monaghan CompSPH CRKSPH; do
  warpsph-run sod --scheme $solver --store --caseName sod-$solver
done
```

`warpsph-run <case> --help` lists the valid names and the case's own default.
The banner names the step function that was actually selected
(`solver compressibleSPH_Monaghan`), so a comparison cannot quietly run the same
solver twice.

The three compressible solvers differ in what they conserve — over a 20-step Sod
run, CompSPH holds total energy to **exactly** zero drift by construction, CRKSPH
to ~5e-6, and Monaghan to ~1e-3, the last because its artificial viscosity and
conductivity are dissipative by design. `tests/test_physics.py` pins all three.

### Config files and sweeps

```bash
warpsph-run tgv --config examples/sweeps/tgv_nu.yaml --nx 128
warpsph-run sod --saveConfig resolved.yaml           # write the resolved spec out
```

Precedence, lowest to highest: `CaseSpec` defaults → the case's own defaults →
the `--config` file → explicit CLI flags. That works because every generated flag
defaults to "not passed", so a `true` in a config file is still overridable from
the command line. Unknown keys raise rather than being silently ignored, so a
typo in a sweep file fails loudly. See [examples/sweeps/](examples/sweeps).

Case-specific knobs live under a `params:` block; list- and dict-valued ones
(shock regions, a gravity vector) are settable from a config file only, since
they have no sensible flag form.

### Output

`--store` writes state, `--plot` writes frames, `--video` encodes them:

```
export/<caseName>_<YYYY-MM-DD_HH-MM-SS>/
  caseSpec.json         the fully resolved spec, so a run can be reproduced
  config.json           the simulation and scheme configuration
  trajectory/           one .h5 per stored step   (storeMode: states, the default)
  trajectory.h5         one growing file          (storeMode: trajectory)
  images/frame_*.png    plot frames
  output.mp4, out.gif   if --video and ffmpeg is present
```

Each run gets its own timestamped folder, so re-running a case accumulates
results instead of overwriting the previous one. To pick a run back up without
knowing its exact name:

```python
from warpSPH.io import latestExportPath, findExportRuns

path = latestExportPath('01-sodShockTube')   # newest run of that case
runs = findExportRuns('01-sodShockTube')     # all of them, oldest first
```

Set `WARPSPH_EXPORT_TIMESTAMP=0` (or pass `timestamped=False` to `prepExport`)
for the old flat `export/<caseName>/` layout. An occupied flat directory is
reused with a warning. Video encoding and the completion frame count use the
frames written by the current run. Existing files can still be overwritten
at matching names. `latestExportPath` falls back to the flat layout when
there are no timestamped runs.

`--exportRoot` (or `$WARPSPH_EXPORT_ROOT`) moves the whole tree; it defaults to
`export/`.

When storing a trajectory, `--exportInterval` sets a positive simulated-time
grid anchored at t=0. The file records the first accepted state of the run or
resumed segment, the first accepted state at or after each target time, and
the successful final accepted state. A step that crosses multiple targets
produces one frame at its actual accepted time. The initial or resume state
remains in static metadata. Read the `times/` datasets for frame times, and
keep using absolute step IDs for frame names. Remote's legacy explicit
every-N-steps override keeps its absolute zero-based modulo schedule. The
`exportCadence` attribute identifies the schedule used.

### Plots

`--plot` opens a live, updating window *and* writes the frames. The rendering
backend is chosen by dimension — **vispy for 2D, matplotlib for 1D** — because a
matplotlib scatter of a large 2D particle set costs more per frame than the
physics step it is drawing. Measured on a 16k-particle Kelvin-Helmholtz run,
6 frames: matplotlib spent 19.97 s plotting against 1.65 s of physics; vispy
brings that to 3.97 s.

| flag | effect |
|---|---|
| `--plot` | draw, and write `frame_NNNNN.png` under the export directory |
| `--plotBackend` | `matplotlib`, `vispy` or `pyVista`; default is by dimension |
| `--plotInterval` | steps between redraws |
| `--no-show` | keep the frames, skip the window |
| `--no-holdPlot` | do not block on the final figure when the run ends |

A vispy canvas that cannot start — no GL context over ssh, or in a container —
falls back to matplotlib with a message rather than taking the run down. The
example scripts pass `--plot` for you, since an example is meant to be watched;
`--no-plot` turns it off.

### What a run prints

The **banner** goes out once setup is finished and `dt` is resolved, so it shows
what will actually run rather than what was asked for. The **report** closes the
run:

```
------------------------------------------------------------------------------
  kelvinHelmholtz finished in 3m 12s
------------------------------------------------------------------------------
  steps       2,564 | t = 4 | final dt 0.001557
  integrator  mean 41.2 ms | min 38.1 | max 248.2 | 1m 45s timed integration (55% of wall)
  other wall  1m 27s (setup, hooks, diagnostics, reporting and output)
  diagnostics                     initial        final          min          max
              kineticEnergy       0.15942      0.09318      0.09318      0.15945
              totalEnergy          3.9094       3.9094       3.9094       3.9094
  output      export/12-kelvinHelmholtz
              6 state files | 2564 frames (vispy)
------------------------------------------------------------------------------
```

This exists for the unattended run: coming back to a finished terminal should
answer "did it work, and did it stay sane" without re-reading the scrollback.
Diagnostics show min/max as well as initial/final, because an excursion that
recovered before the end is invisible in the final value alone; the file counts
are read off disk rather than inferred from the configured intervals.

A diverged run says so in the header, warns that the numbers are unusable, **and
exits non-zero**, so a shell script can tell.

`--quiet` / `-q` suppresses banner, report and progress bar (and warp's
per-module load logging). The progress bar is on only when a terminal is
watching — redirected to a file it would bury the report under carriage returns
— and `--progress` forces it back on, also under `--quiet` (no banner, rows
still streaming: what the probe scripts use). The row is redrawn at most ~10
times a second, paced from the end of each redraw; mid-run messages (stop
reasons, the velocity alarm) are written above the bar on a line of their own.
Progress formats already-collected scalar values without querying device memory
or flushing allocator caches. CUDA runs show Torch peak allocated/reserved memory
once in the final report; the viewer also provides process-memory telemetry.
Frame garbage collection keeps its memory-growth thresholds and reads aggregate
allocator counters without flattening historical CUDA graph-pool statistics.

### Watching a run

A run that goes wrong without going non-finite used to look healthy: one
runaway particle at 1e5 m/s pins the global CFL `dt` at its floor, simulated
time stops advancing, and the run reports `diverged=False` after hours. Two
kinds of guard exist, and they do different things:

| Guard | Fields / flags | Does |
|---|---|---|
| **Velocity alarm** (`runner/velocityAlarm.py`) | `velocityAlarmFactor` (default **100**), `velocityScale` | **Flags, never stops** (unless asked, below): when `max \|v\|` exceeds the factor × the expected velocity it prints a `[warpSPH] VELOCITY ALARM raised …` line naming the fastest particle (index, uid, position) and `dt`; again at every further 10×; and `… cleared` when it drops below half the threshold. On by default everywhere. |
| — reaction: closer frames | `velocityAlarmPlotInterval` | While the alarm is active, draw a frame every N steps (needs `--plot`), so the video shows the runaway step by step; the normal `plotInterval` returns when it clears. |
| — reaction: hard ceiling | `velocityAlarmStopRatio` | Stop once `max \|v\|` passes this multiple of the expected velocity. Unset by default. |
| **Stall watchdogs** | `stallProgress` (fraction of `tLimit` per 1000 steps), `stallDtSteps` (steps with `dt` at `minDt`) | **Stop** a run whose simulated time has frozen. Off by default in `CaseSpec`. |

The **expected velocity** is, in order: `--velocityScale`; the case's own
(`ctx.velocityScale`, set in its setup hooks — `dambreak`: `referenceVelocity`
or `sqrt(2 g H)`; `hydrostaticColumn`: `sqrt(g H)`); else the largest of the
initial `max |v|`, a compressible scheme's initial sound speed, a weakly
compressible scheme's `c0 / 10`, ACSPH's `uChar`. The banner's `watch` row says
which one it used, or that the alarm is off (an incompressible run started
from rest in a case that declares nothing). A case that knows its scale should
set `ctx.velocityScale` / `ctx.velocityScaleSource` in `initialConditions`.

The check reuses the one `max |v|` read the runner already does for its
non-finite check, so it adds no GPU sync to an ordinary step.

The runner checks a step's clock, speed, watchdogs and alarm reactions before
publishing it, including at the time or step limit. A rejected attempt sets
`RunResult.diverged` and `stopReason`. `nSteps` counts accepted steps, while
`state` may retain the rejected attempt for inspection. Failed runs do not
write a new `finalState.h5`. To resume, use an accepted checkpoint and the
restart rules for its format. Use the default timestamped run directories
to distinguish outputs from different runs. With `WARPSPH_EXPORT_TIMESTAMP=0`,
files from an earlier run can remain in the reused directory.

For `storeMode=states`, resume with the same case, scheme, precision,
integrator, physical parameters, and particle order. Current runner files
record the completed-step count and the selected next `dt`. Omit
`resumeStepOffset` to use the saved count. The legacy `frame_num` in
`state_NNNN.h5` is the zero-based index of the step that just completed, so
use `frame_num + 1` when resuming an older ordinary file. For `initialState.h5`
and `finalState.h5`, use `frame_num` itself. Older ordinary files without a
saved next `dt` initialize it from the supplied case and settings.

Ordinary state files carry the particle fields and clock. Some methods also
depend on solver history, neighbor-list state or case-owned inputs. Use the
supported Morton or managed checkpoint format when those histories are
required. Driven turbulence has its own forcing and budget contract. For a
matched split, bound the prefix with `nSteps` and count only the additional
accepted steps in the resumed segment. [Driven turbulence checkpoints](docs/driven_turbulence.md#reproducible-forcing)

**From the command line** — every field above is a `warpsph-run` flag, and a
`--config` key:

```bash
warpsph-run dambreak --scheme artificialCompressible --plot --video \
    --velocityAlarmPlotInterval 1 --stallProgress 1e-3
```

**From a probe script** — `scripts/_runWatch.py` adds the same flags with
probe defaults (alarm at 100×, frames every step while active,
`stallProgress 1e-3`); `probe_deltaSPHMarrone.py` and `probe_contactLine.py`
use it:

```python
from _runWatch import addWatchArguments, watchOverrides   # scripts/ is on sys.path
addWatchArguments(ap)             # after the script's own flags
args = ap.parse_args()
...
r = run(case, **kw, **watchOverrides(args))
```

**From Python** — anything more than the two built-in reactions goes in a
callback, called on every raise, escalation, clear and stop:

```python
def onAlarm(ctx, state, event):
    # event: kind ('raised'|'escalated'|'cleared'|'stop'), step, t, vmax, ratio,
    #        scale, dt, and for a raise/escalation the fastest particle's
    #        index, uid, particleKind, position
    if event['kind'] == 'raised':
        runaways.append((event['t'], event.get('uid'), event.get('position')))
    return event['ratio'] > 1e5             # True stops the run

r = run(case, velocityAlarmPlotInterval=1, onVelocityAlarm=onAlarm)
r.velocityAlarms   # every event, in order
r.stopReason       # why it stopped early (watchdog, non-finite, alarm), else None
```

Hooks can also read the active event from `ctx.scratch['velocityAlarm']`
(`None` when quiet). **Watching a log from outside** (a second terminal, a
Claude Code `Monitor`): grep for the fixed prefix, together with the stop
lines and the failure signatures:

```bash
tail -f run.log | grep -E --line-buffered "VELOCITY ALARM|stopping|stops the run|non-finite|Traceback"
```

---

## The cases

Every notebook under `examples/` that runs a simulation has a case, plus a `.py`
script next to the notebook that runs it with that example's settings. The
notebooks stay for exploration; the scripts are what you run unattended.

### Compressible

| case | script | notes |
|---|---|---|
| `sod` | [01-sod/sod_1d.py](examples/compressible/01-sod/sod_1d.py) | Sod shock tube, 1D; own directory ([01-sod/](examples/compressible/01-sod)) with a resume script/notebook, a trajectory-export demo, and [sod_backprop.ipynb](examples/compressible/01-sod/sod_backprop.ipynb) (backprop through the trajectory) -- see its notebooks for the pattern |
| `sod2d`, `sod3d` | [01-sod/sod_2d.py](examples/compressible/01-sod/sod_2d.py), [sod_3d.py](examples/compressible/01-sod/sod_3d.py) | the same tube extruded into a periodic slab, sampled at equal particle *mass* rather than equal spacing (`--no-equalMass` for the comparison); [sod_2d.ipynb](examples/compressible/01-sod/sod_2d.ipynb)/[sod_3d.ipynb](examples/compressible/01-sod/sod_3d.ipynb) add the sampling arithmetic and a slab/slice view of the density field |
| `linearWave` | [02-linear-wave.py](examples/compressible/02-linear-wave.py) | linear acoustic wave, 1D |
| `kidder` | [03-kidder-isentropic-compression.py](examples/compressible/03-kidder-isentropic-compression.py) | isentropic compression; analytically driven boundary bands |
| `noh` | [04-noh-implosion.py](examples/compressible/04-noh-implosion.py) | Noh implosion, 1D |
| `woodwardColella` | [05-woodward-colella.py](examples/compressible/05-woodward-colella.py) | interacting blast waves, 1D |
| `sedov` | [06-sedov/sedov_1d.py](examples/compressible/06-sedov/sedov_1d.py), [sedov_2d.py](examples/compressible/06-sedov/sedov_2d.py), [sedov_3d.py](examples/compressible/06-sedov/sedov_3d.py) | Sedov-Taylor blast; `--dim 1`/`2`/`3`; own directory ([06-sedov/](examples/compressible/06-sedov)); `--initialization hat` (default) smooths the point deposit over one smoothing scale via an SPH interpolation pass, `singular` is the raw spike, `quadrant` spreads it over the `2**dim` innermost particles |
| `hydrostatic` | [08-hydrostatic.py](examples/compressible/08-hydrostatic.py) | hydrostatic equilibrium; the exact answer is "nothing happens" |
| `gresho` | [09-gresho-chan-vortex.py](examples/compressible/09-gresho-chan-vortex.py) | Gresho-Chan vortex, a steady state |
| `yee` | [10-yee-vortex.py](examples/compressible/10-yee-vortex.py) | Yee isentropic vortex, sampled on shells |
| `shearingNoh` | [11-shearing-noh-implosion-2d.py](examples/compressible/11-shearing-noh-implosion-2d.py) | Noh implosion with transverse shear |
| `kelvinHelmholtz` | [12-kelvin-helmholtz.py](examples/compressible/12-kelvin-helmholtz.py) | Kelvin-Helmholtz instability |
| `rayleighTaylor` | [13-rayleigh-taylor.py](examples/compressible/13-rayleigh-taylor.py) | Rayleigh-Taylor instability |
| `richtmyerMeshkov` | [15-richtmyer-meshkov.py](examples/compressible/15-richtmyer-meshkov.py) | Two ideal gases with separate EOS parameters; incident Rankine–Hugoniot shock, sinusoidal material contact, and distant periodic seam. [Configuration](examples/configuration/richtmyerMeshkov.yaml). |
| `blob` | [runner configuration](examples/configuration/blob.yaml) | Periodic Mach-2.7 wind over a density-10 cloud; CRKSPH paper geometry. [Partition comparison and limitations](reports/materialEOS/spheral/blobPartition/README.md). |
| `triplePoint` | [14-triplePoint/](examples/compressible/14-triplePoint) ([equalSpacing](examples/compressible/14-triplePoint/triplePoint_equalSpacing.py), [equalMass](examples/compressible/14-triplePoint/triplePoint_equalMass.py)) | `--equalMass` or `--no-equalMass` sampling; own directory like `sedov` |

### Per-material compressible equations of state

CRKSPH, CompSPH and Monaghan accept `solver.materials`, a list of named
materials with an `eos` description. Each fluid particle's integer
`state.materials` value selects that list entry. For example, the
[RM configuration](examples/configuration/richtmyerMeshkov.yaml) uses
`gamma=1.4` for material 0 and `gamma=5/3` for material 1. Shocked and
unshocked regions of the incident gas both have material ID 0.

```bash
python -m warpSPHRun richtmyerMeshkov --config examples/configuration/richtmyerMeshkov.yaml
python scripts/probe_materialEOS.py --mode contact --nx 64
python scripts/probe_materialEOS.py --mode planar --nx 64 --time 1.5
python scripts/probe_materialEOS.py --mode rm --nx 128 --time 2
```

The case is also discovered by **warpSPHRemote** from this runner installation.
In the connected Remote head, select **Connection → Refresh available cases**,
then launch **compressible → richtmyerMeshkov → CRKSPH**. Start with the
`default` variant, **nx = 64**, **end time = 2**. For the larger visible
perturbation, choose `demonstration`, **nx = 64**, **end time = 6**; this uses
131,072 particles and wider streamwise buffers. Set the end time explicitly:
the Remote launcher's end-time control overrides the variant's default.
Enable particle recording for replay and physical/performance diagnostics
for the retained run report. Color the live view by material or density and
zoom to the interface around x = 0; the full domain includes distant buffers.
The two EOS entries are editable under the solver's `materials` setting.
This demonstration exercises weak-shock interface growth; nonlinear roll-up
against a matched literature benchmark remains unqualified.

[examples/remote/richtmyerMeshkov.json](examples/remote/richtmyerMeshkov.json)
is the same demonstration as a companion **POST /v1/runs** request body
(not a `warpSPHRun --config` document). For an already paired companion:

```bash
curl --fail-with-body "$WARPSPH_REMOTE_ENDPOINT/v1/runs" \
  -H "Authorization: Bearer $WARPSPH_REMOTE_TOKEN" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/remote/richtmyerMeshkov.json
```

Use your companion endpoint and pairing token for these environment variables.
The companion's simulation Python must load this updated warpSPH checkout;
no browser bundle or Remote preset-list change is required.

For a sequential qualification campaign registered with the resident companion:

```bash
python scripts/study_materialEOS.py --phase pilot
python scripts/study_materialEOS.py --phase refinement
```

Runs appear as `RM study <case name>`, with live controls, measurements and
recording. A Stop command ends the queue. Each campaign writes `campaign.json`
and per-case progress logs under its output directory; `--only` selects named
members and `--dry-run` prints commands. See the
[study results and limitations](reports/materialEOS/README.md#controlled-diagnostics-study).
The large streamwise padding isolates the interaction from the periodic seam;
it is not a physical requirement. RT's Dirichlet-band machinery is available,
but compact RM reservoir boundaries still need a separate comparison.

The material verification controls are also registered runner cases:
`hydrostatic` (`literature`, `twoGas`, `advectedEllipse`), `twoGasSod`
(`twoGamma`) and `shockBubble` (`summedContact`, `stationary`). Runnable
documents are in [examples/configuration](examples/configuration/twoGasSod.yaml),
with companion launch bodies for [Sod](examples/remote/twoGasSod.json) and
[shock–bubble](examples/remote/shockBubble.json). Refresh available cases in
Remote after updating the solver checkout.

The [actual compiled-Spheral shock–bubble comparison](reports/materialEOS/spheral/shockBubble/README.md)
retains failed positivity and boundary qualifications. The runner's freely
evolved mirrored periodic copies only model reflecting walls while their
symmetry holds; both tested resolutions lose that symmetry. Bubble translation
agreement alone does not qualify nonlinear mixing accuracy.

```bash
python scripts/study_materialCases.py --phase pilot
python scripts/study_materialCases.py --phase refinement
python scripts/study_materialCases.py --phase contact
```

These sequential campaigns register every run as `Material check <name>`,
record video/trajectories and diagnostics, and halt on Remote Stop or a failed
qualification gate. The contact phase isolates initialization of an unforced
helium bubble; a failure is retained as evidence. The shock-driven bubble
matches Spheral's pressure-driven variant, rather than the Mach-1.22
Quirk–Karni experiment. [Reference definitions and findings](reports/materialEOS/controls/README.md)
distinguish exact-solution checks from numerical-reference work still needed.

CRKSPH also exposes opt-in `solver.crkDensityPolicy`: `legacy` (default),
`sameMaterial` (Spheral-style density sum) or `massReplacement` (paper mass
rule). Both material policies require an explicit EOS table. They sharpen
equally spaced contacts while retaining all-material volume/moment/force
support. Abrupt particle-spacing changes still expose a separate volume
estimate limitation. See the [density audit and RM comparisons](reports/materialEOS/density/README.md).
The [same-material RM configuration](examples/configuration/richtmyerMeshkovSameMaterial.yaml)
and [companion launch body](examples/remote/richtmyerMeshkovSameMaterial.json)
select the qualified regular-sampling option explicitly; the original recipes
remain the legacy baseline. The new field is available in Remote after
refreshing its available-case/configuration metadata.

Python users can construct `MaterialConfig(name, EOSConfig(gamma=...))`
objects from `warpSPH.configurations`. Use
`warpSPH.modules.eos.evaluateEOS(rho, materialIDs, schemeConfig, P=pressure)`
to initialize energy consistently, or `u=internalEnergy` during evolution.
The result is `(entropicFunction, internalEnergy, pressure, soundSpeed)`.
The material table is cached on the configuration for its device/precision;
changing it requires recapturing any CUDA graph.

Particle identity has three independent meanings:

- `materials`: physical material IDs used by the EOS and material-interface rules.
- `emitters`: passive source labels for diagnostics and coloring. Multiple
  emitters can produce material 0; one emitter can contain several materials.
- `bodyIDs`: rigid-body membership for boundary/ghost rows (`-1` for fluid).

Region initialization defaults every particle to material 0, assigns emitter
labels by source region, and assigns boundary body IDs independently. To mark
two materials inside one sampled region, use its existing initial-condition map:

```python
region = buildRegion(config, schemeConfig, domainSDF,
    initialConditions={
        'materials': lambda x: (x[:, 0] > interface(x[:, 1])).to(torch.int32),
    })
```

For a case that builds its particle state directly, assign the material map
before initializing EOS energy or computing material-dependent density:
`state.materials[mask] = 1`. The RM sampler already follows this single-source
pattern. An omitted `emitters` tensor denotes an unlabeled source (display
label 0), so a single source needs no extra per-particle allocation. The
region API above applies to the region-based initializers; it does not add
multi-material EOS support to the weakly compressible schemes.

Source/body IDs survive state cloning and trajectory/dataset export and reload.
Older files without these fields keep their material labels unchanged; missing
source provenance is left unset, while old boundary membership can still be
read from its historical material field. Emitter IDs never select an EOS,
density policy, force interaction or boundary condition.

An experimental `solver.crkEvolution: spheral` option uses a pre-step `m/rho`
volume reset and same-material density sum, then continuity density and bounded
volume updates within explicit midpoint stages. It requires
`crkDensityPolicy: sameMaterial`, `rungeKutta2`, a supported spline kernel and
fluid-only periodic cases; it runs eagerly. The default remains `summation`.
This improves the unequal-spacing pressure contact but still fails local
equilibrium, so it is a diagnostic option. See the
[volume/timing experiment](reports/materialEOS/volume/README.md),
[runner setup](examples/configuration/pressureContactSpheral.yaml) and
[Remote launch body](examples/remote/pressureContactSpheral.json).

With `materials=None` the original scalar `gamma` applies to every particle
label. An explicit list is authoritative and currently supports ideal gases
with fixed gamma, fluid particles, and the `NoneSwitch` or `CullenDehnen2010`
viscosity switch. Solid-wall rows, Riemann artificial viscosity and other
switches are rejected. GSPH, Inutsuka, MFM/MFV and weakly compressible closures
retain their existing EOS paths. Material IDs identify pure parcels;
species diffusion and a molecular mixture EOS are separate capabilities.

The RM domain is periodic in both directions with distant x ends. Its setup
rejects observation times that could include signals from the remote seam;
enlarge `xLeft`/`xRight` together with the duration for later growth. The
`planar`, `contact`, `smoke` and `demonstration` variants distinguish controls
from seeded growth. Fourier diagnostics track Lagrangian interface markers
and apply before the interface overturns.

### Weakly compressible (deltaSPH)

| case | script | notes |
|---|---|---|
| `impact` | [01-impact/](examples/weaklyCompressible/01-impact) ([spheres](examples/weaklyCompressible/01-impact/impact_spheres.py), [squares](examples/weaklyCompressible/01-impact/impact_squares.py)) | two bodies colliding; `--shape circle` or `box` |
| `squarePatch` | [03-rotating-square-patch.py](examples/weaklyCompressible/03-rotating-square-patch.py) | rotating square patch of fluid |
| `droplet` | [04-oscillating-droplet.py](examples/weaklyCompressible/04-oscillating-droplet.py) | oscillating droplet in a central potential |
| `tgv-wc` | [05-taylor-green-vortex.py](examples/weaklyCompressible/05-taylor-green-vortex.py) | Taylor-Green vortex with explicit viscosity |
| `randomFlow` | [06-randomFlow/](examples/weaklyCompressible/06-randomFlow) ([periodic](examples/weaklyCompressible/06-randomFlow/randomFlow_periodic.py), [bounded](examples/weaklyCompressible/06-randomFlow/randomFlow_bounded.py)) | divergence-free noise; `--bounded` adds walls |
| `kolmogorov` | [08-kolmogorov-flow.py](examples/weaklyCompressible/08-kolmogorov-flow.py) | sinusoidally forced periodic box |
| `ldc` | [09-lid-driven-cavity.py](examples/weaklyCompressible/09-lid-driven-cavity.py) | lid-driven cavity |
| `movingObstacle` | [10-moving-obstacle.py](examples/weaklyCompressible/10-moving-obstacle.py) | flow past a spinning rigid body |
| `drivenSquare` | [11-driven-square.py](examples/weaklyCompressible/11-driven-square.py) | driven channel flow past a cylinder |
| `dambreak` | [12-dambreak.py](examples/weaklyCompressible/12-dambreak.py) | dam break with optional obstacle |
| `openFlow` | [13-open-flow.py](examples/weaklyCompressible/13-open-flow.py) | open channel flow past an obstacle |

**Periodic cylinder array.** `stokesArray` starts a square periodic cell from
rest with a fixed no-slip cylinder. Select `wallRepresentation=particles`
for sampled mDBC2 or `wallRepresentation=elements` for an analytic disc.
The [Sangani–Acrivos comparison](../warpSPHCases/reproductions/sangani1982/specialized/stokes-array/README.md)
runs both representations with deltaSPH and the warpSPH DualSPHysics scheme.

The former `wallRepresentation=fluxbridge` interface, `periodicChannel`,
`taylorCouette` and impact `fixedDiscRadius` remain retired. Current element
cases use the shared rigid-body roster and the boundary interaction pipeline.

### Incompressible (DFSPH)

`--scheme dfsph` selects native DFSPH on IISPH's rest-volume operators and exact
pressure diagonal: divergence projection, nonpressure forces, density
projection, then the final nonpressure/density kick and position drift. It supports the same
static sampled boundary model as native IISPH. Density and divergence
policies live in `schemeConfig.dfsph.density` and `.divergence`. Dedicated pressure histories survive checkpoints. All three native DFSPH orderings
share the default 0.9ρ₀ divergence sampling-recovery gate with sampled walls; signed divergence and density constraints are unchanged.
[Sampling recovery](docs/incompressible/SAMPLING_RECOVERY.md) documents the
rule, original-policy override and measured tradeoffs.
See [DFSPH](docs/incompressible/DFSPH.md) for equations, defaults and validation
limits. The native stage orders are:

| entry | order |
|---|---|
| `dfsph` | divergence → forces → density velocity correction → drift |
| `dfsphPredictor` | forces → divergence → density velocity correction → drift |
| `dfsphShift` | forces → divergence → drift → density position shift and velocity resampling |
| `iisph` | forces → density projection → semi-implicit Euler kick/drift |

Legacy names and solver switches are retired with explicit migration errors.
See [migration and policy differences](docs/incompressible/MIGRATION.md).


| case | script | notes |
|---|---|---|
| `tgv` | [01-taylor-green-vortex.py](examples/incompressible/01-taylor-green-vortex.py) | Taylor-Green vortex, divergence-free |
| `squarePatch` | [03-rotating-square-patch.py](examples/incompressible/03-rotating-square-patch.py) | same case at `--scheme dfsph` |
| `randomFlow` | [periodic-random-flow.py](examples/incompressible/periodic-random-flow.py) | same case at `--scheme dfsph` |

Several cases cover more than one notebook, because those notebooks differed
only in a flag; the scripts pin the flag. Two notebooks deliberately have no
case: `weaklyCompressible/naca.ipynb` is a standalone airfoil-SDF visualisation
with no simulation in it, and `incompressible/1d-test.ipynb` is an exploratory
scratchpad rather than a published example.

### The wave system

A fourth thing in the tree that is **not** a fluid scheme: a scalar
wave-equation solver, `d2u/dt2 = c^2 laplacian(u)`, with PML-style absorbing
damping. Registered and runnable (`warpsph-run waveEquation`), unlike earlier
in this repo's history — see `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/WAVE_EQUATION_PLAN.md` for how it got there.

| piece | where |
|---|---|
| the scheme | [`schemes/pde/waveEquation.py`](src/warpSPH/schemes/pde/waveEquation.py) |
| the case | [`cases/demos/waveEquation.py`](src/warpSPH/cases/demos/waveEquation.py) |
| state and system | [`systems/waveSystem.py`](src/warpSPH/systems/waveSystem.py) |
| configuration | [`configurations/waveEquationConfig.py`](src/warpSPH/configurations/waveEquationConfig.py) |
| case generation | [`caseUtils/waveEquation/`](src/warpSPH/caseUtils/waveEquation) |
| system assembly | [`sample/waveSystem.py`](src/warpSPH/sample/waveSystem.py) |

It is kept because it is a compact demo of the SPH operators applied to
*unstructured, mesh-like data* — a moving-neighbourhood Laplacian over scattered
points, with a heterogeneous wave speed making obstacles and walls — which is
the shape of problem graph and point-cloud ML models are usually posed on. The
`randomize*` flags and `*Range` pairs in its config exist so that one TOML
casefile describes a *family* of cases to sample from, rather than one case.

It also now has both implicit time integration and forward-mode AD wiring
(`tests/test_implicitWaveEquation.py`, `tests/test_forwardModeWave.py`) —
originally scoped out of `../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/historic_plans/WAVE_EQUATION_PLAN.md` as separate follow-ups, both
landed since.

---

## Writing a case

A `Case` is a name, a scheme, and a set of hooks over a `RunContext`. Only
`buildSystem` is required.

```python
from warpSPH.runner import Case, RunContext, caseMain, registerCase

def configureScheme(ctx: RunContext) -> None:
    """Mutate ctx.schemeConfig (and ctx.config) before anything is sampled."""
    ctx.schemeConfig.gamma = ctx.param('gamma')

def buildSystem(ctx: RunContext):
    """Geometry and particle sampling. Returns a SimulationSystem."""
    return sampleSomething(ctx.spec.nx, ctx.config, ctx.schemeConfig,
                           ctx.SimulationState, ctx.SimulationSystem)

def diagnostics(ctx: RunContext, state) -> dict:
    """Scalars recorded every step; the progress bar, report and tests read these."""
    return {'kineticEnergy': ...}

myCase = registerCase(Case(
    name='myCase',
    scheme='CRKSPH',
    description='One line, shown by `warpsph-run` with no arguments.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    diagnostics=diagnostics,
    defaults=dict(dim=2, nx=128, L=1.0, tLimit=2.0),   # CaseSpec overrides
    params=dict(gamma=5 / 3),                          # become --flags
))

if __name__ == '__main__':
    caseMain(myCase)
```

Put the module in its family subpackage (`src/warpSPH/cases/<family>/`, e.g.
`freeSurface`, `compressible`; see the package docstring), add `'<family>.<module>'`
to `CASE_MODULES` in [`warpSPH/cases/__init__.py`](src/warpSPH/cases/__init__.py)
and it is reachable as `warpsph-run myCase`.

The full hook set, in call order:

| hook | signature | for |
|---|---|---|
| `configureScheme` | `(ctx)` | scheme config, domain reshaping |
| `buildSystem` | `(ctx) -> system` | **required**; geometry and sampling |
| `initialConditions` | `(ctx, system)` | velocities/energies; often where `dt` is fixed |
| `restoreCheckpoint` | `(ctx, system, checkpoint)` | restore case-owned context after particle state/time load |
| `setupPlot` / `updatePlot` | `(ctx, state)` / `(ctx, state, handle, step)` | figures |
| `diagnostics` | `(ctx, state) -> dict` | per-step scalars |
| `postStep` | `(ctx, state, step)` | re-impose something after each step |
| `timestep` | `(ctx, state) -> dt` | recompute `dt`; makes the run time-bounded |
| `extraData` | `(ctx, state) -> dict` | initial trajectory metadata and metadata on each state checkpoint |
| `trajectoryData` | `(ctx, state) -> dict` | optional metadata on each trajectory frame |

`ctx.scratch` is a free dict for state between hooks. A case may also replace
`ctx.spec` during setup — Kidder and Sedov only learn their time limit from the
analytic solution — and the loop reads it back.

Most of a case is already written: `warpSPH.cases.compressible` and
`warpSPH.cases.common.weaklyCompressible` carry the setup each family shares, and
`warpSPH.cases.common.plotting` turns a list of fields into a `setupPlot`/`updatePlot`
pair.

---

## From Python and notebooks

```python
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')          # must precede any warpSPH import

from warpSPH.runner import run
from warpSPH.cases.periodic.tgv import tgvCase

result = run(tgvCase, nx=64, nSteps=200, quiet=True)
result.series('kineticEnergy')          # one diagnostic across the run
result.diverged, result.wallTime, result.exportPath
```

Keyword arguments to `run` override the case defaults, which is what makes a
parameter study a `for` loop rather than a shell script.

At a lower level, `buildScheme` returns a frozen `SchemeBundle` with named
fields — `SimulationSystem`, `SimulationState`, `SimulationConfig`,
`SimulationUpdate`, `stepFunction`, `exportFunction`, `importFunction`:

```python
from warpSPH import buildConfig, buildScheme, CompressibleSPHScheme

config, integrator = buildConfig(dim=1, dt=1e-3, adaptiveDt=True, cflFactor=0.3)

bundle = buildScheme(CompressibleSPHScheme.CRKSPH)
schemeConfig = bundle.SimulationConfig(gamma=5 / 3)

result = integrator.function(state=state, f=bundle.stepFunction, dt=config.dt,
                             config=config, schemeConfig=schemeConfig)
```

Access the bundle by name. It still unpacks positionally for old call sites, but
that ordering is pinned for compatibility, not something to rely on — and
binding `SimulationConfig` from a positional unpack shadows the *global*
`SimulationConfig` that `from warpSPH import *` provides, which is a trap the
notebooks used to fall into.

---

## Configuration reference

Neighbor-list execution choices are documented in [Neighbor-search compute choices](docs/compute-neighbor-search.md).

`buildConfig(...)` returns a `SimulationConfig` and the matching integrator.
Every option below is also a `CaseSpec` field, so it is reachable as a CLI flag
of the same name.

**Discretisation** — `dim`, `nx`, `L`, `n_h` (neighbours per smoothing length,
converted to `targetNeighbors`), `periodic`.

**Operators** — `kernel` (`Poly6`, `CubicSpline`, `QuarticSpline`,
`QuinticSpline`, `B7`, `Wendland2/4/6`, `Spiky`), `supportMode` (`Gather`,
`Scatter`, `MeanSymmetric`, `KernelMeanSymmetric`, `SuperSymmetric`,
`PartialSymmetric`), `gradientMode`, `laplacianMode`, `samplingScheme`.

**The reference dissipation configuration** (AV_PLAN, 2026-10-08) of the Monaghan host
(`scheme='Monaghan'`) is its default: the Rosswog (2020) entropy trigger at alpha in [0, 1], the
`Price2012_98` operator with `C_q = 2` coupled to alpha (beta = 2 alpha, Chen & Nixon 2025), and the
limited midpoint reconstruction of the pair velocity (Frontiere et al. 2017 / García-Senz & Cabezón 2026).
*This is the reference SPH dissipation configuration against which future hydrodynamic operators are
compared.* A case that names a `viscositySwitch` gets that switch with its own defaults; CompSPH and
CRKSPH keep their own operators (no switch by default). Evidence:
[docs/av/sweep_2026-10-08/](../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/av/sweep_2026-10-08/verdict.md), AV_PLAN's status board.

**Time integration** — `integrationScheme` selects from 26 schemes in
`warpSPHIntegrators` (`forwardEuler`, `rungeKutta2/3/4`, `leapFrog`,
`velocityVerlet`, `symplecticEuler`, `sspRK3`, `dormandPrince`, …), with
`dt`, `adaptiveDt`, `cflFactor`, `minDt`, `maxDt`. Leaving `dt` unset means the
case derives it — compressible samplers from the acoustic CFL, weakly
compressible ones from a target timestep and the sound speed together.

**Compressible scheme options**, on the scheme config rather than the global one:
`ViscositySwitch` (`Balsara1995`, `Colagrossi2004`, `CullenDehnen2010`,
`CullenHopkins`, `MorrisMonaghan1997`, `Rosswog2000`, `Rosswog2020`, `Sphenix2022`,
`Wadsley2017`, `ReadHayfield2012`, `NoneSwitch`), the pair-velocity reconstruction
(`DiffusionParameters.velocityPairPolicy`: `Raw`, `Linear`, `Limited`, `BalsaraLimited`) and the
quadratic-coefficient policy (`betaMode`: `Coupled`, `Fixed`),
`AdaptiveSupportScheme` (`NoScheme`, `Monaghan`, `Owen`), and `EnergyScheme`
(`equalWork`, `PdV`, `diminishing`, `monotonic`, `hybrid`, `CRK`).

## Package layout

```
src/
  warpSPHBootstrap.py      precision/warp setup; must be imported first
  warpSPHRun.py            the warpsph-run CLI
  warpSPH/
    runner/                everything generic to a run
      case.py              the Case hooks and the registry
      caseSpec.py          the run description, and the argparse it generates
      runner.py            the step loop
      display.py           live plot windows and their teardown
      report.py            the setup banner and the completion report
      media.py             ffmpeg encoding
      cli.py               the shared __main__ block
    cases/                 one module per case, plus what each family shares
      compressible.py      CRKSPH defaults, energy diagnostics
      weaklyCompressible.py  banded domain, SDF regions, sound-speed/dt setup
      plotting.py          field lists -> plot hooks
    schemes/               scheme implementations and buildScheme
    configurations/        simulation and scheme configuration dataclasses
    systems/               state and system containers
    modules/               timestep, viscosity, shifting, boundary conditions, …
    sample/                particle samplers (regular, shell, per-family)
    geometry/              what a sampler is defined in terms of: SDFs, NACA,
                           ParticleSet/PointCloud, SamplingScheme
    regions/               SDF regions and filtering
    math/                  periodic positions, noise, scatter
    utils/                 domain description, support radii, timers
    caseUtils/             per-case setup helpers shared with the notebooks
    io/                    HDF5/JSON export, import, parsing and datasets
examples/                  notebooks, runnable scripts, sweeps, rendered media
datagen/                   dataset generation on top of the same cases
                           (see datagen/README.md)
scripts/                   run_tests.sh (pytest), run_sweep.py (every case,
                           briefly), check_imports.py (imports resolve),
                           render_examples.py (regenerate example media),
                           gradcheck_*.py (adjoint correctness)
tests/                     pytest suite
```

## Tests

```bash
scripts/run_tests.sh          # or plain `pytest`
```

Use `python -m pytest --collect-only` to inspect current selections.
Device, precision and backend requirements vary by test. The gradcheck
scripts run in fresh subprocesses so they can select precision before
importing Core. Use `-x`, `-k` or explicit test paths for focused checks.

Use `scripts/run_sweep.py --list` to inspect checkout case discovery. For a
bounded execution check, use the [monitored run](#verify-an-installation).
A `scripts/run_sweep.py --full` row streams progress, requires VisPy video
and registers with warpSPHRemote. Select cases with a VisPy plotting hook.
Cases with Matplotlib-only profiles, including the 1D shock profiles, are
unsuitable for a full sweep. A row reports a failure if VisPy cannot start.
The per-case `--timeout` counts active time and excludes confirmed daemon
pauses. Use `--no-daemon` to explicitly opt out of registration.

Each case runs in its own process, sequentially. The CLI returns a nonzero
status when the runner reports divergence. The sweep records failures and
continues through the selection. Logs, a
per-case export tree, observer receipts and a `summary.json` land in a timestamped
`sweeps/sweep_<timestamp>/`, and failures are printed with the tail of their
log. Anything after `--` is forwarded to every case, so the configs in
`examples/sweeps/` compose with it.

After a refactor, the matching check is:

```bash
scripts/check_imports.py            # every module imports; every import resolves
```

It imports each module under `warpSPH` for real, then AST-scans every `.py` and
notebook cell in the repo for `warpSPH*` imports and verifies both the module
and the imported symbol exist.

## Gallery

Previews and embedded videos, one page per family:
[compressible](examples/compressible/EXAMPLES_SUMMARY.md) ·
[weakly compressible](examples/weaklyCompressible/EXAMPLES_SUMMARY.md).

All of this media is produced by
[`scripts/render_examples.py`](scripts/render_examples.py), which re-runs each
example's `.py` wrapper at its shipped settings and files the GIF, MP4 and
final-frame PNG next to the notebook that references them. These are
full-length runs, not smoke tests, so re-rendering everything takes hours —
`--only` narrows it, and `--list` shows what would run and where it would land:

```bash
scripts/render_examples.py --list
scripts/render_examples.py --only dambreak ldc
```

(For "does every case still run", `scripts/run_sweep.py` is the right tool.)

The November 2026 solver output collection was recorded separately. Its
historical wake preset used a retired case and can be inspected with
`git show f3c8bb97:scripts/record_solver_gallery.py`. For the exact retained
wake window, use `source/wake-followup/record_solver_gallery.py` and the
matching snapshots listed in `wake-followup-provenance.json` in the original
`results/solver_gallery_2026-11-03/` evidence bundle.

### Compressible

| Case | Notebook | Preview | Video |
|---|---|---|---|
| 01. Sod Shock Tube (1D) | [ipynb](examples/compressible/01-sod/sod_1d.ipynb) | ![](examples/compressible/01-sod/outputs/01-Sod_Shock_Tube.png) | [MP4](examples/compressible/01-sod/outputs/01-Sod_Shock_Tube.mp4) |
| 02. Linear Wave | [ipynb](examples/compressible/02-linear-wave.ipynb) | ![](examples/compressible/outputs/02-Linear_wave.png) | [MP4](examples/compressible/outputs/02-Linear_wave.mp4) |
| 03. Kidder Isentropic Compression | [ipynb](examples/compressible/03-kidder-isentropic-compression.ipynb) | ![](examples/compressible/outputs/03-Kidder_Isentropic_compression.png) | [MP4](examples/compressible/outputs/03-Kidder_Isentropic_compression.mp4) |
| 04. Noh Implosion | [ipynb](examples/compressible/04-noh-implosion.ipynb) | ![](examples/compressible/outputs/04-Noh_Implosion.png) | [MP4](examples/compressible/outputs/04-Noh_Implosion.mp4) |
| 05. Woodward-Colella Double Blastwave | [ipynb](examples/compressible/05-woodward-colella.ipynb) | ![](examples/compressible/outputs/05-Wodward_Colella_Double_Blastwave.png) | [MP4](examples/compressible/outputs/05-Wodward_Colella_Double_Blastwave.mp4) |
| 06. Sedov-Taylor Blastwave (1D/2D/3D) | [ipynb](examples/compressible/06-sedov/sedov_1d.ipynb) | ![](examples/compressible/06-sedov/outputs/06-Sedov_Taylor_Blastwave_1D.png) | [MP4](examples/compressible/06-sedov/outputs/06-Sedov_Taylor_Blastwave_1D.mp4) |
| 08. Hydrostatic | [ipynb](examples/compressible/08-hydrostatic.ipynb) | ![](examples/compressible/outputs/08-Hydrostatic.png) | [MP4](examples/compressible/outputs/08-Hydrostatic.mp4) |
| 09. Gresho-Chan Vortex | [ipynb](examples/compressible/09-gresho-chan-vortex.ipynb) | ![](examples/compressible/outputs/09-Gresho_Chan_Vortex.png) | [MP4](examples/compressible/outputs/09-Gresho_Chan_Vortex.mp4) |
| 10. Yee Vortex | [ipynb](examples/compressible/10-yee-vortex.ipynb) | ![](examples/compressible/outputs/10-Yee_Vortex.png) | [MP4](examples/compressible/outputs/10-Yee_Vortex.mp4) |
| 11. Shearing Noh Implosion (2D) | [ipynb](examples/compressible/11-shearing-noh-implosion-2d.ipynb) | ![](examples/compressible/outputs/11-Shearing_Noh_2D.png) | [MP4](examples/compressible/outputs/11-Shearing_Noh_2D.mp4) |
| 12. Kelvin-Helmholtz | [ipynb](examples/compressible/12-kelvin-helmholtz.ipynb) | ![](examples/compressible/outputs/12-Kelvin_Helmholtz.png) | [MP4](examples/compressible/outputs/12-Kelvin_Helmholtz.mp4) |
| 13. Rayleigh-Taylor | [ipynb](examples/compressible/13-rayleigh-taylor.ipynb) | ![](examples/compressible/outputs/13-Rayleigh_Taylor.png) | [MP4](examples/compressible/outputs/13-Rayleigh_Taylor.mp4) |
| 14. Triple Point (Equal Spacing) | [ipynb](examples/compressible/14-triplePoint/triplePoint_equalSpacing.ipynb) | ![](examples/compressible/14-triplePoint/outputs/14-Triple_Point_equal_resolution.png) | [MP4](examples/compressible/14-triplePoint/outputs/14-Triple_Point_equal_resolution.mp4) |
| 14. Triple Point (Equal Mass) | [ipynb](examples/compressible/14-triplePoint/triplePoint_equalMass.ipynb) | ![](examples/compressible/14-triplePoint/outputs/14-Triple_Point_equal_mass.png) | [MP4](examples/compressible/14-triplePoint/outputs/14-Triple_Point_equal_mass.mp4) |

### Weakly compressible

| Case | Notebook | Preview | Video |
|---|---|---|---|
| 01. Impact (spheres) | [ipynb](examples/weaklyCompressible/01-impact/impact_spheres.ipynb) | ![](examples/weaklyCompressible/01-impact/outputs/01-impact_spheres.png) | [MP4](examples/weaklyCompressible/01-impact/outputs/01-impact_spheres.mp4) |
| 01. Impact (squares) | [ipynb](examples/weaklyCompressible/01-impact/impact_squares.ipynb) | ![](examples/weaklyCompressible/01-impact/outputs/01-impact_squares.png) | [MP4](examples/weaklyCompressible/01-impact/outputs/01-impact_squares.mp4) |
| 03. Rotating Square Patch | [ipynb](examples/weaklyCompressible/03-rotating-square-patch.ipynb) | ![](examples/weaklyCompressible/outputs/03-rotatingSquarePatch.png) | [MP4](examples/weaklyCompressible/outputs/03-rotatingSquarePatch.mp4) |
| 04. Oscillating Droplet | [ipynb](examples/weaklyCompressible/04-oscillating-droplet.ipynb) | ![](examples/weaklyCompressible/outputs/04-oscillatingDroplet.png) | [MP4](examples/weaklyCompressible/outputs/04-oscillatingDroplet.mp4) |
| 05. Taylor-Green Vortex | [ipynb](examples/weaklyCompressible/05-taylor-green-vortex.ipynb) | ![](examples/weaklyCompressible/outputs/05-taylorGreenVortex.png) | [MP4](examples/weaklyCompressible/outputs/05-taylorGreenVortex.mp4) |
| 06. Random Flow (periodic) | [ipynb](examples/weaklyCompressible/06-randomFlow/randomFlow_periodic.ipynb) | ![](examples/weaklyCompressible/06-randomFlow/outputs/06-randomFlowPeriodic.png) | [MP4](examples/weaklyCompressible/06-randomFlow/outputs/06-randomFlowPeriodic.mp4) |
| 06. Random Flow (bounded) | [ipynb](examples/weaklyCompressible/06-randomFlow/randomFlow_bounded.ipynb) | ![](examples/weaklyCompressible/06-randomFlow/outputs/06-randomFlowBounded.png) | [MP4](examples/weaklyCompressible/06-randomFlow/outputs/06-randomFlowBounded.mp4) |
| 08. Kolmogorov Flow | [ipynb](examples/weaklyCompressible/08-kolmogorov-flow.ipynb) | ![](examples/weaklyCompressible/outputs/08-kolmogorovFlow.png) | [MP4](examples/weaklyCompressible/outputs/08-kolmogorovFlow.mp4) |
| 09. Lid-Driven Cavity | [ipynb](examples/weaklyCompressible/09-lid-driven-cavity.ipynb) | ![](examples/weaklyCompressible/outputs/09-lidDrivenCavity.png) | [MP4](examples/weaklyCompressible/outputs/09-lidDrivenCavity.mp4) |
| 10. Moving Obstacle | [ipynb](examples/weaklyCompressible/10-moving-obstacle.ipynb) | ![](examples/weaklyCompressible/outputs/10-movingObstacle.png) | [MP4](examples/weaklyCompressible/outputs/10-movingObstacle.mp4) |
| 11. Driven Square | [ipynb](examples/weaklyCompressible/11-driven-square.ipynb) | ![](examples/weaklyCompressible/outputs/11-drivenSquare.png) | [MP4](examples/weaklyCompressible/outputs/11-drivenSquare.mp4) |
| 12. Dam Break | [ipynb](examples/weaklyCompressible/12-dambreak.ipynb) | ![](examples/weaklyCompressible/outputs/12-dambreak.png) | [MP4](examples/weaklyCompressible/outputs/12-dambreak.mp4) |
| 13. Open Channel Flow | [ipynb](examples/weaklyCompressible/13-open-flow.ipynb) | *(no render yet)* | — |

## Precision, and other things that bite

**Precision is resolved when `warpSPHCore` is first imported** and cannot be
changed afterwards. Any `warpSPH.*` import pulls `warpSPHCore` in transitively,
so the choice has to be made first — which is why `bootstrap` is a top-level
module rather than part of the package:

```python
from warpSPHBootstrap import bootstrap
runtime = bootstrap(precision='float64')   # also runs wp.init(), pins TORCH_CUDA_ARCH_LIST
```

In a notebook, changing precision means restarting the kernel.
`warpsph-run --precision float64` handles the ordering for you;
`python -m warpSPH.cases.X` cannot, and warns instead of silently running at the
wrong precision.

**No GL context** (ssh without X forwarding, containers): 2D plots fall back
from vispy to matplotlib automatically. If matplotlib also has no interactive
backend, the run says so once and keeps writing frames.

**No `ffmpeg`**: `--video` is skipped with a message rather than failing a run
that already produced its frames.

**Old `.h5` files** written before the package renames hold dill-encoded
callables under the previous module names and will not import. They are
regenerable; there is no migration path and none is planned.
