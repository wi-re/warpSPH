# Contributing

## Setting up

Follow the [pinned local installation](README.md#install) with Python 3.11
or newer. Use `./warpSPH[warp,dev]` for the frontend argument so the environment
installs both the default runtime and the development tools.
Run the [installation checks](README.md#verify-an-installation) outside the
checkout before relying on a built wheel.

For element-wall work, follow curvatureBoundaries' repository rules and
use its separately installed package from the pinned checkout. Verify the
admitted solver and element roster through the current runner before making
a support claim.

## Notebooks: set up nbstripout first

**Do this before committing any notebook.** `.gitattributes` declares a
`filter=nbstripout` for `*.ipynb`, but a git filter only runs if it is *also*
defined in git config — and that config lives in `.git/config`, which is not
cloned. In a fresh clone the filter silently does nothing, and committing a
notebook bakes in every stored output, including megabytes of embedded PNGs.

```bash
pip install nbstripout          # included in the [dev] extra
nbstripout --install            # writes the filter into this repo's .git/config
nbstripout --status             # should say "installed in repository ..."
```

`--install` is per-clone. Run it again in every clone, and after any
`.git/config` reset.

## Before committing

Run local checks for the behavior you changed. CUDA, native backend and
precision requirements vary by selection.

```bash
python -m pytest --collect-only
scripts/run_tests.sh tests/test_caseSpec.py
scripts/check_imports.py
```

The [import checker](README.md#tests) covers modules, function-local imports
and notebook cells. Use `scripts/run_sweep.py --list` to inspect registered
checkout cases. For execution, use the [monitored six-step
check](README.md#verify-an-installation) or select and monitor the affected
cases. The sweep records results for each subprocess in
`sweeps/sweep_<timestamp>/`.

If you touched a `@wp.kernel` or `@wp.func`, the gradcheck scripts are what
catch silently-wrong gradients that the forward-only physics tests cannot see:

```bash
python -m pytest tests/test_gradcheck_scripts.py     # selected scripts run in subprocesses
python scripts/gradcheck_deltaSPH.py                 # or one, while iterating
```

They run as subprocesses because gradcheck needs float64 and precision is baked
in at first `warpSPHCore` import — see the docstring in
[`tests/test_gradcheck_scripts.py`](tests/test_gradcheck_scripts.py).

## Repository layout and experiments

Keep reusable library code in `src/`, durable commands in `scripts/`, and
regressions for supported behavior in the existing relevant test modules.
A script needs a purpose beyond one prompt or investigation session to belong
in `scripts/`. Experimental solvers, calibration adapters and frozen replay
fixtures must not add public configuration switches or branches to the
library before they are accepted as supported functionality.

Use the Git-ignored `.tmp/` directory for investigations: temporary drivers,
ad hoc checks, source snapshots, trial plots, raw particle trajectories,
run manifests, metrics, videos, logs and session notes. Keep a small local
index with commands and descriptive names so the work can be recovered.
`docs/` is for maintained user/developer documentation. Do not save prompt
responses, chronological trial reports or generated run products there.

Keep only focused regression checks for lasting fixes in `tests/`; leave
checks of experimental hypotheses beside the experiment. Group related
regressions in an existing test module instead of creating one per trial.
Plots must name the physical choices, quantities and units directly; internal
run IDs such as `free_g1` are not figure titles or legend labels.

Review and commit coherent changes regularly. Keep local investigation output
out of commits, and preserve unrelated work when cleaning up.

## Adding a case

A `Case` is a name, a scheme, and a set of hooks over a `RunContext`; only
`buildSystem` is required. See [Writing a case](README.md#writing-a-case) for
the hook set.

Put the module in the family subpackage it belongs to under
[`src/warpSPH/cases/`](src/warpSPH/cases) (`compressible`, `compressibleWalls`,
`freeSurface`, `periodic`, `wallBounded`, `boundaries`, `demos`; helpers shared
across families go in `common`), register it in `CASE_MODULES`
([`src/warpSPH/cases/__init__.py`](src/warpSPH/cases/__init__.py)) as
`'<family>.<module>'`, and it becomes reachable as `warpsph-run <name>`.

Cases that feed a summation density into a pressure or thermodynamic solve
must start from a calibrated state consistent with that solve. A rest lattice
must not generate an artificial initial pressure jump or velocity kick.
Preserve intended physical compression and free-surface kernel deficiency;
use one uniform synthetic-neighborhood mass calibration for a raw kernel,
or kernel normalization without applying the same correction twice. Measure
the actual summation field and preserve intended free-surface deficiency;
do not repair it by clipping density or fitting particle positions. Include
a zero-force startup check when adding a new wall or sampling adapter.

Use `n_h=4` by default. Narrow supports such as 2.56 require an explicit
experiment setting and must not replace a requested support silently.
Comparison matrices must respect physical timestep limits on the first and
every subsequent step, including fixed-step requests, and record the steps
actually taken. Keep changed numerical presets and reruns separate from
retained baselines.

## Regenerating example media

The GIF/MP4/PNG under `examples/*/outputs/` are produced by
[`scripts/render_examples.py`](scripts/render_examples.py), which re-runs each
example's `.py` wrapper at its shipped settings. These are full-length runs, so
re-rendering everything takes hours:

```bash
scripts/render_examples.py --list             # what would run, and where it lands
scripts/render_examples.py --only dambreak
```

Use `scripts/run_sweep.py` — not this — to check that every case still runs.

Keep progress dashboards, work orders and their evidence generators with the local
investigation. Before retaining a test, identify the supported behavior or known
defect it protects and consolidate overlapping coverage in its existing owner suite.
