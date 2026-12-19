# Documentation and development artifacts

| Location | Owner and contents |
| --- | --- |
| `src/warpSPH/` | Installed simulation library, physical scheme composition, registered reusable cases, configuration, runner and state formats. The installed command is `warpsph-run`. The Python entry points include `warpSPH.runner.run` and `RunConfiguration.run`. The console bootstrap also supports `python -m warpSPHRun`. |
| `tests/` | Automated behavioral checks, small deterministic fixtures and independent oracles used by those checks. |
| `benchmarks/` | Maintained frontend performance workloads, including complete accepted solver steps. Keep shared operation, search and linear algebra microbenchmarks in warpSPHCore. |
| `scripts/` | Supported checkout commands, build and deployment helpers, and maintained diagnostics. `run_tests.sh`, `check_imports.py`, `run_sweep.py` and `render_examples.py` are checkout tools. A referenced helper stays until its consumers have a verified successor or a historical receipt. |
| `examples/` | Runnable examples and their explanatory notebooks and supporting inputs. Runtime defaults of wheel-installed cases must have a supported installed input path. |
| `docs/` and root plans | Maintained API, equations, setup and usage guides belong in `docs/`. Update the owning guide in place. Keep plans and handoffs at the root and index them in [PLANS.md](../PLANS.md). |

## Work across repositories

warpSPHCore owns numerical primitives, kernel evaluation, precision, periodic
arithmetic, neighbor search and linear algebra. warpSPHIntegrators owns
reusable time-integration schemes and stage/state conventions.
curvatureBoundaries owns element geometry, candidate search and analytic
integrals. warpSPH owns physical operator selection, coefficients and stage
application, particle boundary conditions, rigid-body state and loads,
surface classification, pressure iteration policy and run orchestration.
warpSPHPlotting owns reusable visualization,
rendering and replay. Keep a shared component with its existing contract
when its stages, inputs and outputs agree.

Put published protocols, measurement provenance and comparison commands in
warpSPHCases. Keep reusable dynamics and forcing input interfaces in the
frontend. Before transferring a study, record the old commands, input data,
units, geometry, initial conditions, observables and expected outputs.
Verify the receiving command from a clean checkout through its comparison
output, then update CLI, script, notebook, documentation and test consumers.
For installed defaults, run the actual wheel outside the checkout and verify
its effective input separately. Preserve the original data and source
revision until the receiving study and installed behavior pass.

## Research and evidence

Worklogs, raw data and logs, full-resolution video, campaign figures and
one-off scripts belong outside maintained checkouts. Use `/tmp` for disposable
probes or ignored `reports/` for local scratch reports. Library code, tests
and documentation builds must work independently of those locations.

Retained research lives in `core/research/native-backend/` and evidence in
`core/experiments/<study>/<run>/` under the external warpSPHDevelopment
workspace. Pin source revisions, resolved settings and environment. Retain
frozen oracles and failed controls. Record data and media source, licensing,
and checksums for transferred assets. Keep performance measurements separate
from instrumented numerical runs. Preserve sealed evidence when updating
reports and links.

The [pre-cleanup documentation archive](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/README.md)
is in the same workspace.
Its manifest lists original paths, sizes and SHA-256 values for frontend
`c031b2d4a5179c861049c4d0ebd405457f486679`. Git at that revision retains the
formerly tracked files. Current owner plans define active work.

The [December 19 frontend script archive](../../warpSPHDevelopment/core/experiments/frontend-script-retirements/2026-12-19/)
preserves the retired `scripts/` and `scratchpad/` sources under their original
paths in its `frontend/` directory. Retrieve one file from the archive, or use
`git show f6123213:<original-path>` to read the exact tracked version. Use the
archived revision and original relative paths to recover a multi-script
experiment. Store new one-off probes and their output in ignored `reports/`
or the external research workspace.
