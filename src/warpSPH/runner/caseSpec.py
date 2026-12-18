"""The argparse surface that used to be copy-pasted per script, as data.

``CaseSpec`` is the union of the knobs that ``examples/*/01-*.py`` and
``datagen/weaklyCompressible/parser.py`` each declared separately. Because it is
a dataclass of plain scalars it round-trips through JSON and YAML, so a sweep is
a directory of config files rather than a shell script full of flag strings.
Case-specific knobs live in :attr:`CaseSpec.params` and are declared by the
:class:`~warpSPH.runner.case.Case` itself.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict, List, Optional

__all__ = ['CaseSpec', 'buildArgumentParser', 'schemeNames', 'specFromArgs']


from warpSPHConfig import readMapping as _readMapping


@dataclass
class CaseSpec:
    """Everything needed to run a case, minus the case's own physics."""

    caseName: str = 'case'

    # --- discretisation -----------------------------------------------------
    nx: int = 128
    dim: int = 2
    L: float = 2.0
    n_h: float = 4.0
    calibrateNormalization: bool = False
    densityCorrection: bool = False
    periodic: bool = True

    # --- scheme selection ---------------------------------------------------
    # Held as strings so a spec stays serialisable; resolved to enums in
    # `warpSPH.runner.runner` via the parse* helpers in `warpSPH.io`.
    scheme: Optional[str] = None
    kernel: str = 'Wendland2'
    integrationScheme: str = 'rungeKutta2'
    supportMode: str = 'SuperSymmetric'
    gradientMode: str = 'Difference'
    laplacianMode: str = 'Brookshaw'
    samplingScheme: str = 'regular'
    verletScale: Optional[float] = None

    # --- time stepping ------------------------------------------------------
    tLimit: float = 1.0
    dt: Optional[float] = None
    adaptiveDt: bool = True
    cflFactor: float = 0.3
    minDt: Optional[float] = 1e-8
    maxDt: Optional[float] = 1e-2
    # When set, overrides the tLimit-derived step count. Tests use this to run a
    # fixed, short trajectory without having to reason about the adaptive dt.
    nSteps: Optional[int] = None
    #: Abort the run (`RunResult.diverged = True`) once the adaptive `dt`
    #: has sat at `minDt` for this many consecutive steps. `None` (default):
    #: no watchdog, unchanged behaviour. A healthy adaptive-`dt` run should
    #: never need its floor for long -- pinning there usually means a single
    #: outlier particle (e.g. an escaper past a wall) has driven the CFL
    #: estimate to its minimum and simulated time has effectively frozen,
    #: which otherwise burns wall-clock for the rest of `tLimit`/`nSteps`
    #: without the run advancing. See `ACSPH_PLAN.md`'s dam-break stall.
    stallDtSteps: Optional[int] = None
    #: Sim-time progress watchdog: abort once the last `STALL_WINDOW_STEPS`
    #: (1000) steps advanced simulated time by less than this fraction of
    #: `tLimit`. `stallDtSteps` only fires when dt sits *exactly* at `minDt`;
    #: ACSPH's [0.8, 1.2] step-ratio clamp lets dt hover just above it (one
    #: probe ran 7 h frozen, FREESLIP_DAMBREAK_FINDINGS.md 9.6). Relative to
    #: `tLimit`, so the same value means the same thing in every case: 1e-4
    #: = "at this rate the run needs > 1e7 more steps". Needs `tLimit`.
    stallProgress: Optional[float] = None
    #: Velocity alarm (`runner/velocityAlarm.py`): flag -- not stop -- the run
    #: when `max |v|` exceeds this multiple of the expected velocity, with a
    #: `[warpSPH] VELOCITY ALARM` line (again at every further 10x, and when it
    #: clears) and the `onVelocityAlarm` hook of `run()`. A finite runaway
    #: otherwise goes unreported (`OPEN_PROBLEMS.md` §10). `None` or `0`
    #: disables it. README "Watching a run" has the whole picture.
    velocityAlarmFactor: Optional[float] = 100.0
    #: The expected velocity for the alarm. `None`: the case's own
    #: (`RunContext.velocityScale`), else an estimate from the initial state.
    velocityScale: Optional[float] = None
    #: While the velocity alarm is active, draw a frame every this many steps
    #: (needs `plot=True`; the normal `plotInterval` returns when it clears),
    #: so the video shows the runaway step by step. `None`: frames unchanged.
    velocityAlarmPlotInterval: Optional[int] = None
    #: Stop the run (`RunResult.stopReason`) once `max |v|` passes this
    #: multiple of the expected velocity -- a hard ceiling above the alarm's
    #: flag-only threshold. `None` (default): the alarm never stops a run.
    velocityAlarmStopRatio: Optional[float] = None

    # --- runtime ------------------------------------------------------------
    precision: str = 'float32'
    device: Optional[str] = None
    #: How the run uses the machine (`configurations/compute.py`, `SimulationConfig.compute`): `execution` 'eager' / 'graph' / 'auto' (CUDA-graph
    #: replay below a particle count that depends on the scheme and the dimension -- removes the per-op CPU cost that dominates small problems; bitwise
    #: identical to eager, self-checked at every capture, falling back to eager on any mismatch), `graphMaxParticles` (the 'auto' limit; None = the
    #: table), `iterationChecks` ('every' / 'adaptive': when relaxed-Jacobi style loops read their convergence test back) and `krylovCheckEvery`.
    #: None = the `ComputeConfig` default. A scheme config's own `stepMode` and the legacy `cudaGraph` flag below take precedence.
    execution: Optional[str] = None
    graphMaxParticles: Optional[int] = None
    iterationChecks: Optional[str] = None
    krylovCheckEvery: Optional[int] = None
    #: Legacy spelling of `execution`: True is 'graph', False is 'eager', None defers to `execution`. Only the schemes with a graph route act on it
    #: (the delta-SPH family, ACSPH's dual-time iteration, CompSPH / CRKSPH through their `stepMode`); a no-op elsewhere. The scheme config must not
    #: be changed after the first step.
    cudaGraph: Optional[bool] = None
    #: With a whole-step graph: run step n's diagnostics and plot frame on a
    #: side stream while step n+1 replays (`runner.py:_runPipelined`). Same
    #: rows and frames; `stepTime_ms` becomes the per-step wall throughput.
    #: Off restores the one-thing-at-a-time loop (A/B timing, debugging). None = `ComputeConfig.pipelineOutputs` (on).
    pipelineOutputs: Optional[bool] = None
    #: Omit COO row indices; None enables this for compressible runs only.
    neighborOmitI: Optional[bool] = None
    neighborBackend: Optional[str] = None
    #: Storage order between accepted steps. Morton is opt-in and fixed-count;
    #: hooks must associate persistent rows by UID. Native maps retain graphs.
    particleOrder: str = 'input'
    #: Complete implicit-step retries after spatial coverage loss, for Morton mode.
    coverageRetries: int = 2

    # --- output -------------------------------------------------------------
    plot: bool = False
    plotInterval: int = 10
    #: Open a live, updating window alongside the exported frames. Ignored when
    #: matplotlib has no interactive backend, so leaving it on is safe headless.
    show: bool = True
    #: Block on the final figure when the run ends, instead of closing it.
    #: `caseMain` turns this on -- a person at a console wants to look at the
    #: result -- while a programmatic `run()` leaves it off so nothing stalls.
    holdPlot: bool = False
    #: 'matplotlib', 'vispy' or 'pyVista'. `None` picks by dimension: a 2D
    #: particle plot goes to vispy because a matplotlib scatter of ~10^5
    #: points costs more per frame than the physics step it is drawing.
    plotBackend: Optional[str] = None
    #: Forwarded verbatim to `warpSPHPlotting.visualize`'s `backendOptions`.
    #: E.g. `{'jupyter_backend': 'image', 'app_backend': 'egl'}` to render
    #: vispy fully offscreen (headless GL, no window/widget) and push frames
    #: as plain Jupyter image updates -- for notebooks over a remote-SSH
    #: connection where the `jupyter_rfb` widget's comm channel to the
    #: browser does not come up, even though the kernel itself renders fine.
    plotBackendOptions: Optional[Dict[str, Any]] = None
    #: Without a live window (`show=False`) and with the vispy backend, render
    #: the frames on a worker thread through EGL, overlapping the steps that
    #: follow (`runner.py:_RenderThread`); the same frames. Off: render on the
    #: loop's thread.
    asyncPlot: bool = True
    store: bool = False
    #: 'states' writes one HDF5 file per stored step (the examples' pattern);
    #: 'trajectory' writes a single growing trajectory.h5 (the datagen pattern).
    storeMode: str = 'states'
    storeInterval: int = 50
    #: Absolute simulated-time grid spacing for accepted trajectory frames.
    exportInterval: float = 0.002
    exportRoot: Optional[str] = None
    #: Path to a `storeMode='states'` checkpoint (`.../trajectory/state_NNNN.h5`,
    #: `initialState.h5`, or `finalState.h5`) to resume from, instead of
    #: `case.initialConditions`' fresh t=0 state. The case/spec must still
    #: describe the SAME configuration (nx, params, scheme, ...) the
    #: checkpoint was written under -- this replaces the particle state and
    #: simulated time only, not domain/config setup, so a mismatched spec
    #: loads a state whose shapes/geometry don't match what the rest of the
    #: run expects. `None`: a normal fresh-start run (default).
    resumeFrom: Optional[str] = None
    #: The checkpoint's own absolute step number (e.g. 64000 for
    #: `state_64000.h5`) -- offsets every step number this run reports
    #: (diagnostics' `step` column, `postStep`'s step arg, stored checkpoint
    #: filenames) so they read as a continuation of the original run rather
    #: than restarting from 0. Ignored when `resumeFrom` is unset.
    resumeStepOffset: int = 0
    video: bool = False
    #: `None` means "when a terminal is watching". Redirected to a file, a tqdm
    #: bar writes a carriage-return smear that buries the report an unattended
    #: run exists to produce, so it is off unless asked for.
    progress: Optional[bool] = None
    verbose: bool = False
    #: Suppress the setup banner, the progress bar and the completion report.
    #: Everything a run says about itself goes through these three, so this is
    #: the one switch that makes a run silent -- except that an explicit
    #: `progress=True` keeps the bar (the probes' "no banner, rows streaming").
    #: Warnings such as the velocity alarm are always printed.
    quiet: bool = False

    # --- case-specific knobs ------------------------------------------------
    params: Dict[str, Any] = field(default_factory=dict)
    #: Validated numerical overrides, applied after the case's configureScheme.
    schemeOverrides: Dict[str, Any] = field(default_factory=dict)
    #: Original versioned document for provenance; absent for the legacy API.
    configuration: Optional[Dict[str, Any]] = None

    # -- convenience ---------------------------------------------------------

    def param(self, name: str, default: Any = None) -> Any:
        return self.params.get(name, default)

    def merged(self, **overrides) -> 'CaseSpec':
        """A copy with `overrides` applied; `params` is merged, not replaced."""
        params = dict(self.params)
        params.update(overrides.pop('params', {}) or {})
        return replace(self, params=params, **overrides)

    # -- serialisation -------------------------------------------------------

    def toDict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def fromDict(cls, data: Dict[str, Any], *, strict: bool = True) -> 'CaseSpec':
        """Build a spec from a dict, routing unknown keys into `params`.

        Unknown keys are only tolerated when they were declared by a case (the
        caller pre-seeds `params`); with `strict` they otherwise raise, so a
        typo in a sweep file fails loudly instead of being silently ignored.
        """
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        params = dict(kwargs.pop('params', {}) or {})
        if extra:
            if strict:
                raise ValueError(
                    f"Unknown CaseSpec fields: {sorted(extra)}. Case-specific knobs "
                    f"belong under 'params'."
                )
            params.update(extra)
        return cls(params=params, **kwargs)

    @classmethod
    def load(cls, path: str, *, strict: bool = True) -> 'CaseSpec':
        """Read a spec from a ``.json``, ``.yaml`` or ``.yml`` file."""
        return cls.fromDict(_readMapping(path), strict=strict)

    def save(self, path: str) -> str:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, 'w') as f:
            if os.path.splitext(path)[1].lower() in ('.yaml', '.yml'):
                import yaml
                yaml.safe_dump(self.toDict(), f, sort_keys=False)
            else:
                json.dump(self.toDict(), f, indent=4)
        return path


# -- argparse generation -----------------------------------------------------

#: Short options for the flags reached for often enough to earn one.
_SHORT_FLAGS = {'quiet': '-q', 'verbose': '-v'}

#: One line per :class:`CaseSpec` field, shown by ``--help``. Without these the
#: help is a list of field names restating themselves, and the only description
#: of what any of them mean lives in the README.
_FIELD_HELP = {
    'caseName': 'name used for the export directory and the banner',
    # -- discretisation --
    'nx': 'particles across the domain at the base resolution',
    'dim': 'spatial dimension (1, 2 or 3)',
    'L': 'domain edge length',
    'n_h': 'neighbours per smoothing length; converted to targetNeighbors',
    'calibrateNormalization': 'calibrate lattice sums by 1/L; native IISPH/DFSPH apply the factor '
                              'once to initial particle and solid masses, while other schemes normalize the kernel',
    'densityCorrection': 'subtract eps m W(0,h) from the raw density (Dehnen & Aly '
                         '2012 eq. 18/19, constants from warpSPHCore.util.densityCorrection); '
                         'off by default',
    'periodic': 'wrap the domain at its edges',
    # -- operators --
    'kernel': 'SPH kernel function',
    'integrationScheme': 'time integrator, from warpSPHIntegrators',
    'supportMode': 'how a pair\'s two support radii combine into one',
    'gradientMode': 'gradient discretisation',
    'laplacianMode': 'Laplacian discretisation',
    'samplingScheme': 'how the initial particles are placed',
    'verletScale': "neighbour-list padding factor; unset uses the scheme's own",
    # -- time stepping --
    'tLimit': 'simulated time to stop at',
    'dt': 'fixed timestep; unset lets the case derive one',
    'adaptiveDt': 'recompute dt each step from the CFL condition',
    'cflFactor': 'CFL safety factor, when adaptiveDt is on',
    'minDt': 'floor on the adaptive timestep',
    'maxDt': 'ceiling on the adaptive timestep',
    'nSteps': 'stop after this many steps instead of at tLimit',
    'stallDtSteps': 'abort once dt has sat at minDt for this many consecutive '
                    'steps (a stuck-dt watchdog); unset disables it',
    'stallProgress': 'abort once the last 1000 steps advanced sim time by less '
                     'than this fraction of tLimit (catches dt hovering just '
                     'above minDt); unset disables it',
    'velocityAlarmFactor': 'warn (the run continues) when max |v| exceeds this multiple '
                           'of the expected velocity; 0 disables it',
    'velocityScale': "expected velocity for the alarm; unset uses the case's own, "
                     'else an estimate from the initial state',
    'velocityAlarmPlotInterval': 'while the velocity alarm is active, draw a frame every '
                                 'this many steps (needs --plot); unset leaves frames alone',
    'velocityAlarmStopRatio': 'stop the run once max |v| exceeds this multiple of the '
                              'expected velocity; unset: the alarm never stops a run',
    # -- runtime --
    'precision': 'scalar precision; resolved before import, so pass it to '
                 'warpsph-run rather than to a case module',
    'device': "torch device; unset picks cuda:0 when one is available",
    'execution': "eager, graph (CUDA-graph replay where the scheme supports it) or auto (graph below a per-scheme particle count); unset: eager",
    'graphMaxParticles': "execution=auto: graph below this many particles; unset uses the per-scheme table",
    'iterationChecks': "relaxed-Jacobi loops read their convergence test back every iteration ('every') or at learned checkpoints ('adaptive', default)",
    'krylovCheckEvery': 'Krylov solvers read their still-running flag every this many iterations; unset: 8',
    'cudaGraph': 'legacy spelling of --execution graph / eager',
    'coverageRetries': 'Morton mode: maximum complete implicit-step retries after coverage loss (0 disables retries)',
    'particleOrder': 'input (default) or morton: fixed-count accepted layouts for audited CompSPH/CRK and native WCSPH/ACSPH/IISPH/DFSPH routes',
    'neighborOmitI': 'omit redundant COO row indices; default on for compressible schemes, off for other families pending qualification',
    'neighborBackend': 'neighborhood implementation: auto follows core operators; warp/native selects search independently',
    'pipelineOutputs': 'with a whole-step graph, compute step n\'s diagnostics while step n+1 replays (default on)',
    # -- output --
    'plot': 'draw frames while the run proceeds',
    'plotInterval': 'steps between drawn frames',
    'show': 'open a live window; ignored when no interactive backend exists',
    'holdPlot': 'block on the final figure instead of closing it',
    'plotBackend': 'matplotlib, vispy or pyVista; unset picks by dimension',
    'store': 'write simulation state to HDF5',
    'storeMode': 'states = one file per stored step; trajectory = one growing file',
    'storeInterval': 'steps between stored states (storeMode=states)',
    'exportInterval': 'simulated-time grid spacing for accepted trajectory frames',
    'exportRoot': "parent directory for run folders; unset uses "
                  "$WARPSPH_EXPORT_ROOT, else 'export'",
    'resumeFrom': 'path to a storeMode=states checkpoint .h5 to resume from '
                  '(replaces the state/time case.initialConditions would set)',
    'resumeStepOffset': "the checkpoint's own absolute step number, so this "
                        "run's step numbering continues from there",
    'video': 'encode the exported frames with ffmpeg; skipped if it is missing',
    'progress': 'show a progress bar; unset means "when a terminal is watching"',
    'verbose': 'print extra detail during setup',
    'quiet': 'suppress the banner, the progress bar (unless --progress) and the completion report',
}

def enumChoices() -> Dict[str, List[str]]:
    """Accepted enum values and fixed string policy options.

    The enums are the authority on what is accepted, so ``--help`` reports their
    members rather than repeating a list here that would drift out of date.

    Imported lazily: these come from ``warpSPHCore``/``warpSPHIntegrators``,
    which resolve precision on first import, and building a parser must not
    force that choice.
    """
    from warpSPHIntegrators.schemes import IntegrationSchemeType
    from warpSPHCore import (GradientScheme, KernelFunctions, LaplacianScheme,
                             SupportScheme)
    from ..geometry import SamplingScheme
    byField = {
        'kernel': KernelFunctions,
        'supportMode': SupportScheme,
        'gradientMode': GradientScheme,
        'laplacianMode': LaplacianScheme,
        'samplingScheme': SamplingScheme,
        'integrationScheme': IntegrationSchemeType,
    }
    return {**{name: [m.name for m in enumClass] for name, enumClass in byField.items()},
            'particleOrder': ['input', 'morton']}


def _addField(parser: argparse.ArgumentParser, name: str, default: Any, annotation: Any, help: str):
    """Declare one flag, inferring its type from the dataclass default."""
    short = _SHORT_FLAGS.get(name)
    # `Optional[bool]` (e.g. `progress`, None = "decide for me") is a boolean
    # flag too; with the float fallback below `--progress` took a number.
    if isinstance(default, bool) or (default is None and 'bool' in str(annotation)):
        # store_true would make `plot: true` in a config file un-overridable from
        # the CLI, so both polarities get a flag. BooleanOptionalAction keeps the
        # default at None -- which is what distinguishes "not passed" from
        # "passed the default" -- while listing `--no-x` next to `--x` in the
        # help, so the negation is discoverable rather than merely present.
        names = [f'--{name}'] + ([short] if short else [])
        parser.add_argument(*names, dest=name, action=argparse.BooleanOptionalAction,
                            default=None, help=help)
        return

    kind = float
    if isinstance(default, int):
        kind = int
    elif isinstance(default, str):
        kind = str
    elif default is None:
        # Optional[...] fields: fall back to the annotation.
        text = str(annotation)
        kind = int if 'int' in text and 'float' not in text else (str if 'str' in text else float)
    parser.add_argument(f'--{name}', dest=name, type=kind, default=None, help=help)


def schemeNames() -> List[str]:
    """Every solver name `--scheme` accepts, across the five scheme families."""
    from ..enumTypes import (ArtificialCompressibleSPHScheme, CompressibleSPHScheme,
                             IncompressibleSPHScheme, WaveEquationScheme,
                             WeaklyCompressibleSPHScheme)
    return [member.name
            for enumClass in (CompressibleSPHScheme, WeaklyCompressibleSPHScheme,
                              IncompressibleSPHScheme, ArtificialCompressibleSPHScheme,
                              WaveEquationScheme)
            for member in enumClass]


def buildArgumentParser(description: str = 'Run a warpSPH case.',
                        caseParams: Optional[Dict[str, Any]] = None,
                        defaults: Optional[Dict[str, Any]] = None,
                        parameterDefinitions: Optional[Dict[str, Any]] = None) -> argparse.ArgumentParser:
    """An argparse parser covering every :class:`CaseSpec` field.

    `caseParams` are the case's own knobs and their defaults; each becomes a
    flag that lands in ``CaseSpec.params`` instead of a top-level field.

    `defaults` are the *case's* resolved defaults, used for the help text only.
    Without them ``--help`` reports the generic :class:`CaseSpec` value -- it
    would tell you Sod runs a Wendland2 kernel when the case actually sets B7.
    The flags themselves still default to ``None``, which is what keeps
    "not passed" distinguishable from "passed the default".
    """
    parser = argparse.ArgumentParser(description=description)
    try:
        choices = enumChoices()
    except ImportError:
        # Building a parser is also how `--help` is produced, which must keep
        # working without the whole stack importable; the values are then just
        # absent from the help rather than fatal.
        choices = {}
    parser.add_argument('--config', type=str, default=None,
                        help='JSON/YAML file of CaseSpec fields. CLI flags override it.')
    parser.add_argument('--saveConfig', type=str, default=None,
                        help='Write the fully resolved spec to this path and continue.')

    for f in fields(CaseSpec):
        if f.name in ('params', 'plotBackendOptions', 'schemeOverrides', 'configuration'):
            continue
        shown = (defaults or {}).get(f.name, f.default)
        if f.name == 'scheme':
            helpText = (f'solver to run (default: {shown!r}). '
                        f'One of: {", ".join(schemeNames())}')
        else:
            helpText = f'{_FIELD_HELP.get(f.name, f.name)} (default: {shown!r})'
            if f.name in choices:
                helpText += f'. One of: {", ".join(choices[f.name])}'
        # Type inference stays on the dataclass default/annotation: a case
        # default of a different type must not change the flag's type.
        _addField(parser, f.name, f.default, f.type, helpText)

    parser.add_argument('--describeConfig', metavar='JSON', help='Write the case/solver JSON schema and exit.')
    parser.add_argument('--parameterReference', metavar='MARKDOWN', help='Write generated parameter documentation and exit.')
    parser.add_argument('--checkConfig', action='store_true', help='Configure and validate without sampling particles or stepping.')
    parser.add_argument('--saveResolvedConfig', metavar='JSON', help='Write actual configuration and package versions after setup.')

    configOnly = []
    for name, value in (caseParams or {}).items():
        # A list/dict-valued parameter (Woodward-Colella's shock regions, the
        # dam break's gravity vector) has no sensible flag form -- argparse
        # would infer `float` from it. Those stay settable via --config only.
        descriptor = (parameterDefinitions or {}).get(name)
        if isinstance(value, (list, dict)) or (descriptor and descriptor.kind in ('object', 'array')):
            configOnly.append(name)
            continue
        annotation = {'number': float, 'integer': int, 'boolean': 'Optional[bool]',
                      'string': str}.get(descriptor.kind, type(value)) if descriptor else type(value)
        helpText = descriptor.description if descriptor else 'case parameter'
        _addField(parser, name, value, annotation, f'{helpText} (default: {value!r})')

    if configOnly:
        # Silently dropping these leaves no way to find out they exist.
        parser.epilog = ('case parameters settable only through --config (their '
                         'values are lists or mappings): ' + ', '.join(sorted(configOnly)))

    return parser


def specFromArgs(args: argparse.Namespace,
                 caseParams: Optional[Dict[str, Any]] = None,
                 defaults: Optional[Dict[str, Any]] = None, *, case=None) -> CaseSpec:
    """Resolve a spec from parsed args.

    Precedence, lowest to highest: :class:`CaseSpec` defaults, the case's own
    `defaults`, the ``--config`` file, then explicitly passed CLI flags. Flags
    default to ``None`` so "not passed" is distinguishable from "passed the
    default value" -- which is what makes a config file overridable at all.
    """
    caseParams = dict(caseParams or {})
    known = {f.name for f in fields(CaseSpec)}

    spec = CaseSpec(params=dict(caseParams))
    if defaults:
        spec = spec.merged(**{k: v for k, v in defaults.items() if k in known},
                           params={k: v for k, v in defaults.items() if k not in known})

    explicit = set()
    config = getattr(args, 'config', None)
    if config:
        raw = _readMapping(config)
        # Only keys actually present in the file participate; a file that omits
        # `nx` must not clobber a case default with CaseSpec's generic one.
        present = {k: v for k, v in raw.items() if k in known and k != 'params'}
        explicit.update(present)
        extra = {k: v for k, v in raw.items() if k not in known}
        spec = spec.merged(**present, params={**(raw.get('params') or {}), **extra})

    overrides = {}
    params = dict(spec.params)
    for name, value in vars(args).items():
        if value is None or name in ('config', 'saveConfig', 'describeConfig', 'parameterReference', 'checkConfig', 'saveResolvedConfig'):
            continue
        if name in known:
            overrides[name] = value
        else:
            params[name] = value

    spec = spec.merged(**overrides, params=params)
    if case is not None:
        from .configuration import resolveSimulationChoices
        spec = resolveSimulationChoices(case, spec, explicit | overrides.keys())

    if getattr(args, 'saveConfig', None):
        spec.save(args.saveConfig)

    return spec
