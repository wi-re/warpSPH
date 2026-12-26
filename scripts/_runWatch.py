"""Run-watching flags for probe scripts: the velocity alarm and the stall
watchdogs (`src/warpSPH/runner/velocityAlarm.py`, README "Watching a run").

Deliberately free of `warpSPH` imports: a probe builds its parser before it
bootstraps the precision, and importing `warpSPH` first would fix it too
early.

Use::

    from _runWatch import addWatchArguments, watchOverrides
    addWatchArguments(ap)                 # after the script's own flags
    args = ap.parse_args()
    ...
    kw.update(watchOverrides(args))       # into run(case, **kw)
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict


#: Defaults of the `--velocityAlarm*` / `--stall*` flags `addWatchArguments`
#: gives a probe script. Probes record video (CLAUDE.md), so the alarm draws
#: every step while active; a stall watchdog is on, since a runaway that pins
#: dt otherwise burns hours at the floor (FREESLIP_DAMBREAK_FINDINGS.md §1).
#: `stallProgress` 1e-3 = "at this rate the run needs > 1e6 more steps". 1e-4
#: is too lax for a hover: the ACSPH Marrone nx=70 runaway (2026-09-28) sat at
#: dt 2.6e-7 for ~750 steps, 2.6e-4 of tLimit per 1000 steps, which 1e-4 never
#: trips. Healthy runs advance >= 1e-2 of tLimit per 1000 steps (Marrone,
#: sloshing, toys). OPEN_PROBLEMS.md §10 has the run.
PROBE_WATCH_DEFAULTS = dict(velocityAlarmFactor=100.0, velocityScale=None,
                            velocityAlarmPlotInterval=1, velocityAlarmStopRatio=None,
                            stallProgress=1e-3, stallDtSteps=None)


def addWatchArguments(parser, **defaults):
    """Add the run-watching flags to a probe script's `argparse` parser.

    `velocityAlarmFactor`, `velocityScale`, `velocityAlarmPlotInterval`,
    `velocityAlarmStopRatio`, `stallProgress`, `stallDtSteps` -- the same names
    as the `CaseSpec` fields (and as `warpsph-run`'s flags). `defaults`
    overrides `PROBE_WATCH_DEFAULTS` for this script. Pass the parsed args
    through `watchOverrides` into `run(...)`."""
    d = dict(PROBE_WATCH_DEFAULTS, **defaults)
    group = parser.add_argument_group('run watching (runner/velocityAlarm.py, README "Watching a run")')
    group.add_argument('--velocityAlarmFactor', type=float, default=d['velocityAlarmFactor'],
                       help='flag (not stop) when max |v| > this x the expected velocity; '
                            '0 disables (default %(default)s)')
    group.add_argument('--velocityScale', type=float, default=d['velocityScale'],
                       help="expected velocity; unset = the case's own, else an estimate")
    group.add_argument('--velocityAlarmPlotInterval', type=int,
                       default=d['velocityAlarmPlotInterval'],
                       help='frame every N steps while the alarm is active (needs video); '
                            '0 leaves frames alone (default %(default)s)')
    group.add_argument('--velocityAlarmStopRatio', type=float, default=d['velocityAlarmStopRatio'],
                       help='stop once max |v| > this x expected; unset = never')
    group.add_argument('--stallProgress', type=float, default=d['stallProgress'],
                       help='stop once 1000 steps advance sim time by < this x tLimit; '
                            '0 disables (default %(default)s)')
    group.add_argument('--stallDtSteps', type=int, default=d['stallDtSteps'],
                       help='stop once dt sits at minDt for this many steps; unset = never')
    return group


def watchOverrides(args) -> Dict[str, Any]:
    """The `run(...)` keyword overrides for the flags `addWatchArguments` added.
    `0` switches the factor, the plot interval and `stallProgress` off; an
    unset optional flag is left out, so a script's own value for it (e.g. a
    `stallDtSteps` it always passes) survives a `kw.update(...)`."""
    overrides = dict(velocityAlarmFactor=args.velocityAlarmFactor or None,
                     velocityAlarmPlotInterval=args.velocityAlarmPlotInterval or None,
                     stallProgress=args.stallProgress or None)
    for name in ('velocityScale', 'velocityAlarmStopRatio', 'stallDtSteps'):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    return overrides


def requireVispy(case):
    """Require the effective video backend before the first step."""
    setup = case.setupPlot

    def setup_checked(ctx, state):
        if setup is None:
            raise RuntimeError(f'{case.name} has no VisPy plotting hook')
        plotter = setup(ctx, state)
        ctx.scratch['plot'] = plotter  # runner cleanup owns the created plotter
        if ctx.scratch.get('plotBackend') != 'vispy':
            raise RuntimeError(f'{case.name} did not initialize VisPy video')
        return plotter

    setup_checked.usesWarp = getattr(setup, 'usesWarp', False)
    return replace(case, setupPlot=setup_checked)


def withPseudoIterationDiagnostics(case):
    """Expose the existing host-side ACSPH count in probe progress and metrics."""
    def diagnostics(ctx, state):
        row = case.diagnostics(ctx, state) if case.diagnostics else {}
        update = ctx.scratch.get('lastStageUpdate')
        count = getattr(update, 'pseudoIterations', None)
        if isinstance(count, int):
            row['pseudoIterations'] = count
        return row

    return replace(case, diagnostics=diagnostics)


def _fieldPublisher(publisherType, name, fields):
    class FieldPublisher(publisherType):
        _additionalFields = None

        @contextmanager
        def observing(self, ctx, system):
            # The native publisher repeatedly reads state.t while servicing
            # the viewer. Reuse the runner's accepted-time observation.
            self._additionalFields = lambda: fields(ctx, system)
            try:
                yield SimpleNamespace(t=ctx.readTime(system), state=system.state)
            finally:
                self._additionalFields = None

        def snapshot(self, arrays, **metadata):
            if self._additionalFields is not None:
                arrays = dict(arrays)
                arrays.update(self._additionalFields())
            return super().snapshot(arrays, **metadata)

    return FieldPublisher(name)


def runWithViewer(case, launch, output, *, name):
    """Register an observed checkout run through the native publisher.

    `launch` consumes a Case and returns the runner result. Configuration
    queries never call the initial-state hook and need no daemon connection.
    `output` is the per-run directory used by an optional parent supervisor.
    """
    from pathlib import Path
    from shutil import copy2

    if __package__:
        from ._runBudget import publisher_receipt
    else:
        from _runBudget import publisher_receipt

    output = Path(output)
    publisher = None
    fields = case.viewerFields
    bound_case = None
    final = None
    with ExitStack() as receipts:
        def initial(ctx, state):
            nonlocal publisher, bound_case, final
            # extraData also supplies metadata for later HDF5 frames.
            if fields is not None and publisher is not None:
                return case.extraData(ctx, state) if case.extraData else {}
            if publisher is None:
                try:
                    from warpsph_remote import publisher as remote

                    for source in (Path(__file__), Path(__file__).with_name('_runBudget.py')):
                        copy2(source, output / source.name)
                    copy2(remote.__file__, output / 'publisher.py')
                    if fields is not None:
                        publisher = _fieldPublisher(remote.SimulationPublisher, name, fields)
                    else:
                        publisher = remote.SimulationPublisher(name)
                except Exception as error:
                    raise RuntimeError(f'Could not register {name} with warpSPHRemote: {error}') from error
                if fields is None:
                    bound_case = publisher.bind_case(case)
                final = receipts.enter_context(publisher_receipt(publisher, output, name=name))
                print(f'Remote run registered: {publisher.id} at {publisher.info["endpoint"]}', flush=True)
            if fields is None:
                return bound_case.extraData(ctx, state)
            data = case.extraData(ctx, state) if case.extraData else {}
            with publisher.observing(ctx, state) as frame:
                publisher.initial_state(ctx, frame)
            return data

        def post(ctx, state, step):
            bound_case.postStep(ctx, state, step)

        def accepted(ctx, state, step):
            if case.acceptedStep is not None:
                case.acceptedStep(ctx, state, step)
            with publisher.observing(ctx, state) as frame:
                publisher.post_step(ctx, frame, step)

        try:
            hooks = dict(acceptedStep=accepted) if fields is not None else dict(postStep=post)
            result = launch(replace(case, extraData=initial, **hooks))
            if publisher is not None:
                publisher.recording(result.ctx)
                failed = result.diverged or result.stopReason
                if not failed:
                    step = result.ctx.spec.resumeStepOffset + result.nSteps
                    if fields is None:
                        publisher.finish(result.ctx, result.state, step)
                    else:
                        with publisher.observing(result.ctx, result.state) as frame:
                            publisher.finish(result.ctx, frame, step)
                    publisher.update(step=step, time=result.ctx.readTime(result.state),
                                     dt=float(result.ctx.config.dt),
                                     particles=int(result.state.state.positions.shape[0]))
                final['status'] = 'failed' if failed else 'completed'
                publisher.close(final['status'], result.stopReason or '')
            return result
        except BaseException as error:
            if publisher is not None:
                from warpsph_remote.publisher import SimulationStopped

                status = 'stopped' if isinstance(error, SimulationStopped) else 'failed'
                if final is not None:
                    final['status'] = status
                publisher.close(status, str(error))
            raise


def runObserved(run, case, output, *, name, video, daemon, **settings):
    """Run a comparison row with the shared visibility and watchdog controls."""
    options = dict(progress=True, show=False, exportRoot=str(output),
                   velocityAlarmPlotInterval=PROBE_WATCH_DEFAULTS['velocityAlarmPlotInterval'],
                   stallProgress=PROBE_WATCH_DEFAULTS['stallProgress'],
                   plot=video, video=video)
    if video:
        case = requireVispy(case)
        options['plotBackend'] = 'vispy'

    def launch(watched):
        result = run(watched, **options, **settings)
        if video and not result.videoPath and not (result.stopReason or result.diverged):
            result.stopReason = 'Simulation produced no video'
        return result

    if daemon:
        return runWithViewer(case, launch, output, name=name)
    return launch(case)
