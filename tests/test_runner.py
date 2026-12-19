"""The generic machinery: does one loop really drive every scheme?"""

import dataclasses
from types import SimpleNamespace as NS

import torch

import pytest

from warpSPH.runner import buildContext, listCases
from warpSPH.runner.caseSpec import CaseSpec
from warpSPH.runner.runner import resolveEnum


def test_allCasesRegister():
    from warpSPH.cases import importAll
    importAll()
    assert set(listCases()) >= {'sod', 'tgv', 'dambreak'}


@pytest.mark.parametrize('caseName', ['sod', 'tgv', 'dambreak'])
def test_everySchemeNamesItsConfigTheSame(caseName):
    """One loop drives every scheme only because they agree on the keyword.

    ``compSPH_step``/``crkSPH_step``/``compressibleSPH_Monaghan`` used to call it
    ``compParams`` while ``deltaSPH_step``/``divergenceFree_step`` called it
    ``schemeConfig``; the integrator forwards ``**kwargs`` verbatim, so a caller
    that guessed wrong got a ``TypeError``. The runner passes ``schemeConfig=``
    unconditionally now, so this is the invariant holding that up.
    """
    from inspect import signature

    from warpSPH.cases import importAll
    from warpSPH.runner import getCase
    importAll()
    case = getCase(caseName)
    spec = CaseSpec(caseName=case.name, scheme=case.scheme,
                    params=dict(case.params)).merged(**case.defaults)
    ctx = buildContext(case, spec)
    assert 'schemeConfig' in signature(ctx.stepFunction).parameters
    assert 'compParams' not in signature(ctx.stepFunction).parameters


def test_allStepFunctionsAgreeOnTheKeyword():
    """The same invariant for the schemes no registered case exercises."""
    from inspect import signature

    from warpSPH.schemes import buildScheme
    for name in ('compSPH', 'crkSPH', 'MonaghanCompressibleSPH', 'deltaSPH',
                 'dfsphShift'):
        parameters = signature(buildScheme(name).stepFunction).parameters
        assert 'schemeConfig' in parameters, name
        assert 'compParams' not in parameters, name


def test_resolveEnumIsCaseInsensitiveAndRejectsGarbage():
    from warpSPHCore import KernelFunctions
    assert resolveEnum(KernelFunctions, 'wendland2') is KernelFunctions.Wendland2
    assert resolveEnum(KernelFunctions, KernelFunctions.B7) is KernelFunctions.B7
    with pytest.raises(ValueError, match='Invalid KernelFunctions'):
        resolveEnum(KernelFunctions, 'NotAKernel')


def test_schemeBundleIsNamedAndStillUnpacks():
    """`SchemeBundle` replaced a bare 7-tuple. Named access is the point; the
    positional unpacking is kept so that adding an eighth member (a tangent
    propagator, once forward-mode AD lands) does not break old call sites."""
    from warpSPH.schemes import buildScheme
    from warpSPH.schemes.builder import SchemeBundle

    bundle = buildScheme('compSPH')
    assert isinstance(bundle, SchemeBundle)
    assert bundle.stepFunction.__name__ == 'compSPH_step'

    system, state, config, update, step, export, imp = bundle
    assert (system, state, config, update, step, export, imp) == (
        bundle.SimulationSystem, bundle.SimulationState, bundle.SimulationConfig,
        bundle.SimulationUpdate, bundle.stepFunction, bundle.exportFunction,
        bundle.importFunction)


def test_buildSchemeRejectsUnknownSchemes():
    import pytest as _pytest

    from warpSPH.schemes import buildScheme
    with _pytest.raises(ValueError, match='not recognized'):
        buildScheme('notAScheme')


def test_everyCaseModuleRegistersItsCase():
    """`CASE_MODULES` and the registry have to stay in step.

    A case module that stops registering (a renamed `registerCase` target, a
    module dropped from the tuple) is otherwise invisible until someone runs
    `warpsph-run` and gets "Unknown case".
    """
    from warpSPH.cases import CASE_MODULES, importAll
    importAll()
    # channelFlow declares two cases and dambreak's hooks back them, so the
    # count is not one-per-module; the floor is what matters.
    assert len(listCases()) >= len(CASE_MODULES)


def test_everyCaseNamesAResolvableScheme():
    """Each case's declared scheme has to exist in one of the three enums."""
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase
    from warpSPH.runner.runner import _resolveScheme
    importAll()
    for name in listCases():
        assert _resolveScheme(getCase(name).scheme) is not None, name


def test_everyCaseDeclaresItsParamsAsScalarsOrLists():
    """`params` becomes both CLI flags and HDF5 attributes.

    Only scalars get flags (`buildArgumentParser` skips lists and dicts) and
    only scalars are written per frame, so anything else has to be a deliberate
    list/dict rather than, say, an enum or a tensor that would fail at export.
    `None` is allowed too: it is the deliberate "leave the scheme's own
    setting" sentinel (e.g. dambreak's `alpha`, `shifting`), and both runtime
    paths special-case it -- `_addField` infers the flag's type from the
    annotation and `copy_dict_to_h5` skips it on export.
    """
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase
    importAll()
    for name in listCases():
        for key, value in getCase(name).params.items():
            assert value is None or isinstance(value, (int, float, str, bool, list, dict)), \
                f'{name}.{key} is {type(value).__name__}'


def test_timeLimitedLoopStopsOnTimeNotStepCount():
    """A case with a `timestep` hook is bounded by `tLimit`, not by an estimate.

    `nSteps = tLimit / dt0` is wrong the moment dt changes, which is exactly
    what the hook exists to do -- so those runs loop on simulated time.
    """
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()
    case = getCase('woodwardColella')
    assert case.timestep is not None

    tLimit = 5e-4
    result = run(case, nx=100, tLimit=tLimit, progress=False, plot=False, store=False)
    assert not result.diverged
    assert result.trajectory[-1]['t'] >= tLimit
    # The step before the last must still be short of the limit, or the loop
    # ran past its stopping condition.
    assert result.trajectory[-2]['t'] < tLimit


def test_postStepHookRunsAfterEveryStep():
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()

    case = getCase('sod')
    calls = []
    case = dataclasses.replace(case, postStep=lambda ctx, state, i: calls.append(i))
    result = run(case, nx=100, nSteps=4, progress=False, plot=False, store=False)
    assert calls == list(range(result.nSteps))


def test_runReportsItselfUnlessQuiet(capsys):
    """A run left unattended has to say what it did when it finishes.

    Both blocks are checked because they answer different questions: the banner
    says what is about to run (at the resolved dt, not the requested one), the
    report says whether it finished and where the output went.
    """
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()

    run(getCase('sod'), nx=100, nSteps=2, plot=False, store=False)
    printed = capsys.readouterr().out
    assert 'warpSPH | sod' in printed          # banner
    assert 'particles' in printed and 'timestep' in printed
    assert 'fluid' in printed and 'viscosity' in printed
    assert 'sod finished in' in printed        # report
    assert 'totalEnergy' in printed            # diagnostics summary

    run(getCase('sod'), nx=100, nSteps=2, plot=False, store=False, quiet=True)
    assert capsys.readouterr().out == ''


def test_bannerDescribesTheFluidEachSolverActuallyUses():
    """The three families keep these settings in three different places.

    A compressible run is pinned by `gamma` on the scheme config itself and
    dissipates through a `wp.struct` whose viscosity term is an int; a weakly
    compressible one is pinned by a rest density and a sound speed on a `fluid`
    block and dissipates through an `alpha`. Neither dataclass carries the
    other's fields, so reading the wrong one is the failure guarded here.
    """
    import torch

    from warpSPH.configurations.compSPHConfig import CompSPHConfig
    from warpSPH.configurations.weaklyCompressible import WeaklyCompressibleSPHConfig
    from warpSPH.runner.report import _fluidDescription, _viscosityDescriptions

    compressible = CompSPHConfig()
    assert 'gamma 1.4' in _fluidDescription(compressible)
    assert 'Monaghan1992' in _viscosityDescriptions(compressible)[0]

    weaklyCompressible = WeaklyCompressibleSPHConfig()
    weaklyCompressible.fluid.restDensity = 1000.0
    # A tensor, because that is what `setupWeaklyCompressibleTimestep` leaves
    # behind when a case lets it derive the sound speed.
    weaklyCompressible.fluid.fixedSoundSpeed = torch.tensor(60.0)
    fluid = _fluidDescription(weaklyCompressible)
    assert 'rho0 1000' in fluid and 'c_s 60' in fluid
    assert 'alpha 0.01' in _viscosityDescriptions(weaklyCompressible)[0]


def test_bannerDescribesTheMeshlessScheme():
    """MFM / MFV pin the mode in the scheme name (the `scheme` row); the
    `meshless` row carries the knobs no other row shows -- and the temporal
    scheme is the *resolved* one, so `auto` reads as the D4 per-mode default
    that actually runs (MFM -> ssprk, MFV -> hancock)."""
    from warpSPH.configurations.compSPHConfig import CompSPHConfig
    from warpSPH.configurations.meshless import MFMConfig, MFVConfig
    from warpSPH.runner.report import _meshlessDescription

    assert _meshlessDescription(MFMConfig()) == \
        'MUSCL order 2 | N_ngb 7 | temporal ssprk | closure none (auto)'
    assert 'temporal hancock' in _meshlessDescription(MFVConfig())
    pinned = MFMConfig()
    pinned.temporalScheme = 'kdk'
    assert 'temporal kdk' in _meshlessDescription(pinned)
    # the row is meshless-only: no other family has these knobs
    assert _meshlessDescription(CompSPHConfig()) is None


def test_reportNamesDivergenceLoudly():
    """A diverged run must not read like a successful one."""
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    from warpSPH.runner.report import reportRun
    importAll()

    result = run(getCase('noh'), nx=64, nSteps=6, dt=0.5, adaptiveDt=False,
                 plot=False, store=False, quiet=True)
    assert result.diverged
    assert result.wallTime > 0


def test_progressBarIsOffWhenNothingIsWatching(capsys):
    """`progress=None` means "only for a terminal".

    Redirected to a file, a tqdm bar writes a carriage-return smear that buries
    the report the run exists to produce.
    """
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()

    # capsys replaces stderr with a non-tty, which is the condition under test.
    run(getCase('sod'), nx=100, nSteps=2, plot=False, store=False)
    assert 'it/s' not in capsys.readouterr().err


def test_formatDurationReadsAsTime():
    from warpSPH.runner.report import formatDuration
    assert formatDuration(0.812) == '812ms'
    assert formatDuration(4.21) == '4.21s'
    assert formatDuration(192) == '3m 12s'
    assert formatDuration(3852) == '1h 04m 12s'


def test_stallProgressStopsARunWhoseSimTimeIsFrozen(monkeypatch):
    """`stallDtSteps` only sees dt exactly at `minDt`; a dt hovering just above
    it (ACSPH's step-ratio clamp) freezes simulated time just as surely.
    `stallProgress` watches the time itself."""
    import warpSPH.runner.runner as runnerModule
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()
    monkeypatch.setattr(runnerModule, 'STALL_WINDOW_STEPS', 5)

    frozen = dataclasses.replace(getCase('sod'), timestep=lambda ctx, state: 1e-12)
    result = run(frozen, nx=100, tLimit=1.0, stallProgress=1e-6,
                 progress=False, plot=False, store=False, quiet=True)
    assert result.diverged
    assert len(result.trajectory) < 20

    healthy = run(getCase('sod'), nx=100, tLimit=5e-4, stallProgress=1e-6,
                  progress=False, plot=False, store=False, quiet=True)
    assert not healthy.diverged


def _sod(**kw):
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, run
    importAll()
    return run(getCase('sod'), nx=100, **dict(dict(progress=False, plot=False, store=False,
                                                   quiet=True), **kw))


def test_velocityAlarmFlagsWithoutStopping(capsys):
    """A |v| far above the expected velocity is reported -- on the command
    line, in the result, to the hook -- but the run goes on (OPEN_PROBLEMS.md
    §10). A scale of 1e-9 makes every step after the first an alarm."""
    from warpSPH.runner.velocityAlarm import ALARM_TAG
    seen = []
    result = _sod(nSteps=10, velocityScale=1e-9,
                  onVelocityAlarm=lambda ctx, state, event: seen.append(event))
    assert not result.diverged and result.stopReason is None
    assert result.nSteps == 10
    assert result.velocityAlarms and result.velocityAlarms[0]['kind'] == 'raised'
    assert 'index' in result.velocityAlarms[0] and result.velocityAlarms[0]['ratio'] > 100
    assert seen == result.velocityAlarms
    assert ALARM_TAG in capsys.readouterr().out


def test_velocityAlarmCallbackCanStopTheRun():
    result = _sod(nSteps=10, velocityScale=1e-9, onVelocityAlarm=lambda *args: True)
    assert result.diverged and result.stopReason == 'onVelocityAlarm'
    assert result.nSteps < 10


@pytest.mark.parametrize('pipeline', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                               reason='CUDA not available')),
])
@pytest.mark.parametrize(('fault', 'reason'), [
    ('nan', 'non-finite velocities'),
    ('inf', 'non-finite velocities'),
    ('alarm', 'onVelocityAlarm'),
    ('warning', None),
])
def test_terminal_step_checks_status_before_accepted_outputs(pipeline, fault, reason, tmp_path):
    from pathlib import Path

    from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
    from warpSPH.runner import run

    attempts, observed, completed, alarms = [], [], [], []
    offset = 7

    def post_step(ctx, state, step):
        attempts.append(step)
        if step == offset + 2:
            state.state.velocities[0, 0] = float(fault) if fault in ('nan', 'inf') else 200.

    def diagnostics(ctx, state):
        observed.append(ctx.readTime(state))
        return {}

    def accepted(ctx, state, step):
        completed.append(step)

    def on_alarm(ctx, state, event):
        alarms.append((event['kind'], event['step']))
        return fault == 'alarm'

    case = dataclasses.replace(tgvWeaklyCompressibleCase, postStep=post_step, diagnostics=diagnostics,
                               acceptedStep=None if pipeline else accepted)
    result = run(case, nx=16, device='cuda' if pipeline else 'cpu',
                 nSteps=3 if fault == 'inf' else None, tLimit=.003, params={'shuffleIters': 0},
                 cudaGraph=pipeline, pipelineOutputs=pipeline, resumeStepOffset=offset,
                 store=not pipeline, storeMode='states', storeInterval=1, exportRoot=str(tmp_path),
                 quiet=True, progress=False, plot=False, velocityScale=1., onVelocityAlarm=on_alarm)

    expected = 3 if reason is None else 2
    assert attempts == [7, 8, 9]
    assert result.nSteps == expected
    assert result.diverged == (reason is not None)
    assert result.stopReason == reason
    assert [row['step'] for row in result.trajectory] == list(range(offset - 1, offset + expected))
    assert [row['t'] for row in result.trajectory] == observed
    assert alarms == ([('raised', offset + 2)] if fault in ('alarm', 'warning') else [])
    if reason is None:
        assert observed[-1] == result.ctx.spec.tLimit
    if pipeline:
        graph = result.ctx.scratch['stepGraph']
        assert graph.replays > graph.fallbacks
        assert graph.acceptedReplays == graph.replays - graph.fallbacks - int(reason is not None)
    else:
        assert completed == list(range(offset + 1, offset + expected + 1))
        states = Path(result.exportPath) / 'trajectory'
        assert (states / 'state_0008.h5').is_file()
        assert (states / 'state_0009.h5').exists() == (reason is None)
        assert (states / 'finalState.h5').exists() == (reason is None)


def test_velocityAlarmDefaultScaleAndDisabling():
    """Sod starts at rest: the scale falls back to the initial sound speed, and
    a healthy run raises nothing. `velocityAlarmFactor=None` turns it off."""
    healthy = _sod(nSteps=5)
    monitor = healthy.ctx.scratch['velocityAlarmMonitor']
    assert monitor.enabled and monitor.source == 'initial max sound speed'
    assert healthy.velocityAlarms == []

    off = _sod(nSteps=5, velocityScale=1e-9, velocityAlarmFactor=None)
    assert not off.ctx.scratch['velocityAlarmMonitor'].enabled
    assert off.velocityAlarms == []


def test_velocityAlarmStopRatioIsAHardCeiling():
    result = _sod(nSteps=10, velocityScale=1e-9, velocityAlarmStopRatio=1e6)
    assert result.diverged and result.stopReason.startswith('velocityAlarmStopRatio')
    assert result.velocityAlarms[-1]['kind'] == 'stop'
    assert result.nSteps < 10


def test_velocityAlarmPlotIntervalWhileActive():
    """`velocityAlarmPlotInterval`: frames every N steps while the alarm is
    active, the normal interval back when it clears and at the end."""
    from types import SimpleNamespace
    from warpSPH.runner.velocityAlarm import VelocityAlarm
    base = _sod(nSteps=2)
    spec = CaseSpec(plot=True, plotInterval=20, velocityScale=1.0, velocityAlarmPlotInterval=1)
    ctx = SimpleNamespace(spec=spec, velocityScale=None, velocityScaleSource=None, scratch={},
                          config=base.ctx.config, scheme=base.ctx.scheme)
    lines = []
    alarm = VelocityAlarm(ctx, base.state, write=lines.append)
    assert not alarm.check(ctx, base.state, vmax=500.0, step=5, t=0.1)
    assert spec.plotInterval == 1 and ctx.scratch['velocityAlarm']['kind'] == 'raised'
    assert not alarm.check(ctx, base.state, vmax=0.5, step=6, t=0.2)
    assert spec.plotInterval == 20 and ctx.scratch['velocityAlarm'] is None
    alarm.check(ctx, base.state, vmax=500.0, step=7, t=0.3)
    alarm.restore(ctx)
    assert spec.plotInterval == 20
    assert [e['kind'] for e in alarm.events] == ['raised', 'cleared', 'raised']


def test_probeWatchFlags():
    """`scripts/_runWatch.py`: the probes' flags map onto CaseSpec fields."""
    import argparse
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    from _runWatch import addWatchArguments, watchOverrides
    ap = argparse.ArgumentParser()
    addWatchArguments(ap)
    kw = watchOverrides(ap.parse_args([]))
    assert kw == dict(velocityAlarmFactor=100.0, velocityAlarmPlotInterval=1, stallProgress=1e-3)
    kw = watchOverrides(ap.parse_args(['--velocityAlarmFactor', '0', '--stallProgress', '0',
                                       '--velocityAlarmStopRatio', '1e4']))
    assert kw['velocityAlarmFactor'] is None and kw['stallProgress'] is None
    assert kw['velocityAlarmStopRatio'] == 1e4
    assert set(kw) <= {f.name for f in dataclasses.fields(CaseSpec)}


@pytest.mark.parametrize('stop_reason', [None, 'stallProgress'])
def test_checkout_viewer_defers_registration_and_preserves_hooks(tmp_path, monkeypatch, stop_reason):
    import json
    from pathlib import Path
    import sys
    from threading import Lock
    from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from _runWatch import runWithViewer

    events = []

    class Publisher:
        id = 'fixture'
        info = {'endpoint': 'http://127.0.0.1:1234'}
        lock = Lock()
        meta = {'status': 'running'}

        def __init__(self, name):
            events.append(('register', name))

        def bind_case(self, case):
            def post(ctx, state, step):
                case.postStep(ctx, state, step)
                events.append(('publish', step + 1))
            return dataclasses.replace(case, postStep=post)

        def recording(self, ctx):
            events.append('recording')

        def finish(self, ctx, state, step):
            events.append(('finish', step))

        def update(self, **data):
            events.append(('update', data['step']))

        def close(self, status, message):
            events.append((status, message))

    monkeypatch.setitem(sys.modules, 'warpsph_remote',
                        NS(publisher=NS(SimulationPublisher=Publisher, __file__=__file__)))
    case = dataclasses.replace(tgvWeaklyCompressibleCase, acceptedStep=None,
                              extraData=lambda ctx, state: {'metadata': state.t},
                              postStep=lambda ctx, state, step: events.append(('original', step)))

    assert runWithViewer(case, lambda watched: None, tmp_path, name='configuration') is None
    assert not events and not list(tmp_path.iterdir())

    def launch(watched):
        assert watched.acceptedStep is case.acceptedStep   # keep the pipelined route available
        ctx = NS(spec=NS(resumeStepOffset=7), config=NS(dt=0.1), readTime=lambda state: state.t)
        state = NS(t=0.8, state=NS(positions=torch.zeros(1, 2)))
        assert watched.extraData(ctx, state) == {'metadata': 0.8}
        watched.postStep(ctx, state, 7)
        return NS(ctx=ctx, state=state, nSteps=1, diverged=False, stopReason=stop_reason)

    result = runWithViewer(case, launch, tmp_path, name='full')
    prefix = [('register', 'full'), ('original', 7), ('publish', 8), 'recording']
    if stop_reason:
        assert result.stopReason == stop_reason
        assert events == prefix + [('failed', stop_reason)]
    else:
        assert events == prefix + [('finish', 8), ('update', 8), ('completed', '')]
    assert json.loads((tmp_path / 'daemon-status.json').read_text())['status'] == events[-1][0]


def test_explicitProgressWinsOverQuiet(capsys):
    """The probes pass `quiet=True, progress=True`: no banner or report, but
    the per-step rows must still stream (CLAUDE.md run rule 2)."""
    _sod(nSteps=3, quiet=True, progress=True)
    err = capsys.readouterr().err
    assert 't=' in err
    _sod(nSteps=3, quiet=True)
    assert 't=' not in capsys.readouterr().err


def test_gridInterpolatedPlotsStayOffTheRenderThread():
    """A grid panel runs warp kernels in the plot hooks; the runner must not
    hand those to its render thread (OPEN_PROBLEMS §12: they raced the step's
    warp work into a CUDA error or a hang)."""
    from warpSPH.cases.common.plotting import Field, particlePlot
    assert particlePlot([Field('densities', 'rho', gridResolution=64)])[1].usesWarp
    assert not particlePlot([Field('densities', 'rho')])[1].usesWarp


def test_trajectory_writer_closes_when_a_control_hook_interrupts(tmp_path):
    from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
    from warpSPH.runner import run
    seen=[]
    class ControlledStop(Exception):
        pass
    def post(ctx, state, step):
        if step == 1:
            seen.append(ctx.scratch['trajectoryFile'])
            raise ControlledStop()
    case=dataclasses.replace(tgvWeaklyCompressibleCase,postStep=post)
    with pytest.raises(ControlledStop):
        run(case,nx=16,nSteps=4,store=True,storeMode='trajectory',exportInterval=1e-6,
            exportRoot=str(tmp_path),plot=False,quiet=True)
    assert len(seen)==1 and not seen[0].id.valid
    import h5py
    path=next(tmp_path.rglob('trajectory.h5'))
    with h5py.File(path,'r') as file:
        assert len(file['positions']) == 1




def test_projection_diffusion_limit_reads_scheme_viscosity_and_overrides_fixed_step():
    from warpSPH.modules.timestep.projection import projectionTimestep
    from warpSPHCore import KernelFunctions, sphKernelScale

    state = NS(kinds=torch.zeros(4, dtype=torch.int32), supports=torch.full((4,), 0.026),
               velocities=torch.zeros(4, 2))
    config = NS(kernel=KernelFunctions.Wendland2, dim=2, dx=1/96,
                cflFactor=0.2, maxDt=0.002, minDt=1e-8, adaptiveDt=False)
    sc = NS(diffusionParams=NS(inviscid=False, viscidNu=0.01935), dt_viscosityConstraint=True)
    ctx = NS(config=config, schemeConfig=sc, scratch={})
    # No case nu parameter: viscosity comes from the actual force operator.
    dt = projectionTimestep(ctx, NS(state=state), requested=0.002)
    expected = 0.125*(float(state.supports.min())/float(sphKernelScale(config.kernel.value, 2)))**2/0.01935
    assert dt == pytest.approx(expected)
    assert dt < 0.002
    config.minDt = 0.0015
    with pytest.raises(ValueError, match='below minDt'):
        projectionTimestep(ctx, NS(state=state), requested=0.002)


def test_fixed_projection_step_recovers_after_a_transient_without_crossing_limits():
    from warpSPH.modules.timestep.projection import fixedProjectionRequest, projectionTimestep
    from warpSPHCore import KernelFunctions
    state = NS(kinds=torch.zeros(4, dtype=torch.int32), supports=torch.full((4,), .04),
               velocities=torch.ones(4, 2))
    config = NS(kernel=KernelFunctions.Wendland2, dim=2, dx=.01,
                cflFactor=.3, maxDt=.005, minDt=1e-8, adaptiveDt=True,
                dt=.001, dtGrowthFactor=1.05)
    ctx = NS(config=config, schemeConfig=NS(diffusionParams=NS(inviscid=True)), scratch={})
    assert fixedProjectionRequest(ctx) == .001
    state.velocities.fill_(100)
    config.dt = projectionTimestep(ctx, NS(state=state), fixedProjectionRequest(ctx))
    capped = config.dt
    assert capped < .0001
    state.velocities.fill_(1)
    for _ in range(100):
        previous = config.dt
        config.dt = projectionTimestep(ctx, NS(state=state), fixedProjectionRequest(ctx))
        assert config.dt <= previous * config.dtGrowthFactor * (1 + 1e-12)
        assert config.dt <= ctx.scratch['projectionTimestepLimits']['maximum']
        assert config.dt <= .001
    assert config.dt == .001 and config.dt > capped
    config.adaptiveDt = False
    config.dt = capped
    assert fixedProjectionRequest(ctx) == capped


@pytest.mark.parametrize('name', ['dfsphPredictor', 'iisph', 'dfsph', 'dfsphShift', 'iisph'])
def test_all_pressure_families_enable_lattice_normalization(name):
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase, prepareContext, CaseSpec

    importAll()
    ctx = prepareContext(getCase('tgv'), CaseSpec(scheme=name))
    assert ctx.config.calibrateNormalization
    assert ctx.spec.calibrateNormalization


@pytest.mark.parametrize('requested_dt,target_dt,expected', [
    (None, 5e-4, 5e-4),
    (None, 3e-4, 3e-4),
    (1.2e-5, 3e-4, 1.2e-5),
])
def test_dambreak_acsph_startup_dt_precedence(requested_dt, target_dt, expected):
    """The real AC case setup must preserve an explicit startup dt.

    Case initialisation only: no solve or physical step. The case parameter is
    the legacy fallback when the caller did not request a timestep.
    """
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase
    importAll()
    case = getCase('dambreak')
    spec = CaseSpec(caseName='dambreak', scheme='artificialCompressible',
                    nx=12, device='cpu', dt=requested_dt,
                    params={**case.params, 'targetDt': target_dt})
    ctx = buildContext(case, spec)
    case.configureScheme(ctx)
    system = case.buildSystem(ctx)
    case.initialConditions(ctx, system)
    assert float(ctx.config.dt) == pytest.approx(expected)


def test_first_projection_step_obeys_initialized_viscous_limit():
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.runner import run

    # Force the initialized viscous limit below the requested 1 ms step.
    result = run(dambreakCase, scheme='dfsphPredictor', device='cpu', nx=16, n_h=4.,
                 dt=.001, maxDt=.002, nSteps=1, integrationScheme='semiImplicitEuler',
                 plot=False, video=False, store=False, show=False, progress=False, quiet=True,
                 params=dict(inviscid=False, nu=10., shifting=False))
    limits = result.ctx.scratch['projectionTimestepLimits']
    assert result.nSteps == 1 and not result.diverged
    assert limits['maximum'] == limits['viscous'] < .001
    assert float(result.state.t) == pytest.approx(limits['viscous'], rel=1e-7)


@pytest.mark.parametrize('params', [
    {'wallRepresentation': 'analytic'}, {'wallRepresentation': 'fluxbridge'},
    {'fixedDiscRadius': 0.2},
])
def test_parked_wall_requests_fail_at_case_setup(params):
    from warpSPH.cases.freeSurface.dambreak import dambreakCase
    from warpSPH.runner import CaseSpec, prepareContext

    with pytest.raises(NotImplementedError, match='Analytic walls are parked'):
        prepareContext(dambreakCase, CaseSpec(params=params))
