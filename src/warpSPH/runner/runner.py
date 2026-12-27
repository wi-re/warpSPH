"""The step loop, once.

`examples/compressible/01-sod/sod_1d.py`,
`examples/incompressible/01-taylor-green-vortex.py` and
`datagen/weaklyCompressible/generator.py` each carried their own copy of: build
config, unpack ``buildScheme``, initialize state, loop the integrator, time it,
accumulate diagnostics, plot every N, export every M, encode a video. This
module is that code, parameterised by a :class:`~warpSPH.runner.case.Case`.
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from warpSPHCore._backend import BACKEND as _runtime_backend
from warpSPHCore import callAudit
from warpSPHCore.profiling import record_function
from warpSPHIntegrators.state.history import clockVersion

from ..configurations import buildConfig
from ..enumTypes import (ArtificialCompressibleSPHScheme, CompressibleSPHScheme,
                         IncompressibleSPHScheme, MagneticSPHScheme, WaveEquationScheme,
                         WeaklyCompressibleSPHScheme)
from ..io.hdf5 import createOutFile
from ..io.export import exportSimulationSystem, prepExport, writeFrame, writeInitialData
from ..modules.timestep import defaultTimestep
from ..schemes import buildScheme
from ..utils import buildDomainDescription
from ..utils.stepDecisions import collectStepDecisions, stepDecisionReadings
from .case import Case, RunContext
from .caseSpec import CaseSpec
from .display import closeWindow, holdWindow
from .media import encodeFrames, _newFrames, _snapshotFrames
from .memory import cudaMemorySummary
from .report import describeRun, quietedWarp, reportRun
from .recovery import RunAllocationError, captureBoundary, recoverAllocation
from .velocityAlarm import VelocityAlarm, maxSpeed


__all__ = ['RunResult', 'RunAllocationError', 'run', 'buildContext', 'resolveEnum']

#: Window of the `CaseSpec.stallProgress` sim-time watchdog, in steps.
STALL_WINDOW_STEPS = 1000


@dataclass
class RunResult:
    """What a run produced, including one diagnostics row per accepted step.

    On a watchdog stop, `state` may hold the rejected attempt for inspection.
    """

    ctx: RunContext
    state: Any
    trajectory: List[Dict[str, float]] = field(default_factory=list)
    exportPath: Optional[str] = None
    videoPath: Optional[str] = None
    nSteps: int = 0
    diverged: bool = False
    #: Why the run stopped early (a watchdog, the non-finite check, or an
    #: `onVelocityAlarm` callback); `None` when it ran to the end.
    stopReason: Optional[str] = None
    #: Every raise / escalation / clear of the velocity alarm
    #: (`runner/velocityAlarm.py`), in order; empty when it never fired.
    velocityAlarms: List[Dict[str, Any]] = field(default_factory=list)
    #: Wall-clock seconds for the whole run, setup included.
    wallTime: float = 0.0

    def series(self, key: str) -> np.ndarray:
        """One diagnostic across the whole run, as an array."""
        return np.array([row[key] for row in self.trajectory if key in row])


def resolveEnum(enumClass, value):
    """Case-insensitive name lookup, passing through values already resolved."""
    if value is None or isinstance(value, enumClass):
        return value
    for member in enumClass:
        if member.name.lower() == str(value).lower():
            return member
    raise ValueError(
        f'Invalid {enumClass.__name__} {value!r}. Valid options are: '
        f'{[m.name for m in enumClass]}'
    )


def _resolveScheme(name: str):
    """Map a scheme name onto its registered enum member."""
    from ..schemes.builder import rejectRetiredScheme
    rejectRetiredScheme(name)
    for enumClass in (CompressibleSPHScheme, WeaklyCompressibleSPHScheme, IncompressibleSPHScheme,
                      ArtificialCompressibleSPHScheme, MagneticSPHScheme, WaveEquationScheme):
        if isinstance(name, enumClass):
            return name
        for member in enumClass:
            if member.name.lower() == str(name).lower():
                return member
    raise ValueError(f'Unknown scheme {name!r}.')


def buildContext(case: Case, spec: CaseSpec) -> RunContext:
    """Resolve a spec into a config, a scheme, and a populated context."""
    # Idempotent, and cheap once done. Running a case module directly imports
    # warpSPH without going through warpSPHBootstrap, so warp would otherwise
    # still be uninitialized here and every kernel launch would fail.
    if _runtime_backend == 'warp':
        import warp as wp
        wp.init()

    from warpSPHCore.type_config import get_torch_precision
    from warpSPHIntegrators.schemes import IntegrationSchemeType
    from warpSPHCore import (GradientScheme, KernelFunctions, LaplacianScheme,
                             SupportScheme)
    from ..geometry import SamplingScheme

    device = torch.device(spec.device) if spec.device else (
        torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'))
    dtype = get_torch_precision()

    domain = buildDomainDescription(spec.L, spec.dim, spec.periodic, device, dtype)

    scheme = _resolveScheme(spec.scheme or case.scheme)
    if isinstance(scheme, IncompressibleSPHScheme):
        spec = replace(spec, calibrateNormalization=True)
    integrationSchemeName = spec.integrationScheme

    config, integrator = buildConfig(
        domain=domain,
        dim=spec.dim,
        kernel=resolveEnum(KernelFunctions, spec.kernel),
        n_h=spec.n_h,
        # Summation densities entering a pressure solve must represent the
        # initial rest lattice, rather than its kernel quadrature offset.
        calibrateNormalization=spec.calibrateNormalization,
        densityCorrection=spec.densityCorrection,
        supportMode=resolveEnum(SupportScheme, spec.supportMode),
        gradientMode=resolveEnum(GradientScheme, spec.gradientMode),
        laplacianMode=resolveEnum(LaplacianScheme, spec.laplacianMode),
        integrationScheme=resolveEnum(IntegrationSchemeType, integrationSchemeName),
        samplingScheme=resolveEnum(SamplingScheme, spec.samplingScheme),
        compute={k: v for k, v in dict(execution=spec.execution, graphMaxParticles=spec.graphMaxParticles, iterationChecks=spec.iterationChecks,
                                      krylovCheckEvery=spec.krylovCheckEvery, pipelineOutputs=spec.pipelineOutputs,
                                      neighborBackend=spec.neighborBackend,
                                      neighborOmitI=(isinstance(scheme, CompressibleSPHScheme) if spec.neighborOmitI is None else spec.neighborOmitI)).items() if v is not None},
        verletScale=spec.verletScale,
        device=device,
        dtype=dtype,
        dt=spec.dt,
        minDt=spec.minDt,
        maxDt=spec.maxDt,
        adaptiveDt=spec.adaptiveDt,
        cflFactor=spec.cflFactor,
        nx=spec.nx,
        dx=spec.L / spec.nx,
    )

    bundle = buildScheme(scheme)

    return RunContext(
        spec=spec,
        case=case,
        config=config,
        integrator=integrator,
        schemeConfig=bundle.SimulationConfig() if bundle.residentStep is None else None,
        scheme=scheme,
        device=device,
        dtype=dtype,
        bundle=bundle,
    )




def _scalar(value) -> float:
    return value.detach().cpu().item() if isinstance(value, torch.Tensor) else float(value)


def _scalars(*values) -> List[float]:
    """Several scalars (device tensors or host numbers) with ONE host transfer; each value is
    exactly what `_scalar` returns (a float32 widened to float64 is exact)."""
    tensors = [v for v in values if isinstance(v, torch.Tensor)]
    if len(tensors) <= 1:
        return [_scalar(v) for v in values]
    host = iter(torch.stack([v.detach().reshape(()).double() for v in tensors]).cpu().tolist())
    return [next(host) if isinstance(v, torch.Tensor) else float(v) for v in values]


def _readInputs(system):
    """Remember inputs to a status read before a post-step hook can edit them."""
    return tuple((tensor, clockVersion(tensor)) for tensor in (system.t, system.state.velocities))


def _readMatches(system, inputs):
    return all(tensor is previous and version == oldVersion
               for (tensor, version), (previous, oldVersion) in zip(_readInputs(system), inputs))


def _acceptStepDecisions(stepResult, decisions):
    """Resolve eager checks before the runner publishes anything from this attempt."""
    tensors = [value for decision in decisions if decision.values is not None
               for value in decision.values.reshape(-1).unbind()]
    read = None
    host = []
    if tensors:
        state = stepResult.state
        t, vmax, *host = _scalars(state.t, maxSpeed(state), *tensors)
        read = (_readInputs(state), t, vmax)

    readings = list(stepDecisionReadings(decisions, host))
    for decision, values in readings:
        if decision.redo is not None and decision.redo(values):
            raise RuntimeError('An eager attempt still requires rebuilding its interaction lists')
    for decision, values in readings:
        if decision.apply is not None:
            decision.apply(values, stepResult.state)
    return read


def _readAccepted(ctx, system, nativeLayout, stepRead):
    """Batch the accepted time, speed and optional layout flags together."""
    with record_function("[runner] read time + max speed (non-finite check, velocity alarm)"):
        if stepRead is not None and _readMatches(system, stepRead[0]):
            t, vmax = stepRead[1:]
        elif nativeLayout is None:
            t, vmax = _scalars(system.t, maxSpeed(system))
        else:
            t, vmax, stale = _scalars(system.t, maxSpeed(system), nativeLayout.flags(system, ctx.config))
            nativeLayout.remember(system, ctx.config, stale)
    ctx.recordTime(system, t)
    return t, vmax


def _readResidentStep(ctx, system):
    """Read the resident clock and its fused reductions on the accepted stream."""
    with record_function("[runner] read resident step observation"):
        observation = system.stepObservation()
    ctx.scratch['stepObservation'] = observation
    ctx.recordTime(system, observation['time'])
    ctx.config.dt = observation['dt']
    return observation


def _residentFailure(observation):
    return (f"invalid resident step (step={int(observation['step'])}, "
            f"t={observation['time']:g}, dt={observation['dt']:g}, "
            f"densityStatus={int(observation['densityStatus'])}, "
            f"neighborStatus={int(observation['neighborStatus'])})")


def _rejectNonFiniteStep(result, say, absStep, t, vmax):
    if not math.isfinite(vmax):
        reason = 'non-finite velocities'
    elif not math.isfinite(t):
        reason = 'non-finite simulated time'
    else:
        return False
    say(f'{reason} detected at step {absStep} (t={t:g}); stopping.')
    result.diverged = True
    result.stopReason = reason
    return True


def _alarmStopsStep(ctx, state, result, alarm, say, absStep, t, vmax):
    if not alarm.check(ctx, state, vmax, absStep, t):
        return False
    say(f'velocity alarm stops the run at step {absStep} (t={t:g}): {alarm.stopReason}.')
    result.diverged = True
    result.stopReason = alarm.stopReason
    return True


def _stallWatchdog(ctx, result, say, absStep, t, dtAtFloorStreak, recentTimes):
    spec = ctx.spec
    if spec.stallDtSteps is not None and ctx.config.minDt is not None:
        with record_function("[runner] stall watchdog dt read"):
            dtAtFloor = _scalar(ctx.config.dt) <= ctx.config.minDt * 1.0001
        dtAtFloorStreak = dtAtFloorStreak + 1 if dtAtFloor else 0
        if dtAtFloorStreak >= spec.stallDtSteps:
            say(f'dt has been pinned at the minDt floor '
                f'({ctx.config.minDt:g}) for {dtAtFloorStreak} consecutive '
                f'steps as of step {absStep} (t={t:g}); stopping -- '
                f'simulated time is effectively frozen.')
            result.diverged = True
            result.stopReason = 'stallDtSteps: dt pinned at minDt'
            return dtAtFloorStreak
    if spec.stallProgress is not None and spec.tLimit:
        recentTimes.append(t)
        if len(recentTimes) == recentTimes.maxlen:
            advanced = recentTimes[-1] - recentTimes[0]
            if advanced < spec.stallProgress * spec.tLimit:
                say(f'simulated time advanced {advanced:.3g} '
                    f'over the last {STALL_WINDOW_STEPS} steps as of step {absStep} '
                    f'(t={t:g}), below stallProgress x tLimit = '
                    f'{spec.stallProgress * spec.tLimit:.3g}; stopping -- '
                    f'simulated time is effectively frozen.')
                result.diverged = True
                result.stopReason = 'stallProgress: simulated time frozen'
    return dtAtFloorStreak


class _Timer:
    """CUDA-event timing where available, wall clock otherwise."""

    def __init__(self, device, *, deferred=False):
        self.cuda = torch.cuda.is_available() and device.type == 'cuda'
        self.deferred = deferred

    def __enter__(self):
        if self.cuda:
            self._begin = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)
            self._begin.record()
        else:
            self._begin = time.perf_counter()
        return self

    def __exit__(self, *exc):
        try:
            if self.cuda:
                self._end.record()
                if not self.deferred:
                    with record_function("[runner] step timer (cuda synchronize)"):
                        torch.cuda.synchronize()
                    self._elapsed_ms = self._begin.elapsed_time(self._end)
            else:
                self._elapsed_ms = (time.perf_counter() - self._begin) * 1000.0
        except Exception as secondary:
            if exc[1] is None:
                raise
            exc[1].add_note(f'Step timer cleanup: {type(secondary).__name__}: {secondary}')
        return False

    @property
    def elapsed_ms(self):
        # A deferred timer is read after a blocking read on the same stream.
        if self.cuda and self.deferred:
            return self._begin.elapsed_time(self._end)
        return self._elapsed_ms


def run(case: Case, spec: Optional[CaseSpec] = None, *, onVelocityAlarm=None,
        **overrides) -> RunResult:
    """Run `case` under `spec`, returning the trajectory and final state.

    Keyword `overrides` are applied on top of `spec` (or on top of the case's
    own defaults when no spec is given), so a test can say
    ``run(tgvCase, nx=32, nSteps=20)``.

    `nSteps` counts accepted steps. If `diverged` is true, `state` may
    contain the rejected attempt for inspection. A rejected attempt never
    creates a final checkpoint. For continuation, use a previously written
    accepted checkpoint and follow the restart requirements for its format.

    `onVelocityAlarm(ctx, state, event)` is called whenever the velocity alarm
    (`spec.velocityAlarmFactor`, `runner/velocityAlarm.py`) is raised,
    escalates or clears; `event` is a dict (`kind`, `step`, `t`, `vmax`,
    `ratio`, `scale`, `dt`, and for a raise/escalation the fastest particle's
    `index`/`uid`/`position`). Return `True` to stop the run -- anything else
    lets it continue, e.g. after switching on closer monitoring
    (`ctx.spec.plotInterval = 1`).
    """
    legacySpec = spec is not None
    if spec is None:
        spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params))
        spec = spec.merged(**case.defaults)
    if overrides:
        spec = spec.merged(**overrides)
    if overrides or not legacySpec:
        from .configuration import resolveSimulationChoices
        spec = resolveSimulationChoices(case, spec, overrides, legacy=legacySpec)

    if spec.video and (type(spec.videoFps) is not int or spec.videoFps <= 0):
        raise ValueError('videoFps must be a positive integer')
    startedAt = time.perf_counter()
    with quietedWarp(spec.quiet):
        return _run(case, spec, startedAt, onVelocityAlarm)


def prepareContext(case: Case, spec: CaseSpec) -> RunContext:
    """Configure/validate a case without sampling particles or advancing time."""
    if spec.store and spec.storeMode == 'trajectory':
        _validateExportInterval(spec.exportInterval)
    if spec.particleOrder not in ('input', 'morton'):
        raise ValueError("particleOrder must be 'input' or 'morton'")
    if type(spec.coverageRetries) is not int or spec.coverageRetries < 0:
        raise ValueError('coverageRetries must be a nonnegative integer')
    if (spec.param('wallRepresentation') in ('analytic', 'fluxbridge')
            or spec.param('fixedDiscRadius', 0.)):
        raise NotImplementedError('Analytic walls are parked. Use particle walls.')
    from .configuration import applySchemeOverrides, resolveSimulationChoices
    spec = resolveSimulationChoices(case, spec, legacy=True)
    ctx = buildContext(case, spec)
    commonCRK = ctx.scheme == CompressibleSPHScheme.CRKSPH and spec.schemeOverrides.get('commonDefaults') is True
    if commonCRK:
        from .commonCRK import configureSupport
        configureSupport(ctx.schemeConfig)
    ctx.config._persistentParticleIDs = spec.particleOrder == 'morton'
    if case.configureScheme is not None:
        case.configureScheme(ctx)
    applySchemeOverrides(ctx)
    if isinstance(ctx.scheme, IncompressibleSPHScheme):
        from ..caseUtils.projection import validateProjectionOptions
        validateProjectionOptions(ctx)
    integrationMethod = getattr(ctx.schemeConfig, 'integrationMethod', None) or ctx.bundle.integrationMethod
    if integrationMethod is not None:
        from warpSPHIntegrators.schemes import get_scheme, IntegrationSchemeType
        method = integrationMethod() if callable(integrationMethod) else integrationMethod
        ctx.integrator = get_scheme(method)
        if isinstance(method, IntegrationSchemeType):
            ctx.config.integrationScheme = method
    if ctx.scheme is MagneticSPHScheme.SPMHD:
        from ..configurations.spmhd import SPMHDConfig
        if not isinstance(ctx.schemeConfig, SPMHDConfig):
            raise ValueError('An SPMHD case must configure a deck before building its system')
        if spec.resumeFrom or spec.resumeStepOffset or spec.particleOrder != 'input':
            raise ValueError('SPMHD requires a fresh run in the deck particle order')
        if case.timestep is not None:
            raise ValueError('The SPMHD release clock supplies the timestep')
    if hasattr(ctx.schemeConfig, 'validate'):
        ctx.schemeConfig.validate(ctx.config)
    ctx.bundle = ctx.bundle.configured(ctx.schemeConfig)
    if commonCRK:
        from .commonCRK import checkCommonCRK
        checkCommonCRK(ctx)
        if case.timestep is None:
            ctx.case = replace(case, timestep=defaultTimestep)
    return ctx


def _spatialStepper(ctx, spec, system):
    """Admit the optional fixed-count layout route before creating output files."""
    if spec.particleOrder == 'input':
        return None
    from warpSPHCore.radiusSearch import ChunkedAdjacency
    if isinstance(system.adjacency, ChunkedAdjacency):
        from ..evaluation.chunkedLayout import ChunkedMortonLayout
        def prepare():
            from ..schemes.compressible.compSPH import compSPH_step
            from ..schemes.compressible.crkSPH import crkSPH_step
            native = (compSPH_step if ctx.scheme is CompressibleSPHScheme.CompSPH else
                      crkSPH_step if ctx.scheme is CompressibleSPHScheme.CRKSPH else
                      buildScheme(ctx.scheme).configured(ctx.schemeConfig).stepFunction)
            actual = getattr(ctx.stepFunction, '_particleLayoutNativeRHS', ctx.stepFunction)
            if actual is not native:
                raise ValueError('Morton runner custom RHS requires an explicit input adapter')
            return ChunkedMortonLayout(system, ctx.integrator, ctx.schemeConfig,
                retain_initial_order=ctx.scratch.get('_rowChunkRestartVerified', False))
        comm = system.adjacency.communication
        ctx.scratch['nativeLayout'] = prepare() if comm is None else comm.localPhase('layout:admission', prepare)
        return None
    from ..evaluation import MortonStepper
    if ctx.scheme not in (CompressibleSPHScheme.CompSPH, CompressibleSPHScheme.CRKSPH):
        if not isinstance(ctx.scheme,(WeaklyCompressibleSPHScheme,IncompressibleSPHScheme,ArtificialCompressibleSPHScheme)):
            raise ValueError('Morton runner requires CompSPH or CRKSPH, or an audited native boundary solver')
        if ctx.stepFunction is not buildScheme(ctx.scheme).configured(ctx.schemeConfig).stepFunction:
            raise ValueError('Morton runner custom RHS requires an explicit input adapter')
        from ..evaluation.nativeLayout import NativeMortonLayout
        ctx.scratch['nativeLayout']=NativeMortonLayout(system,ctx.integrator,ctx.schemeConfig,
            retain_initial_order=ctx.scratch.get('nativeRestart',False))
        return None
    from ..schemes.compressible.compSPH import compSPH_step
    from ..schemes.compressible.crkSPH import crkSPH_step
    native = compSPH_step if ctx.scheme is CompressibleSPHScheme.CompSPH else crkSPH_step
    if ctx.stepFunction is not native:
        raise ValueError('Morton runner custom RHS requires an explicit input adapter')
    stepper = MortonStepper(ctx.integrator,max_coverage_retries=spec.coverageRetries)
    stepper.validate(system, config=ctx.config, schemeConfig=ctx.schemeConfig)
    if ctx.scratch['execution'] == 'graph':
        from ..evaluation.nativeLayout import NativeMortonLayout
        ctx.scratch['nativeLayout']=NativeMortonLayout(system,ctx.integrator,ctx.schemeConfig)
        return None
    return stepper


def _checkpointOptions(ctx, state, completedSteps):
    """Accepted control metadata, with numerical memory for a Morton layout."""
    from ..io.checkpointControl import checkpointControl
    options = dict(checkpointControl=checkpointControl(ctx, completedSteps),
                   next_dt=ctx.scratch.get('checkpointOutputDt', ctx.config.dt))
    if ctx.spec.particleOrder != 'morton':
        return options
    options.update(config=ctx.config, schemeConfig=ctx.schemeConfig, integrator=ctx.integrator)
    from ..systems.compSPH import CompSPHSystem
    if type(state) is CompSPHSystem:
        from warpSPHIntegrators.runtime import Continuation
        options.update(continuation=Continuation(state, ctx.scratch.get('checkpointHistory'),
                                                ctx.scratch.get('checkpointPrior')),
                       last_dt=ctx.scratch.get('integratorLastDt'))
    return options


def _run(case: Case, spec: CaseSpec, startedAt: float, onVelocityAlarm=None) -> RunResult:
    ctx = prepareContext(case, spec)
    primary = None
    try:
        return _runContext(ctx, ctx.case, ctx.spec, startedAt, onVelocityAlarm)
    except BaseException as error:
        primary = error
        # Failure exits used to bypass renderer/PNG cleanup, leaving a live EGL
        # context at interpreter teardown. Each cleanup is independent and may
        # never replace the simulation's original exception.
        for cleanup in (lambda: _closeProgress(ctx),
                        lambda: torch.cuda.synchronize(ctx.device) if ctx.device.type == 'cuda' else None,
                        lambda: _drainFrameWrites(), lambda: _teardownPlot(ctx, failed=True)):
            try:
                cleanup()
            except Exception as secondary:
                error.add_note(f'Failure cleanup: {type(secondary).__name__}: {secondary}')
        raise
    finally:
        # Optional adapters may stop at a safe hook boundary by raising. Always
        # finish the recording before they report a terminal run state.
        outFile = ctx.scratch.pop('trajectoryFile', None)
        if outFile is not None:
            try:
                outFile.close()
            except Exception as secondary:
                if primary is None:
                    raise
                primary.add_note(f'Trajectory cleanup: {type(secondary).__name__}: {secondary}')


_COMPRESSIBLE_ELEMENT_SCHEMES = (CompressibleSPHScheme.CRKSPH, CompressibleSPHScheme.CompSPH,
                                 CompressibleSPHScheme.Monaghan, CompressibleSPHScheme.PESPH,
                                 CompressibleSPHScheme.GSPH, CompressibleSPHScheme.MFM,
                                 CompressibleSPHScheme.MFV)


def _requireElementBodies(ctx, system):
    """Reject non-particle bodies a scheme cannot evaluate, before its setup uses them.

    The delta-SPH stage and finalization paths prepare boundary adjacencies
    for the element-wall operations.
    """
    bodies = getattr(system.state, 'rigidBodies', ())
    if all(body.discretization is None for body in bodies):
        return
    if ctx.scheme in _COMPRESSIBLE_ELEMENT_SCHEMES:
        from warpSPHCore.radiusSearch import ChunkedAdjacency
        if _runtime_backend != 'warp' or isinstance(system.adjacency, ChunkedAdjacency):
            raise NotImplementedError('Reflected gas walls require unchunked Warp adjacency')
        from ..modules.compressibleWall.crkIncident import requireCRKWalls
        requireCRKWalls(system.state, ctx.config, ctx.schemeConfig)
        return
    if ctx.scheme not in (WeaklyCompressibleSPHScheme.deltaSPH, WeaklyCompressibleSPHScheme.sun2017DeltaSPH,
                          WeaklyCompressibleSPHScheme.DualSPHysics):
        raise NotImplementedError(f'Non-particle body discretizations are not wired into {ctx.scheme.name}')


def _requireElementTerms(ctx, system):
    """Reject element terms the roster cannot evaluate on the first-step state.

    Runs after any checkpoint restore and its case hook. Planar reflected
    walls also validate the chart at the poses that will take the first step.
    """
    from ..rigidBody.elements import hasElementBodies, placeElementBodies, placeElementGroups, usesElementWalls
    if not hasElementBodies(system.state):
        return
    if ctx.scheme in _COMPRESSIBLE_ELEMENT_SCHEMES:
        planar = ctx.config.domain.dim == 2
        boundary = getattr(system, 'boundaryAdjacency', None)
        if boundary is None or (planar and ctx.spec.resumeFrom):
            system.boundaryAdjacency = placeElementBodies(system.state)
        elif planar:
            placeElementGroups(system.state, boundary)
        if planar:
            from ..modules.compressibleWall.crkIncident import requireCRKReflection
            requireCRKReflection(system.state, ctx.config.domain, system.boundaryAdjacency.groups)
        return
    if usesElementWalls(system.state):
        _requireActiveElementWalls(ctx, system.state)
    from ..modules.momentum.elementWall import requireContinuityWall
    from ..modules.pressure.elementWall import requirePressureWall
    from ..modules.deltaSPH.elementWall import requireViscosityWall
    from ..modules.mdbc.elementWall import requireImpulseWall
    requireContinuityWall(system.state, ctx.config)
    requirePressureWall(system.state, ctx.config, ctx.schemeConfig)
    requireViscosityWall(system.state, ctx.config, ctx.schemeConfig)
    requireImpulseWall(system.state, ctx.config, ctx.schemeConfig)
    system.boundaryAdjacency = placeElementBodies(system.state)


def _requireActiveElementWalls(ctx, state):
    from ..enumTypes import DensityDiffusionScheme
    from ..configurations.moduleConfigurations.shifting import ShiftingScheme
    from ..modules.mdbc._util import stateHasBoundaryParticles
    from ..native import backend

    scheme = ctx.schemeConfig
    if backend() != 'warp' or ctx.scheme not in (WeaklyCompressibleSPHScheme.deltaSPH,
                                                 WeaklyCompressibleSPHScheme.DualSPHysics):
        raise NotImplementedError('Active element walls require Warp delta-SPH or DualSPHysics')
    if stateHasBoundaryParticles(state, ctx.config):
        raise ValueError('An element-only roster cannot own sampled wall rows')
    if scheme.surfaceDetectionConfig.active:
        from ..modules.surfaceDetection.elementWall import requireSurfaceWall
        requireSurfaceWall(state, ctx.config, scheme.surfaceDetectionConfig)
    if scheme.gravityConfig.active and not scheme.elementMirrorPressure:
        raise NotImplementedError('Hydrostatic pressure has no active element-wall closure')
    mode = scheme.diffusionParams.densityDiffusionTerm
    # The mirror pairs p_i with itself. The corresponding wall density is
    # rho_i, so the DDT1 wall factor rho_i/rho_wall - 1 vanishes pointwise.
    # Keep the ordinary fluid sweep, including its write condition.
    mirroredDDT1 = scheme.elementMirrorPressure and mode == DensityDiffusionScheme.dualsphysicsDDT1
    if not mirroredDDT1 and mode not in (
            DensityDiffusionScheme.fourtakas2019, DensityDiffusionScheme.densityOnly,
            DensityDiffusionScheme.dualsphysicsNone):
        raise NotImplementedError('This density-diffusion model has no active element-wall coverage')
    if scheme.freezeDiffusionAcrossStages:
        raise NotImplementedError('Freezing element-wall viscosity across stages is unsupported')
    if scheme.mdbcNoPenShiftMode not in ('off', 'impulse'):
        raise NotImplementedError('Active element contact supports only off or impulse placement')
    shift = scheme.shiftProperties
    if shift.active and (shift.scheme != ShiftingScheme.deltaSPH or shift.iterations != 1
                         or shift.summationDensity or shift.correctdrhodt or shift.correctdvdt):
        raise NotImplementedError('Active element walls support one delta-SPH shift with contact projection')


def _requireDynamicBodies(ctx, system):
    """Reject accelerating bodies a scheme cannot advance, before any step.

    Only the delta-SPH step supplies per-stage body loads and sets the stage
    acceleration of bodies. A dynamic body moves under its weight alone; the
    measured fluid load never moves it. A prescribed body may carry an
    analytic acceleration.
    """
    bodies = getattr(system.state, 'rigidBodies', ())
    if not any(body.dynamic or body.prescribedAcceleration is not None for body in bodies):
        return
    # Presets share the stage implementation that evaluates body rates.
    from ..schemes.weaklyCompressible.deltaSPH import deltaSPH_step
    if buildScheme(ctx.scheme).stepFunction is not deltaSPH_step:
        if any(body.dynamic for body in bodies):
            raise NotImplementedError(f'{ctx.scheme.name} supplies no per-stage loads for dynamic rigid bodies')
        raise NotImplementedError(f'{ctx.scheme.name} does not evaluate prescribed rigid-body accelerations')
    from ..modules.gravity.bodyWeight import requireBodyWeight
    requireBodyWeight(bodies, ctx.schemeConfig.gravityConfig)


def _runContext(ctx, case, spec, startedAt, onVelocityAlarm=None):
    commonCRK = ctx.scheme == CompressibleSPHScheme.CRKSPH and spec.schemeOverrides.get('commonDefaults') is True
    if isinstance(ctx.scheme, IncompressibleSPHScheme):
        from ..modules.timestep.projection import limitProjectionCase
        case = limitProjectionCase(case)
    system = case.buildSystem(ctx)
    residentStep = ctx.bundle.residentStep
    if residentStep is not None:
        residentStep = partial(residentStep, schemeConfig=ctx.schemeConfig,
                               integrator=ctx.integrator.function, stage=ctx.stepFunction,
                               keepStages=spec.store and spec.storeMode == 'states', verbose=spec.verbose)
        ctx.config.domain = system.domain
    if getattr(ctx.schemeConfig, 'crkEvolution', 'summation') in ('spheral', 'paper'):
        state = system.state
        if state.crkMassDensities is None:
            state.crkMassDensities = state.densities.clone()
        if ctx.schemeConfig.crkEvolution=='spheral' and state.crkVolumes is None:
            state.crkVolumes = state.masses/state.densities
    if getattr(ctx.schemeConfig, 'materials', None) is not None:
        from ..modules.eos import evaluateEOS, validateMaterialState
        validateMaterialState(system.state, ctx.schemeConfig)
        state = system.state
        # Existing IC builders prescribe pressure using the scalar closure.
        # Preserve that pressure, converting the energy with the actual material.
        state.entropies, state.internalEnergies, state.pressures, state.soundspeeds = evaluateEOS(
            state.densities, state.materials, ctx.schemeConfig, P=state.pressures)
        state.totalEnergies = state.masses * (state.internalEnergies + 0.5 * state.velocities.square().sum(-1))
        if hasattr(state, 'Q'):
            # The meshless conserved vector must carry the prescribed material
            # energy too; primitive-only initialization is overwritten by Q.
            state.Q = torch.cat((state.masses[:, None], state.masses[:, None]*state.velocities,
                                 state.totalEnergies[:, None]), dim=-1)
        if ctx.config.adaptiveDt:
            from ..modules.timestep import computeTimestep
            ctx.config.dt = computeTimestep(system, ctx.config, ctx.schemeConfig)
    ctx.scratch['initialParticleCount'] = int(system.state.positions.shape[0])
    # How the run executes (`configurations/compute.py`): the scheme's `stepMode`, the spec's `cudaGraph` / `execution` or `config.compute`, and for
    # 'auto' the particle count. The scheme-level graph routes (delta-SPH's right-hand side, ACSPH's dual-time iteration) key on `schemeConfig.cudaGraph`.
    from ..configurations import resolveExecution
    _positions = system.state.positions
    ctx.scratch['execution'] = resolveExecution(ctx.config, ctx.scheme, ctx.schemeConfig, ctx.spec, _positions.shape[0], _positions.shape[1])
    if (ctx.scratch['execution'] == 'graph' and residentStep is None
            and ctx.scheme not in (CompressibleSPHScheme.CompSPH, CompressibleSPHScheme.CRKSPH)):
        ctx.schemeConfig.cudaGraph = True
    if case.timestep is None and ctx.scheme in (CompressibleSPHScheme.MFM, CompressibleSPHScheme.MFV):
        # The meshless schemes re-pick the core signal dt every step
        # (`modules/timestep/meshless.py`); a case without a `timestep` hook
        # (fixed dt after setup is the compressible convention) would otherwise
        # run at the setup dt for its whole life.
        case = replace(case, timestep=defaultTimestep)
    if case.initialConditions is not None:
        case.initialConditions(ctx, system)
    if commonCRK:
        # Samplers can change solver settings or leave a notebook-specific dt.
        # Recheck before the first step and retain any physical source limits.
        from .commonCRK import checkCommonCRK
        checkCommonCRK(ctx)
        ctx.config.dt = None
        ctx.config.dt = case.timestep(ctx, system)
    _requireElementBodies(ctx, system)
    _requireDynamicBodies(ctx, system)
    if isinstance(ctx.scheme, IncompressibleSPHScheme):
        from ..caseUtils.projection import initializeProjectionDensity
        initializeProjectionDensity(ctx, system)

    # Setup may replace the spec -- Kidder only learns its time limit once the
    # analytic collapse time exists -- so the loop reads it back from the
    # context rather than from the local it started with.
    spec = ctx.spec

    restoredDt = False
    if spec.resumeFrom:
        from warpSPHCore.radiusSearch import ChunkedAdjacency
        if isinstance(system.adjacency, ChunkedAdjacency):
            from ..io.chunkCheckpoint import restoreChunkedCheckpoint
            restoreChunkedCheckpoint(spec.resumeFrom, ctx, system)
            restoredDt = True
        else:
            import h5py
            from ..io.checkpointControl import readCheckpointControl, restoreInputState
            with h5py.File(spec.resumeFrom, 'r') as f:
                for marker, family in (
                    ('projectionRowChunkCheckpointVersion', 'Projection'),
                    ('deltaRowChunkCheckpointVersion', 'Delta'),
                    ('rowChunkCheckpointVersion', 'Driven SPH'),
                ):
                    if marker in f.attrs:
                        raise NotImplementedError(
                            f'{family} chunk checkpoints require an explicit chunked target; '
                            'use the distributed launcher or a neighborhoodFactory.')
                if spec.particleOrder == 'morton':
                    from ..io.particleLayout import restoreCheckpoint
                    restoreCheckpoint(f,system,ctx.config,ctx.scheme)
                    readCheckpointControl(f, ctx)
                    from ..systems.compSPH import CompSPHSystem
                    if type(system) is not CompSPHSystem:
                        from ..io.nativeMemory import readNativeMemory
                        ctx.scratch['nativeRestart']=readNativeMemory(f,system,config=ctx.config,schemeConfig=ctx.schemeConfig,integrator=ctx.integrator)
                        restoredDt = bool(ctx.scratch['nativeRestart'])
                    if 'integration' in f:
                        from ..io.continuation import readContinuation
                        memory,last_dt,next_dt=readContinuation(f['integration'],system,
                            integrator=ctx.integrator,config=ctx.config,schemeConfig=ctx.schemeConfig)
                        ctx.scratch.update(checkpointHistory=memory.history,checkpointPrior=memory.prior_step,
                                           integratorLastDt=last_dt)
                        ctx.config.dt=next_dt
                        restoredDt = True
                    elif ctx.integrator.metadata.history_length and float(system.t) != 0:
                        raise ValueError('multistep restart requires persisted integrator history')
                else:
                    restoredDt = readCheckpointControl(f, ctx)
                    restoreInputState(f, system, ctx.config, ctx.scheme)
                if case.restoreCheckpoint is not None:
                    case.restoreCheckpoint(ctx, system, f)
        _requireElementBodies(ctx, system)
        if not spec.quiet:
            print(f'-- resumed from {spec.resumeFrom} '
                 f'(t={system.t:.6f}, step offset {spec.resumeStepOffset}) --')
    _requireElementTerms(ctx, system)

    from ..modules.eos import validateMaterialState
    validateMaterialState(system.state, ctx.schemeConfig)
    if ctx.scheme is CompressibleSPHScheme.PESPH:
        from ..modules.pesph.initialization import initializePESPHState, CHECKPOINT_FIELDS
        from ..modules.pesph.stage import refreshPESPHState
        from ..modules.timestep.pesph import pesphTimestep
        if ctx.scratch['execution'] != 'eager':
            raise ValueError('PESPH currently supports eager execution only')
        if spec.resumeFrom:
            # Native managed checkpoints contain the accepted derived fields
            # and exact search history. An extra support solve would advance
            # the finite-tolerance Newton iteration on restart only.
            if not ctx.scratch.get('_rowChunkRestartVerified'):
                refreshPESPHState(system, ctx.config, ctx.schemeConfig)
        else:
            initializePESPHState(system, ctx.config, ctx.schemeConfig)
        # Driven body-source cases cap the native PESPH signal limit inside
        # their forcing/cooling clock hook. Retain it for startup and every step.
        timestep = case.timestep if system.sourceTerms is not None and case.timestep is not None else pesphTimestep
        case = replace(case, timestep=timestep,
                       extraFields=tuple(dict.fromkeys((*case.extraFields, *CHECKPOINT_FIELDS))))
        if not restoredDt:
            ctx.config.dt = case.timestep(ctx, system)
    def capPrescribedStartupTimestep():
        # Re-evaluate safety after a prescribed-state change, preserving an
        # initializer's deliberate step ceiling (e.g. RT's 2/3 startup factor).
        previous = ctx.config.dt
        proposed = (case.timestep(ctx, system) if case.timestep is not None else
                    defaultTimestep(ctx, system))
        if previous is None:
            ctx.config.dt = proposed
        elif isinstance(proposed, torch.Tensor):
            ctx.config.dt = torch.minimum(torch.as_tensor(previous, device=proposed.device, dtype=proposed.dtype), proposed)
        elif isinstance(previous, torch.Tensor):
            ctx.config.dt = torch.minimum(previous, previous.new_tensor(proposed))
        else:
            ctx.config.dt = min(previous, proposed)

    if getattr(system, 'drivenParticles', None) is not None:
        if not spec.resumeFrom:
            from ..modules.meshless.boundary import initializeDrivenParticles
            initializeDrivenParticles(system, ctx.config, ctx.schemeConfig)
            if ctx.config.adaptiveDt:
                capPrescribedStartupTimestep()
        elif system.state.boundaryProjectionBudget is None:
            system.state.boundaryProjectionBudget = system.state.Q.new_zeros(2, dtype=torch.float64)
    from ..modules.boundaryConditions.thermal import finishThermalDirichlet, hasThermalDirichlet
    if not spec.resumeFrom and finishThermalDirichlet(system, 0., ctx.config, ctx.schemeConfig, account=False):
        if ctx.config.adaptiveDt:
            capPrescribedStartupTimestep()
    if hasThermalDirichlet(ctx.schemeConfig):
        # A thermal trajectory must contain the evolved thermal state as well
        # as its exchange counter, including after checkpoint continuation.
        case = replace(case, extraFields=tuple(dict.fromkeys((*case.extraFields,
            'internalEnergies', 'supports', 'boundaryProjectionBudget'))))
    elif getattr(system.state, 'boundaryProjectionBudget', None) is not None:
        case = replace(case, extraFields=tuple(dict.fromkeys((*case.extraFields, 'boundaryProjectionBudget'))))
    trajectoryOutput = spec.store and spec.storeMode == 'trajectory'
    requestedExportInterval = spec.exportInterval
    legacyExportStride = None
    spatialStepper = _spatialStepper(ctx, spec, system)
    # A resident solver has already initialized its accepted state, clock
    # and device views. Stage construction is part of its step.
    runningState = system if residentStep is not None else system.initializeNewState()
    nativeLayout=ctx.scratch.get('nativeLayout')
    if nativeLayout is not None:
        runningState,ctx.config,ctx.schemeConfig,_=nativeLayout.prepare(runningState,ctx.config,ctx.schemeConfig)
    if spatialStepper is not None:
        # Canonicalize the initial frame too, so all state files share a UID order.
        runningState.canonicalExport = True
        if spec.store:
            from ..io.export import validateSortedExtraData
            validateSortedExtraData(case.extraData(ctx, runningState) if case.extraData else {})
            if trajectoryOutput:
                legacyExportStride = _legacyRemoteStride(ctx, requestedExportInterval)
    if isinstance(ctx.scheme, IncompressibleSPHScheme) and not restoredDt:
        # The loop calls the hook only AFTER a step. Cap the first step too,
        # after case initialization (or checkpoint restore) sets the actual
        # velocities, supports and viscosity. Setup dt is only a ceiling.
        ctx.config.dt = case.timestep(ctx, runningState)

    if residentStep is not None:
        observation = _readResidentStep(ctx, runningState)
        if observation['invalid']:
            raise RuntimeError(_residentFailure(observation))
    else:
        runningState.t = deviceScalar(runningState.t, ctx)
        ctx.recordTime(runningState, _scalar(runningState.t))

    # --- output setup -------------------------------------------------------
    outFile = None
    groups = None
    previousFrames = {}
    resolvedManifest = None
    if spec.store or spec.plot:
        ctx.exportPath = prepExport(spec.caseName, ctx.config, ctx.schemeConfig,
                                    ctx.scheme, ctx.exportFunction,
                                    exportRoot=spec.exportRoot)
        spec.save(os.path.join(ctx.exportPath, 'caseSpec.json'))
        if spec.configuration is not None or spec.schemeOverrides:
            from .configuration import _write, resolvedConfiguration
            resolvedManifest = resolvedConfiguration(ctx)
            _write(os.path.join(ctx.exportPath, 'resolvedConfiguration.json'), resolvedManifest)

    if spec.plot and case.setupPlot is not None:
        ctx.imagePath = os.path.join(ctx.exportPath, 'images')
        os.makedirs(ctx.imagePath, exist_ok=True)
        previousFrames = _snapshotFrames(ctx.imagePath)
        ctx.scratch['plot'] = _setupPlot(ctx, case, runningState)

    extraData = case.extraData(ctx, runningState) if case.extraData is not None else {}

    outputCadence = None
    if trajectoryOutput:
        startTime = ctx.readTime(runningState)
        stride = None
        if residentStep is None:
            stride = legacyExportStride or _legacyRemoteStride(ctx, requestedExportInterval)
            outputCadence = _TrajectoryCadence(spec.exportInterval, startTime, ctx.dtype, stride)
        exportInterval = spec.exportInterval if residentStep is None else ctx.schemeConfig.outputInterval
        outFile = createOutFile(ctx.exportPath)
        ctx.scratch['trajectoryFile'] = outFile
        ctx.scratch['trajectoryFrames'] = 0
        groups = writeInitialData(ctx.exportPath, outFile, ctx.scheme, ctx.config,
                                  ctx.schemeConfig,
                                  SimpleNamespace(exportInterval=exportInterval),
                                  runningState, extraData=extraData,
                                  extraFields=case.extraFields, acceptedTime=startTime)
        outFile.attrs['exportCadence'] = ('device-output-clock' if residentStep is not None else
                                          'remote-step-stride' if stride else 'accepted-time')
        outFile.attrs['initialCompletedStep'] = spec.resumeStepOffset
        if stride:
            outFile.attrs['exportStepStride'] = stride

    # `config.dt` is only final once the case has configured it -- weakly
    # compressible cases derive it from the sound speed during setup.
    if ctx.config.dt is None:
        raise ValueError(
            'config.dt is unset after case setup; set spec.dt or have the case '
            'derive it (e.g. via setupWeaklyCompressibleTimestep).'
        )
    from ..distributed import distributedRunStart, distributedStepStart, distributedStepEnd
    rowCommunication = distributedRunStart(ctx, runningState)
    if rowCommunication is not None:
        ctx.config.dt = distributedStepStart(ctx, runningState, rowCommunication)
    dt = _scalar(ctx.config.dt)
    # A case with a `timestep` hook re-picks dt every step, so a step count
    # derived from the initial dt would be wrong -- those runs are bounded by
    # simulated time instead, exactly as the notebooks' `while t < tLimit` was.
    timeLimited = spec.nSteps is None and (case.timestep is not None or residentStep is not None)
    nSteps = spec.nSteps
    if nSteps is None and residentStep is None:
        nSteps = int(spec.tLimit / dt)
    if spec.tLimit is not None:
        # The end time is a time like `t`, a device tensor at the run's
        # precision: represent it the same way, so a step that reaches it
        # compares equal instead of falling short in the last digit.
        spec.tLimit = float(torch.tensor(spec.tLimit, dtype=ctx.dtype))
    if spec.resumeFrom and spec.nSteps is None:
        startTime = ctx.readTime(runningState)
        if startTime >= spec.tLimit:
            nSteps, timeLimited = 0, False
        elif not timeLimited:
            # Keep whole steps only, counting an exact endpoint in the clock's
            # precision even if host subtraction placed it just below an integer.
            stepDt = float(torch.tensor(dt, dtype=ctx.dtype))
            nSteps = int((spec.tLimit - startTime) / stepDt)
            nextTime = float(torch.tensor(startTime + (nSteps + 1) * stepDt, dtype=ctx.dtype))
            nSteps += int(nextTime <= spec.tLimit)

    # Resolved before the banner, which reports it; reads the t=0 state.
    alarm = VelocityAlarm(ctx, runningState, callback=onVelocityAlarm,
                          write=lambda message: print(message, flush=True))
    ctx.scratch['velocityAlarmMonitor'] = alarm

    if not spec.quiet:
        describeRun(ctx, runningState, nSteps, timeLimited)

    if spec.store and spec.storeMode == 'states':
        exportSimulationSystem(ctx.exportPath, 'initialState', ctx.scheme, runningState,
                               exportAdjacency=False, stages=None,
                               exportStagesAdjacency=False,
                               extraData=dict(extraData, frame_num=spec.resumeStepOffset),
                               acceptedTime=ctx.readTime(runningState),
                               **_checkpointOptions(ctx, runningState, spec.resumeStepOffset))
        ctx.scratch['stateFilesWritten'] = 1

    result = RunResult(ctx=ctx, state=runningState, exportPath=ctx.exportPath)
    if case.diagnostics is not None:
        result.trajectory.append(dict(case.diagnostics(ctx, runningState), step=spec.resumeStepOffset-1, t=ctx.readTime(runningState),
                                      stepTime_ms=0.0))

    stepResult = None
    # `stallDtSteps` watchdog state: counts consecutive steps whose *next*
    # dt landed on the floor. Reset whenever dt lifts back off it.
    dtAtFloorStreak = 0
    # `stallProgress` watchdog state: simulated time at each of the last
    # `STALL_WINDOW_STEPS` steps.
    recentTimes = collections.deque(maxlen=STALL_WINDOW_STEPS + 1)

    # An explicit `progress=True` wins over `quiet`: the probes pass both, to
    # drop the banner/report but keep the per-step rows streaming (CLAUDE.md
    # run rule 2) -- `quiet` only switches off the *default* bar.
    showProgress = spec.progress if spec.progress is not None else (
        sys.stderr.isatty() and not spec.quiet)
    steps, progress = _stepIterator(nSteps, spec.tLimit, timeLimited, showProgress)
    ctx.scratch['_progress'] = progress
    # Everything the loop says mid-run (stop reasons, the velocity alarm) goes
    # through `say`: with a bar up, a bare print lands on the end of the bar's
    # unfinished line (and a log shows it buried in a progress row).
    say = _writer(progress)
    alarm.write = say
    # `spec.cudaGraph`: replay whole steps from a CUDA graph where the scheme
    # allows it (utils/cudaGraph.py `GraphedIntegratorStep`; bitwise the eager
    # step, self-checked, eager fallback on any Verlet rebuild). Not with
    # trajectory/state storing, which reads the per-stage data a replayed
    # step does not reconstruct.
    stepGraph = None
    historyMethod = ctx.integrator.metadata.history_length > 0
    graphWanted = ctx.scratch['execution'] == 'graph'
    if spatialStepper is None and ctx.scheme in (CompressibleSPHScheme.CompSPH, CompressibleSPHScheme.CRKSPH):
        # CompSPH / CRKSPH have their own switch, `stepMode`, instead of the spec's flag
        from ..modules.compSPH.stepMode import resolveStepMode
        ctx.scratch['compSPHStepMode'] = resolveStepMode(ctx, runningState, spec)
        graphWanted = ctx.scratch['compSPHStepMode'] == 'graph'
    wholeStepBlocker = ctx.scratch.get('wholeStepGraphBlocker')
    if graphWanted:
        if ctx.device.type != 'cuda':
            wholeStepBlocker = 'the particles are not on a CUDA device'
        elif spec.verbose:
            wholeStepBlocker = 'verbose integration runs the whole step eagerly'
        elif spec.store and (residentStep is None or spec.storeMode == 'states'):
            wholeStepBlocker = 'trajectory / state storing requires per-stage output'
        elif spatialStepper is not None:
            wholeStepBlocker = 'the spatial-history driver has no whole-step replay route'
        elif residentStep is None and not _stepGraphable(ctx, runningState):
            wholeStepBlocker = 'the scheme or its configuration has no whole-step replay route'
    ctx.scratch['wholeStepGraphBlocker'] = wholeStepBlocker
    if graphWanted and wholeStepBlocker is None and residentStep is not None and nSteps != 0:
        from ..utils.cudaGraph import GraphedResidentStep
        stepGraph = GraphedResidentStep(residentStep, runningState)
        ctx.scratch['stepGraph'] = stepGraph
    elif graphWanted and wholeStepBlocker is None and residentStep is None:
        from ..utils.cudaGraph import GraphedDiagnostics, GraphedIntegratorStep
        integrate = ctx.integrator.function
        if historyMethod:
            # Whole-step replay uses the registered fixed-formula driver
            # with cold history. Keep its entry time tied to the live clock.
            def integrate(*, state, **kwargs):
                return ctx.integrator.function(state=state, history_time=state.t, **kwargs)
        stepGraph = GraphedIntegratorStep(integrate, ctx.stepFunction,
            afterStep=None if nativeLayout is None else nativeLayout.capture_observation)
        if (case.timestep is None or nativeLayout is not None) and not isinstance(ctx.config.dt, torch.Tensor) and ctx.config.dt is not None and ctx.device != 'cpu':
            # a case with a FIXED host-float step (`soundSpeed` + `targetDt`; no `timestep` hook): the replay reads dt from the device, as the adaptive cases already do (theirs becomes a tensor from the hook, the first step stays as eager)
            ctx.config.dt = torch.tensor(float(ctx.config.dt), dtype=ctx.dtype, device=ctx.device)
        ctx.scratch['stepGraph'] = stepGraph
        # cases whose diagnostics have a sync-free device part replay it too
        # (`cases/freeSurface/dambreak.py:_diagnosticsHost`); ignored by every other case
        ctx.scratch['graphedDiagnostics'] = GraphedDiagnostics()

    # While the simulation runs, its time and step are device tensors at the
    # run's precision; the integrators advance `t + dt` without reading it.
    if ctx.config.dt is not None and residentStep is None:
        ctx.config.dt = deviceScalar(ctx.config.dt, ctx)
    # Resident replay updates the same buffers consumed by output hooks.
    pipelined = stepGraph is not None and residentStep is None and ctx.config.compute.pipelineOutputs
    ctx.scratch['stepTimingScope'] = ('pipelined launch-to-finish (includes overlapped output)' if pipelined
                                     else 'CUDA integration events' if ctx.device.type == 'cuda'
                                     else 'CPU integration wall clock')
    ctx.scratch['assessIntegratorStatus'] = not pipelined and (spatialStepper is not None or nativeLayout is not None)
    if pipelined:
        if case.acceptedStep is not None:
            raise NotImplementedError('Accepted-step hooks require synchronous output; pipelined graph output is not qualified.')
        # Pipelined loop: step n+1 runs on the GPU while step n's diagnostics
        # and frame are computed (see `_runPipelined`); same values, same rows.
        runningState, stepResult = _runPipelined(
            ctx, case, spec, result, stepGraph, steps, progress, runningState, nSteps,
            timeLimited, extraData, groups, outputCadence, recentTimes, alarm, say)
        steps = ()

    spatialHistory = ctx.scratch.get('checkpointHistory') if spatialStepper is not None else None
    if spatialStepper is not None and spatialStepper.history_method:
        from warpSPHIntegrators.state.history import StepHistory
        if spatialHistory is None:
            spatialHistory = StepHistory(maxlen=max(1, ctx.integrator.metadata.history_length))
    for i in steps:
        recoveryBoundary = captureBoundary(ctx, runningState)
        ctx.scratch.pop('_rowChunkAccepted', None)
        if rowCommunication is not None:
            ctx.config.dt = distributedStepStart(ctx, runningState, rowCommunication)
        # Previous outputs have consumed their stage data. Release it before
        # entering the next integrator call; the accepted system stays live.
        stepResult = None
        if residentStep is None:
            ctx.config.dt = deviceScalar(ctx.config.dt, ctx)
        step_dt = ctx.config.dt
        try:
            with _Timer(ctx.device, deferred=residentStep is not None) as timer:
                if nativeLayout is not None:
                    runningState,ctx.config,ctx.schemeConfig,changed=nativeLayout.prepare(runningState,ctx.config,ctx.schemeConfig)
                    if changed and stepGraph is not None:stepGraph.invalidateLayout()
                    if changed and recoveryBoundary is not None:
                        from ..io.chunkCheckpoint import markCheckpointBoundary
                        markCheckpointBoundary(ctx, runningState, recoveryBoundary[0])
                        recoveryBoundary = captureBoundary(ctx, runningState)
                with record_function("[runner] integrator step"), \
                        collectStepDecisions(capturing=False) as stepDecisions:
                    if residentStep is not None:
                        stepResult = stepGraph() if stepGraph is not None else residentStep(runningState)
                    elif stepGraph is not None:
                        stepResult = stepGraph(runningState, ctx.config.dt, ctx.config, ctx.schemeConfig,
                                               verbose=spec.verbose)
                    elif spatialStepper is not None:
                        stepResult = spatialStepper(
                            runningState, ctx.config.dt, config=ctx.config,
                            schemeConfig=ctx.schemeConfig, verbose=spec.verbose,
                            history=spatialHistory, history_time=ctx.readTime(runningState))
                    else:
                        # Stage times are device tensors (`t + c dt`); the runner
                        # reads the step time once below.
                        historyOptions = {'history_time': ctx.readTime(runningState)} if historyMethod else {}
                        stepResult = ctx.integrator.function(
                            state=runningState,
                            f=ctx.stepFunction,
                            dt=ctx.config.dt,
                            config=ctx.config,
                            # Forwarded to the step function *and* to `system.finalize`, so
                            # this is what makes --verbose reach the scheme's own reporting.
                            verbose=spec.verbose,
                            schemeConfig=ctx.schemeConfig,
                            **historyOptions,
                        )
        except (MemoryError, torch.OutOfMemoryError) as original:
            if recoveryBoundary is None:
                original.add_note('No qualified accepted eager chunked checkpoint boundary; original allocation error preserved.')
                raise
            result.state = runningState
            failure = recoverAllocation(ctx, result, recoveryBoundary, original)
            result.wallTime = time.perf_counter() - startedAt
            raise failure from original
        if (spatialStepper is not None or nativeLayout is not None) and not stepResult.step_status.successful:
            say(f'unsuccessful integrator step {i + spec.resumeStepOffset}; stopping before layout adoption.')
            result.diverged = True
            result.stopReason = 'unsuccessful integrator step'
            stepResult = None
            break
        stepRead = _acceptStepDecisions(stepResult, stepDecisions)
        runningState = stepResult.state
        if nativeLayout is not None:nativeLayout.trust_native_output(runningState)
        # Keep only the accepted system here. Retaining the original system
        # pins first-step scratch (e.g. CRK's pair-work vector) until run exit.
        result.state = runningState
        # Scheme-specific extra step data that doesn't fit the state (e.g.
        # ACSPH's `update.pseudoIterations`/`.epsilonV`, set ad hoc on the
        # `ArtificialCompressibleSystemUpdate` `schemes/incompressible/artificialCompressible.py`
        # returns) rides on the last stage's `update` object, which `diagnostics`/
        # `postStep` cannot otherwise reach -- neither gets `stepResult`, only
        # `runningState`. Stashed here, read with `getattr(..., None)` by anything
        # that wants it; `None` for every scheme that sets nothing extra.
        ctx.scratch['lastStageUpdate'] = (runningState.rates if residentStep is not None else
                                          stepResult.stages[-1].update if stepResult.stages else None)

        # Absolute step number: equal to `i` for a fresh run (offset 0), or
        # continues from where `spec.resumeFrom`'s checkpoint left off -- used
        # everywhere a step number is externally visible (postStep,
        # diagnostics' `step` column, checkpoint filenames) so a resumed run
        # reads as a continuation, not a restart from 0. Purely-internal loop
        # arithmetic (progress-bar total, `i == nSteps - 1`) stays on `i`.
        absStep = i + spec.resumeStepOffset
        callAudit.markStep()    # no-op unless the call audit is on (warpSPHCore/callAudit.py)

        observation = None
        if residentStep is not None:
            observation = _readResidentStep(ctx, runningState)
            if observation['invalid']:
                result.diverged = True
                result.stopReason = _residentFailure(observation)
                say(f'[warpSPH] stopping on {result.stopReason}')
                break
        discardSpatialHistory = False
        if case.postStep is not None:
            with record_function("[runner] case postStep hook"):
                # A hook may impose a physical jump. Its old derivatives are
                # no longer a continuous multistep trajectory. Metadata checks
                # detect ordinary in-place edits/replacements without device reads.
                if spatialStepper is not None and spatialStepper.history_method:
                    from ..evaluation.continuation import _configuration
                    try:
                        beforeHook = tuple(_configuration(value) for value in
                                           (runningState.state,ctx.config,ctx.schemeConfig))
                    except TypeError:
                        beforeHook = None
                case.postStep(ctx, runningState, absStep)
                if spatialStepper is not None and spatialStepper.history_method:
                    try:
                        afterHook = tuple(_configuration(value) for value in
                                          (runningState.state,ctx.config,ctx.schemeConfig))
                    except TypeError:
                        afterHook = None
                    discardSpatialHistory = beforeHook is None or beforeHook != afterHook
        t, vmax = ((observation['time'], observation['maxSpeed']) if observation is not None else
                   _readAccepted(ctx, runningState, nativeLayout, stepRead))
        if rowCommunication is None and _rejectNonFiniteStep(result, say, absStep, t, vmax):
            break
        if case.timestep is not None:
            with record_function("[runner] case timestep hook"):
                ctx.config.dt = case.timestep(ctx, runningState)
        if rowCommunication is not None:
            # Keep collective state validation ahead of any rank-local exit.
            distributedStepEnd(ctx, runningState, rowCommunication, absStep, t)
            if _rejectNonFiniteStep(result, say, absStep, t, vmax):
                break

        dtAtFloorStreak = _stallWatchdog(ctx, result, say, absStep, t, dtAtFloorStreak, recentTimes)
        if result.diverged:
            break

        with record_function("[runner] velocity alarm check"):
            alarmStops = _alarmStopsStep(ctx, runningState, result, alarm, say, absStep, t, vmax)
        if alarmStops:
            break

        if stepGraph is not None:
            stepGraph.markAccepted()
        if spatialStepper is not None:
            checkpointHistory=stepResult.history
            if discardSpatialHistory:
                from warpSPHIntegrators.state.history import StepHistory
                checkpointHistory=StepHistory(max(1,ctx.integrator.metadata.history_length))
            ctx.scratch.update(checkpointHistory=checkpointHistory,
                checkpointPrior=None if discardSpatialHistory or not stepResult.stages else stepResult.stages[-1],
                integratorLastDt=step_dt)
        from ..io.chunkCheckpoint import markCheckpointBoundary
        markCheckpointBoundary(ctx, runningState, absStep + 1)
        if case.acceptedStep is not None:
            case.acceptedStep(ctx, runningState, absStep + 1)

        row = {'step': absStep, 't': t, 'stepTime_ms': timer.elapsed_ms}
        if observation is not None:
            row.update(dt=observation['dt'], maxVelocity=vmax)
        if spatialStepper is not None:
            row['coverageRenewals'] = runningState.spatialContext.coverage_renewals
        if nativeLayout is not None:
            row.update(layoutGeneration=nativeLayout.generation,layoutSorts=nativeLayout.sorts)
        if case.diagnostics is not None:
            with record_function("[runner] case diagnostics"):
                row.update(case.diagnostics(ctx, runningState))
        result.trajectory.append(row)

        finished = observation['finished'] if observation is not None else timeLimited and t >= spec.tLimit
        last = finished or (not timeLimited and i == nSteps - 1)
        if progress is not None and spatialStepper is None:
            with record_function("[runner] progress bar"):
                _showStep(progress, i, None if timeLimited else nSteps, row, spec.tLimit, force=last)

        with record_function("[runner] plot and store"):
            frame = absStep + 1 if observation is not None else absStep
            _plotAndStore(ctx, case, spec, runningState, stepResult, frame, extraData,
                          groups, outputCadence, acceptedTime=t, final=last,
                          outputDue=bool(observation['outputDue']) if observation is not None else None)

        if spatialStepper is not None:
            # Every hook/output above consumed this step in its evaluated input
            # order. Only the next continuation adopts the compute layout. The
            # runner uses CFL dt selection; it has no embedded-error accept loop.
            from ..evaluation import adopt_spatial_layout
            from ..evaluation.layout import permute_update
            with _Timer(ctx.device) as adoptionTimer:
                layout = runningState.spatialContext.layout.for_input(runningState.state.UIDs)
                stepResult = adopt_spatial_layout(stepResult)
                runningState = stepResult.state
                spatialHistory = stepResult.history
                if discardSpatialHistory:
                    from warpSPHIntegrators.state.history import StepHistory
                    spatialHistory = StepHistory(maxlen=spatialHistory.maxlen)
                ctx.scratch['stepHistory'] = spatialHistory
                ctx.scratch['checkpointHistory'] = spatialHistory
                result.state = runningState
                if not layout.identity and ctx.scratch['lastStageUpdate'] is not None:
                    ctx.scratch['lastStageUpdate'] = permute_update(ctx.scratch['lastStageUpdate'], layout.p)
            row['layoutAdoption_ms'] = adoptionTimer.elapsed_ms
            row['stepTime_ms'] += adoptionTimer.elapsed_ms
            if progress is not None:
                _showStep(progress, i, None if timeLimited else nSteps, row, spec.tLimit, force=last)
        if last:
            break

    _closeProgress(ctx)
    if ctx.scratch.get('renderThread') is not None:
        ctx.scratch['renderThread'].drain()
    if spec.plot:
        _drainFrameWrites()

    result.state = runningState
    result.nSteps = len(result.trajectory) - (1 if case.diagnostics is not None else 0)
    result.velocityAlarms = list(alarm.events)
    alarm.restore(ctx)

    if spec.store and spec.storeMode == 'states' and stepResult is not None and not result.diverged:
        exportSimulationSystem(ctx.exportPath, 'finalState', ctx.scheme, runningState,
                               exportAdjacency=False, stages=stepResult.stages,
                               exportStagesAdjacency=True,
                               extraData=dict(extraData,
                                              **(case.extraData(ctx, runningState) if case.extraData else {}),
                                              frame_num=spec.resumeStepOffset+result.nSteps),
                               acceptedTime=ctx.readTime(runningState),
                               **_checkpointOptions(ctx, runningState, spec.resumeStepOffset + result.nSteps))
        ctx.scratch['stateFilesWritten'] += 1
    if outFile is not None:
        outFile.close()

    if ctx.imagePath is not None:
        renderedFrames = _newFrames(ctx.imagePath, previousFrames)
        ctx.scratch['renderedFrames'] = len(renderedFrames)
        if spec.video:
            result.videoPath = encodeFrames(ctx.imagePath, ctx.exportPath, frames=renderedFrames,
                                            framerate=spec.videoFps, gif=spec.videoGif)

    _teardownPlot(ctx)

    ctx.scratch['acceptedSteps'] = result.nSteps
    if resolvedManifest is not None:
        from .configuration import executionConfiguration
        resolvedManifest['execution'] = executionConfiguration(ctx)
        _write(os.path.join(ctx.exportPath, 'resolvedConfiguration.json'), resolvedManifest)

    result.wallTime = time.perf_counter() - startedAt
    if not spec.quiet:
        reportRun(result, result.wallTime)

    return result


def _runPipelined(ctx, case, spec, result, stepGraph, steps, progress, runningState, nSteps,
                  timeLimited, extraData, groups, outputCadence, recentTimes, alarm, say):
    """The step loop with the next step overlapped with this step's outputs.

    Per iteration, with step n just finished:

    1. post-step hook, next `dt`, stall watchdogs, stop conditions and the
       non-finite check -- everything that decides whether and how step n+1
       runs (these need step n, not its diagnostics);
    2. launch step n+1 (a graph replay: only enqueued);
    3. step n's diagnostics row and plot frame, on a side CUDA stream (and
       warp on the same stream) that waits only on an event recorded before
       the launch -- so the CPU work, and the GPU work that fits alongside,
       overlap step n+1 instead of following it;
    4. finish step n+1.

    Step n's state is a set of clones the replay of step n+1 never writes,
    so every row and frame holds exactly the values the sequential loop
    produced, including the accepted terminal step. Rejected steps never
    enter the output stream. Only used with a whole-step graph (no storing).
    """
    # highest priority: the outputs' many small kernels are what the loop
    # waits on, while the step replaying alongside has slack
    side = torch.cuda.Stream(device=ctx.device, priority=torch.cuda.Stream.priority_range()[1])
    warp_scope = contextlib.nullcontext
    if _runtime_backend == 'warp':
        import warp as wp
        wside = wp.stream_from_torch(side)
        warp_scope = lambda: wp.ScopedStream(wside, sync_enter=False, sync_exit=False)
    dtAtFloorStreak = 0
    stepResult = None
    handle = None
    launchDecisions = None
    ts = time.perf_counter()

    def outputs(i, absStep, state, stepRes, t, stepMs, ready, final, outputCtx=None):
        """Diagnostics row + progress + frame for one finished step."""
        observed=ctx if outputCtx is None else outputCtx
        with torch.cuda.stream(side), warp_scope():
            if ready is not None:
                side.wait_event(ready)
            row = {'step': absStep, 't': t, 'stepTime_ms': stepMs}
            if case.diagnostics is not None:
                row.update(case.diagnostics(observed, state))
            result.trajectory.append(row)
            if progress is not None:
                _showStep(progress, i, None if timeLimited else nSteps, row, spec.tLimit,
                          force=final)
            _plotAndStore(observed, case, spec, state, stepRes, absStep, extraData,
                          groups, outputCadence, acceptedTime=t, final=final)
        # the next step (default stream) may reuse memory the side stream
        # read from; make the default stream wait for it
        torch.cuda.current_stream(ctx.device).wait_stream(side)

    for i in steps:
        with collectStepDecisions(capturing=False, pending=launchDecisions) as stepDecisions:
            if handle is None:
                handle = stepGraph.launch(runningState, ctx.config.dt, ctx.config, ctx.schemeConfig,
                                          verbose=spec.verbose)
            stepResult = stepGraph.finish(handle)
        stepRead = _acceptStepDecisions(stepResult, stepDecisions)
        # wall time launch -> finish: on this loop that spans the previous
        # step's (overlapped) outputs too, i.e. the per-step throughput
        stepMs = (time.perf_counter() - ts) * 1e3
        handle = None
        runningState = stepResult.state
        nativeLayout=ctx.scratch.get('nativeLayout')
        if nativeLayout is not None:nativeLayout.trust_native_output(runningState)
        # Keep only the accepted system here. Retaining the original system
        # pins first-step scratch (e.g. CRK's pair-work vector) until run exit.
        result.state = runningState
        ctx.scratch['lastStageUpdate'] = stepResult.stages[-1].update if stepResult.stages else None
        absStep = i + spec.resumeStepOffset
        callAudit.markStep()    # no-op unless the call audit is on (warpSPHCore/callAudit.py)

        if case.postStep is not None:
            case.postStep(ctx, runningState, absStep)
        t, vmax = _readAccepted(ctx, runningState, nativeLayout, stepRead)
        if _rejectNonFiniteStep(result, say, absStep, t, vmax):
            break
        if case.timestep is not None:
            ctx.config.dt = case.timestep(ctx, runningState)
        dtAtFloorStreak = _stallWatchdog(ctx, result, say, absStep, t, dtAtFloorStreak, recentTimes)
        if result.diverged:
            break
        if _alarmStopsStep(ctx, runningState, result, alarm, say, absStep, t, vmax):
            break

        stepGraph.markAccepted()
        last = (timeLimited and t >= spec.tLimit) or (not timeLimited and i == nSteps - 1)
        if last:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(ctx.device))
            outputs(i, absStep, runningState, stepResult, t, stepMs, ready, final=True)
            break

        # step n+1 goes onto the GPU first, then step n's outputs overlap it
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(ctx.device))
        ts = time.perf_counter()
        nextState=runningState
        outputCtx=None
        nativeLayout=ctx.scratch.get('nativeLayout')
        if nativeLayout is not None:
            # Output of n retains its configuration/body scatter maps even if
            # n+1 adopts a different layout. Both states own their row arrays.
            outputCtx=replace(ctx)
            nextState,ctx.config,ctx.schemeConfig,changed=nativeLayout.prepare(runningState,ctx.config,ctx.schemeConfig)
            if changed:stepGraph.invalidateLayout()
        ctx.config.dt = deviceScalar(ctx.config.dt, ctx)
        with collectStepDecisions(capturing=False) as launchDecisions:
            handle = stepGraph.launch(nextState, ctx.config.dt, ctx.config, ctx.schemeConfig,
                                      verbose=spec.verbose)
        outputs(i, absStep, runningState, stepResult, t, stepMs, ready, final=False,outputCtx=outputCtx)
        # The side-stream output dependency is registered by outputs().
        # Terminal steps retain their stages for the final checkpoint below.
        stepResult = None

    if handle is not None:
        with collectStepDecisions(capturing=False, pending=launchDecisions):
            stepGraph.finish(handle)
    return runningState, stepResult


class _RenderThread:
    """Runs a case's plot hooks on one worker thread, off the step loop.

    A frame is ~20-30 ms of host work (vispy scene update, draw, pixel
    readback) that the loop otherwise waits for every `plotInterval` steps;
    here it overlaps the steps that follow. The worker owns the plot from
    `setupPlot` to teardown, so its GL context (EGL: offscreen and bound to
    no thread in particular) is only ever current on that thread. Each frame
    renders a snapshot of the state (device clones taken on the submitting
    stream; the worker's own CUDA stream waits for them), so later steps are
    free to reuse or modify theirs. At most `maxPending` frames queue up
    before a submit waits; a failed frame raises at the next submit or at
    `drain`, which the runner calls before encoding the video.
    """

    def __init__(self, device, maxPending: int = 2):
        import concurrent.futures
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='warpSPH-render')
        self.device = device
        cuda = torch.cuda.is_available() and torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream(device=device) if cuda else None
        self.pending = collections.deque()
        self.maxPending = maxPending
        self._switchInterval = sys.getswitchinterval()
        sys.setswitchinterval(float(os.environ.get('WARPSPH_RENDER_SWITCH', self._switchInterval)))

    def _job(self, fn, args, ready):
        if self.stream is None:
            return fn(*args)
        # never while the loop thread captures a graph: plot code syncs
        # (mask indexing, host copies), which a capture forbids
        from ..utils.cudaGraph import CAPTURE_LOCK
        with CAPTURE_LOCK, torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            if ready is not None:
                self.stream.wait_event(ready)
            return fn(*args)

    def call(self, fn, *args):
        """Run `fn(*args)` on the worker, wait, return its result."""
        self.drain()
        return self.executor.submit(self._job, fn, args, None).result()

    def submitFrame(self, updatePlot, ctx, state, plotter, step):
        """Queue `updatePlot(ctx, snapshot, plotter, step)`."""
        from ..utils.cudaGraph import _cloneState
        snapshot = _cloneState(state)
        frameContext = replace(ctx)
        if ctx.bundle is not None and ctx.bundle.residentStep is not None:
            snapshot.t = state.t.clone()
            snapshot.rates = state.plotRates()
            frameContext.config = replace(ctx.config)
            frameContext.scratch = dict(ctx.scratch)
        frameContext.recordTime(snapshot, ctx.readTime(state))
        ready = None
        if self.stream is not None:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
        self.pending.append(self.executor.submit(
            self._job, updatePlot, (frameContext, snapshot, plotter, step), ready))
        while len(self.pending) > self.maxPending:
            self.pending.popleft().result()

    def drain(self):
        while self.pending:
            self.pending.popleft().result()

    def close(self):
        try:
            self.drain()
        finally:
            self.executor.shutdown(wait=True)
            sys.setswitchinterval(self._switchInterval)


def _setupPlot(ctx: RunContext, case: Case, state):
    """`case.setupPlot`, on a render thread when the run can use one
    (`_RenderThread`): no live window (`show=False`; a window's event loop
    belongs to the main thread) and the vispy backend, rendered through EGL.
    Anything else -- or a setup that fails there -- plots on the main thread
    as before."""
    spec = ctx.spec
    backend = spec.plotBackend or ('vispy' if spec.dim == 2 else None)
    opts = dict(spec.plotBackendOptions or {})
    # Plot hooks that launch warp kernels (grid-interpolated panels,
    # `cases/common/plotting.py:particlePlot`) stay on the loop thread: warp's
    # current stream and module loading are per process, so warp work on the
    # render thread races the step's (OPEN_PROBLEMS §12).
    usesWarp = getattr(case.updatePlot, 'usesWarp', False) or getattr(case.setupPlot, 'usesWarp', False)
    headlessVispy = (not spec.show and backend == 'vispy'
                     and opts.get('app_backend', 'egl') == 'egl')
    if headlessVispy and usesWarp:
        # still headless: render through EGL on this thread, not through the
        # default app backend, which opens a real (black) window
        original = spec.plotBackendOptions
        spec.plotBackendOptions = dict(opts, app_backend='egl')
        try:
            return case.setupPlot(ctx, state)
        except Exception as ex:  # noqa: BLE001 -- e.g. no EGL: default backend
            spec.plotBackendOptions = original
            warnings.warn(f'[warpSPH] EGL unavailable, plotting through the default backend '
                          f'({type(ex).__name__}: {str(ex).splitlines()[0][:200]})')
            return case.setupPlot(ctx, state)
    if not headlessVispy or not spec.asyncPlot or usesWarp:
        return case.setupPlot(ctx, state)
    original = spec.plotBackendOptions
    spec.plotBackendOptions = dict(opts, app_backend='egl')
    renderer = _RenderThread(ctx.device)
    try:
        handle = renderer.call(case.setupPlot, ctx, state)
    except Exception as ex:  # noqa: BLE001 -- e.g. no EGL: plot on the main thread
        renderer.close()
        spec.plotBackendOptions = original
        warnings.warn(f'[warpSPH] render thread unavailable, plotting on the main thread '
                      f'({type(ex).__name__}: {str(ex).splitlines()[0][:200]})')
        return case.setupPlot(ctx, state)
    ctx.scratch['renderThread'] = renderer
    return handle


def deviceScalar(value, ctx):
    """`value` as a 0-d device tensor at the run's precision (a no-op for one)."""
    if isinstance(value, torch.Tensor):
        return value.to(device=ctx.device, dtype=ctx.dtype).reshape(())
    return torch.tensor(float(value), device=ctx.device, dtype=ctx.dtype)


def _stepGraphable(ctx, runningState=None) -> bool:
    """Whole-step graphs are wired for the weakly-compressible delta-SPH family
    (its RHS, integrator path and `finalize` were made sync-free; see
    `schemes/weaklyCompressible/deltaSPH.py:_rhsIsGraphable` for the per-configuration rules) and
    for CompSPH / CRKSPH in their `stepMode='graph'` (`modules/compSPH/stepMode.py`)."""
    from ..enumTypes import CompressibleSPHScheme, WeaklyCompressibleSPHScheme
    if ctx.scheme in (CompressibleSPHScheme.CompSPH, CompressibleSPHScheme.CRKSPH):
        return ctx.scratch.get('compSPHStepMode') == 'graph'        # `stepMode`, resolved before the loop
    if not isinstance(ctx.scheme, WeaklyCompressibleSPHScheme):
        return False
    from ..schemes.weaklyCompressible.graphRoute import rhsIsGraphable as _rhsIsGraphable
    return _rhsIsGraphable(ctx.schemeConfig, None)


def _drainFrameWrites() -> None:
    """Wait for frames the vispy backend is still encoding on its writer
    threads (`cases/common/plotting.py:_fastPngOptions`), so every PNG is complete
    before the video encode -- or the caller -- reads it."""
    try:
        from warpSPHPlotting import waitForExports
    except ImportError:
        return
    waitForExports()


def _closeProgress(ctx):
    progress = ctx.scratch.pop('_progress', None)
    if progress is not None:
        progress.close()


def _teardownPlot(ctx: RunContext, *, failed=False) -> None:
    """Hold the final figure if asked, then release it.

    Releasing matters because the figures are pyplot-managed: a process that
    runs several cases would otherwise keep every one of their windows alive.
    """
    handle = ctx.scratch.pop('plot', None)
    renderer = ctx.scratch.pop('renderThread', None)
    if renderer is not None:
        try:
            if handle is not None:
                renderer.call(closeWindow, handle)
        finally:
            renderer.close()
        return
    if handle is None:
        return
    if not failed:
        holdWindow(ctx, handle)
    closeWindow(handle)


#: `collectFrameGarbage`: run a cycle collection once allocated GPU memory exceeds the post-collection baseline by
#: this factor (and by at least `_FRAME_GC_MIN_BYTES`). OPEN_PROBLEMS §18.
_FRAME_GC_GROWTH = 1.5
_FRAME_GC_MIN_BYTES = 256 * 2**20


def collectFrameGarbage(ctx: RunContext) -> None:
    """Free the step states a plotted run strands in reference cycles (OPEN_PROBLEMS §18).

    Step / stage states end up in reference cycles, which only Python's cycle collector frees. Without plotting it
    runs often enough; with plotting, matplotlib's mathtext parser leaves ~10^5 cyclic objects per frame (pyparsing
    exceptions holding traceback frames), the collector's full passes get rarer, and the stranded states -- with
    CRKSPH's pair-sized `ap_ij` / `av_ij` -- pile up: a CRK 3D Sedov at nx 16 reached 2.9 GB in 60 frames (flat
    255 MB without video, and flat 255 MB with video plus a collection per frame); at nx 40 it ran out of memory.
    Read only the aggregate nested counters: scalar Torch memory helpers also
    flatten historical graph-pool statistics, which gets expensive in long runs.
    The snapshot is host-side but not free; this check runs at frame cadence,
    never on every integration step. Collection thresholds remain unchanged.
    """
    if ctx.device.type != 'cuda' or not torch.cuda.is_available():
        return
    allocated = cudaMemorySummary(ctx.device)['allocated']
    baseline = ctx.scratch.get('_frameGcBaseline')
    if baseline is None:
        ctx.scratch['_frameGcBaseline'] = allocated
        return
    if allocated > max(_FRAME_GC_GROWTH * baseline, baseline + _FRAME_GC_MIN_BYTES):
        import gc
        gc.collect()
        ctx.scratch['_frameGcBaseline'] = cudaMemorySummary(ctx.device)['allocated']
        ctx.scratch['_frameGcCollections'] = ctx.scratch.get('_frameGcCollections', 0) + 1


def _validateExportInterval(interval):
    if (isinstance(interval, (bool, np.bool_)) or not isinstance(interval, (int, float, np.integer, np.floating))
            or not math.isfinite(interval) or interval <= 0):
        raise ValueError('trajectory exportInterval must be finite and positive')


def _legacyRemoteStride(ctx, requestedInterval):
    """The older Remote publisher encodes explicit step cadence in the interval."""
    stride = ctx.scratch.get('_remote_export_stride')
    interval = ctx.spec.exportInterval
    if interval != requestedInterval and type(stride) is int and stride > 0:
        if interval == math.nextafter(stride * _scalar(ctx.config.dt), math.inf):
            return stride
    return None


class _TrajectoryCadence:
    """Select accepted states on an absolute time grid without accumulating drift."""

    def __init__(self, interval, startTime, dtype, legacyStride=None):
        _validateExportInterval(interval)
        self.interval = float(interval)
        self.clockType = {torch.float16: np.float16, torch.float32: np.float32}.get(dtype, float)
        self.clockMaximum = np.finfo(self.clockType).max
        self.legacyStride = legacyStride
        self.lastTime = None
        self.nextTime = self._nextTarget(startTime) if legacyStride is None else None

    def _nextTarget(self, time):
        ratio = time / self.interval
        if math.isfinite(ratio):
            index = max(1, math.floor(ratio))
            # Round the target to the accepted clock's precision. A nominal
            # grid time may round down to the current state, so check the
            # following target before assuming every clock tick is due.
            for candidate in (index, index + 1, index + 2):
                timeTarget = candidate * self.interval
                if timeTarget > self.clockMaximum:
                    return math.inf
                target = float(self.clockType(timeTarget))
                if target > time:
                    return target
        # Two grid targets in one clock tick, or a ratio too large to index.
        return float(np.nextafter(self.clockType(time), self.clockType(math.inf)))

    def due(self, index, time, *, final):
        if self.lastTime is not None and time <= self.lastTime:
            return False
        if self.legacyStride is not None:
            if not final and index % self.legacyStride != 0:
                return False
        else:
            reachedTarget = time >= self.nextTime
            if not (reachedTarget or final or self.lastTime is None):
                return False
            if reachedTarget:
                self.nextTime = self._nextTarget(time)
        self.lastTime = time
        return True


def _plotAndStore(ctx: RunContext, case: Case, spec: CaseSpec, state, stepResult,
                  i: int, extraData: Dict[str, Any], groups, outputCadence,
                  acceptedTime: float, final: bool, outputDue: bool | None = None) -> None:
    """Write plots, periodic checkpoints, and selected accepted trajectory frames."""
    if spec.plot and case.updatePlot is not None and i > 0:
        alarm = ctx.scratch.get('velocityAlarmMonitor')
        alarmFrames = alarm is not None and alarm.level is not None and alarm.plotInterval
        byInterval = outputDue is None or alarmFrames
        if final or outputDue or (byInterval and i % spec.plotInterval == 0):
            renderer = ctx.scratch.get('renderThread')
            if renderer is not None:
                renderer.submitFrame(case.updatePlot, ctx, state, ctx.scratch.get('plot'), i)
            else:
                case.updatePlot(ctx, state, ctx.scratch.get('plot'), i)
            collectFrameGarbage(ctx)

    if not spec.store:
        return
    if outputDue is not None:
        store = outputDue or final
    elif outputCadence is not None:
        store = outputCadence.due(i, acceptedTime, final=final)
    else:
        store = i % max(1, spec.storeInterval) == 0 or final
    if store:
        frameExtra = dict(extraData,
                          **(case.extraData(ctx, state) if case.extraData else {}),
                          frame_num=i)
        if spec.storeMode == 'trajectory':
            writeFrame(groups, i, stepResult.state, stepResult.stages,
                       config=ctx.config, schemeConfig=ctx.schemeConfig,
                       uniqueParticles=True, writeStages=False,
                       extraFields=case.extraFields,
                       extraData=case.trajectoryData(ctx, state) if case.trajectoryData else None,
                       acceptedTime=acceptedTime)
            ctx.scratch['trajectoryFrames'] += 1
        else:
            exportSimulationSystem(ctx.exportPath, f'state_{i:04d}', ctx.scheme,
                                   state, exportAdjacency=False,
                                   stages=stepResult.stages,
                                   exportStagesAdjacency=True, extraData=frameExtra,
                                   acceptedTime=ctx.readTime(state),
                                   **_checkpointOptions(ctx, state, i if outputDue is not None else i + 1))
            ctx.scratch['stateFilesWritten'] += 1


def _showStep(progress, i: int, nSteps: Optional[int], row: Dict[str, float],
              tLimit: float, force: bool = False) -> None:
    """Put this step's row on the bar -- at most every `progress.mininterval`
    (0.1 s) unless `force`d (the last step). Formatting and redrawing it every
    step cost ~0.8 ms/step on the ~5 ms Marrone step (2026-09-28 A/B); the
    rows still stream ~10 times a second."""
    now = time.monotonic()
    if not force and now - getattr(progress, '_warpSPHShownAt', -math.inf) < progress.mininterval:
        return
    if nSteps is None:  # time-limited: the bar is a 1000-tick scale over t
        progress.n = min(progress.total, int(row['t'] / tLimit * progress.total))
    elif force:
        progress.n = i + 1
    progress.set_description(_describeStep(i, nSteps, row, tLimit))
    # Throttle from completion: a slow terminal must not consume the interval
    # itself and make the next step redraw immediately.
    progress._warpSPHShownAt = time.monotonic()


def _writer(progress):
    """A flushed line to the terminal that does not collide with the bar."""
    if progress is not None:
        def write(message):
            # tqdm.write goes to Python's block-buffered stdout: behind a
            # pipe (`| stdbuf -oL tr`) the line would only appear at exit.
            progress.write(message)
            sys.stdout.flush()
        return write
    return lambda message: print(message, flush=True)


def _stepIterator(nSteps: int, tLimit: float, timeLimited: bool, enabled: bool):
    """The loop's index source, plus the tqdm handle to drive (or `None`).

    A time-limited run cannot know its step count up front, so its bar is a
    fixed 1000-tick scale over simulated time -- the same trick the notebooks
    used -- while a step-limited run counts steps directly.
    """
    steps = itertools.count() if timeLimited else range(nSteps)
    if not enabled:
        return steps, None
    try:
        from tqdm.autonotebook import tqdm
    except ImportError:
        return steps, None
    if timeLimited:
        return steps, tqdm(total=1000, leave=True)
    bar = tqdm(total=nSteps, leave=True)
    return _counting(steps, bar), bar


def _counting(steps, bar):
    for i in steps:
        yield i
        bar.update(1)

def _describeStep(i: int, nSteps: Optional[int], row: Dict[str, float],
                  tLimit: float) -> str:
    """Format already-collected host values; no device queries or cache work."""
    # A time-limited run has no meaningful step total, so it counts time.
    parts = [f'{i + 1}/{nSteps}' if nSteps is not None else f'{i + 1}',
             f't={row["t"]:.4f}' + ('' if nSteps is not None else f'/{tLimit:.4g}')]
    parts += [f'{k}={v:.4g}' for k, v in row.items()
              if k not in ('step', 't', 'stepTime_ms') and isinstance(v, (int, float))]

    parts.append(f'{row["stepTime_ms"]:.1f}ms')
    return ' | '.join(parts)
