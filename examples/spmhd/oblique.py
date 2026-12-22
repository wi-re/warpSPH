"""Run a periodic low-beta magnetosonic wave with RK4 and a VisPy movie."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from periodic import REFERENCE_CHOICES, referenceMetrics, snapshot, withReference
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.spmhdOblique import obliqueSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def waveMetrics(system, mode, model):
    s = system.state
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    measured = dict(density=s.densities - 1, pressure=pressure - 1,
                    velocity=s.velocities, field=s.magneticField - mode.backgroundField)
    expected = mode.reference(s.positions, system.t)
    errors = {key: float((values - expected[key]).norm() / expected[key].norm())
              for key, values in measured.items()}
    phase = mode.phase(s.positions, system.t)
    design = torch.stack((phase.cos(), phase.sin(), torch.ones_like(phase)), dim=1)
    # All rows use current positions. Retain the constant term so mean drift
    # cannot be mistaken for fundamental amplitude or phase on a moving lattice.
    longitudinalV = measured['velocity'] @ mode.normal
    values = torch.stack((measured['density'], measured['pressure'], longitudinalV,
                          measured['field'] @ mode.transverse), dim=1)
    coefficients = torch.linalg.lstsq(design, values).solution
    amplitude = coefficients[:2].norm(dim=0)
    expectedAmplitude = phase.new_tensor([mode.densityAmplitude, mode.gamma * mode.densityAmplitude,
                                         mode.speed * mode.densityAmplitude,
                                         float(mode.fieldAmplitude.norm())])
    expectedSign = phase.new_tensor([1, 1, 1, math.copysign(1, float(mode.fieldAmplitude @ mode.transverse))])
    residual = (values - design @ coefficients).square().mean(dim=0).sqrt()
    ratio = amplitude / expectedAmplitude
    # A numerical wave moving more slowly has a positive phase lag.
    lag = torch.atan2(-coefficients[1] * expectedSign, coefficients[0] * expectedSign)
    labels = ('density', 'pressure', 'longitudinalVelocity', 'transverseField')
    return dict(relativeRMS=errors, amplitudeRatio=dict(zip(labels, ratio.tolist())),
                phaseLag=dict(zip(labels, lag.tolist())),
                nonFundamentalRMS=dict(zip(labels, (math.sqrt(2) * residual / expectedAmplitude).tolist())))


class ObliqueGraph:
    """Observe the accepted GPU state through the graph's deferred flag read."""
    def __init__(self, system, driver, config, model, end, dtMax):
        from warpSPH.utils.cudaGraph import GraphedIntegratorStep
        system.t = system.state.positions.new_zeros(())
        self.end = system.t.new_tensor(end)
        self.maxDt = min(config.maxDt, dtMax) if dtMax is not None else config.maxDt
        self.model = model
        self.wrapper = GraphedIntegratorStep(driver, spmhdStep, 'oblique SPMHD', afterStep=self.record)
        self.readEager(system, config)

    def observe(self, system, config):
        state = system.state
        p = idealGasEOS(None, state.internalEnergies, None, state.densities, self.model.gamma)[2]
        finite = torch.stack(tuple(torch.isfinite(a).all() for a in
                      (state.positions, state.velocities, state.magneticField, state.internalEnergies,
                       state.densities, state.cleaning, p))).all()
        vmax = state.velocities.norm(dim=1).amax()
        remaining = self.end - system.t
        limit = timestepLimit(state, config, self.model, adjacency=system.adjacency)
        dt = torch.minimum(limit.clamp(max=self.maxDt), remaining)
        return torch.stack((system.t, dt, remaining, vmax, finite.to(system.t.dtype),
                            state.densities.min(), p.min(), state.internalEnergies.min()))

    def record(self, system, config):
        from warpSPH.utils.stepDecisions import StepDecision, recordingStepDecisions
        values = self.observe(system, config)
        nextDt = values[1]

        def receive(reading, _accepted):
            self.reading, self.nextDt = reading, nextDt

        recordingStepDecisions().append(StepDecision(values=values, apply=receive))

    def readEager(self, system, config):
        values = self.observe(system, config)
        self.reading, self.nextDt = values.tolist(), values[1]

    def advance(self, system, config):
        self.reading = None
        # The replay overwrites afterStep's observation. Preserve this attempt's
        # dt on device for the eager parity check or a stale-list retry.
        liveDt = self.nextDt.clone()
        state = self.wrapper(state=system, dt=liveDt, config=config, schemeConfig=self.model).state
        if self.wrapper.disabled is not None:
            raise RuntimeError(f'CUDA graph disabled: {self.wrapper.disabled}')
        if self.reading is None:
            # The wrapper starts eagerly and retries stale Verlet lists eagerly.
            self.readEager(state, config)
        return state

    def statistics(self):
        wrapper = self.wrapper
        return dict(captures=wrapper.captures, captureSeconds=wrapper.captureSeconds,
                    warmupSteps=wrapper.warmupSteps, replays=wrapper.replays,
                    acceptedReplays=wrapper.acceptedReplays, fallbackSteps=wrapper.fallbacks,
                    fallbackReasons=wrapper.fallbackReasons, disabled=wrapper.disabled,
                    checksPerCapture=getattr(wrapper, 'lastCaptureChecks', 0),
                    bitwiseEagerParity=wrapper.acceptedReplays > 0 and wrapper.disabled is None)


def runOblique(family, nx, model, *, exportRoot, dtMax=None, periods=1.,
               plot=True, video=True, progress=True, cudaGraph=False, referenceStress='none',
               velocityAlarmPlotInterval=1, stallProgress=1e-3):
    if model.alphaViscosity or model.alphaResistivity:
        raise ValueError('The linear oblique control requires zero viscosity and resistivity coefficients')
    for name, value in (('dtMax', dtMax), ('periods', periods)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive')
    if video and not plot:
        raise ValueError('A VisPy plot is required for video')
    if cudaGraph and not torch.cuda.is_available():
        raise ValueError('--cuda-graph requires CUDA')
    device = 'cuda' if cudaGraph else 'cpu'
    system, config, driver, mode = obliqueSPMHD(family, nx, model=model, device=device)
    model = withReference(model, referenceStress, mode.backgroundField.tolist())
    end = mode.period * periods
    if cudaGraph:
        end = float(torch.tensor(end, dtype=config.dtype, device='cpu'))
    graph = ObliqueGraph(system, driver, config, model, end, dtMax) if cudaGraph else None
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    frames = None
    if plot:
        from oblique_plot import ObliqueFrames
        frames = ObliqueFrames(path, nx, mode, model)

    initial = snapshot(system, config, model)
    minima = {key: initial[key] for key in ('minDensity', 'minPressure', 'minU')}
    momentumScale = float(system.state.masses.sum() * mode.velocityAmplitude.norm() / math.sqrt(2))
    alarmSpeed = 100 * float(mode.velocityAmplitude.norm())
    step, nextFrame, now = 0, end / 40, 0.
    history = [dict(time=now, **waveMetrics(system, mode, model))]
    start = time.perf_counter()
    try:
        if frames:
            frames.draw(system, step, time=now)
        while now < end:
            if graph:
                _, dt, remaining, *_ = graph.reading
            else:
                limit = float(timestepLimit(system.state, config, model))
                remaining = end - now
                dt = min(limit, config.maxDt, remaining, dtMax if dtMax is not None else limit)
            if step == 0:
                firstDt = dt
            if not math.isfinite(dt) or dt <= 0 or (dt < stallProgress * firstDt and dt < remaining):
                raise RuntimeError(f'stopping at t={now}, invalid or stalled dt={dt}')
            before = now
            if graph:
                system = graph.advance(system, config)
                now, _, _, vmax, finite, rhoMin, pMin, uMin = graph.reading
            else:
                system = driver(state=system, f=spmhdStep, dt=dt, config=config,
                                schemeConfig=model, verbose=False).state
                now = system.t
                s = system.state
                vmax = float(s.velocities.norm(dim=1).amax())
            step += 1
            if progress:
                print(f'step={step} | t={now:.9g} | dt={dt:.5g} | maxVelocity={vmax:.6g}', flush=True)
            if not graph:
                finite = all(torch.isfinite(a).all() for a in
                             (s.positions, s.velocities, s.magneticField, s.internalEnergies, s.densities, s.cleaning))
            if now <= before or not finite:
                raise RuntimeError('stopping on non-finite state or clock stall')
            if not graph:
                pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
                rhoMin, pMin, uMin = float(s.densities.min()), float(pressure.min()), float(s.internalEnergies.min())
            for key, value in (('minDensity', rhoMin), ('minPressure', pMin), ('minU', uMin)):
                minima[key] = min(minima[key], value)
            if min(minima.values()) <= 0:
                raise RuntimeError('stopping on loss of positivity')
            if graph:
                graph.wrapper.markAccepted()
            alarm = vmax > alarmSpeed
            if alarm:
                print('[warpSPH] VELOCITY ALARM', flush=True)
            if now >= nextFrame or now >= end:
                history.append(dict(time=now, **waveMetrics(system, mode, model)))
                nextFrame = (math.floor(40 * now / end) + 1) * end / 40
                if frames:
                    frames.draw(system, step, time=now)
            elif frames and alarm and step % velocityAlarmPlotInterval == 0:
                frames.draw(system, step, time=now)
        if graph and not graph.wrapper.acceptedReplays:
            raise RuntimeError('CUDA graph produced no accepted replays')
    except (Exception, KeyboardInterrupt):
        if graph:
            elapsed = time.perf_counter() - start
            print(json.dumps(dict(cudaGraph=graph.statistics(), time=now, steps=step, seconds=elapsed,
                                  msPerStep=1000 * elapsed / step if step else None)), flush=True)
        raise
    finally:
        if frames:
            frames.close()
    wall = time.perf_counter() - start

    final = snapshot(system, config, model)
    result = dict(case=family, nx=nx, dim=2, dtype=str(config.dtype), mu=model.mu, gamma=model.gamma,
                  plasmaBeta=1 / 8, wavevector=mode.wavevector.tolist(), field=mode.backgroundField.tolist(),
                  densityAmplitude=mode.densityAmplitude, speed=mode.speed, period=mode.period, periods=periods,
                  tensileCorrection=model.tensileCorrection, cleaningSigma=model.cleaningSigma,
                  firstDt=firstDt, lastDt=dt, dtMax=dtMax, time=now, steps=step,
                  seconds=wall, msPerStep=1000 * wall / step,
                  initial=initial, final=final, minima=minima, wave=history[-1], history=history,
                  energyDrift=final['total'] / initial['total'] - 1,
                  entropyDrift=final['entropyProxy'] / initial['entropyProxy'] - 1,
                  momentumDrift=math.dist(final['momentum'], initial['momentum']),
                  scaledMomentumDrift=math.dist(final['momentum'], initial['momentum']) / momentumScale,
                  relativeMeanFieldDrift=math.dist(final['meanField'], initial['meanField'])
                  / float(mode.backgroundField.norm()))
    referenceMetrics(result, model)
    if graph:
        result.update(device=str(config.device), cudaGraph=graph.statistics())
    (path / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    if video and not encodeFrames(str(path), framerate=12, gif=False):
        raise RuntimeError('Failed to create the VisPy movie')
    print(json.dumps({key: value for key, value in result.items() if key != 'history'}), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('slow', 'fast'))
    parser.add_argument('--nx', type=int, default=32)
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=0.,
                        help='Fraction of the symmetric monopole force subtracted')
    parser.add_argument('--sigma', type=float, help='Omit for ideal, zero for wave transport')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--periods', type=float, default=1., help='Duration in wave periods')
    parser.add_argument('--reference-stress', choices=REFERENCE_CHOICES, default='none')
    parser.add_argument('--cuda-graph', action='store_true', help='Replay whole RK4 steps on CUDA')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    runOblique(args.family, args.nx, SPMHDConfig(cleaningSigma=args.sigma, tensileCorrection=args.xi),
               dtMax=args.dt_max, periods=args.periods, exportRoot=args.export_root, plot=True,
               cudaGraph=args.cuda_graph, referenceStress=args.reference_stress, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
