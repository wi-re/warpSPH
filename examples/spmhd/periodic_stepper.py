"""Watched CPU and CUDA-graph stepping for the two-dimensional periodic SPMHD examples."""
import json
import math
from pathlib import Path
import time

import torch

from periodic import referenceMetrics, snapshot
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.schemes.experimental.spmhd import spmhdStep


def periodicDevice(dtMax, plot, video, cudaGraph):
    if dtMax is not None and (not math.isfinite(dtMax) or dtMax <= 0):
        raise ValueError('dtMax must be finite and positive')
    if video and not plot:
        raise ValueError('A VisPy plot is required for video')
    if cudaGraph and not torch.cuda.is_available():
        raise ValueError('--cuda-graph requires CUDA')
    return 'cuda' if cudaGraph else 'cpu'


class PeriodicGraph:
    """Observe the accepted GPU state through the graph's deferred flag read."""
    def __init__(self, system, driver, config, model, end, dtMax, *, label):
        from warpSPH.utils.cudaGraph import GraphedIntegratorStep
        system.t = system.state.positions.new_zeros(())
        self.end = system.t.new_tensor(end)
        self.maxDt = min(config.maxDt, dtMax) if dtMax is not None else config.maxDt
        self.model = model
        self.wrapper = GraphedIntegratorStep(driver, spmhdStep, label, afterStep=self.record)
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


def runPeriodic(system, config, driver, model, *, end, dtMax, exportRoot, label,
                sample, makeFrames, alarmSpeed, cudaGraph, progress,
                velocityAlarmPlotInterval, stallProgress):
    if cudaGraph:
        end = float(torch.tensor(end, dtype=config.dtype, device='cpu'))
    graph = PeriodicGraph(system, driver, config, model, end, dtMax, label=label) if cudaGraph else None
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    frames = makeFrames(path) if makeFrames is not None else None

    initial = snapshot(system, config, model)
    minima = {key: initial[key] for key in ('minDensity', 'minPressure', 'minU')}
    step, nextFrame, now = 0, end / 40, 0.
    history = [dict(time=now, **sample(system, now))]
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
                history.append(dict(time=now, **sample(system, now)))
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
    result = dict(firstDt=firstDt, lastDt=dt, dtMax=dtMax, time=now, steps=step,
                  seconds=wall, msPerStep=1000 * wall / step, initial=initial, final=final,
                  minima=minima, history=history, energyDrift=final['total'] / initial['total'] - 1,
                  entropyDrift=final['entropyProxy'] / initial['entropyProxy'] - 1,
                  momentumDrift=math.dist(final['momentum'], initial['momentum']))
    referenceMetrics(result, model)
    if graph:
        result.update(device=str(config.device), cudaGraph=graph.statistics())
    return result


def savePeriodic(path, result, *, video):
    (path / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    if video and not encodeFrames(str(path), framerate=12, gif=False):
        raise RuntimeError('Failed to create the VisPy movie')
    print(json.dumps({key: value for key, value in result.items() if key != 'history'}), flush=True)
