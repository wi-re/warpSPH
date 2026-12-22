"""Run a periodic low-beta magnetosonic wave with CPU RK4 and a VisPy movie."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from periodic import snapshot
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


def runOblique(family, nx, model, *, exportRoot, dtMax=None, periods=1.,
               plot=True, video=True, progress=True,
               velocityAlarmPlotInterval=1, stallProgress=1e-3):
    if model.alphaViscosity or model.alphaResistivity:
        raise ValueError('The linear oblique control requires zero viscosity and resistivity coefficients')
    for name, value in (('dtMax', dtMax), ('periods', periods)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive')
    if video and not plot:
        raise ValueError('A VisPy plot is required for video')
    system, config, driver, mode = obliqueSPMHD(family, nx, model=model)
    end = mode.period * periods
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
    step, nextFrame = 0, end / 40
    history = [dict(time=0., **waveMetrics(system, mode, model))]
    start = time.perf_counter()
    try:
        if frames:
            frames.draw(system, step)
        while system.t < end:
            limit = float(timestepLimit(system.state, config, model))
            remaining = end - system.t
            dt = min(limit, config.maxDt, remaining, dtMax if dtMax is not None else limit)
            if step == 0:
                firstDt = dt
            if not math.isfinite(dt) or dt <= 0 or (dt < stallProgress * firstDt and dt < remaining):
                raise RuntimeError(f'stopping at t={system.t}, invalid or stalled dt={dt}')
            before = system.t
            system = driver(state=system, f=spmhdStep, dt=dt, config=config,
                            schemeConfig=model, verbose=False).state
            step += 1
            s = system.state
            vmax = float(s.velocities.norm(dim=1).amax())
            if progress:
                print(f'step={step} | t={system.t:.9g} | dt={dt:.5g} | maxVelocity={vmax:.6g}', flush=True)
            if system.t <= before or not all(torch.isfinite(a).all() for a in
                    (s.positions, s.velocities, s.magneticField, s.internalEnergies, s.densities, s.cleaning)):
                raise RuntimeError('stopping on non-finite state or clock stall')
            pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
            for key, value in (('minDensity', s.densities), ('minPressure', pressure),
                               ('minU', s.internalEnergies)):
                minima[key] = min(minima[key], float(value.min()))
            if min(minima.values()) <= 0:
                raise RuntimeError('stopping on loss of positivity')
            alarm = vmax > alarmSpeed
            if alarm:
                print('[warpSPH] VELOCITY ALARM', flush=True)
            if system.t >= nextFrame or system.t >= end:
                history.append(dict(time=system.t, **waveMetrics(system, mode, model)))
                nextFrame = (math.floor(40 * system.t / end) + 1) * end / 40
                if frames:
                    frames.draw(system, step)
            elif frames and alarm and step % velocityAlarmPlotInterval == 0:
                frames.draw(system, step)
    finally:
        if frames:
            frames.close()
    wall = time.perf_counter() - start

    final = snapshot(system, config, model)
    result = dict(case=family, nx=nx, dim=2, dtype=str(config.dtype), mu=model.mu, gamma=model.gamma,
                  plasmaBeta=1 / 8, wavevector=mode.wavevector.tolist(), field=mode.backgroundField.tolist(),
                  densityAmplitude=mode.densityAmplitude, speed=mode.speed, period=mode.period, periods=periods,
                  tensileCorrection=model.tensileCorrection, cleaningSigma=model.cleaningSigma,
                  firstDt=firstDt, lastDt=dt, dtMax=dtMax, time=system.t, steps=step,
                  seconds=wall, msPerStep=1000 * wall / step,
                  initial=initial, final=final, minima=minima, wave=history[-1], history=history,
                  energyDrift=final['total'] / initial['total'] - 1,
                  entropyDrift=final['entropyProxy'] / initial['entropyProxy'] - 1,
                  momentumDrift=math.dist(final['momentum'], initial['momentum']),
                  scaledMomentumDrift=math.dist(final['momentum'], initial['momentum']) / momentumScale,
                  relativeMeanFieldDrift=math.dist(final['meanField'], initial['meanField'])
                  / float(mode.backgroundField.norm()))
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
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    runOblique(args.family, args.nx, SPMHDConfig(cleaningSigma=args.sigma, tensileCorrection=args.xi),
               dtMax=args.dt_max, periods=args.periods, exportRoot=args.export_root, plot=True,
               video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
