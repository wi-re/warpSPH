"""Reproduce the two fixed-end shock tubes in Price & Monaghan I, §7.3."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np

from pm04_figure import PAPER
from validate_pm04 import BENCHMARKS, compare, loadFigure
from warpSPH.modules.timestep.pm04 import COURANT, timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.pm04 import brioWuPM04, switchOnPM04
from warpSPH.schemes.experimental.pm04 import pm04Step
from warpSPH.systems.pm04 import thermalEnergy


def profile(state):
    velocity, field = state.velocities.numpy(), state.magneticField.numpy()
    rho, u = state.densities.numpy(), thermalEnergy(state).numpy()
    return dict(x=state.positions[:, 0].numpy(), rho=rho, p=(state.gamma - 1) * rho * u, u=u,
                vx=velocity[:, 0], vy=velocity[:, 1], vz=velocity[:, 2],
                Bx=field[:, 0], By=field[:, 1], Bz=field[:, 2],
                h=.5 * state.supports.numpy(), K=state.dissipation.numpy(),
                e=state.specificTotalEnergies.numpy())


def totals(state, data):
    m = state.masses.numpy()
    return dict(mass=float(m.sum()), momentum=(m @ state.velocities.numpy()).tolist(),
                energy=float(m @ data['e']), thermal=float(m @ data['u']),
                entropy=float(m @ np.log(data['p'] / data['rho']**state.gamma)))


def initialize(number, n, midpointPlacement, dissipation, wideStart=False):
    if wideStart and midpointPlacement:
        raise ValueError('Keep the placement and width diagnostics separate')
    if wideStart:
        from pm04_spacing import brioWuPM04Wide, switchOnPM04Wide
        sampler = {2: brioWuPM04Wide, 3: switchOnPM04Wide}[number]
    elif midpointPlacement:
        from pm04_spacing import brioWuPM04Midpoint, switchOnPM04Midpoint
        sampler = {2: brioWuPM04Midpoint, 3: switchOnPM04Midpoint}[number]
    else:
        sampler = {2: brioWuPM04, 3: switchOnPM04}[number]
    system, config = sampler(n, device='cpu')
    if dissipation != 'switch':
        if number != 3 or dissipation not in ('floor-0.1', 'constant-0.5'):
            raise ValueError('The dissipation controls are for the Figure 3 comparison')
        fixedK = dissipation == 'constant-0.5'
        k = .5 if fixedK else .1
        state = replace(system.state, dissipation=system.state.dissipation.new_full((len(system.state.fixed),), k),
                        constantDissipation=fixedK, dissipationFloor=k)
        system = replace(system, state=state)
    return system, config


def run(exportRoot, figurePath, n=None, halfCourant=False, *,
        midpointPlacement=False, wideStart=False, quarterCourant=False, dissipation='switch',
        plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3):
    figure = loadFigure(figurePath)
    number = figure['figure']
    count, end, gamma, bx = BENCHMARKS[number]
    n = count if n is None else n
    if halfCourant and quarterCourant:
        raise ValueError('Choose one timestep reduction')
    system, config = initialize(number, n, midpointPlacement, dissipation, wideStart)
    if system.state.gamma != gamma or not np.all(system.state.magneticField[:, 0].numpy() == bx):
        raise ValueError('Sampler and published figure disagree on gamma or Bx')
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    fixed = system.state.fixed.numpy()
    # These labels start well outside both fans. Keep the same labels when measuring growth.
    x0 = system.state.positions[:, 0].numpy()
    left = (x0 < -.35) & ~fixed
    right = (x0 > .41) & ~fixed
    signals = []
    initial = data = profile(system.state)
    factor = .25 if quarterCourant else .5 if halfCourant else 1.
    case = f'pm04-figure{number}'
    if midpointPlacement:
        case += '-midpoint-placement'
    if wideStart:
        case += '-wide-start'
    row = dict(case=case, nominal=n, count=len(fixed), paper=PAPER, figure=number,
               gamma=gamma, dissipation=dissipation,
               dtype=str(system.state.densities.dtype), courant=COURANT * factor,
               initial=totals(system.state, data))
    minima = {k: float(data[k].min()) for k in ('rho', 'h', 'u', 'p', 'K')}
    minima['gap'] = float(np.diff(data['x']).min())
    maxK = float(data['K'].max())
    maxBx = fixedError = work = maxDt = 0.
    reservoirEnergy = 0.
    reservoirImpulse = np.zeros(3)
    minDt = math.inf
    step = 0
    nextFrame = end / 40
    frames = None
    if plot:
        from brio_wu_plot import BrioWuProfiles
        frames = BrioWuProfiles(path, figure, paper=True)
        title = 'Brio–Wu' if number == 2 else 'Switch-on'
        placement = ' mid' if midpointPlacement else ' wide' if wideStart else ''
        label = {'switch': '', 'constant-0.5': ' K=0.5', 'floor-0.1': ' Kmin=0.1'}[dissipation]
        frames.caseTitle = f'{title}{placement}{label}  C={COURANT * factor:g}'
        frames.draw(data, 0., 0)
    start = time.perf_counter()
    try:
        while system.t < end:
            remaining = end - system.t
            dt = min(factor * float(timestepLimit(system, config)), remaining)
            if not step:
                firstDt = dt
            if (not math.isfinite(dt) or dt <= 0 or system.t + dt <= system.t
                    or (dt < stallProgress * firstDt and dt < remaining)):
                raise RuntimeError(f'stopping at t={system.t:.9g}, invalid or stalled dt={dt}')
            system = pm04Step(system, dt, config)
            step += 1
            minDt, maxDt = min(minDt, dt), max(maxDt, dt)
            state = system.state
            vmax = float(state.velocities.norm(dim=1).max())
            if progress:
                print(f'step={step} | t={system.t:.9g} | dt={dt:.6g} | maxVelocity={vmax:.6g}', flush=True)
            alarm = vmax > 100
            if alarm:
                print('[warpSPH] VELOCITY ALARM', flush=True)
            data = profile(state)
            if not all(np.isfinite(v).all() for v in data.values()):
                raise RuntimeError(f'non-finite state at step {step}')
            if left.any() and right.any():
                signals.append((system.t, dt, float(np.abs(data['vx'][left]).max()),
                                float(np.abs(data['vx'][right]).max()), float(np.abs(data['vy'][right]).max())))
            rates = system.midpointDerivative
            work += dt * float(state.masses @ rates.tensileWorkRate)
            # The fixed particles never receive their pair contributions.
            # Their (54) work vanishes because their velocities are zero.
            dm = dt * state.masses.numpy()[fixed]
            reservoirEnergy -= float(dm @ rates.dedt.numpy()[fixed])
            reservoirImpulse -= dm @ rates.dvdt.numpy()[fixed]
            for key in ('rho', 'h', 'u', 'p', 'K'):
                minima[key] = min(minima[key], float(data[key].min()))
            minima['gap'] = min(minima['gap'], float(np.diff(data['x']).min()))
            maxK = max(maxK, float(data['K'].max()))
            maxBx = max(maxBx, float(np.abs(data['Bx'] - bx).max()))
            fixedError = max(fixedError, *(float(np.abs(v[fixed] - initial[k][fixed]).max())
                                           for k, v in data.items()))
            invalid = min(minima[k] for k in ('rho', 'h', 'p', 'u', 'gap')) <= 0
            if frames and (invalid or system.t >= nextFrame or system.t >= end or
                           (alarm and step % velocityAlarmPlotInterval == 0)):
                frames.draw(data, system.t, step, final=system.t >= end)
                while nextFrame <= system.t:
                    nextFrame += end / 40
            if invalid:
                raise RuntimeError(f'stopping on lost positivity or order at step {step}, {minima}')
        wall = time.perf_counter() - start
        np.savez(path / 'profile.npz', **data, time=system.t)
        final = totals(state, data)
        row.update(time=system.t, steps=step, seconds=wall, msPerStep=1000 * wall / step,
                   minDt=minDt, maxDt=maxDt, firstDt=firstDt, minima=minima, maxK=maxK,
                   fixedError=fixedError, bxError=maxBx, final=final, tensileWork=work,
                   reservoirEnergy=reservoirEnergy, reservoirImpulse=reservoirImpulse.tolist(),
                   energyResidual=final['energy'] - row['initial']['energy'] - work - reservoirEnergy,
                   impulseResidual=(final['momentum'] - reservoirImpulse).tolist(),
                   comparison=compare(data, figure))
        (path / 'metrics.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
        print(f"Completed {step} steps in {wall:.3f} s, {row['msPerStep']:.3f} ms/step", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        wall = time.perf_counter() - start
        rate = 1000 * wall / step if step else None
        row.update(time=system.t, steps=step, seconds=wall, msPerStep=rate, reason=str(exc), minima=minima)
        (path / 'aborted_metrics.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
        np.savez(path / 'stopped.npz', **data, time=system.t)
        print(f'stopping after {step} steps at t={system.t:.9g}, {wall:.3f} s, {rate} ms/step', flush=True)
        raise
    finally:
        if signals:
            np.savez(path / 'plateaus.npz', **dict(zip(('time', 'dt', 'vxLeft', 'vxRight', 'vyRight'),
                                                       np.asarray(signals).T, strict=True)))
        if frames:
            frames.close()
            if video and not encodeFrames(str(path), framerate=12, gif=False):
                raise RuntimeError(f'Could not encode {path}')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', required=True, type=Path)
    parser.add_argument('--exportRoot', required=True, type=Path)
    parser.add_argument('--n', type=int, help='nominal count, defaults to the extracted benchmark')
    timestep = parser.add_mutually_exclusive_group()
    timestep.add_argument('--halfCourant', action='store_true')
    timestep.add_argument('--quarterCourant', action='store_true')
    parser.add_argument('--dissipation', choices=('switch', 'floor-0.1', 'constant-0.5'), default='switch')
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument('--wideStart', action='store_true',
                       help='diagnostic only, use one right spacing for d in (66) and retain (67)')
    setup.add_argument('--midpointPlacement', action='store_true',
                        help='diagnostic only, replace (67) with the later author-code spacing rule')
    args = parser.parse_args()
    run(args.exportRoot, args.figure, args.n, args.halfCourant, midpointPlacement=args.midpointPlacement,
        wideStart=args.wideStart, quarterCourant=args.quarterCourant, dissipation=args.dissipation,
        plot=True, video=True, progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
