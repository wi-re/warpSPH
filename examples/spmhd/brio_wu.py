"""Run the periodic Brio–Wu SPMHD example and save its measured wave fan."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from periodic import snapshot
from validate_brio_wu import END, MAE_LIMITS
from _mhdReference import wave_speeds

from warpSPH.configurations.spmhd import RESISTIVITY_SIGNALS, SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.brioWuSPMHD import BRIO_WU_KERNELS, DEFAULT_SUPPORT_DX, brioWuSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep

FIELDS = ('rho', 'vx', 'vy', 'p', 'Bx', 'By')


def profile(state, pressure):
    x = wrapX(state.positions[:, 0].numpy())
    order = np.argsort(x)
    b, v = state.magneticField.numpy(), state.velocities.numpy()
    arrays = (state.densities.numpy(), v[:, 0], v[:, 1], pressure.numpy(), b[:, 0], b[:, 1])
    return dict(x=x[order], **{key: values[order] for key, values in zip(FIELDS, arrays)})


def loadAthenaTable(path):
    """Read the 1D primitive schema emitted for one Athena++ MeshBlock."""
    columns = ('i', 'x1v', 'rho', 'press', 'vel1', 'vel2', 'vel3', 'Bcc1', 'Bcc2', 'Bcc3')
    with path.open(encoding='ascii') as stream:
        header = re.fullmatch(r'#\s+Athena\+\+ data at time=(\S+)\s+cycle=\d+\s+variables=prim\s*',
                              stream.readline())
        if header is None or tuple(stream.readline().removeprefix('#').split()) != columns:
            raise ValueError('Expected the Athena++ 1D primitive .tab schema')
        t = float(header[1])
        values = np.loadtxt(stream, ndmin=2)
    if values.shape[1] != len(columns) or not np.isfinite(values).all():
        raise ValueError('Expected finite rows in the Athena++ 1D primitive .tab schema')
    index = values[:, 0]
    if np.any(index != np.floor(index)) or np.any(np.diff(index) != 1):
        raise ValueError('Expected consecutive cell indices from a single Athena++ MeshBlock')
    data = {key: values[:, col] for key, col in zip(('x', 'rho', 'p', 'vx', 'vy', 'Bx', 'By'),
                                                  (1, 2, 3, 4, 5, 7, 8))}
    return np.asarray(t), data


def loadReference(path):
    """Read a uniform cell-centered NPZ or Athena++ .tab reference at t=0.1."""
    path = Path(path)
    if path.suffix.lower() == '.tab':
        t, data = loadAthenaTable(path)
    else:
        with np.load(path, allow_pickle=False) as source:
            t = source['time']
            for key, expected in (('gamma', 2.), ('mu', 1.)):
                if key in source and (source[key].size != 1 or float(source[key].item()) != expected):
                    raise ValueError(f'The reference must have {key}={expected:g}')
            data = {key: np.asarray(source[key], dtype=float) for key in ('x', *FIELDS)}
    if t.size != 1 or not math.isclose(float(t.item()), END, rel_tol=1e-7):
        raise ValueError('The reference must be at t=0.1')
    x = data['x']
    if x.ndim != 1 or any(v.shape != x.shape or not np.isfinite(v).all() for v in data.values()):
        raise ValueError('Reference coordinates and fields must be finite matching 1D arrays')
    if np.any(data['rho'] <= 0) or np.any(data['p'] <= 0):
        raise ValueError('Reference density and gas pressure must be positive')
    order = np.argsort(x)
    visible = order[np.abs(x[order]) <= 0.5]
    data = {key: values[visible] for key, values in data.items()}
    x = data['x']
    dx = np.diff(x)
    if (len(x) < 32 or dx[0] <= 0 or not np.allclose(dx, dx[0], rtol=1e-3, atol=1e-8)
            or x[0] + 0.5 > dx[0] or 0.5 - x[-1] > dx[0]):
        raise ValueError('Reference must cover the central unit interval on a uniform grid')
    _, plateaus = plateauErrors(data)
    if any(errors is None or max(errors.values()) > 0.005 for errors in plateaus.values()):
        raise ValueError('Reference outer plateaus must match the Brio–Wu initial states')
    return data


def profileErrors(data, reference):
    if np.any(np.diff(data['x']) <= 0):
        raise ValueError('Particle profile contains repeated coordinates')
    if data['x'][0] > reference['x'][0] or data['x'][-1] < reference['x'][-1]:
        raise ValueError('The particle profile must span the reference coordinates')
    errors = {}
    for key in FIELDS:
        difference = np.interp(reference['x'], data['x'], data[key]) - reference[key]
        errors[key] = dict(mae=float(np.mean(np.abs(difference))),
                           rms=float(np.sqrt(np.mean(difference**2))))
    return errors


def plateauErrors(data):
    """The leading fast rarefactions leave these outer bands undisturbed."""
    states = ((1., 0., 0., 1., 0.75, 1.), (0.125, 0., 0., 0.1, 0.75, -1.))
    errors, heads = {}, {}
    for side, sign, state in zip(('left', 'right'), (-1, 1), states):
        expected = dict(zip(FIELDS, state))
        speed = wave_speeds(density=expected['rho'], pressure=expected['p'], gamma=2.,
                            field=[expected['Bx'], expected['By'], 0.], normal=[1., 0., 0.], mu=1.)[2]
        heads[side] = float(sign * speed * END)
        distance = sign * data['x']
        quiet = (0.45 <= distance) & (distance <= 0.5)
        errors[side] = ({key: float(np.max(np.abs(data[key][quiet] - value))) / (abs(value) or 1.)
                         for key, value in expected.items()} if quiet.any() else None)
    return heads, errors


def positiveState(state, model, t):
    _, u, p, _ = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)
    arrays = (state.positions, state.velocities, state.magneticField, state.cleaning, u, p, state.densities)
    if any(not np.isfinite(a.numpy()).all() for a in arrays):
        raise RuntimeError(f'stopping on non-finite state at t={t:.9g}')
    minima = (float(state.densities.min()), float(u.min()), float(p.min()))
    if min(minima) <= 0:
        raise RuntimeError(f'stopping on loss of positivity at t={t:.9g}')
    return p, minima


def wrapX(x):
    """Coordinates and signed minimum-image differences in the length-two tube."""
    return (x + 1) % 2 - 1


class ParticleOrder:
    """Measure original neighbors in cyclic UID order at accepted CPU states."""
    def __init__(self, state, pressure, dx, t, *, crossingPath=None, crossingMetadata=None):
        self.dx = dx
        self.uids = state.UIDs.numpy().copy()
        self.initialX = state.positions[:, 0].numpy().copy()
        self.initialMasses = state.masses.numpy().copy()
        self.minGap = math.inf
        self.minimumGap = None
        self.firstOrderViolation = None
        self.previous = None
        self.crossingPath = crossingPath
        self.crossingMetadata = crossingMetadata
        self.previousFields = None
        # In initial slot order, the central pair is the first two light
        # particles and the reflected pair is the last two light particles.
        self.lightPairs = dict(center=len(self.uids) // 2, periodicSeam=len(self.uids) - 2)
        self.lightMinima = {}
        self.observe(state, pressure, 0, t)

    def describe(self, index, sample):
        step, time, values, gaps = sample
        count = len(self.uids)
        following = (index + 1) % count
        i0, i1 = self.initialX[[index, following]]
        initialMidpoint = wrapX(i0 + wrapX(i1 - i0) / 2)
        midpoint = wrapX(values[index, 0] + gaps[index] / 2)
        neighbors = (np.arange(index - 1, index + 3) % count)
        neighborhood = []
        for i in neighbors:
            x, rho, p, vx, vy, vz, by = values[i]
            neighborhood.append(dict(uid=int(self.uids[i]), initialX=float(self.initialX[i]),
                                     initialMass=float(self.initialMasses[i]), x=float(wrapX(x)),
                                     rho=float(rho), p=float(p), velocity=[float(vx), float(vy), float(vz)],
                                     By=float(by)))
        return dict(step=step, time=time, pairUIDs=self.uids[[index, following]].tolist(),
                    gapOverDx=float(gaps[index]) / self.dx, x=float(midpoint),
                    initialMidpointX=float(initialMidpoint),
                    initialTransition='center' if abs(initialMidpoint) < 0.5 else 'periodicSeam',
                    spansInitialMassJump=bool(self.initialMasses[index] != self.initialMasses[following]),
                    xFromCentralJump=float(midpoint), xFromSeamJump=float(wrapX(midpoint - 1.)),
                    neighborhood=neighborhood)

    def observe(self, state, pressure, step, t):
        if not np.array_equal(state.UIDs.numpy(), self.uids):
            raise ValueError('Brio–Wu particle identities changed slot order')
        x, rho = state.positions[:, 0].numpy(), state.densities.numpy()
        gaps = wrapX(np.diff(x, append=x[:1]))
        values = np.column_stack((x, rho, pressure.numpy(), state.velocities.numpy(),
                                  rho * state.fieldOverDensity[:, 1].numpy()))
        sample = (step, t, values, gaps)
        index = int(gaps.argmin())
        if gaps[index] < self.minGap:
            self.minGap = float(gaps[index])
            self.minimumGap = self.describe(index, sample)
        if self.firstOrderViolation is None and gaps[index] <= 0:
            violations = np.flatnonzero(gaps <= 0)
            first = int(violations[0])
            self.firstOrderViolation = self.describe(first, sample)
            following = (violations + 1) % len(self.uids)
            self.firstOrderViolation['sameStepPairUIDs'] = self.uids[np.column_stack((violations, following))].tolist()
            if self.previous is not None:
                self.firstOrderViolation['previousAccepted'] = self.describe(first, self.previous)
                if self.crossingPath is not None:
                    self.saveCrossing()
        for side, pair in self.lightPairs.items():
            priorMinimum = self.lightMinima.get(side)
            if priorMinimum is None or gaps[pair] < priorMinimum[3][pair]:
                self.lightMinima[side] = sample
        self.previous = sample
        if self.crossingPath is not None and self.firstOrderViolation is None:
            # RK4 puts integrated fields in a fresh accepted state. Hold the
            # previous tensor references and convert only when a crossing occurs.
            self.previousFields = (state.fieldOverDensity, state.internalEnergies, state.cleaning, state.supports)

    def saveCrossing(self):
        step, t, values, _ = self.previous
        q, u, cleaning, supports = (field.numpy() for field in self.previousFields)
        event = self.firstOrderViolation
        np.savez(self.crossingPath, time=t, step=step, crossingTime=event['time'], crossingStep=event['step'],
                 positions=values[:, :1], velocities=values[:, 3:6], field=values[:, 1:2] * q, fieldOverDensity=q,
                 densities=values[:, 1], pressure=values[:, 2], masses=self.initialMasses,
                 internalEnergies=u, cleaning=cleaning, supports=supports, uids=self.uids,
                 pairUIDs=event['pairUIDs'], sameStepPairUIDs=event['sameStepPairUIDs'], **self.crossingMetadata)
        event['snapshot'] = self.crossingPath.name
        self.previousFields = None

    def lightPairAt(self, index, sample):
        step, time, values, gaps = sample
        return dict(step=step, time=time, gapOverDx=float(gaps[index]) / self.dx,
                    relativeVx=float(values[index + 1, 3] - values[index, 3]),
                    x=float(wrapX(values[index, 0] + gaps[index] / 2)))

    def metrics(self):
        light = {side: dict(pairUIDs=self.uids[index:index + 2].tolist(),
                            endpoint=self.lightPairAt(index, self.previous),
                            minimumGap=self.lightPairAt(index, self.lightMinima[side]))
                 for side, index in self.lightPairs.items()}
        return dict(minGapOverDx=self.minGap / self.dx, minimumGap=self.minimumGap,
                    firstOrderViolation=self.firstOrderViolation, firstLightPairs=light)


def runBrioWu(nx, model, *, exportRoot, referencePath=None, dtMax=None, kernel='cubic',
              supportDx=DEFAULT_SUPPORT_DX, plot=True, video=True, progress=True, saveCrossing=False,
              velocityAlarmPlotInterval=1, stallProgress=1e-3):
    if model.volumeDensity is not None:
        raise ValueError('Use the vortex example for the volume constraint')
    if video and not plot:
        raise ValueError('Video requires plot=True')
    if model.usesReferenceStress:
        raise ValueError('The Brio–Wu control uses unshifted stress')
    if kernel not in BRIO_WU_KERNELS:
        raise ValueError('kernel must be cubic or wendland2')
    if dtMax is not None and (not math.isfinite(dtMax) or dtMax <= 0):
        raise ValueError('dtMax must be finite and positive')
    reference = loadReference(referencePath) if referencePath else None
    system, config, driver = brioWuSPMHD(nx, model=model, kernel=BRIO_WU_KERNELS[kernel], supportDx=supportDx)
    support = float(system.state.supports[0])
    supportMetadata = dict(supportDx=support / config.dx, supportRadius=support,
                           latticeMassFactor=float(system.state.masses[0]) / config.dx)
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    initial = snapshot(system, config, model)
    pressure, minima = positiveState(system.state, model, system.t)
    step, nextFrame = 0, END / 40
    crossingPath = path / 'crossing.npz' if saveCrossing else None
    crossingMetadata = (dict(nx=nx, kernel=kernel, supportDx=supportMetadata['supportDx'],
                             verletScale=config.verletScale, model=json.dumps(asdict(model)))
                        if saveCrossing else None)
    order = ParticleOrder(system.state, pressure, config.dx, system.t, crossingPath=crossingPath,
                          crossingMetadata=crossingMetadata)
    frames = None
    if plot:
        from brio_wu_plot import BrioWuProfiles
        frames = BrioWuProfiles(path, reference)

    start = time.perf_counter()
    minDt, maxDt = math.inf, 0.
    try:
        if frames:
            frames.draw(profile(system.state, pressure), system.t, 0)
        start = time.perf_counter()
        while system.t < END:
            limit = float(timestepLimit(system.state, config, model, adjacency=system.adjacency))
            remaining = END - system.t
            dt = min(limit, config.maxDt, dtMax if dtMax is not None else limit, remaining)
            if step == 0:
                firstDt = dt
            if not math.isfinite(dt) or dt <= 0 or (dt < stallProgress * firstDt and dt < remaining):
                raise RuntimeError(f'stopping at t={system.t:.9g}, invalid or stalled dt={dt}')
            before = system.t
            system = driver(state=system, f=spmhdStep, dt=dt, config=config,
                            schemeConfig=model, verbose=False).state
            step += 1
            minDt, maxDt = min(minDt, dt), max(maxDt, dt)
            state = system.state
            vmax = float(state.velocities.norm(dim=1).amax())
            if progress:
                print(f'step={step} | t={system.t:.9g} | dt={dt:.5g} | maxVelocity={vmax:.6g}', flush=True)
            if not system.t > before:
                raise RuntimeError(f'stopping on clock stall at t={system.t:.9g}')
            pressure, currentMinima = positiveState(state, model, system.t)
            minima = tuple(min(a, b) for a, b in zip(minima, currentMinima))
            order.observe(state, pressure, step, system.t)
            alarm = vmax > 100
            if alarm:
                print('[warpSPH] VELOCITY ALARM', flush=True)
            if frames and (system.t >= nextFrame or system.t >= END or
                           (alarm and step % velocityAlarmPlotInterval == 0)):
                frames.draw(profile(state, pressure), system.t, step, final=system.t >= END)
                while nextFrame <= system.t:
                    nextFrame += END / 40
        wall = time.perf_counter() - start
    except (Exception, KeyboardInterrupt) as failure:
        wall = time.perf_counter() - start
        rate = 1000 * wall / step if step else None
        timing = f', {rate:.3f} ms/step' if rate is not None else ''
        print(f'Brio–Wu stopping after {step} steps at t={system.t:.9g}, {wall:.3f} s{timing}', flush=True)
        try:
            state = system.state
            _, u, p, _ = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)
            stopped = (float(state.densities.min()), float(u.min()), float(p.min()))
            stopped = [value if math.isfinite(value) else None for value in stopped]
            aborted = dict(case='brio-wu', kernel=kernel, nx=nx, time=system.t, targetTime=END, steps=step,
                           seconds=wall, msPerStep=rate, minDt=minDt if step else None,
                           maxDt=maxDt if step else None, cleaningSigma=model.cleaningSigma,
                           tensileCorrection=model.tensileCorrection, alphaViscosity=model.alphaViscosity,
                           alphaResistivity=model.alphaResistivity, resistivitySignal=model.resistivitySignal,
                           alphaConductivity=model.alphaConductivity, error=type(failure).__name__,
                           reason=str(failure), minima=dict(zip(('rho', 'u', 'p'), minima)),
                           minimaAtStop=dict(zip(('rho', 'u', 'p'), stopped)), **supportMetadata, **order.metrics())
            (path / 'aborted_metrics.json').write_text(json.dumps(aborted, indent=2, allow_nan=False) + '\n')
        except Exception as exc:
            print(f'Failed to save aborted metrics: {exc}', flush=True)
        if frames:
            try:
                frames.close()
                if video:
                    encodeFrames(str(path), framerate=12, gif=False)
            except Exception as exc:
                print(f'Failed to finish partial movie: {exc}', flush=True)
        raise
    if frames:
        frames.close()

    if not math.isclose(system.t, END, rel_tol=0., abs_tol=1e-12):
        raise RuntimeError(f'stopping at incorrect endpoint t={system.t:.9g}')
    final = snapshot(system, config, model)
    data = profile(system.state, pressure)
    np.savez(path / 'profile.npz', **data, time=system.t, domain=[-1., 1.], comparisonWindow=[-0.5, 0.5],
             interface=0., gamma=model.gamma, mu=model.mu, kernel=kernel, **supportMetadata)
    measured = np.abs(data['x']) <= 0.5
    heads, plateaus = plateauErrors(data)
    maxBxError = float(np.max(np.abs(data['Bx'][measured] - 0.75)))
    energyDrift = final['total'] / initial['total'] - 1
    # The positive-state and endpoint guards apply even when numerical gates fail.
    checks = dict(quietPlateaus=all(errors is not None and max(errors.values()) < 0.10
                                    for errors in plateaus.values()),
                  longitudinalMotion=float(np.max(np.abs(data['vx'][measured]))) > 0.1,
                  transverseMotion=float(np.max(np.abs(data['vy'][measured]))) > 0.1,
                  normalField=maxBxError < 0.15,
                  energy=abs(energyDrift) < 0.02,
                  particleOrder=order.minGap > 0)
    result = dict(case='brio-wu', kernel=kernel, nx=nx, particles=len(data['x']), time=system.t, steps=step, seconds=wall,
                  msPerStep=1000 * wall / step, dtype=str(config.dtype), gamma=model.gamma, mu=model.mu,
                  cleaningSigma=model.cleaningSigma, tensileCorrection=model.tensileCorrection,
                  alphaViscosity=model.alphaViscosity, alphaResistivity=model.alphaResistivity,
                  resistivitySignal=model.resistivitySignal, alphaConductivity=model.alphaConductivity,
                  firstDt=firstDt, minDt=minDt, maxDt=maxDt, dtMax=dtMax, initial=initial, final=final,
                  energyDrift=energyDrift, entropyProxyDrift=final['entropyProxy'] / initial['entropyProxy'] - 1,
                  momentumChange=math.dist(initial['momentum'], final['momentum']), maxBxError=maxBxError,
                  minima=dict(zip(('rho', 'u', 'p'), minima)),
                  exactFastHeads=heads, quietPlateauErrors=plateaus, checks=checks,
                  **supportMetadata, **order.metrics())
    if reference is not None:
        errors = profileErrors(data, reference)
        result.update(referencePath=str(referencePath), referencePointCount=len(reference['x']),
                      referenceErrors=errors, referenceMAELimits=MAE_LIMITS)
        checks['referenceMAE'] = all(errors[key]['mae'] < MAE_LIMITS[key] for key in FIELDS)
    (path / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if frames and video and not encodeFrames(str(path), framerate=12, gif=False):
        raise RuntimeError('Failed to create the VisPy movie')
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', choices=BRIO_WU_KERNELS, default='cubic', help='Kernel at the same compact support')
    parser.add_argument('--nx', type=int, default=128, help='Particles per unit length')
    parser.add_argument('--support-dx', type=float, default=DEFAULT_SUPPORT_DX,
                        help='Compact support radius in initial particle spacings (default 4)')
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=1.)
    cleaning = parser.add_mutually_exclusive_group()
    cleaning.add_argument('--sigma', type=float, default=0.2, help='Cleaning damping (default 0.2)')
    cleaning.add_argument('--no-cleaning', action='store_const', const=None, dest='sigma')
    parser.add_argument('--alpha-viscosity', type=float, default=1.)
    parser.add_argument('--alpha-resistivity', type=float, default=1.)
    parser.add_argument('--alpha-conductivity', type=float, default=0.,
                        help='Price thermal diffusion driven by gas-pressure jumps')
    parser.add_argument('--resistivity-signal', choices=RESISTIVITY_SIGNALS, default='fast')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--reference', type=Path,
                        help='Single-block Athena++ primitive .tab or NPZ with time, x, rho, vx, vy, p, Bx and By')
    parser.add_argument('--save-crossing', action='store_true',
                        help='Save the accepted state before the first order violation to crossing.npz')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parseArgs()
    model = SPMHDConfig(gamma=2., cleaningSigma=args.sigma, tensileCorrection=args.xi,
                        alphaViscosity=args.alpha_viscosity, alphaResistivity=args.alpha_resistivity,
                        resistivitySignal=args.resistivity_signal, alphaConductivity=args.alpha_conductivity)
    runBrioWu(args.nx, model, kernel=args.kernel, supportDx=args.support_dx, dtMax=args.dt_max,
              exportRoot=args.export_root, referencePath=args.reference, saveCrossing=args.save_crossing,
              plot=True, video=True,
              progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
