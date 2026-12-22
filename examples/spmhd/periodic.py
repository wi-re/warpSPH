"""Run a short, periodic SPMHD control with CPU RK4 and a VisPy movie."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from _mhdReference import circular_alfven

from warpSPH.configurations.spmhd import RESISTIVITY_SIGNALS, SPMHDConfig
from warpSPH.modules.diagnostics.spmhd import budgets
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


REFERENCE_CHOICES = ('none', 'gas', 'magnetic', 'full')


def withReference(model, choice, background):
    """Select only the prescribed equilibrium constants, never a mean from live particles."""
    if choice == 'none':
        return model
    if choice not in REFERENCE_CHOICES or model.usesReferenceStress:
        raise ValueError('Select a single reference stress')
    return replace(model, referencePressure=1. if choice in ('gas', 'full') else 0.,
                   referenceField=tuple(background) if choice in ('magnetic', 'full') else (0., 0., 0.))


def referenceMetrics(result, model):
    result.update(referenceField=model.referenceField, referencePressure=model.referencePressure)
    if model.usesReferenceStress:
        result['shiftedEnergyDrift'] = result['final']['shiftedTotal'] / result['initial']['shiftedTotal'] - 1


def snapshot(system, config, model):
    return {key: value.tolist() for key, value in budgets(system, config, model).items()}


def runControl(case, nx, model, *, exportRoot, dtMax=None, plot=True, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3):
    """CPU-only measurement driver. No runner registration or GPU synchronization."""
    if model.volumeDensity is not None:
        raise ValueError('Use the vortex example for the volume constraint')
    from plot import Profiles

    if dtMax is not None and (not math.isfinite(dtMax) or dtMax <= 0):
        raise ValueError('dtMax must be finite and positive')

    system, config, driver = periodicSPMHD(case, nx, model=model)
    end = math.sqrt(model.mu) if case == 'alfven' else 0.5 / math.sqrt(model.gamma)
    acoustic = case in ('sound', 'guide')
    if acoustic:
        end /= 4
        initialX = system.state.positions[:, 0].clone()
        minGap = config.dx
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    initial = snapshot(system, config, model)
    frames = Profiles(case, path, model) if plot else None
    if frames:
        frames.draw(system, 0)
    step, nextFrame = 0, end / 40
    start = time.perf_counter()
    while system.t < end:
        limit = float(timestepLimit(system.state, config, model, adjacency=system.adjacency))
        dt = min(limit, config.maxDt, dtMax if dtMax is not None else limit, end - system.t)
        if step == 0:
            firstDt = dt
        if not math.isfinite(dt) or dt <= 0 or (dt < stallProgress * firstDt and dt < end - system.t):
            raise RuntimeError(f'stopping at t={system.t}, invalid or stalled dt={dt}')
        before = system.t
        system = driver(state=system, f=spmhdStep, dt=dt, config=config,
                        schemeConfig=model, verbose=False).state
        step += 1
        s = system.state
        vmax = float(s.velocities.norm(dim=1).amax())
        if acoustic:
            x = s.positions[:, 0]
            # Particle order is fixed. Include the seam in the unit periodic interval.
            minGap = min(minGap, float(torch.diff(x, append=x[:1] + 1).amin()))
        if progress:
            print(f'step={step} | t={system.t:.9g} | dt={dt:.5g} | maxVelocity={vmax:.6g}', flush=True)
        if not system.t > before or not all(torch.isfinite(a).all() for a in
                (s.positions, s.velocities, s.magneticField, s.internalEnergies, s.densities, s.cleaning)):
            raise RuntimeError('stopping on non-finite state or clock stall')
        if s.internalEnergies.min() <= 0 or s.densities.min() <= 0:
            raise RuntimeError('stopping on loss of positivity')
        alarm = vmax > 100 * (0.001 if acoustic else 0.1 if case == 'alfven' else 0.01)
        if alarm:
            print('[warpSPH] VELOCITY ALARM', flush=True)
        if frames and (system.t >= nextFrame or system.t >= end or
                       (alarm and step % velocityAlarmPlotInterval == 0)):
            frames.draw(system, step)
            if system.t >= nextFrame:
                nextFrame += end / 40
    wall = time.perf_counter() - start
    final = snapshot(system, config, model)
    result = dict(case=case, nx=nx, mu=model.mu, gamma=model.gamma,
                  tensileCorrection=model.tensileCorrection, cleaningSigma=model.cleaningSigma, time=system.t, steps=step,
                  alphaViscosity=model.alphaViscosity, alphaResistivity=model.alphaResistivity,
                  resistivitySignal=model.resistivitySignal, alphaConductivity=model.alphaConductivity,
                  dtMax=dtMax, dtype=str(config.dtype), firstDt=firstDt, seconds=wall, msPerStep=1000 * wall / step,
                  initial=initial, final=final,
                  energyDrift=final['total'] / initial['total'] - 1,
                  entropyDrift=final['entropyProxy'] / initial['entropyProxy'] - 1)
    if case == 'alfven':
        phase = 2 * math.pi * (s.positions[:, 0] - system.t / math.sqrt(model.mu))
        reference = circular_alfven(s.positions[:, 0].numpy(), system.t, length=1., density=1.,
                                    pressure=1., parallel_field=1., amplitude=0.1, bulk_velocity=0.,
                                    direction=1, mu=model.mu)
        exact = torch.from_numpy(reference['field'][:, 1:]) / 0.1
        field = s.magneticField[:, 1:] / 0.1
        exactV = torch.from_numpy(reference['velocity'][:, 1:])
        result.update(fieldError=float((field - exact).norm() / exact.norm()),
                      velocityError=float((s.velocities[:, 1:] - exactV).norm() / exactV.norm()),
                      amplitude=float(field.norm() / exact.norm()),
                      phaseError=float(torch.atan2((field * torch.stack((-phase.sin(), phase.cos()), 1)).sum(),
                                                   (field * exact).sum())))
    if acoustic:
        # Half-period of a standing acoustic wave, compared at particle labels.
        exact = -0.001 * (8 * math.pi * initialX).sin()
        result.update(velocityError=float((s.velocities[:, 0] - exact).norm() / exact.norm()),
                      minGapOverDx=minGap / config.dx,
                      maxFieldChange=float((s.magneticField[:, 0] - (4 if case == 'guide' else 0)).abs().max()))
    referenceMetrics(result, model)
    (path / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    if frames:
        frames.close()
        if video and not encodeFrames(str(path), framerate=12, gif=False):
            raise RuntimeError('Failed to create the VisPy movie')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('alfven', 'divergence', 'sound', 'guide'))
    parser.add_argument('--nx', type=int, default=64)
    parser.add_argument('--xi', type=float, choices=(0., 0.5, 1.), default=0.,
                        help='Fraction of the symmetric monopole force subtracted')
    parser.add_argument('--sigma', type=float, help='Omit for ideal, 0 for wave transport, 0.2 for damping')
    parser.add_argument('--alpha-viscosity', type=float, default=0., help='Compression-only shock viscosity')
    parser.add_argument('--alpha-resistivity', type=float, default=0., help='Full-field artificial resistivity')
    parser.add_argument('--alpha-conductivity', type=float, default=0.,
                        help='Price thermal diffusion driven by gas-pressure jumps')
    parser.add_argument('--resistivity-signal', choices=RESISTIVITY_SIGNALS, default='fast',
                        help='Use the fast-wave bound or the transverse relative pair speed')
    parser.add_argument('--reference-stress', choices=REFERENCE_CHOICES, default='none')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    model = SPMHDConfig(cleaningSigma=args.sigma, tensileCorrection=args.xi,
                        alphaViscosity=args.alpha_viscosity, alphaResistivity=args.alpha_resistivity,
                        resistivitySignal=args.resistivity_signal, alphaConductivity=args.alpha_conductivity)
    bx = {'guide': 4., 'alfven': 1.}.get(args.case, 0.)
    if not bx and args.reference_stress in ('magnetic', 'full'):
        parser.error('Only the guide and alfven cases prescribe a nonzero background field')
    model = withReference(model, args.reference_stress, (bx, 0., 0.))
    runControl(args.case, args.nx, model,
               dtMax=args.dt_max, exportRoot=args.export_root, plot=True, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
