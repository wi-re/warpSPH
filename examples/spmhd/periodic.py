"""Run a short, periodic SPMHD control with CPU RK4 and a VisPy movie."""
import argparse
import json
import math
from pathlib import Path
import time
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from _mhdReference import circular_alfven

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.diagnostics.spmhd import budgets
from warpSPH.modules.spmhd import timestepLimit
from warpSPH.runner.media import encodeFrames
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def snapshot(system, config, model):
    return {key: value.tolist() for key, value in budgets(system, config, model).items()}


def runControl(case, nx, model, *, exportRoot, dtMax=None, plot=True, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3):
    """CPU-only measurement driver. No runner registration or GPU synchronization."""
    from plot import Profiles

    if dtMax is not None and (not math.isfinite(dtMax) or dtMax <= 0):
        raise ValueError('dtMax must be finite and positive')

    system, config, driver = periodicSPMHD(case, nx, model=model)
    end = math.sqrt(model.mu) if case == 'alfven' else 0.5 / math.sqrt(model.gamma)
    path = Path(exportRoot)
    path.mkdir(parents=True, exist_ok=False)
    initial = snapshot(system, config, model)
    frames = Profiles(case, path, model) if plot else None
    if frames:
        frames.draw(system, 0)
    step, nextFrame = 0, end / 40
    start = time.perf_counter()
    while system.t < end:
        limit = float(timestepLimit(system.state, config, model))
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
        if progress:
            print(f'step={step} | t={system.t:.9g} | dt={dt:.5g} | maxVelocity={vmax:.6g}', flush=True)
        if not system.t > before or not all(torch.isfinite(a).all() for a in
                (s.positions, s.velocities, s.magneticField, s.internalEnergies, s.densities, s.cleaning)):
            raise RuntimeError('stopping on non-finite state or clock stall')
        if s.internalEnergies.min() <= 0 or s.densities.min() <= 0:
            raise RuntimeError('stopping on loss of positivity')
        alarm = vmax > 100 * (0.1 if case == 'alfven' else 0.01)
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
                  cleaningSigma=model.cleaningSigma, time=system.t, steps=step,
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
    (path / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    if frames:
        frames.close()
        if video and not encodeFrames(str(path), framerate=12, gif=False):
            raise RuntimeError('Failed to create the VisPy movie')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('alfven', 'divergence'))
    parser.add_argument('--nx', type=int, default=64)
    parser.add_argument('--sigma', type=float, help='Omit for ideal, 0 for wave transport, 0.2 for damping')
    parser.add_argument('--dt-max', type=float, help='Additional timestep cap in box units')
    parser.add_argument('--export-root', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    runControl(args.case, args.nx, SPMHDConfig(cleaningSigma=args.sigma),
               dtMax=args.dt_max, exportRoot=args.export_root, plot=True, video=True,
               progress=True, velocityAlarmPlotInterval=1, stallProgress=1e-3)
