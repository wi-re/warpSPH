"""Record clean solver-gallery trajectories with Remote registration and preview video.

The browser viewer and its development server do not import this module.
Recordings go in an explicit campaign folder; an existing output directory is refused.
"""
from __future__ import annotations
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path


def _recording_case(value):
    if value == 'wake':
        raise argparse.ArgumentTypeError(
            'the November 2026 wake is a historical preset. Its bundled recorder '
            'is available at f3c8bb97:scripts/record_solver_gallery.py. '
            'See README.md under Gallery for the frozen follow-up recipe.')
    return value


def _case_defaults(name):
    if name == 'triple':
        from warpSPH.cases.compressible.triplePoint import triplePointCase as case
        return case, 128, 5.0
    if name == 'khh':
        from warpSPH.cases.compressible.kelvinHelmholtz import kelvinHelmholtzCase as case
        return case, 256, 4.0
    if name == 'sloshing':
        from warpSPH.cases.freeSurface.sloshingTank import sloshingTankCase as case
        return case, 200, 7.0
    if name == 'random':
        from warpSPH.cases.periodic.randomFlow import randomFlowCase as case
        return case, 128, 6.0
    if name == 'tgv':
        from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase as case
        return case, 512, 1.0
    raise ValueError(f'Unknown gallery case {name!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=_recording_case,
                   choices=['triple', 'khh', 'sloshing', 'random', 'tgv'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--duration', type=float)
    p.add_argument('--nx', type=int, help='particles per axis (case default otherwise)')
    p.add_argument('--seed', type=int, default=20261017, help='random-flow noise seed')
    p.add_argument('--viscosity', type=float, default=0.005, help='random-flow kinematic viscosity')
    p.add_argument('--interval', type=float, default=0.025)
    args = p.parse_args()
    if args.interval <= 0:
        p.error('--interval must be positive')
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import h5py
    import numpy as np
    from warpSPH.runner import run
    case, nx, duration = _case_defaults(args.case)
    nx = args.nx if args.nx is not None else nx
    if nx < 2 or args.viscosity < 0:
        p.error('nx must be >= 2 and viscosity nonnegative')
    duration = args.duration if args.duration is not None else duration
    args.output.mkdir(parents=True, exist_ok=False)
    from warpsph_remote.publisher import SimulationPublisher
    publisher = SimulationPublisher(f'Gallery 2026-11-03 | {args.case} nx={nx}', measurements=True, diagnostic_interval=.1)
    (args.output / 'remote.json').write_text(json.dumps(dict(id=publisher.id, endpoint=publisher.info['endpoint']), indent=2))
    print(f'Remote run registered: {publisher.id}', flush=True)
    output = h5py.File(args.output / 'trajectory.h5', 'w')
    output.attrs.update(format='warpSPHRemote-stacked-v1', case=case.name,
                        pressureUnits='stored solver units', requestedExportInterval=args.interval)
    dyn = output.create_group('frames')
    static = output.create_group('particles')
    diag = output.create_group('diagnostics')
    times = output.create_dataset('time', (0,), maxshape=(None,), dtype='f8', chunks=True)
    next_time = 0.0
    last_progress = 0.0
    count = 0
    last_t = -1.0
    last_accepted_time = 0.0

    def capture(ctx, state, t, force=False):
        nonlocal next_time, count, last_t
        if t <= last_t or (not force and t + 1e-12 < next_time):
            return
        s = state.state
        arrays = {}
        for name in ('positions', 'velocities', 'densities', 'pressures', 'supports'):
            tensor = getattr(s, name, None)
            if tensor is None:
                raise RuntimeError(f'{name} unavailable at t={t}; refusing incomplete recording')
            arrays[name] = tensor.detach().cpu().numpy()
            if not np.isfinite(arrays[name]).all():
                raise RuntimeError(f'Nonfinite {name} at t={t}')
        if getattr(s, 'internalEnergies', None) is not None:
            arrays['internalEnergies']=s.internalEnergies.detach().cpu().numpy()
            if not np.isfinite(arrays['internalEnergies']).all(): raise RuntimeError('Nonfinite internal energy')
        if count == 0:
            domain = output.create_group('domain')
            for name in ('min', 'max', 'periodic'):
                domain.create_dataset(name, data=getattr(ctx.config.domain, name).detach().cpu().numpy())
        for name in ('UIDs', 'kinds', 'masses'):
            data = getattr(s, name).detach().cpu().numpy()
            if count == 0:
                static.create_dataset(name, data=data)
            elif not np.array_equal(static[name][...], data):
                raise RuntimeError(f'{name} changed: this fixed-identity recorder requires a per-frame mapping')
        for name, data in arrays.items():
            if count == 0:
                chunks = (1, min(data.shape[0], 8192), *data.shape[1:])
                dyn.create_dataset(name, (0, *data.shape), maxshape=(None, *data.shape),
                                   dtype=data.dtype, chunks=chunks, compression='gzip',
                                   compression_opts=1, shuffle=True)
            ds = dyn[name]
            ds.resize(count + 1, axis=0)
            ds[count] = data
        fluid = static['kinds'][...] == 0
        v = arrays['velocities'][fluid].astype('f8')
        rows = dict(kineticEnergy=float((0.5 * static['masses'][...][fluid] * (v*v).sum(-1)).sum()),
                    maxSpeed=float(np.linalg.norm(v, axis=-1).max()),
                    meanDensity=float(arrays['densities'][fluid].astype('f8').mean()),
                    particles=int(fluid.sum()))
        if 'internalEnergies' in arrays:
            rows['internalEnergy']=float((static['masses'][...][fluid]*arrays['internalEnergies'][fluid].astype('f8')).sum())
            rows['totalEnergy']=rows['kineticEnergy']+rows['internalEnergy']
        for name, value in rows.items():
            if count == 0:
                diag.create_dataset(name, (0,), maxshape=(None,), chunks=True, dtype='f8')
            ds = diag[name]
            ds.resize(count + 1, axis=0)
            ds[count] = value
        times.resize(count + 1, axis=0)
        times[count] = t
        count += 1
        last_t = t
        next_time = (int((t + 1e-10) / args.interval) + 1) * args.interval
        output.flush()

    def extra_data(ctx, state):
        data = case.extraData(ctx, state) if case.extraData else {}
        publisher.initial_state(ctx, state)
        return data

    def accepted_step(ctx, state, completed_steps):
        nonlocal last_accepted_time, last_progress
        if case.acceptedStep:
            case.acceptedStep(ctx, state, completed_steps)
        last_accepted_time = ctx.readTime(state)
        capture(ctx, state, last_accepted_time)
        now = time.monotonic()
        if now - last_progress > 20:
            print(json.dumps(dict(case=args.case, step=completed_steps, time=last_accepted_time,
                                  frames=count)), flush=True)
            last_progress = now
        publisher.post_step(ctx, state, completed_steps)

    params = dict(seed=args.seed, bounded=False, obstacle=False,
                  inviscid=False, nu=args.viscosity,
                  targetDt=.00025 * 128 / nx) if args.case == 'random' else {}
    if args.case == 'tgv':
        params=dict(nu=args.viscosity,inviscid=False,initialPressure=True,machTarget=.1,referenceVelocity=1.0)
    elif args.case == 'triple':
        params=dict(equalMass=True)
    elif args.case == 'sloshing':
        # Preserve the reference acoustic timestep / particle-spacing ratio.
        params=dict(targetDt=.0001 * 200 / nx)
    if args.case == 'random':
        output.attrs.update(seed=args.seed, kinematicViscosity=args.viscosity,
                            initialVelocity='tileable divergence-free Perlin potential; max speed 1',
                            description='Periodic 2D decaying random WCSPH (deltaSPH), no forcing')
    try:
        recorded_case = replace(case, acceptedStep=accepted_step, extraData=extra_data)
        result = run(recorded_case, nx=nx, tLimit=duration,
                     plot=True, video=True, plotBackend='vispy', plotInterval=100,
                     exportRoot=str(args.output / 'preview'),
                     store=False, show=False, holdPlot=False, progress=True, velocityAlarmPlotInterval=1,
                     device='cuda', params=params, stallDtSteps=500, stallProgress=1e-3)
        completed = result.nSteps > 0 and not (result.diverged or result.stopReason)
        if completed:
            capture(result.ctx, result.state, last_accepted_time, force=True)
            publisher.finish(result.ctx, result.state, result.nSteps)
        result.ctx.spec.save(str(args.output / 'caseSpec.json'))
        summary = dict(case=case.name, scheme=str(result.ctx.scheme), nx=nx,
                       steps=result.nSteps, frames=count, finalTime=last_accepted_time,
                       requestedDuration=duration, exportInterval=args.interval,
                       requestedParameters=params,
                       wallSeconds=result.wallTime, diverged=result.diverged,
                       stopReason=result.stopReason, velocityAlarms=result.velocityAlarms,
                       pressureUnits='stored solver units', firstFrameIsAfterFirstStep=True,
                       seed=args.seed if args.case == 'random' else None,
                       kinematicViscosity=args.viscosity if args.case == 'random' else None,
                       fixedSoundSpeed=float(result.ctx.schemeConfig.fluid.fixedSoundSpeed) if args.case == 'random' else None)
        output.attrs.update(completed=completed,
                            steps=result.nSteps, wallSeconds=result.wallTime)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        (args.output / 'diagnostics.json').write_text(json.dumps(result.trajectory) + '\n')
        print(json.dumps(summary), flush=True)
        if not completed:
            raise RuntimeError(result.stopReason or 'Simulation did not complete; see summary.json')
    except BaseException as error:
        publisher.close('failed', str(error))
        raise
    else:
        publisher.close('completed')
    finally:
        output.close()


if __name__ == '__main__':
    main()
