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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['triple', 'khh', 'sloshing', 'random', 'tgv', 'wake'], required=True)
    p.add_argument('--shape', choices=['disk','square'], default='disk')
    p.add_argument('--wake-layout', choices=['pinned-frame', 'periodic'], default='pinned-frame')
    p.add_argument('--wake-length', type=float, default=24.0)
    p.add_argument('--wake-height', type=float, default=12.0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--duration', type=float)
    p.add_argument('--nx', type=int, help='particles per axis (case default otherwise)')
    p.add_argument('--seed', type=int, default=20261017, help='random-flow noise seed')
    p.add_argument('--viscosity', type=float, default=0.005, help='random-flow kinematic viscosity')
    p.add_argument('--interval', type=float, default=0.025)
    args = p.parse_args()
    if args.interval <= 0:
        p.error('--interval must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')
    import h5py
    import numpy as np
    from warpSPH.runner import run
    if args.case == 'triple':
        from warpSPH.cases.compressible.triplePoint import triplePointCase as case
        nx, duration = 128, 5.0
    elif args.case == 'khh':
        from warpSPH.cases.compressible.kelvinHelmholtz import kelvinHelmholtzCase as case
        nx, duration = 256, 4.0
    elif args.case == 'sloshing':
        from warpSPH.cases.freeSurface.sloshingTank import sloshingTankCase as case
        nx, duration = 200, 7.0
    elif args.case == 'tgv':
        from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase as case
        nx, duration = 512, 1.0
    elif args.case == 'wake':
        from warpSPH.cases.boundaries.cylinderWake import cylinderWakeCase as case
        nx, duration = 384, 12.0
    else:
        from warpSPH.cases.periodic.randomFlow import randomFlowCase as case
        nx, duration = 128, 6.0
    nx = args.nx if args.nx is not None else nx
    if nx < 2 or args.viscosity < 0:
        p.error('nx must be >= 2 and viscosity nonnegative')
    duration = args.duration if args.duration is not None else duration
    old_step = case.postStep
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

    def capture(ctx, state, force=False):
        nonlocal next_time, count, last_t
        t = float(state.t)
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

    def post_step(ctx, state, step):
        nonlocal last_progress
        if old_step:
            old_step(ctx, state, step)
        capture(ctx, state)
        now = time.monotonic()
        if now - last_progress > 20:
            print(json.dumps(dict(case=args.case, step=step, time=float(state.t), frames=count)), flush=True)
            last_progress = now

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
    elif args.case == 'wake':
        params=dict(shape=args.shape,Re=100.0,Ly=6.0,xb=4.0,band=.75,soundSpeed=10.0,fluidViscosity='alpha',targetDt=.001)
        if args.wake_layout == 'periodic':
            if min(args.wake_length, args.wake_height) < 8:
                p.error('The periodic wake layout requires at least eight diameters per axis')
            params.update(Ly=args.wake_height, xb=args.wake_length / 4)
            original_initial_conditions = case.initialConditions

            def periodic_initial_conditions(ctx, system):
                original_initial_conditions(ctx, system)
                # Keep the case's uniform initial velocity and analytic cylinder;
                # remove the prescribed-velocity bands on both periodic seams.
                ctx.schemeConfig.boundaryConditions = []
                ctx.scratch['blockage'] = ctx.param('D') / args.wake_height
                output.attrs.update(wakeLayout='fully periodic; no pinned velocity bands; no forcing',
                                    initialReynoldsNumber=100.0, cylinderDiameter=1.0)

            case = replace(case, initialConditions=periodic_initial_conditions)
    if args.case == 'random':
        output.attrs.update(seed=args.seed, kinematicViscosity=args.viscosity,
                            initialVelocity='tileable divergence-free Perlin potential; max speed 1',
                            description='Periodic 2D decaying random WCSPH (deltaSPH), no forcing')
    try:
        recorded_case = publisher.bind_case(replace(case, postStep=post_step))
        result = run(recorded_case, nx=nx, tLimit=duration,
                     **(dict(L=args.wake_length if args.wake_layout=='periodic' else 12.0,cudaGraph=True) if args.case=='wake' else {}),
                     plot=True, video=True, plotInterval=100, exportRoot=str(args.output / 'preview'),
                     store=False, show=False, holdPlot=False, progress=True, velocityAlarmPlotInterval=1,
                     device='cuda', params=params, stallDtSteps=500, stallProgress=1e-5)
        capture(result.ctx, result.state, force=True)
        publisher.finish(result.ctx, result.state, result.nSteps)
        publisher.close('failed' if result.diverged or result.stopReason else 'completed', result.stopReason or '')
        result.ctx.spec.save(str(args.output / 'caseSpec.json'))
        summary = dict(case=case.name, scheme=str(result.ctx.scheme), nx=nx,
                       steps=result.nSteps, frames=count, finalTime=float(result.state.t),
                       requestedDuration=duration, exportInterval=args.interval,
                       requestedParameters=params,
                       wallSeconds=result.wallTime, diverged=result.diverged,
                       stopReason=result.stopReason, velocityAlarms=result.velocityAlarms,
                       pressureUnits='stored solver units', firstFrameIsAfterFirstStep=True,
                       seed=args.seed if args.case == 'random' else None,
                       kinematicViscosity=args.viscosity if args.case == 'random' else None,
                       fixedSoundSpeed=float(result.ctx.schemeConfig.fluid.fixedSoundSpeed) if args.case == 'random' else None)
        if args.case == 'wake':
            summary.update(wakeLayout=args.wake_layout,
                           domainLength=args.wake_length if args.wake_layout=='periodic' else 12.0,
                           domainHeight=args.wake_height if args.wake_layout=='periodic' else 6.0,
                           flowMaintenance='unforced initial uniform velocity; bulk speed may decay' if args.wake_layout=='periodic' else 'pinned velocity frame')
        output.attrs.update(completed=not result.diverged and result.stopReason is None,
                            steps=result.nSteps, wallSeconds=result.wallTime)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        (args.output / 'diagnostics.json').write_text(json.dumps(result.trajectory) + '\n')
        print(json.dumps(summary), flush=True)
        if result.diverged or result.stopReason:
            raise RuntimeError('Simulation stopped early; see summary.json')
    except BaseException as error:
        publisher.close('failed', str(error))
        raise
    finally:
        output.close()


if __name__ == '__main__':
    main()
