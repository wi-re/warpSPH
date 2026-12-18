#!/usr/bin/env python
"""Run the sloshing-tank benchmark (SPHERIC Test Case 10).

    python examples/sloshingTank/run_sloshingTank.py --scheme wcsph
    python examples/sloshingTank/run_sloshingTank.py --scheme wcsph --replot \
        --experiment /path/to/lateral_water_1x.txt

`--scheme wcsph`  -> weakly compressible `deltaSPH`.
`--scheme acsph`  -> artificial-compressibility SPH (`artificialCompressible`).
`--scheme dfsph`  -> native incompressible `dfsph`, with the integrator /
                     kernel / CFL preset that scheme needs.

Writes a simulation series and Sensor 1 plot to `examples/sloshingTank/output/`.
The case supplies the prescribed roll. Pass `--experiment` to add measured
pressure and roll using the optional warpSPHCases checkout tools.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace

from warpSPHBootstrap import bootstrap

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

#: Extra spec fields each scheme needs. `wcsph` keeps the case defaults.
SCHEME_PRESETS = {
    'wcsph': dict(scheme='deltaSPH'),
    # De Courcy et al. 2024; the case's `configureScheme` supplies the PST,
    # viscosity and forwardEuler integrator (ACSPH_PLAN.md).
    'acsph': dict(scheme='artificialCompressible', integrationScheme='forwardEuler'),
    # omniSPH's incompressible loop (`dfsphPredictor`), the one that supports analytic walls; the integrator / kernel / CFL of the dfsph preset
    'omni': dict(
        scheme='dfsphPredictor',
        integrationScheme='semiImplicitEuler',
        kernel='Wendland2',
        supportMode='SuperSymmetric',
        cflFactor=0.2,
        dt=1.0e-3,
        maxDt=2.0e-3,
    ),
    # the SPlisHSPlasH-style reference (two solves) and plain IISPH on analytic walls (troubleshooting schemes of DFSPH_IMPROVEMENT_PLAN.md, hooked up in stage 2 C)
    'vdps': dict(scheme='dfsphShift', kernel='Wendland4', dt=.0002, maxDt=.0002),
    'iisph': dict(scheme='iisph', integrationScheme='semiImplicitEuler', kernel='Wendland2', supportMode='SuperSymmetric', cflFactor=0.2, dt=1.0e-3, maxDt=2.0e-3),
    'dfsph': dict(
        scheme='dfsph',
        integrationScheme='semiImplicitEuler',
        kernel='Wendland2',
        supportMode='SuperSymmetric',
        cflFactor=0.2,
        dt=1.0e-3,
        maxDt=2.0e-3,
    ),
}


def parseArgs(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scheme', choices=sorted(SCHEME_PRESETS), default='wcsph')
    p.add_argument('--nx', type=int, default=None, help='particles across the tank width')
    p.add_argument('--tLimit', type=float, default=7.0, help='simulated end time [s]')
    p.add_argument('--nSteps', type=int, default=None,
                   help='fixed step count (smoke tests); overrides --tLimit')
    p.add_argument('--rollDataFile', type=str, default=None,
                   help='override the case’s packaged roll history')
    p.add_argument('--experiment', metavar='LATERAL_WATER_TABLE',
                   help='overlay the original measured Sensor 1 pressure and roll (requires warpSPHCases)')
    p.add_argument('--repeatability', metavar='PEAK_TABLE',
                   help='add the measured repeatability peak band when comparing with --experiment')
    p.add_argument('--targetDt', type=float, default=None,
                   help='WCSPH: the timestep itself when --soundSpeed is set '
                        '(case default 1e-4, the diffSPH value); with '
                        '--soundSpeed 0 it reverts to the legacy back-solve '
                        'where c_s scales as ~1/targetDt')
    p.add_argument('--soundSpeed', type=float, default=None,
                   help='WCSPH: pin c_0 instead of back-solving it out of '
                        'targetDt (case default 20, the diffSPH value). Pass 0 '
                        'to restore the back-solve.')
    p.add_argument('--integrationScheme', type=str, default=None,
                   help='override the integrator (case default for wcsph: '
                        'semiImplicitEuler; rungeKutta2/rungeKutta4 also valid)')
    p.add_argument('--noPenShift', default=None,
                   choices=('derivative', 'finalize', 'impulse', 'off'),
                   help="mDBC no-penetration correction placement: 'derivative' "
                        "(in dvdt, historical), 'finalize' (once per step, "
                        "DualSPHysics-style velocity replacement), 'impulse' "
                        "(once per step, added to the integrated velocity; "
                        "CEILING_STICKING_PLAN.md §7.1) or 'off'. "
                        "DELTASPH_VALIDATION_PLAN 5.9")
    p.add_argument('--timeCentredContinuity', action=argparse.BooleanOptionalAction, default=None,
                   help='density as a drift field under Verlet-family integrators '
                        '(schemeConfig.timeCentredContinuity, default on since 2026-09-29; '
                        'CEILING_STICKING_PLAN.md §3/§6). Unset = config default')
    p.add_argument('--wallBC', type=str, default=None,
                   choices=['freeSlip', 'noSlip', 'extended', 'zeros', 'constant'],
                   help='wall boundary condition (case default freeSlip; '
                        'diffSPH mirrors, i.e. noSlip, for its viscous term)')
    p.add_argument('--wallRepresentation', choices=('particles', 'analytic'), default=None,
                   help="tank walls as boundary particles (default) or as an analytic "
                        "warpSPHBoundaries body (wcsph only); Sensor 1 is then the fluid probe")
    p.add_argument('--analyticWallPressure', choices=('hydrostatic', 'normal'), default=None,
                   help='WCSPH analytic-wall pressure condition; native solvers use their iisph boundary policies')
    p.add_argument('--nh', type=float, default=None, help='neighbours per support radius n_h (case default 4; omniSPH: 2.57)')
    p.add_argument('--kernel', type=str, default=None,
                   help="kernel override (case default Wendland4; analytic walls need Wendland2 "
                        "for their shifting term and default to it)")
    p.add_argument('--alpha', type=float, default=None,
                   help='WCSPH artificial-viscosity coefficient (case default 0.02)')
    p.add_argument('--no-shift', dest='shift', action='store_false', default=True,
                   help='WCSPH: disable the δ⁺-SPH particle shift (shift A/B)')
    p.add_argument('--shift-projection', dest='shiftProjection', default=None,
                   choices=['surfaceNormal', 'mat', 'dot', 'zero'],
                   help='WCSPH: free-surface shift projection scheme '
                        '(default: surfaceNormal, the Sun 2019 Eq. 20-21 treatment)')
    p.add_argument('--correctdrhodt', action='store_true', default=False,
                   help='WCSPH: add the Sun 2019 Eq. (9) δu continuity terms '
                        '(volume-consistency fix for free-surface de-densification)')
    p.add_argument('--background-pressure', dest='backgroundPressure', type=float,
                   default=None, help='WCSPH: uniform p_b added to the EOS [Pa, '
                        'case units are rho0=1 -- pass in the same scale as c_s^2]')
    p.add_argument('--smoothSigma', type=float, default=0.01,
                   help='Gaussian smoothing width for the simulated pressure [s]')
    p.add_argument('--replot', action='store_true', default=False,
                   help='skip the sim; rebuild the figure from <scheme>_series.npz')
    p.add_argument('--plot', dest='plot', action='store_true', default=False,
                   help='open the live field window during the run')
    p.add_argument('--storeInterval', type=int, default=None,
                   help='steps between stored states (storeMode=states). Checkpoints '
                        'are resumable, so a run that blows up can be reopened just '
                        'before it rather than re-run per hypothesis.')
    p.add_argument('--storeMode', type=str, default=None,
                   choices=('states', 'trajectory'),
                   help="'states' = one HDF5 per stored step; 'trajectory' = one "
                        'growing file')
    p.add_argument('--store', dest='store', action='store_true', default=False,
                   help='write the HDF5 trajectory')
    p.add_argument('--video', action=argparse.BooleanOptionalAction, default=True,
                   help='render velocity/density frames every --plotInterval steps '
                        'and encode <scheme>_field.{mp4,gif} (headless-safe); on by '
                        'default so every run is observable -- pass --no-video to '
                        'opt out')
    p.add_argument('--plotInterval', type=int, default=None,
                   help='steps between rendered frames (video); case default 50')
    p.add_argument('--out', type=str, default=OUTDIR, help='output directory')
    p.add_argument('--mdbcDensityScheme', default=None, choices=('ramped', 'band', 'english2025'),
                    help="override WeaklyCompressibleSPHConfig.mdbcDensityScheme "
                         "(case default 'ramped'). Same override pattern and "
                         "choices as scripts/probe_deltaSPHMarrone.py -- "
                         "BOUNDARY_DENSITY_PLAN.md §5-6.")
    p.add_argument('--densityDiffusionTerm', default=None,
                    choices=('deltaSPH', 'denormalized', 'densityOnly', 'deltaOnly',
                             'denormalizedOnly', 'deltaSPH_wrongSign',
                             'moltenicolagrossi2009', 'fourtakas2019'),
                    help="override DensityDiffusionScheme (case default "
                         "'deltaSPH'). DELTASPH_VALIDATION_PLAN.md Part 8.16.")
    p.add_argument('--noFlagIsolated', action='store_true',
                   help="don't flag isolated rows as free surface (SurfaceDetectionConfig."
                        'flagIsolated=False) -- A/B of OPEN_PROBLEMS §8')
    p.add_argument('--pressureForceRenormalized', action='store_true',
                    help="apply gradient renormalization to the pressure-force "
                         "kernel gradient, gated on kernel-sum completeness "
                         "(poup>0.95) and bulk classification -- DualSPHysics-"
                         "style, per BOUNDARY_DENSITY_PLAN.md §10 / "
                         "DELTASPH_VALIDATION_PLAN.md §5.23/§5.32/§5.38. Off "
                         "by default (case default too).")
    args = p.parse_args(argv)
    if args.repeatability and not args.experiment:
        p.error('--repeatability requires --experiment')
    return args


def buildSpec(case, args):
    from warpSPH.runner import CaseSpec

    spec = CaseSpec(caseName=case.name, scheme=case.scheme,
                    params=dict(case.params)).merged(**case.defaults)
    overrides = dict(SCHEME_PRESETS[args.scheme])
    overrides.update(
        caseName=f'16-sloshingTank-{args.scheme}',
        tLimit=args.tLimit,
        plot=args.plot or args.video, store=args.store,
        video=args.video, show=False, plotBackend='vispy',
        exportRoot=os.path.abspath(args.out),
        progress=True,
        # frozen-run watchdogs (CLAUDE.md): the alarm draws every step while
        # active, and a run that stops advancing sim time ends itself
        velocityAlarmPlotInterval=1, stallProgress=1e-3,
    )
    if args.video and args.plotInterval is None:
        overrides['plotInterval'] = 50
    if args.plotInterval is not None:
        overrides['plotInterval'] = args.plotInterval
    if args.nx is not None:
        overrides['nx'] = args.nx
    if args.nSteps is not None:
        overrides['nSteps'] = args.nSteps
    if args.storeInterval is not None:
        overrides['storeInterval'] = args.storeInterval
    if args.storeMode is not None:
        overrides['storeMode'] = args.storeMode
    params = {}
    if args.rollDataFile is not None:
        params['rollDataFile'] = os.path.abspath(args.rollDataFile)
    if args.nh is not None:
        overrides['n_h'] = args.nh
    if args.kernel is not None:
        overrides['kernel'] = args.kernel
    elif args.wallRepresentation == 'analytic':
        overrides['kernel'] = 'Wendland2'
    if args.integrationScheme is not None:
        overrides['integrationScheme'] = args.integrationScheme
    if args.targetDt is not None:
        params['targetDt'] = args.targetDt
    if args.soundSpeed is not None:
        # 0 == "no explicit c_0", which is what setupTimestep reads as the
        # legacy back-solve (None), so `--soundSpeed 0` is the escape hatch.
        params['soundSpeed'] = args.soundSpeed if args.soundSpeed > 0 else None
    if args.alpha is not None:
        params['alpha'] = args.alpha
    if args.wallBC is not None:
        params['wallBC'] = args.wallBC
    if args.wallRepresentation is not None:
        params['wallRepresentation'] = args.wallRepresentation
    if args.analyticWallPressure is not None:
        params['analyticWallPressure'] = args.analyticWallPressure
    if args.noPenShift is not None:
        params['noPenShift'] = args.noPenShift
    if args.timeCentredContinuity is not None:
        params['timeCentredContinuity'] = args.timeCentredContinuity
    if args.scheme == 'wcsph':
        params['shifting'] = args.shift
        params['correctdrhodt'] = args.correctdrhodt
        if args.shiftProjection is not None:
            params['shiftProjection'] = args.shiftProjection
        if args.backgroundPressure is not None:
            params['backgroundPressure'] = args.backgroundPressure
    if params:
        overrides['params'] = params
    return spec.merged(**overrides)


def loadExperiment(path, repeatability):
    from warpSPHCases.reference import loadTC10LateralWater, loadTC10Repeatability

    record = loadTC10LateralWater(path)
    band = None
    if repeatability is not None:
        peaks = loadTC10Repeatability(repeatability)
        band = float(peaks.min()), float(peaks.max())
    return record, band


def smoothSimulated(t, pressure, sigma):
    """Resample simulation-only plots at the solver's median output interval."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    valid = np.isfinite(t) & np.isfinite(pressure)
    t, pressure = t[valid], pressure[valid]
    if t.size < 3 or sigma <= 0:
        return t, pressure
    dt = np.median(np.diff(t))
    grid = np.arange(t[0], t[-1], dt)
    return grid, gaussian_filter1d(np.interp(grid, t, pressure), sigma / dt)


def makeFigure(scheme, nx, series, smoothSigma, tLimit, out, experiment=None, band=None):
    """Save Sensor 1 pressure and applied roll as PNG and PDF."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = series['t']; p = series['sensorPressure']; probe = series['sensorPressureProbe']
    roll = series['rollAngleDeg']
    diverged = bool(series['diverged'])
    noField = np.allclose(np.nan_to_num(p), 0.0) and np.allclose(np.nan_to_num(probe), 0.0)
    tEnd = float(np.nanmax(t[np.isfinite(t)])) if np.isfinite(t).any() else tLimit

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1]))
    if band is not None:
        ax[0].axhspan(band[0], band[1], color='tab:orange', alpha=0.12,
                      label=f'measured impact-peak band ({band[0]:.0f}-{band[1]:.0f} Pa)')
    ax[0].plot(t, p, lw=0.5, color='tab:blue', alpha=0.3, label='simulated (raw)')
    if experiment is not None:
        from warpSPHCases.reference import gaussianSmooth

        expT, expP, expRoll = experiment
        ax[0].plot(expT, expP, lw=0.8, ls='--', color='0.5', alpha=0.5,
                   label='measured (raw)')
        if smoothSigma > 0:
            label = f'{smoothSigma * 1e3:.0f} ms smoothing'
            gridT, smoothP = gaussianSmooth(expT, expP, smoothSigma)
            ax[0].plot(gridT, smoothP, lw=1.3, ls='--', color='0.3', label=f'measured, {label}')
            if tEnd > 0 and np.count_nonzero(np.isfinite(p)) >= 2:
                gridT, smoothP = gaussianSmooth(t, p, smoothSigma)
                ax[0].plot(gridT, smoothP, lw=1.6, color='tab:blue', label=f'simulated, {label}')
        # Keep the measured trace legible if the simulation produces a spike.
        if np.isfinite(expP).any():
            lim = 2.2 * max(abs(np.nanmin(expP)), abs(np.nanmax(expP)), 1.0)
            ax[0].set_ylim(-0.6 * lim, lim)
        ax[1].plot(expT, expRoll, lw=1.4, ls='--', color='0.4', label='measured roll')
    elif smoothSigma > 0:
        gridT, smoothP = smoothSimulated(t, p, smoothSigma)
        if gridT.size:
            ax[0].plot(gridT, smoothP, lw=1.6, color='tab:blue',
                       label=f'simulated (smoothed {smoothSigma * 1e3:.0f} ms)')
    if probe.size == t.size and not noField:
        ax[0].plot(t, probe, lw=0.8, color='tab:green', alpha=0.6,
                   label='simulated (fluid-probe)')
    if diverged:
        ax[0].axvline(tEnd, color='tab:red', lw=1.2, ls=':')
        ax[0].text(tEnd, 0.96, ' diverged', color='tab:red', fontsize=9,
                   ha='right', va='top', rotation=90, transform=ax[0].get_xaxis_transform())
    if noField:
        ax[0].text(0.5, 0.5, 'No nonzero Sensor 1 pressure samples',
                   transform=ax[0].transAxes, ha='center', va='center',
                   fontsize=10, color='0.4', style='italic')
    ax[0].set_ylabel('Sensor 1 pressure [Pa]')
    ax[0].set_title(f'Sloshing tank (SPHERIC Test Case 10) -- {scheme}, nx={nx}'
                    + ('  [DIVERGED at t={:.6g} s]'.format(tEnd) if diverged else
                       '  [ran to t={:.6g} s]'.format(tEnd)))
    ax[0].legend(fontsize=8, loc='upper left')
    ax[0].grid(alpha=0.3)

    ax[1].plot(t, roll, lw=1.0, color='tab:red', label='applied roll')
    ax[1].set_xlabel('time [s]'); ax[1].set_ylabel('roll [deg]')
    end = min(tLimit, float(experiment[0][-1])) if experiment is not None else tEnd
    ax[1].set_xlim(0, end if end > 0 else tLimit)
    ax[1].legend(fontsize=8, loc='upper right'); ax[1].grid(alpha=0.3)
    fig.tight_layout()

    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{scheme}_sensor_pressure.{ext}'), dpi=150)
    plt.close(fig)
    return noField, tEnd


def loadSeries(out, scheme):
    import numpy as np
    return dict(np.load(os.path.join(out, f'{scheme}_series.npz')))


def main(argv=None):
    args = parseArgs(sys.argv[1:] if argv is None else argv)
    import numpy as np
    experiment, band = loadExperiment(args.experiment, args.repeatability) if args.experiment else (None, None)
    os.makedirs(args.out, exist_ok=True)

    # File-naming tag: `args.scheme` plus any mDBC/DDT override, so an A/B run
    # doesn't overwrite the plain scheme's own recorded output (same idea as
    # scripts/probe_deltaSPHMarrone.py's `_mdbcRho-...`/`_ddt-...` suffixes).
    tag = (args.scheme
          + ('_analytic' if args.wallRepresentation == 'analytic' else '')
          + (f'_{args.kernel}' if args.kernel else '')
          + (f'_mdbcRho-{args.mdbcDensityScheme}' if args.mdbcDensityScheme else '')
          + (f'_ddt-{args.densityDiffusionTerm}' if args.densityDiffusionTerm else '')
          + ('_pforceGate' if args.pressureForceRenormalized else ''))

    if args.replot:
        series = loadSeries(args.out, tag)
        nx = args.nx or int(series.get('nx', 0))
        noField, tEnd = makeFigure(tag, nx, series, args.smoothSigma, args.tLimit,
                                   args.out, experiment, band)
        print(f'replotted {args.out}/{tag}_sensor_pressure.pdf  '
              f'(noPressureField={noField}, t_end={tEnd:.6g} s)')
        return 0

    bootstrap(precision='float32')
    from warpSPH.cases import importAll
    importAll()
    from warpSPH.runner import getCase, run

    case = replace(getCase('sloshingTank'))
    spec = buildSpec(case, args)

    if args.noFlagIsolated:
        _prevCfgIso = case.configureScheme
        def _cfgIso(ctx, _p=_prevCfgIso):
            _p(ctx); ctx.schemeConfig.surfaceDetectionConfig.flagIsolated = False
        case.configureScheme = _cfgIso
    if args.mdbcDensityScheme:
        # Same override pattern as scripts/probe_deltaSPHMarrone.py --
        # BOUNDARY_DENSITY_PLAN.md §5-6.
        _prevCfg = case.configureScheme
        def _cfgMdbc(ctx, _t=args.mdbcDensityScheme, _p=_prevCfg):
            _p(ctx); ctx.schemeConfig.mdbcDensityScheme = _t
        case.configureScheme = _cfgMdbc
    if args.densityDiffusionTerm:
        from warpSPH.enumTypes import DensityDiffusionScheme
        _prevCfg2 = case.configureScheme
        def _cfgDdt(ctx, _t=DensityDiffusionScheme[args.densityDiffusionTerm], _p=_prevCfg2):
            _p(ctx); ctx.schemeConfig.diffusionParams.densityDiffusionTerm = _t
        case.configureScheme = _cfgDdt
    if args.pressureForceRenormalized:
        _prevCfg3 = case.configureScheme
        def _cfgPforce(ctx, _p=_prevCfg3):
            _p(ctx); ctx.schemeConfig.pressureForceRenormalized = True
        case.configureScheme = _cfgPforce

    print(f'== sloshingTank / {args.scheme} ==  nx={spec.nx}  tLimit={spec.tLimit}  '
          f'scheme={spec.scheme}'
          + (f'  mdbcRho={args.mdbcDensityScheme}' if args.mdbcDensityScheme else '')
          + (f'  ddt={args.densityDiffusionTerm}' if args.densityDiffusionTerm else '')
          + ('  pforceGate=True' if args.pressureForceRenormalized else ''))
    t0 = time.perf_counter()
    result = run(case, spec)
    wall = time.perf_counter() - t0

    series = dict(
        t=result.series('t'),
        sensorPressure=result.series('sensorPressure'),
        sensorPressureProbe=result.series('sensorPressureProbe'),
        sensorPressureCD=result.series('sensorPressureCD'),
        sensorPressureDF=result.series('sensorPressureDF'),
        rollAngleDeg=result.series('rollAngleDeg'),
        minDensity=result.series('minDensity'),
        maxDensity=result.series('maxDensity'),
        sensorRho=result.series('sensorRho'),
        maxVelocity=result.series('maxVelocity'),
        kineticEnergy=result.series('kineticEnergy'),
        nx=spec.nx, diverged=result.diverged, nSteps=result.nSteps, wallTime=wall,
    )
    np.savez(os.path.join(args.out, f'{tag}_series.npz'), **series)

    if result.videoPath and os.path.exists(result.videoPath):
        import shutil
        vdir = os.path.dirname(result.videoPath)
        for src, ext in ((result.videoPath, 'mp4'),
                         (os.path.join(vdir, 'out.gif'), 'gif')):
            if os.path.exists(src):
                dst = os.path.join(args.out, f'{tag}_field.{ext}')
                shutil.copy(src, dst)
                print(f'   video -> {dst}')

    noField, tEnd = makeFigure(tag, spec.nx, series, args.smoothSigma,
                               spec.tLimit, args.out, experiment, band)

    t, p = series['t'], series['sensorPressure']
    m = (t >= 2.0) & np.isfinite(p)
    msPerStep = 1000 * wall / result.nSteps if result.nSteps else 0.0
    print(f'\n-- done in {wall:.1f}s  ({result.nSteps} steps, {msPerStep:.2f} ms/step, diverged={result.diverged}) --')
    print(f'   ran to t = {tEnd:.6g} s')
    if noField:
        print('   peak |p_sim| from t=2 s  : no nonzero Sensor 1 pressure field')
    elif m.any():
        print(f'   peak |p_sim| from t=2 s  : {np.max(np.abs(p[m])):.1f} Pa')
    else:
        print('   peak |p_sim| from t=2 s  : no finite pressure samples')
    if band is not None:
        print(f'   measured impact-peak band: {band[0]:.0f} .. {band[1]:.0f} Pa')
    minRho, maxRho = series['minDensity'], series['maxDensity']
    if np.isfinite(minRho).any() and np.isfinite(maxRho).any():
        print(f'   density range over run   : [{np.nanmin(minRho):.3f}, {np.nanmax(maxRho):.3f}]')
    print(f'   wrote {args.out}/{tag}_sensor_pressure.pdf and _series.npz')
    return 1 if result.diverged else 0


if __name__ == '__main__':
    raise SystemExit(main())
