"""Measure shifting-induced area and volume drift in a rotating free-surface patch.

The square is the benchmark. A rigidly rotating circle provides an equilibrium
control. Hull area, radius and corner retention measure spreading separately
from the SPH volume.

Every mode uses the registered free-surface detector. The default sweep
compares no shifting, Sun 2019 surface-normal projection with and without
the continuity correction, and Michel 2022 PST. The explicit surfaceZeroed
and deltaU names retain their historical meanings of using the current case
default projection, with deltaU also enabling the continuity correction.

Example:
  python scripts/probe_squarePatchAreaConservation.py --nx 48 --shapes box circle
      --modes shiftOff surfaceNormal surfaceNormalDeltaU michel2022 --tLimit 0.5
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

_METRICS = ('sphVolume', 'hullArea', 'rmsRadius', 'surfaceFraction', 'cornerRetention')
_MODES = ('shiftOff', 'surfaceZeroed', 'surfaceNormal', 'deltaU', 'surfaceNormalDeltaU', 'michel2022')
_DEFAULT_MODES = ('shiftOff', 'surfaceNormal', 'surfaceNormalDeltaU', 'michel2022')


def _mode(value):
    if value in ('surfaceActive', 'surfaceActiveDeltaU'):
        raise argparse.ArgumentTypeError(
            f'{value} disables the required square-patch free-surface detector. '
            'Use shiftOff for a no-shifting control with detection active.')
    return value


def _parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nx', type=int, nargs='+', default=[48])
    parser.add_argument('--shapes', nargs='+', default=['box', 'circle'])
    parser.add_argument('--modes', nargs='+', type=_mode, choices=_MODES, default=_DEFAULT_MODES)
    parser.add_argument('--tLimit', type=float, default=0.5)
    parser.add_argument('--omega', type=float, default=4.0)
    parser.add_argument('--exportRoot', type=Path, default=Path('export'),
                        help='Parent directory for one new video and diagnostics folder per sweep.')
    return parser.parse_args(argv)


def _case_for_mode(case, mode):
    if mode not in _MODES:
        raise ValueError(f'Unsupported square-patch shift mode {mode!r}; free-surface detection is required.')
    from warpSPH.configurations.moduleConfigurations.shifting import ShiftingProjectionScheme, ShiftingScheme

    def configure(ctx):
        case.configureScheme(ctx)
        shift = ctx.schemeConfig.shiftProperties
        if mode == 'shiftOff':
            shift.active = False
        elif mode in ('surfaceNormal', 'surfaceNormalDeltaU'):
            shift.projectionScheme = ShiftingProjectionScheme.surfaceNormal
        elif mode == 'michel2022':
            shift.scheme = ShiftingScheme.michel2022
            shift.projectionScheme = ShiftingProjectionScheme.michel2022
        if mode in ('deltaU', 'surfaceNormalDeltaU'):
            shift.correctdrhodt = True

    return replace(case, configureScheme=configure)


def _rate(t, y):
    """Fit the drift in units of the initial value per unit time."""
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3 or y[ok][0] == 0:
        return float('nan')
    return float(np.polyfit(t[ok], y[ok], 1)[0] / abs(y[ok][0]))


def _change(values):
    finite = values[np.isfinite(values)]
    if not finite.size or finite[0] == 0:
        return f"{'--':>17}"
    pct = 100.0 * (finite[-1] - finite[0]) / abs(finite[0])
    return f'{finite[0]:7.4f}{pct:+8.3f}%'


def _last(values):
    return float(values[-1]) if values.size else float('nan')


def main(argv=None):
    args = _parse(argv)
    from warpSPHBootstrap import bootstrap
    bootstrap(precision='float32')

    from warpSPH.cases.freeSurface.rotatingSquarePatch import rotatingSquarePatchCase
    from warpSPH.runner import resolvedConfiguration, run

    args.exportRoot.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix='square-patch-area-', dir=args.exportRoot))
    header = (f"{'shape':>7} {'nx':>4} {'mode':>19} {'steps':>6} {'div':>4}  "
              f"{'dHull/dt':>9} {'dVol/dt':>9}  "
              + " ".join(f"{'Δ'+m+'%':>17}" for m in _METRICS)
              + f"  {'minRho':>8} {'maxRho':>8} {'wall(s)':>8} {'ms/step':>8}")
    print(header, '-' * len(header), sep='\n', flush=True)

    failed = False
    for index, (shape, nx, mode) in enumerate(product(args.shapes, args.nx, args.modes), start=1):
        recording = output / f'{index:02d}'
        recording.mkdir()
        print(f'Starting {shape} nx={nx} {mode} -> {recording}', flush=True)
        case = _case_for_mode(rotatingSquarePatchCase, mode)
        result = run(case, params={'shape': shape, 'omega': args.omega, 'freeSurface': True},
                     nx=nx, tLimit=args.tLimit, nSteps=None, store=False,
                     quiet=True, progress=True, plot=True, video=True,
                     plotBackend='vispy', exportRoot=str(recording), show=False,
                     velocityAlarmPlotInterval=1, stallProgress=1e-3)
        manifest = {'mode': mode, 'resolved': resolvedConfiguration(result.ctx)}
        (recording / 'resolved.json').write_text(json.dumps(manifest, indent=2) + '\n')
        times = result.series('t')
        cells = ' '.join(_change(result.series(metric)) for metric in _METRICS)
        ms_per_step = 1000 * result.wallTime / result.nSteps if result.nSteps else float('nan')
        print(f"{shape:>7} {nx:>4} {mode:>19} {result.nSteps:>6} "
              f"{('yes' if result.diverged else 'no'):>4}  "
              f"{_rate(times, result.series('hullArea')):>9.2e} "
              f"{_rate(times, result.series('sphVolume')):>9.2e}  {cells}"
              f"  {_last(result.series('minDensity')):8.5f} {_last(result.series('maxDensity')):8.5f}"
              f" {result.wallTime:8.2f} {ms_per_step:8.3f}", flush=True)
        if result.diverged or result.stopReason:
            failed = True
            print(f'{shape} nx={nx} {mode} stopped: {result.stopReason or "divergence"}',
                  file=sys.stderr, flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
