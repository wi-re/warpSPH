"""Score Price & Monaghan I Figures 2 and 3 separately against the dots and the solid line."""
import argparse
import json
from pathlib import Path

import numpy as np

from pm04_figure import FIELDS, PAPER


# Keep the validator independent of the live sampler and simulation runtime.
# Each row gives plotted particle count, endpoint, adiabatic index and normal field.
BENCHMARKS = {2: (804, .1, 2., .75), 3: (800, .15, 5. / 3., 1.)}
GRID = -.45 + .9 * (np.arange(4096) + .5) / 4096


def checkProfile(profile, count):
    for key in ('x', *FIELDS):
        values = profile[key]
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f'Expected {count} finite values for {key}')
    x = profile['x']
    if np.any(np.diff(x) <= 0) or x[0] > GRID[0] or x[-1] < GRID[-1]:
        raise ValueError('Need ordered particles spanning the comparison window')
    if min(profile[k].min() for k in ('rho', 'p', 'u')) <= 0:
        raise ValueError('Non-positive density, pressure or thermal energy')


def loadFigure(path):
    with np.load(path, allow_pickle=False) as data:
        # Original Figure 2 extractions predate the figure-number field.
        number = data['figure'].item() if 'figure' in data else 2
        if (number not in BENCHMARKS or data['paper'].item() != PAPER
                or data['time'].item() != BENCHMARKS[number][1]):
            raise ValueError('Expected Paper I Figure 2 or 3 at its published time')
        figure = dict(data, figure=number)
    checkProfile(figure, BENCHMARKS[number][0])
    for key in FIELDS:
        x, y = figure['line_' + key]
        if (x.ndim != 1 or not np.isfinite([x, y]).all() or np.any(np.diff(x) < 0)
                or x[0] > GRID[0] or x[-1] <= GRID[-1] or np.ptp(figure[key]) <= 0):
            raise ValueError(f'Invalid Figure {number} panel {key}')
    return figure


def errors(delta):
    absolute = np.abs(delta)
    return dict(mae=float(absolute.mean()), maximum=float(absolute.max()))


def fastShock(profile, figure):
    """Measure the Figure 3 front relative to the last Ryu–Jones By jump.

    Keep the intermediate plateau and upstream levels fixed across runs.
    A broadened or oscillatory front may have missing or multiple crossings.
    """
    referenceX, referenceBy = figure['line_By']
    jumps = np.flatnonzero((np.diff(referenceX) == 0) & (np.diff(referenceBy) < 0))
    if not len(jumps):
        raise ValueError('Missing switch-on front in the Figure 3 solid line')
    j = jumps[-1]
    high, low = referenceBy[j:j + 2]
    x, by = profile['x'], profile['By']
    # The slow shock ends near x=0.25. Exclude its jump from the front width.
    xWindow = (x[:-1] >= .29) & (x[1:] <= .45)
    crossings = {}
    for percent in (90, 50, 10):
        threshold = low + (high - low) * percent / 100
        indices = np.flatnonzero(xWindow & (by[:-1] >= threshold) & (by[1:] < threshold))
        crossing = None
        if len(indices) == 1:
            i = indices[0]
            crossing = float(x[i] + (x[i + 1] - x[i]) * (threshold - by[i]) / (by[i + 1] - by[i]))
        crossings[percent] = crossing
    width = None
    if None not in crossings.values() and crossings[90] < crossings[50] < crossings[10]:
        width = crossings[10] - crossings[90]
    plateau = by[(x >= .27) & (x <= .32)]
    return dict(width=width, midpoint=crossings[50], referenceX=float(referenceX[j]),
                ripple=float(plateau.std()) if len(plateau) > 1 else None,
                plateauSamples=len(plateau))


def compare(profile, figure):
    checkProfile(profile, len(profile['x']))
    dots, solid, particles = {}, {}, {}
    for key in FIELDS:
        predicted = np.interp(GRID, profile['x'], profile[key])
        target = np.interp(GRID, figure['x'], figure[key])
        span = float(np.ptp(figure[key]))
        delta = predicted - target
        dots[key] = dict(**errors(delta), span=span, maxAt=float(GRID[np.abs(delta).argmax()]))
        # Right-continuous interpolation through vertical shock segments.
        x, y = figure['line_' + key]
        right = np.searchsorted(x, GRID, side='right')
        left = right - 1
        reference = y[left] + (GRID - x[left]) * (y[right] - y[left]) / (x[right] - x[left])
        solid[key] = errors(predicted - reference)
    if len(profile['x']) == len(figure['x']):
        particles = {k: errors(profile[k] - figure[k]) for k in ('x', *FIELDS)}
    result = dict(dots=dots, solid=solid, particles=particles)
    if figure.get('figure', 2) == 3:
        result.update(fastShock=fastShock(profile, figure), publishedFastShock=fastShock(figure, figure))
    return result


def validate(directory, figure, *, diagnostic=False):
    aborted = directory / 'aborted_metrics.json'
    if aborted.exists():
        stop = json.loads(aborted.read_text())
        raise ValueError(f"Stopped before qualification at step {stop['steps']}, t={stop['time']:.9g}. "
                         f"{stop['reason']}")
    row = json.loads((directory / 'metrics.json').read_text())
    number = figure['figure']
    count, end, gamma, bx = BENCHMARKS[number]
    nominal = f'pm04-figure{number}'
    cases = (nominal, nominal + '-midpoint-placement', nominal + '-wide-start')
    switches = ('switch', 'floor-0.1', 'constant-0.5') if number == 3 else ('switch',)
    if (row['case'] not in cases or row['paper'] != PAPER or row['time'] != end
            or row['steps'] <= 0 or row['dtype'] != 'torch.float64' or row.get('gamma', 2.) != gamma
            or row.get('figure', 2) != number or row['courant'] not in (.2, .4, .8)
            or row.get('dissipation', 'switch') not in switches):
        raise ValueError(f'Expected a completed Figure {number} FP64 baseline or recognized control')
    if not diagnostic and (row['case'] != nominal or row['nominal'] != count or row['count'] != count
                           or row['courant'] != .8 or row.get('dissipation', 'switch') != 'switch'):
        raise ValueError(f'Expected the Figure {number}, Courant 0.8 baseline. Use --diagnostic for controls.')
    count = row['count']
    with np.load(directory / 'profile.npz', allow_pickle=False) as profile:
        if profile['time'].item() != end:
            raise ValueError('Wrong profile time')
        checkProfile(profile, count)
        if (profile['Bx'].shape != (count,) or not np.max(np.abs(profile['Bx'] - bx)) < 1e-10
                or not np.allclose(profile['p'], (gamma - 1) * profile['rho'] * profile['u'], rtol=1e-12, atol=0)):
            raise ValueError('Inconsistent normal field or equation of state')
        result = compare(profile, figure)
    checks = {}
    for key, entry in result['dots'].items():
        checks[key + ' mean'] = entry['mae'] < .02 * entry['span']
        checks[key + ' peak'] = entry['maximum'] < .25 * entry['span']
    checks['positive and ordered'] = all(np.isfinite(row['minima'][k]) and row['minima'][k] > 0
                                         for k in ('rho', 'h', 'u', 'p', 'gap'))
    checks['fixed ends and Bx'] = row['fixedError'] == 0 and 0 <= row['bxError'] < 1e-10
    checks['energy budget'] = abs(row['energyResidual']) < 1e-10
    residual = np.asarray(row['impulseResidual'])
    checks['impulse budget'] = residual.shape == (3,) and bool(np.max(np.abs(residual)) < 1e-10)
    return result, checks


def refinement(directories, figure):
    """Check a matched 1:2:4 sequence against the independent solid line.

    Each resolution represents a different number of markers. Only the
    nominal tube should be judged on its match to the particle dots.
    """
    count = BENCHMARKS[figure['figure']][0]
    reference = None
    series, checks = [], {}
    previousCount = 0
    for directory, nominal in zip(directories, (count // 2, count, 2 * count), strict=True):
        result, gates = validate(directory, figure, diagnostic=True)
        row = json.loads((directory / 'metrics.json').read_text())
        settings = (row['case'], row['courant'], row.get('dissipation', 'switch'))
        if reference is None:
            reference = settings
        if settings != reference or row['nominal'] != nominal or row['count'] <= previousCount:
            raise ValueError('Use matched coarse, nominal and fine runs with the same settings')
        previousCount = row['count']
        for label in ('positive and ordered', 'fixed ends and Bx', 'energy budget', 'impulse budget'):
            checks[f'{nominal} {label}'] = gates[label]
        series.append({key: result['solid'][key]['mae'] for key in FIELDS})
    for key in FIELDS:
        checks[key + ' solid-line MAE decreases'] = series[0][key] > series[1][key] > series[2][key]
    return series, checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('figure', type=Path)
    parser.add_argument('--diagnostic', action='store_true',
                        help='score an explicitly labelled control without qualifying it as the published setup')
    parser.add_argument('--refinement', nargs=2, type=Path, metavar=('COARSE', 'FINE'),
                        help='also require decreasing error against the solid line at half and double count')
    args = parser.parse_args()
    if args.diagnostic:
        print('DIAGNOSTIC ONLY — published setup qualification disabled')
    try:
        figure = loadFigure(args.figure)
        result, checks = validate(args.directory, figure, diagnostic=args.diagnostic)
        if args.refinement:
            coarse, fine = args.refinement
            series, convergence = refinement((coarse, args.directory, fine), figure)
            result['solidMAEByResolution'] = series
            checks.update(convergence)
    except ValueError as error:
        print('FAIL', error)
        raise SystemExit(1) from None
    print(json.dumps(result, indent=2, allow_nan=False))
    for label, passed in checks.items():
        print('PASS' if passed else 'FAIL', label)
    raise SystemExit(0 if all(checks.values()) else 1)
