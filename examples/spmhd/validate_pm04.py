"""Score Price & Monaghan I Fig. 2 separately against the dots and the solid line."""
import argparse
import json
from pathlib import Path

import numpy as np

from pm04_figure import FIELDS, PAPER


END = .1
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
        if data['paper'].item() != PAPER or data['time'].item() != END:
            raise ValueError('Expected Paper I Figure 2 at t=0.1')
        figure = dict(data)
    checkProfile(figure, 804)
    for key in FIELDS:
        x, y = figure['line_' + key]
        if (x.ndim != 1 or not np.isfinite([x, y]).all() or np.any(np.diff(x) < 0)
                or x[0] > GRID[0] or x[-1] <= GRID[-1] or np.ptp(figure[key]) <= 0):
            raise ValueError(f'Invalid Figure 2 panel {key}')
    return figure


def errors(delta):
    absolute = np.abs(delta)
    return dict(mae=float(absolute.mean()), maximum=float(absolute.max()))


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
    return dict(dots=dots, solid=solid, particles=particles)


def validate(directory, figure):
    row = json.loads((directory / 'metrics.json').read_text())
    if (row['case'] != 'pm04-figure2' or row['paper'] != PAPER or row['time'] != END
            or row['steps'] <= 0 or row['dtype'] != 'torch.float64'
            or row['nominal'] != 804 or row['count'] != 804 or row['courant'] != .8):
        raise ValueError('Expected the completed 804-particle, Courant 0.8 FP64 baseline')
    with np.load(directory / 'profile.npz', allow_pickle=False) as profile:
        if profile['time'].item() != END:
            raise ValueError('Wrong profile time')
        checkProfile(profile, 804)
        if (profile['Bx'].shape != (804,) or not np.max(np.abs(profile['Bx'] - .75)) < 1e-10
                or not np.allclose(profile['p'], profile['rho'] * profile['u'], rtol=1e-12, atol=0)):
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
    checks['impulse budget'] = bool(np.max(np.abs(row['impulseResidual'])) < 1e-10)
    return result, checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('figure', type=Path)
    args = parser.parse_args()
    result, checks = validate(args.directory, loadFigure(args.figure))
    print(json.dumps(result, indent=2, allow_nan=False))
    for label, passed in checks.items():
        print('PASS' if passed else 'FAIL', label)
    raise SystemExit(0 if all(checks.values()) else 1)
