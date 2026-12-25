"""Compare two independent mshk1 trajectories, their rates and public outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_reference import CASE, CASES, STATE, TRACE, inputs, readDump


FIELDS = ('rho', 'p', 'vx', 'vy', 'By', 'u')
GRID = -.45 + .9 * (np.arange(4096) + .5) / 4096
TIMES = np.arange(11) * .01
CLOCK = ('time', 'dt', 'dtCourant', 'dtForce', 'dtAV')


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def checkTrace(trace, dumps, n=804):
    """Require a zero-time bootstrap, independent step history and ordered particles."""
    time = trace['time']
    steps = dumps['step']
    count = len(time)
    if (count < 3 or time.shape != (count,) or time[0] != 0 or time[1] != 0
            or np.any(np.diff(time[1:]) <= 0) or steps.dtype.kind not in 'iu'
            or steps.shape != (11,) or steps[0] != 0 or steps[-1] != count - 1
            or not np.array_equal(time[steps], TIMES) or not np.array_equal(dumps['time'], TIMES)):
        raise ValueError('Expected bootstrap and eleven outputs from 0 to 0.1')
    for key in (*TRACE, *CLOCK):
        field = trace[key]
        expected = (count,) if key in CLOCK else (count, n)
        if field.shape != expected or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError(f'Invalid FP64 trace for {key}')
        if key in STATE and not np.array_equal(field[steps], dumps[key]):
            raise ValueError(f'Output and internal state disagree for {key}')
    if not np.array_equal(time[:-1] + trace['dt'][:-1], time[1:]):
        raise ValueError('Reported next timestep disagrees with the clock')
    if not np.allclose(dumps['rho'] * dumps['u'], dumps['p'], atol=1.e-13, rtol=0):
        raise ValueError('Pressure inconsistent with gamma=2')
    if (np.min(np.diff(trace['x'], axis=1)) <= 0 or np.max(trace['x'][:, 0]) >= GRID[0]
            or np.min(trace['x'][:, -1]) <= GRID[-1] or np.any(trace['m'] != trace['m'][0])
            or any(trace[k].min() <= 0 for k in ('m', 'rho', 'u', 'h'))):
        raise ValueError('Invalid ordering, mass, domain coverage or positivity')


def budget(trace):
    """Use accepted states, including the corrected field and thermal energy."""
    m = trace['m']
    rho, u = trace['rho'], trace['u']
    thermal = (m * u).sum(axis=1)
    magnetic = (.5 * m * (trace['Bx']**2 + trace['By']**2) / rho).sum(axis=1)
    kinetic = (.5 * m * (trace['vx']**2 + trace['vy']**2)).sum(axis=1)
    energy = kinetic + thermal + magnetic
    entropy = (m * np.log(u / rho)).sum(axis=1)
    impulse = [(m[-1] * trace[k][-1]).sum() - (m[0] * trace[k][0]).sum() for k in ('vx', 'vy')]
    return dict(mass=float(m[0].sum()), energyInitial=float(energy[0]), energyFinal=float(energy[-1]),
                energyChange=float(energy[-1] / energy[0] - 1),
                peakEnergyChange=float(np.abs(energy / energy[0] - 1).max()),
                thermalChange=float(thermal[-1] - thermal[0]), magneticChange=float(magnetic[-1] - magnetic[0]),
                entropyChange=float(entropy[-1] - entropy[0]), impulse=list(map(float, impulse)),
                maxBxError=float(np.abs(trace['Bx'] - .75).max()), maxAlpha=float(trace['alpha'].max()),
                minGap=float(np.diff(trace['x'], axis=1).min()), minP=float((rho * u).min()),
                minRho=float(rho.min()), minU=float(u.min()))


def errors(a, b):
    delta = np.abs(a - b)
    maximum = float(delta.max())
    return dict(mae=float(delta.mean()), peak=maximum,
                scaledPeak=maximum / max(1., float(np.abs(b).max())))


def spatial(candidate, reference):
    """Interpolated absolute errors on one fixed interior grid without fitting a shift."""
    details = {}
    for k in FIELDS:
        a = np.interp(GRID, candidate['x'], candidate[k])
        b = np.interp(GRID, reference['x'], reference[k])
        entry = errors(a, b)
        span = float(np.ptp(reference[k]))
        # Uniform fields at startup use an absolute scale of one.
        scale = span if span > 1.e-12 else 1.
        details[k] = dict(mae=entry['mae'], peak=entry['peak'], span=span,
                          meanFraction=entry['mae']/scale, peakFraction=entry['peak']/scale)
    return details


def frame(series, index):
    return {k: series[k][index] for k in ('x', *FIELDS)}


def compare(reference, candidate, athena=None):
    release, diagnostic = reference / 'release', reference / 'diagnostic'
    branch = json.loads((candidate / 'case.json').read_text())
    case = branch['case']
    psep, courant = CASES[case]
    n = int((.5 + 6*psep)/psep) + int((.5 + 6*psep)/(8*psep))
    if (branch['psep'], branch['courant']) != (psep, courant):
        raise ValueError('Mismatch between case and recorded parameters')
    for root in (release, diagnostic):
        original = (root / CASE / 'mshk1.in').read_text()
        if ((root / 'mshk1.in').read_text() != inputs(original, case)
                or (root / 'mshk1.shk').read_bytes() != (root / CASE / 'mshk1.shk').read_bytes()):
            raise ValueError('Reference inputs do not match the selected control')
    a, b = load(candidate / 'trace.npz'), load(diagnostic / 'trace.npz')
    outputs, public = load(candidate / 'dumps.npz'), load(release / 'dumps.npz')
    for i in range(11):
        name = f'mshk1_{i:05d}.dat'
        raw = readDump(release / name)
        if ((release / name).read_bytes() != (diagnostic / name).read_bytes()
                or raw['time'] != TIMES[i] or raw['n'] != n
                or any(not np.array_equal(raw[k][:n], public[k][i]) for k in ('x', *FIELDS, 'Bx'))):
            raise ValueError(f'Mismatched reference capture {name}')
    checkTrace(a, outputs, n)
    checkTrace(b, public, n)
    gates = {}
    startup = {}
    for i in (0, 1, 2, 3, 10):
        row = {k: errors(a[k][i], b[k][i]) for k in (*TRACE, *CLOCK)}
        startup[str(i)] = row
        if i <= 2:
            gates[f'step {i} state and rates'] = max(v['scaledPeak'] for v in row.values()) < 1.e-7
    sameSteps = np.array_equal(outputs['step'], public['step'])
    gates['identical output step numbers'] = sameSteps
    trajectory = {}
    if sameSteps:
        for k in (*CLOCK, *TRACE):
            delta = np.abs(a[k] - b[k])
            worst = np.unravel_index(delta.argmax(), delta.shape)
            trajectory[k] = dict(errors(a[k], b[k]), worstIndex=list(map(int, worst)))
    gates['trajectory state and rates'] = sameSteps and max(trajectory[k]['scaledPeak'] for k in TRACE) < 1.e-7
    gates['trajectory clocks'] = sameSteps and max(trajectory[k]['peak'] for k in CLOCK) < 1.e-10
    profiles = []
    for i, t in enumerate(TIMES):
        profiles.append(dict(time=float(t), spatial=spatial(frame(outputs, i), frame(public, i)),
                             particles={k: errors(outputs[k][i], public[k][i]) for k in ('x', *FIELDS, 'Bx', 'h', 'alpha')}))
    for k, row in profiles[-1]['spatial'].items():
        gates[k + ' spatial mean'] = row['meanFraction'] < .01
        gates[k + ' spatial peak'] = row['peakFraction'] < .05
    balances = dict(warpSPH=budget(a), ndspmhd=budget(b))
    gates['normal field'] = balances['warpSPH']['maxBxError'] < 1.e-9
    report = dict(case=case, n=n, gates=gates, steps=dict(warpSPH=outputs['step'].tolist(), ndspmhd=public['step'].tolist()),
                  startup=startup, trajectory=trajectory, profiles=profiles, budgets=balances,
                  timing={key: json.loads((root / 'timing.json').read_text())
                          for key, root in (('warpSPH', candidate), ('ndspmhd', release), ('diagnostic', diagnostic))})
    if athena is not None:
        grid = load(athena)
        if (abs(float(grid['time']) - .1) > 1.e-8 or grid['gamma'] != 2 or grid['mu'] != 1
                or np.any(np.diff(grid['x']) <= 0) or grid['x'][0] > GRID[0] or grid['x'][-1] < GRID[-1]):
            raise ValueError('Wrong independent Brio–Wu reference')
        grid['u'] = grid['p'] / grid['rho']
        report['athena'] = dict(cells=len(grid['x']), warpSPH=spatial(frame(outputs, -1), grid),
                                ndspmhd=spatial(frame(public, -1), grid))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--athena', type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate, args.athena)
    (args.candidate / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for label, passed in result['gates'].items():
        print('PASS' if passed else 'FAIL', label)
    for name, row in result['profiles'][-1]['spatial'].items():
        print(f"{name:4s}   MAE / range {row['meanFraction']:.5g}    peak / range {row['peakFraction']:.5g}")
    raise SystemExit(0 if all(result['gates'].values()) else 1)
