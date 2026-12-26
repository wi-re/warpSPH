"""Compare two independent NDSPMHD trajectories, their rates and public outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from nd21_reference import BRIO, CASES, RYU, SHOCKS, SHOCK_RESISTIVITY, STATE, columns, evolvesRatio, inputs, readDump


FIELDS = BRIO.fields
GRID = -.45 + .9 * (np.arange(4096) + .5) / 4096
WIDE_GRID = -.49 + .98 * (np.arange(4096) + .5) / 4096
TIMES = BRIO.times
CLOCK = ('time', 'dt', 'dtCourant', 'dtForce', 'dtAV')


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def historyFields(case):
    native = [k+'OverRho' for k in ('Bx', 'By', 'Bz')] if evolvesRatio(case) else []
    return columns(SHOCKS[case]) + native


def checkTrace(trace, dumps, n=804, case='mshk1'):
    """Require a zero-time bootstrap, independent step history and ordered particles."""
    shock = SHOCKS[case]
    time = trace['time']
    steps = dumps['step']
    count = len(time)
    if (count < 3 or time.shape != (count,) or time[0] != 0 or time[1] != 0
            or np.any(np.diff(time[1:]) <= 0) or steps.dtype.kind not in 'iu'
            or steps.shape != shock.times.shape or steps[0] != 0 or steps[-1] != count - 1
            or not np.array_equal(time[steps], shock.times) or not np.array_equal(dumps['time'], shock.times)):
        raise ValueError('Expected bootstrap and complete release output schedule')
    for key in (*historyFields(case), *CLOCK):
        field = trace[key]
        expected = (count,) if key in CLOCK else (count, n)
        if field.shape != expected or field.dtype != np.float64 or not np.isfinite(field).all():
            raise ValueError(f'Invalid FP64 trace for {key}')
        if key in (*STATE, 'vz', 'Bz', 'alphaB') and not np.array_equal(field[steps], dumps[key]):
            raise ValueError(f'Output and internal state disagree for {key}')
    if not np.array_equal(time[:-1] + trace['dt'][:-1], time[1:]):
        raise ValueError('Reported next timestep disagrees with the clock')
    if evolvesRatio(case):
        for k in ('Bx', 'By', 'Bz'):
            if not np.array_equal(trace[k + 'OverRho'] * trace['rho'], trace[k]):
                raise ValueError('Inconsistent native magnetic field')
    if not np.allclose((shock.gamma - 1.) * dumps['rho'] * dumps['u'], dumps['p'], atol=1.e-13, rtol=1.e-15):
        raise ValueError('Pressure inconsistent with ideal gas')
    if (np.min(np.diff(trace['x'], axis=1)) <= 0 or np.max(trace['x'][:, 0]) >= GRID[0]
            or np.min(trace['x'][:, -1]) <= GRID[-1] or np.any(trace['m'] != trace['m'][0])
            or any(trace[k].min() <= 0 for k in ('m', 'rho', 'u', 'h'))):
        raise ValueError('Invalid ordering, mass, domain coverage or positivity')


def budget(trace, shock=BRIO):
    """Use accepted states, including the corrected field and thermal energy."""
    m = trace['m']
    rho, u = trace['rho'], trace['u']
    thermal = (m * u).sum(axis=1)
    magnetic = (.5 * m * (trace['Bx']**2 + trace['By']**2 + trace.get('Bz', 0.)**2) / rho).sum(axis=1)
    kinetic = (.5 * m * (trace['vx']**2 + trace['vy']**2 + trace.get('vz', 0.)**2)).sum(axis=1)
    energy = kinetic + thermal + magnetic
    pressure = (shock.gamma - 1.) * rho * u
    entropy = (m * np.log(pressure / rho**shock.gamma)).sum(axis=1)
    names = ['vx', 'vy', 'vz'] if 'vz' in trace else ['vx', 'vy']
    impulse = [(m[-1] * trace[k][-1]).sum() - (m[0] * trace[k][0]).sum() for k in names]
    # Ideal traction and work on a material interval. Use the nominal
    # upstream states, independent of numerical density and boundary errors.
    if shock == BRIO:
        p, by, bz = (1., .1), (1., -1.), (0., 0.)
        v = np.zeros((2, 3))
    elif shock == RYU:
        p, by, bz = (.95, 1.), (1.015541, 1.128379), (.5641896, .5641896)
        v = np.array([[1.2, .01, .5], [0., 0., 0.]])
    else:
        p, by, bz = (20., 1.), (1.410474, 1.410474), (0., 0.)
        v = np.array([[10., 0., 0.], [-10., 0., 0.]])
    bx = shock.bx
    stress = np.array([[pk + .5*(y*y+z*z-bx*bx), -bx*y, -bx*z] for pk, y, z in zip(p, by, bz)])
    expected = shock.end * (stress[0]-stress[1])[:len(names)]
    work = shock.end * (stress[0] @ v[0] - stress[1] @ v[1])
    return dict(mass=float(m[0].sum()), energyInitial=float(energy[0]), energyFinal=float(energy[-1]),
                energyChange=float(energy[-1] / energy[0] - 1),
                peakEnergyChange=float(np.abs(energy / energy[0] - 1).max()),
                thermalChange=float(thermal[-1] - thermal[0]), magneticChange=float(magnetic[-1] - magnetic[0]),
                entropyChange=float(entropy[-1] - entropy[0]), impulse=list(map(float, impulse)),
                idealWork=float(work), energyResidual=float((energy[-1] - energy[0] - work)/energy[0]),
                idealImpulse=expected.tolist(), impulseResidual=(impulse-expected).tolist(),
                maxBxError=float(np.abs(trace['Bx'] - shock.bx).max()), maxAlpha=float(trace['alpha'].max()),
                minGap=float(np.diff(trace['x'], axis=1).min()), minP=float(pressure.min()),
                minRho=float(rho.min()), minU=float(u.min()))


def errors(a, b):
    delta = np.abs(a - b)
    maximum = float(delta.max())
    return dict(mae=float(delta.mean()), peak=maximum,
                scaledPeak=maximum / max(1., float(np.abs(b).max())))


def spatial(candidate, reference, fields=FIELDS, grid=GRID):
    """Interpolated absolute errors on one fixed interior grid without fitting a shift."""
    details = {}
    for k in fields:
        a = np.interp(grid, candidate['x'], candidate[k])
        b = np.interp(grid, reference['x'], reference[k])
        entry = errors(a, b)
        span = float(np.ptp(reference[k]))
        # Uniform fields at startup use an absolute scale of one.
        scale = span if span > 1.e-12 else 1.
        details[k] = dict(mae=entry['mae'], peak=entry['peak'], span=span,
                          meanFraction=entry['mae']/scale, peakFraction=entry['peak']/scale)
    return details


def frame(series, index, fields=FIELDS):
    return {k: series[k][index] for k in ('x', *fields)}


def compare(reference, candidate, athena=None):
    release, diagnostic = reference / 'release', reference / 'diagnostic'
    branch = json.loads((candidate / 'case.json').read_text())
    case = branch['case']
    if case in SHOCK_RESISTIVITY:
        from decks import configuration, settings
        if branch != json.loads(json.dumps(settings(case, configuration(case)))):
            raise ValueError('Candidate does not match the resistivity control')
    psep, courant = CASES[case]
    shock = SHOCKS[case]
    fields = shock.fields
    if shock == BRIO:
        n = int((.5 + 6*psep)/psep) + int((.5 + 6*psep)/(8*psep))
    elif shock == RYU:
        n = int((.5 + 1.2*shock.end + 6*psep)/psep) + int((.5 + 6*psep)/(1.08*psep))
    else:
        n = int(2*(.5 + 10*shock.end + 6*psep)/psep)
    if (branch['psep'], branch['courant']) != (psep, courant):
        raise ValueError('Mismatch between case and recorded parameters')
    deck = shock.name + '.in'
    jump = shock.name + '.shk'
    for root in (release, diagnostic):
        original = (root / shock.path / deck).read_text()
        if ((root / deck).read_text() != inputs(original, case)
                or (root / jump).read_bytes() != (root / shock.path / jump).read_bytes()):
            raise ValueError('Reference inputs do not match the selected control')
    a, b = load(candidate / 'trace.npz'), load(diagnostic / 'trace.npz')
    outputs, public = load(candidate / 'dumps.npz'), load(release / 'dumps.npz')
    checked = (*STATE, *fields, 'kind')
    if case in SHOCK_RESISTIVITY:
        checked += ('alphaB',)
    for i in range(len(shock.times)):
        name = f'{shock.name}_{i:05d}.dat'
        raw = readDump(release / name, shock)
        if ((release / name).read_bytes() != (diagnostic / name).read_bytes()
                or raw['time'] != shock.times[i] or raw['n'] != n
                or any(not np.array_equal(raw[k][:n], public[k][i]) for k in checked)):
            raise ValueError(f'Mismatched reference capture {name}')
    checkTrace(a, outputs, n, case)
    checkTrace(b, public, n, case)
    if shock != BRIO and not np.array_equal(outputs['kind'], public['kind']):
        raise ValueError('Fixed boundary identities differ')
    gates = {}
    startup = {}
    for i in (0, 1, 2, 3, 10):
        row = {k: errors(a[k][i], b[k][i]) for k in (*historyFields(case), *CLOCK)}
        startup[str(i)] = row
        if i <= 2:
            gates[f'step {i} state and rates'] = max(v['scaledPeak'] for v in row.values()) < 1.e-7
    sameSteps = np.array_equal(outputs['step'], public['step'])
    gates['identical output step numbers'] = sameSteps
    trajectory = {}
    if sameSteps:
        for k in (*CLOCK, *historyFields(case)):
            delta = np.abs(a[k] - b[k])
            worst = np.unravel_index(delta.argmax(), delta.shape)
            trajectory[k] = dict(errors(a[k], b[k]), worstIndex=list(map(int, worst)))
    gates['trajectory state and rates'] = sameSteps and max(trajectory[k]['scaledPeak'] for k in historyFields(case)) < 1.e-7
    gates['trajectory clocks'] = sameSteps and max(trajectory[k]['peak'] for k in CLOCK) < 1.e-10
    profiles = []
    for i, t in enumerate(shock.times):
        profiles.append(dict(time=float(t), spatial=spatial(frame(outputs, i, fields), frame(public, i, fields), fields),
                             particles={k: errors(outputs[k][i], public[k][i]) for k in ('x', *fields, 'Bx', 'h', 'alpha')}))
    for k, row in profiles[-1]['spatial'].items():
        gates[k + ' spatial mean'] = row['meanFraction'] < .01
        gates[k + ' spatial peak'] = row['peakFraction'] < .05
    balances = dict(warpSPH=budget(a, shock), ndspmhd=budget(b, shock))
    if not evolvesRatio(case):
        gates['normal field'] = balances['warpSPH']['maxBxError'] < 1.e-9
    report = dict(case=case, n=n, gates=gates, steps=dict(warpSPH=outputs['step'].tolist(), ndspmhd=public['step'].tolist()),
                  startup=startup, trajectory=trajectory, profiles=profiles, budgets=balances,
                  timing={key: json.loads((root / 'timing.json').read_text())
                          for key, root in (('warpSPH', candidate), ('ndspmhd', release), ('diagnostic', diagnostic))})
    endpoint = frame(outputs, -1, fields)
    native = frame(public, -1, fields)
    if shock == RYU:
        report['wide'] = spatial(endpoint, native, fields, WIDE_GRID)
        for k, row in report['wide'].items():
            gates[k + ' full wave fan'] = row['meanFraction'] < .01 and row['peakFraction'] < .05
    if athena is not None:
        grid = load(athena)
        domain = WIDE_GRID if shock == RYU else GRID
        if (abs(float(grid['time']) - shock.end) > 1.e-8 or grid['gamma'] != shock.gamma or grid['mu'] != 1
                or np.any(np.diff(grid['x']) <= 0) or grid['x'][0] > domain[0] or grid['x'][-1] < domain[-1]
                or (shock != BRIO and (grid['case'] != shock.name or len(grid['x']) != 4096))
                or not all(np.isfinite(grid[k]).all() for k in ('x', 'rho', 'p', 'vx', 'vy', 'Bx', 'By'))
                or not np.allclose(grid['Bx'], shock.bx, rtol=0., atol=1.e-10)):
            raise ValueError('Wrong independent MHD reference')
        grid['u'] = grid['p'] / ((shock.gamma-1.) * grid['rho'])
        report['athena'] = dict(cells=len(grid['x']), warpSPH=spatial(endpoint, grid, fields),
                                ndspmhd=spatial(native, grid, fields))
        if shock == RYU:
            report['athena']['wide'] = spatial(endpoint, grid, fields, WIDE_GRID)
        elif shock != BRIO:
            delta = np.interp(GRID, endpoint['x'], endpoint['By']) - np.interp(GRID, grid['x'], grid['By'])
            windows = [(-.2, -.08), (.08, .2), (-.30, -.18), (.18, .30)]
            report['athena']['ByWindows'] = [
                dict(bounds=[lo, hi], bias=float(delta[(GRID >= lo) & (GRID <= hi)].mean()))
                for lo, hi in windows]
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
