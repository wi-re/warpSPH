"""Screen saved Brio–Wu runs against the experimental SPMHD plan gates."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


END = 0.1
MAE_LIMITS = dict(rho=0.08, vx=0.16, vy=0.25, p=0.10, Bx=0.05, By=0.20)
MODEL = ('dtype', 'gamma', 'mu', 'cleaningSigma', 'tensileCorrection',
         'alphaViscosity', 'alphaResistivity', 'alphaConductivity', 'resistivitySignal', 'kernel')
REFERENCE = ('referencePath', 'referencePointCount')


def load(directory):
    metrics = directory / 'metrics.json'
    row = json.loads(metrics.read_text())
    if row.get('volumeDensity') is not None:
        raise ValueError('This control requires ordinary summation density')
    if (row['case'] != 'brio-wu' or row['gamma'] != 2. or row['mu'] != 1.
            or not math.isclose(row['time'], END, rel_tol=0., abs_tol=1e-12)
            or not isinstance(row['steps'], int) or row['steps'] <= 0
            or not isinstance(row['nx'], int) or row['nx'] <= 0):
        raise ValueError(f'{metrics} must describe a completed Brio–Wu run at t={END}')
    if (not isinstance(row['referencePath'], str) or not row['referencePath'].strip()
            or not isinstance(row['referencePointCount'], int) or row['referencePointCount'] < 32):
        raise ValueError(f'{metrics} must identify a named comparison reference and grid size')
    # Older archives predate explicit kernel, support and dissipation metadata.
    row.setdefault('kernel', 'cubic')
    row.setdefault('alphaConductivity', 0.)
    row.setdefault('resistivitySignal', 'fast')
    row.setdefault('supportDx', 4.)
    if not math.isfinite(row['supportDx']) or not 0 < row['supportDx'] < row['nx'] / 2:
        raise ValueError(f'{metrics} contains an invalid support radius in dx')
    if row['kernel'] not in ('cubic', 'wendland2'):
        raise ValueError(f'{metrics} contains an unknown kernel')
    if row['resistivitySignal'] not in ('fast', 'transverse'):
        raise ValueError(f'{metrics} contains an unknown resistivity signal')
    return row


def profileMaxima(directory):
    with np.load(directory / 'profile.npz', allow_pickle=False) as profile:
        x = profile['x']
        fields = (profile['vx'], profile['vy'], profile['Bx'])
        if (x.ndim != 1 or not all(a.shape == x.shape and np.isfinite(a).all() for a in (x, *fields))
                or not math.isclose(profile['time'].item(), END, rel_tol=0., abs_tol=1e-12)):
            raise ValueError(f'{directory}/profile.npz must contain finite 1D fields at t={END}')
        central = np.abs(x) <= 0.5
        if not central.any():
            raise ValueError(f'{directory}/profile.npz has no points in the comparison window')
        vx, vy, bx = (a[central] for a in fields)
        return float(np.abs(vx).max()), float(np.abs(vy).max()), float(np.abs(bx - 0.75).max())


def check(label, passed):
    print(f'  {"PASS" if passed else "FAIL"}  {label}')
    return passed


def maes(row):
    return {key: row['referenceErrors'][key]['mae'] for key in MAE_LIMITS}


def runGates(label, directory, row):
    vx, vy, bxError = profileMaxima(directory)
    quiet = row['quietPlateauErrors']
    quietGate = all(quiet[side] is not None and
                    all(0 <= quiet[side][key] < 0.10 for key in MAE_LIMITS)
                    for side in ('left', 'right'))
    minima = row['minima']
    gap = row['minGapOverDx']
    initial, final = row['initial'], row['final']
    energy = final['total'] / initial['total'] - 1
    entropy = final['entropyProxy'] / initial['entropyProxy'] - 1
    momentum = math.dist(initial['momentum'], final['momentum'])
    first, low, high, cap = (row[key] for key in ('firstDt', 'minDt', 'maxDt', 'dtMax'))
    seconds = row['seconds']
    timing = math.isfinite(seconds) and seconds > 0
    timestep = 0 < low <= first <= high <= END and (cap is None or math.isfinite(cap) and high <= cap)
    errors = maes(row)

    supportTime = row['time'] * row['nx'] / row['supportDx']
    print(f'{label} kernel={row["kernel"]}, nx={row["nx"]}, R/dx={row["supportDx"]:.9g}, t/R={supportTime:.5f}, '
          f'{row["steps"]} steps, {seconds:.3f} s, {1000 * seconds / row["steps"]:.3f} ms/step')
    if minimum := row.get('minimumGap'):
        print(f'  minimum signed gap {gap:+.6g} dx at t={minimum["time"]:.6g} (step {minimum["step"]})')
    for side, pair in row.get('firstLightPairs', {}).items():
        atEnd, minimum = pair['endpoint'], pair['minimumGap']
        print(f'  {side} first light pair {pair["pairUIDs"]}: endpoint {atEnd["gapOverDx"]:+.6g} dx, '
              f'dvx={atEnd["relativeVx"]:+.6g}; minimum {minimum["gapOverDx"]:+.6g} dx at t={minimum["time"]:.6g}')
    print(f'  MAE {errors}')
    print(f'  entropy proxy change {entropy:+.6g}, momentum change {momentum:.6g}, '
          f'initial timestep {first:.6g}, observed range [{low:.6g}, {high:.6g}]')
    return [
        check(f'positive density, thermal energy and pressure throughout {minima}',
              all(math.isfinite(minima[key]) and minima[key] > 0 for key in ('rho', 'u', 'p'))),
        check('both quiet plateau errors below 0.10 for every field', quietGate),
        check(f'resolved longitudinal and transverse motion (maxima {vx:.6g}, {vy:.6g})', min(vx, vy) > 0.1),
        check(f'maximum normal field error {bxError:.6g} below 0.15', bxError < 0.15),
        check(f'absolute relative energy change {abs(energy):.6g} below 0.02', abs(energy) < 0.02),
        check(f'positive signed particle gap ({gap:+.6g} dx)', math.isfinite(gap) and gap > 0),
        check('reference MAE within all six limits', all(0 <= errors[key] < cap for key, cap in MAE_LIMITS.items())),
        check('finite entropy and momentum diagnostics', math.isfinite(entropy) and math.isfinite(momentum)),
        check('valid timestep range and timing', timestep and timing),
    ]


def matched(first, second):
    return all(first[key] == second[key] for key in MODEL + REFERENCE)


def compareMAE(label, first, second):
    before, after = maes(first), maes(second)
    change = {key: after[key] - before[key] for key in MAE_LIMITS}
    print(f'  {label} MAE changes {change}')
    return change


def validate(coarse, fine, half_dt=None, sqrt_support=False):
    baseline, refined = load(coarse), load(fine)
    if baseline['nx'] >= refined['nx'] or not matched(baseline, refined):
        raise ValueError('Expected increasing nx with matching model settings, reference name and grid size')
    if sqrt_support:
        if refined['nx'] != 2 * baseline['nx'] or any(
                not math.isclose(row['supportDx'], 4 * math.sqrt(row['nx'] / 256), rel_tol=1e-7)
                for row in (baseline, refined)):
            raise ValueError('Expected successive doublings with R/dx = 4 sqrt(nx/256)')
    elif not math.isclose(baseline['supportDx'], refined['supportDx'], rel_tol=1e-7):
        raise ValueError('Expected matched support in dx; use --sqrt-support for the prescribed support sequence')
    reduced = None if half_dt is None else load(half_dt)
    if reduced is not None and (reduced['nx'] != baseline['nx'] or not matched(baseline, reduced)
                                or not math.isclose(reduced['supportDx'], baseline['supportDx'], rel_tol=1e-7)):
        raise ValueError('Expected the half-timestep run to match the coarse resolution, model, support and reference')

    print(f'Reference {baseline["referencePath"]} ({baseline["referencePointCount"]} points)')
    gates = runGates('Coarse', coarse, baseline) + runGates('Fine', fine, refined)
    change = compareMAE('Fine minus coarse', baseline, refined)
    gates.append(check('all MAE decrease on refinement except for the separately bounded Bx',
                       all(delta < 0 for key, delta in change.items() if key != 'Bx')))
    if reduced is not None:
        gates += runGates('Half timestep', half_dt, reduced)
        first = baseline['firstDt']
        gates.append(check('measured coarse initial timestep halved',
                           first > 0 and math.isclose(reduced['firstDt'] / first, 0.5, rel_tol=1e-3)))
        compareMAE('Half timestep minus coarse', baseline, reduced)
    return all(gates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    parser.add_argument('--half-dt', type=Path, help='Optional coarse run with half the initial timestep')
    parser.add_argument('--sqrt-support', action='store_true',
                        help='Require successive doublings with compact R/dx = 4 sqrt(nx/256)')
    try:
        return 0 if validate(**vars(parser.parse_args(argv))) else 1
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        print(f'FAIL  {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
