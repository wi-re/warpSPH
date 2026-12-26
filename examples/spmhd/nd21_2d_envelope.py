"""Score the nominal 128² Orszag–Tang run against a fixed Fortran ensemble."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from nd21_2d_reference import CLOCKS, GAMMA, HISTORY, VORTEX, deckMetadata, perturbationSigns
from nd21_2d_scores import FIELDS, coarseMap
from validate_nd21_2d import STATE as REPLAY_STATE


SEEDS = tuple(range(1, 9))
GRID = 8
WINDOW = (.5, 1.)
TOLERANCE = 1.e-7
CLOCK_TOLERANCE = 1.e-10
RESTORED_STEPS = 910
PARTICLES = 128**2
POSITION = 'positionRMS'
PHYSICAL = (*FIELDS, POSITION)
OBSERVED = ('x', 'y', 'm', 'h', 'u', 'vz', 'Bz', 'alpha', 'alphaB', 'psi', 'gradh', *FIELDS)
MAP = ('x', 'y', 'm', *FIELDS)
REPLAY_RATES = tuple(k for k in HISTORY if k not in REPLAY_STATE)


@dataclass(frozen=True)
class Run:
    time: np.ndarray
    step: np.ndarray
    initial: dict
    mass: np.ndarray
    positions: np.ndarray
    velocity: np.ndarray
    maps: np.ndarray


def prepare(data, times=VORTEX.times):
    """Validate a public archive and retain only arrays needed for scoring."""
    time, step = data['time'], data['step']
    if time.dtype != np.float64 or not np.array_equal(time, times):
        raise ValueError('Public outputs do not match the fixed schedule')
    if step.shape != time.shape or step.dtype.kind not in 'iu' or step[0] != 0 or np.any(np.diff(step) <= 0):
        raise ValueError('Invalid public output indices')
    shape = data['x'].shape
    if len(shape) != 2 or shape[0] != len(time) or shape[1] == 0:
        raise ValueError('Expected one particle array per output')
    if any(key not in data for key in (*OBSERVED, 'kind')):
        raise ValueError('Incomplete public particle fields')
    initial = {}
    maps = {}
    for k in data:
        if k in ('time', 'step'):
            continue
        a = data[k]
        if k == 'kind':
            if a.shape != shape or a.dtype.kind not in 'iu' or np.any(a != 0):
                raise ValueError('Expected physical fluid particles only')
            continue
        expected = time.shape if k in CLOCKS else shape
        if a.shape != expected or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f'Invalid finite FP64 outputs for {k}')
        if k in ('m', 'rho', 'h', 'u', 'p') and np.any(a <= 0.):
            raise ValueError(f'Nonpositive {k}')
        if k in ('x', 'y') and np.any(np.abs(a) > .5 + 1.e-13):
            raise ValueError(f'Position outside periodic domain along {k}')
        if k in OBSERVED:
            initial[k] = a[0].copy()
        if k in MAP or k == 'u':
            maps[k] = a
    if not np.all(maps['m'] == initial['m']):
        raise ValueError('Mass changed by particle label')
    if not np.allclose((GAMMA-1.) * maps['rho'] * maps.pop('u'), maps['p'], atol=1.e-14, rtol=1.e-14):
        raise ValueError('Pressure disagrees with the ideal gas EOS')
    coarse = []
    for i in range(len(time)):
        frame = coarseMap({k: maps[k][i] for k in MAP}, GRID)
        coarse.append(np.stack([frame[k] for k in FIELDS]))
    return Run(time, step, initial, initial['m'], np.stack([maps[k] for k in ('x', 'y')], axis=-1),
               np.stack([maps[k] for k in ('vx', 'vy')], axis=-1), np.stack(coarse))


def loadRun(path):
    with np.load(path, allow_pickle=False) as data:
        return prepare(data)


def verifyPerturbation(original, run, directions):
    """Verify exactly one representable step in each prescribed in-plane velocity."""
    if directions.shape != (original.mass.size, 2) or not np.isin(directions, (-1, 1)).all():
        raise ValueError('Invalid perturbation directions')
    for k in OBSERVED:
        expected = original.initial[k]
        if k in ('vx', 'vy'):
            expected = np.nextafter(expected, np.where(directions[:, ('vx', 'vy').index(k)] > 0, np.inf, -np.inf))
        if not np.array_equal(expected, run.initial[k]):
            raise ValueError(f'Unexpected perturbation of initial {k}')


def periodicDifference(a, b):
    """Unit-box minimum image, preserving small differences near zero."""
    delta = a - b
    return delta - np.rint(delta)


def growth(times, series):
    """Endpoint secant log growth of a measured difference, in inverse time."""
    windows = ((0., .5), (.5, 1.), (0., 1.))
    result = []
    for a, b in windows:
        i, = np.flatnonzero(times == a)
        j, = np.flatnonzero(times == b)
        start, end = float(series[i]), float(series[j])
        rate = (np.log(end)-np.log(start))/(b-a) if start > 0. and end > 0. else None
        result.append(dict(startTime=a, endTime=b, start=start, end=end,
                           logRate=None if rate is None else float(rate)))
    return result


def score(original, run):
    if not np.array_equal(run.time, original.time) or run.positions.shape != original.positions.shape:
        raise ValueError('Cannot pair these trajectories on the scheduled outputs and labels')
    scales = np.sqrt(np.mean(original.maps[0]**2, axis=(1, 2)))
    if not np.isfinite(scales).all() or np.any(scales <= 0.):
        raise ValueError('Invalid initial coarse-field normalization')
    fields = np.mean(abs(run.maps-original.maps), axis=(2, 3)) / scales
    weights = original.mass / original.mass.sum()
    def rms(delta):
        return np.sqrt(np.sum(delta**2, axis=2) @ weights)
    position = rms(periodicDifference(run.positions, original.positions))
    velocity = rms(run.velocity - original.velocity)
    diagnostics = dict(velocityLabelRMS=velocity, coarseFieldRMS=np.sqrt(np.mean(fields**2, axis=1)),
                       positionRMS=position)

    series = dict(zip(FIELDS, fields.T, strict=True), **{POSITION: position})
    time = original.time
    a, b = WINDOW
    window = (time >= a) & (time <= b)
    aggregates = {k: dict(timeMean=float(np.trapezoid(values[window], time[window])/(b-a)),
                          frameMax=float(values[window].max())) for k, values in series.items()}
    return dict(finalStep=int(run.step[-1]), aggregate=aggregates, series={k: v.tolist() for k, v in series.items()},
                velocityLabelRMS=velocity.tolist(),
                finiteTimeGrowth={k: growth(time, values) for k, values in diagnostics.items()})


def limits(scores):
    """Predeclared coordinate-wise maxima over the eight random seeds."""
    return {key: {stat: max(row['aggregate'][key][stat] for row in scores)
                  for stat in ('timeMean', 'frameMax')} for key in PHYSICAL}


def assess(row, calibration, bound):
    metrics = {}
    for key in PHYSICAL:
        metrics[key] = {}
        for stat, limit in bound[key].items():
            value = row['aggregate'][key][stat]
            values = [r['aggregate'][key][stat] for r in calibration]
            metrics[key][stat] = dict(value=value, limit=limit, passed=value <= limit,
                                      calibrationAtOrBelow=sum(v <= value for v in values))
    return dict(passed=all(m['passed'] for stats in metrics.values() for m in stats.values()), metrics=metrics)


def strictStartup(report):
    """Read the unchanged strict startup calculation, including bootstrap rates."""
    if report['case'] != VORTEX.name or report['cleanSigma'] is not None:
        raise ValueError('Strict report must be for the uncleaned nominal deck')
    startup = report['startup']
    if set(startup) != set(HISTORY):
        raise ValueError('Strict report lacks startup state or rate checks')
    values = [row['scaled'] for row in startup.values()]
    passed = bool(np.isfinite(values).all() and min(values) >= 0 and max(values) < TOLERANCE)
    return passed and report['gates']['startup'] is True


def publicStartup(original, candidate):
    """Independently bind the startup gate to the physical snapshot being scored."""
    scaled = {}
    for key in REPLAY_STATE:
        a, b = candidate.initial[key], original.initial[key]
        delta = periodicDifference(a, b) if key in ('x', 'y') else a-b
        scaled[key] = float(np.max(abs(delta)) / max(1., np.max(abs(b))))
    return scaled


def restoredSteps(report, reference, config, original):
    """Check all saved transitions, their clocks and the existing numerical limits."""
    n = int(original.step[-1])
    if (report['case'] != VORTEX.name or Path(report['reference']).resolve() != reference.resolve()
            or report['config'] != config or report['particles'] != len(original.mass)
            or report['referenceSteps'] != n or report['steps'] != n or report['graphLaunches'] != n
            or report['completed'] is not True or report['failure'] is not None
            or len(report['replays']) != n+1):
        return False
    times, dt = [], []
    for i, row in enumerate(report['replays']):
        if row['step'] != i or row['sourceStep'] != (i-1 if i else None):
            return False
        if i and (row['sourceTime'] != times[-1] or row['inputDt'] != dt[-1]):
            return False
        for group, keys, metric, tolerance in (
            ('state', REPLAY_STATE, 'scaled', TOLERANCE),
            ('rates', REPLAY_RATES, 'scaled', TOLERANCE),
            ('clocks', CLOCKS, 'peak', CLOCK_TOLERANCE),
        ):
            fields = row[group]
            if set(fields) != set(keys) or not all(0. <= fields[k][metric] < tolerance for k in keys):
                return False
        if row['time'] != row['clocks']['time']['expected']:
            return False
        times.append(row['time'])
        dt.append(row['clocks']['dt']['expected'])
    times, dt = np.array(times), np.array(dt)
    return bool(np.isfinite(times).all() and np.isfinite(dt).all()
                and times[0] == times[1] == dt[0] == 0.
                and np.all(np.diff(times[1:]) > 0.)
                and np.array_equal(times[:-1] + dt[:-1], times[1:])
                and np.array_equal(times[original.step], original.time))


def evaluate(reference, candidate, ensemble, holdout, replay):
    """Evaluate saved histories and return the independent sensitivity verdict."""
    reference, candidate, ensemble, holdout, replay = map(Path, (reference, candidate, ensemble, holdout, replay))
    original = loadRun(reference/'release/dumps.npz')
    if original.step[-1] != RESTORED_STEPS or len(original.mass) != PARTICLES:
        raise ValueError('Expected all 910 transitions of the nominal 128² Fortran release')
    calibration = []
    for seed in SEEDS:
        root = ensemble/f'seed{seed}'
        metadata = json.loads((root/'case.json').read_text())
        if metadata != dict(deckMetadata(VORTEX), seed=seed, perturbVelocity=True, generator='PCG64'):
            raise ValueError(f'Unexpected deck or generator metadata for seed {seed}')
        run = loadRun(root/'dumps.npz')
        verifyPerturbation(original, run, perturbationSigns(seed, len(original.mass)))
        calibration.append(score(original, run))
    bound = limits(calibration)

    if json.loads((holdout/'case.json').read_text()) != dict(deckMetadata(VORTEX), perturbVelocity=True):
        raise ValueError('Unexpected deck metadata for the outward holdout')
    control = loadRun(holdout/'dumps.npz')
    directions = np.column_stack([np.where(np.signbit(original.initial[k]), -1, 1) for k in ('vx', 'vy')])
    verifyPerturbation(original, control, directions)
    held = score(original, control)
    held['assessment'] = assess(held, calibration, bound)

    test = loadRun(candidate/'dumps.npz')
    tested = score(original, test)
    tested['assessment'] = assess(tested, calibration, bound)
    settings = json.loads((candidate/'case.json').read_text())
    if settings['case'] != VORTEX.name or settings['deck'] != deckMetadata(VORTEX) or settings['cleanSigma'] is not None:
        raise ValueError('Candidate settings do not match the nominal release deck')
    strict = json.loads((candidate/'comparison.json').read_text())
    steps = json.loads(replay.read_text())
    startup = publicStartup(original, test)
    gates = dict(startup=strictStartup(strict) and max(startup.values()) < TOLERANCE,
                 schedule=True, finitePositive=True,
                 outputStepIndices=bool(np.array_equal(test.step, original.step)) and strict['gates']['sameSteps'] is True,
                 restoredSteps=restoredSteps(steps, reference, settings['config'], original),
                 perturbationProvenance=True, holdoutEnvelope=held['assessment']['passed'],
                 candidateEnvelope=tested['assessment']['passed'])
    leaveOneOut = {}
    for i, seed in enumerate(SEEDS):
        remaining = calibration[:i]+calibration[i+1:]
        leaveOneOut[seed] = assess(calibration[i], remaining, limits(remaining))['passed']
    scales = dict(zip(FIELDS, np.sqrt(np.mean(original.maps[0]**2, axis=(1, 2))).tolist(), strict=True))
    return dict(case=VORTEX.name, passed=all(gates.values()), gates=gates, startupSnapshotScaled=startup,
                strictTrajectory=dict(gates=strict['gates'], passed=all(strict['gates'].values())),
                settings=dict(grid=GRID, window=list(WINDOW), normalization=scales, time=original.time.tolist(),
                              calibrationSeeds=list(SEEDS), rule='inclusive component-wise calibration maxima',
                              interpretation='Empirical bound for eight seeds; no simultaneous coverage guarantee.',
                              growth='Endpoint log difference of pair separations per unit time; undefined at zero.'),
                sources=dict(reference=str(reference), candidate=str(candidate), ensemble=str(ensemble),
                             outwardHoldout=str(holdout), replay=str(replay)),
                limits=bound, calibration={seed: data for seed, data in zip(SEEDS, calibration, strict=True)},
                leaveOneOut=leaveOneOut, heldOut=held, candidate=tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'candidate', 'ensemble', 'holdout', 'replay', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate(args.reference, args.candidate, args.ensemble, args.holdout, args.replay)
    except (OSError, KeyError, TypeError, ValueError) as error:
        report = dict(case=VORTEX.name, passed=False, invalidInputs=str(error))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for gate, valid in report.get('gates', {}).items():
        print('PASS' if valid else 'FAIL', gate)
    print(f'Saved {args.output}' if 'invalidInputs' not in report else f'FAIL {report["invalidInputs"]}')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
