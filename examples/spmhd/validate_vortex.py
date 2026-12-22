"""Compare saved nonlinear vortex controls against the SPMHD plan gates."""
import argparse
import json
import math
from pathlib import Path

from validate_execution import validateExecution


MATCH_SETTINGS = ('referencePressure', 'volumeDensity', 'volumeExponent', 'kernel', 'device', 'verletScale')


def load(path):
    row = json.loads((path / 'metrics.json').read_text())
    required = dict(case='vortex', dtype='torch.float64', dim=2, mu=1., gamma=5 / 3,
                    vortexRadius=0.3, idealPeakSpeed=0.2, cleaningSigma=None, tensileCorrection=0.,
                    alphaViscosity=0., alphaResistivity=0., alphaConductivity=0.,
                    referenceField=[0., 0., 0.])
    if (any(row[key] != value for key, value in required.items()) or row['boost'] not in (0., 1.)
            or row['referencePressure'] not in (0., 1.) or not math.isclose(row['time'], 1.)
            or row['steps'] <= 0):
        raise ValueError(f'{path} must contain a completed FP64 ideal vortex at t=1')
    # Archived runs used cubic. CPU runs previously omitted device metadata.
    row.setdefault('kernel', 'cubic')
    row.setdefault('volumeDensity', None)
    row.setdefault('volumeExponent', 1. if row['volumeDensity'] is not None else 0.)
    row.setdefault('device', 'cuda' if row.get('cudaGraph') else 'cpu')
    if row['kernel'] not in ('cubic', 'wendland2'):
        raise ValueError(f'{path} contains an unknown vortex kernel')
    if not math.isfinite(row['verletScale']) or row['verletScale'] < 1.:
        raise ValueError(f'{path} contains an invalid Verlet scale')
    density, exponent = row['volumeDensity'], row['volumeExponent']
    if (density not in (None, 1.) or type(exponent) not in (int, float) or not 0. <= exponent <= 1.
            or (density is None) != (exponent == 0.) or (density is not None and row['referencePressure'])):
        raise ValueError(f'{path} contains invalid fixed-volume or reference-stress settings')
    validateExecution(path, row)
    return row


def sameSettings(first, second, keys=MATCH_SETTINGS):
    return (all(first[key] == second[key] for key in keys)
            and bool(first.get('cudaGraph')) == bool(second.get('cudaGraph')))


def check(message, passed):
    print(f'{"PASS" if passed else "FAIL"}  {message}')
    return passed


def report(label, row):
    metrics = row['vortex']
    print(f'{label} nx={row["nx"]}, boost={row["boost"]:g}, P0={row["referencePressure"]:g}, '
          f'χ={row["volumeExponent"]:g}, {row["kernel"]}, {row["device"]}, Verlet scale {row["verletScale"]:g}, '
          f'{row["steps"]} steps, {row["seconds"]:.3f} s, {row["msPerStep"]:.3f} ms/step')
    for key in ('velocityRMS', 'fieldRMS', 'densityRMS', 'totalPressureRMS', 'peakSwirlRatio',
                'normalizedDifferenceDivBRMS', 'normalizedSymmetricDivBRMS'):
        print(f'  {key} {metrics[key]:.6g}')
    drift = f'  relative energy drift {row["energyDrift"]:.6g}, entropy drift {row["entropyDrift"]:.6g}'
    if 'shiftedEnergyDrift' in row:
        drift += f', relative shifted energy drift {row["shiftedEnergyDrift"]:.6g}'
    print(f'{drift}, absolute momentum drift {row["momentumDrift"]:.6g}')
    if 'volumeChange' in row:
        print(f'  volume {row["initialVolume"]:.9g} → {row["finalVolume"]:.9g}, '
              f'change {row["volumeChange"]:+.6g}, max absolute change {row["maxVolumeChange"]:.6g}')
        print(f'  physical energy change {row["energyChange"]:+.6g}, '
              f'energy–volume pair change {row["energyVolumePairChange"]:+.6g}, '
              f'absolute mean field drift {row["meanFieldDrift"]:.6g}')
    else:
        volumes = volumeHistory(row)
        if len(volumes) >= 2 and all(v is not None for v in volumes):
            peak = max(abs(v - volumes[0]) for v in volumes)
            print(f'  volume change {volumes[-1] - volumes[0]:+.6g}, max absolute change {peak:.6g}')
        else:
            print('  volume drift unavailable in archived metrics')


def volumeHistory(row):
    return [sample.get('volumeSum') for sample in row.get('history', ())]


def validSpectrum(sample):
    total, smooth, high, fraction, residual = (
        sample.get(key, math.nan) for key in ('labelVelocityErrorRMS', 'labelSmoothErrorRMS',
                                             'labelHighErrorRMS', 'labelHighErrorFraction',
                                             'labelParsevalResidual'))
    return (all(math.isfinite(v) and v >= 0 for v in (total, smooth, high, fraction, residual))
            and residual < 1e-12 and fraction <= 1.
            and math.isclose(total, math.hypot(smooth, high), rel_tol=1e-10, abs_tol=1e-15)
            and math.isclose(fraction, (high / total)**2 if total else 0., abs_tol=1e-12))


def gates(label, row, *, profile=True):
    metrics = row['vortex']
    passed = [
        check(f'{label} positive pressure, density and thermal energy throughout',
              all(math.isfinite(row['minima'][key]) and row['minima'][key] > 0
                  for key in ('minDensity', 'minPressure', 'minU'))),
        check(f'{label} relative energy and entropy drifts below 1e-5',
              abs(row['energyDrift']) < 1e-5 and abs(row['entropyDrift']) < 1e-5
              and (not row['referencePressure'] or abs(row['shiftedEnergyDrift']) < 1e-5)),
        check(f'{label} absolute momentum drift below 1e-6', 0 <= row['momentumDrift'] < 1e-6),
    ]
    if 'labelHighMinWavenumber' in row or 'labelHighErrorFraction' in metrics:
        history = row.get('history', ())
        passed.append(check(f'{label} consistent label spectrum and Parseval residual below 1e-12',
                            row.get('labelHighMinWavenumber') == row['nx'] / 4 and len(history) >= 2
                            and validSpectrum(metrics) and all(map(validSpectrum, history))))
    if row['volumeExponent'] == 1.:
        volumes = volumeHistory(row)
        conserved = (len(volumes) >= 2 and all(v is not None and math.isfinite(v) and v > 0 for v in volumes)
                     and all(abs(v - volumes[0]) < 1e-10 for v in volumes))
        passed.append(check(f'{label} sampled volume changes below 1e-10', conserved))
    if profile:
        passed.extend([
            check(f'{label} normalized velocity and field RMS below 0.10',
                  all(0 <= metrics[key] < 0.10 for key in ('velocityRMS', 'fieldRMS'))),
            check(f'{label} density and total pressure RMS below 0.01',
                  all(0 <= metrics[key] < 0.01 for key in ('densityRMS', 'totalPressureRMS'))),
            check(f'{label} peak swirl within 10%', abs(metrics['peakSwirlRatio'] - 1) < 0.10),
        ])
    return passed


def bufferGates(coarse, buffered):
    settings = ('nx', 'boost', 'dtMax', *(key for key in MATCH_SETTINGS if key != 'verletScale'))
    if not sameSettings(coarse, buffered, settings) or buffered['verletScale'] <= coarse['verletScale']:
        raise ValueError('The buffered run must match the coarse vortex with a larger Verlet scale')
    report('Wider Verlet buffer', buffered)
    keys = ('velocityRMS', 'fieldRMS', 'densityRMS', 'gasPressureRMS', 'totalPressureRMS')
    delta = {key: buffered['vortex'][key] - coarse['vortex'][key] for key in keys}
    print(f'  RMS changes at fixed resolution {delta}')
    passed = [
        check('same accepted step count across Verlet buffers', buffered['steps'] == coarse['steps']),
        check('absolute profile RMS changes below 1e-6', all(abs(change) < 1e-6 for change in delta.values())),
    ]
    for label, row in (('Coarse', coarse), ('Wider buffer', buffered)):
        if graph := row.get('cudaGraph'):
            rebuilds = graph.get('fallbackReasons', {}).get('Verlet rebuild', 0)
            print(f'  {label} accepted replays {graph["acceptedReplays"]}, Verlet rebuilds {rebuilds}')
    return passed


def profileImproves(coarse, fine):
    return all(fine['vortex'][key] < coarse['vortex'][key] for key in ('velocityRMS', 'fieldRMS'))


def validate(coarse, fine, half_dt=None, rest=None, buffer=None, refined=None):
    coarse, fine = load(coarse), load(fine)
    if ((coarse['nx'], fine['nx']) != (64, 128) or coarse['boost'] != 1 or fine['boost'] != 1
            or not sameSettings(coarse, fine, MATCH_SETTINGS + ('dtMax',))):
        raise ValueError('Expected matched boosted vortex runs at nx=64 and nx=128 with the same '
                         'kernel, device, Verlet scale, timestep cap and model choices')
    report('Coarse', coarse)
    report('Fine', fine)
    passed = gates('Coarse', coarse, profile=False) + gates('Fine', fine)
    passed.append(check('velocity and field RMS decrease on refinement', profileImproves(coarse, fine)))
    if refined is not None:
        row = load(refined)
        if (row['nx'] != 256 or row['boost'] != fine['boost']
                or not sameSettings(fine, row, MATCH_SETTINGS + ('dtMax',))):
            raise ValueError('The refined run must be a boosted 256² vortex with the same kernel, device, '
                             'Verlet scale, timestep cap and model choices as the 128² run')
        report('Refined', row)
        passed += gates('Refined', row)
        passed.append(check('velocity and field RMS decrease from 128² to 256²', profileImproves(fine, row)))
    for label, directory, boost in (('Half timestep', half_dt, 1.), ('Rest frame', rest, 0.)):
        if directory is None:
            continue
        row = load(directory)
        if row['nx'] != 128 or row['boost'] != boost or not sameSettings(row, fine):
            raise ValueError(f'{label} must match the fine vortex at boost={boost:g}')
        report(label, row)
        passed += gates(label, row)
        ratio = row['firstDt'] / fine['firstDt']
        print(f'  first timestep / boosted fine first timestep {ratio:.6g}')
        if boost == 1.:
            passed.append(check('fine initial timestep halved', math.isclose(ratio, 0.5, rel_tol=1e-3)))
        delta = {key: row['vortex'][key] - fine['vortex'][key] for key in
                 ('velocityRMS', 'fieldRMS', 'densityRMS', 'totalPressureRMS', 'peakSwirlRatio')}
        print(f'  change from boosted fine run {delta}')
    if buffer is not None:
        passed += bufferGates(coarse, load(buffer))
    return all(passed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    parser.add_argument('--half-dt', type=Path)
    parser.add_argument('--rest', type=Path)
    parser.add_argument('--buffer', type=Path, help='Optional coarse run with a wider Verlet buffer')
    parser.add_argument('--refined', type=Path, help='Optional matched 256² vortex refinement')
    raise SystemExit(0 if validate(**vars(parser.parse_args())) else 1)
