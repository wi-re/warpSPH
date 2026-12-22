"""Check saved oblique magnetosonic metrics against the SPMHD plan gates."""
import argparse
import json
import math
from pathlib import Path

from validate_execution import validateExecution


ERRORS = ('density', 'pressure', 'velocity', 'field')
FOURIER = ('density', 'pressure', 'longitudinalVelocity', 'transverseField')
MODEL_SETTINGS = ('case', 'mu', 'gamma', 'plasmaBeta', 'densityAmplitude', 'wavevector', 'field',
                  'tensileCorrection', 'cleaningSigma', 'referenceField', 'referencePressure')
DRIFT_LIMIT = 1e-6
PARITY_LIMIT = 1e-7


def load(path):
    row = json.loads((path / 'metrics.json').read_text())
    if row.get('volumeDensity') is not None:
        raise ValueError('This control requires ordinary summation density')
    if (row['case'] not in ('slow', 'fast') or row['dtype'] != 'torch.float64'
            or row['dim'] != 2 or row['plasmaBeta'] != 1 / 8 or row['cleaningSigma'] is not None
            or row.get('alphaViscosity', 0.) != 0. or row.get('alphaResistivity', 0.) != 0.
            or row.get('alphaConductivity', 0.) != 0.
            or row['periods'] != 1 or row['steps'] <= 0
            or not math.isclose(row['time'], row['period'])):
        raise ValueError(f'{path} must contain a completed FP64 ideal oblique control over one period')
    # Archived CPU runs predate execution and reference-stress metadata.
    row.setdefault('device', 'cpu')
    row.setdefault('referenceField', [0., 0., 0.])
    row.setdefault('referencePressure', 0.)
    field, pressure = row['referenceField'], row['referencePressure']
    if (not isinstance(field, list) or len(field) != 3 or not all(math.isfinite(v) for v in field)
            or not math.isfinite(pressure) or pressure < 0):
        raise ValueError(f'{path} has invalid reference-stress metadata')
    if (pressure != 0 or any(field)) and ('shiftedEnergyDrift' not in row or row['tensileCorrection'] != 0):
        raise ValueError(f'{path} requires a shifted-energy budget and xi=0 for the reference stress')
    validateExecution(path, row)
    return row


def check(message, passed):
    print(f'{"PASS" if passed else "FAIL"}  {message}')
    return passed


def report(label, row):
    wave = row['wave']
    print(f'{label} {row["case"]} nx={row["nx"]}, xi={row["tensileCorrection"]:g}, '
          f'{row["device"]}, {row["steps"]} steps, {row["seconds"]:.3f} s, {row["msPerStep"]:.3f} ms/step')
    if graph := row.get('cudaGraph'):
        print(f'  CUDA warmup {graph["warmupSteps"]}, captured {graph["captures"]}, '
              f'replays {graph["replays"]}, accepted {graph["acceptedReplays"]}, '
              f'fallback {graph["fallbackSteps"]}')
        if graph["fallbackSteps"]:
            print(f'  CUDA fallback reasons {graph.get("fallbackReasons", {})}')
    if row['referencePressure'] or any(row['referenceField']):
        print(f'  reference pressure {row["referencePressure"]:g}, field {row["referenceField"]}')
    print(f'  relative RMS {wave["relativeRMS"]}')
    print(f'  phase lag {wave["phaseLag"]}')
    print(f'  amplitude ratio {wave["amplitudeRatio"]}')
    print(f'  non-fundamental RMS {wave["nonFundamentalRMS"]}')
    for key in ('differenceRMS', 'symmetricRMS'):
        print(f'  {key} {row["initial"][key]:.5g} -> {row["final"][key]:.5g}')
    print(f'  relative drift in energy {row["energyDrift"]:.4g}, entropy {row["entropyDrift"]:.4g}, '
          f'scaled momentum {row["scaledMomentumDrift"]:.4g}')
    if 'shiftedEnergyDrift' in row:
        print(f'  relative shifted energy drift {row["shiftedEnergyDrift"]:.4g}')


def waveGates(row):
    wave = row['wave']
    return [
        check('absolute endpoint phase lag below 0.20 rad',
              all(abs(wave['phaseLag'][key]) < 0.20 for key in FOURIER)),
        check('endpoint amplitudes within 15%',
              all(abs(wave['amplitudeRatio'][key] - 1) < 0.15 for key in FOURIER)),
        check('endpoint normalized perturbation RMS errors below 0.25',
              all(0 <= wave['relativeRMS'][key] < 0.25 for key in ERRORS)),
    ]


def budgetGates(label, row):
    gates = [
        check(f'{label} positive pressure, density and thermal energy throughout',
              all(math.isfinite(row['minima'][key]) and row['minima'][key] > 0
                  for key in ('minPressure', 'minDensity', 'minU'))),
        check(f'{label} absolute relative physical energy and entropy drift at most {DRIFT_LIMIT:g}',
              abs(row['energyDrift']) <= DRIFT_LIMIT and abs(row['entropyDrift']) <= DRIFT_LIMIT),
        check(f'{label} momentum drift below 1% of initial RMS wave momentum scale',
              0 <= row['scaledMomentumDrift'] < 0.01),
    ]
    if 'shiftedEnergyDrift' in row:
        gates.append(check(f'{label} absolute relative shifted energy drift at most {DRIFT_LIMIT:g}',
                           abs(row['shiftedEnergyDrift']) <= DRIFT_LIMIT))
    return gates


def cpuParity(cpu, gpu):
    if (cpu['device'] != 'cpu' or not gpu['device'].startswith('cuda')
            or any(cpu[key] != gpu[key] for key in MODEL_SETTINGS + ('nx', 'dtMax', 'steps'))
            or not math.isclose(cpu['period'], gpu['period'], rel_tol=1e-12)):
        raise ValueError('Expected matched CPU and CUDA models, resolution, period and timestep policy')
    passes = []
    for name, keys in (('relativeRMS', ERRORS), ('phaseLag', FOURIER)):
        changes = {key: gpu['wave'][name][key] - cpu['wave'][name][key] for key in keys}
        print(f'  CUDA minus CPU endpoint {name} {changes}')
        passes.append(check(f'absolute CPU/CUDA endpoint {name} differences at most {PARITY_LIMIT:g}',
                            all(abs(value) <= PARITY_LIMIT for value in changes.values())))
    return all(passes)


def validate(coarse, fine=None, half_dt=None, compare_cpu=None):
    coarse = load(coarse)
    if fine is None:
        if compare_cpu is None or half_dt is not None:
            raise ValueError('Provide a fine run for refinement, or a CPU match for one CUDA run')
        cpu = load(compare_cpu)
        report('CPU', cpu)
        report('CUDA', coarse)
        parity = cpuParity(cpu, coarse)
        return all(budgetGates('CPU', cpu) + budgetGates('CUDA', coarse) + [parity])

    fine = load(fine)
    settings = MODEL_SETTINGS + ('device',)
    if coarse['nx'] >= fine['nx'] or any(coarse[key] != fine[key] for key in settings + ('dtMax',)):
        raise ValueError('Expected a matched model and device resolution pair at the same timestep cap')
    report('Coarse', coarse)
    report('Fine', fine)
    passes = budgetGates('Coarse', coarse) + budgetGates('Fine', fine) + waveGates(fine)
    passes.append(check('all endpoint RMS errors decrease on refinement',
                        all(fine['wave']['relativeRMS'][key] < coarse['wave']['relativeRMS'][key]
                            for key in ERRORS)))
    if half_dt is not None:
        half = load(half_dt)
        if any(half[key] != fine[key] for key in settings + ('nx',)):
            raise ValueError('Expected the same fine model and device with half the initial timestep')
        report('Half timestep', half)
        passes.append(check('fine initial timestep halved',
                            math.isclose(half['firstDt'] / fine['firstDt'], 0.5, rel_tol=1e-3)))
        passes += budgetGates('Half timestep', half) + waveGates(half)
        for label, keys in (('relativeRMS', ERRORS), ('phaseLag', FOURIER)):
            full, reduced = fine['wave'][label], half['wave'][label]
            delta = {key: reduced[key] - full[key] for key in keys}
            print(f'  half-timestep change in {label} {delta}')
    if compare_cpu is not None:
        cpu = load(compare_cpu)
        match = coarse if cpu['nx'] == coarse['nx'] else fine
        report('CPU', cpu)
        passes += budgetGates('CPU', cpu) + [cpuParity(cpu, match)]
    return all(passes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path, nargs='?')
    parser.add_argument('--half-dt', type=Path, help='Optional matching fine run with half the initial timestep')
    parser.add_argument('--compare-cpu', type=Path, help='Archived CPU run matching a CUDA resolution')
    raise SystemExit(0 if validate(**vars(parser.parse_args())) else 1)
