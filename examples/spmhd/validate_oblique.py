"""Check saved oblique magnetosonic metrics against the SPMHD plan gates."""
import argparse
import json
import math
from pathlib import Path


ERRORS = ('density', 'pressure', 'velocity', 'field')
FOURIER = ('density', 'pressure', 'longitudinalVelocity', 'transverseField')


def load(path):
    row = json.loads((path / 'metrics.json').read_text())
    if (row['case'] not in ('slow', 'fast') or row['dtype'] != 'torch.float64'
            or row['dim'] != 2 or row['plasmaBeta'] != 1 / 8 or row['cleaningSigma'] is not None
            or row.get('alphaViscosity', 0.) != 0. or row.get('alphaResistivity', 0.) != 0.
            or row['periods'] != 1 or row['steps'] <= 0
            or not math.isclose(row['time'], row['period'])):
        raise ValueError(f'{path} must contain a completed FP64 ideal oblique control over one period')
    return row


def check(message, passed):
    print(f'{"PASS" if passed else "FAIL"}  {message}')
    return passed


def report(label, row):
    wave = row['wave']
    print(f'{label} {row["case"]} nx={row["nx"]}, xi={row["tensileCorrection"]:g}, '
          f'{row["steps"]} steps, {row["seconds"]:.3f} s, {row["msPerStep"]:.3f} ms/step')
    print(f'  relative RMS {wave["relativeRMS"]}')
    print(f'  phase lag {wave["phaseLag"]}')
    print(f'  amplitude ratio {wave["amplitudeRatio"]}')
    print(f'  non-fundamental RMS {wave["nonFundamentalRMS"]}')
    for key in ('differenceRMS', 'symmetricRMS'):
        print(f'  {key} {row["initial"][key]:.5g} -> {row["final"][key]:.5g}')
    print(f'  relative drift in energy {row["energyDrift"]:.4g}, entropy {row["entropyDrift"]:.4g}, '
          f'scaled momentum {row["scaledMomentumDrift"]:.4g}')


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
    return [
        check(f'{label} positive pressure, density and thermal energy throughout',
              all(math.isfinite(row['minima'][key]) and row['minima'][key] > 0
                  for key in ('minPressure', 'minDensity', 'minU'))),
        check(f'{label} absolute relative energy and entropy drift below 1e-6',
              abs(row['energyDrift']) < 1e-6 and abs(row['entropyDrift']) < 1e-6),
        check(f'{label} momentum drift below 1% of initial RMS wave momentum scale',
              0 <= row['scaledMomentumDrift'] < 0.01),
    ]


def validate(coarse, fine, half_dt=None):
    coarse, fine = load(coarse), load(fine)
    settings = ('case', 'mu', 'gamma', 'plasmaBeta', 'densityAmplitude', 'wavevector', 'field',
                'tensileCorrection', 'cleaningSigma')
    if coarse['nx'] >= fine['nx'] or any(coarse[key] != fine[key] for key in settings + ('dtMax',)):
        raise ValueError('Expected a matched resolution pair at the same timestep cap')
    report('Coarse', coarse)
    report('Fine', fine)
    passes = budgetGates('Coarse', coarse) + budgetGates('Fine', fine) + waveGates(fine)
    passes.append(check('all endpoint RMS errors decrease on refinement',
                        all(fine['wave']['relativeRMS'][key] < coarse['wave']['relativeRMS'][key]
                            for key in ERRORS)))
    if half_dt is not None:
        half = load(half_dt)
        if any(half[key] != fine[key] for key in settings + ('nx',)):
            raise ValueError('Expected the same fine case with half the initial timestep')
        report('Half timestep', half)
        passes.append(check('fine initial timestep halved',
                            math.isclose(half['firstDt'] / fine['firstDt'], 0.5, rel_tol=1e-3)))
        passes += budgetGates('Half timestep', half) + waveGates(half)
        for label, keys in (('relativeRMS', ERRORS), ('phaseLag', FOURIER)):
            full, reduced = fine['wave'][label], half['wave'][label]
            delta = {key: reduced[key] - full[key] for key in keys}
            print(f'  half-timestep change in {label} {delta}')
    return all(passes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    parser.add_argument('--half-dt', type=Path, help='Optional matching fine run with half the initial timestep')
    raise SystemExit(0 if validate(**vars(parser.parse_args())) else 1)
