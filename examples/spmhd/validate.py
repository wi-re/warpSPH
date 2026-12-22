"""Check a matched set of saved FP64 controls without repeating a simulation."""
import argparse
import json
import math
from pathlib import Path


def load(directory, case, nx, *, sigma=None, xi=0.):
    row = json.loads((directory / 'metrics.json').read_text())
    expected = dict(case=case, nx=nx, dtype='torch.float64', mu=1., gamma=5 / 3,
                    cleaningSigma=sigma, tensileCorrection=xi)
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f'{directory}: expected {key}={value}, received {row[key]}')
    # Older records predate the optional shock operators and imply zero.
    if any(row.get(key, 0.) != 0. for key in ('alphaViscosity', 'alphaResistivity', 'alphaConductivity')):
        raise ValueError(f'{directory}: smooth controls require disabled shock dissipation')
    if row.get('volumeDensity') is not None:
        raise ValueError('This control requires ordinary summation density')
    if row.get('referencePressure', 0.) or any(row.get('referenceField', ())):
        raise ValueError(f'{directory}: baseline controls require unshifted stress')
    end = {'alfven': 1., 'divergence': 0.5, 'guide': 0.125, 'sound': 0.125}[case]
    if case != 'alfven':
        end /= math.sqrt(row['gamma'])
    if not math.isclose(row['time'], end) or row['steps'] <= 0:
        raise ValueError(f'{directory}: incomplete trajectory')
    return row


def check(name, passed):
    if not passed:
        raise ValueError(f'Failed control: {name}')
    print(f'PASS  {name}')


def validate(wave32, wave64, halfDt, off, wave, damped, sound, guide):
    coarse, fine, half = (load(path, 'alfven', n) for path, n in
                          ((wave32, 32), (wave64, 64), (halfDt, 64)))
    seed, transport, clean = (load(path, 'divergence', 64, sigma=sigma) for path, sigma in
                              ((off, None), (wave, 0.), (damped, 0.2)))
    gas, aligned = load(sound, 'sound', 64), load(guide, 'guide', 64, xi=0.5)
    rows = (coarse, fine, half, seed, transport, clean, gas, aligned)
    check('positive endpoint states', all(row['final'][key] > 0 for row in rows
                                          for key in ('minPressure', 'minU', 'minDensity')))
    check('momentum and entropy', all(abs(row['entropyDrift']) < 1e-5 and
          math.dist(row['initial']['momentum'], row['final']['momentum']) < 1e-6 for row in rows))
    check('wave refinement', all(fine[key] < min(0.05, coarse[key]) for key in
                                 ('fieldError', 'velocityError')))
    check('wave amplitude and energy', all(abs(row['amplitude'] - 1) < 0.01
          and abs(row['energyDrift']) < 1e-5 for row in (coarse, fine, half)))
    check('wave timestep sensitivity', math.isclose(half['firstDt'] / fine['firstDt'], 0.5,
          rel_tol=1e-4) and abs(fine['fieldError'] - half['fieldError']) < 1e-4)
    check('undamped cleaning exchange', transport['final']['cleaning'] > 0
          and abs(transport['energyDrift']) < 1e-8)
    check('damped divergence reduction', clean['final']['differenceRMS']
          < 0.5 * seed['final']['differenceRMS'] and clean['energyDrift'] < 0)
    check('aligned guide field and unmagnetized sound', gas['dtMax'] == aligned['dtMax']
          and gas['steps'] == aligned['steps'] and all(row['velocityError'] < 0.1
          and row['minGapOverDx'] > 0 and abs(row['energyDrift']) < 1e-6 for row in (gas, aligned)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('wave32', 'wave64', 'halfDt', 'off', 'wave', 'damped', 'sound', 'guide'):
        parser.add_argument(arg, type=Path)
    validate(**vars(parser.parse_args()))
