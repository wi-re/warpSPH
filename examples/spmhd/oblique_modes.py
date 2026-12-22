"""Project signed saved fundamentals onto the continuum magnetosonic polarizations."""
import argparse
import cmath
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from _mhdReference import wave_speeds


def polarization(row):
    """Return phase speeds and Bt-to-density perturbation ratios for rho0=P0=1."""
    k = np.array([*row['wavevector'], 0.])
    wavenumber = float(np.linalg.norm(k))
    normal = k / wavenumber
    field = np.array(row['field'])
    transverseField = float(np.linalg.norm(field - (field @ normal) * normal))
    slow, _, fast = wave_speeds(density=1., pressure=1., gamma=row['gamma'],
                                 field=field, normal=normal, mu=row['mu'])
    # c² δrho = δP + Bt δBt/μ follows from normal momentum and continuity.
    speeds = dict(slow=float(slow), fast=float(fast))
    ratios = {key: row['mu'] * (speed ** 2 - row['gamma']) / transverseField
              for key, speed in speeds.items()}
    return wavenumber, speeds, ratios


def fundamental(row, sample, speeds, ratios):
    """Complex lab-frame Fourier amplitudes in units of the prescribed δrho."""
    scale = dict(density=1., pressure=row['gamma'], longitudinalVelocity=speeds[row['case']],
                 transverseField=ratios[row['case']])
    phase = 2 * math.pi * sample['time'] / row['period']
    return {key: amplitude * sample['amplitudeRatio'][key]
            * cmath.exp(1j * (sample['phaseLag'][key] - phase))
            for key, amplitude in scale.items()}


def project(values, soundSquared, ratios):
    """Identify the sum of opposite-traveling amplitudes for each polarization.

    For each branch the two directions have the same pressure and field
    polarization and opposite velocities. Without signed vt, the saved vn
    only supplies one constraint on the two directional differences.
    """
    compression = values['pressure'] / soundSquared
    fast = (values['transverseField'] - ratios['slow'] * compression) / (ratios['fast'] - ratios['slow'])
    return dict(slow=compression - fast, fast=fast, entropy=values['density'] - compression)


def propagateSeed(family, initial, time, wavenumber, speeds):
    """Use the known pure-branch initial velocity to propagate the measured seed."""
    waves = {}
    for key, c in speeds.items():
        # The sampler sets both vn and vt from the named right-traveling branch.
        # This constrains the initial velocity to D=0 in the other branch.
        difference = initial['longitudinalVelocity'] / c if key == family else 0.
        even = initial[key]  # A+ + A-
        angle = wavenumber * c * time
        waves[key] = even * math.cos(angle) - 1j * difference * math.sin(angle)
    return waves


def diagnose(row):
    k, speeds, ratios = polarization(row)
    family = row['case']
    samples = row['history']
    initialValues = fundamental(row, samples[0], speeds, ratios)
    initialModes = project(initialValues, row['gamma'], ratios)
    finalValues = fundamental(row, samples[-1], speeds, ratios)
    finalModes = project(finalValues, row['gamma'], ratios)
    predictedModes = propagateSeed(family, initialModes | initialValues, samples[-1]['time'], k, speeds)
    fieldScale = ratios[family]
    predictedField = sum(ratios[key] * predictedModes[key] for key in speeds) / fieldScale
    finalField = finalValues['transverseField'] / fieldScale
    idealField = cmath.exp(-1j * k * speeds[family] * samples[-1]['time'])
    # Complex signed values preserve the compression/magnetic phase relation.
    def pair(value):
        return (value.real, value.imag)

    return dict(case=family, nx=row['nx'], xi=row['tensileCorrection'],
                fieldPerDensity=ratios,
                initialDensityModes={key: pair(value) for key, value in initialModes.items()},
                finalDensityModes={key: pair(value) for key, value in finalModes.items()},
                predictedDensityModes={key: pair(value) for key, value in predictedModes.items()},
                measuredField=pair(finalField), fieldFromMeasuredSeed=pair(predictedField),
                startupOnlyFieldError=abs(predictedField - idealField),
                measuredFieldError=abs(finalField - idealField),
                fieldResidualAfterStartup=abs(finalField - predictedField))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='+', help='Directories containing metrics.json')
    for path in parser.parse_args().directory:
        row = json.loads((path / 'metrics.json').read_text())
        print(json.dumps(diagnose(row), indent=2))
