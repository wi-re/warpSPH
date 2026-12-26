"""Offline comparison of the oblique force-free Ohmic fixture to exact decay."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


# Load the repository's analytic oracle when invoked as an example script too.
_ORACLE = spec_from_file_location('_mhdReference', Path(__file__).resolve().parents[2] / 'scripts/_mhdReference.py')
_reference = module_from_spec(_ORACLE)
_ORACLE.loader.exec_module(_reference)

_ANGLE = 30. * 3.1415926536 / 180.  # Same axis as the release's mstable lattice.
_NORMAL = np.array([np.cos(_ANGLE), np.sin(_ANGLE), 0.])
_TRANSVERSE = np.array([-_NORMAL[1], _NORMAL[0], 0.])
_LENGTHS = 1. / _NORMAL[:2]
_WAVENUMBER = 2. * np.pi
_AMPLITUDE = .1
_PRESSURE = .1


def _rms(values, weights):
    return float(np.sqrt(np.dot(weights, values**2)))


def _ratio(value, scale):
    return float(value / scale) if scale > 0. else None


def ohmicMetrics(dumps, deck):
    """Measure sampled states of the stationary, periodic resistive helix.

    Field and mode norms use instantaneous particle quadrature areas m/rho.
    Field phase uses current positions. Drift and specific heat increments
    follow particle identities in the dump order and use initial mass weights.
    Trajectory displacements assume less than half a box per sampled interval.

    The exact adiabatic solution uses rho=1 and mu=1. A second heat error
    uses each measured startup density in the heat per mass, holding that
    density fixed. This is a quadrature correction, not a second flow solution.
    Net heat and magnetic loss include all solver effects in the dumps.
    """
    eta = deck.ohmicEta
    if eta is None:
        return None
    time = np.asarray(dumps['time'], dtype=float)
    if (time.ndim != 1 or not time.size or not np.isfinite(time).all() or time[0] != 0.
            or np.any(np.diff(time) <= 0.)):
        raise ValueError('Ohmic metrics require increasing snapshot times from startup')
    rho0 = dumps['rho'][0]
    u0 = dumps['u'][0]
    mass = dumps['m'][0]
    if np.any(dumps['rho'] <= 0.) or np.any(mass <= 0.):
        raise ValueError('Ohmic quadrature requires positive mass and density')
    totalMass = float(mass.sum())
    massWeights = mass / totalMass
    area0 = mass / rho0
    volume0 = float(area0.sum())
    idealU0 = _PRESSURE / (deck.gamma - 1.)
    initial = dict(
        nominalDensity=1., nominalInternalEnergy=idealU0,
        domainArea=float(np.prod(_LENGTHS)), volume=volume0, mass=totalMass,
        volumeMeanDensity=totalMass / volume0, minDensity=float(rho0.min()),
        maxDensity=float(rho0.max()), densityRmsError=_rms(rho0 - 1., area0 / volume0),
        internalEnergyRmsError=_rms(u0 - idealU0, massWeights),
        pressureRmsError=_rms(dumps['p'][0] - _PRESSURE, area0 / volume0))

    x0 = np.column_stack((dumps['x'][0], dumps['y'][0]))
    displacement = np.zeros_like(x0)
    previous = x0
    profiles = []
    for i, t in enumerate(time):
        xy = np.column_stack((dumps['x'][i], dumps['y'][i]))
        increment = xy - previous
        displacement += increment - _LENGTHS * np.rint(increment / _LENGTHS)
        previous = xy
        coordinate = xy @ _NORMAL[:2]
        exact = _reference.resistive_mode(coordinate, t, length=1., density=1.,
                                          internal_energy=idealU0, amplitude=_AMPLITUDE,
                                          magnetic_diffusivity=eta, mu=1.)
        # The oracle's y and z components are cos and sin, respectively.
        # Here cos is vertical and sin is in the plane normal to the wave axis.
        exactField = exact['field'][:, 2, None] * _TRANSVERSE
        exactField[:, 2] = exact['field'][:, 1]
        expectedAmplitude = float(np.linalg.norm(exactField[0]))
        b = np.column_stack([dumps[key][i] for key in ('Bx', 'By', 'Bz')])
        area = mass / dumps['rho'][i]
        areaWeights = area / area.sum()
        values = (b[:, 2] + 1j * (b @ _TRANSVERSE)) * np.exp(-1j * _WAVENUMBER * coordinate)
        coefficient = values @ areaWeights
        amplitude = float(abs(coefficient))
        mode = dict(amplitude=amplitude, expectedAmplitude=expectedAmplitude,
                    phaseRadians=float(np.angle(coefficient)) if amplitude > np.finfo(float).eps * _AMPLITUDE else None,
                    scatter=_rms(np.abs(values - coefficient), areaWeights),
                    relativeAmplitudeError=_ratio(amplitude - expectedAmplitude, expectedAmplitude))
        fieldError = np.linalg.norm(b - exactField, axis=1)
        fieldRms = _rms(fieldError, areaWeights)
        field = dict(rmsError=fieldRms, maxError=float(fieldError.max()),
                     relativeRmsError=_ratio(fieldRms, expectedAmplitude),
                     parallelRms=_rms(b @ _NORMAL, areaWeights))

        expectedHeat = float(exact['internal_energy'][0] - idealU0)
        heatIncrement = dumps['u'][i] - u0
        correctedHeat = expectedHeat / rho0
        heatRms = _rms(heatIncrement - expectedHeat, massWeights)
        heat = dict(expectedSpecificHeat=expectedHeat, specificHeatMean=float(heatIncrement @ massWeights),
                    expectedSpecificHeatQuadratureMean=float(correctedHeat @ massWeights),
                    continuumRmsError=heatRms, continuumRelativeRmsError=_ratio(heatRms, expectedHeat),
                    initialDensityRmsError=_rms(heatIncrement - correctedHeat, massWeights),
                    internalEnergyRmsError=_rms(dumps['u'][i] - exact['internal_energy'], massWeights),
                    minSpecificHeat=float(heatIncrement.min()),
                    expectedSpecificHeatingRate=float(exact['joule_heating_rate']))

        speed = np.linalg.norm(np.column_stack([dumps[key][i] for key in ('vx', 'vy', 'vz')]), axis=1)
        distance = np.linalg.norm(displacement, axis=1)
        drift = dict(positionRms=_rms(distance, massWeights), positionMax=float(distance.max()),
                     speedRms=_rms(speed, massWeights), speedMax=float(speed.max()),
                     densityRmsFromInitial=_rms(dumps['rho'][i] - rho0, massWeights),
                     densityRmsFromContinuum=_rms(dumps['rho'][i] - 1., massWeights))

        magneticEnergy = float(.5 * np.dot(area, np.sum(b*b, axis=1)))
        magnetic0 = profiles[0]['transfer']['magneticEnergy'] if profiles else magneticEnergy
        magneticLoss = magnetic0 - magneticEnergy
        thermalGain = float(np.dot(mass, heatIncrement))
        residual = thermalGain - magneticLoss
        transfer = dict(magneticEnergy=magneticEnergy, magneticLoss=magneticLoss, thermalGain=thermalGain,
                        expectedMagneticLoss=volume0 * expectedHeat,
                        expectedThermalGain=totalMass * expectedHeat,
                        initialDensityExpectedThermalGain=volume0 * expectedHeat,
                        transferResidual=residual, residualOverInitialMagneticEnergy=_ratio(residual, magnetic0),
                        heatOverMagneticLoss=_ratio(thermalGain, magneticLoss) if eta > 0. else None)
        profiles.append(dict(time=float(t), mode=mode, field=field, heat=heat, drift=drift, transfer=transfer))

    first, last = profiles[0], profiles[-1]
    a0, a1 = first['mode']['amplitude'], last['mode']['amplitude']
    effectiveEta = (float((np.log(a0) - np.log(a1)) / (_WAVENUMBER**2 * time[-1]))
                    if time[-1] > 0. and min(a0, a1) > np.finfo(float).eps * _AMPLITUDE else None)
    relativeErrors = [p['field']['relativeRmsError'] for p in profiles]
    summary = dict(
        final=last, effectiveEta=effectiveEta,
        relativeEtaError=None if effectiveEta is None else _ratio(effectiveEta - eta, eta),
        peakFieldRelativeRmsError=max((value for value in relativeErrors if value is not None), default=None),
        peakSpeed=max(p['drift']['speedMax'] for p in profiles),
        peakPositionDrift=max(p['drift']['positionMax'] for p in profiles),
        peakAbsTransferResidual=max(abs(p['transfer']['transferResidual']) for p in profiles),
        positivity=dict(minRho=float(dumps['rho'].min()), minPressure=float(dumps['p'].min()),
                        minU=float(dumps['u'].min()), minSpecificHeat=min(p['heat']['minSpecificHeat'] for p in profiles)))
    return dict(eta=float(eta), initialQuadrature=initial, profiles=profiles, summary=summary)


def ohmicClock(trace, deck, *, diffusionFactor=None):
    """Diagnose used dt against parabolic scaling at each accepted state.

    The unit diffusion time is h_min²/eta. An optional explicit coefficient
    defines a test bound without conflating it with the release force clock.
    Zero-length bootstrap and unused final proposals are excluded.
    """
    eta = deck.ohmicEta
    if eta is None:
        return None
    if not np.isfinite(eta) or eta < 0.:
        raise ValueError('Require finite, nonnegative Ohmic diffusivity')
    if diffusionFactor is not None and (not np.isfinite(diffusionFactor) or diffusionFactor <= 0.):
        raise ValueError('Require a positive finite diffusion coefficient for the clock limit')
    dt = np.asarray(trace['dt'])[:-1]
    h = np.asarray(trace['h'])[:-1]
    used = dt > 0.
    if h.ndim != 2 or h.shape[0] != dt.size or not h.shape[1]:
        raise ValueError('Ohmic clock requires matching timestep and per-particle h histories')
    minimumH = h[used].min(axis=1)
    if not np.isfinite(dt).all() or np.any(dt < 0.) or not np.isfinite(minimumH).all() or np.any(minimumH <= 0.):
        raise ValueError('Ohmic clock requires nonnegative steps and finite positive smoothing lengths')
    numbers = dt[used] * eta / minimumH**2
    result = dict(
        steps=int(np.count_nonzero(used)),
        maxDiffusionNumber=float(numbers.max()) if numbers.size else None,
        minDiffusionTime=float(np.min(minimumH**2 / eta)) if eta > 0. and numbers.size else None,
        diffusionFactor=None if diffusionFactor is None else float(diffusionFactor),
        maxUsedOverDiffusionLimit=None, stepsAboveDiffusionLimit=None)
    if eta > 0. and diffusionFactor is not None and numbers.size:
        ratio = numbers / diffusionFactor
        result.update(maxUsedOverDiffusionLimit=float(ratio.max()),
                      stepsAboveDiffusionLimit=int(np.count_nonzero(ratio > 1. + 32. * np.finfo(float).eps)))
    return result
