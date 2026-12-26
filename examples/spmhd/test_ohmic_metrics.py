"""CPU-only analytic checks for the force-free Ohmic measurements."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ohmic_metrics import ohmicClock, ohmicMetrics


GAMMA = 1.66666667
NORMAL = np.array([np.sqrt(3.) / 2., .5])
TRANSVERSE = np.array([-.5, NORMAL[0], 0.])


def _fixture(eta, rho0=1.):
    times = np.array([0., .5, 2.])
    x, y = np.meshgrid(np.arange(6) / 6. / NORMAL[0], np.arange(4) / 4. / NORMAL[1])
    shape = (times.size, x.size)
    x, y = [np.broadcast_to(q.ravel(), shape).copy() for q in (x, y)]
    phase = 2. * np.pi * (NORMAL[0]*x + NORMAL[1]*y)
    amplitude = .1 * np.exp(-eta * (2. * np.pi)**2 * times)
    bx, by, _ = TRANSVERSE[:, None, None] * amplitude[:, None] * np.sin(phase)
    bz = amplitude[:, None] * np.cos(phase)
    heat = (.1**2 - amplitude**2) / (2. * rho0)
    u = np.broadcast_to((.1 / ((GAMMA - 1.) * rho0) + heat)[:, None], shape).copy()
    zero = np.zeros(shape)
    return dict(time=times, x=x, y=y, m=np.full(shape, 1. / shape[1]), rho=np.full(shape, rho0),
                u=u, p=(GAMMA - 1.) * rho0 * u, Bx=bx, By=by, Bz=bz, vx=zero, vy=zero, vz=zero)


@pytest.mark.parametrize('eta', [0., .001, .003])
def test_exact_ohmic_decay_and_heat_transfer(eta):
    result = ohmicMetrics(_fixture(eta), SimpleNamespace(gamma=GAMMA, ohmicEta=eta))
    summary = result['summary']
    final = summary['final']
    assert summary['effectiveEta'] == pytest.approx(eta, abs=1.e-13)
    assert final['mode']['amplitude'] == pytest.approx(.1 * np.exp(-eta * 8. * np.pi**2))
    assert abs(final['mode']['phaseRadians']) < 1.e-11
    assert final['mode']['scatter'] < 1.e-12
    assert summary['peakFieldRelativeRmsError'] < 1.e-11
    assert final['field']['parallelRms'] < 1.e-12
    assert summary['peakPositionDrift'] == 0.
    assert summary['peakSpeed'] == 0.
    assert summary['positivity']['minPressure'] == pytest.approx(.1)
    assert final['heat']['continuumRmsError'] < 1.e-15
    assert final['transfer']['magneticLoss'] == pytest.approx(final['transfer']['expectedMagneticLoss'])
    assert final['transfer']['thermalGain'] == pytest.approx(final['transfer']['expectedThermalGain'])
    assert summary['peakAbsTransferResidual'] < 1.e-15
    if eta:
        assert final['transfer']['heatOverMagneticLoss'] == pytest.approx(1.)
    else:
        assert final['transfer']['heatOverMagneticLoss'] is None
        assert final['heat']['continuumRelativeRmsError'] is None
        assert summary['relativeEtaError'] is None
    json.dumps(result, allow_nan=False)


def test_ohmic_quadrature_density_and_particle_displacement_across_periodic_seams():
    eta, density = .003, 1.02
    dumps = _fixture(eta, density)
    widths = 1. / NORMAL
    shift = .375 * widths
    for name, length, amount in zip(('x', 'y'), widths, shift, strict=True):
        position = dumps[name]
        position[1:] = (position[1:] + np.array([1., 2.])[:, None] * amount) % length
    result = ohmicMetrics(dumps, SimpleNamespace(gamma=GAMMA, ohmicEta=eta))
    assert result['initialQuadrature']['densityRmsError'] == pytest.approx(.02)
    assert result['initialQuadrature']['volumeMeanDensity'] == pytest.approx(density)
    assert result['initialQuadrature']['volume'] == pytest.approx(1. / density)
    assert result['initialQuadrature']['pressureRmsError'] == pytest.approx(0.)
    final = result['summary']['final']
    assert final['heat']['initialDensityRmsError'] < 1.e-15
    assert final['heat']['continuumRmsError'] > 0.
    assert final['drift']['positionRms'] == pytest.approx(2. * np.linalg.norm(shift))
    assert final['transfer']['initialDensityExpectedThermalGain'] == pytest.approx(final['transfer']['thermalGain'])
    assert final['transfer']['expectedThermalGain'] > final['transfer']['thermalGain']


def test_ohmic_zero_measured_mode_preserves_undefined_phase_and_decay():
    dumps = _fixture(.003)
    for name in ('Bx', 'By', 'Bz'):
        dumps[name][:] = 0.
    result = ohmicMetrics(dumps, SimpleNamespace(gamma=GAMMA, ohmicEta=.003))
    assert result['summary']['effectiveEta'] is None
    assert result['summary']['final']['mode']['phaseRadians'] is None
    assert result['summary']['final']['transfer']['residualOverInitialMagneticEnergy'] is None
    assert result['summary']['final']['transfer']['heatOverMagneticLoss'] is None


def test_ohmic_used_step_diffusion_numbers_ignore_bootstrap_and_last_proposal():
    trace = dict(dt=np.array([0., .01, .02, 100.]),
                 h=np.array([[.001, .08], [.05, .03], [.07, .04], [.001, .06]]))
    deck = SimpleNamespace(ohmicEta=.003)
    result = ohmicClock(trace, deck, diffusionFactor=.035)
    assert result['steps'] == 2
    assert result['maxDiffusionNumber'] == pytest.approx(.02 * .003 / .04**2)
    assert result['minDiffusionTime'] == pytest.approx(.03**2 / .003)
    assert result['maxUsedOverDiffusionLimit'] == pytest.approx(.02 * .003 / .04**2 / .035)
    assert result['stepsAboveDiffusionLimit'] == 1
    result = ohmicClock(trace, SimpleNamespace(ohmicEta=0.), diffusionFactor=.035)
    assert result['maxDiffusionNumber'] == 0.
    assert result['minDiffusionTime'] is None
    assert result['maxUsedOverDiffusionLimit'] is None
    assert ohmicClock(trace, SimpleNamespace(ohmicEta=None)) is None
    assert ohmicMetrics({}, SimpleNamespace(ohmicEta=None)) is None
