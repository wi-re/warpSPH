"""Analytic tests of the seeded-divergence post-processing."""
import json

import numpy as np
import pytest
from scipy.linalg import expm

from seed_metrics import seedMetrics, seedSolution


K = 2.*np.pi/3.
A = 1.e-4
H = .1875


def test_seed_solution_off():
    time = np.linspace(0., 3., 27)
    bx, phi = seedSolution(time, None, H)
    np.testing.assert_array_equal(bx, A)
    np.testing.assert_array_equal(phi, 0.)


@pytest.mark.parametrize('sigma', [0., .5, 2.*H*K, 1., 100.])
def test_seed_solution_matches_matrix_exponential(sigma):
    time = np.linspace(0., 3., 101)
    bx, phi = seedSolution(time, sigma, H)
    matrix = np.array([[0., K], [-K, -sigma/H]])
    expected = np.array([expm(matrix*t) @ [A, 0.] for t in time])
    np.testing.assert_allclose(np.stack((bx, phi), axis=1), expected, rtol=3.e-13, atol=1.e-18)


def _trace(sigma, time):
    x = np.broadcast_to(-1.5 + (np.arange(32)+.2)*3./32., (len(time), 32))
    phase = K*(x+1.5)
    bx, phi = seedSolution(time, sigma, H)
    b = bx[:, None]*np.sin(phase)
    scalar = phi[:, None]*np.cos(phase)
    derivative = K*bx[:, None]*np.cos(phase)
    one = np.ones_like(x)
    zero = np.zeros_like(x)
    return dict(time=time, x=x, m=one*6.75/32., rho=one, h=one*H,
                Bx=b, By=zero, Bz=zero, phi=scalar, p=.6*one, u=.9*one,
                vx=zero, vy=zero, vz=.1*one, cleaningDivergence=derivative,
                symmetricDivergence=.8*derivative, divB=.6*derivative)


def test_off_and_undamped_energy_divergence_and_propagation():
    time = np.linspace(0., 3., 601)
    off = seedMetrics(_trace(None, time), None)
    assert off['energyOverSeed']['netTransferIntoCleaning']['peakAbsolute'] == 0.
    assert off['energyOverSeed']['accountedChange']['peakAbsolute'] == 0.
    assert not off['propagation']
    assert off['divergence']['cleaningDivergence']['rmsOverInitialAnalyticRMS']['final'] == pytest.approx(1.)

    undamped = seedMetrics(_trace(0., time), 0.)
    energy = undamped['energyOverSeed']
    assert undamped['propagation']['phaseSpeed'] == pytest.approx(1.)
    assert undamped['propagation']['peakAbsolutePhaseError'] < 1.e-14
    assert energy['cleaning']['peakAbsolute'] == pytest.approx(1.)
    assert energy['damped']['final'] == 0.
    assert energy['accountedChange']['peakAbsolute'] < 1.e-14
    assert energy['mixedStageTransferResidual']['peakAbsolute'] < 2.e-4
    assert undamped['divergence']['cleaningDivergence']['timeRMSDifferenceFromAcceptedModeDerivative'] < 1.e-14
    assert undamped['divergence']['symmetricDivergence']['startupRMSDifferenceOverInitialAnalyticRMS'] == pytest.approx(.2)
    assert undamped['divergence']['divB']['startupRMSDifferenceOverInitialAnalyticRMS'] == pytest.approx(.4)


def test_overdamped_loss_and_off_phase_contamination():
    time = np.linspace(0., 3., 601)
    sigma = 1.
    trace = _trace(sigma, time)
    metrics = seedMetrics(trace, sigma)
    energy = metrics['energyOverSeed']
    assert not metrics['propagation']
    assert metrics['mode']['Bx']['timeRMSErrorOverSeed'] < 1.e-14
    assert metrics['mode']['Bx']['signedCoefficientOverSeed']['final'] < .1
    assert energy['damped']['final'] > .99
    assert energy['accountedChange']['peakAbsolute'] < 2.e-5
    assert energy['mixedStageTransferResidual']['peakAbsolute'] < 5.e-5
    json.dumps(metrics, allow_nan=False)

    trace['Bx'] = trace['Bx'] + .1*A*np.cos(K*(trace['x']+1.5))
    mode = seedMetrics(trace, sigma)['mode']['Bx']
    assert mode['peakAbsoluteOrthogonalCoefficientOverSeed'] == pytest.approx(.1)
    assert mode['timeRMSErrorOverSeed'] == pytest.approx(.1)


def test_undamped_phase_speed_compared_with_initial_discrete_operator():
    frequencyRatio = .82
    time = np.linspace(0., 3., 301)
    trace = _trace(0., time*frequencyRatio)
    trace['time'] = time
    # Independently prescribe the spatial symbol and the temporal frequency
    # of an undamped semidiscrete wave. Make the starting c_h exactly one.
    trace['cleaningDivergence'] *= frequencyRatio
    trace['p'][0] = (1.-trace['Bx'][0]**2)/(5./3.)
    propagation = seedMetrics(trace, 0.)['propagation']
    assert propagation['phaseSpeed'] == pytest.approx(frequencyRatio)
    assert propagation['initialOperatorPhaseSpeed'] == pytest.approx(frequencyRatio)
    assert propagation['initialOperatorCosineResidual'] < 1.e-14
    assert abs(propagation['phaseSpeedMinusInitialOperator']) < 1.e-14

    # An off-mode drive contributes to the Rayleigh norm and is flagged by the
    # projection residual. It does not change this prescribed trajectory.
    phase = K*(trace['x'][0]+1.5)
    trace['cleaningDivergence'][0] += .2*K*A*frequencyRatio*np.sin(phase)
    propagation = seedMetrics(trace, 0.)['propagation']
    assert propagation['phaseSpeed'] == pytest.approx(frequencyRatio)
    assert propagation['initialOperatorPhaseSpeed'] == pytest.approx(frequencyRatio*np.hypot(1., .2))
    assert propagation['initialOperatorCosineResidual'] == pytest.approx(.2/np.hypot(1., .2))
