"""Check native sampling and physical scoring of the pinned oblique wave."""
import math

import numpy as np
import pytest
import warp as wp

from phantom_alfven import archivedAlfvenNorms, scoreAlfvenWave, waveCoordinates, waveDirection
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.sample.spmhd_phantom import samplePhantomWave


_E1 = np.array([1., 2., 2.])/3.
_E2 = np.array([-2., 1., 0.])/math.sqrt(5.)
_E3 = np.cross(_E1, _E2)
_POSITIONS = np.array([[-.7, -.03, .4], [-.22, .5, -.3], [.14, -.6, .3], [.8, .27, .2]])
_K = 2.*3.1415926536


def _solution(position, time, sign=-1.):
    phase = _K*(position @ _E1 + 1.5 - sign*time)
    velocity = .1*(np.sin(phase)[:, None]*_E2 + np.cos(phase)[:, None]*_E3)
    return velocity, _E1 + velocity


def test_oblique_phantom_sample_uses_unstretched_fcc_positions():
    wp.init()
    config = SPMHDConfig(3, (-1.5, -.75, -.75), (1.5, .75, .75), .1875, 5./3., 5., 1.,
                         case='alfven16', hfact=1., ihvar=3, ikernel=3, imhd=1,
                         alphaMin=0., alphaBMin=1., cleanSigma=1., psidecayfact=1.)
    sample = samplePhantomWave(config, 'cpu')
    positions = sample.positions.numpy()
    assert positions.shape == (16*10*9, 3)
    tol = 2.e-14 if positions.dtype == np.float64 else 5.e-7
    first = np.array([-1.5+.25*.1875, -.75+.15/6., -.75+.5/6.])
    adjacent = np.array([first+[.1875, 0., 0.], first+[.09375, .15, 0.], first+[.09375, .05, 1./6.]])
    np.testing.assert_allclose(positions[0], first, atol=tol, rtol=0.)
    np.testing.assert_allclose(positions[[1, 16, 160]], adjacent, atol=tol, rtol=0.)
    np.testing.assert_allclose(sample.smoothingLengths.numpy(), .1875, atol=tol, rtol=0.)
    np.testing.assert_allclose(sample.masses.numpy(), .0046875, atol=tol, rtol=0.)
    np.testing.assert_allclose(sample.internalEnergies.numpy(), .15, atol=tol, rtol=0.)
    velocity, magnetic = _solution(positions.astype(np.float64), 0.)
    np.testing.assert_allclose(sample.velocities.numpy(), velocity, atol=tol, rtol=0.)
    np.testing.assert_allclose(sample.field.numpy(), magnetic, atol=tol, rtol=0.)
    assert np.count_nonzero(sample.cleaning.numpy()) == 0


@pytest.mark.parametrize('time', [0., .25, 1., 5.])
def test_oblique_wave_polarization_and_energy(time):
    velocity, magnetic = _solution(_POSITIONS, time)
    snapshot = dict(x=_POSITIONS, v=velocity, B=magnetic, rho=np.ones(4), u=np.full(4, .15),
                    mass=.0046875, time=time)
    score = scoreAlfvenWave(snapshot)
    for key in ('B1', 'B2', 'B3', 'v1', 'v2', 'v3'):
        assert score['analytic'][key]['Linf'] < 1.e-14
    for field in ('field', 'velocity'):
        assert score[field]['amplitude'] == pytest.approx(.1)
        assert abs(score[field]['phaseErrorRadians']) < 1.e-14
    for key in ('transverseMagneticEnergy', 'transverseKineticEnergy'):
        assert score[key] == pytest.approx(.5*.0046875*4*.1**2)
    x1, b2, b3 = waveCoordinates({'x': _POSITIONS})
    np.testing.assert_allclose(x1, _POSITIONS @ _E1, atol=1.e-14, rtol=0.)
    assert b2 is None and b3 is None


@pytest.mark.parametrize('speed', [-1., 1.])
def test_subperiod_probe_recovers_direction_when_period_endpoints_are_degenerate(speed):
    times = np.linspace(0., 1., 17)
    magnetic = np.stack([_solution(_POSITIONS, t, speed)[1] for t in times])
    trace = {axis: np.tile(_POSITIONS[:, j], (len(times), 1)) for j, axis in enumerate('xyz')}
    trace.update({'B'+axis: magnetic[..., j] for j, axis in enumerate('xyz')})
    directional = waveDirection(dict(trace, time=times))
    assert directional['phaseSpeedAlongE1'] == pytest.approx(speed)
    key = 'leftMovingResidualRadians' if speed < 0. else 'rightMovingResidualRadians'
    assert abs(directional['quarterPeriod'][key]) < 1.e-14



@pytest.mark.parametrize(('nx', 'mae'), [(16, .072263), (22, .0483283), (32, .0236864)])
def test_alfven_archived_norm_uses_the_named_resolution(nx, mae):
    deck = f'alfven{nx}'
    archive = archivedAlfvenNorms(deck)
    assert (archive['case'], archive['nx'], archive['normalized'], archive['L1']) == (deck, nx, False, mae)


def test_missing_subperiod_sample_is_reported():
    result = waveDirection({'time': np.array([0., 1., 5.])})
    assert result['phaseSpeedAlongE1'] is None
    assert result['unavailableReason'] == 'Missing first-period samples'
