"""Offline checks for wave phase, release controls, and periodic score definitions."""

import numpy as np
import pytest

from nd21_2d_athena import interpolateTargets
from nd21_2d_reference import CASES, VORTEX, inputs
from nd21_2d_scores import coarseMap, gridError, interpolate, stencil
from validate_nd21_2d import metric, waveError


def test_controls_preserve_every_unselected_input_line():
    text = (' psep = 0.0078125   ! dx\n C_cour = .3\n tmax = 1.0\n'
            ' tout = 0.010\n idivbzero = 0    ! flag\n imagforce = 6\n')
    assert inputs(text, VORTEX) == text
    base = inputs(text, CASES['ot32'])
    assert base == text.replace('0.0078125', '0.03125').replace('1.0', '0.5')
    assert inputs(text, CASES['ot32-psi']) == base.replace('idivbzero = 0', 'idivbzero = 2')
    assert inputs(text, CASES['ot32-half']) == base.replace('.3\n', '0.15\n')
    with pytest.raises(ValueError, match='psep'):
        inputs(text + text, VORTEX)


def test_oblique_wave_has_correct_direction_amplitude_and_phase():
    x = np.array([.125, .17, .625])
    y = np.array([.35, .88, 1.99])
    t = .25
    theta = np.pi/6
    phase = 2*np.pi*(np.cos(theta)*x + np.sin(theta)*y + t)
    b = .1*np.sin(phase)
    row = dict(x=x, y=y, time=t, Bx=np.cos(theta)-np.sin(theta)*b,
               By=np.sin(theta)+np.cos(theta)*b, Bz=.1*np.cos(phase),
               vx=-np.sin(theta)*b, vy=np.cos(theta)*b, vz=.1*np.cos(phase))
    for f in waveError(row).values():
        assert f['amplitude'] == pytest.approx(1.)
        assert f['relativeRMS'] < 1.e-14
    row['time'] = 0.
    assert waveError(row)['field']['phaseRadians'] == pytest.approx(.5*np.pi)
    row['time'] = -t
    assert waveError(row)['field']['relativeRMS'] == pytest.approx(2.)


def test_wraps_only_apply_to_positions():
    x, y = np.array([-.499, .1]), np.array([.499, .1])
    assert metric(x, y, 1.)['peak'] == pytest.approx(.002)
    assert metric(x, y)['peak'] == pytest.approx(.998)


def test_periodic_interpolation_and_grid_measures():
    axis = (np.arange(16)+.5)/16-.5
    x, y = np.meshgrid(axis, axis)
    f = 1.+np.sin(2.*np.pi*x)
    np.testing.assert_allclose(interpolate(f, x.ravel()+1., y.ravel()), f.ravel())
    assert interpolate(f, np.array([-.5]), np.array([0.]))[0] == pytest.approx(1.)
    assert np.allclose(sum(w for _, w in stencil(x, y, 16)), 1.)
    grid = dict(x=x, y=y, rho=f, p=f, Bx=f, By=f, vx=f, vy=f)
    row = {k: v.ravel() for k, v in grid.items()}
    row['m'] = row['rho']
    for data in gridError(row, grid).values():
        assert data == dict(volumeMAE=0., coarseMAE=0.)
    with pytest.raises(ValueError, match='Empty'):
        coarseMap(row, 64)


def test_grid_times_are_bracketed_not_rounded():
    times = np.array([0., .11, .23, .5])
    targets = np.array([.1, .15, .5])
    data = interpolateTargets(times, targets, dict(p=times[:, None, None], rho=np.ones((4, 1, 1))))
    np.testing.assert_allclose(data['target_p'][:, 0, 0], targets)
    assert data['targetUpperWeight'][-1] == 0.
    with pytest.raises(ValueError, match='bracket'):
        interpolateTargets(times, np.array([.51]), {})
