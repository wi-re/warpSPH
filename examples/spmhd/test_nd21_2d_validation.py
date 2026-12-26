"""Offline checks for wave phase, release controls, and periodic score definitions."""

import numpy as np
import pytest

from nd21_2d_athena import interpolateTargets
from nd21_2d_sensitivity import score, verifyPerturbation
from nd21_2d_reference import CASES, VORTEX, inputs
from nd21_2d_scores import coarseMap, gridError, interpolate, stencil
from validate_nd21_2d import clockSelection, metric, waveError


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


def test_selected_clock_accounts_for_output_clipping_and_ignores_unused_proposals():
    trace = dict(time=np.array([0., 0., .125, .25, .375, .5]),
                 dt=np.array([0., .125, .125, .125, .125, 0.]),
                 dtCourant=np.array([1., .5, .5, .25, .5, 1.]),
                 dtForce=np.array([0., .5, .75, 1., .5, 0.]))
    dumps = dict(step=np.array([0, 3, 5]), time=trace['time'][[0, 3, 5]])
    result = clockSelection(trace, dumps, .5)
    assert result == dict(minForceToCourant=.5, forceBelowCourant=3, forceShortensStep=1,
                          peakForceStepReduction=.125, peakSelectedDtError=0.)
    trace['dt'][1] += .0625
    assert clockSelection(trace, dumps, .5)['peakSelectedDtError'] == .0625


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


def test_one_ulp_control_checks_direction_both_components_and_other_fields():
    keys = 'x y m h rho u p alpha Bx By Bz vx vy vz'.split()
    original = {k: np.array([[-.2, .45]]) for k in keys}
    changed = {k: v.copy() for k, v in original.items()}
    for key in ('vx', 'vy'):
        changed[key] = np.nextafter(original[key], [-np.inf, np.inf])
    verifyPerturbation(original, changed)
    for key in ('vx', 'vy', 'rho'):
        other = {**changed, key: np.nextafter(original[key], np.inf)}
        with pytest.raises(ValueError, match=key):
            verifyPerturbation(original, other)


def test_sensitivity_scores_use_periodic_displacements_and_exact_times():
    x, y = np.meshgrid(np.arange(8)/8-.5, np.arange(8)/8-.5)
    data = {k: np.ones((1, 64)) for k in ('m', 'rho', 'p', 'Bx', 'By', 'vx', 'vy')}
    data.update(time=np.array([0.]), x=x.reshape(1, -1), y=y.reshape(1, -1))
    candidate = dict(data, x=data['x'].copy())
    candidate['x'][0, 0] += .999
    result, = score(data, candidate)
    assert result['maxDistance'] == pytest.approx(.001)
    assert result['fields']['rho']['coarseMAE'] == 0.
    with pytest.raises(ValueError, match='times'):
        score(data, dict(candidate, time=np.array([.01])))


def test_vortex_spectra_use_shells_and_remove_the_mean():
    from nd21_2d_spectra import bands

    n = 32
    axis = (np.arange(n)+.5)/n - .5
    x, y = (v.ravel() for v in np.meshgrid(axis, axis))
    mode = np.sin(2.*np.pi*x)
    ones = np.ones_like(mode)
    row = dict(x=x, y=y, m=ones, rho=ones, p=ones, vx=mode+3., vy=ones,
               Bx=ones, By=2.*np.cos(4.*np.pi*y))
    s = bands(row, n)
    assert all(len(values) == n//4 for values in s.values())
    assert s['velocity'][0] == pytest.approx(.25)
    assert s['magnetic'][1] == pytest.approx(1.)
    assert np.sum(s['density']) == 0.
    assert s['velocity'][1:].sum() < 1.e-28


@pytest.mark.parametrize('case,field,wrong', [
    ('jadvect', 'iavlimu', 0), ('mrotor', 'imhd', 11), ('mshk1-2d', 'fixedX', False),
    ('mshk1-2d', 'gamma', 5./3.), ('mrotor', 'alphaBMin', .1), ('mrotor', 'alphaMax', 0.),
])
def test_planar_comparison_checks_complete_deck(case, field, wrong):
    import json
    from decks import configuration, settings
    from validate_nd21_2d import checkConfiguration

    metadata = json.loads(json.dumps(settings(case, configuration(case))))
    checkConfiguration(metadata, CASES[case])
    metadata['config'][field] = wrong
    with pytest.raises(ValueError, match='controls'):
        checkConfiguration(metadata, CASES[case])
