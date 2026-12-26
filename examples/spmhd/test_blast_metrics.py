"""Smoothed and sharp manufactured fronts on particles and Cartesian cells."""

import json

import numpy as np
import pytest

from blast_metrics import blastMetrics, compareBlast


def _points(n, irregular=False):
    line = (np.arange(n) + .5)/n - .5
    x, y = np.meshgrid(line, line)
    if irregular:
        rng = np.random.default_rng(6)
        x = x.ravel() + rng.uniform(-.4, .4, x.size)/n
        y = y.ravel() + rng.uniform(-.4, .4, y.size)/n
        rho = 1. + .75*np.cos(6*x)
        return dict(x=x, y=y, rho=rho, m=rho/n**2, time=.02)
    return dict(x=x, y=y, time=.02)


def _measure(row, **controls):
    settings = dict(center=(0., 0.), fieldDirection=(1., 0.),
                    bounds=((-0.5, 0.5), (-0.5, 0.5)), radialBin=.01,
                    ambientPressure=1., sourceRadius=.10, relativePressureRise=.2)
    return blastMetrics(row, **(settings | controls))


def _ellipse(row, a, b, field):
    dx = field[0]*row['x'] + field[1]*row['y']
    dy = -field[1]*row['x'] + field[0]*row['y']
    distance = np.sqrt((dx/a)**2 + (dy/b)**2)
    # A continuous transition whose central isobar is exactly the ellipse.
    return 1. + .3*(1.-np.tanh((distance-1.)/.025 + np.arctanh(1./3.)))


def test_rotated_ellipse_against_independent_grid():
    theta = np.deg2rad(33.)
    field = np.cos(theta), np.sin(theta)
    grid, particles = _points(300), _points(136, irregular=True)
    reference = _measure(dict(grid, p=_ellipse(grid, .28, .20, field)),
                         fieldDirection=field, radialBin=.005)
    candidate = _measure(dict(particles, p=_ellipse(particles, .30, .20, field)),
                         fieldDirection=field)
    comparison = compareBlast(reference, candidate)

    for key, expected in zip(candidate['directions'], (.30, .30, .20, .20), strict=True):
        direction = candidate['directions'][key]
        assert direction['status'] == 'measured'
        assert direction['radius'] == pytest.approx(expected, abs=.005)
        lo, hi = direction['sensitivityInterval']
        assert lo < expected < hi
        delta = .02 if key.startswith('parallel') else 0.
        assert comparison['directions'][key]['delta'] == pytest.approx(delta, abs=.004)

    assert reference['anisotropy']['ratio'] == pytest.approx(1.4, abs=.02)
    assert candidate['anisotropy']['ratio'] == pytest.approx(1.5, abs=.02)
    assert comparison['anisotropy']['delta'] == pytest.approx(.1, abs=.02)
    json.dumps(comparison, allow_nan=False)
    with pytest.raises(ValueError, match='matched time'):
        compareBlast(reference, dict(candidate, time=.021))


def test_resolution_bracket_contracts_for_a_sharp_circle():
    coarse, fine = _points(80, irregular=True), _points(240, irregular=True)
    truth = .263
    reports = [_measure(dict(row, p=np.where(np.hypot(row['x'], row['y']) < truth, 1.5, 1.)),
                        radialBin=binWidth) for row, binWidth in ((coarse, .02), (fine, .006))]
    for direction in reports[0]['directions']:
        c, f = (report['directions'][direction] for report in reports)
        assert abs(f['radius']-truth) < f['radialBin']
        assert c['sensitivityInterval'][0] <= truth <= c['sensitivityInterval'][1]
        assert f['sensitivityInterval'][0] <= truth <= f['sensitivityInterval'][1]
        assert np.ptp(f['sensitivityInterval']) < np.ptp(c['sensitivityInterval'])


def test_selects_outer_supported_front_in_detached_shell():
    row = _points(160, irregular=True)
    radius = np.hypot(row['x'], row['y'])
    # The inner structure has the largest pressure drop.
    p = 1. + 3.*(radius < .20) + .5*((radius > .26) & (radius < .34))
    data = _measure(dict(row, p=p))
    for direction in data['directions'].values():
        assert direction['radius'] == pytest.approx(.34, abs=.007)


def test_boundary_and_underthreshold_fronts_are_null():
    row = _points(180, irregular=True)
    field = (1., 0.)
    clipped = _measure(dict(row, p=_ellipse(row, .53, .20, field)), fieldDirection=field)
    for name in ('parallelPlus', 'parallelMinus'):
        direction = clipped['directions'][name]
        assert direction['status'] == 'boundaryCensored'
        assert direction['radius'] is None
    assert clipped['anisotropy']['ratio'] is None
    assert clipped['anisotropy']['perpendicularRadius'] == pytest.approx(.20, abs=.005)

    # A hot seed and a weak disturbance beyond it do not qualify as a front.
    hotSeed = np.hypot(row['x'], row['y']) < .10
    absent = _measure(dict(row, p=np.where(hotSeed, 100., 1.01)))
    assert all(d['status'] == 'belowThreshold' for d in absent['directions'].values())
    assert compareBlast(absent, clipped)['anisotropy']['delta'] is None


def test_sparse_exterior_and_invalid_particle_data():
    row = _points(180, irregular=True)
    p = _ellipse(row, .30, .28, (1., 0.))
    use = (row['x'] < .39) | (np.abs(row['y']) >= .11)
    sparse = {key: row[key][use] for key in ('x', 'y', 'm', 'rho')}
    report = _measure(dict(sparse, p=p[use]))
    assert report['directions']['parallelPlus']['status'] == 'insufficientCoverage'
    assert report['directions']['parallelMinus']['status'] == 'measured'
    with pytest.raises(ValueError, match='positive pressure'):
        _measure(dict(row, p=p, rho=-row['rho']))


def test_particle_volume_weights_remove_duplication_bias():
    row = _points(160, irregular=True)
    row['p'] = _ellipse(row, .30, .24, (1., 0.))
    repeat = np.where(row['p'] > 1.2, 5, 1)
    split = {key: np.repeat(row[key], repeat) for key in ('x', 'y', 'rho', 'p')}
    split['m'] = np.repeat(row['m']/repeat, repeat)
    original, duplicated = _measure(row), _measure(split)
    unweighted = _measure({key: split[key] for key in ('x', 'y', 'p')})
    originalRadius = original['directions']['parallelPlus']['radius']
    assert duplicated['directions']['parallelPlus']['radius'] == pytest.approx(originalRadius, abs=1.e-13)
    assert abs(unweighted['directions']['parallelPlus']['radius'] - originalRadius) > .0001
