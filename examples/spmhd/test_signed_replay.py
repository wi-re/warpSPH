"""Synthetic validation of pooled signed error and replay phase separation."""

import json
from math import sqrt

import numpy as np
import pytest

from signed_replay import SignedReplay


def test_physical_rows_pool_particles_and_clocks_separately():
    stats = SignedReplay({})
    stats.add(0, {'rho': np.array([1., 4.])}, {'rho': np.array([2., 2.])})
    stats.add(1, {'rho': np.array([3., 7.])}, {'rho': np.array([2., 2.])})
    stats.add(2, {'rho': np.array([2., 1.]), 'time': 1.}, {'rho': np.array([1., 2.]), 'time': 1.})
    stats.add(3, {'rho': np.array([3., -2.]), 'time': 2.5}, {'rho': np.array([3., -4.]), 'time': 2.})
    phases = stats.summary()['phases']
    assert phases['initialization']['fields']['rho']['signedMean'] == .5
    assert phases['bootstrap']['fields']['rho']['signedMean'] == 3.
    physical = phases['physical']
    assert (physical['firstStep'], physical['lastStep'], physical['steps']) == (2, 3, 2)
    rho = physical['fields']['rho']
    assert rho['samples'] == 4
    assert rho['signedCounts'] == dict(positive=2, negative=1, zero=1)
    assert rho['rms'] == pytest.approx(sqrt(1.5))
    assert rho['signedMean'] == .5 and rho['mae'] == 1.
    assert rho['normalizedMean'] == pytest.approx(.5/sqrt(7.5))
    assert rho['normalizedMAE'] == pytest.approx(1./sqrt(7.5))
    assert rho['multiplicativeBias'] == pytest.approx(-.3)
    time = physical['fields']['time']
    assert time['samples'] == 2
    assert time['signedCounts'] == dict(positive=1, negative=0, zero=1)
    assert time['signedMean'] == .25
    assert time['multiplicativeBias'] == .2


def test_signed_periodic_error_and_zero_reference_scale():
    stats = SignedReplay({'x': 2., 'y': 1.})
    epsilon = 2.**-50
    stats.add(2, {'x': np.array([-.95, .95, epsilon]), 'y': np.array([-.49]), 'dt': 1.},
              {'x': np.array([.95, -.95, 0.]), 'y': np.array([.49]), 'dt': 0.})
    report = stats.summary()
    fields = report['phases']['physical']['fields']
    assert fields['x']['signedCounts'] == dict(positive=2, negative=1, zero=0)
    assert fields['x']['signedMean'] == pytest.approx(epsilon/3, abs=0.)
    assert fields['x']['mae'] == pytest.approx((.2+epsilon)/3)
    assert fields['x']['multiplicativeBias'] == pytest.approx(.19/(2*.95**2))
    assert fields['y']['signedMean'] == pytest.approx(.02)
    assert fields['dt']['normalizedMean'] is None
    assert fields['dt']['normalizedMAE'] is None
    assert fields['dt']['multiplicativeBias'] is None
    assert report['phases']['bootstrap']['fields'] == {}
    json.dumps(report, allow_nan=False)
