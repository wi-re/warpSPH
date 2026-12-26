"""Check periodic transport diagnostics against prescribed output snapshots."""

import numpy as np

from nd21_2d_reference import LOOP
from nd21_loop_scores import loopProfiles


def test_loop_profiles_follow_periodic_crossings():
    points = np.array([[-.2, 0.], [.2, 0.], [0., -.1], [0., .1], [.5, .4]])
    velocity = np.array([2., 1.])
    time = np.array([0., .45, 1.])
    lo, hi = LOOP.bounds
    position = (points[None, :, :] + time[:, None, None]*velocity - lo) % (hi-lo) + lo
    initialField = np.array([1., -1., 1., -1., 0.]) * 1.e-3
    bx = np.stack([initialField, initialField, .8*initialField])
    units = np.ones_like(bx)
    null = np.zeros_like(bx)
    result = loopProfiles(dict(time=time, x=position[:, :, 0], y=position[:, :, 1], m=units, rho=units,
                               Bx=bx, By=null, Bz=null, h=.2*units, divB=null), LOOP)

    for profile in result:
        assert profile['advectionRMS'] < 1.e-15
        assert profile['centroidDrift'] < 1.e-15
        assert profile['magneticFractionOutside'] == profile['divergenceRMS'] == 0.
        np.testing.assert_allclose(profile['principalWidths'], [.1/np.sqrt(2.), .2/np.sqrt(2.)])
        np.testing.assert_allclose(profile['aspectRatio'], 2.)
    np.testing.assert_allclose([p['magneticEnergyChange'] for p in result], [0., 0., -.36])
    np.testing.assert_allclose([p['relativeFieldRMS'] for p in result], [0., 0., .2])
