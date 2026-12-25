"""Synthetic checks for the ideal-MHD jump diagnostic."""

import numpy as np
import pytest

from nd21_jump import PRIMITIVES, plateauMeans, shockJump, trackShock


def _exactStates(speed, mu):
    rho1, rho2 = 1., 2.
    u1, u2 = 4., 2.
    normalField = 1.
    tangentialB1 = np.array([1., -0.5])
    tangentialV1 = np.array([0.2, -0.3])
    j = rho1 * u1
    correction = normalField**2 / (mu * j)
    tangentialB2 = ((u1 - correction) / (u2 - correction)) * tangentialB1
    tangentialV2 = tangentialV1 + normalField * (tangentialB2 - tangentialB1) / (mu * j)
    p1 = 3.
    p2 = p1 + j * (u1 - u2) + (tangentialB1 @ tangentialB1 - tangentialB2 @ tangentialB2) / (2 * mu)
    return (dict(zip(PRIMITIVES, (rho1, p1, speed + u1, *tangentialV1, normalField, *tangentialB1))),
            dict(zip(PRIMITIVES, (rho2, p2, speed + u2, *tangentialV2, normalField, *tangentialB2))))


@pytest.mark.parametrize('speed', [-3., 5.])
def test_shock_frame_and_residual_signs(speed):
    up, down = _exactStates(speed, mu=2.)
    exact = shockJump(up, down, mu=2.)
    assert exact['speed'] == speed and exact['massFitted']
    assert max(map(abs, exact['residual'].values())) < 5e-15
    changed = dict(down, By=down['By'] + 0.125)
    perturbed = shockJump(up, changed, mu=2.)
    assert perturbed['residual']['inductionY'] == pytest.approx(0.25)
    assert perturbed['residual']['momentumY'] == pytest.approx(-0.0625)
    assert perturbed['transverseFieldError'] == pytest.approx((0.125, 0.))
    wrongSpeed = shockJump(up, down, mu=2., speed=speed + 0.25)
    assert not wrongSpeed['massFitted']
    assert wrongSpeed['residual']['mass'] == -0.25


def test_shock_speed_requires_density_jump():
    left, _ = _exactStates(-3., mu=1.)
    with pytest.raises(ValueError, match='density jump'):
        shockJump(left, left)
    assert shockJump(left, left, speed=-3.)['residual']['mass'] == 0.


def test_flat_windows_and_independent_density_front():
    x = np.array([-2., -1., 1., 2.])
    profile = dict(x=x, **{key: np.array([1., 1., 2., 2.]) for key in PRIMITIVES})
    mean, scatter = plateauMeans(profile, (-1.95, -1.05))
    assert mean['rho'] == 1. and scatter['rho'] == 0.
    with pytest.raises(ValueError, match='contained'):
        plateauMeans(profile, (-2.1, -1.))
    times = np.array([0., 1., 2.])
    locations = -0.1 + 0.25 * times
    positions = np.tile(x, (3, 1))
    densities = 4. + positions - locations[:, None]
    front = trackShock(times, positions, densities, (-2., 2.), 4.)
    assert front['speed'] == pytest.approx(0.25)
    np.testing.assert_allclose(front['position'], locations, rtol=0., atol=5e-16)
