"""Guard physical units, deposit and time matching across the two discretizations."""
import numpy as np
import pytest

from blast_matrix import BLASTS, measure
from nd21_2d_reference import CASES


def _grid():
    line = (np.arange(128)+.5)/128.-.5
    x, y = np.meshgrid(line, line)
    radius = np.hypot(x, y)
    p = np.stack((np.where(radius < .125, 100., 1.), np.where(radius < .3, 2., 1.)))
    zero = np.zeros_like(p)
    return dict(time=np.array([0., .02]), gamma=1.4, mu=1., x=x, y=y, rho=np.ones_like(p), p=p,
                Bx=zero+10., By=zero, Bz=zero, vx=zero, vy=zero, vz=zero)


def test_matching_volume_weights_and_heated_mass():
    assert set(BLASTS) == {'blast32', 'blast64', 'blast128', 'blast64-half'}
    deck = CASES['blast64']
    grid = _grid()
    metric = measure(grid, deck, grid=True)
    particles = {k: np.broadcast_to(v, grid['p'].shape).reshape(2, -1)
                 for k, v in grid.items() if np.ndim(v) >= 2}
    particles.update(time=grid['time'], m=particles['rho']/grid['x'].size)
    assert metric == measure(particles, deck)
    assert metric['thermalExcess'] == pytest.approx(metric['heated']/128**2*99./.4)
    assert metric['front']['anisotropy']['ratio'] == pytest.approx(1.)


@pytest.mark.parametrize('key', ['gamma', 'mu', 'p', 'vx', 'Bx', 'time'])
def test_incompatible_reference_rejected(key):
    grid = _grid()
    grid[key] = grid[key]+.1
    with pytest.raises(ValueError):
        measure(grid, CASES['blast64'], grid=True)
