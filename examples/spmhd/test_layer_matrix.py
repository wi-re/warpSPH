"""Reject unmatched grid, seed, field and clock controls in the shear comparison."""
import numpy as np
import pytest

from layer_matrix import gridCase, gridComparison
from nd21_2d_athena import athenaInput, interpolateTargets
from nd21_2d_reference import CASES


def grid(deck, n=64):
    axis = (np.arange(n)+.5)/n-.5
    x, y = np.meshgrid(axis, axis)
    mid = np.abs(y) < .25
    pulse = .025*np.sin(2.*3.1415926536*(x+.5)*6.)
    line = np.where(np.abs(np.abs(y)-.25) < .025, np.where(y < 0., pulse, -pulse), 0.)
    fields = dict(rho=np.where(mid, 2., 1.), vx=np.where(mid, -.5, .5), vy=line, p=2.5+0.*x,
                  Bx=deck.layerBx+0.*x, BxFace=deck.layerBx+0.*x)
    fields.update({k: np.zeros_like(x) for k in ('By','Bz','ByFace','BzFace','vz')})
    times = deck.times
    series = {key: np.broadcast_to(v, (len(times), n, n)).copy() for key, v in fields.items()}
    return dict(nx=n, x=x, y=y, case='kh', divergenceOperator='faceCenteredCT', time=times, gamma=deck.gamma,
                mu=1., **series, **interpolateTargets(times, times, series, gamma=deck.gamma))


def samples(data):
    n = data['nx']
    rows = {k: data[k].reshape(len(data['time']), -1) for k in ('p','vx','vy','Bx','By','rho')}
    rows.update(m=rows['rho']/n**2)
    for k in ('x','y'):
        rows[k] = np.broadcast_to(data[k].ravel(), rows['rho'].shape)
    return rows


@pytest.mark.parametrize('case', ['kh32', 'kh96-weak', 'kh64-strong', 'kh64-av2', 'kh64-half'])
def test_grid_uses_matching_field_and_seed(case):
    deck = CASES[case]
    text = athenaInput(128, gridCase(deck))
    assert 'iprob = 1' in text and f'b0 = {deck.layerBx}' in text and 'variable = prim,b' in text
    data = grid(deck)
    result = gridComparison(data, deck, samples(data))
    assert result['modeHistory']['summary']['mode']['combined']['finalOverInitial'] == pytest.approx(1.)
    for field in result['endpointErrors'].values():
        assert field['volumeMAE'] == pytest.approx(0.)
    with pytest.raises(ValueError):
        gridCase(CASES['contact64'])
    with pytest.raises(ValueError):
        gridCase(CASES['kh96-unseeded'])


@pytest.mark.parametrize('key', ['BxFace', 'vx', 'vy', 'targetTime', 'mu', 'p'])
def test_incompatible_grid_rejected(key):
    deck = CASES['kh64']
    data = grid(deck)
    data[key] = data[key] + .01
    with pytest.raises(ValueError):
        gridComparison(data, deck, samples(data))
