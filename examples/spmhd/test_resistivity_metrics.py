import json

import numpy as np
import pytest

from nd21_2d_reference import LOOP
from nd21_exact import TABLE_FIELDS
from nd21_jump import PRIMITIVES
from nd21_reference import RYU
from nd21_riemann import validate
from resistivity_metrics import RYU_SPEED, RYU_STATES, resistivityMetrics


def _dumps(time, x, *, y=None):
    shape = (len(time), len(x))
    data = {key: np.ones(shape) for key in ('m', 'h', 'rho', 'p', 'u')}
    data.update({key: np.zeros(shape) for key in ('vx', 'vy', 'vz', 'Bx', 'By', 'Bz', 'alphaB', 'divB')})
    data.update(time=np.array(time), x=np.tile(x, (len(time), 1)))
    if y is not None:
        data['y'] = np.tile(y, (len(time), 1))
    return data


def test_pinned_riemann_table_satisfies_jump_and_integral_balances():
    ideal = dict(zip(PRIMITIVES, np.repeat(RYU_STATES.T, 2, axis=1), strict=True))
    ideal['x'] = np.r_[-.5, np.repeat(RYU_SPEED*RYU.end, 2), .5]
    ideal['u'] = ideal['p']/((RYU.gamma-1.)*ideal['rho'])
    farField = {k: ideal[k][[0, -1]] for k in PRIMITIVES}
    result = validate(np.stack([ideal[k] for k in TABLE_FIELDS], axis=1), farField,
                      case=RYU.name, time=RYU.end, gamma=RYU.gamma)
    assert result['maxJumpResidual'] < 1.e-10
    assert result['maxConservationResidual'] < 1.e-10


def test_shock_and_contact_widths_from_linear_transitions():
    x = np.linspace(-.5, .5, 4001)
    data = _dumps((0., .01, RYU.end), x)
    data['h'].fill(.001)
    del data['divB']
    data['kind'] = np.zeros_like(data['x'])
    data['kind'][:, 0] = 1
    data['alphaB'][:, 0] = 7.
    data['alphaB'][-1, 1:] = .2
    for i, t in enumerate(data['time']):
        widths = np.clip(.5 + (x[:, None] - t*RYU_SPEED)/.01, 0., 1.)
        primitives = RYU_STATES[0] + widths @ np.diff(RYU_STATES, axis=0)
        for index, key in enumerate(PRIMITIVES):
            data[key][i] = primitives[:, index]
        data['u'][i] = data['p'][i]/((RYU.gamma-1.)*data['rho'][i])
    report = resistivityMetrics('mshk3', data)
    initial, early, last = report['history']
    assert report['final'] is last
    assert initial['fronts'] == {}
    assert early['fronts']['contact']['densityWidth'] is None
    assert last['maxNormalFieldError'] == 0.
    assert last['divergenceRMS'] is None
    assert last['alphaB']['max'] == .2
    assert last['idealBoundaryWork'] == pytest.approx(.3187819169057568)
    for name in ('leftFast', 'contact', 'rightFast'):
        front = last['fronts'][name]
        assert front['densityWidth']['width'] == pytest.approx(.008)
        assert front['densityWidth']['widthOverH'] == pytest.approx(8.)
        assert front['densityWidth']['positionError'] == pytest.approx(0.)
        assert max(abs(v) for v in front['plateaus']['fluxResidual'].values()) < 1.e-10
    assert last['fronts']['contact']['transverseFieldWidth'] is None
    assert last['fronts']['leftRotational']['transverseFieldWidth']['width'] == pytest.approx(.008)
    json.dumps(report, allow_nan=False)


def test_wave_distinguishes_amplitude_loss_from_phase_error():
    data = _dumps((0., 5.), np.linspace(0., 1., 32), y=np.linspace(0., 1., 32))
    axisX = np.sqrt(.75)
    theta = 2.*np.pi*(axisX*data['x'] + .5*data['y'] + data['time'][:, None])
    theta[-1] += .3
    amplitude = np.array([[.1], [.08]])
    data['vx'] = -.5*amplitude*np.sin(theta)
    data['vy'] = axisX*amplitude*np.sin(theta)
    data['vz'] = amplitude*np.cos(theta)
    data['Bx'], data['By'], data['Bz'] = axisX+data['vx'], .5+data['vy'], data['vz']
    final = resistivityMetrics('mstable', data)['final']
    assert final['wave']['field']['amplitudeRetention'] == pytest.approx(.8)
    assert final['wave']['field']['phaseRadians'] == pytest.approx(.3)
    assert final['wave']['field']['scatter'] < 1.e-14
    assert final['divergenceRMS'] == 0.


def test_loop_tracks_periodic_advection_and_magnetic_decay():
    data = _dumps((0., .45, 1.), [-.2, .2, 0., 0.], y=[0., 0., -.1, .1])
    lower, upper = LOOP.bounds
    for j, key in enumerate(('x', 'y')):
        data[key] = ((data[key] + data['time'][:, None]*(2.-j) - lower[j])
                     % (upper[j]-lower[j]) + lower[j])
    data['Bx'][:] = np.array([1., -1., 1., -1.])*1.e-3
    data['Bx'][1] *= .8
    data['Bx'][-1] = 0.
    initial, advected, vanished = resistivityMetrics('jadvect', data)['history']
    assert initial['magneticEnergyRetention'] == 1.
    assert advected['magneticEnergyRetention'] == pytest.approx(.64)
    assert advected['loop']['relativeFieldRMS'] == pytest.approx(.2)
    assert advected['loop']['advectionRMS'] < 1.e-15
    assert vanished['magneticEnergyRetention'] == 0.
    assert vanished['loop'] is None
    assert vanished['divergenceRMS'] is None


@pytest.mark.parametrize('mode,expected', [(1, [5., 3.]), (2, [10., 6.]), (3, [0., 3.])])
def test_initial_switch_reconstruction_uses_release_curl_and_local_compression(mode, expected):
    from resistivity_metrics import initialSource

    d = dict(kind=np.array([[0, 0, 1]]), curlX=np.array([[0., 6., 0.]]),
             curlY=np.zeros((1, 3)), curlZ=np.zeros((1, 3)), divB=np.array([[1., .1, 0.]]))
    trace = dict(rho=np.full((1, 3), 4.), drho=np.array([[-1., 6., 0.]]),
                 alphaB=np.zeros((1, 3)), dalphaB=np.array([[*expected, 99.]]))
    result = initialSource(d, trace, mode)
    assert result['maxReconstructionError'] == 0.
    assert result['maxCompression'] == 1.5 and result['peakRate'] == max(expected)
