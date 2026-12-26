"""Check Athena++ blast deck and table processing without running a solver."""

import numpy as np
import pytest

from nd21_2d_athena import athenaInput, checkBlastInitial, interpolateTargets, readGrid


def _sections(text):
    result = {}
    for section in text.strip().split('\n\n'):
        title, *assignments = section.splitlines()
        result[title.strip('<>')] = dict(line.split(' = ', 1) for line in assignments)
    return result


@pytest.mark.parametrize('n', (256, 512))
def test_stock_blast_deck_matches_initial_conditions(n):
    sections = _sections(athenaInput(n, 'blast'))
    assert sections['hydro']['gamma'] == '1.4'
    assert sections['meshblock'] == dict(nx1=str(n), nx2=str(n), nx3='1')
    for axis in range(1, 4):
        assert sections['mesh'][f'ix{axis}_bc'] == sections['mesh'][f'ox{axis}_bc'] == 'periodic'
        assert float(sections['mesh'][f'x{axis}min']) == -.5
        assert float(sections['mesh'][f'x{axis}max']) == .5
    assert {key: float(value) for key, value in sections['problem'].items()} == dict(
        radius=.125, ramp=0., pamb=1., prat=100., damb=1., drat=1.,
        b0=10., angle=0., x1_0=0., x2_0=0., x3_0=0.)
    assert sections['time']['tlim'] == '0.02'
    assert sections['time']['ncycle_out'] == '1'
    assert sections['output1']['dt'] == '0.002'
    assert sections['output1']['variable'] == 'prim,b'


def _initialGrid(nx):
    axis = -.5 + (np.arange(nx) + .5)/nx
    x, y = np.meshgrid(axis, axis)
    zero = np.zeros_like(x)
    field = 10. + zero
    return dict(x1v=x, x2v=y, rho=1. + zero, press=np.where(np.hypot(x, y) < .125, 100., 1.),
                vel1=zero, vel2=zero, vel3=zero, Bcc1=field, Bcc2=zero, Bcc3=zero,
                B1=field, B2=zero, B3=zero)


def _table(path, fields, time=0., step=0):
    np.savetxt(path, np.column_stack([array.ravel() for array in fields.values()]), fmt='%24.16e',
               header=f'Athena++ data at time={time:e} cycle={step} variables=prim,b\n' + ' '.join(fields))


def test_initial_grid_and_interpolation_use_blast_gamma(tmp_path):
    path = tmp_path/'initial.tab'
    fields = _initialGrid(16)
    _table(path, fields)
    step, time, row = readGrid(path, 16, gamma=1.4, faceFields=True)
    assert (step, time) == (0, 0.)
    checkBlastInitial(row)
    assert np.allclose(row['u'], row['p']/.4)
    with pytest.raises(ValueError, match='prescribed state'):
        checkBlastInitial(dict(row, p=1. + np.zeros_like(row['p'])))
    p = np.stack([row['p'], .5*row['p']])
    rho = np.stack([row['rho'], 2.*row['rho']])
    targets = interpolateTargets(np.array([0., .02]), np.array([.01, .02]), dict(p=p, rho=rho), gamma=1.4)
    assert np.allclose(targets['target_u'], targets['target_p']/(.4*targets['target_rho']))
    assert np.array_equal(targets['targetUpperWeight'], [.5, 0.])


def test_grid_uses_periodic_face_divergence(tmp_path):
    path = tmp_path/'face-fields.tab'
    fields = _initialGrid(8)
    x, y = fields['x1v'], fields['x2v']
    az = np.sin(2*np.pi*(x+2*y))
    bx = 10. + np.roll(az, -1, axis=0)-az
    by = az-np.roll(az, -1, axis=1)
    fields.update(B1=bx, B2=by, Bcc1=.5*(bx+np.roll(bx, -1, axis=1)),
                  Bcc2=.5*(by+np.roll(by, -1, axis=0)))
    _table(path, fields, time=.02, step=12)
    step, time, row = readGrid(path, 8, gamma=1.4, faceFields=True)
    assert (step, time) == (12, .02)
    assert np.max(np.abs(row['divB'])) < 5.e-14
    assert np.max(np.abs(readGrid(path, 8)[2]['divB'])) > 1.
    del fields['B1']
    _table(path, fields)
    with pytest.raises(ValueError, match='Missing Athena'):
        readGrid(path, 8, faceFields=True)


def test_default_vortex_deck_is_preserved():
    sections = _sections(athenaInput(128))
    assert sections['job']['problem_id'] == 'morstang'
    assert sections['time']['tlim'] == '0.5'
    assert sections['time']['cfl_number'] == '0.4'
    assert sections['output1']['variable'] == 'prim'
    assert sections['hydro']['gamma'] == '1.66666667'
