"""Coordinate, field orientation and divergence checks for the sheet CT fixture."""
import numpy as np
import pytest

from nd21_2d_athena import athenaInput, checkSheetInitial, readGrid


@pytest.mark.parametrize('key, end, interval', [('sheet64', .5, .1), ('sheet64-long', 4., .5)])
def test_sheet_domain_and_outputs(key, end, interval):
    text = athenaInput(256, key)
    assert f'tlim = {end}\n' in text and f'dt = {interval}\n' in text
    assert 'variable = prim,b\n' in text and 'gamma = 1.66666667\n' in text
    for axis in (1, 2):
        assert f'x{axis}min = 0.0\n' in text and f'x{axis}max = 2.0\n' in text


def test_sheet_table_uses_physical_cell_spacing(tmp_path):
    n = 8
    x, y = np.meshgrid(*([(np.arange(n)+.5)*2./n]*2))
    zero = np.zeros_like(x)
    by = np.where((x >= .5) & (x <= 1.5), -1., 1.)
    columns = dict(x1v=x, x2v=y, rho=1.+zero, press=.1+zero, vel1=.1*np.sin(np.pi*y),
                   vel2=zero, vel3=zero, Bcc1=zero, Bcc2=by, Bcc3=zero, B1=zero, B2=by, B3=zero)
    table = tmp_path/'sheet.tab'

    def read():
        np.savetxt(table, np.column_stack([a.ravel() for a in columns.values()]),
                   header='Athena++ data at time=0.0 cycle=0 variables=prim,b\n'+' '.join(columns))
        return readGrid(table, n, faceFields=True, extent=(0., 2.))[2]

    row = read()
    checkSheetInitial(row)
    assert not row['divB'].any()
    with pytest.raises(ValueError, match='current sheet'):
        checkSheetInitial(dict(row, ByFace=-by))
    with pytest.raises(ValueError, match='Cartesian'):
        readGrid(table, n, faceFields=True)
    columns['B1'] = x
    row = read()
    assert np.all(row['divB'][:, :-1] == 1.)
    assert np.all(row['divB'][:, -1] == 1.-n)
