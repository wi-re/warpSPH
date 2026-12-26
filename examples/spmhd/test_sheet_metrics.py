"""Synthetic CPU checks for the periodic current-sheet diagnostics."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nd21_2d_scores import gridError
from sheet_metrics import sheetDivergence, sheetGridMetrics, sheetMetrics, unitSquare


DECK = SimpleNamespace(sheet=True, gamma=1.66666667)


def test_sheet_divergence_separates_a_field_null_from_the_upstream_maximum():
    from nd21_2d_frames import divergence
    by = np.array([[1., 1.], [1.e-6, 1.]])
    trace = dict(time=np.array([0., .5]), h=np.full_like(by, .1), Bx=by*0., By=by, Bz=by*0.,
                 divB=np.array([[0., 0.], [-.001, .2]]))
    result = sheetDivergence(trace, divergence(trace), by**2)
    assert result == pytest.approx(dict(localPeak=100., time=.5, field=1.e-6, upstreamAtLocalPeak=.0001,
                                        upstreamPeak=.02, upstreamFinalMean=.01005))


def test_sheet_matrices_do_not_mix_nominal_and_stress_controls():
    from nd21_2d_reference import SHEET_STRESS_CASES
    from sheet_matrix import SHEETS, parseArgs

    required = ['--references', 'ref', '--exportRoot', 'cuda']
    original = parseArgs(required).cases
    stress = parseArgs([*required, '--stress']).cases
    assert len(original) == 12 and len(stress) == 5
    assert stress == SHEET_STRESS_CASES
    assert set(original).isdisjoint(stress) and set(original).union(stress) == set(SHEETS)
    assert parseArgs([*required, '--cases', 'sheet64-long-f2']).cases == ['sheet64-long-f2']
    with pytest.raises(SystemExit):
        parseArgs([*required, '--stress', '--cases', 'sheet64'])


def _primitive(x, y, bx, by):
    return dict(x=x, y=y, rho=np.ones_like(x), p=np.full_like(x, .1),
                u=np.full_like(x, .1/(DECK.gamma-1.)), vx=.1*np.sin(np.pi*y), vy=np.zeros_like(x),
                vz=np.zeros_like(x), Bx=bx, By=by, Bz=np.zeros_like(x), divB=np.zeros_like(x))


def test_twisted_ideal_advection_preserves_projected_flux_and_particle_labels():
    n = 32
    t = 2.
    x0, y = np.meshgrid((np.arange(n)+.5)*2/n, (np.arange(n)+.5)*2/n)
    x0, y = x0.ravel(), y.ravel()
    by = np.where((x0 >= .5) & (x0 <= 1.5), -1., 1.)
    bx = .1*np.pi*t*np.cos(np.pi*y)*by
    start = _primitive(x0, y, np.zeros_like(x0), by)
    end = _primitive((x0+.1*t*np.sin(np.pi*y)) % 2., y, bx, by)
    start['m'] = end['m'] = np.full_like(x0, 4./n**2)
    dumps = dict(time=np.array([0., t]), **{k: np.stack((v, end[k])) for k, v in start.items()})
    result = sheetMetrics(dumps, DECK, analysisNx=16)
    initial, final = (result['summary'][k] for k in ('initial', 'final'))
    assert initial['energy']['magnetic'] == 2.
    assert final['flux']['positive'] == 1.
    assert final['flux']['negativeMagnitude'] == 1.
    assert final['flux']['signed'] == 0.
    assert final['flux']['oppositeAdvectedSign'] == 0.
    assert final['flux']['oppositeInitialMaterialSign'] == 0.
    assert final['energy']['magneticLoss'] == pytest.approx(-(.1*np.pi*t)**2)
    assert final['fluxFunction']['measured'] == final['fluxFunction']['advected']
    assert all(v['potentialRange'] is not None for v in final['fluxFunction']['measured']['sheets'].values())
    json.dumps(result, allow_nan=False)


def _ctGrid(n=32):
    v = (np.arange(n)+.5)*2/n
    x, y = np.meshgrid(v, v)
    xi, yi = np.meshgrid(np.arange(n)*2/n, np.arange(n)*2/n)
    triangle = np.where(xi < .5, .5-xi, np.where(xi < 1.5, xi-.5, 2.5-xi))
    rows = []
    for eps in (0., .07):
        az = triangle + eps*np.sin(np.pi*xi)*np.sin(np.pi*yi)
        bx = (np.roll(az, -1, axis=0)-az)*(n/2)
        by = (az-np.roll(az, -1, axis=1))*(n/2)
        row = _primitive(x, y, .5*(bx+np.roll(bx, -1, axis=1)), .5*(by+np.roll(by, -1, axis=0)))
        row.update(BxFace=bx, ByFace=by)
        rows.append(row)
    return dict(nx=n, x=x, y=y, time=np.array([0., .5]),
                **{k: np.stack([row[k] for row in rows]) for k in rows[0] if k not in ('x', 'y')})


def test_native_ct_corner_reconstruction_separates_the_sheets():
    grid = _ctGrid()
    result = sheetGridMetrics(grid, DECK, analysisNx=16)
    initial, final = (result['summary'][k] for k in ('initial', 'final'))
    assert initial['flux']['nativeYFace']['positive'] == 1.
    assert initial['flux']['nativeYFace']['negativeMagnitude'] == 1.
    assert initial['flux']['oppositeInitialMaterialSign'] is None
    exact = final['fluxFunction']['nativeCT']
    assert exact['projectionRmsResidual'] < 2.e-14
    for side in ('left', 'right'):
        assert initial['fluxFunction']['nativeCT']['sheets'][side]['potentialRange'] == pytest.approx(0.)
        assert exact['sheets'][side]['potentialRange'] == pytest.approx(.14)
        assert exact['sheets'][side]['locationRange'] == pytest.approx(0.)
    assert final['energy']['transferResidual'] == pytest.approx(-final['energy']['magneticLoss'])
    json.dumps(result, allow_nan=False)


def test_sparse_projection_preserves_flux_and_energy():
    x, y = np.array([.25, .75]), np.array([.25, .75])
    row = _primitive(x, y, np.zeros(2), np.array([1., -1.]))
    row['m'] = np.full(2, 2.)
    result = sheetMetrics(dict(time=[0.], **{key: value[None, :] for key, value in row.items()}),
                          DECK, analysisNx=8)['summary']['final']
    assert result['fluxFunction'] == dict(measured=None, advected=None, reason='Empty CIC cell')
    assert result['flux']['positive'] == result['flux']['negativeMagnitude'] == 1.
    assert result['energy']['magnetic'] == 2.


def test_unit_square_uses_existing_grid_error_without_scaling_state():
    grid = _ctGrid()
    row = {key: (values[-1] if key not in ('x', 'y') else values)
           for key, values in grid.items() if key not in ('time', 'nx')}
    particles = {key: values.ravel() for key, values in row.items()}
    particles['m'] = particles['rho']*(2./grid['nx'])**2
    errors = gridError(unitSquare(particles), unitSquare(row))
    for values in errors.values():
        assert values['volumeMAE'] == pytest.approx(0.)
        assert values['coarseMAE'] == pytest.approx(0.)


def test_grid_comparison_retains_temporal_interpolation_brackets():
    from nd21_2d_athena import interpolateTargets
    from sheet_matrix import gridComparison

    grid = _ctGrid()
    grid.update(case='msheet', gamma=DECK.gamma, mu=1., divergenceOperator='faceCenteredCT',
                BzFace=np.zeros_like(grid['Bz']))
    times = np.array([0., .25, .5])
    fields = {key: data for key, data in grid.items()
              if isinstance(data, np.ndarray) and data.ndim == 3}
    grid.update(interpolateTargets(grid['time'], times, fields, gamma=DECK.gamma))
    dumps = dict(time=times, **{key: grid['target_'+key].reshape(len(times), -1)
                                for key in ('rho', 'p', 'vx', 'vy', 'Bx', 'By')})
    for key in ('x', 'y'):
        dumps[key] = np.broadcast_to(grid[key].ravel(), dumps['rho'].shape)
    dumps['m'] = dumps['rho']*(2./grid['nx'])**2
    deck = SimpleNamespace(sheet=True, name='msheet', gamma=DECK.gamma, end=.5, times=times)
    result = gridComparison(grid, deck, dumps, analysisNx=16)
    assert result['weights'] == [0., .5, 0.]
    assert result['brackets'] == [[0., 0.], [0., .5], [.5, .5]]
    assert len(result['metrics']['profiles']) == 2
    assert len(result['interpolatedMetrics']['profiles']) == 3
    assert result['interpolatedMetrics']['profiles'][1]['time'] == .25
    for row in result['matchedErrors']:
        for key in ('rho', 'p', 'vx', 'vy', 'Bx', 'By'):
            assert row[key]['volumeMAE'] == pytest.approx(0.)
            assert row[key]['coarseMAE'] == pytest.approx(0.)
