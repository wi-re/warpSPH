from pathlib import Path

import numpy as np
import pytest

from nd21_exact import DECK_FIELDS, TABLE_FIELDS
from nd21_riemann import _conservedAndFlux, validate


def test_ideal_mhd_conserved_state_and_flux():
    profile = dict(rho=2., p=3., u=4., vx=5., vy=6., vz=7., Bx=8., By=9., Bz=10.)
    conserved, flux = _conservedAndFlux(profile)
    np.testing.assert_array_equal(conserved, [2., 10., 12., 14., 9., 10., 240.5])
    np.testing.assert_array_equal(flux, [10., 111.5, -12., -10., -3., -6., 518.])


@pytest.mark.parametrize('case', ('mshk3', 'mshk7'))
def test_released_deck_riemann_profile_and_jump_gate(case):
    path = Path(__file__).resolve().parents[2] / 'reports/spmhd/nd21-inflow' / case / 'riemann.npz'
    if not path.exists():
        pytest.skip('Run nd21_riemann.py with pinned SPLASH files and the released deck to retain this profile')
    with np.load(path) as run:
        table = np.stack([run[key] for key in TABLE_FIELDS], axis=1)
        states = {field: run[field][[0, -1]] for field in DECK_FIELDS}
        controls = dict(case=case, time=float(run['time']), gamma=float(run['gamma']))
        checked = validate(table, states, **controls)
        np.testing.assert_array_equal(checked['jumpLocations'], run['jumpLocations'])
        np.testing.assert_allclose(checked['jumpResidual'], run['jumpResidual'], rtol=0., atol=1e-13)
        np.testing.assert_allclose(checked['conservationResidual'], run['conservationResidual'], rtol=0., atol=1e-13)

    # Translate the leading shock slightly while leaving both adjacent states
    # and the repeated position intact. The jump must violate conservation.
    jump = np.flatnonzero(table[:-1, 0] == checked['jumpLocations'][0])[0]
    table[jump:jump + 2, 0] += 1e-4
    with pytest.raises(ValueError, match='jump residual'):
        validate(table, states, **controls)


def test_toth_fan_guard():
    path = Path(__file__).resolve().parents[2] / 'reports/spmhd/nd21-inflow/mshk7/riemann.npz'
    if not path.exists():
        pytest.skip('Tóth reference profile has not been generated')
    with np.load(path) as run:
        table = np.stack([run[key] for key in TABLE_FIELDS], axis=1)
        states = {field: run[field][[0, -1]] for field in DECK_FIELDS}
        controls = dict(case='mshk7', time=float(run['time']), gamma=float(run['gamma']))
        xmin, xmax = run['fanBounds']
    fan = (table[:, 0] > xmin) & (table[:, 0] < xmax)
    table[fan, TABLE_FIELDS.index('vx')] += 1e-6
    with pytest.raises(ValueError, match='fan residual'):
        validate(table, states, **controls)
