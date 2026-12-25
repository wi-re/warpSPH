import numpy as np
import pytest

from nd21_exact import TABLE_FIELDS, _deckStates, _validateTable, extract


@pytest.fixture
def table():
    deck = _deckStates(b'1 1\n20 1\n10 -10\n0 0\n0 0\n1.410474\n1.410474 1.410474\n0 0\n')
    gamma = 1.66666667
    fields = {field: states.repeat(2) for field, states in deck.items()}
    fields['By'][:] = 1.4105
    fields['u'] = fields['p'] / (fields['rho'] * (gamma - 1.))
    fields['x'] = [-0.5, 0., 0., 0.5]
    return np.stack([fields[field] for field in TABLE_FIELDS], axis=1), deck, gamma


def test_splash_table_keeps_jumps_and_native_field_units(table):
    values, deck, gamma = table
    profile = _validateTable(values, deck, gamma, 4)
    np.testing.assert_array_equal(profile['x'], [-0.5, 0., 0., 0.5])
    np.testing.assert_array_equal(profile['By'], [1.4105] * 4)
    values[:, TABLE_FIELDS.index('By')] /= np.sqrt(4. * np.pi)
    with pytest.raises(ValueError, match='far field By'):
        _validateTable(values, deck, gamma, 4)


def test_splash_table_requires_wave_pairs_and_valid_eos(table):
    values, deck, gamma = table
    values[2, 0] = 1e-4
    with pytest.raises(ValueError, match='both sides of each jump'):
        _validateTable(values, deck, gamma, 4)
    values[2, 0] = 0.
    values[2, TABLE_FIELDS.index('u')] *= 0.5
    with pytest.raises(ValueError, match='thermal state'):
        _validateTable(values, deck, gamma, 4)


def test_splash_rejects_unpinned_source(tmp_path):
    source = tmp_path / 'exact_mhdshock.f90'
    source.write_text('incorrect revision')
    with pytest.raises(ValueError, match='historical file'):
        extract('mshk3', source, tmp_path / 'mshk3.shk')
