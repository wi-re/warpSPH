"""Focused tests for the local Phantom seed runtime overrides."""
import pytest

from phantom_reference import readRuntimeOptions
from phantom_seed_setup import seedRuntimeDeck, seedRuntimeOptions


@pytest.mark.parametrize(('sigma', 'expected'), [(None, 0.), (0., 1.e-30), (1., 1.)])
@pytest.mark.parametrize('courant', [.3, .15])
def test_seed_runtime_deck(tmp_path, sigma, expected, courant):
    options = seedRuntimeOptions(sigma, courant)
    source = '  alphaBmax = 1 ! Legacy archived assignment\n'
    source += ''.join(f'  {key} = 5 ! Archived comment\n' for key in options)
    path = tmp_path/'wave16.in'
    output = seedRuntimeDeck(source, options)
    path.write_text(output)
    parsed = {key: float(value) for key, value in readRuntimeOptions(path).items()}
    assert parsed == dict(options, alphaBmax=1.)
    assert parsed['psidecayfac'] == expected
    assert parsed['C_cour'] == courant
    assert parsed['nfulldump'] == 1.
    assert all(parsed[key] == 0. for key in ('alpha', 'alphamax', 'alphau', 'alphaB', 'beta'))
    assert output.count('! Archived comment') == len(options)


@pytest.mark.parametrize('source', ['  alphaBmax = 1\n', '  alphaB = 1\n  alphaB = 0\n'])
def test_seed_runtime_requires_unique_assignment(source):
    with pytest.raises(ValueError, match='Expected one archived assignment for alphaB'):
        seedRuntimeDeck(source, dict(alphaB=0.))
