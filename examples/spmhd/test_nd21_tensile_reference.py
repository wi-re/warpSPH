"""Offline checks for the archived Alfvén pair and equilibrium controls."""
import pytest

from nd21_2d_reference import CASES, deckMetadata, inputs
from nd21_tensile_setup import equilibriumOptions


@pytest.mark.parametrize('case, force, end', [('mstable', 6, 5.), ('munstable', 3, 3.)])
def test_release_wave_input_and_metadata_are_preserved(case, force, end):
    deck = CASES[case]
    original = (f' psep = 0.036084375\n C_cour = .3\n tmax = {end}\n'
                f' tout = .100\n idivbzero = 0\n imagforce = {force}\n')
    assert deck.key == 'mstable'
    assert deck.wave and deck.evolvesRatio
    assert (deck.imagforce, deck.end) == (force, end)
    assert inputs(original, deck) == original
    assert deckMetadata(deck) == dict(name=case, psep=.036084375, end=end, interval=.1,
                                      courant=.3, cleaning=0)
    with pytest.raises(ValueError, match='imagforce'):
        inputs(original.replace(f'imagforce = {force}', 'imagforce = 2'), deck)


@pytest.mark.parametrize('force', [3, 6])
@pytest.mark.parametrize('beta, tag', [(10., '10'), (1., '1'), (.1, '01')])
@pytest.mark.parametrize('perturbed', [False, True])
def test_equilibrium_keeps_release_force_and_writes_run_local_setup(force, beta, tag, perturbed):
    lattice = 'perturbed' if perturbed else 'ordered'
    deck = CASES[f'eq{tag}-{lattice}-f{force}']
    release = CASES[deck.name]
    original = (f' psep = {release.psep}\n C_cour = .3\n tmax = {release.end}\n'
                f' tout = .100\n idivbzero = 0\n imagforce = {force}\n')
    assert (deck.imagforce, deck.equilibrium, deck.perturbed) == (force, beta, perturbed)
    assert inputs(original, deck) == original.replace(f'tmax = {release.end}', 'tmax = 0.3').replace(
        'tout = .100', 'tout = 0.01')
    pressureRatio, flag = equilibriumOptions(deck.equilibrium, deck.perturbed).split()
    assert float(pressureRatio) == beta
    assert flag == ('.true.' if perturbed else '.false.')


def test_matrix_uses_the_declared_configuration_only():
    import json
    from decks import configuration, settings
    from tensile_matrix import CASES_TO_RUN
    from validate_nd21_2d import checkConfiguration

    assert len(CASES_TO_RUN) == 16
    for case in CASES_TO_RUN:
        config = configuration(case)
        record = json.loads(json.dumps(settings(case, config)))
        checkConfiguration(record, CASES[case])
        assert config.imagforce == CASES[case].imagforce
        assert config.equilibriumBeta == CASES[case].equilibrium
        assert config.perturbed == CASES[case].perturbed
        if config.equilibriumBeta is None:
            assert 'equilibriumBeta' not in record['config'] and 'perturbed' not in record['config']
        record['config']['perturbed'] = not config.perturbed
        with pytest.raises(ValueError, match='controls'):
            checkConfiguration(record, CASES[case])
