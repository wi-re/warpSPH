import re

import numpy as np
import pytest

from nd21_2d_reference import CASES, ROTOR, deckMetadata, inputs
from nd21_blast_setup import BLAST_PAPER, blastSetup


@pytest.mark.parametrize(('case', 'resolution', 'courant'), [
    ('blast32', 32, .3),
    ('blast64', 64, .3),
    ('blast128', 128, .3),
    ('blast64-half', 64, .15),
])
def test_blast_deck_uses_paper_initial_conditions_and_rotor_controls(case, resolution, courant):
    deck = CASES[case]
    assert deck.blast and deck.key == 'mblast' and deck.path == ROTOR.path
    assert deck.gamma == 1.4 and deck.psep == 1./resolution
    assert deck.cleaning == 0 and deck.evolvesRatio and deck.imagforce == ROTOR.imagforce
    assert deck.courant == courant and deck.end == .02 and deck.interval == .002
    assert np.array_equal(deck.bounds, [[-.5, -.5], [.5, .5]])
    assert deckMetadata(deck)['initialConditions'] == BLAST_PAPER

    template = """psep = .005
C_cour = .300
tmax = .15
tout = .01
idivbzero = 0
imagforce = 6
gamma = 1.66666667
imhd = 1
alphaBmin = 1.
"""
    parsed = {key: float(value) for key, value in re.findall(r'(\w+) = (\S+)', inputs(template, deck))}
    assert parsed == dict(psep=1./resolution, C_cour=courant, tmax=.02, tout=.002, idivbzero=0,
                          imagforce=6, gamma=1.4, imhd=1, alphaBmin=1.)


def test_blast_setup_preserves_the_license_and_restart_hook():
    license = '! Release license\n'
    restart = '! use this routine to modify the dump upon code restart\nsubroutine modify_dump()\nend\n'
    source = license + '\n!! Rotor setup\nsubroutine setup\n! two dimensional mhd rotor problem\nend\n' + restart
    patched = blastSetup(source)
    assert patched.startswith(license) and patched.endswith(restart)
    assert patched.count('call primitive2conservative') == 1
    assert 'set_uniform_cartesian(2,psep,xmin,xmax)' in patched
    assert 'uu(i) = pressure/(gam1*rho(i))' in patched
    with pytest.raises(ValueError, match='Unexpected rotor setup source'):
        blastSetup(patched)
