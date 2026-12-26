"""Offline checks for Gardiner–Stone initial conditions on the release rotor deck."""
from pathlib import Path
import re
import tarfile

import numpy as np
import pytest

from nd21_2d_reference import CASES, ROTOR, deckMetadata, inputs
from nd21_sheet_setup import SHEET_PAPER, SHEET_SETUP, sheetSetup


@pytest.fixture(scope='module')
def releaseRotor():
    root = Path(__file__).resolve().parents[2] / 'reports/spmhd/reference-survey-20261224'
    source = root / 'ndspmhd-v2.1.tar.gz'
    examples = root / 'ndspmhd-examples-v2.1.tar.gz'
    if not source.is_file() or not examples.is_file():
        pytest.skip('Pinned NDSPMHD v2.1 archives are unavailable')
    with tarfile.open(source) as archive, archive.extractfile(f'ndspmhd/src/{SHEET_SETUP}') as stream:
        setup = stream.read().decode()
    with tarfile.open(examples) as archive, archive.extractfile(str(ROTOR.path / 'mrotor.in')) as stream:
        deck = stream.read().decode()
    return setup, deck


def tokens(text):
    return dict(re.findall(r'(?m)^\s*(\w+)\s*=\s*(\S+)', text))


@pytest.mark.parametrize('case, nx, end, interval, variants', [
    ('sheet32', 32, .5, .1, {}),
    ('sheet64', 64, .5, .1, {}),
    ('sheet128', 128, .5, .1, {}),
    ('sheet256', 256, .5, .1, {}),
    ('sheet128-long', 128, 4., .5, {}),
    ('sheet64-long-noar', 64, 4., .5, {'alphaBmin': '0.0'}),
    ('sheet64-long-noar-half', 64, 4., .5, {'alphaBmin': '0.0', 'C_cour': '0.15'}),
    ('sheet128-long-noar', 128, 4., .5, {'alphaBmin': '0.0'}),
    ('sheet64-half', 64, .5, .1, {'C_cour': '0.15'}),
    ('sheet32-long', 32, 4., .5, {}),
    ('sheet64-long', 64, 4., .5, {}),
    ('sheet64-noar', 64, .5, .1, {'alphaBmin': '0.0'}),
])
def test_sheet_input_keeps_rotor_numerical_controls(releaseRotor, case, nx, end, interval, variants):
    _, original = releaseRotor
    deck = CASES[case]
    changed = tokens(inputs(original, deck))
    expected = dict(tokens(original), psep=str(2./nx), tmax=str(end), tout=str(interval), **variants)
    assert changed == expected
    assert deck.name == deck.key == 'msheet'
    assert deck.sheet and deck.evolvesRatio and deck.path == ROTOR.path
    assert deck.gamma == ROTOR.gamma == float(changed['gamma'])
    assert deck.imagforce == 6
    np.testing.assert_array_equal(deck.bounds, [[0., 0.], [2., 2.]])
    np.testing.assert_array_equal(deck.times, np.arange(round(end/interval)+1)*interval)
    assert deck.end == deck.times[-1]
    record = deckMetadata(deck)
    assert record['initialConditions'] == SHEET_PAPER
    assert record['numericalDeck'] == 'NDSPMHD v2.1 mrotor'
    assert record['alphaBMin'] == float(changed['alphaBmin'])
    assert record['alphaUMin'] == float(changed['alphaumin'])
    assert record['iavlim'] == int(changed['iavlim'])
    assert record['iresist'] == int(changed['iresist']) == 0


def test_sheet_setup_retains_release_license_and_restart_hook(releaseRotor):
    original, _ = releaseRotor
    patched = sheetSetup(original)
    license = original.split('\n!!', 1)[0]
    assert patched.startswith(license)
    stop = '! use this routine to modify the dump upon code restart'
    assert patched.split(stop, 1)[1] == original.split(stop, 1)[1]
    assert patched.index(' ibound = 3\n') < patched.index(' call set_uniform_cartesian(2,psep,xmin,xmax,fill=.true.)')
    assert ' vel(1,i) = seed_speed*sin(pi*x(2,i))' in patched
    assert ' Bfield(2,i) = merge(-upstream_field,upstream_field,x(1,i) >= 0.5 .and. x(1,i) <= 1.5)' in patched
    assert ' call primitive2conservative\n uu(1:npart) = gas_pressure/(gam1*rho(1:npart))' in patched
    assert 'two dimensional mhd rotor problem' not in patched


def test_sheet_setup_rejects_unknown_source():
    with pytest.raises(ValueError, match='Unexpected rotor setup'):
        sheetSetup('subroutine setup\nend subroutine setup\n')
