"""Offline tests of the release shear layer and controlled reference inputs."""
from pathlib import Path
import re
import tarfile

import numpy as np
import pytest

from nd21_2d_reference import CASES, deckMetadata, inputs
from nd21_layer_setup import LAYER_INPUT, LAYER_SETUP, layerSetup


@pytest.fixture
def archives():
    path = Path(__file__).resolve().parents[2] / 'reports/spmhd/reference-survey-20261224'
    if not path.is_dir():
        pytest.skip('Pinned NDSPMHD v2.1 archives are unavailable')
    return path


def archiveText(path, member):
    with tarfile.open(path) as archive, archive.extractfile(member) as stream:
        return stream.read().decode()


def values(text):
    return dict(re.findall(r'(?m)^\s*(\w+)\s*=\s*(\S+)', text))


@pytest.mark.parametrize('case, spacing, variant', [
    ('kh32', 32, {}),
    ('kh64', 64, {}),
    ('kh96', 96, {}),
    ('kh256', 256, {}),
    ('kh64-half', 64, {'C_cour': '0.2'}),
    ('kh64-av2', 64, {'iavlim': '2'}),
    ('contact32', 32, {}),
    ('contact64', 64, {}),
    ('contact96', 96, {}),
    ('contact64-half', 64, {'C_cour': '0.2'}),
    ('contact96-nocond', 96, {'alphaumin': '0.0'}),
    ('kh96-weak', 96, {}),
    ('kh96-strong', 96, {}),
])
def test_layer_inputs_match_release_except_for_declared_controls(archives, case, spacing, variant):
    original = archiveText(archives / 'ndspmhd-examples-v2.1.tar.gz', f'ndspmhd-examples/{LAYER_INPUT}')
    deck = CASES[case]
    changed = values(inputs(original, deck))
    assert changed == dict(values(original), psep=str(1./spacing), tmax=str(6*.035), imhd='1', **variant)
    assert deck.name == deck.key == 'kh'
    assert deck.contact == case.startswith('contact')
    assert not deck.unseeded
    assert deck.layer and deck.evolvesRatio and deck.imagforce == 2
    np.testing.assert_array_equal(deck.times, np.arange(7)*.035)
    assert float(changed['tmax']) == deck.end == deck.times[-1]
    metadata = deckMetadata(deck)
    assert 'unseeded' not in metadata
    assert metadata['outerLayer']['Bx'] == deck.layerBx
    assert metadata['alphaUMin'] == float(changed['alphaumin'])
    assert metadata['iavlim'] == int(changed['iavlim'])
    if deck.contact:
        inner, outer = metadata['innerLayer'], metadata['outerLayer']
        assert inner['vx'] == outer['vx'] == 0.
        assert inner['pressure'] + .5*inner['Bx']**2 == outer['pressure'] + .5*outer['Bx']**2
        assert metadata['transverseSeed'] is None


def test_nominal_and_field_controls_keep_release_setup(archives):
    original = archiveText(archives / 'ndspmhd-v2.1.tar.gz', f'ndspmhd/src/{LAYER_SETUP}')
    nominal = CASES['kh64']
    assert layerSetup(original, contact=nominal.contact, bx=nominal.layerBx) == original
    fullResolution = CASES['kh256']
    assert layerSetup(original, contact=fullResolution.contact, bx=fullResolution.layerBx) == original
    for tag, field in [('weak', .05), ('strong', 1.)]:
        control = CASES[f'kh64-{tag}']
        assert control.layerBx == field
        _, patched = layerSetup(original, contact=control.contact, bx=control.layerBx).split('\n', 1)
        assert patched == original.replace('    Bfield(1,i) = 0.5\n', f'    Bfield(1,i) = {field}\n')


@pytest.mark.parametrize('seededCase', ['kh96', 'kh96-weak', 'kh96-strong'])
def test_unseeded_controls_only_remove_initial_transverse_perturbation(archives, seededCase):
    original = archiveText(archives / 'ndspmhd-v2.1.tar.gz', f'ndspmhd/src/{LAYER_SETUP}')
    inputText = archiveText(archives / 'ndspmhd-examples-v2.1.tar.gz', f'ndspmhd-examples/{LAYER_INPUT}')
    seeded = CASES[seededCase]
    unseeded = CASES[f'{seededCase}-unseeded']
    assert unseeded.unseeded
    assert deckMetadata(unseeded) == dict(deckMetadata(seeded), unseeded=True, transverseSeed=None)
    assert inputs(inputText, seeded) == inputs(inputText, unseeded)
    seededSource = layerSetup(original, contact=False, bx=seeded.layerBx)
    if seeded.layerBx != .5:
        seededSource = seededSource.split('\n', 1)[1]
    notice, patched = layerSetup(original, contact=False, bx=unseeded.layerBx, unseeded=True).split('\n', 1)
    assert 'without a transverse seed' in notice
    start = seededSource.index('       if (abs(x(2,i)-0.25).lt.0.025) then')
    stop = seededSource.index('       endif\n', start) + len('       endif\n')
    seed = seededSource[start:stop]
    assert seed.count('vel(2,i) = ') == 2
    assert patched == seededSource[:start] + seededSource[stop:]
    with pytest.raises(ValueError, match='Unexpected release transverse seed'):
        layerSetup(original.replace(seed, ''), contact=False, bx=unseeded.layerBx, unseeded=True)


def test_contact_preserves_release_lattice_and_reimposes_pressure_after_density(archives):
    original = archiveText(archives / 'ndspmhd-v2.1.tar.gz', f'ndspmhd/src/{LAYER_SETUP}')
    notice, patched = layerSetup(original, contact=True, bx=.5).split('\n', 1)
    assert 'pressure-balanced magnetic contact' in notice
    field = '    vel(:,i) = 0.\n    Bfield(1,i) = merge(1.5,0.5,abs(x(2,i)).lt.0.25)\n'
    pressure = 'merge(1.5,przero,abs(x(2,i)).lt.0.25)'
    lhs, rhs = patched.split('    call primitive2conservative\n')
    assert f'uu(i) = {pressure}/((gamma-1.)*dens(i))' in lhs
    assert f'uu(i) = {pressure}/((gamma - 1.)*rho(i))' in rhs
    assert patched.replace(field, '    Bfield(1,i) = 0.5\n').replace(pressure, 'przero') == original


def test_layer_source_patches_reject_unexpected_setup():
    source = ('    Bfield(1,i) = 0.5\n'
              '       uu(i) = przero/((gamma-1.)*dens(i))\n'
              '       uu(i) = przero/((gamma - 1.)*rho(i))\n')
    for line in source.splitlines(keepends=True):
        for broken in (source.replace(line, ''), source + line):
            with pytest.raises(ValueError, match='Unexpected release'):
                layerSetup(broken, contact=True, bx=.5)


def test_layer_inputs_reject_unexpected_release_control():
    text = (' psep = 0.00390625\n C_cour = 0.400\n tmax = 3.500\n tout = 0.035\n'
            ' idivbzero = 0\n imagforce = 2\n iavlim = 1\n alphaumin = 1.000\n imhd = 0\n')
    for control in text.splitlines(keepends=True):
        for broken in (text.replace(control, ''), text + control):
            with pytest.raises(ValueError, match=f'Unexpected original {control.split()[0]}'):
                inputs(broken, CASES['contact64-nocond'])
