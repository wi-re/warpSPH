"""Offline checks for the force-free controls on the pinned Alfvén lattice."""
from pathlib import Path
import re
import tarfile

import numpy as np
import pytest

from nd21_2d_reference import CASES, WAVE, deckMetadata, inputs
from nd21_ohmic_setup import OHMIC_SETUP, ohmicInputControls, ohmicSetup


@pytest.fixture(scope='module')
def releaseWave():
    root = Path(__file__).resolve().parents[2] / 'reports/spmhd/reference-survey-20261224'
    entries = {
        'ndspmhd-v2.1.tar.gz': f'ndspmhd/src/{OHMIC_SETUP}',
        'ndspmhd-examples-v2.1.tar.gz': str(WAVE.path / 'mstable.in'),
    }
    if not all((root / name).is_file() for name in entries):
        pytest.skip('Pinned NDSPMHD v2.1 archives are unavailable')
    text = []
    for name, path in entries.items():
        with tarfile.open(root / name) as archive, archive.extractfile(path) as stream:
            text.append(stream.read().decode())
    return tuple(text)


def values(text):
    return {key: float(value) if value not in ('T', 'F') else value
            for key, value in re.findall(r'(?m)^\s*(\w+)\s*=\s*(\S+)', text)}


@pytest.mark.parametrize('name, nx, eta, courant', [
    (f'ohmic{nx}-{tag}', nx, eta, .3)
    for nx in (16, 32, 64) for tag, eta in (('off', 0.), ('low', .001), ('high', .003))
] + [
    ('ohmic32-high-half', 32, .003, .15),
    ('ohmic64-high-half', 64, .003, .15),
])
def test_ohmic_inputs_only_change_resolution_clock_and_physical_resistivity(releaseWave, name, nx, eta, courant):
    _, original = releaseWave
    deck = CASES[name]
    scale = WAVE.psep*32/nx
    expect = dict(values(original), psep=scale, tmax=2., C_cour=courant)
    if eta > 0.:
        expect.update(iresist=1, etamhd=eta)
    assert values(inputs(original, deck)) == expect
    assert deck.name == deck.key == 'mstable'
    assert deck.wave and deck.evolvesRatio and deck.imagforce == 6
    assert deck.ohmicEta == eta
    np.testing.assert_array_equal(deck.times, np.arange(21)*.1)
    assert deck.end == deck.times[-1]
    record = deckMetadata(deck)
    assert record['ohmicEta'] == eta
    assert record['iresist'] == expect['iresist']
    assert record['etamhd'] == expect['etamhd']
    assert record['alphaBMin'] == record['iavlimB'] == 0
    assert 'ohmicEta' not in deckMetadata(WAVE)


def test_force_free_source_only_removes_velocity_and_guide_field(releaseWave):
    original, _ = releaseWave
    notice, patched = ohmicSetup(original).split('\n', 1)
    assert 'force-free Ohmic diffusion' in notice
    assert patched == (original.replace(' vperp0 = 0.1\n', ' vperp0 = 0.0\n')
                       .replace(' vz0 = 0.1\n', ' vz0 = 0.0\n')
                       .replace(' bparallel = 1.0\n', ' bparallel = 0.0\n'))


def test_ohmic_setup_requires_unique_release_source_markers():
    original = ' vperp0 = 0.1\n vz0 = 0.1\n bparallel = 1.0\n'
    for line in original.splitlines(keepends=True):
        for broken in (original.replace(line, ''), original + line):
            with pytest.raises(ValueError, match='Unexpected release Alfvén setup'):
                ohmicSetup(broken)


def test_ohmic_inputs_guard_dormant_resistivity_options():
    original = (
        ' psep = 0.036084375\n C_cour = .300\n tmax = 5.000\n tout = 0.100\n'
        ' idivbzero = 0\n imagforce = 6\n imhd = 1\n alphaBmin = 0.0\n iavlimB = 0\n'
        ' iresist = 0\n etamhd = .800\n'
    )
    for line in original.splitlines(keepends=True)[-5:]:
        for broken in (original.replace(line, ''), original + line):
            with pytest.raises(ValueError, match=f'Unexpected original {line.split()[0]}'):
                inputs(broken, CASES['ohmic32-off'])


@pytest.mark.parametrize('eta', [-.001, float('inf'), float('nan')])
def test_ohmic_diffusivity_requires_a_finite_nonnegative_value(eta):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        ohmicInputControls(eta)
