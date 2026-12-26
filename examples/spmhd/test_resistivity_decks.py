"""Offline checks of NDSPMHD resistivity control inputs and reference reuse."""
from dataclasses import replace
from pathlib import Path
import re
import shutil

import pytest

import nd21_2d_reference as planar
import nd21_reference as shock
from decks import configuration, settings


MODES = [('off', 0., 0), ('fixed', .5, 0), ('s1', 0., 1), ('s2', 0., 2), ('s3', 0., 3)]


def controls(text):
    return dict(re.findall(r'(?m)^ *(\w+) *= *(\S+)', text))


@pytest.mark.parametrize('name,end,samples', [('mstable', 5., 51), ('jadvect', 1., 11), ('mshk3', .2, 21)])
@pytest.mark.parametrize('tag,minimum,switch', MODES)
def test_resistivity_control_matches_archived_setup(name, end, samples, tag, minimum, switch):
    case = f'{name}-ar-{tag}'
    baseline = configuration(name)
    config = configuration(case)
    assert config == replace(baseline, endTime=end, alphaBMin=minimum, iavlimB=switch)
    assert settings(case, config)['case'] == case

    if name == 'mshk3':
        deck = shock.SHOCKS[case]
        assert deck is shock.RYU
        text = ' psep = .001485\n tmax = .2\n alphaBmin = 0.000 ! original\n iavlimB = 2\n'
        changed = shock.inputs(text, case)
        assert shock.columns(deck) == shock.TRACE + shock.EXTRA
    else:
        deck, original = planar.CASES[case], planar.CASES[name]
        assert deck.path == original.path
        text = (f' psep = {original.psep}\n C_cour = {original.courant}\n'
                f' tmax = {original.end}\n tout = {original.interval}\n'
                f' idivbzero = {original.cleaning}\n imagforce = {original.imagforce}\n'
                ' alphaBmin = 0.000 ! original\n iavlimB = 0\n')
        changed = planar.inputs(text, deck)
        assert planar.traceColumns(deck) == planar.traceColumns(original)
        assert 'alphaBMin' not in planar.deckMetadata(original)
        assert 'iavlimB' not in planar.deckMetadata(original)
        assert planar.deckMetadata(deck)['alphaBMin'] == minimum
        assert planar.deckMetadata(deck)['iavlimB'] == switch
    assert len(deck.times) == samples
    assert deck.times[-1] == end
    assert ' ! original' in changed
    new, old = controls(changed), controls(text)
    assert {k: v for k, v in new.items() if k not in ('tmax', 'alphaBmin', 'iavlimB')} == {
        k: v for k, v in old.items() if k not in ('tmax', 'alphaBmin', 'iavlimB')}
    assert (float(new['tmax']), float(new['alphaBmin']), int(new['iavlimB'])) == (end, minimum, switch)


@pytest.mark.parametrize('text,key', [
    (' alphaBmin = 0.1\n iavlimB = 2\n', 'alphaBmin'),
    (' alphaBmin = 0\n iavlimB = 0\n', 'iavlimB'),
    (' alphaBmin = 0\n iavlimB = 2\n iavlimB = 2\n', 'iavlimB'),
])
def test_resistivity_control_requires_archived_input(text, key):
    with pytest.raises(ValueError, match=key):
        shock.inputs(text, 'mshk3-ar-fixed')


def reusableBuilds(tmp_path):
    previous, target = tmp_path/'previous', tmp_path/'target'
    casePath = Path('ndspmhd-examples/MHD/test4-2.5Dalfvenwave')
    for name in ('ndspmhd/Makefile', 'ndspmhd/src/Makefile', 'ndspmhd/src/evolve.f90',
                 'ndspmhd/src/ratesND_mhd.f90', casePath/'Makefile'):
        source = target / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(str(name))
    shutil.copytree(target, previous)
    for name in ('2DSPMHD', casePath/'2DSPMHD'):
        (previous / name).write_bytes(b'matching binary')
    (previous / 'build.log').write_text('build output')
    return previous, target, casePath


def test_reuse_keeps_provenance_and_can_be_reused_again(tmp_path):
    previous, target, casePath = reusableBuilds(tmp_path)
    nextTarget = tmp_path/'next'
    shutil.copytree(target, nextTarget)
    shock.reuseBinary(target, previous, casePath, '2DSPMHD')
    shock.reuseBinary(nextTarget, target, casePath, '2DSPMHD')
    for source, output in ((previous, target), (target, nextTarget)):
        assert (output / '2DSPMHD').read_bytes() == b'matching binary'
        assert (output / casePath / '2DSPMHD').read_bytes() == b'matching binary'
        assert (output / 'build.log').read_text() == 'build output'
        assert (output / 'binary-source.txt').read_text().strip() == str(source.resolve())


@pytest.mark.parametrize('name', ['evolve.f90', 'ratesND_mhd.f90'])
def test_reuse_rejects_different_recorder_or_rates(tmp_path, name):
    previous, target, casePath = reusableBuilds(tmp_path)
    (previous/'ndspmhd/src'/name).write_text('changed')
    with pytest.raises(ValueError, match=f'different frozen .*{name}'):
        shock.reuseBinary(target, previous, casePath, '2DSPMHD')
    assert not (target / '2DSPMHD').exists()


def test_reuse_rejects_binary_from_another_setup(tmp_path):
    previous, target, casePath = reusableBuilds(tmp_path)
    (previous / casePath / '2DSPMHD').unlink()
    with pytest.raises(ValueError, match='same .* setup'):
        shock.reuseBinary(target, previous, casePath, '2DSPMHD')


@pytest.mark.parametrize('options', [dict(perturb=True), dict(diagnosticHook=lambda _: None)])
def test_reuse_rejects_additional_source_changes(tmp_path, options):
    with pytest.raises(ValueError, match='without custom source hooks'):
        planar.build(tmp_path/'target', tmp_path, planar.WAVE, True, reuseBuild=tmp_path/'source', **options)


@pytest.mark.parametrize('switch', [2, 3])
@pytest.mark.parametrize('base,control', [('mstable', 'half'), ('mstable', 'coarse'), ('jadvect', 'half')])
def test_sensitivity_changes_just_the_requested_control(base, switch, control):
    case = f'{base}-ar-s{switch}'
    nominal = configuration(case)
    expected = (replace(nominal, courantFactor=.5*nominal.courantFactor) if control == 'half'
                else replace(nominal, psep=2.*nominal.psep))
    assert configuration(case+'-'+control) == expected
