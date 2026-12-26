"""Offline checks of the Phantom validation gates and report structure."""
import json

import numpy as np
import pytest

import validate_phantom as validator
from decks import configuration, settings


@pytest.fixture
def wave(tmp_path, monkeypatch):
    config = configuration('fast16')
    time = np.arange(11)*.05
    steps = np.arange(len(time))
    shape = (len(time), 2)
    native = {key: np.zeros(shape) for key in (*validator.FIELDS, *validator.FORCE_DIVERGENCE, 'divB')}
    clock = dict(time=time, dt=np.full(len(time), .05), dtCourant=np.full(len(time), .051),
                 dtForce=np.full(len(time), .3))
    native.update(clock)
    native['x'][:] = -.2, .1
    for key, value in (('rho', 1.), ('h', .17), ('m', .0046875), ('u', .9), ('By', 1.5),
                       ('ByOverRho', 1.5), ('Bx', 1.), ('BxOverRho', 1.), ('gradh', 1.)):
        native[key][:] = value
    native['p'] = (config.gamma-1.)*native['rho']*native['u']
    box = np.array([config.xmin, config.xmax])
    public = [dict(validator._snapshot(native, step, box, config.gamma),
                   small=False, mass=.0046875, hfact=config.hfact) for step in steps]
    for step, snapshot in enumerate(public):
        snapshot['B'] = np.column_stack([native[key][step] for key in validator.MAGNETIC])
    monkeypatch.setattr(validator, '_readReference', lambda *args: (
        native, public, steps, ['audited']*11, True, None))
    reference = tmp_path/'reference'
    reference.mkdir()
    (reference/'timing.json').write_text(json.dumps(dict(steps=10, wallSeconds=1.1, msPerStep=110.)))
    cuda = tmp_path/'cuda'
    cuda.mkdir()
    (cuda/'timing.json').write_text(json.dumps(dict(completed=True, seconds=.4, msPerStep=40.)))
    (cuda/'case.json').write_text(json.dumps(settings('fast16', config)))
    candidate = {key: value.copy() for key, value in native.items()}
    candidate['dtCourant'] /= config.courantFactor
    candidate['dtClean'] = candidate['dtCourant'].copy()
    candidate['dtForce'] /= config.forceFactor
    candidate['cleaningDivB'] = candidate.pop('cleaningDivergence')
    return candidate, steps, cuda, reference


def _compare(candidate, steps, cuda, reference):
    np.savez(cuda/'trace.npz', **candidate)
    np.savez(cuda/'dumps.npz', step=steps, **{key: value[steps] for key, value in candidate.items()})
    return validator.compare(cuda, reference, 'fast16')


def test_phantom_inactive_force_markers_are_not_physical_steps():
    candidate = dict(dtForce=np.array([2.5e5, 2., 2.5e5]))
    native = dict(dtForce=np.array([1.e29, 2.5, 4.]))
    check = validator._forceLimits(candidate, native, .25)
    assert check['flagDisagreements'] == 1
    assert check['finitePairs'] == 1
    assert check['peakFiniteRelativeError'] == pytest.approx(.2)
    assert candidate['dtForce'][0] == 2.5e5 and native['dtForce'][0] == 1.e29


def test_phantom_force_divergence_passes_with_naive_density_divergence_failure(wave):
    candidate, steps, cuda, reference = wave
    candidate['divB'][4, 0] = 2.e-7
    result = _compare(candidate, steps, cuda, reference)
    assert all(result['gates'].values()), result['gates']
    assert not result['densityDivergence']['naiveStatesAndRates']
    assert not result['densityDivergence']['reproductionVerified']
    assert result['trajectory']['divB']['step'] == 4
    assert result['endpointBy']['phantomCacheVsEvolvedLinf'] == 0.
    assert len(result['outputs']) == 11


@pytest.mark.parametrize('key', ['cleaningDivB', 'symmetricDivergence'])
def test_phantom_requires_both_force_diagnostics(wave, key):
    candidate, steps, cuda, reference = wave
    missing = dict(candidate)
    missing.pop(key)
    result = _compare(missing, steps, cuda, reference)
    assert not result['gates']['forceDivergenceAvailable']
    assert not result['gates']['statesAndRates']
    candidate[key][5, 1] = 2.e-7
    result = _compare(candidate, steps, cuda, reference)
    assert result['gates']['forceDivergenceAvailable']
    assert not result['gates']['statesAndRates']


@pytest.mark.parametrize('trimRows', [True, False])
def test_phantom_mismatch_retains_available_metrics(wave, trimRows):
    candidate, steps, cuda, reference = wave
    if trimRows:
        candidate = {key: value[:-1] for key, value in candidate.items()}
        steps = steps[:-1]
    else:
        candidate = {key: value[:, :1] if value.ndim == 2 else value for key, value in candidate.items()}
    result = _compare(candidate, steps, cuda, reference)
    assert not result['gates']['statesAndRates']
    assert result['gates']['sameParticles'] == trimRows
    assert result['gates']['sameStepCount'] != trimRows
    assert result['startup']['time']['peak'] == 0.



def test_phantom_cached_field_comparison_uses_previous_accepted_rate(wave):
    candidate, steps, cuda, reference = wave
    candidate['dby'][0] = 1.e-8
    candidate['dby'][-2] = [2.e-8, -1.e-8]
    result = _compare(candidate, steps, cuda, reference)
    assert all(result['gates'].values())
    initial, final = result['outputs'][0], result['outputs'][-1]
    assert initial['warpSPHPredictedVsPhantomCached']['By']['Linf'] == 0.
    errors = final['warpSPHPredictedVsPhantomCached']['By']
    assert errors['MAE'] == pytest.approx(.05 * 1.5e-8, abs=2.e-16)
    assert errors['Linf'] == pytest.approx(.05 * 2.e-8, abs=2.e-16)
    assert final['phantomEvolvedVsCached']['By']['Linf'] == 0.
    assert result['endpointBy']['maeAbsoluteDifferences']['phantomEvolved'] == 0.



def test_phantom_reference_runtime_rejects_absent_or_changed_archive_inputs(tmp_path):
    config = configuration('alfven32')
    path = tmp_path/'wave32.input.in'
    with pytest.raises(ValueError, match='Missing saved Phantom runtime input'):
        validator._checkReferenceRuntime(path, config, 'wave32')
    path.write_text('tmax = 4.0\n')
    with pytest.raises(ValueError, match='Unexpected tmax'):
        validator._checkReferenceRuntime(path, config, 'wave32')
    path.write_text('tmax = 5.0\ndtmax = nan\n')
    with pytest.raises(ValueError, match='Unexpected dtmax'):
        validator._checkReferenceRuntime(path, config, 'wave32')
