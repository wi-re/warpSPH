"""Wake preset precedence through ordinary setup paths."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from warpSPH.cases.common.weaklyCompressible import setupTimestep
from warpSPH.cases.wallBounded.cylinderWake import cylinderWakeCase
from warpSPH.runner import CaseSpec, RunConfiguration, caseMain, resolvedConfiguration, run
from warpSPH.runner.runner import prepareContext


def setup(scheme='sun2017DeltaSPH', *, simulation=None, params=None):
    return RunConfiguration('cylinderWake', simulation={'device': 'cpu', **(simulation or {})},
                            params=params or {}, solver={'scheme': scheme}).prepare(cylinderWakeCase)


@pytest.mark.parametrize('method,expected,frozen', [
    (None, 'rungeKutta4', True),
    ('rungeKutta4', 'rungeKutta4', True),
    ('symplecticEuler', 'symplecticEuler', False),
])
def test_sun_wake_driver_pairs_preserve_their_dissipation(method, expected, frozen):
    overrides = {} if method is None else {
        'integrationScheme': method, 'kernel': 'Wendland2', 'cflFactor': 1.5,
    }
    ctx = setup(simulation=overrides)
    assert ctx.config.kernel.name == ctx.spec.kernel == 'Wendland2'
    assert ctx.config.integrationScheme.name == ctx.integrator.identifier.name == ctx.spec.integrationScheme == expected
    assert ctx.config.cflFactor == ctx.spec.cflFactor == 1.5
    assert ctx.schemeConfig.freezeDiffusionAcrossStages is frozen
    assert resolvedConfiguration(ctx)['solverConfig']['freezeDiffusionAcrossStages'] is frozen


@pytest.mark.parametrize('settings,field', [
    ({'kernel': 'Wendland4'}, 'kernel'),
    ({'integrationScheme': 'rungeKutta2'}, 'integrationScheme'),
    ({'integrationScheme': 'rungeKutta3'}, 'integrationScheme'),
    ({'cflFactor': 0.3}, 'cflFactor'),
    ({'dt': 0.0005}, 'dt'),
])
def test_sun_wake_rejects_explicit_conflicts_including_generic_defaults(settings, field):
    with pytest.raises(ValueError, match=rf'simulation\.{field}:'):
        setup(simulation=settings)


@pytest.mark.parametrize('mode,requested_adaptive,adaptive', [
    ('derived', None, True),
    ('derived', False, False),
    ('prescribed', None, False),
    ('prescribed', False, False),
])
def test_wake_reports_step_policy_separate_from_sound_speed_and_requested_adaptivity(mode, requested_adaptive, adaptive):
    params = {'targetDt': 0.008}
    if mode == 'prescribed':
        params['soundSpeed'] = 25.0
    ctx = setup(params=params, simulation={} if requested_adaptive is None else {'adaptiveDt': requested_adaptive})
    manifest = resolvedConfiguration(ctx)
    assert manifest['timestepPolicy'] == {
        'startupParameter': 'targetDt', 'startupTargetDt': 0.008,
        'soundSpeedMode': mode, 'adaptiveAfterStartup': adaptive,
    }
    assert ctx.config.adaptiveDt is adaptive


def test_explicit_adaptive_step_cannot_pair_with_prescribed_sound_speed():
    with pytest.raises(ValueError, match=r'simulation\.adaptiveDt:'):
        setup(simulation={'adaptiveDt': True}, params={'soundSpeed': 25.0})


def test_prescribed_sound_keeps_target_step_instead_of_adaptive_acoustic_step():
    ctx = setup(params={'soundSpeed': 25.0, 'targetDt': 0.008})
    support = ctx.spec.n_h * ctx.config.dx
    state = SimpleNamespace(supports=torch.tensor([support]))
    system = SimpleNamespace(state=state)
    setupTimestep(ctx, system)
    assert ctx.config.dt == cylinderWakeCase.timestep(ctx, system) == 0.008
    assert 1.5 * (support / 2) / 25.0 == pytest.approx(0.001875)


def test_generic_delta_wake_remains_editable():
    ctx = setup('deltaSPH', simulation={
        'kernel': 'Wendland4', 'integrationScheme': 'rungeKutta3', 'cflFactor': 0.12,
    })
    assert ctx.config.kernel.name == 'Wendland4'
    assert ctx.integrator.identifier.name == 'rungeKutta3'
    assert ctx.config.cflFactor == 0.12
    assert not ctx.schemeConfig.freezeDiffusionAcrossStages


def test_conflicting_python_keyword_fails_before_sampling():
    def must_not_sample(ctx):
        pytest.fail('Conflicting input should fail before sampling particles')

    case = replace(cylinderWakeCase, buildSystem=must_not_sample)
    with pytest.raises(ValueError, match=r'simulation\.integrationScheme:'):
        run(case, scheme='sun2017DeltaSPH', integrationScheme='rungeKutta2', device='cpu')


def test_materialized_legacy_spec_uses_wake_pairing_for_unspecified_fields():
    case = cylinderWakeCase
    spec = CaseSpec(caseName=case.name, params=case.params).merged(**case.defaults).merged(
        device='cpu', scheme='sun2017DeltaSPH')
    ctx = prepareContext(case, spec)
    assert ctx.integrator.identifier.name == 'rungeKutta4'
    assert ctx.config.kernel.name == 'Wendland2'
    assert ctx.schemeConfig.freezeDiffusionAcrossStages


def test_flat_cli_preserves_sparse_presence(tmp_path):
    path = tmp_path / 'wake.json'
    args = ['--scheme', 'sun2017DeltaSPH', '--device', 'cpu', '--checkConfig',
            '--saveResolvedConfig', str(path)]
    caseMain(cylinderWakeCase, args)
    assert json.loads(path.read_text())['integrator']['identifier'] == 'rungeKutta4'
    with pytest.raises(ValueError, match=r'simulation\.integrationScheme:'):
        caseMain(cylinderWakeCase, [*args, '--integrationScheme', 'rungeKutta2'])


def test_flat_file_and_cli_conflict_are_both_checked(tmp_path):
    spec = tmp_path / 'wake.json'
    spec.write_text(json.dumps({'scheme': 'sun2017DeltaSPH', 'cflFactor': 0.3, 'device': 'cpu'}))
    args = ['--config', str(spec), '--checkConfig']
    with pytest.raises(ValueError, match=r'simulation\.cflFactor:'):
        caseMain(cylinderWakeCase, args)
    caseMain(cylinderWakeCase, [*args, '--cflFactor', '1.5'])


def test_prescribed_sound_legacy_save_roundtrips_as_fixed_step(tmp_path):
    saved = tmp_path / 'wake.json'
    resolved = tmp_path / 'resolved.json'
    caseMain(cylinderWakeCase, ['--scheme', 'sun2017DeltaSPH', '--device', 'cpu',
                               '--soundSpeed', '25', '--targetDt', '.008', '--checkConfig',
                               '--saveConfig', str(saved)])
    caseMain(cylinderWakeCase, ['--config', str(saved), '--checkConfig',
                               '--saveResolvedConfig', str(resolved)])
    manifest = json.loads(resolved.read_text())
    assert manifest['spec']['adaptiveDt'] is False
    assert manifest['spec']['dt'] is None
    assert manifest['timestepPolicy']['startupTargetDt'] == 0.008
    assert manifest['timestepPolicy']['soundSpeedMode'] == 'prescribed'
    assert manifest['timestepPolicy']['adaptiveAfterStartup'] is False
