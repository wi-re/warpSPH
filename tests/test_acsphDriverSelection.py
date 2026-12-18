"""Setup contracts for the outer driver of the ACSPH exact-delta step."""

import pytest

from warpSPH.runner import CaseSpec, RunConfiguration, getCase, prepareContext


@pytest.fixture(scope='module', autouse=True)
def register_cases():
    from warpSPH.cases import importAll

    importAll()


def assert_driver(ctx, name):
    assert ctx.spec.integrationScheme == name
    assert ctx.config.integrationScheme.name == name
    assert ctx.integrator.identifier.name == name


@pytest.mark.parametrize('name', ['dambreak', 'sloshingTank', 'hydrostaticColumn',
                                 'impact', 'droplet'])
def test_legacy_case_defaults_select_the_acsph_driver(name):
    case = getCase(name)
    spec = CaseSpec(params=dict(case.params)).merged(
        **case.defaults).merged(scheme='artificialCompressible', device='cpu')
    with pytest.warns(UserWarning, match='Legacy CaseSpec inherited defaults'):
        assert_driver(prepareContext(case, spec), 'forwardEuler')
    with pytest.raises(ValueError, match='single-evaluation'):
        prepareContext(case, spec.merged(integrationScheme='rungeKutta4'))


@pytest.mark.parametrize('requested', [None, 'forwardEuler', 'explicitEuler', 'rungeKutta2'])
def test_typed_acsph_integration_choice(requested):
    simulation = {'device': 'cpu'}
    if requested is not None:
        simulation['integrationScheme'] = requested
    config = RunConfiguration('tgv-wc', simulation=simulation, solver={'scheme': 'artificialCompressible'})
    if requested == 'rungeKutta2':
        with pytest.raises(ValueError, match='single-evaluation'):
            config.prepare()
    else:
        assert_driver(config.prepare(), requested or 'forwardEuler')


def test_modified_typed_acsph_spec_rejects_a_nondefault_incompatible_driver():
    config = RunConfiguration('tgv-wc', simulation={'device': 'cpu'},
                              solver={'scheme': 'artificialCompressible'})
    spec = config.resolve().merged(integrationScheme='rungeKutta3')
    with pytest.raises(ValueError, match='single-evaluation'):
        prepareContext(getCase('tgv-wc'), spec)


@pytest.mark.parametrize('name', ['dambreak', 'sloshingTank'])
def test_flat_acsph_flags_and_file_remain_explicit(name, tmp_path):
    from warpSPH.runner.caseSpec import buildArgumentParser, specFromArgs

    case = getCase(name)
    parser = buildArgumentParser(caseParams=case.params, defaults=case.defaults)
    arguments = ['--scheme', 'artificialCompressible', '--device', 'cpu']
    resolve = lambda args: specFromArgs(parser.parse_args(args), case.params, case.defaults, case=case)
    assert_driver(prepareContext(case, resolve(arguments)), 'forwardEuler')
    assert_driver(prepareContext(case, resolve(arguments + ['--integrationScheme', 'explicitEuler'])),
                  'explicitEuler')
    path = tmp_path / 'legacy.json'
    path.write_text('{"integrationScheme": "rungeKutta2"}')
    with pytest.raises(ValueError, match='single-evaluation'):
        resolve(arguments + ['--config', str(path)])
    assert_driver(prepareContext(case, resolve(arguments + ['--config', str(path),
                                                            '--integrationScheme', 'forwardEuler'])),
                  'forwardEuler')


def test_run_keywords_validate_before_initializing_the_case(monkeypatch):
    from warpSPH.runner import runner

    case = getCase('dambreak')
    monkeypatch.setattr(runner, '_run', lambda case, spec, *args: prepareContext(case, spec))
    implicit = {'scheme': 'artificialCompressible', 'device': 'cpu'}
    assert_driver(runner.run(case, **implicit), 'forwardEuler')
    assert_driver(runner.run(case, **implicit, integrationScheme='explicitEuler'), 'explicitEuler')
    with pytest.raises(ValueError, match='single-evaluation'):
        runner.run(case, **implicit, integrationScheme=CaseSpec().integrationScheme)
