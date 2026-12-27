"""Offline contracts for the matched SPMHD case families."""
import hashlib
import json

import pytest

from warpSPH.cases import importCase
from warpSPH.cases.magnetic.spmhd import caseForPreset
from warpSPH.configurations.spmhdPresets import LINE, PLANE, VOLUME, configuration, settings
from warpSPH.runner import RunConfiguration, buildArgumentParser, prepareContext, specFromArgs


def test_all_release_presets_resolve_through_their_registered_families():
    records = {}
    families = set()
    for preset in (*LINE, *PLANE, *VOLUME):
        case = caseForPreset(preset)
        assert importCase(case.name) is case
        families.add(case.name)
        spec = RunConfiguration(case.name, variant=preset).resolve(case)
        assert spec.scheme == 'SPMHD'
        assert spec.precision == 'float64'
        assert spec.device == 'cuda'
        assert spec.params['preset'] == preset
        config = configuration(preset)
        assert spec.dim == config.dim
        assert spec.tLimit == config.endTime
        assert spec.cflFactor == config.courantFactor
        records[preset] = settings(preset, config)

    assert len(records) == 137
    assert len(families) == 14
    encoded = json.dumps(records, ensure_ascii=False, sort_keys=True).encode()
    # Snapshot of the serialized settings before moving the release presets.
    assert hashlib.sha256(encoded).hexdigest() == (
        'e5cd97157abe3744796a58605f3558cc28dfbb64b5de7c4af2bbb9a6ea20150b'
    )


def test_cli_resolves_preset_and_independent_run_limits():
    case = importCase('spmhdOrszagTang')
    defaults = {**case.defaults, 'caseName': case.name, 'scheme': case.scheme}
    parser = buildArgumentParser(defaults=defaults, caseParams=case.params,
                                 parameterDefinitions=case.parameterDefinitions)
    args = parser.parse_args(['--preset', 'ot16', '--tLimit', '.04', '--nSteps', '3',
                              '--execution', 'eager'])
    spec = specFromArgs(args, case.params, defaults, case=case)
    assert spec.nx == 16
    assert spec.tLimit == .04
    assert spec.nSteps == 3
    assert spec.execution == 'eager'
    assert spec.cudaGraph is None


def test_prepare_preserves_release_geometry_and_applies_seed_controls():
    case = importCase('spmhdSeed')
    document = RunConfiguration(case.name, variant='seed32',
                                params={'cleanSigma': 0., 'courant': .15},
                                simulation={'device': 'cpu', 'tLimit': .4})
    ctx = prepareContext(case, document.resolve(case))
    cfg = ctx.schemeConfig
    assert cfg.case == 'seed32'
    assert cfg.cleanSigma == 0.
    assert cfg.courantFactor == .15
    assert cfg.endTime == .4
    assert tuple(ctx.config.domain.min.tolist()) == cfg.xmin
    assert tuple(ctx.config.domain.max.tolist()) == cfg.xmax
    assert tuple(ctx.config.domain.periodic.tolist()) == cfg.periodic
    assert ctx.config.dx == cfg.psep


@pytest.mark.parametrize('simulation, message', [
    ({'dt': .01}, 'release clock'),
    ({'adaptiveDt': False}, 'release clock'),
    ({'integrationScheme': 'rungeKutta2'}, 'leapFrog'),
    ({'nx': 9}, 'matching SPMHD preset'),
])
def test_preset_cases_reject_conflicting_simulation_controls(simulation, message):
    case = importCase('spmhdOrszagTang')
    with pytest.raises(ValueError, match=message):
        RunConfiguration(case.name, variant='ot16', simulation=simulation).resolve(case)


def test_family_rejects_preset_from_another_family():
    case = importCase('spmhdOrszagTang')
    with pytest.raises(ValueError, match=r'params.preset'):
        RunConfiguration(case.name, params={'preset': 'seed16'}).resolve(case)


@pytest.mark.parametrize('override', [
    {'resumeFrom': 'checkpoint.h5'},
    {'resumeStepOffset': 3},
    {'particleOrder': 'morton'},
])
def test_fresh_particle_order_is_required_before_sampling(override):
    case = importCase('spmhdOrszagTang')
    document = RunConfiguration(case.name, variant='ot16', simulation={'device': 'cpu', **override})
    with pytest.raises(ValueError, match='fresh run in the deck particle order'):
        document.prepare(case)
