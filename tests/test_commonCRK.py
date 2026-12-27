"""Shared CRKSPH settings are independent of the physical problem."""
from dataclasses import replace
from pathlib import Path

import pytest

from warpSPH.cases.compressible.drivenTurbulence import drivenTurbulenceCase
from warpSPH.cases.compressible.linearWave import linearWaveCase
from warpSPH.cases.compressible.sod import sodCase
from warpSPH.cases.compressible.blob import blobCase
from warpSPH.cases.compressible.sodND import sod2dCase, sod3dCase
from warpSPH.configurations.crkSPH import crkSPHConfigToDict, dictToCRKSPHConfig
from warpSPH.runner import RunConfiguration


def common(case, **kwargs):
    return RunConfiguration(case.name, solver={'scheme': 'CRKSPH', 'commonDefaults': True},
                            simulation={'device': 'cpu'}, **kwargs)


@pytest.mark.parametrize('case', [sodCase, sod2dCase, sod3dCase, linearWaveCase, blobCase, drivenTurbulenceCase])
def test_shared_numerics_and_physical_hooks(case):
    ctx = common(case).prepare(case)
    assert ctx.config.kernel.name == 'B7'
    assert ctx.config.n_h == 4.
    assert ctx.config.cflFactor == .15
    assert ctx.config.supportMode.name == 'KernelMeanSymmetric'
    assert ctx.integrator.identifier.name == 'rungeKutta2'
    assert ctx.schemeConfig.adaptiveSupportScheme.name == 'Owen'
    assert ctx.schemeConfig.owenTable == 'lattice'
    assert ctx.schemeConfig.compatibleEnergy
    assert ctx.schemeConfig.crkViscosityParams.monotonePairVelocity
    assert ctx.schemeConfig.diffusionParams.C_l == ctx.schemeConfig.diffusionParams.C_q == 1.
    assert ctx.case.timestep is not None
    if case.timestep:
        assert ctx.case.timestep is case.timestep
    if case is blobCase:
        assert len(ctx.schemeConfig.materials) == 2
    if case is sodCase:
        assert sodCase.timestep is None
        assert common(case, variant='classic').prepare(case).schemeConfig.gamma == 1.4


def test_driven_example_resolves_registered_source_and_common_profile():
    example = Path(__file__).resolve().parents[1] / 'examples/configuration/commonCRKSPH.yaml'
    doc = RunConfiguration.load(example)
    doc.simulation['device'] = 'cpu'
    ctx = doc.prepare()
    assert ctx.case.name == drivenTurbulenceCase.name
    assert ctx.case.timestep is drivenTurbulenceCase.timestep
    assert ctx.schemeConfig.commonDefaults
    assert ctx.spec.precision == 'float64'
    assert (ctx.param('kMin'), ctx.param('kMax'), ctx.param('seed')) == (2, 4, 5678)


def test_common_document_and_solver_round_trip(tmp_path):
    doc = common(sodCase, variant='classic')
    loaded = RunConfiguration.load(doc.save(tmp_path / 'common.json'))
    assert loaded == doc
    cfg = crkSPHConfigToDict(loaded.prepare(sodCase).schemeConfig)
    assert dictToCRKSPHConfig(cfg).commonDefaults
    del cfg['commonDefaults']
    assert not dictToCRKSPHConfig(cfg).commonDefaults


@pytest.mark.parametrize('patch,field', [
    ({'simulation': {'supportMode': 'Gather'}}, 'supportMode'),
    ({'simulation': {'kernel': 'Wendland4'}}, 'kernel'),
    ({'simulation': {'dt': .001}}, 'dt'),
    ({'simulation': {'adaptiveDt': False}}, 'adaptiveDt'),
    ({'simulation': {'cflFactor': .3}}, 'cflFactor'),
    ({'params': {'adaptiveSupportScheme': 'Monaghan'}}, 'adaptiveSupportScheme'),
    ({'solver': {'owenTable': 'shell'}}, 'owenTable'),
    ({'solver': {'diffusionParams': {'C_l': .45}}}, 'diffusionParams'),
    ({'solver': {'compatibleEnergy': False}}, 'compatibleEnergy'),
])
def test_explicit_conflict_is_reported_even_when_it_matches_case_default(patch, field):
    doc = common(sodCase)
    for group, values in patch.items():
        getattr(doc, group).update(values)
    with pytest.raises(ValueError, match=field):
        doc.prepare(sodCase)


def test_case_cannot_silently_modify_limiter():
    def configure(ctx):
        sodCase.configureScheme(ctx)
        ctx.schemeConfig.crkViscosityParams.eta_crit = .3

    with pytest.raises(ValueError, match='crkViscosityParams'):
        common(sodCase).prepare(replace(sodCase, configureScheme=configure))


def test_legacy_case_still_uses_original_setup():
    ctx = RunConfiguration('linearWave', simulation={'device': 'cpu'}).prepare(linearWaveCase)
    assert ctx.case.timestep is None
    assert ctx.config.kernel.name == 'Wendland4'
    assert not ctx.schemeConfig.commonDefaults
    assert "commonDefaults" not in crkSPHConfigToDict(ctx.schemeConfig)


def test_common_timestep_reacts_to_sound_speed_and_limits_growth():
    import torch
    doc = common(sodCase)
    doc.simulation["nx"] = 64
    ctx = doc.prepare(sodCase)
    system = ctx.case.buildSystem(ctx)
    ctx.config.dt = None
    initial = ctx.case.timestep(ctx, system)
    ctx.config.dt = initial
    system.state.internalEnergies *= 4.
    reduced = ctx.case.timestep(ctx, system)
    assert torch.allclose(reduced, initial * .5)
    ctx.config.dt = reduced
    system.state.internalEnergies /= 4.
    assert torch.allclose(ctx.case.timestep(ctx, system), reduced * ctx.config.dtGrowthFactor)


@pytest.mark.parametrize('hook,change,field', [
    ('buildSystem', 'limiter', 'diffusionParams'),
    ('buildSystem', 'clear', 'commonDefaults'),
    ('initialConditions', 'replace', 'commonDefaults'),
])
def test_sampling_cannot_change_shared_numerics(hook, change, field):
    from warpSPH.runner import run

    def override(ctx, system):
        if change == 'limiter':
            ctx.schemeConfig.diffusionParams.C_q = 3.
        elif change == 'clear':
            ctx.schemeConfig.commonDefaults = False
        else:
            ctx.schemeConfig = replace(ctx.schemeConfig, commonDefaults=False)

    def build(ctx):
        system = sodCase.buildSystem(ctx)
        override(ctx, system)
        return system

    replacement = build if hook == 'buildSystem' else override
    with pytest.raises(ValueError, match=field):
        run(replace(sodCase, **{hook: replacement}), scheme='CRKSPH', device='cpu',
            schemeOverrides={'commonDefaults': True}, nx=64, nSteps=0,
            plot=False, store=False, quiet=True)


def test_legacy_runner_accepts_only_consistent_explicit_overrides():
    from warpSPH.runner import run

    with pytest.raises(ValueError, match='supportMode'):
        run(sodCase, scheme='CRKSPH', schemeOverrides={'commonDefaults': True},
            supportMode='Gather', device='cpu', nSteps=0, plot=False, store=False)

@pytest.mark.parametrize('predictor', ['raw', 'compatible'])
def test_accepted_thermodynamics_use_final_compatible_work(predictor):
    import torch
    from warpSPH.cases.compressible.noh import nohCase
    from warpSPH.modules.eos import evaluateEOS

    doc = common(nohCase, params={'uAmbient': 1e-8})
    doc.solver['crkEnergyPredictor'] = predictor
    doc.simulation.update(nx=64, nSteps=2, plot=False, video=False, quiet=True)
    result = doc.run(nohCase)
    assert not result.diverged and result.nSteps == 2
    s = result.state.state
    scheme = result.ctx.schemeConfig
    entropy, _, pressure, sound = evaluateEOS(s.densities, s.materials, scheme, u=s.internalEnergies)
    energy = s.masses * (s.internalEnergies + .5 * s.velocities.square().sum(-1))
    for stored, expected in ((s.entropies, entropy), (s.pressures, pressure),
                             (s.soundspeeds, sound), (s.totalEnergies, energy)):
        torch.testing.assert_close(stored, expected, rtol=1e-6, atol=0.)


def test_compatible_predictor_requires_explicit_selection():
    from warpSPH.cases.compressible.noh import nohCase
    from warpSPH.runner.commonCRK import checkCommonCRK

    example = Path(__file__).resolve().parents[1] / 'examples/configuration/nohCompatibleCRKSPH.yaml'
    doc = RunConfiguration.load(example)
    doc.simulation['device'] = 'cpu'
    ctx = doc.prepare(nohCase)
    assert ctx.schemeConfig.commonDefaults
    assert ctx.schemeConfig.crkEnergyPredictor == 'compatible'
    assert ctx.schemeConfig.crkEnergyPartition == 'native'
    assert ctx.case.timestep is not None
    ctx.schemeConfig.crkEnergyPredictor = 'raw'
    with pytest.raises(ValueError, match='crkEnergyPredictor'):
        checkCommonCRK(ctx)
    plain = common(nohCase).prepare(nohCase)
    assert plain.schemeConfig.crkEnergyPredictor == 'raw'
    plain.schemeConfig.crkEnergyPredictor = 'compatible'
    with pytest.raises(ValueError, match='crkEnergyPredictor'):
        checkCommonCRK(plain)
