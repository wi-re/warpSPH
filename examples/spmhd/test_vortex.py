"""Continuum and startup checks for the compact periodic magnetic vortex."""

from dataclasses import replace
import json
import math

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.sample.spmhdVortex import VORTEX_KERNELS, vortexSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep

from validate_vortex import validate
from vortex import runVortex, vortexBudgetMetrics, vortexMetrics


@pytest.fixture(scope='module')
def vortexCase():
    return vortexSPMHD(16, model=SPMHDConfig())


@pytest.mark.parametrize('device', (
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')),
))
@pytest.mark.parametrize('kernel', VORTEX_KERNELS.values())
def test_vortex_starts_from_calibrated_lattice(device, kernel):
    model = SPMHDConfig(referencePressure=1.)
    system, config, _, vortex = vortexSPMHD(16, model=model, device=device, boost=0., kernel=kernel)
    state = system.state
    exact = vortex.reference(state.positions, system.t)
    assert state.positions.shape == (256, 2)
    assert state.velocities.shape == state.magneticField.shape == (256, 3)
    assert state.positions.device.type == device
    assert config.kernel == kernel and not config.calibrateNormalization
    assert system.adjacency is not None and system.t == 0.
    assert torch.equal(state.masses, state.masses[0].expand_as(state.masses))
    torch.testing.assert_close(state.supports, torch.full_like(state.supports, 4 * config.dx))
    torch.testing.assert_close(state.densities, exact['density'])
    pressure = (model.gamma - 1) * state.densities * state.internalEnergies
    torch.testing.assert_close(pressure, exact['pressure'])
    torch.testing.assert_close(state.magneticField, exact['field'])
    torch.testing.assert_close(state.velocities, exact['velocity'])
    assert torch.count_nonzero(state.velocities) > 0
    assert torch.count_nonzero(state.cleaning) == 0


def test_vortex_peak_swirl_and_pressure_balance(vortexCase):
    system, _, _, vortex = vortexCase
    peakRadius = vortex.radius / 3
    points = system.state.positions.new_tensor([[0., 0.], [peakRadius, 0.], [0., peakRadius], [0.4, 0.]])
    exact = vortex.reference(points, 0.)
    assert vortex.peakSpeed == 0.2
    expectedField = points.new_tensor([[0., 0., 0.], [0., 0.2, 0.], [-0.2, 0., 0.], [0., 0., 0.]])
    torch.testing.assert_close(exact['field'], expectedField)
    torch.testing.assert_close(exact['velocity'], expectedField + points.new_tensor((1., 0., 0.)))
    torch.testing.assert_close(exact['pressure'], points.new_tensor([1., 0.98, 0.98, 1.]))
    torch.testing.assert_close(exact['pressure'] + 0.5 * exact['field'].square().sum(1), points.new_ones(4))


def test_nonzero_vortex_crosses_periodic_seam_exactly(vortexCase):
    system, _, _, vortex = vortexCase
    points = system.state.positions.new_tensor([[-0.5, 0.0625], [-0.4375, -0.0625]])
    image = points + points.new_tensor((1., 0.))
    time = 0.4375
    original = vortex.reference(points, time)
    assert torch.count_nonzero(original['field']) > 0
    for name, value in original.items():
        assert torch.equal(value, vortex.reference(image, time)[name])
        assert torch.equal(value, vortex.reference(points, time + 1.)[name])


def idealStateAndFlux(vortex, point):
    """Conserved state followed by the independent Cartesian ideal-MHD flux."""
    values = vortex.reference(point[:2], point[2])
    rho, p, v, b = (values[name] for name in ('density', 'pressure', 'velocity', 'field'))
    gamma = 5 / 3
    totalPressure = p + 0.5 * b.dot(b)
    energy = p / (gamma - 1) + 0.5 * (rho * v.dot(v) + b.dot(b))
    conservative = torch.cat((rho.view(1), rho * v, b, energy.view(1)))
    identity = torch.eye(3, dtype=point.dtype, device=point.device)[:, :2]
    momentum = rho * v[:, None] * v[None, :2] - b[:, None] * b[None, :2] + totalPressure * identity
    induction = b[:, None] * v[None, :2] - v[:, None] * b[None, :2]
    work = (energy + totalPressure) * v[:2] - v.dot(b) * b[:2]
    flux = torch.cat(((rho * v[:2]).view(1, 2), momentum, induction, work.view(1, 2)), dim=0)
    return torch.cat((conservative[:, None], flux), dim=1)


def test_vortex_satisfies_continuum_ideal_mhd(vortexCase):
    system, _, _, vortex = vortexCase
    # Interior, nonzero field at the seam, center, return-current ring and exterior.
    points = system.state.positions.new_tensor([
        [0.10, -0.08, 0.02], [-0.5, 0.04, 0.44], [0.4375, 0., 0.4375],
        [-0.3125, 0., 0.4375], [0.0, 0.4, 0.5],
    ])
    tolerance = 2e-12 if points.dtype == torch.float64 else 4e-6
    currents = []
    for point in points:
        jacobian = torch.autograd.functional.jacobian(lambda x: idealStateAndFlux(vortex, x), point)
        residual = jacobian[:, 0, 2] + jacobian[:, 1, 0] + jacobian[:, 2, 1]
        torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0., atol=tolerance)
        bx, by = jacobian[4:6, 0]
        assert abs(bx[0] + by[1]) < tolerance
        currents.append(by[0] - bx[1])
    assert currents[2] > 1.
    assert currents[3] < -0.1
    assert currents[4] == 0.


@pytest.mark.parametrize('kernel', VORTEX_KERNELS.values())
def test_verlet_buffer_changes_search_only(kernel):
    model = SPMHDConfig()
    narrow = vortexSPMHD(20, model=model, kernel=kernel)
    wide = vortexSPMHD(20, model=model, kernel=kernel, verletScale=2.)
    system, config, _, _ = narrow
    buffered, bufferedConfig, _, _ = wide
    assert config.kernel == bufferedConfig.kernel == kernel
    assert config.verletScale == 1.2 and bufferedConfig.verletScale == 2.
    assert buffered.adjacency.numEdges > system.adjacency.numEdges
    assert torch.equal(system.adjacency.querySupports, 1.2 * system.state.supports)
    assert torch.equal(buffered.adjacency.querySupports, 2. * buffered.state.supports)
    assert torch.equal(system.state.supports, buffered.state.supports)
    assert torch.equal(system.state.masses, buffered.state.masses)
    target, adj = spmhdStep(system, 0.001, config, model)
    observed, bufferedAdj = spmhdStep(buffered, 0.001, bufferedConfig, model)
    tolerance = 2e-11 if system.state.positions.dtype == torch.float64 else 4e-5
    for name in ('dxdt', 'dvdt', 'dudt', 'dqdt', 'dphidt'):
        torch.testing.assert_close(getattr(target, name), getattr(observed, name), rtol=0., atol=tolerance)
    torch.testing.assert_close(timestepLimit(system.state, config, model, adjacency=adj),
                               timestepLimit(buffered.state, bufferedConfig, model, adjacency=bufferedAdj))


def test_vortex_rejects_incomplete_verlet_search():
    with pytest.raises(ValueError, match='verletScale'):
        vortexSPMHD(16, model=SPMHDConfig(), verletScale=0.9)


def savedVortex(root, nx, **overrides):
    root.mkdir()
    row = dict(case='vortex', nx=nx, time=1., dim=2, dtype='torch.float64',
               mu=1., gamma=5 / 3, vortexRadius=0.3, idealPeakSpeed=0.2, boost=1.,
               cleaningSigma=None, tensileCorrection=0., alphaViscosity=0., alphaResistivity=0.,
               alphaConductivity=0., referenceField=[0., 0., 0.], referencePressure=0.,
               verletScale=1.2, firstDt=0.002, dtMax=None, steps=500, seconds=15., msPerStep=30.,
               energyDrift=0., entropyDrift=0., momentumDrift=0.,
               minima=dict(minDensity=1., minPressure=0.98, minU=1.47),
               vortex=dict(velocityRMS=0.03 if nx == 64 else 0.01,
                           fieldRMS=0.04 if nx == 64 else 0.02, densityRMS=0.001,
                           gasPressureRMS=0.001, totalPressureRMS=0.002, peakSwirlRatio=1.,
                           normalizedDifferenceDivBRMS=0.001, normalizedSymmetricDivBRMS=0.002))
    (root / 'metrics.json').write_text(json.dumps(row | overrides))
    return root


def test_vortex_validator_accepts_archived_cubic_metrics(tmp_path):
    baseline = savedVortex(tmp_path / 'baseline', 64)
    refined = savedVortex(tmp_path / 'refined', 128, kernel='cubic', device='cpu', volumeExponent=0.)
    assert validate(baseline, refined)


@pytest.mark.parametrize('settings', ({'kernel': 'wendland2'}, {'device': 'cuda'}, {'verletScale': 2.}, {'volumeDensity': 1.}))
def test_vortex_refinement_rejects_mismatched_settings(tmp_path, settings):
    coarse = savedVortex(tmp_path / 'coarse', 64)
    fine = savedVortex(tmp_path / 'fine', 128, **settings)
    with pytest.raises(ValueError, match='same kernel, device, Verlet scale|CUDA'):
        validate(coarse, fine)


def graphRecord(steps, accepted):
    fallback = steps - accepted - 1
    return dict(captures=2, warmupSteps=1, replays=steps - 1, acceptedReplays=accepted, fallbackSteps=fallback,
                disabled=None, bitwiseEagerParity=True, fallbackReasons={'Verlet rebuild': fallback})


@pytest.mark.parametrize(('changes', 'expected'), (
    ({}, True), ({'steps': 501}, False), ({'velocityRMS': 0.031}, False),
))
def test_vortex_validation_checks_saved_buffer_comparison(tmp_path, changes, expected):
    graph = graphRecord(500, 250)
    coarse = savedVortex(tmp_path / 'coarse', 64, device='cuda', cudaGraph=graph)
    fine = savedVortex(tmp_path / 'fine', 128, device='cuda', cudaGraph=graph)
    steps = changes.get('steps', 500)
    buffer = savedVortex(tmp_path / 'buffer', 64, device='cuda', cudaGraph=graphRecord(steps, 400),
                         verletScale=2., steps=steps)
    saved = buffer / 'metrics.json'
    row = json.loads(saved.read_text())
    row['vortex']['velocityRMS'] = changes.get('velocityRMS', 0.03)
    saved.write_text(json.dumps(row))
    assert validate(coarse, fine, buffer=buffer) is expected


@pytest.mark.parametrize('changes', ({'disabled': 'capture failed'}, {'acceptedReplays': 0}, {'replays': 400}))
def test_vortex_validation_rejects_bad_graph_records(tmp_path, changes):
    graph = graphRecord(500, 250)
    coarse = savedVortex(tmp_path / 'coarse', 64, device='cuda', cudaGraph=graph)
    fine = savedVortex(tmp_path / 'fine', 128, device='cuda', cudaGraph=graph)
    buffered = savedVortex(tmp_path / 'buffer', 64, device='cuda',
                          cudaGraph=graphRecord(500, 400) | changes, verletScale=2.)
    with pytest.raises(ValueError, match='CUDA'):
        validate(coarse, fine, buffer=buffered)


@pytest.mark.parametrize('kernel', VORTEX_KERNELS.values())
def test_fixed_volume_preserves_vortex_startup(kernel):
    ideal = SPMHDConfig()
    fixed = replace(ideal, volumeDensity=1.)
    baseline, cfg, _, vortex = vortexSPMHD(16, model=ideal, kernel=kernel)
    system, config, _, _ = vortexSPMHD(16, model=fixed, kernel=kernel)
    state = system.state
    assert torch.equal(state.masses, baseline.state.masses)
    assert torch.equal(state.positions, baseline.state.positions)
    torch.testing.assert_close(state.velocities, baseline.state.velocities, atol=0., rtol=0.)
    torch.testing.assert_close(state.internalEnergies * state.densities,
                               baseline.state.internalEnergies * baseline.state.densities)
    torch.testing.assert_close(state.magneticField, baseline.state.magneticField)
    expected = float(state.masses.sum())
    metric = vortexMetrics(system, 0., config, fixed, vortex)
    ordinary = vortexMetrics(baseline, 0., cfg, ideal, vortex)
    tolerance = 1e-10 if state.positions.dtype == torch.float64 else 1e-6
    assert math.isclose(metric['volumeSum'], expected, abs_tol=tolerance, rel_tol=0.)
    assert math.isclose(ordinary['volumeSum'], expected, abs_tol=tolerance, rel_tol=0.)


@pytest.mark.parametrize(('options', 'density', 'exponent'), (
    ({}, None, 0.),
    ({'fixedVolume': True}, 1., 1.),
    ({'volumeExponent': 0.96, 'kernel': 'wendland2'}, 1., 0.96),
))
def test_vortex_runner_selects_volume_mode(monkeypatch, tmp_path, options, density, exponent):
    def recordStartup(system, config, _driver, model, *, sample, **kwargs):
        assert model.volumeDensity == density
        if density is not None:
            assert model.volumeExponent == exponent
        metrics = sample(system, 0.)
        state = system.state
        totals = dict(total=2., meanField=[0., 0., 0.])
        assert math.isclose(metrics['volumeSum'], float(state.masses.sum()), rel_tol=1e-6)
        return dict(history=[metrics, metrics], initial=totals, final=totals)

    monkeypatch.setattr('vortex.runPeriodic', recordStartup)
    monkeypatch.setattr('vortex.savePeriodic', lambda *args, **kwargs: None)
    result = runVortex(16, exportRoot=tmp_path, plot=False, video=False, **options)
    assert result['volumeDensity'] == density
    assert result['volumeExponent'] == exponent
    assert result['maxVolumeChange'] == result['meanFieldDrift'] == 0.


def test_vortex_rejects_mixed_volume_and_pressure_reference(tmp_path):
    with pytest.raises(ValueError, match='one of fixedVolume, volumeExponent or referenceStress'):
        runVortex(16, exportRoot=tmp_path, fixedVolume=True, referenceStress='gas', plot=False, video=False)
    with pytest.raises(ValueError, match='volumeDensity to be 1 or None'):
        vortexSPMHD(16, model=SPMHDConfig(volumeDensity=2.))


@pytest.mark.parametrize('exponent', (-0.2, 0., 1., 1.2, float('nan'), float('inf')))
def test_vortex_rejects_out_of_range_volume_exponents(tmp_path, exponent):
    with pytest.raises(ValueError, match='volumeExponent must lie strictly between 0 and 1'):
        runVortex(16, exportRoot=tmp_path, volumeExponent=exponent, plot=False, video=False)


@pytest.mark.parametrize('option', ({'fixedVolume': True}, {'referenceStress': 'gas'}))
def test_vortex_partial_volume_is_exclusive(tmp_path, option):
    with pytest.raises(ValueError, match='one of fixedVolume, volumeExponent or referenceStress'):
        runVortex(16, exportRoot=tmp_path, volumeExponent=0.96, plot=False, video=False, **option)


def test_vortex_reports_energy_volume_pair_and_mean_field_change():
    common = dict(initial=dict(total=5., meanField=[0., 0., 0.]),
                  final=dict(total=5.1, meanField=[0.3, 0.4, 0.]),
                  history=[dict(volumeSum=1.2), dict(volumeSum=1.4), dict(volumeSum=1.1)])
    result = vortexBudgetMetrics(common, SPMHDConfig(referencePressure=1.))
    assert result == pytest.approx(dict(initialVolume=1.2, finalVolume=1.1, volumeChange=-0.1,
                                       maxVolumeChange=0.2, energyChange=0.1, energyVolumePairChange=0.,
                                       meanFieldDrift=0.5))


@pytest.mark.parametrize(('exponent', 'incursion', 'expected'), (
    (None, 1e-11, True), (None, 2e-10, False), (1., 2e-10, False), (0.96, 0.002, True),
))
def test_vortex_validation_checks_full_projection_volume_history(tmp_path, capsys, exponent, incursion, expected):
    endpoints = [dict(volumeSum=1., time=0.), dict(volumeSum=1., time=1.)]
    settings = dict(volumeDensity=1.)
    if exponent is not None:
        settings['volumeExponent'] = exponent
    archived = dict(volumeDensity=1.) if exponent == 1. else settings
    coarse = savedVortex(tmp_path / 'coarse', 64, history=endpoints, **archived)
    fine = savedVortex(tmp_path / 'fine', 128,
                       history=[endpoints[0], dict(volumeSum=1. + incursion, time=0.5), endpoints[1]],
                       **settings)
    assert validate(coarse, fine) is expected
    report = capsys.readouterr().out
    assert 'max absolute change' in report
    if exponent == 0.96:
        assert 'χ=0.96' in report
        assert 'sampled volume changes below 1e-10' not in report


def test_vortex_validation_rejects_fixed_volume_with_reference(tmp_path):
    coarse = savedVortex(tmp_path / 'coarse', 64, volumeDensity=1., referencePressure=1.)
    fine = savedVortex(tmp_path / 'fine', 128, volumeDensity=1., referencePressure=1.)
    with pytest.raises(ValueError, match='fixed-volume or reference-stress'):
        validate(coarse, fine)


def test_vortex_validation_rejects_different_volume_exponents(tmp_path):
    coarse = savedVortex(tmp_path / 'coarse', 64, volumeDensity=1., volumeExponent=0.96)
    fine = savedVortex(tmp_path / 'fine', 128, volumeDensity=1., volumeExponent=0.98)
    with pytest.raises(ValueError, match='same kernel, device, Verlet scale'):
        validate(coarse, fine)


@pytest.mark.parametrize('settings', (
    {'volumeDensity': None, 'volumeExponent': 0.96},
    {'volumeDensity': 1., 'volumeExponent': 0.},
    {'volumeDensity': 1., 'volumeExponent': 1.1},
))
def test_vortex_validation_rejects_invalid_volume_exponent_metadata(tmp_path, settings):
    coarse = savedVortex(tmp_path / 'coarse', 64, **settings)
    fine = savedVortex(tmp_path / 'fine', 128, **settings)
    with pytest.raises(ValueError, match='invalid fixed-volume or reference-stress'):
        validate(coarse, fine)


def savedFineVortices(tmp_path, *, nx=256, **settings):
    options = dict(volumeDensity=1., history=[dict(volumeSum=1., time=0.), dict(volumeSum=1., time=1.)])
    coarse = savedVortex(tmp_path / 'coarse', 64, **options)
    fine = savedVortex(tmp_path / 'fine', 128, **options)
    third = savedVortex(tmp_path / 'refined', nx, **(options | settings))
    saved = third / 'metrics.json'
    row = json.loads(saved.read_text())
    row['vortex'].update(velocityRMS=0.005, fieldRMS=0.009)
    saved.write_text(json.dumps(row))
    return coarse, fine, third


@pytest.mark.parametrize(('profile', 'drift', 'expected'), (
    ({}, 0., True),
    ({'velocityRMS': 0.0101}, 0., False),
    ({'fieldRMS': 0.02}, 0., False),
    ({'peakSwirlRatio': 1.11}, 0., False),
    ({}, 2e-10, False),
))
def test_vortex_validator_applies_refined_profile_and_volume_gates(tmp_path, capsys, profile, drift, expected):
    history = [dict(volumeSum=1., time=0.), dict(volumeSum=1. + drift, time=1.)]
    coarse, fine, refined = savedFineVortices(tmp_path, history=history)
    saved = refined / 'metrics.json'
    row = json.loads(saved.read_text())
    row['vortex'].update(profile)
    saved.write_text(json.dumps(row))
    assert validate(coarse, fine, refined=refined) is expected
    output = capsys.readouterr().out
    assert 'Refined nx=256' in output
    assert 'normalizedSymmetricDivBRMS' in output


@pytest.mark.parametrize('settings', (
    {'nx': 192}, {'boost': 0.}, {'dtMax': 0.001}, {'kernel': 'wendland2'},
    {'verletScale': 2.}, {'volumeDensity': None}, {'volumeExponent': 0.96},
    {'device': 'cuda', 'cudaGraph': graphRecord(500, 250)},
))
def test_vortex_validator_requires_matched_256_refinement(tmp_path, settings):
    coarse, fine, refined = savedFineVortices(tmp_path, **settings)
    with pytest.raises(ValueError, match='refined run must be a boosted 256'):
        validate(coarse, fine, refined=refined)
