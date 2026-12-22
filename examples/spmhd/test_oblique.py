"""Check the continuum reference and periodic particle seed without advancing a trajectory."""
import json
import math

import pytest
import torch

from oblique import waveMetrics
from periodic_stepper import PeriodicGraph
from _mhdReference import wave_speeds
from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.sample.spmhdOblique import magnetosonicMode, obliqueSPMHD


@pytest.mark.parametrize('family, branch', [('slow', 0), ('fast', 2)])
def test_magnetosonic_eigenmode(family, branch):
    model = SPMHDConfig(mu=2.5, gamma=1.4)
    mode = magnetosonicMode(family, model, torch.zeros((1, 2), dtype=torch.float64))
    speeds = wave_speeds(density=1., pressure=1., gamma=model.gamma,
                        field=mode.backgroundField.numpy(), normal=mode.normal.numpy(), mu=model.mu)
    assert mode.speed == pytest.approx(speeds[branch], rel=1e-14)

    # Evaluate the linearized Cartesian primitive MHD flux along k. The
    # pressure, velocity and induction residuals are checked separately.
    rho = mode.densityAmplitude
    p = model.gamma * rho
    c, n, b = mode.speed, mode.normal, mode.backgroundField
    v, db = mode.velocityAmplitude, mode.fieldAmplitude
    vn, bn = n @ v, n @ b
    assert float(n @ db) == pytest.approx(0, abs=1e-15)
    assert float(vn) == pytest.approx(c * rho, rel=1e-14)
    assert float(c * p) == pytest.approx(model.gamma * float(vn), rel=1e-14)
    torch.testing.assert_close(c * v, (p + (b @ db) / model.mu) * n - (bn / model.mu) * db,
                               rtol=1e-13, atol=1e-15)
    torch.testing.assert_close(c * db, vn * b - bn * v, rtol=1e-13, atol=1e-15)
    assert float(v[2]) != 0 and float(db[2]) != 0
    assert float(b.square().sum()) == pytest.approx(16 * model.mu, rel=1e-14)

    x = torch.tensor([[0.19, -0.25], [-0.31, 0.11]], dtype=torch.float64)
    expected = mode.reference(x, 0)
    for shifted in (mode.reference(x + x.new_tensor([1., 0.]), 0),
                    mode.reference(x + x.new_tensor([0., 1.]), 0),
                    mode.reference(x, mode.period)):
        for name, values in expected.items():
            torch.testing.assert_close(shifted[name], values, rtol=1e-13, atol=1e-15)
    # Slow and fast density enhancements respectively decrease and increase Bt.
    assert math.copysign(1, float(mode.transverse @ db)) == (-1 if family == 'slow' else 1)


@pytest.mark.parametrize("family", ["slow", "fast"])
def test_oblique_seed_and_phase_diagnostic(family):
    model = SPMHDConfig()
    system, config, _, mode = obliqueSPMHD(family, 32, model=model)
    s = system.state
    assert s.positions.shape == (32 ** 2, 2)
    assert s.velocities.shape == s.magneticField.shape == (32 ** 2, 3)
    torch.testing.assert_close(s.masses, s.masses[0].expand_as(s.masses))
    entropy = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[0]
    torch.testing.assert_close(entropy, torch.ones_like(entropy))
    assert config.dim == 2 and config.n_h == 4
    startup = waveMetrics(system, mode, model)
    assert startup['relativeRMS']['density'] < 0.15
    assert startup['relativeRMS']['velocity'] < 1e-4
    assert startup['relativeRMS']['field'] < 1e-3

    # Set a known lag and attenuation in the scalar fundamental, then exercise
    # diagnosis independently of the dynamics, including the negative slow Bt.
    lag, scale = 0.16, 0.83
    shifted = mode.reference(s.positions, -lag * mode.period / (2 * math.pi))
    s.densities = 1 + scale * shifted['density']
    s.internalEnergies = (1 + scale * shifted['pressure']) / (s.densities * (model.gamma - 1))
    s.velocities = scale * shifted['velocity']
    s.fieldOverDensity = (mode.backgroundField + scale * shifted['field']) / s.densities[:, None]
    measured = waveMetrics(system, mode, model)
    assert measured['phaseLag'] == pytest.approx(dict.fromkeys(measured['phaseLag'], lag), abs=1e-3)
    assert measured['amplitudeRatio'] == pytest.approx(dict.fromkeys(measured['amplitudeRatio'], scale), abs=1e-3)
    assert max(measured['nonFundamentalRMS'].values()) < 1e-3


def test_signed_magnetosonic_projection():
    from oblique_modes import fundamental, polarization, project, propagateSeed

    model = SPMHDConfig(mu=2.5, gamma=1.4)
    samplePositions = torch.zeros((1, 2), dtype=torch.float64)
    slow = magnetosonicMode('slow', model, samplePositions)
    fast = magnetosonicMode('fast', model, samplePositions)
    row = dict(case='slow', mu=model.mu, gamma=model.gamma, period=slow.period,
               field=slow.backgroundField.tolist(), wavevector=slow.wavevector.tolist())
    k, speeds, ratios = polarization(row)
    for mode in (slow, fast):
        assert ratios[mode.family] == pytest.approx(
            float(mode.fieldAmplitude @ mode.transverse) / mode.densityAmplitude)

    # Two signed counterpropagating pairs at the same spatial wavenumber.
    right = dict(slow=0.8 + 0.2j, fast=-0.1 + 0.13j)
    left = dict(slow=0.17 - 0.3j, fast=0.06 - 0.07j)
    entropy = 0.07 + 0.03j
    expected = {key: right[key] + left[key] for key in speeds}
    compression = sum(expected.values())
    coefficients = dict(density=compression + entropy, pressure=model.gamma * compression,
                        longitudinalVelocity=sum(speeds[key] * (right[key] - left[key]) for key in speeds),
                        transverseField=sum(ratios[key] * expected[key] for key in speeds))
    scales = dict(density=1., pressure=model.gamma, longitudinalVelocity=speeds['slow'],
                  transverseField=ratios['slow'])
    time = slow.period / 5
    relative = {key: value * complex(math.cos(k * slow.speed * time), math.sin(k * slow.speed * time))
                / scales[key] for key, value in coefficients.items()}
    sample = dict(time=time, phaseLag={key: math.atan2(value.imag, value.real)
                                       for key, value in relative.items()},
                  amplitudeRatio={key: abs(value) for key, value in relative.items()})
    values = fundamental(row, sample, speeds, ratios)
    assert values == pytest.approx(coefficients)
    assert project(values, model.gamma, ratios) == pytest.approx(expected | dict(entropy=entropy))

    # Pure slow velocity plus an even fast seed excites both fast directions.
    seed = dict(slow=0.9 + 0.02j, fast=-0.08, longitudinalVelocity=slow.speed)
    predicted = propagateSeed('slow', seed, time, k, speeds)
    assert predicted['fast'] == pytest.approx(seed['fast'] * math.cos(k * fast.speed * time))
    assert predicted['slow'] == pytest.approx((seed['slow'] + 1) / 2 * complex(math.cos(k * slow.speed * time),
                                                                            -math.sin(k * slow.speed * time))
                                              + (seed['slow'] - 1) / 2 * complex(math.cos(k * slow.speed * time),
                                                                                math.sin(k * slow.speed * time)))


@pytest.mark.parametrize('family, direction', [('slow', 1), ('fast', -1)])
def test_instantaneous_continuum_polarizations(family, direction):
    from oblique_modes import polarization
    from oblique_stage import continuumRates, travelingRates

    model = SPMHDConfig(mu=2.5, gamma=1.4)
    mode = magnetosonicMode(family, model, torch.zeros((1, 2), dtype=torch.float64))
    basis = dict(mu=model.mu, gamma=model.gamma, field=mode.backgroundField.tolist(),
                 wavevector=mode.wavevector.tolist())
    k, speeds, ratios = polarization(basis)
    bn = float(mode.backgroundField @ mode.normal)
    bt = float(mode.backgroundField @ mode.transverse)
    values = dict(density=mode.densityAmplitude, pressure=model.gamma * mode.densityAmplitude,
                  longitudinalVelocity=direction * float(mode.velocityAmplitude @ mode.normal),
                  transverseVelocity=direction * float(mode.velocityAmplitude @ mode.transverse),
                  longitudinalField=0., transverseField=float(mode.fieldAmplitude @ mode.transverse))
    rates = continuumRates(values, k, model.gamma, model.mu, bn, bt)
    eigenvalue = -1j * k * direction * mode.speed
    assert rates == pytest.approx({key: eigenvalue * val for key, val in values.items()})
    split = travelingRates(rates, model.gamma, model.mu, bn, speeds, ratios)
    branch = family + ('+' if direction == 1 else '-')
    assert split[branch] == pytest.approx(eigenvalue * mode.densityAmplitude)
    assert max(abs(value) for key, value in split.items() if key != branch) < 1e-14


@pytest.mark.parametrize('coefficient', ['alphaViscosity', 'alphaResistivity', 'alphaConductivity'])
def test_oblique_rejects_explicit_dissipation(coefficient, tmp_path):
    from oblique import runOblique

    with pytest.raises(ValueError, match='zero viscosity and resistivity'):
        runOblique('fast', 32, SPMHDConfig(**{coefficient: 1.}), exportRoot=tmp_path / 'unused')



@pytest.mark.parametrize('capFactor', [0.5, 2.])
def test_oblique_graph_packs_live_accepted_observation(capFactor):
    from warpSPH.modules.timestep.spmhd import timestepLimit
    from warpSPH.utils.stepDecisions import collectStepDecisions, stepDecisionReadings

    def noAdvance(**kwargs):
        pytest.fail('Observation must not advance the integrator')

    model = SPMHDConfig()
    system, config, _, mode = obliqueSPMHD('fast', 16, model=model)
    s = system.state
    limit = float(timestepLimit(s, config, model))
    cap = limit * capFactor
    graph = PeriodicGraph(system, noAdvance, config, model, mode.period, cap, label='oblique SPMHD')
    t, dt, remaining, vmax, finite, minRho, minP, minU = graph.reading
    assert t == 0. and remaining == pytest.approx(mode.period)
    assert dt == pytest.approx(min(cap, config.maxDt, limit)) and float(graph.nextDt) == dt
    _, _, p, _ = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)
    expected = (float(s.velocities.norm(dim=1).max()), 1., float(s.densities.min()),
                float(p.min()), float(s.internalEnergies.min()))
    assert (vmax, finite, minRho, minP, minU) == pytest.approx(expected)

    system.t.copy_(graph.end - min(cap, limit) / 4)
    with collectStepDecisions() as decisions:
        graph.record(system, config)
    decision, = decisions
    reading = decision.values.tolist()
    assert reading[0] == float(system.t)
    assert reading[1] == reading[2] == float(graph.end - system.t)
    for item, values in stepDecisionReadings(decisions, reading):
        item.apply(values, system)
    assert graph.reading == reading and graph.nextDt.data_ptr() == decision.values[1].data_ptr()
    assert graph.statistics()['replays'] == 0

    s.cleaning[0] = float('nan')
    s.internalEnergies[0] = -1
    faulty = graph.observe(system, config)
    assert float(faulty[4]) == 0. and float(faulty[6]) < 0 and float(faulty[7]) == -1.


def savedOblique(nx=32, *, gpu=False):
    from validate_oblique import ERRORS, FOURIER

    wave = dict(relativeRMS=dict.fromkeys(ERRORS, 0.05), phaseLag=dict.fromkeys(FOURIER, 0.1),
                amplitudeRatio=dict.fromkeys(FOURIER, 1.), nonFundamentalRMS=dict.fromkeys(FOURIER, 0.))
    budget = dict(differenceRMS=0., symmetricRMS=0.)
    row = dict(case='fast', nx=nx, dtype='torch.float64', dim=2, plasmaBeta=1 / 8, mu=1., gamma=5 / 3,
               wavevector=[2 * math.pi, 4 * math.pi], field=[0., 4., 0.], densityAmplitude=1e-3,
               tensileCorrection=0., cleaningSigma=None, periods=1., time=0.1, period=0.1,
               steps=10, firstDt=0.01, dtMax=None, seconds=1., msPerStep=100., wave=wave,
               initial=budget, final=budget, minima=dict(minPressure=1., minDensity=1., minU=1.),
               energyDrift=0., entropyDrift=0., scaledMomentumDrift=0.)
    if gpu:
        row.update(device='cuda', cudaGraph=dict(captures=1, warmupSteps=1, replays=9, acceptedReplays=8,
                                                 fallbackSteps=1, disabled=None, bitwiseEagerParity=True))
    return row


def saveOblique(path, row):
    path.mkdir(exist_ok=True)
    (path / 'metrics.json').write_text(json.dumps(row))
    return path


def test_saved_oblique_comparison_requires_matching_device_and_model(tmp_path):
    from validate_oblique import load, validate

    archived = saveOblique(tmp_path / 'cpu', savedOblique())
    assert load(archived)['device'] == 'cpu'
    assert load(archived)['referenceField'] == [0., 0., 0.]
    gpu = saveOblique(tmp_path / 'gpu', savedOblique(gpu=True))
    assert validate(gpu, compare_cpu=archived)
    with pytest.raises(ValueError, match='matched model and device'):
        validate(archived, saveOblique(tmp_path / 'wide', savedOblique(64, gpu=True)))

    variant = savedOblique(gpu=True)
    variant.update(referencePressure=1., referenceField=variant['field'], shiftedEnergyDrift=0.)
    saveOblique(gpu, variant)
    with pytest.raises(ValueError, match='matched CPU and CUDA models'):
        validate(gpu, compare_cpu=archived)


@pytest.mark.parametrize(('metadata', 'message'), (
    (dict(disabled='capture failed'), 'enabled CUDA replay'),
    (dict(bitwiseEagerParity=False), 'bitwise eager parity'),
    (dict(acceptedReplays=0), 'accepted CUDA replays'),
    (dict(fallbackSteps=0), 'inconsistent CUDA step counts'),
))
def test_saved_oblique_rejects_invalid_cuda_accounting(tmp_path, metadata, message):
    from validate_oblique import load

    row = savedOblique(gpu=True)
    row['cudaGraph'].update(metadata)
    with pytest.raises(ValueError, match=message):
        load(saveOblique(tmp_path, row))


def test_saved_oblique_checks_both_energy_budgets(tmp_path):
    from validate_oblique import budgetGates, load

    row = savedOblique()
    row.update(referencePressure=1., referenceField=row['field'])
    with pytest.raises(ValueError, match='shifted-energy budget'):
        load(saveOblique(tmp_path, row))
    row.update(energyDrift=1e-6, shiftedEnergyDrift=-1e-6)
    assert all(budgetGates('Balanced', load(saveOblique(tmp_path, row))))
    for key in ('energyDrift', 'shiftedEnergyDrift'):
        failed = row | {key: 1.01e-6}
        assert not all(budgetGates(key, load(saveOblique(tmp_path, failed))))
