"""Operator and budget checks for the experimental particle formulation."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.diagnostics.spmhd import budgets
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.internalEnergy import computeDudtMonaghan
from warpSPH.modules.momentum import computeMomentumConsistent
from warpSPH.modules.pressure import computePressureForceSymmetric
from warpSPH.modules.spmhd import divergenceB, fastBound, refreshDensity
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def tolerance(s):
    return 1e-10 if s.positions.dtype == torch.float64 else 4e-5


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_uniform_translation(dim):
    model = SPMHDConfig(cleaningSigma=0.2)
    system, config, _ = periodicSPMHD('uniform', 16, dim=dim, model=model)
    s = system.state
    update, _ = spmhdStep(system, 0.001, config, model)
    torch.testing.assert_close(update.dxdt, s.velocities[:, :dim])
    for rate in (update.dvdt, update.dudt, update.dqdt, update.dphidt):
        assert rate.abs().max() < tolerance(s)


def distorted(dim, model, device='cpu'):
    system, config, _ = periodicSPMHD('alfven', 16, dim=dim, model=model, device=device)
    s = system.state
    phase = 2 * torch.pi * s.positions
    s.positions += 0.015 * phase.sin()
    s.masses *= 1 + 0.07 * phase[:, 0].cos()
    s.internalEnergies += 0.2 * phase[:, -1].cos()
    s.cleaning = 0.1 * phase[:, -1].sin()
    s.velocities[:, :dim] += 0.1 * (phase + 0.3).sin()
    s.fieldOverDensity[:, 0] += 0.18 * (phase[:, -1] + 0.4).cos()
    return system, config


def hydroView(s, config, model):
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    return SimpleNamespace(**{**vars(s), 'pressures': pressure,
                              'velocities': s.velocities[:, :config.dim].contiguous()})


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_zero_field_matches_hydro(dim):
    model = SPMHDConfig(cleaningSigma=0.2)
    system, config = distorted(dim, model)
    s = system.state
    s.fieldOverDensity.zero_()
    s.cleaning.zero_()
    u, adj = spmhdStep(system, 0.001, config, model)
    hydro = hydroView(s, config, model)
    dv = computePressureForceSymmetric(hydro, config, config.supportMode, adj)
    du = computeDudtMonaghan(hydro, config, config.supportMode, adj)
    torch.testing.assert_close(u.dvdt[:, :dim], dv, atol=tolerance(s), rtol=0)
    torch.testing.assert_close(u.dudt, du, atol=tolerance(s), rtol=0)
    for rate in (u.dvdt[:, dim:], u.dqdt, u.dphidt):
        assert torch.count_nonzero(rate) == 0


@pytest.mark.parametrize('dim', [1, 2, 3])
@pytest.mark.parametrize('sigma', [None, 0., 0.2])
def test_compressing_energy_and_momentum(dim, sigma):
    model = SPMHDConfig(mu=1.7, cleaningSigma=sigma)
    system, config = distorted(dim, model)
    s = system.state
    if sigma is None:
        s.cleaning.zero_()
    u, adj = spmhdStep(system, 0.001, config, model)
    drho = computeMomentumConsistent(hydroView(s, config, model), config, None, adj)
    assert drho.abs().max() > 0.1
    rho, q, phi = s.densities, s.fieldOverDensity, s.cleaning
    # Differentiate E/m = u + v²/2 + (rho q² + phi²/rho)/(2 mu).
    mechanical = (s.velocities * u.dvdt).sum(1) + u.dudt
    magnetic = drho * q.square().sum(1) / 2 + rho * (q * u.dqdt).sum(1)
    cleaning = phi * u.dphidt / rho - 0.5 * phi.square() * drho / rho.square()
    power = (s.masses * (mechanical + (magnetic + cleaning) / model.mu)).sum()
    speed = (model.gamma * (model.gamma - 1) * s.internalEnergies
             + s.magneticField.square().sum(1) / (model.mu * rho)).sqrt()
    loss = (s.masses * phi.square() / (rho * model.mu) * (sigma or 0) * speed * 2 / s.supports).sum()
    assert abs(power + loss) < tolerance(s)
    assert (s.masses[:, None] * u.dvdt).sum(0).abs().max() < tolerance(s)
    assert (u.dudt - (model.gamma - 1) * s.internalEnergies * drho / rho).abs().max() < tolerance(s)


def test_seed_transport_and_timestep():
    model = SPMHDConfig(cleaningSigma=0.)
    system, config, _ = periodicSPMHD('divergence', 64, model=model)
    s = system.state
    div = divergenceB(system, config)
    exact = 0.04 * torch.pi * (4 * torch.pi * s.positions[:, 0]).cos()
    assert (div - exact).norm() / exact.norm() < 0.03
    u, _ = spmhdStep(system, 0.001, config, model)
    speed = fastBound(s, (model.gamma * (model.gamma - 1) * s.internalEnergies).sqrt(), model.mu)
    torch.testing.assert_close(u.dphidt, -speed * div)
    base = timestepLimit(s, config, model)
    torch.testing.assert_close(timestepLimit(s, config, replace(model, cleaningSigma=4.)), base / 4)
    s.fieldOverDensity *= 500
    assert timestepLimit(s, config, model) < base / 2


@pytest.mark.parametrize('kwargs', [{'tensileCorrection': 2}, {'mu': 0}, {'gamma': 1}, {'cleaningSigma': -1},
                                    {'mu': float('nan')}, {'cleaningSigma': float('inf')}, {'resistivitySignal': 'unknown'}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SPMHDConfig(**kwargs)


def test_half_subtraction_recovers_aligned_gas_force():
    model = SPMHDConfig(tensileCorrection=0.5)
    system, config = distorted(1, model)
    s = system.state
    refreshDensity(system, config)
    s.fieldOverDensity.zero_()
    s.fieldOverDensity[:, 0] = 4 / s.densities
    s.cleaning.zero_()
    corrected, adj = spmhdStep(system, 0.001, config, model)
    gas = computePressureForceSymmetric(hydroView(s, config, model), config, config.supportMode, adj)
    torch.testing.assert_close(corrected.dvdt[:, :1], gas, atol=5 * tolerance(s), rtol=0)
    raw, _ = spmhdStep(system, 0.001, config, replace(model, tensileCorrection=0.))
    assert (raw.dvdt[:, :1] - gas).abs().max() > 0.1


def test_nonuniform_correction_has_momentum_and_work_costs():
    model = SPMHDConfig(mu=1.7)
    system, config = distorted(2, model)
    s = system.state
    s.cleaning.zero_()
    raw, _ = spmhdStep(system, 0.001, config, model)
    half, _ = spmhdStep(system, 0.001, config, replace(model, tensileCorrection=0.5))
    force = s.masses[:, None] * (half.dvdt - raw.dvdt)
    power = (force * s.velocities).sum()
    assert force.sum(0).norm() > 1e-5
    assert power.abs() > 1e-5
    torch.testing.assert_close(half.dqdt, raw.dqdt)
    torch.testing.assert_close(half.dudt, raw.dudt)
    print(f'Half subtraction: net force {force.sum(0).tolist()}, power {float(power):.9g}')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('variant', [None, 'fast', 'transverse', 'reference', 'conduction', 'volume', 'partial'])
def test_cuda_stage_replay(variant):
    """Capture only the RHS on a valid list. Reject any deferred stale result."""
    from warpSPHCore.radiusSearch import deferVerletChecks
    model = SPMHDConfig(mu=1.7, cleaningSigma=0.2, tensileCorrection=0.5)
    if variant in ('fast', 'transverse'):
        model = replace(model, alphaViscosity=1., alphaResistivity=1., resistivitySignal=variant)
    if variant == 'volume':
        model = SPMHDConfig(mu=1.7, volumeDensity=1.)
    if variant == 'partial':
        model = SPMHDConfig(mu=1.7, volumeDensity=1., volumeExponent=0.96)
    if variant == 'conduction':
        model = replace(model, alphaConductivity=1.)
    if variant == 'reference':
        model = replace(model, tensileCorrection=0., referencePressure=1., referenceField=(0.7, -0.25, 0.4))
    cpu, cfg = distorted(2, model)
    target, _ = spmhdStep(cpu, 0.001, cfg, model)
    expectedLimit = timestepLimit(cpu.state, cfg, model, adjacency=cpu.adjacency)
    gpu, cfg = distorted(2, model, device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        spmhdStep(gpu, 0.001, cfg, model)
        timestepLimit(gpu.state, cfg, model, adjacency=gpu.adjacency)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), deferVerletChecks() as flags:
            update, _ = spmhdStep(gpu, 0.001, cfg, model)
            limit = timestepLimit(gpu.state, cfg, model, adjacency=gpu.adjacency)
        graph.replay()
        torch.testing.assert_close(limit.cpu(), expectedLimit)
        assert flags and not torch.stack(flags).any()
        for name in ('dvdt', 'dudt', 'dqdt', 'dphidt'):
            torch.testing.assert_close(getattr(update, name).cpu(), getattr(target, name),
                                       atol=tolerance(cpu.state), rtol=tolerance(cpu.state))


@pytest.mark.parametrize('settings', [
    {'referencePressure': -1.}, {'referencePressure': float('nan')},
    {'referenceField': (0., 1.)}, {'referenceField': (0., 1., float('inf'))},
    {'referencePressure': 1., 'tensileCorrection': 0.5},
    {'referenceField': (1., 0., 0.), 'tensileCorrection': 1.},
])
def test_invalid_reference_settings(settings):
    with pytest.raises(ValueError):
        SPMHDConfig(**settings)


@pytest.mark.parametrize('transport', [False, True])
def test_reference_stress_budget_on_distorted_state(transport):
    from oblique_stage import compareForces, stressForce

    model = SPMHDConfig(mu=1.7, referencePressure=1., referenceField=(0.7, -0.25, 0.4))
    if transport:
        model = replace(model, cleaningSigma=0.2, alphaViscosity=0.7, alphaResistivity=0.8)
    system, config = distorted(2, model)
    s = system.state
    if not transport:
        s.cleaning.zero_()
    update, adjacency = spmhdStep(system, 0., config, model)
    rho, b, phi = s.densities, s.magneticField, s.cleaning
    b0 = b.new_tensor(model.referenceField)
    delta = b - b0
    drho = computeMomentumConsistent(hydroView(s, config, model), config, None, adjacency)
    db = rho[:, None] * update.dqdt + drho[:, None] * s.fieldOverDensity
    mechanical = update.dudt + (s.velocities * update.dvdt).sum(1)
    fieldRate = (delta * db).sum(1) / rho - delta.square().sum(1) * drho / (2 * rho.square())
    cleaningRate = phi * update.dphidt / rho - phi.square() * drho / (2 * rho.square())
    power = (s.masses * (mechanical - model.referencePressure * drho / rho.square()
                         + (fieldRate + cleaningRate) / model.mu)).sum()
    sound = idealGasEOS(None, s.internalEnergies, None, rho, model.gamma)[3]
    decay = (model.cleaningSigma or 0) * fastBound(s, sound, model.mu) * 2 / s.supports
    expectedLoss = (s.masses * decay * phi.square() / (model.mu * rho)).sum()
    assert abs(power + expectedLoss) < tolerance(s)
    assert (s.masses[:, None] * update.dvdt).sum(0).norm() < tolerance(s)

    baseline = replace(model, referencePressure=0., referenceField=(0., 0., 0.))
    original, _ = spmhdStep(system, 0., config, baseline)
    for name in ('dxdt', 'dudt', 'dqdt', 'dphidt'):
        assert torch.equal(getattr(update, name), getattr(original, name))
    originalBudget = budgets(system, config, baseline)
    shiftedBudget = budgets(system, config, model)
    assert all(torch.equal(shiftedBudget[key], value) for key, value in originalBudget.items())
    expected = ((s.masses / rho) * (model.referencePressure + delta.square().sum(1) / (2 * model.mu))).sum()
    expected += shiftedBudget['kinetic'] + shiftedBudget['thermal'] + shiftedBudget['cleaning']
    torch.testing.assert_close(shiftedBudget['shiftedTotal'], expected)

    if not transport:
        pressure = idealGasEOS(None, s.internalEnergies, None, rho, model.gamma)[2]
        _, _, _, alternatives, _ = compareForces(system, config, pressure, b0, model)
        paired = alternatives['energyPairedShift']
        constant = alternatives['constantTensorShift']
        torch.testing.assert_close(update.dvdt, paired, rtol=0, atol=tolerance(s))
        assert (paired - constant).abs().amax() > 1e-3
        fluxMetric = stressForce(system, config, b0[None, :, None] * delta[:, None, :2] / model.mu)
        torch.testing.assert_close(constant - paired, fluxMetric, rtol=0, atol=tolerance(s))
        assert (s.masses[:, None] * s.velocities * (constant - paired)).sum().abs() > 1e-5


def test_reference_pressure_and_field_are_independent():
    base = SPMHDConfig()
    system, config = distorted(1, base)
    s = system.state
    refreshDensity(system, config)
    field = (4., 0., 0.)
    s.velocities[:, 1:].zero_()
    s.fieldOverDensity = s.magneticField.new_tensor(field) / s.densities[:, None]
    model = SPMHDConfig(referenceField=field)
    update, adjacency = spmhdStep(system, 0., config, model)
    gasState = hydroView(s, config, model)
    gas = computePressureForceSymmetric(gasState, config, config.supportMode, adjacency)
    torch.testing.assert_close(update.dvdt[:, :1], gas, rtol=0, atol=tolerance(s))
    drho = computeMomentumConsistent(gasState, config, None, adjacency)
    db = s.densities[:, None] * update.dqdt + drho[:, None] * s.fieldOverDensity
    assert db.abs().max() < tolerance(s)

    shifted = replace(model, referencePressure=1.)
    updateShift, _ = spmhdStep(system, 0., config, shifted)
    gasState.pressures -= shifted.referencePressure
    gasShift = computePressureForceSymmetric(gasState, config, config.supportMode, adjacency)
    torch.testing.assert_close(updateShift.dvdt[:, :1], gasShift, rtol=0, atol=tolerance(s))
    assert (gas - gasShift).abs().max() > 1e-2

    s.fieldOverDensity.zero_()
    pressureOnly = SPMHDConfig(referencePressure=1.)
    pressureUpdate, _ = spmhdStep(system, 0., config, pressureOnly)
    torch.testing.assert_close(pressureUpdate.dvdt, updateShift.dvdt, rtol=0, atol=tolerance(s))


def test_reference_equilibrium_on_disordered_particles():
    model = SPMHDConfig(referencePressure=1., referenceField=(2., 2.5, -1.1))
    system, config = distorted(2, model)
    s = system.state
    refreshDensity(system, config)
    s.internalEnergies = model.referencePressure / ((model.gamma - 1) * s.densities)
    s.fieldOverDensity = s.positions.new_tensor(model.referenceField) / s.densities[:, None]
    s.velocities.zero_()
    update, _ = spmhdStep(system, 0., config, model)
    baseline, _ = spmhdStep(system, 0., config, SPMHDConfig())
    assert update.dvdt.abs().max() < tolerance(s)
    assert baseline.dvdt.abs().max() > 1e-2


def test_reference_stress_directional_autograd():
    model = SPMHDConfig(referencePressure=1., referenceField=(0.7, -0.25, 0.4))
    system, config = distorted(2, model)
    s = system.state
    if s.positions.dtype != torch.float64:
        pytest.skip('finite-difference gradient check requires FP64')
    base = s.fieldOverDensity.clone()
    seed = s.velocities.roll(1, dims=0).contiguous()

    def force(scale):
        s.fieldOverDensity = base + scale * seed
        update, _ = spmhdStep(system, 0., config, model)
        return (update.dvdt * s.velocities).sum()

    scale = s.positions.new_tensor(0.02, requires_grad=True)
    assert torch.autograd.gradcheck(force, (scale,), atol=2e-7, rtol=1e-4)


def test_volume_variant_cannot_be_mislabeled_as_baseline(tmp_path):
    from brio_wu import runBrioWu
    from oblique import runOblique
    from periodic import runControl

    model = SPMHDConfig(volumeDensity=1.)
    for run, args in ((runBrioWu, (64, replace(model, gamma=2.))),
                      (runOblique, ('slow', 32, model)), (runControl, ('alfven', 64, model))):
        with pytest.raises(ValueError, match='vortex'):
            run(*args, exportRoot=tmp_path / 'unused')
    assert not (tmp_path / 'unused').exists()
