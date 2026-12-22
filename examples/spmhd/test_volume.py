"""Static checks for the constrained volume, physical work and guide field."""
from dataclasses import replace

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import induction, refreshDensity
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep


def distortedVolume(dim, model):
    system, config, _ = periodicSPMHD('uniform', 16, dim=dim)
    state = system.state
    phase = 2 * torch.pi * state.positions
    angle = phase[:, 0]
    state.positions = state.positions + 0.01 * phase.sin()
    state.masses = state.masses * (1 + 0.07 * (angle + 0.7).cos())
    state.velocities = torch.stack((0.18 * (angle + 0.2).sin(), 0.12 * (angle - 0.3).cos(),
                                    0.07 * angle.sin()), dim=1)
    refreshDensity(system, config, volumeDensity=model.volumeDensity, volumeExponent=model.volumeExponent)
    pressure = 1.1 + 0.2 * (angle - 0.2).sin()
    field = torch.stack((0.4 + 0.08 * (angle + 0.3).cos(), 0.24 + 0.1 * angle.sin(),
                         -0.1 + 0.12 * phase[:, -1].sin()), dim=1)
    state.internalEnergies = pressure / ((model.gamma - 1) * state.densities)
    state.fieldOverDensity = field / state.densities[:, None]
    return system, config


def instantaneousRates(system, config, model):
    update, _ = spmhdStep(system, 0., config, model)
    state = system.state
    rho = state.densities
    pressure = idealGasEOS(None, state.internalEnergies, None, rho, model.gamma)[2]
    # Use the implemented pressure work to recover the predicted density rate.
    drho = update.dudt * rho.square() / pressure
    db = rho[:, None] * update.dqdt + drho[:, None] * state.fieldOverDensity
    return update, pressure, drho, db


def tolerance(state):
    return 1e-10 if state.positions.dtype == torch.float64 else 4e-5


@pytest.mark.parametrize('exponent', [1., 0.96])
def test_volume_density_work_and_physical_energy(exponent):
    model = SPMHDConfig(mu=1.7, volumeDensity=1.1, volumeExponent=exponent)
    system, config = distortedVolume(2, model)
    s = system.state
    initialPosition = s.positions.clone()
    update, _, drho, db = instantaneousRates(system, config, model)
    rho, mass, field = s.densities, s.masses, s.magneticField
    refreshDensity(system, config)
    rawDensity = s.densities
    rawVolumes = mass / rawDensity
    oldScale = rawVolumes.sum() * model.volumeDensity / mass.sum()
    if exponent == 1.:
        assert torch.equal(rho, rawDensity * oldScale)
    else:
        torch.testing.assert_close(rho, rawDensity * oldScale.pow(exponent))
    _, rawDilation = induction(system, config)
    volume = (mass / rho).sum()
    volumeRate = (1 - exponent) * volume * (rawVolumes * rawDilation).sum() / rawVolumes.sum()
    eps, fdTol = (1e-5, 2e-7) if rho.dtype == torch.float64 else (1e-3, 3e-3)
    densitySamples = []
    for sign in (-1., 1.):
        s.positions = initialPosition + sign * eps * s.velocities[:, :config.dim]
        refreshDensity(system, config, volumeDensity=model.volumeDensity, volumeExponent=model.volumeExponent)
        densitySamples.append(s.densities)
    measuredDrho = (densitySamples[1] - densitySamples[0]) / (2 * eps)
    torch.testing.assert_close(drho, measuredDrho, rtol=fdTol, atol=fdTol)
    assert drho.abs().max() > 0.05

    # Entropy is materially constant when the physical work uses the actual
    # derivative of the constrained density, not a corrected energy ledger.
    entropyRate = (update.dudt - (model.gamma - 1) * s.internalEnergies * measuredDrho / rho)
    assert entropyRate.abs().max() < 2 * fdTol
    dThermal = update.dudt
    dMagnetic = (field * db).sum(1) / (model.mu * rho) - field.square().sum(1) * drho / (2 * model.mu * rho.square())
    dKinetic = (s.velocities * update.dvdt).sum(1)
    tol = tolerance(s)
    assert (mass * (dThermal + dMagnetic + dKinetic)).sum().abs() < tol
    assert (mass[:, None] * update.dvdt).sum(0).abs().max() < tol
    measuredVolumeRate = -(mass * drho / rho.square()).sum()
    torch.testing.assert_close(measuredVolumeRate, volumeRate, atol=tol / 4, rtol=0.)
    finiteDifferenceVolumeRate = ((mass / densitySamples[1]).sum() - (mass / densitySamples[0]).sum()) / (2 * eps)
    torch.testing.assert_close(measuredVolumeRate, finiteDifferenceVolumeRate, atol=fdTol, rtol=fdTol)
    if exponent == 1.:
        torch.testing.assert_close(volume, mass.sum() / model.volumeDensity)
    else:
        assert volumeRate.abs() > 1e-6

    # Exercise the accepted-state hook independently of any trajectory.
    s.positions = initialPosition
    system.finalize(system, 0., ((system.adjacency,),), (), config=config, schemeConfig=model)
    torch.testing.assert_close(s.densities, rho)
    torch.testing.assert_close((mass / s.densities).sum(), volume)


@pytest.mark.parametrize('exponent', [1., 0.96])
def test_volume_constraint_retains_raw_field_rate_and_scales_pressure_offset(exponent):
    model = SPMHDConfig(mu=1.7, volumeDensity=1., volumeExponent=exponent)
    system, config = distortedVolume(2, model)
    s = system.state
    update, pressure, _, db = instantaneousRates(system, config, model)
    constrainedDensity = s.densities
    b = s.magneticField
    s.internalEnergies = (pressure + 2.3) / ((model.gamma - 1) * constrainedDensity)
    offset, _, _, _ = instantaneousRates(system, config, model)
    raw = replace(model, volumeDensity=None, volumeExponent=1.)
    refreshDensity(system, config)
    s.internalEnergies = pressure / ((model.gamma - 1) * s.densities)
    s.fieldOverDensity = b / s.densities[:, None]
    base, _, _, baseDb = instantaneousRates(system, config, raw)
    torch.testing.assert_close(baseDb, db, atol=tolerance(s), rtol=0.)
    assert (offset.dvdt - base.dvdt).abs().max() > 0.02
    densityScale = constrainedDensity[0] / s.densities[0]
    s.internalEnergies = (pressure + 2.3) / ((model.gamma - 1) * s.densities)
    baseOffset, _, _, _ = instantaneousRates(system, config, raw)
    expected = (1 - exponent) / densityScale * (baseOffset.dvdt - base.dvdt)
    torch.testing.assert_close(offset.dvdt - update.dvdt, expected, atol=tolerance(s), rtol=0.)
    if exponent != 1.:
        assert expected.abs().max() > 20 * tolerance(s)


@pytest.mark.parametrize('exponent', [1., 0.96])
def test_volume_constraint_preserves_aligned_field_and_retains_paired_stress(exponent):
    model = SPMHDConfig(volumeDensity=1., volumeExponent=exponent)
    system, config = distortedVolume(1, model)
    s = system.state
    s.velocities[:, 1:].zero_()
    s.fieldOverDensity = s.positions.new_tensor([4., 0., 0.]) / s.densities[:, None]
    guided, pressure, _, db = instantaneousRates(system, config, model)
    s.fieldOverDensity.zero_()
    gas, _, _, _ = instantaneousRates(system, config, model)
    tol = tolerance(s)
    assert db.abs().max() < tol
    torch.testing.assert_close(guided.dudt, gas.dudt, atol=tol, rtol=0.)
    # An aligned constant field has the opposite normal force from a
    # constant gas pressure of the same magnitude, after both are projected.
    magneticPressure = 4.**2 / (2 * model.mu)
    s.internalEnergies = (pressure + magneticPressure) / ((model.gamma - 1) * s.densities)
    shiftedGas, _, _, _ = instantaneousRates(system, config, model)
    torch.testing.assert_close(guided.dvdt - gas.dvdt, gas.dvdt - shiftedGas.dvdt, atol=tol, rtol=0.)


def test_volume_constraint_uniform_gas_has_no_particle_force():
    model = SPMHDConfig(volumeDensity=1.)
    system, config = distortedVolume(2, model)
    s = system.state
    s.fieldOverDensity.zero_()
    for pressure in (0.2, 4.):
        s.internalEnergies = pressure / (s.densities * (model.gamma - 1))
        update, _, _, _ = instantaneousRates(system, config, model)
        assert update.dvdt.abs().max() < tolerance(s)


@pytest.mark.parametrize('setting,value', [
    ('volumeDensity', 0.), ('volumeDensity', -1.), ('volumeDensity', float('nan')),
    ('volumeDensity', float('inf')), ('referencePressure', 1.), ('referenceField', (1., 0., 0.)),
    ('tensileCorrection', 0.5), ('cleaningSigma', 0.),
    ('alphaViscosity', 1.), ('alphaResistivity', 1.), ('alphaConductivity', 1.),
])
def test_volume_constraint_rejects_invalid_or_unpaired_settings(setting, value):
    settings = dict(volumeDensity=1.) | {setting: value}
    with pytest.raises(ValueError, match='volumeDensity'):
        SPMHDConfig(**settings)


@pytest.mark.parametrize('volumeDensity,exponent', [
    (None, 0.96), (1., 0.), (1., -0.1), (1., 1.0001), (1., float('nan')), (1., float('inf')),
])
def test_volume_exponent_requires_a_volume_target_and_valid_range(volumeDensity, exponent):
    with pytest.raises(ValueError, match='volumeExponent'):
        SPMHDConfig(volumeDensity=volumeDensity, volumeExponent=exponent)


@pytest.mark.parametrize('exponent', [1., 0.96])
def test_volume_constraint_supports_position_derivatives(exponent):
    model = SPMHDConfig(volumeDensity=1., volumeExponent=exponent)
    system, config = distortedVolume(2, model)
    s = system.state
    x = s.positions
    if x.dtype != torch.float64:
        pytest.skip('finite-difference gradient check requires FP64')
    direction = s.velocities[:, :config.dim].contiguous()

    def force(scale):
        # The two finite-difference points remain inside the fixed Verlet skin.
        s.positions = x + scale * direction
        update, _ = spmhdStep(system, 0., config, model)
        return (update.dvdt * s.velocities).sum()

    shift = x.new_tensor(0., requires_grad=True)
    derivative, = torch.autograd.grad(force(shift), shift)
    eps = x.new_tensor(1e-6)
    finiteDifference = (force(eps) - force(-eps)) / (2 * eps)
    torch.testing.assert_close(derivative, finiteDifference, atol=2e-7, rtol=1e-5)
