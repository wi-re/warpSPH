"""Operator and budget checks for the experimental particle formulation."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.internalEnergy import computeDudtMonaghan
from warpSPH.modules.momentum import computeMomentumConsistent
from warpSPH.modules.pressure import computePressureForceSymmetric
from warpSPH.modules.spmhd import divergenceB, fastBound, timestepLimit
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


@pytest.mark.parametrize('kwargs', [{'mu': 0}, {'gamma': 1}, {'cleaningSigma': -1},
                                    {'mu': float('nan')}, {'cleaningSigma': float('inf')}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        SPMHDConfig(**kwargs)
