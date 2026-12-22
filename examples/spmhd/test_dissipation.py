"""Pair work, magnetic damping and explicit limits for experimental SPMHD."""

from dataclasses import replace

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.eos import idealGasEOS
from warpSPH.modules.spmhd import fastBound, refreshDensity
from warpSPH.modules.spmhd.dissipation import shockDampingRate, shockDissipation, thermalConduction
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep
from warpSPH.systems.spmhd import SPMHDState, SPMHDSystem


def pair(dim=1):
    _, config, _ = periodicSPMHD('uniform', 16, dim=dim)
    options = {'dtype': config.domain.min.dtype}
    x = torch.zeros((2, dim), **options)
    x[:, 0] = x.new_tensor([0.43, -0.43])
    if dim == 2:
        x[:, 1] = x.new_tensor([0.01, -0.03])
    v = torch.tensor([[0.55, 0.2, 0.1], [-0.15, -0.4, 0.4]], **options)
    b = torch.tensor([[0.2, 0.6, 0.8], [-0.4, 0.1, -0.3]], **options)
    ids = torch.arange(2, dtype=torch.int32)
    s = SPMHDState(
        positions=x, velocities=v, supports=x.new_full((2,), 0.25),
        masses=x.new_tensor([0.2, 0.075]), densities=x.new_ones(2),
        internalEnergies=x.new_tensor([1., 2.]), fieldOverDensity=b,
        cleaning=x.new_zeros(2), kinds=torch.zeros_like(ids),
        materials=torch.zeros_like(ids), UIDs=ids, UIDcounter=2)
    system = SPMHDSystem(state=s, domain=config.domain)
    refreshDensity(system, config)
    s.fieldOverDensity = b / s.densities[:, None]
    return system, config


def signal(state, model):
    sound = (model.gamma * (model.gamma - 1) * state.internalEnergies).sqrt()
    return fastBound(state, sound, model.mu)


@pytest.mark.parametrize('approaching', [True, False])
def test_compression_only_pair_across_periodic_seam(approaching):
    system, config = pair()
    s = system.state
    model = SPMHDConfig(alphaViscosity=1.2)
    if not approaching:
        s.velocities[:, 0].neg_()
    speed = signal(s, model)
    dissipation = shockDissipation(s, config, model, system.adjacency, speed)

    # Two isolated particles, separated by 0.14 across the periodic seam.
    # The independent cubic-spline derivative uses r/h in (1, 2).
    h = 0.125
    gradient = 0.5 / h**2 * (2 - 0.14 / h)**2
    approach = 0.7 if approaching else 0.
    mass = s.masses
    row = model.alphaViscosity * gradient * mass.flip(0) / s.densities.mean()
    force = row * (speed.mean() + 2 * approach) * approach
    torch.testing.assert_close(dissipation.acceleration[:, 0], force * s.positions.new_tensor([-1., 1.]))
    torch.testing.assert_close(dissipation.viscousHeating, 0.5 * force * approach)
    for zero in (dissipation.acceleration[:, 1:], dissipation.induction, dissipation.resistiveHeating):
        assert torch.count_nonzero(zero) == 0
    torch.testing.assert_close((mass[:, None] * dissipation.acceleration).sum(0), s.positions.new_zeros(3))
    work = (s.velocities * dissipation.acceleration).sum(1)
    torch.testing.assert_close((mass * (work + dissipation.viscousHeating)).sum(), mass.new_zeros(()))

    rate = shockDampingRate(s, config, model, system.adjacency, speed)
    torch.testing.assert_close(rate, 2 * row * (speed.mean() + 4 * approach))


def test_alfven_field_decays_and_heats_uniformly():
    model = SPMHDConfig(alphaResistivity=1., mu=1.7)
    system, config, _ = periodicSPMHD('alfven', 32, model=model)
    s = system.state
    off, _ = spmhdStep(system, 0.001, config, replace(model, alphaResistivity=0.))
    on, _ = spmhdStep(system, 0.001, config, model)
    dq = on.dqdt - off.dqdt
    heat = on.dudt - off.dudt
    transverse = s.fieldOverDensity[:, 1:]
    decay = -(transverse * dq[:, 1:]).sum(1) / transverse.square().sum(1)
    assert torch.all(decay > 0)
    assert torch.all(heat > 0)
    torch.testing.assert_close(dq[:, 0], torch.zeros_like(heat))
    torch.testing.assert_close(dq[:, 1:], -decay.mean() * transverse)
    torch.testing.assert_close(heat, heat.mean().expand_as(heat))
    torch.testing.assert_close(on.dvdt, off.dvdt, atol=0, rtol=0)
    magneticWork = (s.magneticField * dq).sum(1) / model.mu
    torch.testing.assert_close(magneticWork + heat, torch.zeros_like(heat))


def test_resistivity_handles_unequal_density_and_separating_motion():
    system, config = pair()
    s = system.state
    s.velocities[:, 0].neg_()
    model = SPMHDConfig(alphaResistivity=0.8, mu=2.7)
    dissipation = shockDissipation(s, config, model, system.adjacency, signal(s, model))
    assert torch.all(dissipation.resistiveHeating > 0)
    assert torch.count_nonzero(dissipation.induction) == 6
    assert torch.count_nonzero(dissipation.acceleration) == 0
    assert torch.count_nonzero(dissipation.viscousHeating) == 0
    fluxRate = (s.masses[:, None] * dissipation.induction).sum(0)
    torch.testing.assert_close(fluxRate, torch.zeros_like(fluxRate))
    magneticWork = (s.magneticField * dissipation.induction).sum(1) / model.mu
    power = (s.masses * (magneticWork + dissipation.resistiveHeating)).sum()
    torch.testing.assert_close(power, power.new_zeros(()))


@pytest.mark.parametrize('name', ['alphaViscosity', 'alphaResistivity', 'alphaConductivity'])
def test_large_coefficient_limits_timestep(name):
    system, config = pair()
    s = system.state
    base = timestepLimit(s, config, SPMHDConfig())
    model = SPMHDConfig(**{name: 20.})
    with pytest.raises(ValueError, match='current Verlet'):
        timestepLimit(s, config, model)
    rate = shockDampingRate(s, config, model, system.adjacency, signal(s, model))
    cap = timestepLimit(s, config, model, adjacency=system.adjacency)
    assert cap < base
    torch.testing.assert_close(cap, config.cflFactor / rate.amax())
    double = replace(model, **{name: 40.})
    torch.testing.assert_close(timestepLimit(s, config, double, adjacency=system.adjacency), cap / 2)
    for invalid in (-1., float('nan'), float('inf')):
        with pytest.raises(ValueError, match=name):
            SPMHDConfig(**{name: invalid})


def test_transverse_pair_rate_energy_and_flux():
    system, config = pair()
    s = system.state
    model = SPMHDConfig(alphaResistivity=1.2, mu=2.1, resistivitySignal='transverse')
    speed = signal(s, model)
    result = shockDissipation(s, config, model, system.adjacency, speed)

    # The independent gradient and transverse speed for this 1D pair.
    h = 0.125
    minusGradient = 0.5 / h**2 * (2 - 0.14 / h)**2
    transverseSpeed = s.positions.new_tensor(0.6**2 + 0.3**2).sqrt()
    row = model.alphaResistivity * s.masses.flip(0) * minusGradient * transverseSpeed / s.densities.mean().square()
    jump = s.magneticField.flip(0) - s.magneticField
    torch.testing.assert_close(result.induction, row[:, None] * jump)
    torch.testing.assert_close(result.resistiveHeating, 0.5 / model.mu * row * jump.square().sum(1))
    torch.testing.assert_close(shockDampingRate(s, config, model, system.adjacency, speed),
                               2 * s.densities * row)
    power = (s.magneticField * result.induction).sum(1) / model.mu
    balance = (s.masses * (power + result.resistiveHeating)).sum()
    torch.testing.assert_close(balance, balance.new_zeros(()))
    fluxRate = (s.masses[:, None] * result.induction).sum(0)
    torch.testing.assert_close(fluxRate, torch.zeros_like(fluxRate))
    capModel = replace(model, alphaResistivity=40.)
    cap = timestepLimit(s, config, capModel, adjacency=system.adjacency)
    torch.testing.assert_close(cap, config.cflFactor / (2 * s.densities * row * (40 / 1.2)).amax())


@pytest.mark.parametrize('moving', [False, True])
def test_transverse_signal_requires_transverse_motion_at_magnetic_jump(moving):
    system, config = pair()
    s = system.state
    s.velocities[:, 1:] = 0
    if not moving:
        s.velocities[:, 0] = 0
    model = SPMHDConfig(alphaResistivity=1., resistivitySignal='transverse')
    speed = signal(s, model)
    state = shockDissipation(s, config, model, system.adjacency, speed)
    fast = shockDissipation(s, config, replace(model, resistivitySignal='fast'), system.adjacency, speed)
    assert torch.count_nonzero(state.induction) == 0
    assert torch.count_nonzero(state.resistiveHeating) == 0
    assert torch.count_nonzero(shockDampingRate(s, config, model, system.adjacency, speed)) == 0
    assert torch.all(fast.resistiveHeating > 0)


def test_transverse_signal_rotates_and_ignores_bulk_velocity():
    system, config = pair(2)
    s = system.state
    # Unwrap the local pair before rotating it in the periodic square.
    s.positions[:, 0] = s.positions.new_tensor([-0.07, 0.07])
    refreshDensity(system, config)
    model = SPMHDConfig(alphaResistivity=1., resistivitySignal='transverse')
    original = shockDissipation(s, config, model, system.adjacency, signal(s, model))

    rotation = s.positions.new_tensor([[0.8, -0.6, 0.], [0.6, 0.8, 0.], [0., 0., 1.]])
    boost = s.positions.new_tensor([0.7, -0.3, 1.2])
    changed = replace(s, positions=s.positions @ rotation[:2, :2].T,
                      velocities=s.velocities @ rotation.T + boost,
                      fieldOverDensity=s.fieldOverDensity @ rotation.T)
    rotated = SPMHDSystem(state=changed, domain=config.domain)
    refreshDensity(rotated, config)
    result = shockDissipation(changed, config, model, rotated.adjacency, signal(changed, model))
    torch.testing.assert_close(result.induction, original.induction @ rotation.T)
    torch.testing.assert_close(result.resistiveHeating, original.resistiveHeating)
    torch.testing.assert_close(shockDampingRate(changed, config, model, rotated.adjacency, signal(changed, model)),
                               shockDampingRate(s, config, model, system.adjacency, signal(s, model)))


def test_transverse_signal_reduces_smooth_alfven_damping():
    model = SPMHDConfig(alphaResistivity=1., resistivitySignal='transverse')
    fastModel = replace(model, resistivitySignal='fast')
    waveHeat = []
    for nx in (32, 64):
        system, config, _ = periodicSPMHD('alfven', nx, model=model)
        s = system.state
        speed = signal(s, model)
        selected = shockDissipation(s, config, model, system.adjacency, speed)
        fast = shockDissipation(s, config, fastModel, system.adjacency, speed)
        power = (s.magneticField * selected.induction).sum(1) / model.mu
        torch.testing.assert_close(power + selected.resistiveHeating, torch.zeros_like(power))
        assert torch.all(selected.resistiveHeating > 0)
        heat = (s.masses * selected.resistiveHeating).sum()
        assert heat < 0.05 * (s.masses * fast.resistiveHeating).sum()
        waveHeat.append(heat)
    # The transverse signal supplies another factor of the particle spacing.
    assert 0.2 < waveHeat[1] / waveHeat[0] < 0.3


def test_selecting_transverse_with_zero_resistivity_is_bitwise_inactive():
    system, config = pair()
    model = SPMHDConfig(alphaViscosity=1.)
    inactive = replace(model, resistivitySignal='transverse')
    fast, _ = spmhdStep(system, 0.001, config, model)
    transverse, _ = spmhdStep(system, 0.001, config, inactive)
    for name in ('dxdt', 'dvdt', 'dudt', 'dqdt', 'dphidt'):
        assert torch.equal(getattr(fast, name), getattr(transverse, name))
    assert torch.equal(timestepLimit(system.state, config, model, adjacency=system.adjacency),
                       timestepLimit(system.state, config, inactive, adjacency=system.adjacency))


@pytest.mark.parametrize('resistivitySignal, dim', [('fast', 1), ('transverse', 2)])
def test_shock_dissipation_gradcheck(resistivitySignal, dim):
    system, config = pair(dim)
    s = system.state
    if s.positions.dtype != torch.float64:
        pytest.skip('gradcheck requires a fresh FP64 process')
    model = SPMHDConfig(alphaViscosity=1.3, alphaResistivity=0.8, mu=2.1,
                        resistivitySignal=resistivitySignal)
    magneticOnly = replace(model, alphaViscosity=0.)
    names = ('positions', 'supports', 'masses', 'densities', 'velocities', 'fieldOverDensity')
    values = (*(getattr(s, field) for field in names), signal(s, model))
    inputs = tuple(value.detach().requires_grad_() for value in values)

    def evaluate(*args):
        state = replace(s, **dict(zip(names, args[:-1], strict=True)))
        dissipation = shockDissipation(state, config, model, system.adjacency, args[-1])
        rate = shockDampingRate(state, config, magneticOnly, system.adjacency, args[-1])
        return (*dissipation, rate)

    assert torch.autograd.gradcheck(evaluate, inputs)



def test_price_conduction_matches_unequal_mass_pair_and_frozen_bound():
    system, config = pair()
    s = system.state
    model = SPMHDConfig(alphaConductivity=1.2)
    _, u, p, _ = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)
    heat = thermalConduction(s, config, model, system.adjacency, p)
    # Price (2008), equations 28 and 33, with the independent cubic gradient.
    h = 0.125
    minusGradient = 0.5 / h**2 * (2 - 0.14 / h)**2
    rhoMean = s.densities.mean()
    pressureSpeed = ((p[1] - p[0]).abs() / rhoMean).sqrt()
    row = model.alphaConductivity * s.masses.flip(0) * pressureSpeed * minusGradient / rhoMean
    torch.testing.assert_close(heat, row * (u.flip(0) - u))
    torch.testing.assert_close(shockDampingRate(s, config, model, system.adjacency, signal(s, model)),
                               2 * row)
    integratedPower = s.masses @ heat
    assert abs(float(integratedPower)) < max(1e-10, torch.finfo(heat.dtype).eps)
    assert heat[0] > 0 and heat[1] < 0 and s.masses @ (heat / u) > 0


def test_price_conduction_sensor_uses_gas_pressure_at_magnetized_contacts():
    system, config = pair()
    s = system.state
    model = SPMHDConfig(alphaConductivity=1.)
    b = s.positions.new_tensor([[0.75, 0.8, 0.], [0.75, 0.2, 0.]])
    s.fieldOverDensity = b / s.densities[:, None]
    pressure = s.densities.new_ones(2)
    s.internalEnergies = pressure / ((model.gamma - 1) * s.densities)
    assert s.internalEnergies[0] != s.internalEnergies[1]
    assert torch.count_nonzero(thermalConduction(s, config, model, system.adjacency, pressure)) == 0
    rate = shockDampingRate(s, config, model, system.adjacency, signal(s, model), pressure=pressure)
    assert torch.count_nonzero(rate) == 0

    # Total pressure can balance even when the gas-pressure sensor conducts.
    magneticPressure = b.square().sum(1) / (2 * model.mu)
    pressure = 1. - magneticPressure
    s.internalEnergies = pressure / ((model.gamma - 1) * s.densities)
    heat = thermalConduction(s, config, model, system.adjacency, pressure)
    assert torch.count_nonzero(heat) == 2
    torch.testing.assert_close(s.masses @ heat, heat.new_zeros(()))


def test_price_conduction_stage_changes_only_thermal_rate(monkeypatch):
    system, config = pair()
    model = SPMHDConfig(alphaViscosity=1., alphaResistivity=1., alphaConductivity=1.)

    def disabledConduction(*args):
        pytest.fail('The disabled conductivity branch must not launch its operator')

    with monkeypatch.context() as patch:
        patch.setattr('warpSPH.schemes.experimental.spmhd.thermalConduction', disabledConduction)
        off, _ = spmhdStep(system, 0.001, config, replace(model, alphaConductivity=0.))
    on, _ = spmhdStep(system, 0.001, config, model)
    s = system.state
    pressure = idealGasEOS(None, s.internalEnergies, None, s.densities, model.gamma)[2]
    heat = thermalConduction(s, config, model, system.adjacency, pressure)
    assert torch.count_nonzero(heat) == 2
    for key in ('dxdt', 'dvdt', 'dqdt', 'dphidt'):
        assert torch.equal(getattr(on, key), getattr(off, key))
    torch.testing.assert_close(on.dudt, off.dudt + heat)


def test_price_conduction_gradcheck():
    system, config = pair(2)
    s = system.state
    if s.positions.dtype != torch.float64:
        pytest.skip('gradcheck requires a fresh FP64 process')
    model = SPMHDConfig(alphaConductivity=0.9)
    names = ('positions', 'supports', 'masses', 'densities', 'internalEnergies')
    args = tuple(getattr(s, key).detach().requires_grad_() for key in names)

    def rates(*values):
        state = replace(s, **dict(zip(names, values, strict=True)))
        pressure = idealGasEOS(None, state.internalEnergies, None, state.densities, model.gamma)[2]
        heat = thermalConduction(state, config, model, system.adjacency, pressure)
        bound = shockDampingRate(state, config, model, system.adjacency, signal(state, model), pressure=pressure)
        return heat, bound

    assert torch.autograd.gradcheck(rates, args)
