"""Pair work, magnetic damping and explicit limits for experimental SPMHD."""

from dataclasses import replace

import pytest
import torch

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.spmhd import fastBound, refreshDensity
from warpSPH.modules.spmhd.dissipation import shockDampingRate, shockDissipation
from warpSPH.modules.timestep.spmhd import timestepLimit
from warpSPH.sample.spmhd import periodicSPMHD
from warpSPH.schemes.experimental.spmhd import spmhdStep
from warpSPH.systems.spmhd import SPMHDState, SPMHDSystem


def pair():
    _, config, _ = periodicSPMHD('uniform', 16)
    options = {'dtype': config.domain.min.dtype}
    x = torch.tensor([[0.43], [-0.43]], **options)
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


@pytest.mark.parametrize('name', ['alphaViscosity', 'alphaResistivity'])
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


def test_shock_dissipation_gradcheck():
    system, config = pair()
    s = system.state
    if s.positions.dtype != torch.float64:
        pytest.skip('gradcheck requires a fresh FP64 process')
    model = SPMHDConfig(alphaViscosity=1.3, alphaResistivity=0.8, mu=2.1)
    names = ('positions', 'supports', 'masses', 'densities', 'velocities', 'fieldOverDensity')
    values = (*(getattr(s, field) for field in names), signal(s, model))
    inputs = tuple(value.detach().requires_grad_() for value in values)

    def evaluate(*args):
        state = replace(s, **dict(zip(names, args[:-1], strict=True)))
        dissipation = shockDissipation(state, config, model, system.adjacency, args[-1])
        return tuple(dissipation)

    assert torch.autograd.gradcheck(evaluate, inputs)
