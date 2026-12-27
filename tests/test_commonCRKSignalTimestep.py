"""Galilean-invariant startup and recurring limits of the common CRK policy."""
from types import SimpleNamespace

import pytest
import torch

from warpSPH.configurations.crkSPH import CRKSPHConfig
from warpSPH.modules.timestep.compressible import computeTimestep
from warpSPH.runner import RunConfiguration
from warpSPH.cases.compressible.noh import nohCase
from warpSPHCore import KernelFunctions, sphKernel_xi


def fixture(velocities, u=1e-8, max_dt=.01):
    state = SimpleNamespace(
        velocities=velocities, densities=torch.ones_like(velocities[:, 0]), materials=None,
        internalEnergies=torch.full_like(velocities[:, 0], u),
        supports=torch.full_like(velocities[:, 0], 4/256),
    )
    config = SimpleNamespace(adaptiveDt=True, cflFactor=.15, n_h=4., kernel=KernelFunctions.B7,
                             dim=velocities.shape[1], dx=1/256, targetNeighbors=8.,
                             minDt=1e-10, maxDt=max_dt, dt=None, dtGrowthFactor=1.1)
    scheme = CRKSPHConfig(gamma=5/3, commonDefaults=True)
    return SimpleNamespace(state=state), config, scheme


@pytest.mark.parametrize("boost", [0., 13., -123.])
def test_opposing_streams_respect_pair_speed_even_when_boosted(boost):
    vel = torch.tensor([[-1.], [1.]]) + boost
    system, config, scheme = fixture(vel)
    first = computeTimestep(system, config, scheme)
    assert first == pytest.approx(.15/256/2)
    # Pair motion later outruns any prior growth cap.
    system.state.velocities = 2 * (vel - boost) + boost
    second = computeTimestep(system, config, scheme, dt=first)
    assert second == pytest.approx(first.item() / 2)


def test_diagonal_bound_covers_all_pair_speeds_and_is_device_differentiable():
    velocity = torch.tensor([[-2., 1.], [-1., -2.], [1., .5]], requires_grad=True)
    system, config, scheme = fixture(velocity)
    limit = computeTimestep(system, config, scheme)
    exact_pair = torch.cdist(velocity, velocity).max()
    assert limit <= .15/256/exact_pair
    expected = .15/256 / (18.**.5)
    assert limit.item() == pytest.approx(expected)
    limit.backward()
    assert torch.isfinite(velocity.grad).all()
    assert torch.linalg.vector_norm(velocity.grad).item() > 0.


def test_uniform_translation_keeps_acoustic_limit_and_growth():
    vel = torch.full((4, 2), 50.)
    system, config, scheme = fixture(vel, u=.9)
    xi = float(sphKernel_xi(config.kernel.value, config.dim))
    initial = computeTimestep(system, config, scheme)
    assert initial.item() == pytest.approx(.15*(4/256)/xi)
    previous = initial * .25
    assert computeTimestep(system, config, scheme, dt=previous).item() == pytest.approx(previous.item()*1.1)


def test_legacy_timestep_keeps_acoustic_only_limit():
    system, config, scheme = fixture(torch.tensor([[-1.], [1.]]))
    scheme.commonDefaults = False
    assert computeTimestep(system, config, scheme).item() == pytest.approx(config.maxDt)


def test_noh_case_resolves_protected_first_and_recurring_step():
    conf = RunConfiguration(nohCase.name, solver={"scheme":"CRKSPH", "commonDefaults":True},
                            params={"uAmbient": 1e-8}, simulation={"device":"cpu","nx":256})
    ctx = conf.prepare(nohCase)
    system = ctx.case.buildSystem(ctx)
    ctx.config.dt = None
    first = ctx.case.timestep(ctx, system)
    assert first.item() == pytest.approx(.15*(2/256)/2, rel=5e-6)
    ctx.config.dt = first
    system.state.velocities *= 1.5
    assert ctx.case.timestep(ctx, system).item() == pytest.approx(first.item()/1.5)


@pytest.mark.parametrize("boost", [0., 30.])
def test_cold_uniform_translation_uses_max_dt(boost):
    system, config, scheme = fixture(torch.full((4, 1), boost), u=0.)
    first = computeTimestep(system, config, scheme)
    assert first.item() == pytest.approx(config.maxDt)
    assert computeTimestep(system, config, scheme, dt=first/2).item() == pytest.approx(
        config.maxDt * .5 * config.dtGrowthFactor)


def test_cold_uniform_timestep_has_zero_reverse_and_forward_derivatives():
    system, config, scheme = fixture(torch.zeros(4, 2), u=0.)
    state = system.state

    def timestep(velocities, supports, energy):
        staged = SimpleNamespace(**vars(state))
        staged.velocities = velocities
        staged.supports = supports
        staged.internalEnergies = energy
        return computeTimestep(SimpleNamespace(state=staged), config, scheme)

    inputs = tuple(x.requires_grad_() for x in (state.velocities, state.supports, state.internalEnergies))
    dt = timestep(*inputs)
    assert dt.item() == pytest.approx(config.maxDt)
    for gradient in torch.autograd.grad(dt, inputs):
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)
    with torch.autograd.forward_ad.dual_level():
        dual = tuple(torch.autograd.forward_ad.make_dual(x, torch.ones_like(x)) for x in inputs)
        _, tangent = torch.autograd.forward_ad.unpack_dual(timestep(*dual))
        torch.testing.assert_close(tangent, torch.zeros_like(tangent), rtol=0, atol=0)
