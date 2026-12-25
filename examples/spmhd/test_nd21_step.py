"""Frozen derivative fixtures for NDSPMHD v2.1's leapfrog and output clock."""
from dataclasses import replace

import pytest
import torch

from warpSPH.modules.spmhd.nd21 import ND21Rates
from warpSPH.modules.timestep.nd21 import nextTimestep, timestepLimit
from warpSPH.schemes.experimental import nd21
from warpSPH.systems.nd21 import ND21Config, ND21State, ND21System


def controls():
    x = torch.tensor((-.1, .1), dtype=torch.float64)
    zeros = torch.zeros_like(x)
    ones = torch.ones_like(x)
    state = ND21State(x, ones * .07, ones, ones * .15, ones * .3, zeros, ones * .75,
                      ones * .4, ones * .8, x.new_tensor((.999, .1)), ones)
    first = ND21Rates(ones * .7, ones * .2, ones * .1, ones * -.4, ones * .7, ones * 4,
                      ones * -.3, ones * .2, x.new_tensor(.04), x.new_tensor(.06), x.new_tensor(1e-20))
    second = first._replace(dvx=ones * 1.4, dvy=ones * -.5, dbx=ones * -.2, dby=ones * .1,
                            den=ones * .3, dalpha=ones * 3, dh=ones * -.3)
    return state, first, second


def test_nd21_initial_dump_and_zero_step(monkeypatch):
    state, rates, _ = controls()
    calls = []

    def derivatives(predictor, config):
        calls.append(predictor)
        return replace(predictor, h=predictor.h + .01, rho=predictor.rho * 2, omega=predictor.omega + .1), rates

    monkeypatch.setattr(nd21, '_derivatives', derivatives)
    config = ND21Config()
    start = nd21.initializeND21(state, config)
    assert len(calls) == 1 and calls[0] is state
    assert start.outputDue and start.outputIndex == start.step == start.t == start.dt == 0
    one = nd21.nd21Step(start, config)
    assert len(calls) == 2 and one.step == 1 and one.t == one.lastDt == 0
    assert not one.outputDue and one.outputIndex == 0
    assert one.dt == config.outputInterval
    assert torch.equal(one.state.h, start.state.h)
    assert torch.equal(one.state.rho, 2 * start.state.rho)
    assert torch.equal(one.state.x, start.state.x)


def test_nd21_full_predictor_and_trapezoid_corrector(monkeypatch):
    state, first, second = controls()
    dt = .0025
    seen = []

    def derivatives(predictor, config):
        seen.append(predictor)
        return replace(predictor, h=predictor.h * 3, rho=predictor.rho * 1.1,
                       omega=predictor.omega * .8), second

    monkeypatch.setattr(nd21, '_derivatives', derivatives)
    config = ND21Config()
    system = nd21.nd21Step(ND21System(state, first, .001, dt, step=18), config)
    predictor, = seen
    expectedX = state.x + dt * state.vx + .5 * dt**2 * first.dvx
    assert torch.equal(system.state.x, expectedX)
    assert torch.equal(predictor.rho, state.rho)
    assert torch.equal(system.state.rho, state.rho * 1.1)
    assert torch.equal(system.state.omega, state.omega * .8)
    for field in ('vx', 'vy', 'bx', 'by', 'en', 'alpha', 'h'):
        old = getattr(state, field)
        rate = getattr(first, 'd' + field)
        newRate = getattr(second, 'd' + field)
        predicted = old + dt * rate
        accepted = old + .5 * dt * (rate + newRate)
        if field == 'alpha':
            predicted, accepted = predicted.clamp_max(1.), accepted.clamp_max(1.)
        torch.testing.assert_close(getattr(predictor, field), predicted, rtol=0, atol=0)
        torch.testing.assert_close(getattr(system.state, field), accepted, rtol=0, atol=0)
    assert system.lastDt == dt and system.step == 19 and system.t == pytest.approx(.0035)
    assert system.dt == pytest.approx(.0065)
    assert torch.equal(system.rates.dvx, second.dvx)
    assert torch.equal(system.rates.drho, second.drho)
    accepted = system.state
    assert torch.equal(accepted.u, accepted.en)
    assert torch.equal(accepted.p, accepted.u * accepted.rho)
    expectedEnergy = accepted.u + .5 * (accepted.vx**2 + accepted.vy**2) + (
        .5 * (accepted.bx**2 + accepted.by**2) / accepted.rho)
    torch.testing.assert_close(accepted.specificEnergy, expectedEnergy, rtol=0, atol=0)


def test_nd21_predictor_reflection_sets_saved_normal_velocity(monkeypatch):
    state, first, second = controls()
    config = ND21Config()
    state = replace(state, x=state.x.new_tensor((config.xmax - .0001, .1)))
    seen = []

    def derivatives(predictor, config):
        seen.append(predictor)
        return predictor, second

    monkeypatch.setattr(nd21, '_derivatives', derivatives)
    dt = .002
    result = nd21.nd21Step(ND21System(state, first, .001, dt, step=1), config)
    predictor, = seen
    unreflectedX = state.x[0] + dt * state.vx[0] + .5 * dt**2 * first.dvx[0]
    assert predictor.x[0] == config.xmax - (unreflectedX - config.xmax)
    savedVx = -(state.vx[0] + dt * first.dvx[0])
    assert predictor.vx[0] == savedVx
    assert result.state.vx[0] == savedVx + .5 * dt * (first.dvx[0] + second.dvx[0])
    assert result.state.x[0] == predictor.x[0]


def test_nd21_clock_uses_only_active_bounds_and_preserves_final_next_step():
    _, rates, _ = controls()
    config = ND21Config()
    assert timestepLimit(rates, config) == pytest.approx(.012)
    assert timestepLimit(rates._replace(dtForce=.008), config) == pytest.approx(.002)
    dt, index, output, finished = nextTimestep(rates, config, .006, 19, 0)
    assert dt == pytest.approx(.004) and index == 0 and not output and not finished
    dt, index, output, finished = nextTimestep(rates, config, .01, 20, 0)
    assert dt == pytest.approx(.01) and index == 1 and output and not finished
    dt, index, output, finished = nextTimestep(rates, config, .1, 758, 9)
    assert dt == pytest.approx(.01) and index == 10 and output and finished
