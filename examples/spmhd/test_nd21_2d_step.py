"""Frozen derivative fixtures for the NDSPMHD periodic leapfrog."""
from dataclasses import replace

import pytest
import torch

from warpSPH.modules.spmhd.nd21_2d import ND21Rates2D
from warpSPH.schemes.experimental import nd21_2d
from warpSPH.systems.nd21_2d import ND21State2D, ND21System2D, nd21Config2D


def fixture():
    x = torch.tensor(((.499, -.498), (.1, .2)), dtype=torch.float64)
    v = x.new_tensor(((.3, -.4, 2.), (.6, -.1, -1.)))
    b = x.new_tensor(((1., -.3, .4), (1., .4, -.1)))
    one = x.new_ones(len(x))
    state = ND21State2D(x, v, b, one * .02, one * 2., one * .1, one * .8,
                        x.new_tensor((.999, .1)), one, one * .02)
    first = ND21Rates2D(v * 2., b * -.4, one * .4, one * 3., one * .6, one * .7,
                        one * .1, x.new_tensor(.04), x.new_tensor(.06), x.new_tensor(1e-6),
                        one * .5, b * 1e3)
    second = first._replace(dv=v * -3., db=b * .1, den=one * .2, dpsi=one * -.1, dh=one * .4)
    return state, first, second


def test_nd21_2d_controls_and_primitives():
    wave, vortex = nd21Config2D(), nd21Config2D('morstang')
    assert (wave.ikernel, wave.imhd, wave.ihvar) == (3, 1, 3)
    assert (vortex.ikernel, vortex.imhd, vortex.ihvar) == (0, 11, 2)
    assert vortex.xmin == (-.5, -.5) and vortex.xmax == (.5, .5)
    assert wave.xmax == pytest.approx((2 / (3. ** .5), 2.))
    state, _, _ = fixture()
    torch.testing.assert_close(state.magneticField(wave), state.b * state.rho[:, None])
    assert state.magneticField(vortex) is state.b
    torch.testing.assert_close(state.pressure(wave), (wave.gamma - 1.) * state.rho * state.en)
    expectedEnergy = state.en + state.v.square().sum(dim=1) * .5 + state.b.square().sum(dim=1)
    torch.testing.assert_close(state.totalSpecificEnergy(wave), expectedEnergy)
    with pytest.raises(ValueError, match='idivbzero'):
        replace(wave, idivbzero=1)


def test_nd21_2d_initial_rates_and_clock(monkeypatch):
    state, first, _ = fixture()
    config = replace(nd21Config2D(), endTime=.006, outputInterval=.006)
    calls = []

    def derivatives(predict, config):
        calls.append(predict)
        return replace(predict, h=predict.h + .01), first

    monkeypatch.setattr(nd21_2d, '_derivatives', derivatives)
    initial = nd21_2d.initializeND21(state, config)
    assert calls[0] is state
    assert initial.outputDue and not initial.finished
    assert initial.step == initial.t == initial.dt == 0
    zero = nd21_2d.nd21Step(initial, config)
    assert zero.step == 1 and zero.t == zero.lastDt == 0
    assert zero.dt == config.outputInterval and not zero.outputDue
    end = nd21_2d.nd21Step(zero, config)
    assert end.step == 2 and end.t == end.lastDt == config.endTime
    assert end.outputDue and end.finished and end.outputIndex == 1
    assert len(calls) == 3
    with pytest.raises(ValueError, match='field b'):
        nd21_2d.initializeND21(replace(state, b=state.b[:, :2]), config)


@pytest.mark.parametrize('ihvar', [2, 3])
@pytest.mark.parametrize('idivbzero', [0, 2])
def test_nd21_2d_corrector_retains_predictor_rates(monkeypatch, ihvar, idivbzero):
    state, first, second = fixture()
    config = replace(nd21Config2D('morstang'), ihvar=ihvar, idivbzero=idivbzero)
    dt = .008
    calls = []

    def derivatives(predict, config):
        calls.append(predict)
        return replace(predict, h=predict.h * 2., rho=predict.rho * 1.1,
                       omega=predict.omega * .9), second

    monkeypatch.setattr(nd21_2d, '_derivatives', derivatives)
    result = nd21_2d.nd21Step(ND21System2D(state, first, dt=dt), config)
    assert result.rates is second
    predict, = calls
    expectedX = state.x + dt * state.v[:, :2] + .5 * dt**2 * first.dv[:, :2]
    torch.testing.assert_close(predict.x, expectedX)
    expectedX[0] += torch.tensor((-1., 1.), dtype=torch.float64)
    torch.testing.assert_close(result.state.x, expectedX)
    torch.testing.assert_close(result.state.rho, state.rho * 1.1)
    torch.testing.assert_close(result.state.omega, state.omega * .9)
    for field in ('v', 'b', 'en', 'alpha', 'h', 'psi'):
        original, old, new = getattr(state, field), getattr(first, 'd' + field), getattr(second, 'd' + field)
        predicted, accepted = original + dt * old, original + .5 * dt * (old + new)
        if field == 'alpha':
            predicted, accepted = predicted.clamp_max(1.), accepted.clamp_max(1.)
        if field == 'h' and ihvar == 3:
            accepted = 2. * predicted
        if field == 'psi' and not idivbzero:
            predicted = accepted = original
        torch.testing.assert_close(getattr(predict, field), predicted, rtol=0., atol=1e-15)
        torch.testing.assert_close(getattr(result.state, field), accepted, rtol=0., atol=1e-15)
    assert result.dt == pytest.approx(config.outputInterval - dt)


def test_nd21_2d_periodic_native_endpoint_and_crossings():
    x = torch.tensor(((.5, -.5), (-.501, .502), (.504, -.506)), dtype=torch.float64)
    expected = x.new_tensor(((.5, -.5), (.499, -.498), (-.496, .494)))
    torch.testing.assert_close(nd21_2d._wrap(x, nd21Config2D('morstang')), expected)


@pytest.mark.parametrize(('dtClean', 'expected'), [(.002, .0006), (1., .01)])
def test_nd21_2d_constrained_cleaning_scalar_and_separate_clock(monkeypatch, dtClean, expected):
    state, first, second = fixture()
    config = replace(nd21Config2D('morstang'), cleanSigma=.3)
    rates = second._replace(dtClean=state.x.new_tensor(dtClean))
    dt = .001
    seen = []

    def derivatives(predict, config):
        seen.append(predict)
        return predict, rates

    monkeypatch.setattr(nd21_2d, '_derivatives', derivatives)
    result = nd21_2d.nd21Step(ND21System2D(state, first, dt=dt), config)
    predict, = seen
    torch.testing.assert_close(predict.psi, state.psi + dt * first.dpsi)
    torch.testing.assert_close(result.state.psi, state.psi + .5 * dt * (first.dpsi + second.dpsi))
    # The stage db already includes cleaning. gradPsi is retained for reporting.
    torch.testing.assert_close(result.state.b, state.b + .5 * dt * (first.db + second.db))
    assert result.rates.dtCourant == second.dtCourant
    assert result.rates.dtClean == dtClean
    assert result.dt == pytest.approx(min(expected, config.outputInterval - dt))
    with pytest.raises(ValueError, match='requires idivbzero=0'):
        replace(config, idivbzero=2)
    with pytest.raises(ValueError, match='nonnegative cleanSigma'):
        replace(config, cleanSigma=-.1)
