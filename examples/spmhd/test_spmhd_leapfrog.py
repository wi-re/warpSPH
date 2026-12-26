"""Isolated device-kernel tests of the experimental SPMHD leapfrog and clock."""

from dataclasses import fields, replace

import pytest
import torch
import warp as wp
from warpSPHCore import DomainDescription
from warpSPHCore.type_config import get_torch_precision
from warpSPHIntegrators import get_scheme

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.timestep.spmhd import DECISION_FIELDS, SPMHDTimestep
from warpSPH.systems.spmhd import SPMHDState, SPMHDSystem, SPMHDUpdate


def makeFixture(device):
    d = dict(device=device, dtype=get_torch_precision())
    x = torch.tensor([[.4375, -.4375], [.125, .25]], **d)
    v = torch.tensor([[1., -1., .5], [.5, .25, -.5]], **d)
    f = torch.tensor([[1., .25, -.5], [1., -.25, .5]], **d)
    one = torch.ones(len(x), **d)
    ids = torch.arange(len(x), device=x.device, dtype=torch.int32)
    state = SPMHDState(positions=x, velocities=v, field=f, supports=one * .5, masses=one * .1,
                       densities=one, kinds=ids * 0, materials=ids * 0, UIDs=ids, UIDcounter=len(x),
                       internalEnergies=one * .5, cleaning=one * .25, viscosity=one * .98,
                       resistivity=one * .1, smoothingLengths=one * .25, omega=one * .9,
                       fixedParent=torch.full_like(ids, -1))
    rate = SPMHDUpdate.allocate(state)
    for name in ('dxdt', 'dvdt', 'dbdt', 'dudt', 'dalphadt', 'dalphaBdt', 'dphidt', 'drhodt', 'dhdt'):
        getattr(rate, name).fill_(.125)
    rate.dalphadt.fill_(1.)
    rate.dtCourant.fill_(.5)
    rate.dtForce.fill_(.75)
    rate.dtAV.fill_(1.e-9)
    rate.dtClean.fill_(.5)
    config = SPMHDConfig(dim=2, xmin=(-.5, -.5), xmax=(.5, .5), psep=.125, gamma=2.,
                         endTime=.25, outputInterval=.125, cleanSigma=.3)
    return state, rate, config


@pytest.fixture(params=('cpu', 'cuda'))
def fixture(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is unavailable for the shared-driver fixture')
    return makeFixture(request.param)


@pytest.fixture
def deviceFixture():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Warp SPMHD clock fixture')
    state, rates, config = makeFixture('cuda')
    wp.init()
    stream = wp.stream_from_torch(torch.cuda.current_stream(state.positions.device))
    with wp.ScopedStream(stream):
        yield state, rates, config


def systemFor(state, rates, config, dt):
    x = state.positions
    n = config.dim
    domain = DomainDescription(x.new_tensor(config.xmin), x.new_tensor(config.xmax),
                               x.new_full((n,), n == 2, dtype=torch.bool), n)
    return SPMHDSystem(state=state, domain=domain, rates=rates, t=x.new_zeros(1), dt=x.new_full((1,), dt))


def assertUnchanged(state, initial):
    for field in fields(state):
        value = getattr(state, field.name)
        before = getattr(initial, field.name)
        if torch.is_tensor(value):
            torch.testing.assert_close(value, before, atol=0., rtol=0.)
        else:
            assert value == before


def test_standard_stage_can_be_used_without_preprocess(fixture):
    state, rates, config = fixture
    system = systemFor(state, rates, config, .125)
    original = state.clone()
    stage = system.initializeNewState(schemeConfig=config)
    for field in fields(state):
        value = getattr(state, field.name)
        if torch.is_tensor(value):
            isolated = getattr(stage.state, field.name)
            assert isolated.data_ptr() != value.data_ptr()
            isolated.zero_()
    assertUnchanged(state, original)


@pytest.mark.parametrize('phantom', (False, True))
def test_shared_driver_uses_release_position_rounding(phantom, monkeypatch):
    state, rates, config = makeFixture('cpu')
    if phantom:
        from warpSPH.modules.spmhd import viscosity

        # Only the drift is under test. Keep the shared driver and isolate
        # the unrelated viscosity kernel and endpoint derivatives.
        monkeypatch.setattr(viscosity, 'predictViscosity', lambda stage, *_: stage.viscosity)
        state.positions = state.velocities.clone()
        config = replace(config, dim=3, xmin=(-.5,)*3, xmax=(.5,)*3,
                         ikernel=3, ihvar=3, imhd=1, hfact=1., cleanSigma=1.)

    state.positions.fill_(.25)
    epsilon = torch.finfo(state.positions.dtype).eps
    state.velocities.fill_(epsilon)
    rates.dvdt.fill_(16. * epsilon)
    system = systemFor(state, rates, config, .125)
    start = state.clone()
    nextFloat = torch.nextafter(start.positions, torch.ones_like(start.positions))
    # Each separate term is half an ULP of x. Half-kick first combines
    # the terms before either can round back to x.
    expected = nextFloat if phantom else start.positions
    prior = system.priorStep(config)
    endpoint = replace(rates, dvdt=torch.zeros_like(rates.dvdt))

    def rhs(stage, halfDt, **kwargs):
        assert torch.equal(stage.state.positions, expected)
        return endpoint, None, stage.state

    step = get_scheme('leapFrog').function
    result = step(system, system.dt, rhs, schemeConfig=config, borrowStageFields=True, priorStep=prior)
    assert torch.equal(result.state.state.positions, expected)
    assert result.stages[0].update is prior.update
    assert torch.equal(prior.update.dxdt, start.velocities[:, :config.dim])
    system.accept(result)
    assert torch.equal(state.positions, expected)


@pytest.mark.parametrize('hMode', (2, 3))
def test_shared_driver_endpoint_and_corrector(fixture, hMode):
    state, rates, config = fixture
    config = replace(config, ihvar=hMode)
    dt = .125
    system = systemFor(state, rates, config, dt)
    start = state.clone()
    finalRates = SPMHDUpdate.allocate(state)
    for name in ('dvdt', 'dbdt', 'dudt', 'dphidt', 'dhdt'):
        getattr(finalRates, name).fill_(.25)
    finalRates.dalphadt.fill_(1.)
    predictedX = start.positions + dt * start.velocities[:, :2] + .5 * dt**2 * .125
    predictedX[0] += predictedX.new_tensor((-1., 1.))
    calls = []

    def rhs(stage, halfDt, *, schemeConfig, borrowStageFields):
        calls.append(stage)
        assert halfDt == dt / 2
        assert stage.t == dt
        torch.testing.assert_close(stage.state.positions, predictedX)
        torch.testing.assert_close(stage.state.velocities, start.velocities + dt * .125)
        torch.testing.assert_close(stage.state.field, start.field + dt * .125)
        torch.testing.assert_close(stage.state.cleaning, start.cleaning + dt * .125)
        torch.testing.assert_close(stage.state.smoothingLengths, start.smoothingLengths + dt * .125)
        torch.testing.assert_close(stage.state.viscosity, torch.ones_like(start.viscosity))
        assert stage.state.UIDs is state.UIDs
        assert stage.state.materials is state.materials
        assert stage.state.kinds is state.kinds
        assert stage.state.fixedParent is state.fixedParent
        assert stage.state.masses is state.masses
        assert stage.state.resistivity is state.resistivity
        assert stage.state.densities is not state.densities
        assert stage.state.supports is not state.supports
        assert stage.state.omega is not state.omega
        stage.state.densities.fill_(1.25)
        stage.state.omega.fill_(.75)
        stage.state.smoothingLengths.fill_(.3125)
        stage.state.supports.fill_(.625)
        assertUnchanged(state, start)
        return finalRates, None, stage.state

    ptrs = (state.positions.data_ptr(), rates.dvdt.data_ptr(), state.omega.data_ptr())
    step = get_scheme('leapFrog').function
    result = step(system, system.dt, rhs, schemeConfig=config, borrowStageFields=True,
                  priorStep=system.priorStep(config))
    assert len(calls) == 1 and result.stages[-1].update is finalRates
    assert system.t == 0. and result.state.t == dt
    assertUnchanged(state, start)
    system.accept(result)
    assert ptrs == (state.positions.data_ptr(), rates.dvdt.data_ptr(), state.omega.data_ptr())
    delta = .5 * dt * (.125 + .25)
    torch.testing.assert_close(state.velocities, start.velocities + delta)
    torch.testing.assert_close(state.field, start.field + delta)
    torch.testing.assert_close(state.cleaning, start.cleaning + delta)
    torch.testing.assert_close(state.positions, predictedX)
    torch.testing.assert_close(state.densities, torch.full_like(state.densities, 1.25))
    torch.testing.assert_close(state.omega, torch.full_like(state.omega, .75))
    torch.testing.assert_close(state.smoothingLengths, start.smoothingLengths + delta if hMode == 2
                               else torch.full_like(state.smoothingLengths, .3125))
    torch.testing.assert_close(state.supports, 2. * state.smoothingLengths)


def test_device_clock_clips_outputs_and_independent_cleaning_limit(deviceFixture):
    state, rates, config = deviceFixture
    def scalar(value):
        return state.densities.new_full((1,), value)

    def integer(value=0):
        return state.kinds.new_full((1,), value)

    system = SPMHDSystem(state=state, rates=rates, t=scalar(.09375), dt=scalar(.03125),
                         lastDt=scalar(0.), step=integer(2), outputIndex=integer(), outputDue=integer(),
                         finished=integer(), running=integer(1), decision=state.densities.new_empty(len(DECISION_FIELDS)))
    clock = SPMHDTimestep(system, config)
    rates.dtClean.fill_(.03125)
    clock.evaluate(system.t + system.dt)
    clock.observe()
    decision = dict(zip(DECISION_FIELDS, system.decision.cpu().tolist(), strict=True))
    assert decision['time'] == .125 and decision['lastDt'] == .03125 and decision['step'] == 3
    assert decision['outputDue'] == 1 and decision['outputIndex'] == 1
    assert decision['dt'] == pytest.approx(config.courantFactor * .03125)
    assert decision['dtCourant'] == .5 and decision['dtClean'] == .03125
    assert decision['invalid'] == 0 and decision['running'] == 1
    status = integer(4)
    clock.observe(neighborStatus=status)
    decision = dict(zip(DECISION_FIELDS, system.decision.cpu().tolist(), strict=True))
    assert decision['neighborStatus'] == 4 and decision['invalid'] == 1 and decision['running'] == 0

    system.dt.fill_(torch.finfo(system.dt.dtype).eps ** 2)
    clock.evaluate(system.t + system.dt)
    clock.observe()
    stalled = dict(zip(DECISION_FIELDS, system.decision.cpu().tolist(), strict=True))
    assert stalled['time'] == .125 and stalled['lastDt'] > 0.
    assert stalled['invalid'] == 1 and stalled['running'] == 0


@pytest.mark.parametrize('reflecting', (True, False))
def test_one_dimensional_boundary_kinematics(fixture, reflecting):
    state, rates, _ = fixture
    config = SPMHDConfig(dim=1, xmin=(-.5,), xmax=(.5,), psep=.125, gamma=2.,
                         endTime=.25, outputInterval=.125, imagforce=2, vxLeft=0. if reflecting else 1.)
    state = replace(state, positions=state.positions[:, :1].contiguous())
    if not reflecting:
        state.positions[0, 0] = -.4375
        state.kinds[0] = 1
        state.fixedParent[0] = 1
    dt = .125
    system = systemFor(state, rates, config, dt)
    old = state.clone()
    finalRates = SPMHDUpdate.allocate(state)
    for name in ('dvdt', 'dbdt', 'dudt', 'dphidt', 'dhdt'):
        getattr(finalRates, name).fill_(.25)
    finalRates.dalphadt.fill_(1.)
    drift = old.velocities[0 if reflecting else 1, 0]
    destination = old.positions[0, 0] + dt * drift + .5 * dt**2 * .125
    if reflecting:
        destination = .5 - (destination - .5)

    def rhs(stage, halfDt, *, schemeConfig, borrowStageFields):
        predicted = stage.state
        torch.testing.assert_close(predicted.positions[0, 0], destination)
        if reflecting:
            torch.testing.assert_close(predicted.velocities[0, 0], -(old.velocities[0, 0] + dt * .125))
        else:
            torch.testing.assert_close(predicted.velocities[0], old.velocities[0])
            torch.testing.assert_close(predicted.field[0], old.field[0])
            # The native inflow RHS mutates mass and resistivity on fixed
            # rows, even when the resistivity derivative is disabled.
            assert predicted.masses is not state.masses
            assert predicted.resistivity is not state.resistivity
            predicted.masses[0] *= 2.
            predicted.resistivity[0] *= 2.
            predicted.field[0] *= 2.
            predicted.densities[0] *= 2.
        assertUnchanged(state, old)
        return finalRates, None, predicted

    step = get_scheme('leapFrog').function
    result = step(system, system.dt, rhs, schemeConfig=config, borrowStageFields=True,
                  priorStep=system.priorStep(config))
    assertUnchanged(state, old)
    system.accept(result)
    torch.testing.assert_close(state.positions[0, 0], destination)
    if reflecting:
        corrected = -(old.velocities[0, 0] + dt * .125) + .5 * dt * (.125 + .25)
        torch.testing.assert_close(state.velocities[0, 0], corrected)
    else:
        torch.testing.assert_close(state.velocities[0], old.velocities[0])
        torch.testing.assert_close(state.field[0], old.field[0])
        torch.testing.assert_close(state.masses, old.masses)
        torch.testing.assert_close(state.resistivity, old.resistivity)
        torch.testing.assert_close(state.densities, old.densities)
    torch.testing.assert_close(state.cleaning, old.cleaning)
