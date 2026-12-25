"""Isolated device-kernel tests of the experimental SPMHD leapfrog and clock."""

from dataclasses import replace

import pytest
import torch
import warp as wp
from warpSPHCore.type_config import get_torch_precision

from warpSPH.configurations.spmhd import SPMHDConfig
from warpSPH.modules.spmhd.integration import SPMHDLeapfrog
from warpSPH.modules.timestep.spmhd import DECISION_FIELDS, SPMHDTimestep
from warpSPH.systems.spmhd import SPMHDState, SPMHDSystem, SPMHDUpdate


@pytest.fixture
def fixture():
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required for the Warp SPMHD device-kernel fixture')
    d = dict(device='cuda', dtype=get_torch_precision())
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
    wp.init()
    stream = wp.stream_from_torch(torch.cuda.current_stream(x.device))
    with wp.ScopedStream(stream):
        yield state, rate, config


@pytest.mark.parametrize('hMode', (2, 3))
def test_predictor_and_corrector_reuse_stable_fields(fixture, hMode):
    state, rates, config = fixture
    config = replace(config, ihvar=hMode)
    dt = state.densities.new_full((1,), .125)
    loop = SPMHDLeapfrog(state, rates, dt, config)
    velocity = state.velocities.clone()
    field = state.field.clone()
    phi = state.cleaning.clone()
    h = state.smoothingLengths.clone()
    t = .125
    loop.predict()
    torch.testing.assert_close(loop.stage.velocities, velocity + t * .125)
    expectedX = state.positions + t * velocity[:, :2] + .5 * t * t * .125
    expectedX[0] += expectedX.new_tensor((-1., 1.))
    torch.testing.assert_close(loop.stage.positions, expectedX)
    torch.testing.assert_close(loop.stage.viscosity, torch.ones_like(state.viscosity))
    loop.stage.densities.fill_(1.25)
    loop.stage.smoothingLengths.fill_(.3125)
    for name in ('dvdt', 'dbdt', 'dudt', 'dphidt', 'dhdt'):
        getattr(rates, name).fill_(.25)
    loop.correct()
    delta = .5 * t * (.125 + .25)
    torch.testing.assert_close(state.velocities, velocity + delta)
    torch.testing.assert_close(state.field, field + delta)
    torch.testing.assert_close(state.cleaning, phi + delta)
    torch.testing.assert_close(state.positions, expectedX)
    torch.testing.assert_close(state.densities, torch.full_like(state.densities, 1.25))
    torch.testing.assert_close(state.smoothingLengths, h + delta if hMode == 2 else h * 1.25)
    torch.testing.assert_close(state.supports, 2. * state.smoothingLengths)


def test_device_clock_clips_outputs_and_independent_cleaning_limit(fixture):
    state, rates, config = fixture
    def scalar(value):
        return state.densities.new_full((1,), value)

    def integer(value=0):
        return state.kinds.new_full((1,), value)

    system = SPMHDSystem(state=state, rates=rates, t=scalar(.09375), dt=scalar(.03125),
                         lastDt=scalar(0.), step=integer(2), outputIndex=integer(), outputDue=integer(),
                         finished=integer(), running=integer(1), decision=state.densities.new_empty(len(DECISION_FIELDS)))
    clock = SPMHDTimestep(system, config)
    rates.dtClean.fill_(.03125)
    clock.evaluate()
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
    clock.evaluate()
    clock.observe()
    stalled = dict(zip(DECISION_FIELDS, system.decision.cpu().tolist(), strict=True))
    assert stalled['time'] == .125 and stalled['lastDt'] > 0.
    assert stalled['invalid'] == 1 and stalled['running'] == 0


@pytest.mark.parametrize('reflecting', (True, False))
def test_one_dimensional_boundary_kinematics(fixture, reflecting):
    state, rates, _ = fixture
    config = SPMHDConfig(dim=1, xmin=(-.5,), xmax=(.5,), psep=.125, gamma=2.,
                         endTime=.25, outputInterval=.125, imagforce=2, vxLeft=0. if reflecting else 1.)
    x = state.positions[:, :1].contiguous()
    state = replace(state, positions=x)
    if not reflecting:
        x[0, 0] = -.4375
        state.kinds[0] = 1
        state.fixedParent[0] = 1
    dt = state.densities.new_full((1,), .125)
    loop = SPMHDLeapfrog(state, rates, dt, config)
    velocity = state.velocities.clone()
    field = state.field.clone()
    phi = state.cleaning.clone()
    t = .125
    loop.predict()
    drift = velocity[0, 0] if reflecting else velocity[1, 0]
    destination = x[0, 0] + t * drift + .5 * t * t * .125
    if reflecting:
        destination = .5 - (destination - .5)
        torch.testing.assert_close(loop.stage.velocities[0, 0], -(velocity[0, 0] + t * .125))
    else:
        torch.testing.assert_close(loop.stage.velocities[0], velocity[0])
        torch.testing.assert_close(loop.stage.field[0], field[0])
    torch.testing.assert_close(loop.stage.positions[0, 0], destination)
    rates.dvdt.fill_(.25)
    loop.correct()
    torch.testing.assert_close(state.positions[0, 0], destination)
    if reflecting:
        corrected = -(velocity[0, 0] + t * .125) + .5 * t * (.125 + .25)
        torch.testing.assert_close(state.velocities[0, 0], corrected)
    else:
        torch.testing.assert_close(state.velocities[0], velocity[0])
        torch.testing.assert_close(state.field[0], field[0])
    torch.testing.assert_close(state.cleaning, phi)
