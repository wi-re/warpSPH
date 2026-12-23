"""Registered CRK blast and bow-shock startup, traction and prescribed wall work."""

import pytest
import torch

from warpSPHCore._backend import BACKEND
from warpSPH.cases.compressibleWalls.bowShock import bowShockCase, bowShockStates
from warpSPH.cases.compressibleWalls.sedovWalls import sedovWallsCase
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, prepareContext

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='Reflected element walls require Warp')


def _planar(runtime, case, wall_representation, **overrides):
    params = dict(case.params, wallRepresentation=wall_representation)
    spec = CaseSpec(scheme='CRKSPH', params=params, **case.defaults)
    ctx = prepareContext(
        case,
        spec.merged(device=str(runtime.device), precision=runtime.precision, supportMode='KernelMeanSymmetric', **overrides),
    )
    return ctx, case.buildSystem(ctx)


@pytest.mark.parametrize('case', [bowShockCase, sedovWallsCase], ids=lambda case: case.name)
def test_reflected_walls_match_registered_gas(runtime, case):
    sampled_ctx, sampled = _planar(runtime, case, 'sampled')
    ctx, reflected = _planar(runtime, case, 'reflected')
    gas = reflected.state
    sampled_gas = sampled.state.kinds == 0
    assert sampled_gas.any() and not sampled_gas.all()
    assert gas.positions.shape[0] > 0 and not gas.kinds.any()
    for field in ('positions', 'velocities', 'masses', 'densities', 'supports',
                  'pressures', 'soundspeeds', 'internalEnergies'):
        torch.testing.assert_close(getattr(gas, field), getattr(sampled.state, field)[sampled_gas],
                                   rtol=0.0, atol=0.0)
    torch.testing.assert_close(ctx.config.dt, sampled_ctx.config.dt, rtol=0.0, atol=0.0)
    assert not case.diagnostics(ctx, reflected)['penetrating']


def _energy_change(before, gas):
    mass = gas.masses.double()
    velocity, old_velocity = gas.velocities.double(), before.velocities.double()
    kinetic = 0.5 * ((velocity - old_velocity) * (velocity + old_velocity)).sum(dim=1)
    thermal = gas.internalEnergies.double() - before.internalEnergies.double()
    return (mass * (thermal + kinetic)).sum()


def test_unsupported_bow_midpoint_reports_overlap(runtime):
    # The first explicit predictor leaves the initially resting gas fixed.
    # Maple 111 enumerates the enclosed lattice rows without a wall solve.
    ctx, system = _planar(runtime, bowShockCase, 'reflected')
    step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)
    _, predictor, boundary, _ = step.stages[1].aux
    gap = torch.linalg.vector_norm(predictor.positions - predictor.bodyPoses[1, :2], dim=1) - ctx.param('radius')
    assert (gap < 0).sum().item() == 9
    assert gap.min().item() == pytest.approx(-0.00178462268672099, abs=2 * torch.finfo(gap.dtype).eps)
    assert boundary.status.any()


def test_bow_reports_endpoint_overlap_after_exterior_midpoint(runtime):
    # Below the first-predictor bound in Maple 111, the first midpoint
    # stays clear. The disc still passes gas before the end of the step.
    ctx, system = _planar(runtime, bowShockCase, 'reflected', cflFactor=0.005)
    step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)
    _, midpoint, _, _ = step.stages[1].aux
    endpoint = step.state.state
    radius = ctx.param('radius')
    assert torch.linalg.vector_norm(midpoint.positions - midpoint.bodyPoses[1, :2], dim=1).min() > radius
    assert torch.linalg.vector_norm(endpoint.positions - endpoint.bodyPoses[1, :2], dim=1).min() < radius
    assert step.state.boundaryAdjacency.status.any()


def test_reflected_bow_midpoint_impulse_work_and_motion(runtime):
    # Remain before the first contact. This checks the moving load, with
    # no claim about containment at the production CFL or at late times.
    ctx, system = _planar(runtime, bowShockCase, 'reflected', cflFactor=0.001)
    speed = bowShockStates(ctx)['U']
    radius = ctx.param('radius')
    start = system.state.positions.new_tensor([ctx.param('startX'), ctx.param('startY'), 0.0]).double()
    disc_velocity = start.new_tensor([speed, 0.0, 0.0])
    eps = torch.finfo(system.state.positions.dtype).eps
    elapsed = 0.0
    for index in range(2):
        before = system.state
        dt = float(ctx.config.dt)
        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
        assert step.step_status.successful

        if index == 0:
            _, _, boundary, loads = step.stages[0].aux
            assert not boundary.status.any()
            pressure = BodyLoadChannel.pressure
            # The pressure force on a circle passes through its centre.
            # Compare torque to the resolved load times the radius. The
            # uniform continuum trace in Maple 110 is a separate diagnostic.
            disc_reaction = loads.bodies[1, pressure].double()
            assert disc_reaction[0] < 0
            assert abs(disc_reaction[2]) <= 128 * eps * radius * disc_reaction[:2].norm()

            # At rest the side faces see unit pressure and are centred on
            # the x lattice. Allow one cell of end error at each corner.
            # The top wall is off the half-cell lattice. Its large normal
            # load discrepancy is recorded separately in the case report.
            wall_forces = loads.elements[pressure]['polygons'][:, :2].double()
            scale = ctx.param('p0')
            side = scale * ctx.param('height')
            assert wall_forces[:, 0].max().item() == pytest.approx(side, abs=2 * ctx.config.dx * scale)
            assert wall_forces[:, 0].min().item() == pytest.approx(-side, abs=2 * ctx.config.dx * scale)
            assert wall_forces[:, 1].min().item() == pytest.approx(-scale * ctx.spec.L, abs=2 * ctx.config.dx * scale)
            assert wall_forces[:, 1].max().item() > 0

        _, stage_gas, boundary, loads = step.stages[-1].aux
        assert not boundary.status.any()
        pressure = BodyLoadChannel.pressure
        reactions = loads.bodies[:, pressure, :2].double()
        work = -dt * speed * reactions[1, 0]
        assert work > 0
        torch.testing.assert_close(stage_gas.bodyPoses[1].double(), start + (elapsed + dt / 2) * disc_velocity,
                                   rtol=0.0, atol=8 * eps * ctx.spec.L)

        system = step.state
        gas = system.state
        elapsed += dt
        torch.testing.assert_close(gas.bodyPoses[0], before.bodyPoses[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(gas.bodyPoses[1].double(), start + elapsed * disc_velocity,
                                   rtol=0.0, atol=8 * eps * ctx.spec.L)
        torch.testing.assert_close(gas.bodyVelocities[1].double(), disc_velocity, rtol=0.0, atol=8 * eps * speed)
        for state in (stage_gas, gas):
            for field in ('pressures', 'densities', 'internalEnergies'):
                values = getattr(state, field)
                assert torch.isfinite(values).all() and (values > 0).all(), field

        mass = gas.masses.double()
        assert (torch.linalg.vector_norm(gas.positions - gas.bodyPoses[1, :2], dim=1) > radius).all()
        # Accumulate stored increments in double. Resolve the nonzero work
        # itself even in FP32, where it is tiny relative to the total energy.
        assert abs(_energy_change(before, gas) - work) <= 2048 * eps * work
        impulse = (mass[:, None] * (gas.velocities.double() - before.velocities.double())).sum(dim=0)
        resolved_load = loads.elements[pressure]['polygons'][:, :2].double().norm(dim=1).sum()
        resolved_load += reactions[1].norm()
        assert (impulse + dt * reactions.sum(dim=0)).norm() <= 512 * eps * dt * resolved_load
        ctx.config.dt = bowShockCase.timestep(ctx, system)
