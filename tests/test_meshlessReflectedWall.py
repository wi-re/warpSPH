"""Physical budgets for the registered interval walls in the meshless driver."""

from fractions import Fraction
from math import sqrt

import pytest
import torch
import warp as wp
from warpSPHCore._backend import BACKEND

from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase
from warpSPH.cases.compressibleWalls.cylinderCompression import cylinderCompressionCase
from warpSPH.cases.compressibleWalls.piston import pistonCase
from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase
from warpSPH.modules.meshless.walls import completeMeshlessGradients
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, prepareContext

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='Reflected meshless walls require Warp')
SCHEMES = ('MFM', 'MFV')

# The interior lattice result from Maple crk_volume_lattice.mpl, also
# checked by 107_crk_piston_work.mpl.
B7_LATTICE_SUM = 1 - 2**-21
B7_KNOTS = ((1, 1), (Fraction(5, 7), -7), (Fraction(3, 7), 21), (Fraction(1, 7), -35))


def _setup(case, runtime, scheme, *, order=1, **parameters):
    params = dict(case.params, wallRepresentation='reflected', **parameters)
    spec = CaseSpec(scheme=scheme, params=params, **case.defaults)
    ctx = prepareContext(case, spec.merged(
        device=str(runtime.device), precision=runtime.precision,
        schemeOverrides={'order': order, 'closure': 'none'}))
    return ctx, case.buildSystem(ctx)


def _advance(ctx, system):
    return ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)


def _endpoints(state):
    return torch.stack([
        pose + wp.to_torch(body.discretization.points)[0, :, 0]
        for pose, body in zip(state.bodyPoses, state.rigidBodies, strict=True)
    ])


def _reference_rows(positions, supports, wall_state, indices):
    """Enumerate physical B7 donors and images using Maple 105's exact basis."""
    x = list(map(Fraction, positions[:, 0].tolist()))
    h = list(map(Fraction, supports.tolist()))
    donors = [(j, None, position) for j, position in enumerate(x)]
    for body, (face, outer) in enumerate(_endpoints(wall_state).tolist()):
        face, outer = Fraction(face), Fraction(outer)
        lo, hi = sorted((face, outer))
        for j, position in enumerate(x):
            image = 2*face - position
            if lo <= image <= hi:
                donors.append((j, body, image))

    for i in indices:
        pairs = []
        for j, body, position in donors:
            displacement = position - x[i]
            q = abs(displacement) / h[i]
            if q < 1:
                weight = sum(c*(k - q)**6 for k, c in B7_KNOTS if q < k)
                pairs.append((j, body, displacement, weight))
        yield h[i], pairs


def _reference_volume(state, indices):
    """Evaluate the independently derived B7 volume of Maple 105."""
    volumes = []
    for support, pairs in _reference_rows(state.positions, state.supports, state, indices):
        count = sum(weight for _, _, _, weight in pairs)
        volumes.append(float(support / (Fraction(823543, 92160)*count)))
    return state.densities.new_tensor(volumes)


def _check_volume(state, indices):
    observed = state.Q[indices, 0] / state.densities[indices]
    eps = torch.finfo(observed.dtype).eps
    torch.testing.assert_close(observed, _reference_volume(state, indices), rtol=96*eps, atol=0)
    return observed


def _reaction(stage):
    _, _, boundary, loads = stage.aux
    assert boundary.status.item() == 0
    return loads.bodies[:, BodyLoadChannel.pressure, 0].double()


def _check_balances(step, initial, dt, weights):
    """Maple 107's signed work and impulse, using the accepted scheme weights."""
    eps = torch.finfo(initial.Q.dtype).eps
    velocity = initial.bodyVelocities[:, 0].double()
    weighted_reaction = torch.zeros_like(velocity)
    for stage, weight in zip(step.stages, weights, strict=True):
        reaction = _reaction(stage)
        rate = stage.update.dQdt.double()
        weighted_reaction += weight * reaction
        force_scale = reaction.abs().sum() + rate[:, 1].abs().sum()
        power_scale = (reaction * velocity).abs().sum() + rate[:, -1].abs().sum()
        mass_scale = rate[:, 0].abs().sum()
        assert abs(rate[:, 0].sum()) <= 64*eps*mass_scale
        assert abs(rate[:, 1].sum() + reaction.sum()) <= 64*eps*force_scale
        assert abs(rate[:, -1].sum() + reaction.dot(velocity)) <= 64*eps*power_scale

    accepted = step.state
    change = (accepted.state.Q.double() - initial.Q.double()).sum(0)
    impulse = -dt * weighted_reaction.sum()
    work = -dt * weighted_reaction.dot(velocity)
    assert abs(change[0]) <= 4*eps*initial.Q[:, 0].double().sum()
    # The accepted integrator writes each impulse atop the existing gas
    # momentum. The incident shock already has resolved moving gas.
    momentum_roundoff = 4*eps*initial.Q[:, 1].double().abs().sum()
    impulse_roundoff = 64*eps*dt*weighted_reaction.abs().sum()
    assert abs(change[1] - impulse) <= momentum_roundoff + impulse_roundoff
    assert abs(change[-1] - work) <= 4*eps*initial.Q[:, -1].double().sum()
    torch.testing.assert_close(
        accepted.stageLoads.bodies[:, BodyLoadChannel.pressure, 0].double(),
        weighted_reaction, rtol=8*eps, atol=0)
    return work, change


@pytest.mark.parametrize('scheme', SCHEMES)
def test_closed_box_volume_and_pressure_balance(runtime, scheme):
    ctx, system = _setup(closedBoxCase, runtime, scheme)
    initial = system.state
    q_initial = initial.Q.clone()
    assert len(initial.Q) == ctx.spec.nx - 2*ctx.param('wallLayers')
    assert not initial.kinds.any()
    nx = len(initial.Q)
    rows = [0, 1, 2, nx//2, nx-3, nx-2, nx-1]
    volume = _check_volume(initial, rows)
    eps = torch.finfo(initial.Q.dtype).eps
    torch.testing.assert_close(
        volume, volume.new_full(volume.shape, ctx.config.dx / B7_LATTICE_SUM),
        rtol=96*eps, atol=0)

    step = _advance(ctx, system)
    assert step.step_status.successful
    assert torch.equal(initial.Q, q_initial)
    p = ctx.param('p0')
    load = _reaction(step.stages[0])
    torch.testing.assert_close(load, load.new_tensor([-p*B7_LATTICE_SUM, p*B7_LATTICE_SUM]),
                               atol=4*ctx.spec.nx*eps*p, rtol=0)
    force = step.stages[0].update.dQdt[:, 1]
    # B7 has a tiny lattice volume offset. Sum of the incident gas
    # pair face areas per endpoint is V/dx=1/S on this uniform stencil.
    # The physical endpoint has unit area, leaving an O(p*(1-S))
    # imbalance. Allow coordinate rounding in units of the spacing.
    load_budget = p * (1 - B7_LATTICE_SUM + 4*ctx.spec.nx*eps)
    assert force.abs().max() <= load_budget
    weights = (0.5, 0.5) if scheme == 'MFM' else (1.0,)
    _check_balances(step, initial, float(ctx.config.dt), weights)
    accepted = step.state.state
    torch.testing.assert_close(accepted.Q[:, 0], q_initial[:, 0], rtol=8*eps, atol=0)
    torch.testing.assert_close(accepted.bodyPoses, initial.bodyPoses, rtol=0, atol=0)
    _check_volume(accepted, rows)


@pytest.mark.parametrize('speed, star_pressure', [(1.0, 2.92664991614216), (-1.0, 0.273586272170909)],
                         ids=['push', 'withdraw'])
@pytest.mark.parametrize('scheme', SCHEMES)
def test_piston_accepted_work_impulse_pose_and_volume(runtime, scheme, speed, star_pressure):
    ctx, system = _setup(pistonCase, runtime, scheme, pistonSpeed=speed)
    initial = system.state
    q_initial = initial.Q.clone()
    poses = initial.bodyPoses.clone()
    speeds = initial.bodyVelocities.clone()
    dt = float(ctx.config.dt)
    eps = torch.finfo(initial.Q.dtype).eps
    assert not initial.kinds.any()
    step = _advance(ctx, system)
    assert step.step_status.successful
    assert torch.equal(initial.Q, q_initial)
    torch.testing.assert_close(initial.bodyPoses, poses, rtol=0, atol=0)

    first_load = _reaction(step.stages[0])
    # Exact pressure at the impulsive start from Maple 107, scaled by
    # the B7 lattice count for the represented initial geometry.
    torch.testing.assert_close(
        first_load, first_load.new_tensor([-star_pressure*B7_LATTICE_SUM, B7_LATTICE_SUM]),
        rtol=4*ctx.spec.nx*eps, atol=0)
    first = step.stages[0].update.dQdt
    assert first[:, -1].double().sum().item() == pytest.approx(
        speed*star_pressure*B7_LATTICE_SUM, rel=4*ctx.spec.nx*eps)
    if scheme == 'MFM':
        # A resolved difference makes the accepted-load check distinguish
        # the SSPRK-weighted force from the last stage's force.
        assert abs(_reaction(step.stages[-1])[0] - first_load[0]) > 64*eps*star_pressure
    else:
        # Initially quiescent uniform gas has no gas-pair mass flux to
        # hide an erroneous piston mass flux. Allow lattice rounding.
        rho0, pressure0 = ctx.param('rho0'), ctx.param('p0')
        acoustic_mass_flux = rho0 * sqrt(ctx.param('gamma')*pressure0/rho0)
        assert first[:, 0].abs().max() <= 4*ctx.spec.nx*eps*acoustic_mass_flux

    weights = (0.5, 0.5) if scheme == 'MFM' else (1.0,)
    stage_fractions = (0.0, 1.0) if scheme == 'MFM' else (0.0,)
    for stage, fraction in zip(step.stages, stage_fractions, strict=True):
        _, stage_gas, _, _ = stage.aux
        torch.testing.assert_close(stage_gas.bodyPoses, poses + fraction*dt*speeds,
                                   atol=8*eps*ctx.spec.L, rtol=0)

    work, change = _check_balances(step, initial, dt, weights)
    # Check a resolved change in the actual evolved conserved quantity
    # in both directions, separately from the roundoff-scale budget.
    assert speed*work > 32*eps*q_initial[:, -1].double().sum()
    assert speed*change[-1] > 0
    accepted = step.state.state
    torch.testing.assert_close(accepted.bodyPoses, poses + dt*speeds, atol=8*eps*ctx.spec.L, rtol=0)
    torch.testing.assert_close(accepted.bodyVelocities, speeds, atol=0, rtol=0)
    assert accepted.positions[0, 0] > _endpoints(accepted)[0, 0]
    _check_volume(accepted, [0, 1, len(accepted.Q)//2, len(accepted.Q)-1])


@pytest.mark.parametrize('scheme', SCHEMES)
def test_shock_gas_flux_conserves_mass_with_fixed_walls(runtime, scheme):
    ctx, system = _setup(shockReflectionCase, runtime, scheme)
    initial = system.state
    q_initial = initial.Q.clone()
    step = _advance(ctx, system)
    assert step.step_status.successful
    assert torch.equal(initial.Q, q_initial)
    first = step.stages[0].update.dQdt
    if scheme == 'MFM':
        assert all(not stage.update.dQdt[:, 0].count_nonzero() for stage in step.stages)
        assert torch.equal(step.state.state.Q[:, 0], q_initial[:, 0])
    else:
        # Interior transfer at the incident pressure/density jump is
        # resolved in MFV. The index window excludes both physical walls.
        near_shock = (initial.positions[:, 0] - ctx.param('shockStart')).abs() < initial.supports
        rho0, pressure0 = ctx.param('rho0'), ctx.param('p0')
        acoustic_mass_flux = rho0 * sqrt(ctx.param('gamma')*pressure0/rho0)
        assert first[near_shock, 0].abs().max() > 0.01*acoustic_mass_flux
        assert not torch.equal(step.state.state.Q[near_shock, 0], q_initial[near_shock, 0])
    # The moving gas sends a resolved momentum and energy signal even
    # though the fixed physical faces perform zero mechanical work.
    assert first[:, 1].abs().sum() > ctx.param('p0')
    assert first[:, -1].abs().sum() > ctx.param('p0')
    weights = (0.5, 0.5) if scheme == 'MFM' else (1.0,)
    _check_balances(step, initial, float(ctx.config.dt), weights)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_moving_compression_reflected_primitive_slopes(runtime, scheme):
    ctx, system = _setup(cylinderCompressionCase, runtime, scheme, order=2)
    step = _advance(ctx, system)
    assert step.step_status.successful
    accepted = step.state
    weights = (0.5, 0.5) if scheme == 'MFM' else (1.0,)
    work, change = _check_balances(step, system.state, float(ctx.config.dt), weights)
    eps = torch.finfo(system.state.Q.dtype).eps
    assert work > 32*eps*system.state.Q[:, -1].double().sum()
    assert change[-1] > 0

    # Check the slope operator on stage primitives from the accepted
    # order-two run, after the piston has caused a resolved response.
    accepted.initialize(ctx.config.dt, conservedIntegration=True, stageWeights=weights)
    stage = accepted.initializeNewState(conservedIntegration=True)
    stage.preprocess(accepted, ctx.config.dt if scheme == 'MFV' else 0.0,
                     config=ctx.config, schemeConfig=ctx.schemeConfig,
                     conservedIntegration=True, stageIndex=0)
    live = stage.meshlessContext
    geom = live.geom
    gradients = geom.gradients(live.rho, live.vel, live.P)
    n = len(live.rho)
    indices = [*range(10), *range(n - 10, n)]
    gas_only = torch.stack(tuple(gradient.reshape(n)[indices] for gradient in gradients), dim=1)
    completeMeshlessGradients(geom, live.wallContinuation, live.rho, live.vel, live.P,
                              live.bodyVelocity, *gradients)
    observed = torch.stack(tuple(gradient.reshape(n)[indices] for gradient in gradients), dim=1)

    fields = list(zip(*(map(Fraction, value.tolist()) for value in (live.rho, live.vel[:, 0], live.P))))
    speeds = list(map(Fraction, live.bodyVelocity[:, 0].tolist()))
    reference = []
    rows = _reference_rows(geom.particles.positions, geom.particles.supports, stage.state, indices)
    for i, (_, pairs) in zip(indices, rows, strict=True):
        moment = sum(weight * displacement**2 for _, _, displacement, weight in pairs)
        rhs = [Fraction(0), Fraction(0), Fraction(0)]
        for j, body, displacement, weight in pairs:
            rho, velocity, pressure = fields[j]
            if body is not None:
                velocity = 2*speeds[body] - velocity
            for component, value in enumerate((rho, velocity, pressure)):
                rhs[component] += weight * displacement * (value - fields[i][component])
        reference.append([float(component / moment) for component in rhs])
    expected = observed.new_tensor(reference)
    slope_scale = expected.abs().amax(dim=0)
    assert (slope_scale > 1e-5).all()
    # The represented positions are rounded in chamber-length units, while
    # the short least-squares stencil measures them in support-length units.
    budget = (96*eps*ctx.spec.L / geom.particles.supports[indices].min()) * slope_scale
    assert ((observed - expected).abs().amax(dim=0) <= budget).all()
    # A gas-only slope with the same inverse must fail on every component.
    assert ((gas_only - expected).abs().amax(dim=0) > budget).all()


@pytest.mark.parametrize('scheme', SCHEMES)
def test_reusing_original_moving_state_repeats_gas_force(runtime, scheme):
    ctx, system = _setup(cylinderCompressionCase, runtime, scheme, order=2)
    first = _advance(ctx, system)
    assert first.step_status.successful
    eps = torch.finfo(system.state.Q.dtype).eps
    pressure = ctx.param('p0')
    # The first accepted step has moved the piston and exercised its pressure
    # traction. Re-evaluate the original gas using the same initial state.
    assert first.state.state.bodyPoses[0, 0] > system.state.bodyPoses[0, 0]
    assert _reaction(first.stages[0])[0].abs() > 0.9 * pressure
    force = first.stages[0].update.dQdt[:, 1].clone()
    repeated = _advance(ctx, system)
    assert repeated.step_status.successful
    torch.testing.assert_close(repeated.stages[0].update.dQdt[:, 1], force,
                               atol=128 * eps * pressure, rtol=0)
