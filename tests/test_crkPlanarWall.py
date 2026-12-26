"""Registered planar compressible wall startup, traction and prescribed wall work."""

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import replace

import mpmath as mp
import pytest
import torch

from warpSPHCore._backend import BACKEND
from warpSPH.cases.compressibleWalls.bowShock import bowShockCase, bowShockStates
from warpSPH.cases.compressibleWalls.sedovWalls import sedovWallsCase
from warpSPH.cases.compressibleWalls.sodCylinder import sodCylinderCase
from warpSPH.rigidBody import BodyLoadChannel
from warpSPH.runner import CaseSpec, buildArgumentParser, prepareContext, run, specFromArgs
from warpSPH.runner.runner import _acceptStepDecisions
from warpSPH.utils.stepDecisions import collectStepDecisions

pytestmark = pytest.mark.skipif(BACKEND != 'warp', reason='Reflected element walls require Warp')


def _planar(runtime, case, wall_representation, **overrides):
    params = dict(case.params, wallRepresentation=wall_representation)
    spec = CaseSpec(scheme='CRKSPH', params=params, **case.defaults)
    ctx = prepareContext(
        case,
        spec.merged(device=str(runtime.device), precision=runtime.precision, supportMode='KernelMeanSymmetric', **overrides),
    )
    return ctx, case.buildSystem(ctx)


def _sod_spec(runtime, wall_representation, *flags):
    case = sodCylinderCase
    parser = buildArgumentParser(case.description, case.params, case.defaults, case.parameterDefinitions)
    args = parser.parse_args(['--device', str(runtime.device), '--precision', runtime.precision,
                              '--wallRepresentation', wall_representation, '--obstacleShape', 'polygon', *flags])
    return specFromArgs(args, case.params, case.defaults, case=case)


def _sod_wedge(runtime, wall_representation, *flags):
    case = sodCylinderCase
    ctx = prepareContext(case, _sod_spec(runtime, wall_representation, *flags))
    system = case.buildSystem(ctx)
    if ctx.scheme.name == 'PESPH':
        from warpSPH.modules.pesph.initialization import initializePESPHState
        from warpSPH.modules.timestep.pesph import pesphTimestep
        initializePESPHState(system, ctx.config, ctx.schemeConfig)
        ctx.config.dt = pesphTimestep(ctx, system)
    return ctx, system


def _attempt_wedge_step(ctx, system):
    with collectStepDecisions(capturing=False) as decisions:
        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
    _acceptStepDecisions(step, decisions)
    return step


def test_sod_wedge_sampled_and_reflected_start_on_the_same_gas_lattice(runtime):
    _, sampled = _sod_wedge(runtime, 'sampled')
    ctx, reflected = _sod_wedge(runtime, 'reflected')
    gas = reflected.state
    sampled_gas = sampled.state.kinds == 0
    assert sampled_gas.any() and not sampled_gas.all() and not gas.kinds.any()
    torch.testing.assert_close(gas.positions, sampled.state.positions[sampled_gas], rtol=0, atol=0)
    # curvatureBoundaries Maple 128 enumerates the registered cell centres
    # by exact plane tests, giving 450 solid cells in the 200-by-100 lattice.
    radius = 0.075 * ctx.spec.L
    x, y = gas.positions.double().unbind(dim=1)
    nose, base = 0.625 * ctx.spec.L - radius, 0.625 * ctx.spec.L + radius
    assert not ((x < base) & (2 * y.abs() < x - nose)).any()
    assert x.numel() == 19_550
    report = sodCylinderCase.diagnostics(ctx, reflected)
    assert report['inObstacle'] == 0 and report['minObstacleGap'] >= 0


def _b7_finite_trace(distance, lower, upper, layers):
    """Dimensionless finite B7 profile integral from curvatureBoundaries Maple 129."""
    total = mp.mpf(0)
    for knot, weight in layers:
        if distance >= knot:
            continue
        limit = mp.sqrt(knot**2 - distance**2)
        left, right = max(lower, -limit), min(upper, limit)
        if right <= left:
            continue
        integrals = []
        for end in (left, right):
            radius = mp.sqrt(end**2 + distance**2)
            moments = [end, (end * radius + distance**2 * mp.asinh(end / distance)) / 2]
            for degree in range(2, 7):
                moments.append((end * radius**degree + degree * distance**2 * moments[-2]) / (degree + 1))
            integrals.append(mp.fsum(math.comb(6, degree) * (-1)**degree * knot**(6 - degree) * moment
                                     for degree, moment in enumerate(moments)))
        total += weight * (integrals[1] - integrals[0])
    return total


def _assert_matched_bottom_wall_reaction(ctx, gas, reaction):
    # At t=0 the registered wedge is well above the bottom support band.
    # Enumerate the full rectangular lattice there, and include its left,
    # right and bottom reflections. The Cartesian product includes both
    # corner images, as checked by curvatureBoundaries Maple 129.
    assert not gas.velocities.any() and not gas.bodyVelocities.any()
    positions = gas.positions.tolist()
    supports = gas.supports.tolist()
    widest = max(supports)
    with mp.workdps(40):
        length = mp.mpf(ctx.spec.L)
        bottom = -length / 4
        assert bottom + 2 * widest < -mp.mpf('0.075') * length
        band = {(mp.mpf(x), mp.mpf(y)) for x, y in positions if y < bottom + 2 * widest}
        band_x = sorted({x for x, _ in band})
        band_y = sorted({y for _, y in band})
        assert len(band_x) == ctx.spec.nx
        assert len(band) == len(band_x) * len(band_y)
        assert 0 < band_x[0] < band_x[-1] < length and band_y[0] > bottom
        image_x = sorted([*band_x, *[-x for x in band_x], *[2 * length - x for x in band_x]])
        image_y = sorted([*band_y, *[2 * bottom - y for y in band_y]])
        layers = tuple((mp.mpf(knot) / 7, weight) for knot, weight in ((7, 1), (5, -7), (3, 21), (1, -35)))
        normalisation = mp.mpf(5764801) / (113149 * mp.pi)

        forces, moments, legacy_forces = [], [], []
        for (x0, y0), h0, p0, m0, rho0 in zip(positions, supports, gas.pressures.tolist(),
                                              gas.masses.tolist(), gas.densities.tolist(), strict=True):
            y, h = mp.mpf(y0), mp.mpf(h0)
            if y - bottom >= h:
                continue
            x, pressure = mp.mpf(x0), mp.mpf(p0)
            radius_x = image_x[bisect_left(image_x, x - h):bisect_right(image_x, x + h)]
            radius_y = image_y[bisect_left(image_y, y - h):bisect_right(image_y, y + h)]
            values = []
            for donor_x in radius_x:
                for donor_y in radius_y:
                    q = mp.sqrt((x - donor_x)**2 + (y - donor_y)**2) / h
                    if q < 1:
                        values.append(mp.fsum(weight * (knot - q)**6 for knot, weight in layers if q < knot))
            # Maple 129 gives the reciprocal gather number density as the
            # apparent area and the trace from the two clipped endpoints.
            # The stationary wall has mirror pressure p_i.
            area = h**2 / (normalisation * mp.fsum(values))
            line = normalisation / h * _b7_finite_trace((y - bottom) / h, -x / h, (length - x) / h, layers)
            force = -2 * pressure * area * line
            forces.append(force)
            moments.append((x - length / 2) * force)
            legacy_forces.append(-2 * pressure * (mp.mpf(m0) / mp.mpf(rho0)) * line)

        expected_force = float(mp.fsum(forces))
        expected_moment = float(mp.fsum(moments))
        legacy_force = float(mp.fsum(legacy_forces))
    eps = torch.finfo(gas.positions.dtype).eps
    force_scale = abs(expected_force)
    assert force_scale > ctx.param('right_pressure') * ctx.spec.L
    # Match the existing Maple 113 accumulation budgets for a resolved
    # force and an absolute torque error scaled by the physical lever.
    force_error = 4 * len(forces) * eps * force_scale
    moment_error = 8 * len(forces) * eps * force_scale * (ctx.spec.L / 2)
    measured_force = reaction[1].item()
    # The two complete edge loads are close. Resolve their physical
    # difference as well as the magnitude of the bottom-wall force.
    assert 4 * abs(measured_force - expected_force) < abs(measured_force - legacy_force), (
        measured_force, expected_force, legacy_force)
    torch.testing.assert_close(reaction[:2], reaction.new_tensor([0, expected_force]), rtol=0, atol=force_error)
    assert reaction[2].item() == pytest.approx(expected_moment, abs=moment_error)


@pytest.mark.parametrize('scheme', ['CRKSPH', 'CompSPH', 'Monaghan', 'PESPH', 'GSPH', 'MFM', 'MFV'])
def test_sod_wedge_resolves_each_pressure_reaction_and_balances_gas_momentum(runtime, scheme):
    ctx, system = _sod_wedge(runtime, 'reflected', '--scheme', scheme)
    step = _attempt_wedge_step(ctx, system)
    assert step.step_status.successful
    stage = step.stages[0]
    _, gas, boundary, loads = stage.aux
    assert not boundary.status.any()
    channel = BodyLoadChannel.pressure
    face_forces = loads.elements[channel]['polygons'][:, :2].double()
    wedge_forces = face_forces[-3:]

    # Before the Sod wave arrives, the wedge is surrounded by the uniform
    # right state. curvatureBoundaries Maple 128 integrates -p n ds
    # independently along the three faces. Allow an effective length error
    # of one lattice spacing per endpoint, and check the tangential force.
    pressure = ctx.param('right_pressure')
    pr = pressure * 0.075 * ctx.spec.L
    reference = pr * wedge_forces.new_tensor([[1, 2], [-2, 0], [1, -2]])
    assert ((wedge_forces - reference).norm(dim=1) <= 2 * ctx.config.dx * pressure).all(), wedge_forces
    eps = torch.finfo(gas.positions.dtype).eps
    tangent = reference.roll(1, dims=1) * reference.new_tensor([-1, 1])
    assert ((wedge_forces * tangent).sum(dim=1).abs() <= 512 * eps * reference.square().sum(dim=1)).all()

    if scheme == 'CRKSPH':
        # The clockwise box starts at the top-left vertex, making its
        # bottom edge the third face in the shared polygon group.
        _assert_matched_bottom_wall_reaction(ctx, gas, loads.elements[channel]['polygons'][2].double())

    if scheme in ('MFM', 'MFV'):
        momentum_rate = stage.update.dQdt[:, 1:3].double().sum(dim=0)
    else:
        momentum_rate = (gas.masses.double()[:, None] * stage.update.dvdt.double()).sum(dim=0)
    reaction = loads.bodies[:, channel, :2].double().sum(dim=0)
    load_scale = face_forces.norm(dim=1).sum()
    assert momentum_rate.norm() > pr
    assert (momentum_rate + reaction).norm() <= 512 * eps * load_scale


@pytest.fixture(params=[
    [[-1, 0], [1, 1], [1, -1]],
    [[-1, 0], [1, -1], [0, 0], [1, 1]],
], ids=['clockwise', 'concave'])
def unsupported_polygon(tmp_path, request):
    config = tmp_path / 'obstacle.json'
    config.write_text(json.dumps({'params': {'obstacleVertices': request.param}}))
    return str(config)


@pytest.mark.parametrize('scheme', ['CRKSPH', 'MFM', 'MFV'])
def test_sod_wedge_rejects_unsupported_polygon_at_setup(runtime, unsupported_polygon, scheme):
    spec = _sod_spec(runtime, 'reflected', '--scheme', scheme, '--config', unsupported_polygon)
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        run(sodCylinderCase, spec.merged(nSteps=0))


def test_sod_wedge_rejects_unsupported_polygon_at_live_use(runtime, unsupported_polygon):
    ctx, system = _sod_wedge(runtime, 'reflected', '--config', unsupported_polygon)
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        _attempt_wedge_step(ctx, system)


def test_sod_wedge_rejects_unsupported_restored_pose_at_setup(runtime, tmp_path):
    from warpSPH.io.export import exportSimulationSystem

    ctx, system = _sod_wedge(runtime, 'reflected')
    # The case starts with a valid wedge. The checkpoint moves it through
    # the top of the box, so validation must use the restored pose.
    system.state.bodyPoses[1, 1] = 0.25 * ctx.spec.L
    exportSimulationSystem(str(tmp_path), 'restored', ctx.scheme, system)
    checkpoint = tmp_path / 'trajectory' / 'restored.h5'
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        run(sodCylinderCase, ctx.spec.merged(nSteps=0, resumeFrom=str(checkpoint)))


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


def test_bow_midpoint_evaluates_with_overlap(runtime):
    # The first explicit predictor leaves the initially resting gas fixed.
    # Maple 111 enumerates the enclosed lattice rows without a wall solve.
    ctx, system = _planar(runtime, bowShockCase, 'reflected')
    step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)
    _, predictor, boundary, _ = step.stages[1].aux
    gap = torch.linalg.vector_norm(predictor.positions - predictor.bodyPoses[1, :2], dim=1) - ctx.param('radius')
    assert (gap < 0).sum().item() == 9
    assert gap.min().item() == pytest.approx(-0.00178462268672099, abs=2 * torch.finfo(gap.dtype).eps)
    assert not boundary.status.any()
    assert torch.isfinite(predictor.densities[gap < 0]).all()
    assert (predictor.densities[gap < 0] > 0).all()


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
    assert not step.state.boundaryAdjacency.status.any()


def _nearest_gas_row(gas, point):
    return (gas.positions - gas.positions.new_tensor(point)).square().sum(dim=1).argmin().item()


def _assert_crossing_limit(samples, scales):
    # The two evaluations in each pair differ by a small signed gap. A
    # continuous output approaches a common limit as the gap shrinks.
    # Scales are the local gas support, density, acoustic acceleration and
    # pressure force over one lattice cell, in the configured case units.
    for name, scale in scales.items():
        coarse = (samples[0][name] - samples[1][name]).abs().max().item()
        fine = (samples[2][name] - samples[3][name]).abs().max().item()
        assert fine < 0.03 * scale, (name, fine, scale)
        assert fine < 0.5 * coarse + 0.002 * scale, (name, coarse, fine, scale)


def _assert_unaffected_gas(samples, eps, scales):
    for name, scale in scales.items():
        for sample in samples[1:]:
            torch.testing.assert_close(sample[name], samples[0][name], rtol=0,
                                       atol=256 * eps * scale, msg=f'interior {name}')


@pytest.mark.parametrize('case', [sedovWallsCase, bowShockCase], ids=lambda case: case.name)
def test_reflected_planar_face_crossing_limit(runtime, case):
    ctx, initial = _planar(runtime, case, 'reflected')
    gas = initial.state
    warm = case is bowShockCase
    y_wall = gas.positions.new_tensor(-0.5 * ctx.param('height') if warm else -1.0)
    x = 0.75 * ctx.spec.L if warm else 0.0
    row = _nearest_gas_row(gas, (x, y_wall.item()))
    interior = _nearest_gas_row(gas, (x, 0.0 if warm else -0.5))
    dx = ctx.config.dx
    rho = ctx.param('rho0')
    p = ctx.param('p0') if warm else 0.0
    scales = dict(support=4 * dx, density=rho)
    if warm:
        scales.update(acceleration=bowShockStates(ctx)['c0'] ** 2 / dx, force=p * dx)

    samples, controls = [], []
    for gap in (dx / 64, -dx / 64, dx / 512, -dx / 512, 0.0):
        # Displace one real wall-adjacent gas row, keeping the body roster,
        # clock, gas fields and all other rows identical across evaluations.
        trial = replace(initial, state=gas.clone())
        trial.state.positions[row, 1] = y_wall + gap
        signed_gap = (trial.state.positions[row, 1] - y_wall).item()
        if gap == 0:
            assert signed_gap == 0
        else:
            assert signed_gap * gap > 0
        update, _, stage, boundary, loads = ctx.stepFunction(trial, ctx.config.dt, ctx.config, ctx.schemeConfig)
        assert not boundary.status.any()
        assert stage.supports[row] > 0 and stage.densities[row] > 0
        pressure = BodyLoadChannel.pressure
        forces = loads.elements[pressure]['polygons'][:, :2].double()
        face_force = forces[forces[:, 1].argmin()]
        if warm:
            assert face_force[1] < -0.5 * p * ctx.spec.L
        else:
            # The registered Sedov gas starts cold at this face. Neither
            # the local acceleration nor the wall load has a pressure signal.
            assert not update.dvdt[row].any()
            assert not forces.any()
        for particle, values in ((row, samples), (interior, controls)):
            values.append(dict(support=stage.supports[particle].double(), density=stage.densities[particle].double(),
                               acceleration=update.dvdt[particle].double(), force=face_force))

    _assert_crossing_limit(samples, scales)
    # The represented contact state must agree with the two-sided fine
    # bracket. Its midpoint estimates the common limit.
    for name, scale in scales.items():
        limit = (samples[2][name] + samples[3][name]) / 2
        torch.testing.assert_close(samples[4][name], limit, rtol=0, atol=0.002 * scale,
                                   msg=f'contact {name}')
    _assert_unaffected_gas(controls, torch.finfo(gas.positions.dtype).eps,
                           {name: scale for name, scale in scales.items() if name != 'force'})


def test_reflected_disc_crossing_limit(runtime):
    ctx, initial = _planar(runtime, bowShockCase, 'reflected')
    gas = initial.state
    # Maple 111 identifies the first crossing row. Compute its ballistic
    # contact time on the positions and pose represented in this run.
    row = _nearest_gas_row(gas, (1599 / 4000, 31 / 4000))
    interior = _nearest_gas_row(gas, (0.75 * ctx.spec.L, 0.0))
    x, y = (gas.positions[row].double() - gas.bodyPoses[1, :2].double()).tolist()
    radius = ctx.param('radius')
    speed = bowShockStates(ctx)['U']
    contact = (x - math.sqrt(radius ** 2 - y ** 2)) / speed
    dx = ctx.config.dx
    p = ctx.param('p0')
    scales = dict(support=4 * dx, density=ctx.param('rho0'),
                  acceleration=bowShockStates(ctx)['c0'] ** 2 / dx, force=p * dx)
    samples, controls = [], []
    # Keep both brackets inside the separation to the next contact (Maple 111).
    for offset in (dx / 2048, -dx / 2048, dx / 16384, -dx / 16384):
        dt = ctx.config.dt.new_tensor(2 * (contact - offset / speed))
        trial = replace(initial, state=gas.clone())
        step = ctx.integrator.function(state=trial, f=ctx.stepFunction, dt=dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
        _, stage, boundary, loads = step.stages[1].aux
        update = step.stages[1].update
        gap = (stage.positions - stage.bodyPoses[1, :2]).double().norm(dim=1) - radius
        assert (gap < 0).sum().item() == int(offset < 0)
        assert gap[row].item() * offset > 0
        assert not boundary.status.any()
        assert stage.supports[row] > 0 and stage.densities[row] > 0
        force = loads.bodies[1, BodyLoadChannel.pressure, :2].double()
        assert force[0] < -p * radius
        assert update.dvdt[row].norm() > scales['acceleration']
        for particle, values in ((row, samples), (interior, controls)):
            values.append(dict(support=stage.supports[particle].double(), density=stage.densities[particle].double(),
                               acceleration=update.dvdt[particle].double(), force=force))

    _assert_crossing_limit(samples, scales)
    _assert_unaffected_gas(controls, torch.finfo(gas.positions.dtype).eps,
                           {name: scale for name, scale in scales.items() if name != 'force'})


@pytest.mark.parametrize('overlap', [False, True], ids=['pre-contact', 'production-cfl'])
def test_reflected_bow_midpoint_impulse_work_and_motion(runtime, overlap):
    overrides = {} if overlap else dict(cflFactor=0.001)
    ctx, system = _planar(runtime, bowShockCase, 'reflected', **overrides)
    speed = bowShockStates(ctx)['U']
    radius = ctx.param('radius')
    force_scale = ctx.param('p0') * radius
    pressure = BodyLoadChannel.pressure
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
        disc_reaction = loads.bodies[1, pressure].double()
        reactions = loads.bodies[:, pressure, :2].double()
        assert disc_reaction[0] < -force_scale
        assert abs(disc_reaction[2]) <= 128 * eps * radius * disc_reaction[:2].norm()
        work = -dt * speed * disc_reaction[0]
        torch.testing.assert_close(stage_gas.bodyPoses[1].double(), start + (elapsed + dt / 2) * disc_velocity,
                                   rtol=0.0, atol=8 * eps * ctx.spec.L)

        system = step.state
        gas = system.state
        elapsed += dt
        torch.testing.assert_close(gas.bodyPoses[0], before.bodyPoses[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(gas.bodyPoses[1].double(), start + elapsed * disc_velocity,
                                   rtol=0.0, atol=8 * eps * ctx.spec.L)
        torch.testing.assert_close(gas.bodyVelocities[1].double(), disc_velocity, rtol=0.0, atol=8 * eps * speed)
        assert not system.boundaryAdjacency.status.any()
        for label, state in (('midpoint', stage_gas), ('endpoint', gas)):
            for field in ('pressures', 'densities', 'internalEnergies', 'supports'):
                values = getattr(state, field)
                assert torch.isfinite(values).all() and (values > 0).all(), (label, field)
            assert torch.isfinite(state.positions).all() and torch.isfinite(state.velocities).all(), label
            gap = (state.positions.double() - state.bodyPoses[1, :2].double()).norm(dim=1) - radius
            if overlap:
                penetrating = (gap < 0).sum().item()
                # Maple 111 gives the first trial count from the resting
                # lattice. The later counts depend on the computed motion.
                assert penetrating > 0, (label, index, penetrating)
            else:
                assert (gap > 0).all(), (label, index)

        mass = gas.masses.double()
        # Accumulate stored increments in double. Resolve the nonzero work
        # itself even in FP32, where it is tiny relative to the total energy.
        assert abs(_energy_change(before, gas) - work) <= 2048 * eps * work
        impulse = (mass[:, None] * (gas.velocities.double() - before.velocities.double())).sum(dim=0)
        assert impulse[0] > dt * force_scale
        resolved_load = loads.elements[pressure]['polygons'][:, :2].double().norm(dim=1).sum()
        resolved_load += reactions[1].norm()
        assert (impulse + dt * reactions.sum(dim=0)).norm() <= 512 * eps * dt * resolved_load
        ctx.config.dt = bowShockCase.timestep(ctx, system)


@pytest.mark.parametrize('scheme', ['CompSPH', 'Monaghan', 'PESPH', 'GSPH', 'MFM', 'MFV'])
def test_reflected_disc_receives_the_gas_impulse_and_supplies_work(runtime, scheme):
    """A moving circular wall loads resting gas while all four outer walls stay fixed."""
    ctx, system = _planar(runtime, bowShockCase, 'reflected', scheme=scheme)
    if scheme == 'PESPH':
        from warpSPH.modules.pesph.initialization import initializePESPHState
        from warpSPH.modules.timestep.pesph import pesphTimestep
        initializePESPHState(system, ctx.config, ctx.schemeConfig)
        ctx.config.dt = pesphTimestep(ctx, system)
    before = system.state
    dt = float(ctx.config.dt)
    step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                   config=ctx.config, schemeConfig=ctx.schemeConfig)
    assert step.step_status.successful
    gas = step.state.state
    _, predictor, boundary, loads = step.stages[-1].aux
    assert not boundary.status.any()
    speed = bowShockStates(ctx)['U']
    eps = torch.finfo(gas.masses.dtype).eps
    assert gas.bodyPoses[1, 0].item() == pytest.approx(ctx.param('startX') + dt*speed, rel=8*eps)
    reaction = loads.bodies[:, BodyLoadChannel.pressure].double()
    radius = ctx.param('radius')
    assert -reaction[1, 0] > ctx.param('p0') * radius
    assert abs(reaction[1, 2]) <= 128 * eps * radius * reaction[1, :2].norm()
    if scheme in ('MFM', 'MFV'):
        # The conserved gas carries the changing MFV cell masses. Sum each
        # stage's body loads independently, including the stationary box.
        weights = (0.5, 0.5) if scheme == 'MFM' else (1.0,)
        force = torch.zeros_like(reaction)
        force_scale = 0.0
        for weight, stage in zip(weights, step.stages, strict=True):
            _, _, geometry, measured = stage.aux
            assert not geometry.status.any()
            force += weight * measured.bodies[:, BodyLoadChannel.pressure].double()
            force_scale += weight * sum(load[:, :2].double().norm(dim=1).sum()
                                        for load in measured.elements[BodyLoadChannel.pressure].values())
        accepted = step.state.stageLoads.bodies[:, BodyLoadChannel.pressure].double()
        torch.testing.assert_close(accepted, force, atol=8*eps*force_scale.item(), rtol=0)
        change = (gas.Q.double() - before.Q.double()).sum(0)
        assert abs(change[0]) <= 4*eps*before.Q[:, 0].double().sum()
        assert change[1] > dt * ctx.param('p0') * radius
        assert (change[1:3] + dt*force[:, :2].sum(0)).norm() <= 512*eps*dt*force_scale
        work = -dt * speed * force[1, 0]
        assert work > 32*eps*before.Q[:, -1].double().sum()
        assert abs(change[-1] - work) <= 4*eps*before.Q[:, -1].double().sum()
        return
    mass = gas.masses.double()
    delta = gas.velocities.double() - before.velocities.double()
    impulse = (mass[:, None] * delta).sum(0)
    assert impulse[0] > dt * ctx.param('p0') * radius
    wall_scale = loads.elements[BodyLoadChannel.pressure]['polygons'][:, :2].double().norm(dim=1).sum()
    assert (impulse + dt * reaction[:, :2].sum(0)).norm() <= 512 * eps * dt * (wall_scale + reaction[1, :2].norm())
    work = -dt * speed * reaction[1, 0]
    change = _energy_change(before, gas)
    if scheme in ('Monaghan', 'GSPH'):
        # With midpoint integration the kinetic increment uses the mean
        # endpoint velocity. The thermal rate uses the predictor velocity.
        mean = (gas.velocities.double() + before.velocities.double()) / 2
        change -= (mass[:, None] * delta * (mean - predictor.velocities.double())).sum()
    assert abs(change - work) <= 2048 * eps * work
