"""Coupled delta-SPH stages for stationary, moving and periodic triangle bodies."""
from importlib import import_module

import pytest
import torch
import warp as wp

from warpSPH.cases.common.weaklyCompressible import (
    WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS, buildRegionSystem, fluidRegion, shapeSdf,
)
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.runner import Case, run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore.type_config import get_torch_precision


def rotating_square_case(aligned=False, *, layout='single'):
    centers = [[.125, -.0625] if aligned else [.09375, -.09375]]
    if layout in ('multiple', 'moving-pair'):
        centers = [[-.34375, -.03125], [.34375, .03125]]
    elif layout == 'periodic':
        centers = [[.9995, -.09375]]
    elif layout == 'periodic-multiple':
        centers = [[.9995, -.09375], [-.34375, .03125]]
    periodic = layout.startswith('periodic')

    def tensor(ctx, value):
        return torch.tensor(value, dtype=ctx.dtype, device=ctx.device)

    def configure(ctx):
        config, scheme = ctx.config, ctx.schemeConfig
        config.dx = ctx.spec.L / ctx.spec.nx
        config.domain.min = tensor(ctx, [-1., -1.])
        config.domain.max = tensor(ctx, [1., 1.])
        config.domain.periodic.fill_(False)
        if periodic:
            config.domain.periodic[0] = True
        config._hasBoundaryParticles = False
        scheme.gravityConfig.active = False
        scheme.surfaceDetectionConfig.active = layout != 'single'
        if scheme.surfaceDetectionConfig.active:
            from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme
            scheme.surfaceDetectionConfig.scheme = SurfaceDetectionScheme.Barecasco
        scheme.shiftProperties.active = False
        scheme.diffusionParams.inviscid = False
        scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        scheme.diffusionParams.viscidNu = .012
        scheme.wallViscosityClosure = 'noslipMoment'
        scheme.fluxbridgeWallBC = 'noSlip'
        coords = tensor(ctx, [[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]])
        elements = coords[torch.tensor([[0, 1, 2], [0, 2, 3]], device=ctx.device)].contiguous()
        sides = torch.tensor([0, 1, 4, 5], dtype=torch.int32, device=ctx.device)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(ctx.device))) if ctx.device.type == 'cuda' else wp.ScopedDevice('cpu'):
            scheme.fluxbridgeDomain = Geometry(wp.from_torch(elements), 2, boundary_sides=wp.from_torch(sides))
            if len(centers) > 1:
                vertices = torch.cat((coords,tensor(ctx,[[0.,0.]])))
                fans = torch.tensor([[0,1,4],[1,2,4],[2,3,4],[3,0,4]],device=ctx.device)
                second_sides = torch.tensor([0,3,6,9],dtype=torch.int32,device=ctx.device)
                ctx.scratch['secondMesh'] = Geometry(wp.from_torch(vertices[fans].contiguous()), 2,
                                                     boundary_sides=wp.from_torch(second_sides))
        elements_per_scene = 6 if len(centers) > 1 else 2
        scheme.fluxbridgePairCapacity = elements_per_scene * ctx.spec.nx**2
        scheme.fluxbridgeCellCapacity = 64 * elements_per_scene

    def build(ctx):
        outer = shapeSdf('box', args=[[1. if layout != 'single' else .75, .75]])
        images = tuple(shapeSdf('box', args=[[.25, .25]], offset=[x+dx,y])
                       for x,y in centers for dx in ((-2.,0.,2.) if periodic else (0.,)))

        def fluid_outline(p):
            distance, normal = outer(p)
            for square in images:
                square_distance, square_normal = square(p)
                normal = torch.where((-square_distance > distance)[:,None],-square_normal,normal)
                distance = torch.maximum(distance,-square_distance)
            return distance, normal

        return buildRegionSystem(ctx, [fluidRegion(ctx, fluid_outline)])

    def initialize(ctx, system):
        scheme, state = ctx.schemeConfig, system.state
        state.densities[:] = 1. + .001 * (state.positions[:, 0] + .5)
        state.velocities.zero_()
        empty = state.positions[:0]
        scalars = state.masses[:0]
        indices = state.kinds[:0]
        bodies = []
        for index, center in enumerate(centers):
            if index == 0:
                linear, spin = ([.5, -.025] if periodic else [.04, -.025]), .7
            elif layout == 'moving-pair':
                linear, spin = [-.03,.05], -.5
            else:
                linear, spin = [0.,0.], 0.
            body = RigidBody(
                centerOfMass=tensor(ctx, center), orientation=tensor(ctx, 0.),
                angularVelocity=tensor(ctx, spin), linearVelocity=tensor(ctx, linear),
                mass=tensor(ctx, .5), inertia=tensor(ctx, .5 * .5**2 / 6),
                particlePositions=empty, particleVelocities=empty, particleMasses=scalars,
                particleUIDs=indices, particleIndices=indices, particleBoundaryDistances=scalars,
                particleBoundaryNormals=empty, ghostParticlePositions=empty, ghostParticleIndices=indices,
                ghostParticleUIDs=indices, ghostParticleBoundaryDistances=scalars, ghostParticleBoundaryNormals=empty,
                sdf=None, dynamic=index == 0 or layout == 'moving-pair',
                representation=scheme.fluxbridgeDomain if index == 0 else ctx.scratch['secondMesh'],
            )
            bodies.append(body)
        scheme.rigidBodies = bodies

    def diagnostics(ctx, system):
        return {'maxVelocity': float(system.state.velocities.norm(dim=-1).max())}

    return Case(name='rotatingTriangleRegression', scheme='deltaSPH',
                description='Viscous transfer between fluid and a free rotating square',
                configureScheme=configure, buildSystem=build, initialConditions=initialize, diagnostics=diagnostics,
                defaults=WEAKLY_COMPRESSIBLE_DEFAULTS, params={**WEAKLY_COMPRESSIBLE_PARAMS, 'soundSpeed': 10.})


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('aligned', [False, True], ids=['staggered', 'aligned'])
def test_rotating_triangle_applies_morris_and_pressure_to_fluid_and_body(device, aligned, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    case = rotating_square_case(aligned)
    dt = .00025
    observed = []
    diagnostics = case.diagnostics
    delta = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    book = delta.bookWallLoads
    fluid_forces = []

    def observe_fluid_operator(operator):
        def observed_operator(state, *args, **kwargs):
            acceleration = operator(state, *args, **kwargs)
            fluid_forces.append((state.masses[:, None] * acceleration).sum(0))
            return acceleration

        return observed_operator

    for module, name in (
        ('warpSPH.modules.pressure.surfaceAware', 'computePressureSurfaceAwareWarp'),
        ('warpSPH.modules.deltaSPH.velocityDissipation', 'computeVelocityDiffusionDeltaSPH'),
    ):
        owner = import_module(module)
        monkeypatch.setattr(owner, name, observe_fluid_operator(getattr(owner, name)))

    def capture(wall, pressure_viscosity, state, config, scheme, adjacency, provider, **kwargs):
        book(wall, pressure_viscosity, state, config, scheme, adjacency, provider, **kwargs)
        body = scheme.rigidBodies[0]
        assert state.positions.dtype == body.centerOfMass.dtype == dtype
        status = int(wp.to_torch(wall._rigid_status)[0])
        assert status == 0
        force = state.masses[:, None] * torch.stack((wall.output_views['pressure'], wall.output_views['viscosity']))
        lever = state.positions - body.centerOfMass
        expected = torch.cat((-force.sum(1), -(lever[:, 0] * force[..., 1] - lever[:, 1] * force[..., 0]).sum(1)[:, None]), dim=1)
        torch.testing.assert_close(body.load, expected, atol=budget, rtol=budget)
        relative = state.velocities - (body.linearVelocity + body.angularVelocity * torch.stack((-lever[:, 1], lever[:, 0]), dim=1))
        viscous_power = (force[1] * state.velocities).sum() + body.load[1, :2] @ body.linearVelocity + body.load[1, 2] * body.angularVelocity
        torch.testing.assert_close(viscous_power, (force[1] * relative).sum(), atol=budget, rtol=budget)
        old_linear, old_angular = body.linearVelocity, body.angularVelocity
        loads = body.load.sum(0)
        assert len(fluid_forces) == 2
        fluid_impulse = dt * (fluid_forces[0] + fluid_forces[1])
        fluid_forces.clear()
        observed.append({
            'body_linear': old_linear + dt * loads[:2] / body.mass,
            'fluid_impulse': fluid_impulse,
            'body_angular': old_angular + dt * loads[2] / body.inertia,
            'viscous_power': float(viscous_power),
            'force_error': float((body.load[:, :2] - expected[:, :2]).abs().max()),
            'torque_error': float((body.load[:, 2] - expected[:, 2]).abs().max()),
        })

    monkeypatch.setattr(delta, 'bookWallLoads', capture)

    from dataclasses import replace

    expected_momentum = None

    def check_advance(ctx, system):
        nonlocal expected_momentum
        state = system.state
        body = ctx.schemeConfig.rigidBodies[0]
        momentum = (state.masses[:, None] * state.velocities).sum(0) + body.mass * body.linearVelocity
        if expected_momentum is None:
            expected_momentum = momentum
        else:
            row = observed[-1]
            expected_momentum = expected_momentum + row['fluid_impulse']
            torch.testing.assert_close(momentum, expected_momentum, atol=budget, rtol=budget)
            torch.testing.assert_close(body.linearVelocity, row['body_linear'], atol=budget, rtol=budget)
            torch.testing.assert_close(body.angularVelocity, row['body_angular'], atol=budget, rtol=budget)
        return diagnostics(ctx, system)

    case = replace(case, diagnostics=check_advance)
    spec = CaseSpec(scheme='deltaSPH', params=case.params).merged(**case.defaults).merged(
        nx=32, L=2., nSteps=8, dt=dt, n_h=4., precision=precision, device=device, kernel='Wendland2',
        integrationScheme='forwardEuler', execution='eager', cudaGraph=False, adaptiveDt=False, tLimit=None,
        plot=False, store=False, show=False, progress=False, quiet=True,
    )
    completed = run(case, spec)
    assert not completed.diverged and completed.nSteps == 8 and len(observed) == 8
    wall = completed.ctx.schemeConfig._fluxbridgeWall
    wall.batch.check()
    assert int(wp.to_torch(wall._rigid_status)[0]) == 0
    assert wall.batch.work_storage.capacity == wall.batch.pairs.capacity == 0
    body = completed.ctx.schemeConfig.rigidBodies[0]
    assert 0. < float(body.angularVelocity) < .7
    assert all(row['viscous_power'] < 0. for row in observed)
    print(precision, device, 'wall power and residuals',
          max(row['viscous_power'] for row in observed),
          max(row['force_error'] for row in observed),
          max(row['torque_error'] for row in observed),
          'final angular velocity', float(body.angularVelocity))


def _square_boundary_reference(levers, poses, state):
    """Independent clipped-edge quadrature for pressure and moving continuity."""
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(64)
    supports = state.supports.detach().cpu().numpy().astype(float)
    pressure = state.pressures.detach().cpu().numpy().astype(float)
    density = state.densities.detach().cpu().numpy().astype(float)
    masses = state.masses.detach().cpu().numpy().astype(float)
    surface = state.surfaceIndicators.detach().cpu().numpy()
    scale = masses * (np.maximum(pressure, 0.) + np.where((pressure >= 0.) | (surface == 1), pressure, -pressure)) / density
    result = []
    continuity = np.zeros_like(density)
    fluid_velocity = state.velocities.detach().cpu().numpy().astype(float)
    for pose, lever in zip(poses, levers):
        world = lever.detach().cpu().numpy().astype(float)
        angle = float(pose[2])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c,-s],[s,c]])
        local = world @ rotation
        gradient = np.zeros_like(local)
        for axis in range(2):
            tangent_axis = 1-axis
            for side in (-1, 1):
                height = side*.25 - local[:,axis]
                reach = np.sqrt(np.maximum(0.,supports**2-height**2))
                left = np.maximum(-.25, local[:,tangent_axis]-reach)
                right = np.minimum(.25, local[:,tangent_axis]+reach)
                middle = np.maximum(left, np.minimum(right, local[:,tangent_axis]))
                for start, stop in ((left, middle), (middle, right)):
                    half = np.maximum(0.,stop-start)/2
                    chord = (start+stop)[:,None]/2 + half[:,None]*nodes - local[:,tangent_axis,None]
                    r = np.hypot(chord, height[:,None])/supports[:,None]
                    w = 7./np.pi/supports[:,None]**2 * np.maximum(0.,1.-r)**4 * (1.+4.*r)
                    gradient[:,axis] -= side*half*(w @ weights)
        gradient = gradient @ rotation.T
        body_velocity = pose[3:5].detach().cpu().numpy().astype(float)
        point_velocity = body_velocity + float(pose[5])*world[:,[1,0]]*[-1.,1.]
        continuity += 2.*density*((fluid_velocity-point_velocity)*gradient).sum(1)
        reaction = gradient*scale[:,None]
        force = reaction.sum(0)
        torque = (world[:,0]*reaction[:,1]-world[:,1]*reaction[:,0]).sum()
        result.append([force[0],force[1],torque])
    return tuple(torch.as_tensor(a,dtype=state.positions.dtype,device=state.positions.device)
                 for a in (result,continuity))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('layout', ['multiple', 'moving-pair', 'periodic', 'periodic-multiple'])
@pytest.mark.parametrize('integrator', ['forwardEuler', 'rungeKutta2', 'rungeKutta4'])
def test_body_load_ownership_and_periodic_source_levers(device, layout, integrator, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    records = []
    dt = .00025
    case = rotating_square_case(layout=layout)
    from dataclasses import replace
    tableau_weights = {'forwardEuler': (1.,), 'rungeKutta2': (0.,1.),
                       'rungeKutta4': (1/6,1/3,1/3,1/6)}[integrator]
    committed = None
    diagnostic = case.diagnostics
    delta = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    book = delta.bookWallLoads

    def capture(wall, pressure_viscosity, state, config, scheme, adjacency, provider, **kwargs):
        book(wall, pressure_viscosity, state, config, scheme, adjacency, provider, **kwargs)
        bodies = scheme.rigidBodies
        points = state.positions
        levers, distances = [], []
        for pose in state.rigidMotion:
            lever = points - pose[:2]
            if layout.startswith('periodic'):
                lever[:,0] -= 2*torch.round(lever[:,0]/2)
            levers.append(lever)
            c, s = torch.cos(pose[2]), torch.sin(pose[2])
            x, y = lever.unbind(1)
            local = torch.stack((c*x+s*y,-s*x+c*y),1).abs()-.25
            distances.append(local.clamp_min(0).norm(dim=1) + local.amax(1).clamp_max(0))
        n = wall.batch.neighbors
        assert int(wp.to_torch(wall._rigid_status)[0]) == 0, {
            'geometry': wp.to_torch(wall.geometry.status),
            'search': wp.to_torch(wall.search.status),
            'batch': wp.to_torch(wall.batch.status),
            'neighbors': wp.to_torch(n.status),
            'capacity': n.element.shape[0],
            'live count': wp.to_torch(n.live_count),
        }
        distance = torch.stack(distances)
        pressure_loads = torch.stack(tuple(body.load[0] for body in bodies))
        pressure_reference, continuity_reference = _square_boundary_reference(levers, state.rigidMotion, state)
        continuity = wall.output_views['continuity']
        torch.testing.assert_close(continuity, continuity_reference, atol=budget, rtol=budget)
        torch.testing.assert_close(pressure_loads, pressure_reference, atol=budget, rtol=budget)
        selected = distance.abs().argmin(0)
        viscosity = -state.masses[:,None]*wall.output_views['viscosity']
        power = torch.zeros((),dtype=dtype,device=device)
        for i,(body,lever) in enumerate(zip(bodies,levers)):
            chosen = selected == i
            loads = viscosity[chosen]
            selected_levers = lever[chosen]
            moment = (selected_levers[:,0]*loads[:,1]-selected_levers[:,1]*loads[:,0]).sum()
            expected = torch.cat((loads.sum(0),moment.reshape(1)))
            torch.testing.assert_close(body.load[1], expected, atol=budget, rtol=budget)
            pose = state.rigidMotion[i]
            power += body.load[1,:2] @ pose[3:5] + body.load[1,2]*pose[5]
        power -= (viscosity*state.velocities).sum()
        assert float(power) < 0.
        records.append((float(state.rigidMotion[0,0]), bool(((distance < state.supports).sum(0) > 1).any()),
                        float((pressure_loads-pressure_reference).abs().max()), float(power), torch.stack(tuple(b.load for b in bodies)),
                        float((continuity-continuity_reference).abs().max())))

    def accepted(ctx, system):
        nonlocal committed
        bodies = ctx.schemeConfig.rigidBodies
        if records:
            stages = records[-len(tableau_weights):]
            expected = sum(weight*stage[4] for weight,stage in zip(tableau_weights,stages))
            for i, body in enumerate(bodies):
                torch.testing.assert_close(body.load,expected[i],atol=budget,rtol=budget)
                if body.dynamic:
                    load = expected[i].sum(0)
                    torch.testing.assert_close(body.angularVelocity,committed[i][0]+dt*load[2]/body.inertia,
                                               atol=budget,rtol=budget)
                    torch.testing.assert_close(body.linearVelocity,committed[i][1]+dt*load[:2]/body.mass,
                                               atol=budget,rtol=budget)
        committed = tuple((b.angularVelocity.clone(),b.linearVelocity.clone()) for b in bodies)
        return diagnostic(ctx, system)

    monkeypatch.setattr(delta, 'bookWallLoads', capture)
    case = replace(case, diagnostics=accepted)
    spec = CaseSpec(scheme='deltaSPH', params=case.params).merged(**case.defaults).merged(
        nx=32, L=2., nSteps=8, dt=dt, n_h=4., precision=precision, device=device, kernel='Wendland2',
        integrationScheme=integrator, execution='eager', cudaGraph=False, adaptiveDt=False, tLimit=None,
        plot=False, store=False, show=False, progress=False, quiet=True,
    )
    result = run(case, spec)
    assert result.nSteps == 8 and not result.diverged
    wall = result.ctx.schemeConfig._fluxbridgeWall
    wall.batch.check()
    assert wall.batch.pairs.capacity == wall.batch.work_storage.capacity == 0
    if 'multiple' in layout:
        assert any(row[1] for row in records)
        stationary = result.ctx.schemeConfig.rigidBodies[1]
        assert float(stationary.linearVelocity.norm()) == 0.
        assert float(stationary.angularVelocity) == 0.
        assert float(stationary.load.norm()) > 0.
    if layout.startswith('periodic'):
        assert records[0][0] < 1. < records[-1][0]
    print(layout, integrator, precision, device, 'pressure wrench error',
          max(row[2] for row in records), 'least viscous dissipation', max(row[3] for row in records),
          'continuity error', max(row[5] for row in records))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_penetration_correction_uses_contact_owner_and_image(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels

    dtype = get_torch_precision()
    k = _kernels('float32' if dtype == torch.float32 else 'float64', rigid_motion=True)
    def tensor(values):
        return torch.tensor(values,dtype=dtype,device=device)
    def view(values, warp_dtype=None):
        return wp.from_torch(tensor(values),dtype=warp_dtype)

    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))) if device.startswith('cuda') else wp.ScopedDevice('cpu'):
        distance = view([0.]*3)
        normals = view([[1.,0.,0.]]*3,k.vec)
        owners = wp.from_torch(torch.tensor([0,1,0],dtype=torch.int32,device=device))
        points = view([[-.9,.25,0.],[.25,.25,0.],[-.9,-.25,0.]],k.vec)
        # Image shift on the y axis affects the rotational x velocity.
        images = view([[0.,2.,0.],[0.,0.,0.],[0.,0.,0.]],k.vec)
        center = view([[-.9,-1.75],[.25,0.]])
        linear = view([[.5,0.],[1.,0.]])
        spin = view([1.,-1.])
        velocity = view([[0.,0.],[.5,0.],[0.,0.]])
        output = wp.empty((3,2),dtype=k.real,device=device)
        wp.launch(k.impulse,3,[velocity,distance,normals,owners,view([[1.]]*3),k.real(1.),k.real(.1),
                               points,owners,images,center,linear,spin,output],device=device)
        torch.testing.assert_close(wp.to_torch(output),tensor([[.5,0.],[.75,0.],[0.,0.]]))
