"""Canonical stokesArray registered-case coverage."""
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip('warpSPHBoundaries')

from warpSPH.cases.boundaries.stokesArray import stokesArrayCase
from warpSPH.runner import run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPH.runner.runner import prepareContext


def spec(*, device='cpu', nSteps=8, **params):
    case = stokesArrayCase
    declared = dict(case.params, shiftScheme='deltaSPH')
    declared.update(params)
    return CaseSpec(caseName=case.name, scheme=case.scheme, params=declared).merged(**case.defaults).merged(
        device=device, nx=32, nSteps=nSteps, execution='eager', cudaGraph=False,
        plot=False, store=False, progress=False, video=False, show=False, quiet=True)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('shape', ['disk', 'square'])
@pytest.mark.parametrize('law', ['alpha', 'morris'])
def test_periodic_body_and_drag_use_the_registered_wall(device, shape, law):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    r = run(stokesArrayCase, spec(device=device, shape=shape, fluidViscosity=law))
    assert r.nSteps == 8 and not r.diverged
    state = r.state.state
    cfg = r.ctx.schemeConfig
    wall = cfg._fluxbridgeWall
    wall.batch.check()
    assert int(wall._rigid_contact_status.numpy()[0]) == 0
    assert cfg.boundaryProvider is None
    assert wall.periodic_wall and wall._compact_periodic
    assert wall.search.periodic_images
    assert wall.morris == (law == 'morris')
    assert bool((state.kinds == 0).all())

    local = state.positions - .5
    if shape == 'disk':
        assert wall.geometry.is_discs
        radius, cut = .2, 0.
        assert wall.n == pytest.approx(32 * 32 * (1. - np.pi * (radius + cut) ** 2), rel=.02)
        distance = local.norm(dim=1) - radius
        assert float(distance.min()) > cut
    else:
        assert wall.geometry.boundary_edges and wall.geometry.element_count == 4
        displacement = local.abs() - 1. / 6.
        distance = displacement.clamp_min(0.).norm(dim=1) + displacement.max(dim=1).values.clamp_max(0.)
        assert float(distance.min()) > 0.
    assert wall.batch.work.capacity == wall.batch.pairs.capacity == 0
    assert cfg._fluxbridgeObstacleLoad.partials.size <= 128
    assert cfg._fluxbridgeObstacleLoad.output.size == 6

    # The retained arrays are the last RHS, while arrival positions belong to
    # the returned step. React with the same masses, but independent arithmetic.
    load = cfg._fluxbridgeObstacleLoad.values
    p, v = (-(state.masses[:, None] * wall.output_views[name]).sum(dim=0)
            for name in ('pressure', 'viscosity'))
    expected_force = torch.stack((p, v, p+v), dim=1)
    budget = 1e-5 if state.positions.dtype == torch.float32 else 1e-10
    torch.testing.assert_close(load, expected_force, rtol=budget, atol=budget)
    assert float(load[0, 0]) > 0. and float(load[0, 1]) > 0.
    assert abs(float(load[1, 2])) < budget

    diagnostic = r.trajectory[-1]
    assert diagnostic['bodyLoad'] == float(load[0, 2])
    assert diagnostic['bodyPressureLoad'] == float(load[0, 0])
    assert diagnostic['bodyViscousLoad'] == float(load[0, 1])
    assert diagnostic['superficialVelocity'] > 0.
    scale = cfg.fluid.restDensity * r.ctx.scratch['nuNominal'] * diagnostic['superficialVelocity']
    assert diagnostic['dragCoefficient'] == pytest.approx(diagnostic['bodyLoad'] / scale)

    stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(state.positions.device)))
              if state.positions.is_cuda else nullcontext())
    with stream:
        wall.update(state)
        first = wall.batch.values.numpy().copy()
        np.testing.assert_allclose(wall.distance.numpy(), distance.detach().cpu().numpy(), rtol=budget, atol=budget)
        state.positions = state.positions + state.positions.new_tensor([1., -1.])
        wall.update(state)
        wall.batch.check()
        assert int(wall._rigid_contact_status.numpy()[0]) == 0
        np.testing.assert_allclose(wall.distance.numpy(), distance.detach().cpu().numpy(), rtol=budget, atol=budget)
        np.testing.assert_allclose(wall.batch.values.numpy() * .125 ** 2, first * .125 ** 2,
                                   rtol=budget, atol=4 * budget)


@pytest.mark.parametrize('changes,pattern', [
    ({'shape': 'ellipse'}, 'shape=disk or shape=square'),
    ({'wallRepresentation': 'analytic'}, 'requires wallRepresentation=fluxbridge'),
    ({'wallPressureViscous': True}, 'viscous-pressure'),
    ({'wallViscosityClosure': 'noslipMoment'}, 'delta mirror viscosity'),
    ({'shifting': True, 'shiftScheme': 'michel2022', 'R': .4}, 'at most one obstacle image'),
])
def test_stokes_array_rejects_other_wall_models(changes, pattern):
    with pytest.raises((NotImplementedError, ValueError), match=pattern):
        prepareContext(stokesArrayCase, spec(**changes))


@pytest.mark.parametrize('scheme', ['dfsph', 'iisph'])
def test_stokes_array_does_not_select_an_unconnected_projection_wall(scheme):
    with pytest.raises(NotImplementedError, match='require 2D C2 deltaSPH'):
        prepareContext(stokesArrayCase, spec().merged(scheme=scheme))


@pytest.mark.parametrize('mode', [{'cudaGraph': True}, {'execution': 'graph'}])
def test_compact_wall_load_reports_explicit_graph_request(mode):
    with pytest.raises(NotImplementedError, match='requires eager execution'):
        prepareContext(stokesArrayCase, spec().merged(**mode))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('shape', ['disk', 'square'])
def test_pressure_consistency_cancels_uniform_pressure_and_keeps_the_load_gauge(device, shape):
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _stream
    from warpSPH.modules.pressure import computePressureForceSurfaceAware

    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    result = run(stokesArrayCase, spec(device=device, shape=shape, pressureConsistent=True, f=0.))
    ctx = result.ctx
    scheme, state = ctx.schemeConfig, result.state.state
    wall = scheme._fluxbridgeWall
    adjacency = result.state.adjacency
    budget = 1e-5 if state.positions.dtype == torch.float32 else 1e-10
    with _stream(state):
        state.surfaceIndicators.zero_()
        wall.update(state)
        typical = 7. / .125
        for pressure in (7., -7.):
            state.pressures = torch.full_like(state.pressures, pressure)
            acceleration = computePressureForceSurfaceAware(state, ctx.config, scheme, adjacency, wall=wall)
            assert float(acceleration.abs().max()) <= typical * budget
        # The original correction does not suppress physical free surfaces.
        near = int(wall.contact_views['distance'].argmin()) if hasattr(wall, 'contact_views') else int(np.argmin(wall.distance.numpy()))
        state.pressures.fill_(7.)
        state.surfaceIndicators[near] = 1
        acceleration = computePressureForceSurfaceAware(state, ctx.config, scheme, adjacency, wall=wall)
        assert float(acceleration[near].norm()) > typical * .01

        coordinates = state.positions
        base = coordinates[:,0] * .75 + coordinates[:,1] * .5
        load = scheme._fluxbridgeObstacleLoad
        prior = None
        # Use an explicit body-force continuation to check the load's raw A
        # even where the active RHS clamps its hydrostatic pressure.
        wall.wall_body_force = (.25, -.125)
        moments = wp.to_torch(wall.batch.values)
        gradient = wall.wm * moments[:,1:3]
        hydrostatic = wall.wm * scheme.fluid.restDensity * (.25*moments[:,3:5] - .125*moments[:,5:7])
        for offset in (0., 5.):
            state.pressures = base + offset
            load.update(state)
            mean = state.pressures.mean()
            expected_pressure = -(2. * (state.pressures-mean)[:,None]*gradient + hydrostatic)/state.densities[:,None]
            torch.testing.assert_close(wall.output_views['pressure'], expected_pressure, rtol=budget, atol=budget)
            expected_load = -(state.masses[:,None]*expected_pressure).sum(dim=0)
            torch.testing.assert_close(load.values[:,0], expected_load, rtol=budget, atol=budget)
            if prior is not None:
                torch.testing.assert_close(load.values[:,0], prior, rtol=budget, atol=budget)
            prior = load.values[:,0].clone()
