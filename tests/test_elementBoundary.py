"""Consumer tests for geometry, replay and ownership of accepted loads."""

from copy import copy
from dataclasses import MISSING, fields, replace
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import warp as wp

fb = pytest.importorskip('warpSPHBoundaries.fluxbridge')

from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.evaluation.elementBoundary import ElementBoundary
from warpSPH.rigidBody.loads import accumulateBodyLoads
from warpSPH.rigidBody.stages import advanceBodies
from warpSPH.utils.cudaGraph import GraphedIntegratorStep
from warpSPHCore import DomainDescription, SupportScheme, buildVerletList
from warpSPHCore.wp_type_config import get_torch_precision
from warpSPHIntegrators.state import IntegrationResult, StageResult


@wp.kernel(enable_backward=False)
def _geometry(rows: fb.InteractionRows, counts: wp.array(dtype=wp.int32),
              levers: wp.array(dtype=fb.interactions.vec2)):
    particle = wp.tid()
    for k in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, k)
        if hit.active:
            counts[particle] += 1
            # The fixtures have one exact interaction per body with the first
            # particle. Keep that lever for the frontend load check.
            if particle == 0:
                wp.atomic_add(levers, hit.body, hit.query - hit.centre)


def _tensor(device):
    return lambda value: torch.tensor(value, device=device, dtype=get_torch_precision())


def _body(tensor, kind, points, centre, *, radii=None, dynamic=False):
    required = {field.name: None for field in fields(RigidBody)
                if field.default is MISSING and field.default_factory is MISSING}
    required.update(centerOfMass=tensor(centre), orientation=tensor(0),
                    angularVelocity=tensor(0), linearVelocity=tensor([0, 0]),
                    mass=tensor(2), inertia=tensor(1))
    return RigidBody(**required, dynamic=dynamic, discretization=fb.Discretization(
        kind, tensor(points), None if radii is None else tensor(radii)))


def _domain(tensor, *, periodic=True):
    lo = tensor([0, 0])
    return DomainDescription(lo, tensor([1, 1]),
                             torch.tensor([periodic, False], device=lo.device), 2)


def _prepare(boundary, state, domain, prior=None):
    def particleSearch(*, forceRebuild):
        return buildVerletList(
            state, domain, verletScale=2.0, supportMode=SupportScheme.Gather,
            priorNeighborhood=prior, forceRebuild=forceRebuild, storeI=False,
        )

    return boundary.prepareStage(state, domain, particleSearch, verletScale=2.0)


def _evaluate(boundary, stage, bodies):
    counts = torch.zeros(stage.positions.shape[0], dtype=torch.int32, device=stage.positions.device)
    levers = stage.positions.new_zeros((bodies, 2))
    stage.evaluate({kind: _geometry for kind in boundary.groups},
                   outputs=(wp.from_torch(counts), wp.from_torch(levers, dtype=fb.interactions.vec2)))
    return counts, levers


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_element_stage_uses_live_support_and_world_image_for_body_loads(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    t = _tensor(device)
    bodies = [
        _body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]], [1, 0.25], dynamic=True),
        _body(t, 'discs', [[[0, 0]]], [0.015625, 0.25], radii=[0.015625]),
        _body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]], [0.5, 0.25]),
        _body(t, 'triangles', [[[0, 0], [0.0625, 0], [0, 0.0625]]], [0, 0.25]),
    ]
    state = SimpleNamespace(positions=t([[0.015625, 0.25], [0.5, 0.25], [0.5, 0.296875]]),
                            supports=t([0.03125] * 3))
    domain = _domain(t)
    boundary = ElementBoundary(bodies, device=state.positions.device)
    particle, stage = _prepare(boundary, state, domain)
    assert particle.numRows == 3
    assert stage.flags.tolist() == [0, 0, 0]
    counts, levers = _evaluate(boundary, stage, len(bodies))
    assert counts.tolist() == [3, 1, 0]
    torch.testing.assert_close(levers, t([[0.015625, 0], [0, 0], [0, 0], [0.015625, 0]]),
                               atol=0, rtol=0)
    # Apply a known signed force at the actual seam interaction, then use the
    # ordinary frontend integrator to advance the accepted load.
    stepLoads = t([[[0, 0, 0]] * 2] * len(bodies))
    accumulateBodyLoads(stepLoads[:, 0], torch.tensor([0], device=device),
                        t([[0, 2]]), levers[:1])
    assert stepLoads[0, 0].tolist() == [0, 2, 0.03125]
    advanceBodies(SimpleNamespace(state=state), 0.5, SimpleNamespace(rigidBodies=bodies),
                  stepLoads=stepLoads)
    torch.testing.assert_close(bodies[0].centerOfMass, t([1, 0.5]), atol=0, rtol=0)
    assert bodies[0].orientation.item() == 0.0078125
    boundary.updatePoses(bodies)
    _, stage = _prepare(boundary, state, domain, particle)
    assert stage.flags.tolist() == [0, 0, 0]
    assert _evaluate(boundary, stage, len(bodies))[0].tolist() == [2, 1, 0]


def test_graph_discards_stale_stage_and_raises_on_invalid_pose():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    t = _tensor('cuda')
    bodies = [_body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]], [0.25, 0.25])]
    bodies[0].linearVelocity[1] = 0.015625
    boundary = ElementBoundary(bodies, device='cuda')
    domain = _domain(t)

    class System(SimpleNamespace):
        def graphKey(self):
            return boundary.graphKey(domain)

    system = System(state=SimpleNamespace(positions=t([[0.25, 0.25], [0.5, 0.25]]),
                                          supports=t([0.03125, 0.03125]),
                                          counts=torch.zeros(2, device='cuda', dtype=torch.int32)),
                    adjacency=None, t=0.0)
    dt = t(0.125)

    def integrate(*, state, f, dt, **kwargs):
        adjacency, stage = _prepare(boundary, state.state, domain, state.adjacency)
        result = copy(state)
        result.state = copy(state.state)
        result.adjacency = adjacency
        result.state.counts, _ = _evaluate(boundary, stage, len(bodies))
        result.t = state.t + dt
        advanceBodies(result, dt, kwargs['schemeConfig'])
        return IntegrationResult(state=result, stages=[StageResult(aux=None, update=None)])

    step = GraphedIntegratorStep(integrate, None)
    config, scheme = SimpleNamespace(dt=dt), SimpleNamespace(rigidBodies=bodies)
    warm = step(system, dt, config, scheme).state
    assert warm.state.counts.tolist() == [1, 0]
    assert bodies[0].centerOfMass[1].item() == 0.25 + 1 / 512
    boundary.updatePoses(bodies)
    replayed = step(warm, dt, config, scheme).state
    assert step.replays == 1 and step.disabled is None
    assert replayed.state.counts.tolist() == [1, 0]
    assert bodies[0].centerOfMass[1].item() == 0.25 + 2 / 512

    bodies[0].centerOfMass[0] = 0.5
    boundary.updatePoses(bodies)
    next_state = step(replayed, dt, config, scheme).state
    assert next_state.state.counts.tolist() == [0, 1]
    assert replayed.state.counts.tolist() == [1, 0]
    assert bodies[0].centerOfMass[1].item() == 0.25 + 3 / 512

    # Recapture the rebuilt buffers. A nonfinite pose has no valid replay
    # and must be diagnosed even though the fluid velocity was never NaN.
    boundary.updatePoses(bodies)
    next_state = step(next_state, dt, config, scheme).state
    assert step.disabled is None
    assert next_state.state.counts.tolist() == [0, 1]
    assert bodies[0].centerOfMass[1].item() == 0.25 + 4 / 512
    bodies[0].centerOfMass[0] = float('nan')
    boundary.updatePoses(bodies)
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        step(next_state, dt, config, scheme)
    assert next_state.state.counts.tolist() == [0, 1]
    assert bodies[0].centerOfMass[1].item() == 0.25 + 4 / 512


@pytest.mark.parametrize('invalid', [False, True])
def test_registered_runner_checks_fresh_element_status_before_committing_pose(monkeypatch, invalid):
    from warpSPH.cases.wallBounded.movingObstacle import movingObstacleCase
    from warpSPH.runner import run

    observed = {}
    delta = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    normal_search = delta.buildVerletList

    def initial_conditions(ctx, system):
        movingObstacleCase.initialConditions(ctx, system)
        body = ctx.schemeConfig.rigidBodies[0]
        observed['body'] = body
        observed['initial_theta'] = body.orientation.clone()
        observed['expected_theta'] = body.orientation + body.angularVelocity * ctx.config.dt
        observed['dt'] = float(ctx.config.dt)
        observed['input'] = system.state
        observed['input_positions'] = system.state.positions.clone()

        # Probe the geometry lifecycle at the real scheme's search call.
        # The case retains its sampled obstacle and physical wall terms.
        probe = copy(body)
        centre = system.state.positions.new_zeros((1, 1, 2))
        radius = system.state.positions.new_full((1,), ctx.spec.L * (0.375 if invalid else 0.0625))
        probe.discretization = fb.Discretization('discs', centre, radius)
        owner = ElementBoundary([probe], device=system.state.positions.device)

        def search(state, domain, **kwargs):
            particle, _ = owner.prepareStage(
                state, domain, lambda **force: normal_search(state, domain, **kwargs, **force),
                verletScale=kwargs['verletScale'],
            )
            return particle

        monkeypatch.setattr(delta, 'buildVerletList', search)

    def accepted(ctx, state, step):
        observed.setdefault('accepted', []).append(step)
        torch.testing.assert_close(observed['body'].orientation, observed['expected_theta'], rtol=0, atol=0)

    case = replace(movingObstacleCase, initialConditions=initial_conditions, acceptedStep=accepted)
    options = dict(device='cpu', scheme='deltaSPH', precision=str(get_torch_precision()).rsplit('.', 1)[-1],
                   nSteps=1, cudaGraph=False,
                   plot=False, video=False, store=False, show=False, progress=True, quiet=True)
    if invalid:
        with pytest.raises(ValueError, match='Invalid boundary search input'):
            run(case, **options)
        assert 'accepted' not in observed
        torch.testing.assert_close(observed['body'].orientation, observed['initial_theta'], rtol=0, atol=0)
        torch.testing.assert_close(observed['input'].positions, observed['input_positions'], rtol=0, atol=0)
    else:
        result = run(case, **options)
        assert observed['accepted'] == [1] and not result.diverged
        assert result.state.t == observed['dt']
