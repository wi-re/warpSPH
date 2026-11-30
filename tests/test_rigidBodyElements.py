"""Consumer tests for geometry, replay and ownership of accepted loads."""

from copy import copy
from dataclasses import MISSING, fields, replace
from types import SimpleNamespace

import pytest
import torch
import warp as wp

fb = pytest.importorskip('warpSPHBoundaries.fluxbridge')

from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.rigidBody.elements import ElementBoundary
from warpSPH.rigidBody.loads import accumulateBodyLoads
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


def _body(tensor, kind, points, *, radii=None, dynamic=False):
    required = {field.name: None for field in fields(RigidBody)
                if field.default is MISSING and field.default_factory is MISSING}
    required.update(mass=tensor(2), inertia=tensor(1))
    return RigidBody(**required, dynamic=dynamic, discretization=fb.Discretization(
        kind, tensor(points), None if radii is None else tensor(radii)))


def _bodies(tensor, positions, supports, bodies, centres):
    """A particle state carrying `bodies` at `centres` with zero velocity."""
    poses = tensor([[*centre, 0] for centre in centres])
    return SimpleNamespace(positions=positions, supports=supports, rigidBodies=tuple(bodies),
                           bodyPoses=poses, bodyVelocities=torch.zeros_like(poses))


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
        _body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]]),
        _body(t, 'discs', [[[0, 0]]], radii=[0.015625]),
        _body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]]),
        _body(t, 'triangles', [[[0, 0], [0.0625, 0], [0, 0.0625]]]),
    ]
    state = _bodies(t, t([[0.015625, 0.25], [0.5, 0.25], [0.5, 0.296875]]), t([0.03125] * 3),
                    bodies, [[1, 0.25], [0.015625, 0.25], [0.5, 0.25], [0, 0.25]])
    domain = _domain(t)
    boundary = ElementBoundary(state, device=state.positions.device)
    particle, stage = _prepare(boundary, state, domain)
    assert particle.numRows == 3
    assert stage.flags.tolist() == [0, 0, 0]
    counts, levers = _evaluate(boundary, stage, len(bodies))
    assert counts.tolist() == [3, 1, 0]
    torch.testing.assert_close(levers, t([[0.015625, 0], [0, 0], [0, 0], [0.015625, 0]]),
                               atol=0, rtol=0)
    # A known signed force at the actual seam interaction gives the torque
    # about the body centre.
    stepLoads = t([[[0, 0, 0]] * 2] * len(bodies))
    accumulateBodyLoads(stepLoads[:, 0], torch.tensor([0], device=device),
                        t([[0, 2]]), levers[:1])
    assert stepLoads[0, 0].tolist() == [0, 2, 0.03125]
    # A new pose of the first body moves its edge off the seam particle.
    state.bodyPoses[0] = t([1, 0.5, 0.0078125])
    boundary.updatePoses(state)
    _, stage = _prepare(boundary, state, domain, particle)
    assert stage.flags.tolist() == [0, 0, 0]
    assert _evaluate(boundary, stage, len(bodies))[0].tolist() == [2, 1, 0]


def test_graph_discards_stale_stage_and_raises_on_invalid_pose():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    t = _tensor('cuda')
    bodies = [_body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]])]
    initial = _bodies(t, t([[0.25, 0.25], [0.5, 0.25]]), t([0.03125, 0.03125]), bodies, [[0.25, 0.25]])
    initial.bodyVelocities[0, 1] = 0.015625
    initial.counts = torch.zeros(2, device='cuda', dtype=torch.int32)
    boundary = ElementBoundary(initial, device='cuda')
    domain = _domain(t)

    class System(SimpleNamespace):
        def graphKey(self):
            return boundary.graphKey(domain)

    system = System(state=initial, adjacency=None, t=0.0)
    dt = t(0.125)

    def integrate(*, state, f, dt, **kwargs):
        adjacency, stage = _prepare(boundary, state.state, domain, state.adjacency)
        result = copy(state)
        result.state = copy(state.state)
        result.adjacency = adjacency
        result.state.counts, _ = _evaluate(boundary, stage, len(bodies))
        result.t = state.t + dt
        # The integrator's pose update.
        result.state.bodyPoses = state.state.bodyPoses + dt * state.state.bodyVelocities
        return IntegrationResult(state=result, stages=[StageResult(aux=None, update=None)])

    step = GraphedIntegratorStep(integrate, None)
    config, scheme = SimpleNamespace(dt=dt), SimpleNamespace()
    warm = step(system, dt, config, scheme).state
    assert warm.state.counts.tolist() == [1, 0]
    assert warm.state.bodyPoses[0, 1].item() == 0.25 + 1 / 512
    boundary.updatePoses(warm.state)
    replayed = step(warm, dt, config, scheme).state
    assert step.replays == 1 and step.disabled is None
    assert replayed.state.counts.tolist() == [1, 0]
    assert replayed.state.bodyPoses[0, 1].item() == 0.25 + 2 / 512

    replayed.state.bodyPoses = replayed.state.bodyPoses.clone()
    replayed.state.bodyPoses[0, 0] = 0.5
    boundary.updatePoses(replayed.state)
    next_state = step(replayed, dt, config, scheme).state
    assert next_state.state.counts.tolist() == [0, 1]
    assert replayed.state.counts.tolist() == [1, 0]
    assert next_state.state.bodyPoses[0, 1].item() == 0.25 + 3 / 512

    # Recapture the rebuilt buffers. A nonfinite pose has no valid replay
    # and must be diagnosed even though the fluid velocity was never NaN.
    boundary.updatePoses(next_state.state)
    next_state = step(next_state, dt, config, scheme).state
    assert step.disabled is None
    assert next_state.state.counts.tolist() == [0, 1]
    assert next_state.state.bodyPoses[0, 1].item() == 0.25 + 4 / 512
    invalid = next_state.state.bodyPoses.clone()
    invalid[0, 0] = float('nan')
    boundary.updatePoses(SimpleNamespace(rigidBodies=next_state.state.rigidBodies, bodyPoses=invalid,
                                         bodyVelocities=next_state.state.bodyVelocities))
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        step(next_state, dt, config, scheme)
    assert next_state.state.counts.tolist() == [0, 1]
    assert next_state.state.bodyPoses[0, 1].item() == 0.25 + 4 / 512


@pytest.mark.parametrize('invalid', [False, True])
def test_registered_runner_checks_fresh_element_status_before_committing_pose(monkeypatch, invalid):
    from warpSPH.cases.wallBounded.movingObstacle import movingObstacleCase
    from warpSPH.runner import run

    observed = {}

    def initial_conditions(ctx, system):
        movingObstacleCase.initialConditions(ctx, system)
        state = system.state
        observed['initial_theta'] = state.bodyPoses[0, 2].clone()
        observed['expected_theta'] = state.bodyPoses[0, 2] + state.bodyVelocities[0, 2] * ctx.config.dt
        observed['dt'] = float(ctx.config.dt)
        observed['input_positions'] = state.positions.clone()

        # An element body in the case's own roster: the runner builds its
        # element boundary and the scheme prepares it at its search call.
        # The case retains its sampled obstacle and physical wall terms.
        like = state.positions
        tensor = lambda value: torch.as_tensor(value, dtype=like.dtype, device=like.device)
        probe = _body(tensor, 'discs', [[[0, 0]]], radii=[ctx.spec.L * (0.375 if invalid else 0.0625)])
        probe.bodyID = 1
        system.state = replace(state, rigidBodies=(*state.rigidBodies, probe),
                               bodyPoses=torch.cat((state.bodyPoses, state.bodyPoses[:1])),
                               bodyVelocities=torch.cat((state.bodyVelocities, torch.zeros_like(state.bodyVelocities[:1]))))
        observed['input'] = system.state

    def accepted(ctx, state, step):
        observed.setdefault('accepted', []).append(step)
        torch.testing.assert_close(state.state.bodyPoses[0, 2], observed['expected_theta'], rtol=0, atol=0)

    case = replace(movingObstacleCase, initialConditions=initial_conditions, acceptedStep=accepted)
    options = dict(device='cpu', scheme='deltaSPH', precision=str(get_torch_precision()).rsplit('.', 1)[-1],
                   nSteps=1, cudaGraph=False,
                   plot=False, video=False, store=False, show=False, progress=True, quiet=True)
    if invalid:
        with pytest.raises(ValueError, match='Invalid boundary search input'):
            run(case, **options)
        assert 'accepted' not in observed
        torch.testing.assert_close(observed['input'].bodyPoses[0, 2], observed['initial_theta'], rtol=0, atol=0)
        torch.testing.assert_close(observed['input'].positions, observed['input_positions'], rtol=0, atol=0)
    else:
        result = run(case, **options)
        assert observed['accepted'] == [1] and not result.diverged
        assert result.state.t == observed['dt']
