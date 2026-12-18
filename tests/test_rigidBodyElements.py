"""Consumer tests for geometry, replay and ownership of accepted loads."""

from copy import copy
from dataclasses import MISSING, fields, replace
from types import SimpleNamespace

import pytest
import torch
import warp as wp

fb = pytest.importorskip('warpSPHBoundaries.fluxbridge')

from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.rigidBody.elements import boundaryGraphKey, buildBoundaryAdjacency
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


def _search(state, domain, prior=None):
    return buildBoundaryAdjacency(state, domain, prior, verletScale=2.0)


def _evaluate(boundary, state, domain):
    counts = torch.zeros(state.positions.shape[0], dtype=torch.int32, device=state.positions.device)
    levers = state.positions.new_zeros((len(state.rigidBodies), 2))
    boundary.evaluate(dict.fromkeys(boundary.lists, _geometry), state.positions, state.supports, domain,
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
    boundary = _search(state, domain)
    assert boundary.status.tolist() == [0, 0, 0]
    assert boundary.bodies == state.rigidBodies and set(boundary.lists) == {'polygons', 'discs', 'triangles'}
    counts, levers = _evaluate(boundary, state, domain)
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
    boundary = _search(state, domain, boundary)
    assert boundary.status.tolist() == [0, 0, 0]
    assert _evaluate(boundary, state, domain)[0].tolist() == [2, 1, 0]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_eager_search_reuses_covered_lists_and_rebuilds_stale_ones(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    t = _tensor(device)
    bodies = [_body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]]),
              _body(t, 'discs', [[[0, 0]]], radii=[0.015625])]
    state = _bodies(t, t([[0.25, 0.25], [0.75, 0.25]]), t([0.03125, 0.03125]),
                    bodies, [[0.25, 0.25], [0.75, 0.75]])
    domain = _domain(t)
    first = _search(state, domain)
    assert _evaluate(first, state, domain)[0].tolist() == [1, 0]
    # The edge moves a quarter of the build margin (one support): both lists stay.
    state.bodyPoses[0, 1] += 0.0078125
    kept = _search(state, domain, first)
    assert all(kept.lists[kind] is first.lists[kind] for kind in ('polygons', 'discs'))
    assert _evaluate(kept, state, domain)[0].tolist() == [1, 0]
    # The disc jumps from out of reach to the second particle. Only a rebuilt
    # disc list holds it; the edge list is still covered.
    state.bodyPoses[1, 1] = 0.25
    moved = _search(state, domain, kept)
    assert moved.lists['polygons'] is kept.lists['polygons']
    assert _evaluate(moved, state, domain)[0].tolist() == [1, 1]
    # The first particle leaves the edge for the disc, beyond the margin.
    state.positions[0] = t([0.75, 0.28125])
    followed = _search(state, domain, moved)
    assert _evaluate(followed, state, domain)[0].tolist() == [1, 1]
    assert followed.status.tolist() == [0, 0]
    # The search rejects invalid input itself, without a runner or particle search.
    state.bodyPoses[0, 0] = float('nan')
    with pytest.raises(ValueError, match='Invalid boundary search input'):
        _search(state, domain, followed)


def test_graph_discards_stale_stage_and_raises_on_invalid_pose():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    t = _tensor('cuda')
    bodies = [_body(t, 'polygons', [[[-0.0625, 0], [0.0625, 0]]])]
    initial = _bodies(t, t([[0.25, 0.25], [0.5, 0.25]]), t([0.03125, 0.03125]), bodies, [[0.25, 0.25]])
    initial.bodyVelocities[0, 1] = 0.015625
    initial.counts = torch.zeros(2, device='cuda', dtype=torch.int32)
    domain = _domain(t)

    class System(SimpleNamespace):
        def graphKey(self):
            boundary = self.boundaryAdjacency
            return None if boundary is None else boundaryGraphKey(boundary, domain)

    system = System(state=initial, adjacency=None, boundaryAdjacency=None, t=0.0)
    dt = t(0.125)

    def integrate(*, state, f, dt, **kwargs):
        # A scheme's search region: Core's particle search and, beside it, the boundary search.
        adjacency = buildVerletList(state.state, domain, verletScale=2.0, supportMode=SupportScheme.Gather,
                                    priorNeighborhood=state.adjacency, storeI=False)
        boundary = _search(state.state, domain, state.boundaryAdjacency)
        result = copy(state)
        result.state = copy(state.state)
        result.adjacency, result.boundaryAdjacency = adjacency, boundary
        result.state.counts, _ = _evaluate(boundary, state.state, domain)
        result.t = state.t + dt
        # The integrator's pose update.
        result.state.bodyPoses = state.state.bodyPoses + dt * state.state.bodyVelocities
        return IntegrationResult(state=result, stages=[StageResult(aux=None, update=None)])

    step = GraphedIntegratorStep(integrate, None)
    config, scheme = SimpleNamespace(dt=dt), SimpleNamespace()
    warm = step(system, dt, config, scheme).state
    assert warm.state.counts.tolist() == [1, 0]
    assert warm.state.bodyPoses[0, 1].item() == 0.25 + 1 / 512
    replayed = step(warm, dt, config, scheme).state
    assert step.replays == 1 and step.disabled is None
    assert replayed.state.counts.tolist() == [1, 0]
    assert replayed.state.bodyPoses[0, 1].item() == 0.25 + 2 / 512

    replayed.state.bodyPoses = replayed.state.bodyPoses.clone()
    replayed.state.bodyPoses[0, 0] = 0.5
    next_state = step(replayed, dt, config, scheme).state
    assert next_state.state.counts.tolist() == [0, 1]
    assert replayed.state.counts.tolist() == [1, 0]
    assert next_state.state.bodyPoses[0, 1].item() == 0.25 + 3 / 512

    # Recapture the rebuilt buffers. A nonfinite pose has no valid replay
    # and must be diagnosed even though the fluid velocity was never NaN.
    next_state = step(next_state, dt, config, scheme).state
    assert step.disabled is None
    assert next_state.state.counts.tolist() == [0, 1]
    assert next_state.state.bodyPoses[0, 1].item() == 0.25 + 4 / 512
    next_state.state.bodyPoses = next_state.state.bodyPoses.clone()
    next_state.state.bodyPoses[0, 0] = float('nan')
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
        from warpSPH.rigidBody import withRoster
        poses = torch.cat((state.bodyPoses, state.bodyPoses[:1]))
        system.state = withRoster(state, (*state.rigidBodies, probe), bodyPoses=poses,
                                  bodyVelocities=torch.cat((state.bodyVelocities, torch.zeros_like(state.bodyVelocities[:1]))),
                                  bodyAccelerations=torch.zeros_like(poses))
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


def test_dfsph_runner_rejects_an_element_wall_during_setup():
    from warpSPH.cases.periodic.tgv import tgvCase
    from warpSPH.rigidBody import withRoster
    from warpSPH.runner import run

    def configure(ctx):
        tgvCase.configureScheme(ctx)
        ctx.schemeConfig.dfsph.pressureBoundary = 'band2018'

    def initialize(ctx, system):
        tgvCase.initialConditions(ctx, system)
        tensor = system.state.positions.new_tensor
        body = _body(tensor, 'discs', [[[0, 0]]], radii=[ctx.spec.L/16])
        poses = tensor([[ctx.spec.L/2, ctx.spec.L/2, 0]])
        system.state = withRoster(system.state, (body,), bodyPoses=poses,
            bodyVelocities=torch.zeros_like(poses), bodyAccelerations=torch.zeros_like(poses))

    case = replace(tgvCase, configureScheme=configure, initialConditions=initialize)
    with pytest.raises(NotImplementedError, match='Non-particle body discretizations are not wired into dfsph'):
        run(case, scheme='dfsph', device='cpu', nx=8, nSteps=1,
            precision=str(get_torch_precision()).rsplit('.', 1)[-1],
            params={**case.params, 'relaxSteps': 0}, plot=False, video=False, progress=True)


@pytest.mark.parametrize('invalid', [False, True])
def test_registered_runner_replays_and_checks_element_body_attempts(invalid):
    from warpSPH.cases import importCase
    from warpSPH.rigidBody import withRoster
    from warpSPH.runner import run

    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    case = importCase('drivenSquare')
    snapshots = {}

    def run_case(use_graph):
        accepted = []
        snapshots[use_graph] = accepted

        def setup(ctx, system):
            case.initialConditions(ctx, system)
            state = system.state
            tensor = state.positions.new_tensor
            body = _body(tensor, 'polygons', [[[-0.125, 0], [0.125, 0]]])
            body.bodyID = len(state.rigidBodies)
            system.state = withRoster(
                state, (*state.rigidBodies, body),
                bodyPoses=torch.cat((state.bodyPoses, tensor([[-0.5, 0.3, 0]]))),
                bodyVelocities=torch.cat((state.bodyVelocities, tensor([[0, 0.04, 0]]))),
                bodyAccelerations=torch.cat((state.bodyAccelerations, tensor([[0, 0, 0]]))),
            )

        def observe(ctx, system, step):
            boundary = system.boundaryAdjacency
            csr = boundary.lists['polygons'].csr
            graph = ctx.scratch.get('stepGraph')
            accepted.append(dict(
                system=system, particle=system.adjacency.paddedJ.data_ptr(),
                element=boundary.lists['polygons'],
                counts=csr.numNeighbors.clone(), columns=csr.paddedJ.clone(),
                status=boundary.status.clone(), time=system.t.clone(),
                fields={name: getattr(system.state, name).clone() for name in
                        ('positions', 'velocities', 'densities', 'bodyPoses')},
                graph=graph, captures=0 if graph is None else graph.captures,
                replays=0 if graph is None else graph.replays,
            ))
            if step == 3:
                if invalid:
                    velocity = system.state.bodyVelocities.clone()
                    velocity[-1, 1] = float('nan')
                    system.state = replace(system.state, bodyVelocities=velocity)
                else:
                    pose = system.state.bodyPoses.clone()
                    pose[-1, 1] += 0.15
                    system.state = replace(system.state, bodyPoses=pose)

        return run(replace(case, initialConditions=setup, acceptedStep=observe),
                   device='cuda', precision=str(get_torch_precision()).rsplit('.', 1)[-1],
                   nSteps=6, cudaGraph=use_graph, pipelineOutputs=False, plot=False,
                   video=False, store=False, show=False, progress=True, quiet=True)

    if invalid:
        with pytest.raises(ValueError, match='Invalid boundary search input'):
            run_case(True)
        accepted = snapshots[True]
        assert len(accepted) == 3
        last = accepted[-1]
        assert last['replays'] > 0 and last['graph'].replays > last['replays']
        for name, value in last['fields'].items():
            assert torch.equal(getattr(last['system'].state, name), value), name
        assert torch.equal(last['system'].t, last['time'])
        assert torch.equal(last['system'].boundaryAdjacency.status, last['status'])
        return

    eager, replay = run_case(False), run_case(True)
    assert not eager.diverged and not replay.diverged
    assert len(snapshots[False]) == len(snapshots[True]) == 6
    for left, right in zip(snapshots[False], snapshots[True]):
        for name in ('counts', 'columns', 'status', 'time'):
            assert torch.equal(left[name], right[name]), name
        for name, value in left['fields'].items():
            assert torch.equal(value, right['fields'][name]), name

    before, rebuilt, recaptured = snapshots[True][2:5]
    assert before['replays'] > 0 and recaptured['graph'].disabled is None
    assert before['particle'] == rebuilt['particle'] == recaptured['particle']
    assert before['element'] is not rebuilt['element']
    assert rebuilt['element'] is recaptured['element']
    assert not torch.equal(before['counts'], rebuilt['counts'])
    assert recaptured['captures'] > rebuilt['captures']
    assert recaptured['replays'] > rebuilt['replays']
