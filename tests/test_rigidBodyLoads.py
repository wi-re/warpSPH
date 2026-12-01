"""The per-stage body load: its rates for dynamic bodies and its admission.

The registered-case trajectory under gravity and the measured pressure load
are qualified against Maple in the boundary library (`tests/test_body_loads.py`).
Here the rates are checked on given loads with hand-computed results: the
measured channels never move a body.
"""

from dataclasses import MISSING, fields, replace
from types import SimpleNamespace

import pytest
import torch

from warpSPH.configurations.moduleConfigurations.gravity import buildDefaultGravityConfiguration
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.modules.gravity import computeGravity
from warpSPH.rigidBody import BodyLoadChannel, bodyRates, newStageBodyLoads
from warpSPHCore.wp_type_config import get_torch_precision


def _body(tensor, mass, inertia, *, dynamic):
    required = {field.name: None for field in fields(RigidBody)
                if field.default is MISSING and field.default_factory is MISSING}
    if mass is not None:
        required.update(mass=tensor(mass), inertia=tensor(inertia))
    return RigidBody(**required, dynamic=dynamic)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_gravity_adds_the_weight_of_dynamic_bodies_only(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    tensor = lambda value: torch.tensor(value, device=device, dtype=get_torch_precision())
    # A prescribed body needs no mass; its motion uses no load.
    bodies = (_body(tensor, None, None, dynamic=False), _body(tensor, 2, 4, dynamic=True))
    state = SimpleNamespace(rigidBodies=bodies, bodyPoses=tensor([[0, 0, 0]] * 2),
                            velocities=tensor([[0, 0]] * 3))
    gravity = buildDefaultGravityConfiguration()
    gravity.active, gravity.magnitude, gravity.direction = True, 8.0, [0.5, -1.0]
    scheme = SimpleNamespace(gravityConfig=gravity)
    loads = newStageBodyLoads(state)
    acceleration = computeGravity(state, None, scheme, None, bodyLoads=loads)
    torch.testing.assert_close(acceleration, tensor([[4, -8]] * 3), atol=0, rtol=0)
    expected = tensor([[[0, 0, 0]] * 3] * 2)
    expected[1, BodyLoadChannel.gravity] = tensor([8, -16, 0])
    torch.testing.assert_close(loads, expected, atol=0, rtol=0)
    gravity.active = False
    loads = newStageBodyLoads(state)
    computeGravity(state, None, scheme, None, bodyLoads=loads)
    assert not loads.any()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_dynamic_rates_use_only_the_weight_over_mass_and_inertia(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    tensor = lambda value: torch.tensor(value, device=device, dtype=get_torch_precision())
    bodies = (_body(tensor, 2, 4, dynamic=True), _body(tensor, 1, 1, dynamic=False),
              _body(tensor, 8, 0.5, dynamic=True))
    velocities = tensor([[1, 0, 2], [0, 3, 0], [0, 0, 1]])
    state = SimpleNamespace(rigidBodies=bodies, bodyPoses=tensor([[0, 0, 0]] * 3), bodyVelocities=velocities)
    loads = newStageBodyLoads(state)
    assert loads.shape == (3, 3, 3) and not loads.any() and loads.dtype == velocities.dtype
    loads[:, BodyLoadChannel.pressure] = tensor([[1, 2, 3], [5, 5, 5], [8, 0, 0]])
    loads[:, BodyLoadChannel.viscous] = tensor([[1, 0, 1], [5, 5, 5], [0, 4, 1]])
    loads[:, BodyLoadChannel.gravity] = tensor([[0, -8, 0], [0, -1, 0], [0, -20, 0]])

    poses, accelerations = bodyRates(state, loads)
    torch.testing.assert_close(poses, velocities, atol=0, rtol=0)
    torch.testing.assert_close(accelerations, tensor([[0, -4, 0], [0, 0, 0], [0, -2.5, 0]]), atol=0, rtol=0)
    # A second evaluation owns a new, zeroed load.
    assert not newStageBodyLoads(state).any() and loads.any()
    with pytest.raises(NotImplementedError, match='per-stage loads'):
        bodyRates(state)
    prescribed = replace(state.rigidBodies[1])
    only = SimpleNamespace(rigidBodies=(prescribed,), bodyPoses=state.bodyPoses[1:2],
                           bodyVelocities=velocities[1:2])
    assert not bodyRates(only)[1].any()
    empty = SimpleNamespace(rigidBodies=(), bodyPoses=None, bodyVelocities=None)
    assert newStageBodyLoads(empty) is None and bodyRates(empty) == (None, None)


@pytest.mark.parametrize(('scheme', 'params', 'message'), [
    ('artificialCompressible', dict(gravity=True), 'supplies no per-stage loads'),
    ('deltaSPH', dict(gravity=True, gravityType='PointSource'), 'uniform directional gravity'),
    ('deltaSPH', dict(gravity=True, gravityType='PotentialField'), 'uniform directional gravity'),
])
def test_runner_rejects_dynamic_bodies_without_a_load_before_any_step(scheme, params, message):
    from warpSPH.cases.wallBounded.movingObstacle import movingObstacleCase
    from warpSPH.runner import run

    accepted = []

    def initialConditions(ctx, system):
        movingObstacleCase.initialConditions(ctx, system)
        state = system.state
        system.state = replace(state, rigidBodies=(replace(state.rigidBodies[0], dynamic=True),))

    case = replace(movingObstacleCase, initialConditions=initialConditions,
                   acceptedStep=lambda ctx, state, step: accepted.append(step))
    with pytest.raises(NotImplementedError, match=message):
        run(case, device='cpu', scheme=scheme, precision=str(get_torch_precision()).rsplit('.', 1)[-1],
            nSteps=1, nx=32, cudaGraph=False, plot=False, video=False, store=False, show=False,
            progress=True, quiet=True, params=params)
    assert not accepted
