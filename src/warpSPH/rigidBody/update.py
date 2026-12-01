"""Per-stage rigid-body kinematics on the particle state.

A state with rigid bodies carries their descriptions (`rigidBodies`) and
their integrated `(B, 3)` `bodyPoses` `(x, y, theta)` and `bodyVelocities`
`(v_x, v_y, omega)`. The integrator advances them with the particles, from
the rates `bodyRates` returns. A scheme that supports accelerating bodies
sets each stage's `(B, 3)` `bodyAccelerations` (`setBodyAccelerations`);
each stage then places the sampled wall and ghost rows of every sampled body
at the stage pose with the rigid kinematics of its body
(`placeBodyParticles`).
"""

from dataclasses import replace

import torch

from .loads import BodyLoadChannel
from .transformation import getTransformationMatrix

__all__ = ['setBodyAccelerations', 'placeBodyParticles', 'placeRows', 'bodyRates', 'updateBodyPoses',
           'updateBodyVelocities']


def setBodyAccelerations(state, gravityConfig, t):
    """The state with each body's `(B, 3)` acceleration at stage time `t`.

    A dynamic body accelerates under its weight alone, `g` under uniform
    directional gravity (`modules/gravity/bodyWeight.py`); measured fluid
    loads never move it. A prescribed body takes its `prescribedAcceleration`
    at `t`, or none. `t` is a host time, so this reads nothing from the device.
    """
    if getattr(state, 'bodyPoses', None) is None:
        return state
    accelerations = torch.zeros_like(state.bodyPoses)
    for row, body in enumerate(state.rigidBodies):
        if body.dynamic:
            from ..modules.gravity.bodyWeight import requireBodyWeight
            from ..modules.gravity.directional import directionalAcceleration
            requireBodyWeight((body,), gravityConfig)
            if gravityConfig.active:
                accelerations[row, :2] = directionalAcceleration(state.bodyVelocities[:, :2], gravityConfig)
        elif body.prescribedAcceleration is not None:
            accelerations[row] = body.prescribedAcceleration(t, accelerations[row])
    return replace(state, bodyAccelerations=accelerations)


def placeBodyParticles(particleState):
    """Write each sampled body's wall and ghost rows from the state's pose."""
    return placeRows(particleState, getattr(particleState, 'rigidBodies', ()),
                     getattr(particleState, 'bodyPoses', None),
                     getattr(particleState, 'bodyVelocities', None),
                     getattr(particleState, 'bodyAccelerations', None))


def placeRows(particleState, bodies, poses, bodyVelocities, bodyAccelerations=None):
    """Write the wall and ghost rows of the sampled `bodies` at `poses`.

    Each row moves with its body: velocity `v + omega J r` and acceleration
    `a + alpha J r - omega^2 r`, with `r` the sample relative to the centre and
    `J` the counterclockwise quarter turn. Without `bodyAccelerations` the body
    has none.
    """
    sampled = [(row, body) for row, body in enumerate(bodies) if body.discretization is None]
    if not sampled:
        return particleState
    positions = particleState.positions.clone()
    velocities = particleState.velocities.clone()
    offsets = particleState.ghostOffsets.clone()
    hasAcceleration = hasattr(particleState, 'boundaryAccelerations')
    if hasAcceleration:
        existing = particleState.boundaryAccelerations
        accelerations = torch.zeros_like(positions) if existing is None else existing.clone()
    for row, body in sampled:
        pose, velocity = poses[row], bodyVelocities[row]
        T = getTransformationMatrix(pose)
        wall = body.particlePositions @ T[:2, :2].T + T[:2, 2]
        ghost = body.ghostParticlePositions @ T[:2, :2].T + T[:2, 2]
        relative = wall - pose[:2]
        tangent = torch.stack([-relative[:, 1], relative[:, 0]], dim=1)
        wallVelocity = tangent * velocity[2] + velocity[:2]

        positions[body.particleIndices] = wall
        positions[body.ghostParticleIndices] = ghost
        # Ghost rows carry the kinematics of their paired wall sample for mDBC.
        velocities[body.particleIndices] = wallVelocity
        velocities[body.ghostParticleIndices] = wallVelocity
        # The offset is wall minus ghost on a wall row, with the opposite sign
        # on its paired ghost row.
        offsets[body.particleIndices] = wall - ghost
        offsets[body.ghostParticleIndices] = ghost - wall
        if hasAcceleration:
            acceleration = -velocity[2] ** 2 * relative
            if bodyAccelerations is not None:
                acceleration = acceleration + bodyAccelerations[row, :2] + tangent * bodyAccelerations[row, 2]
            accelerations[body.particleIndices] = acceleration
            accelerations[body.ghostParticleIndices] = acceleration
    changes = dict(positions=positions, velocities=velocities, ghostOffsets=offsets)
    if hasAcceleration:
        changes['boundaryAccelerations'] = accelerations
    return replace(particleState, **changes)


def bodyRates(state, bodyLoads=None):
    """The `(dBodyPoses, dBodyVelocities)` of a stage, or `(None, None)`.

    Every body moves with its current velocity. A prescribed body accelerates
    with the stage's `bodyAccelerations` (`setBodyAccelerations`), zero when
    unset. A dynamic body accelerates with the gravity channel of the
    `(B, C, 3)` stage body load `bodyLoads` (rigidBody/loads.py), its weight,
    divided by its mass and inertia. The pressure and viscous channels measure
    the fluid's load and never move a body. A scheme that supplies no load
    cannot advance a dynamic body.
    """
    if getattr(state, 'bodyPoses', None) is None:
        return None, None
    prescribed = getattr(state, 'bodyAccelerations', None)
    accelerations = torch.zeros_like(state.bodyVelocities) if prescribed is None else prescribed.clone()
    for row, body in enumerate(state.rigidBodies):
        if body.dynamic:
            if bodyLoads is None:
                raise NotImplementedError('Dynamic rigid bodies require per-stage loads')
            generalizedMass = torch.stack((body.mass, body.mass, body.inertia))
            accelerations[row] = bodyLoads[row, BodyLoadChannel.gravity] / generalizedMass
    return state.bodyVelocities, accelerations


def updateBodyPoses(system, update, spec):
    """The integrator's position update, applied to the body poses."""
    from warpSPHIntegrators.state import get_reference_state
    from warpSPHIntegrators.state.fields import update_position

    if getattr(get_reference_state(system), 'bodyPoses', None) is not None:
        update_position(system, update, spec, 'body_pose', 'body_pose_derivative',
                        'body_velocity', 'body_velocity_derivative')


def updateBodyVelocities(system, update, spec):
    """The integrator's velocity update, applied to the body velocities."""
    from warpSPHIntegrators.state import get_reference_state
    from warpSPHIntegrators.state.fields import update_component

    if getattr(get_reference_state(system), 'bodyVelocities', None) is not None:
        update_component(system, update, spec, 'body_velocity', 'body_velocity_derivative')
