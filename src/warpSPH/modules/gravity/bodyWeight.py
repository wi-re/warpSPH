"""Weight of the dynamic rigid bodies in the gravity channel of a stage load.

A uniform field `g` acts on a body of mass `m` as the force `m g` at its centre
of mass, with no torque. Only dynamic bodies take a weight: a prescribed body's
motion does not use one and it need not carry a mass. Point-source and
potential-field gravity vary over a body, so their force and torque need an
integral over the body, which is not implemented: a dynamic body under them is
rejected.
"""

import torch

from ...configurations.moduleConfigurations.gravity import GravityType
from ...rigidBody.loads import BodyLoadChannel, accumulateBodyLoads
from .directional import directionalAcceleration

__all__ = ['requireBodyWeight', 'addBodyWeights']


def requireBodyWeight(bodies, gravityConfig):
    """Reject a dynamic body under a gravity field without a body weight."""
    if gravityConfig.active is False or gravityConfig.type == GravityType.Directional:
        return
    if any(body.dynamic for body in bodies):
        raise NotImplementedError('Rigid body weight is implemented for uniform directional gravity only, '
                                  f'not {gravityConfig.type.name}')


def addBodyWeights(state, gravityConfig, bodyLoads):
    """Add each dynamic body's weight to `bodyLoads[:, BodyLoadChannel.gravity]`."""
    requireBodyWeight(state.rigidBodies, gravityConfig)
    if gravityConfig.active is False or gravityConfig.type != GravityType.Directional:
        return
    channel = bodyLoads[:, BodyLoadChannel.gravity]
    acceleration = directionalAcceleration(state.velocities, gravityConfig)
    for row, body in enumerate(state.rigidBodies):
        if body.dynamic:
            force = (body.mass * acceleration)[None]
            rows = torch.arange(row, row + 1, device=force.device)
            accumulateBodyLoads(channel, rows, force, torch.zeros_like(force))
