"""Write planar body kinematics to the owned wall and ghost particle rows."""

from dataclasses import replace

import torch

from ..configurations.rigidBody import RigidBody
from .transformation import getTransformationMatrix

__all__ = ['updateBodyParticlesWCSPH']


def updateBodyParticlesWCSPH(particleState, rigidBody: RigidBody, *,
                            linearAcceleration=None, angularAcceleration=None):
    rigidBody.requireSampledParticles()
    T = getTransformationMatrix(rigidBody)

    bodyPoints = rigidBody.particlePositions
    ghostPoints = rigidBody.ghostParticlePositions
    particlePositions = torch.einsum('uv,nv->nu', T,
        torch.hstack([bodyPoints, torch.ones_like(bodyPoints[:, :1])]))[:, :2]
    ghostPositions = torch.einsum('uv,nv->nu', T,
        torch.hstack([ghostPoints, torch.ones_like(ghostPoints[:, :1])]))[:, :2]

    offsets = particlePositions - ghostPositions
    relativePositions = particlePositions - rigidBody.centerOfMass
    tangent = torch.stack([-relativePositions[:, 1], relativePositions[:, 0]], dim=1)
    particleVelocities = tangent * rigidBody.angularVelocity + rigidBody.linearVelocity

    updatedPositions = particleState.positions.clone()
    updatedPositions[rigidBody.particleIndices] = particlePositions
    updatedPositions[rigidBody.ghostParticleIndices] = ghostPositions

    # Ghost rows carry the kinematics of their paired wall sample for mDBC.
    updatedVelocities = particleState.velocities.clone()
    updatedVelocities[rigidBody.particleIndices] = particleVelocities
    updatedVelocities[rigidBody.ghostParticleIndices] = particleVelocities

    # The offset is wall minus ghost on a wall row, with the opposite sign
    # on its paired ghost row.
    updatedOffsets = particleState.ghostOffsets.clone()
    updatedOffsets[rigidBody.particleIndices] = offsets
    updatedOffsets[rigidBody.ghostParticleIndices] = -offsets
    changes = dict(positions=updatedPositions, velocities=updatedVelocities, ghostOffsets=updatedOffsets)

    if hasattr(particleState, 'boundaryAccelerations'):
        acceleration = -rigidBody.angularVelocity ** 2 * relativePositions
        if linearAcceleration is not None:
            acceleration = acceleration + linearAcceleration
        if angularAcceleration is not None:
            acceleration = acceleration + angularAcceleration * tangent
        existing = particleState.boundaryAccelerations
        updated = torch.zeros_like(particleState.positions) if existing is None else existing.clone()
        updated[rigidBody.particleIndices] = acceleration
        updated[rigidBody.ghostParticleIndices] = acceleration
        changes['boundaryAccelerations'] = updated

    return replace(particleState, **changes)
