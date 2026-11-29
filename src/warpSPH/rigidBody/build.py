"""Assembles a `RigidBody` snapshot from a particle state's fluid/ghost
particles for one rigid-body ID: center of mass, moment of inertia
about it, and per-particle positions/boundary distances/normals stored
relative to that center of mass. Called once per rigid body during
initialization (`initializers/weaklyCompressible.py`) to seed each body before
its pose is integrated; `angularVelocity`/`linearVelocity` always start at
zero here regardless of any velocity the particles were sampled with -- a case
sets the prescribed rate afterward (e.g. `cases/wallBounded/movingObstacle.py`).
"""

import torch
from ..configurations.weaklyCompressible import RegionType, ParticleRegion, RigidBody
from ..systems.identity import particleBodyIDs

__all__ = ['buildRigidBody']


def buildRigidBody(particleState, regions, bodyId):
    bodyIDs = particleBodyIDs(particleState)
    particleIndices = torch.logical_and(particleState.kinds == 1, bodyIDs == bodyId)

    boundaryRegions = [region for region in regions if region.type == RegionType.Boundary]
    currentRegion = boundaryRegions[bodyId] if len(boundaryRegions) > bodyId else None

    # print(torch.sum(particleIndices), torch.sum(ghostIndices))
    if(torch.sum(particleIndices) == 0):
        print('No particles in body', bodyId)
        return None

    masses = particleState.masses[particleIndices]
    positions = particleState.positions[particleIndices]
    device = particleState.positions.device
    dtype = particleState.positions.dtype

    # Use the boundary relation so the local wall and ghost arrays stay paired
    # even if the global particle order is interleaved or changed.
    ghostIndices = particleState.ghostIndices[particleIndices]
    wallRows = torch.where(particleIndices)[0]
    if (bool(((ghostIndices < 0) | (ghostIndices >= len(bodyIDs))).any())
            or not torch.equal(particleState.ghostIndices[ghostIndices], wallRows)
            or bool((particleState.kinds[ghostIndices] != 2).any())
            or bool((bodyIDs[ghostIndices] != bodyId).any())):
        raise ValueError('Sampled rigid body requires one paired ghost per wall particle')
    ghostPositions = particleState.positions[ghostIndices]

    mass = torch.sum(masses)
    centerOfMass = torch.sum(masses.view(-1,1) * positions, dim = 0) / mass
    angularVelocity = torch.tensor(0.0, device = device, dtype = dtype)
    linearVelocity = torch.tensor([0.0, 0.0], device = device, dtype = dtype)
    inertia = torch.sum(masses * torch.linalg.norm(positions - centerOfMass, dim = 1)**2)
    orientation = torch.tensor(0.0, device = device, dtype = dtype)

    return RigidBody(
        centerOfMass=centerOfMass,
        orientation=orientation,
        angularVelocity=angularVelocity,
        linearVelocity=linearVelocity,
        mass=mass,
        inertia=inertia,

        particlePositions=positions - centerOfMass,
        ghostParticlePositions=ghostPositions - centerOfMass,
        particleVelocities=particleState.velocities[particleIndices],


        particleMasses = masses,
        particleUIDs = particleState.UIDs[particleIndices],
        ghostParticleUIDs = particleState.UIDs[ghostIndices],
        particleIndices = particleIndices,
        ghostParticleIndices=ghostIndices,

        particleBoundaryDistances=torch.linalg.norm(particleState.ghostOffsets[particleIndices], dim = -1),
        ghostParticleBoundaryDistances=torch.linalg.norm(particleState.ghostOffsets[ghostIndices], dim = -1),
        particleBoundaryNormals=particleState.ghostOffsets[particleIndices],
        ghostParticleBoundaryNormals=particleState.ghostOffsets[ghostIndices],

        bodyID=bodyId,
        sdf = currentRegion.sdf,
        kind= currentRegion.kind
    )
