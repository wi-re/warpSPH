"""Assembles a `RigidBody` description from a particle state's wall and ghost
particles for one rigid-body ID: mass, moment of inertia about the centre of
mass, and per-particle positions, boundary distances and normals relative to
that centre. `attachRigidBodies` puts every sampled body on the state with its
pose at the centre of mass, zero orientation, zero velocity and zero
acceleration; a case sets the prescribed velocity in the state, or a
prescribed acceleration on the body, afterwards (e.g.
`cases/wallBounded/movingObstacle.py`, `cases/wallBounded/drivenSquare.py`).
"""

from dataclasses import replace

import torch
from ..configurations.region import RegionType
from ..configurations.rigidBody import RigidBody, SampledWallRows
from ..systems.identity import particleBodyIDs

__all__ = ['buildRigidBody', 'buildRigidBodies', 'sampledWallRows', 'withRoster', 'attachRigidBodies']


def buildRigidBody(particleState, regions, bodyId):
    bodyIDs = particleBodyIDs(particleState)
    members = torch.logical_and(particleState.kinds == 1, bodyIDs == bodyId)

    boundaryRegions = [region for region in regions if region.type == RegionType.Boundary]
    currentRegion = boundaryRegions[bodyId] if len(boundaryRegions) > bodyId else None

    # The body's wall rows, in row order: one setup read sizes them, and every
    # per-row field below is gathered with them.
    wallRows = torch.where(members)[0]
    if wallRows.numel() == 0:
        print('No particles in body', bodyId)
        return None, None

    masses = particleState.masses[wallRows]
    positions = particleState.positions[wallRows]

    # Use the boundary relation so the local wall and ghost arrays stay paired
    # even if the global particle order is interleaved or changed.
    ghostIndices = particleState.ghostIndices[wallRows]
    if (bool(((ghostIndices < 0) | (ghostIndices >= len(bodyIDs))).any())
            or not torch.equal(particleState.ghostIndices[ghostIndices], wallRows)
            or bool((particleState.kinds[ghostIndices] != 2).any())
            or bool((bodyIDs[ghostIndices] != bodyId).any())):
        raise ValueError('Sampled rigid body requires one paired ghost per wall particle')
    ghostPositions = particleState.positions[ghostIndices]

    mass = torch.sum(masses)
    centerOfMass = torch.sum(masses.view(-1,1) * positions, dim = 0) / mass
    inertia = torch.sum(masses * torch.linalg.norm(positions - centerOfMass, dim = 1)**2)

    return centerOfMass, RigidBody(
        mass=mass,
        inertia=inertia,

        particlePositions=positions - centerOfMass,
        ghostParticlePositions=ghostPositions - centerOfMass,
        particleVelocities=particleState.velocities[wallRows],


        particleMasses = masses,
        particleUIDs = particleState.UIDs[wallRows],
        ghostParticleUIDs = particleState.UIDs[ghostIndices],
        # Body-local scatter rows, as `evaluation/boundaryLayout.py` lays them out.
        particleIndices = wallRows,
        ghostParticleIndices=ghostIndices,

        particleBoundaryDistances=torch.linalg.norm(particleState.ghostOffsets[wallRows], dim = -1),
        ghostParticleBoundaryDistances=torch.linalg.norm(particleState.ghostOffsets[ghostIndices], dim = -1),
        particleBoundaryNormals=particleState.ghostOffsets[wallRows],
        ghostParticleBoundaryNormals=particleState.ghostOffsets[ghostIndices],

        bodyID=bodyId,
        sdf = currentRegion.sdf,
        kind= currentRegion.kind
    )


def buildRigidBodies(particleState, regions):
    """Descriptions, `(B, 3)` poses and zero velocities of every sampled body.

    Each pose is the body's centre of mass at zero orientation.
    """
    # Body IDs are boundary-region indices, assigned on the host at sampling.
    boundaryRegions = [region for region in regions if region.type == RegionType.Boundary]
    bodies, centres = [], []
    for bodyId in range(len(boundaryRegions)):
        centre, body = buildRigidBody(particleState, regions, bodyId)
        if body is not None:
            bodies.append(body)
            centres.append(centre)
    if not bodies:
        return (), None, None
    poses = torch.stack([torch.cat((centre, centre.new_zeros(1))) for centre in centres])
    return tuple(bodies), poses, torch.zeros_like(poses)


def sampledWallRows(bodies, device):
    """The `SampledWallRows` of a roster, built once when the roster is set."""
    sampled = [(row, body) for row, body in enumerate(bodies) if body.discretization is None]
    long = dict(dtype=torch.int64, device=device)
    if sampled:
        rows = torch.cat([body.particleIndices.to(torch.int64) for _, body in sampled])
        ghosts = torch.cat([body.ghostParticleIndices.to(torch.int64) for _, body in sampled])
        owners = torch.cat([torch.full((body.particleIndices.shape[0],), row, **long) for row, body in sampled])
        rest = torch.cat([body.particlePositions for _, body in sampled])
    else:
        rows = ghosts = owners = torch.zeros(0, **long)
        rest = torch.zeros((0, 2), device=device)
    lengths = torch.tensor([body.particleIndices.shape[0] if body.discretization is None else 0
                            for body in bodies], **long)
    return SampledWallRows(rows=rows, ghosts=ghosts, placed=torch.cat((rows, ghosts)), owners=owners,
                           lengths=lengths, rest=rest,
                           bodies=torch.tensor([row for row, _ in sampled], **long))


def withRoster(particleState, bodies, **kinematics):
    """The state with roster `bodies`, its row ownership, and any given
    `bodyPoses`, `bodyVelocities` or `bodyAccelerations`."""
    bodies = tuple(bodies)
    rows = sampledWallRows(bodies, particleState.positions.device) if bodies else None
    return replace(particleState, rigidBodies=bodies, sampledWallRows=rows, **kinematics)


def attachRigidBodies(particleState, regions):
    """The state with every sampled body of `regions` in its roster.

    Its wall and ghost rows are placed at the starting pose.
    """
    from .update import placeBodyParticles

    bodies, poses, velocities = buildRigidBodies(particleState, regions)
    accelerations = None if poses is None else torch.zeros_like(poses)
    return placeBodyParticles(withRoster(particleState, bodies, bodyPoses=poses, bodyVelocities=velocities,
                                         bodyAccelerations=accelerations))
