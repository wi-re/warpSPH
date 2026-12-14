"""Viscous reference velocities for sampled walls without stored ghost rows."""

import torch
from warpSPHCore import (ParticleState, OperationProperties, OperationDirection,
    SupportScheme, WarpOperation, buildVerletList, warpOperation)
from ...configurations.compute import neighborSearchOptions
from ...configurations.region import BCType, RegionType
from ...systems.identity import particleBodyIDs
from ..boundaryConditions.mirrorVelocity import mirrorVelocity
from .velocity import usesDualMdbc2


def computeViscosityBoundaryVelocities(state, config, schemeConfig, *,
                                       adjacency=None, boundaryVelocitiesPrepared=True, wallKinds=None, time=None):
    """Sample reflected fluid points and return a separate reference-velocity field.

    A caller with mDBC ghost rows must either have prepared their boundary
    velocities or request a fresh, separate viscosity reference field here.
    With `wallKinds`, rebuild just those modes from the supplied stage state.
    Without ghost rows, construct the same mirrored
    sampling geometry from the contour or the stored boundary-to-ghost offset.
    Stored particle velocities continue to describe the rigid body's motion.
    """
    from ._util import stateHasBoundaryParticles
    from ...utils.syncFree import cachedKindIndex
    if not stateHasBoundaryParticles(state,config):
        return state.velocities
    from .velocity import dualMdbc2Tangent
    dualMdbc2 = usesDualMdbc2(schemeConfig)
    if cachedKindIndex(state.kinds,2,config).numel():
        if dualMdbc2 and boundaryVelocitiesPrepared:
            slipKinds = {region.kind for region in config.regions if region.type == RegionType.Boundary
                         and region.kind in (BCType.noSlip, BCType.freeSlip)}
            if slipKinds:
                wallKinds = slipKinds.union(wallKinds or ())
        if boundaryVelocitiesPrepared and wallKinds is None:
            return state.velocities
        from .velocity import computeBoundaryVelocities
        reference = computeBoundaryVelocities(state, config, schemeConfig, adjacency, wallKinds=wallKinds, viscosity=True)
        return _prescribeViscousWallVelocity(state, reference, config, schemeConfig, wallKinds, time)
    bodies = getattr(state, 'rigidBodies', ())
    if not bodies:
        return state.velocities
    bodyIDs = particleBodyIDs(state)
    reference = state.velocities.clone()
    for body in bodies:
        if body.kind not in (BCType.freeSlip, BCType.noSlip):
            continue
        indices = torch.nonzero((state.kinds == 1) & (bodyIDs == body.bodyID)).flatten()
        if len(indices) == 0:
            continue
        positions = state.positions[indices]
        offsets = state.ghostOffsets[indices]
        length = offsets.norm(dim=-1, keepdim=True)
        if not dualMdbc2 and bool((length == 0).any()):
            raise ValueError('Viscous mirror sampling requires boundary-to-ghost offsets')
        points = positions - offsets
        query = ParticleState(positions=points.contiguous(), supports=state.supports[indices],
            masses=state.masses[indices], densities=state.densities[indices],
            kinds=torch.zeros_like(state.kinds[indices]))
        adjacency = buildVerletList(query, config.domain, supportMode=SupportScheme.Gather,
            referenceParticles=state, **neighborSearchOptions(config))
        properties = OperationProperties(kernel=config.kernel, operation=WarpOperation.Interpolate,
            supportMode=SupportScheme.Gather, operationMode=OperationDirection.FluidToFluid)
        velocity = warpOperation(query, properties, domain=config.domain, adjacency=adjacency,
            referenceParticles=state, queryValues=torch.zeros_like(points), referenceValues=state.velocities)
        weight = warpOperation(query, properties, domain=config.domain, adjacency=adjacency,
            referenceParticles=state, queryValues=torch.zeros_like(query.masses),
            referenceValues=torch.ones_like(state.masses))
        wallVelocity = state.velocities[indices]
        if dualMdbc2:
            reference[indices] = dualMdbc2Tangent(query, config, adjacency, OperationDirection.FluidToFluid,
                                                     velocity, weight, wallVelocity, offsets, body.kind, reference=state)
            continue
        normal = offsets / length
        supported = weight > 0
        velocity = velocity / torch.where(supported, weight, 1)[:, None]
        velocity = torch.where(supported[:, None], velocity, wallVelocity)
        reference[indices] = (mirrorVelocity(velocity, wallVelocity, normal)
            if body.kind == BCType.freeSlip else 2 * wallVelocity - velocity)
    return _prescribeViscousWallVelocity(state, reference, config, schemeConfig, wallKinds, time)


def _prescribeViscousWallVelocity(state, reference, config, schemeConfig, wallKinds, time):
    # The named scheme has already applied prescribed motion to the material
    # velocity. Prescribing it again here would overwrite the viscous extension.
    if not usesDualMdbc2(schemeConfig) and wallKinds is not None and reference is not state.velocities and any(
            'velocities' in (bc.dirichletFunctions or {}) for bc in schemeConfig.boundaryConditions):
        from copy import copy
        from ..boundaryConditions.bcs import enforceDirichlet
        from .velocity import noSlipWallRows

        view = copy(state)
        view.velocities = reference
        enforceDirichlet(view, time, config.dt, config, schemeConfig,
                         fields=('velocities',), rows=noSlipWallRows(state, config))
    return reference
