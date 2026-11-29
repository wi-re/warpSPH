"""Native IISPH right-hand side: density, forces and one pressure solve."""

import torch
from warpSPHCore import SupportScheme, buildVerletList
from warpSPHCore.profiling import record_function
from ...configurations import SimulationConfig, IncompressibleSPHConfig
from ...configurations.compute import neighborSearchOptions
from ...systems.incompressible import IISPHSystem
from ...modules.analyticBoundary._plate_load import bookProjectedPlateLoad
from ...modules.analyticBoundary.wallTerms import updateWall
from ...modules.boundaryConditions import enforceDirichlet, computeForcing, enforceUpdates
from ...modules.density import computeDensities
from ...modules.gravity import computeGravity, computeBodyForce
from ...modules.deltaSPH import computeVelocityDiffusion
from ...modules.incompressible.stages import projectedBodyViscosity
from ...modules.iisph import (computeIISPHContactPoints,
                             solveIISPH, assembleIISPHUpdate, maskIISPHUpdate)
from ...rigidBody.stages import coupledBodyAcceleration, recordCoupledBodyStage

__all__ = ['iisph_step']


def iisph_step(
    system: IISPHSystem,
    dt: float,
    config: SimulationConfig,
    schemeConfig: IncompressibleSPHConfig,
    verbose=False,
):
    from warpSPH.modules.incompressible.chunked import checkProjectionChunks
    checkProjectionChunks(system, config, schemeConfig)
    currentState = system.state

    with record_function('[warpSPH] - [IISPH - 01] adjacency'):
        adjacency = buildVerletList(currentState, config.domain,
            verletScale=config.verletScale, supportMode=SupportScheme.SuperSymmetric,
            priorNeighborhood=system.adjacency, verbose=False, **neighborSearchOptions(config))
        system.adjacency = adjacency
        updateWall(currentState, config, schemeConfig)

    with record_function('[warpSPH] - [IISPH - 02] density'):
        currentState.densities = computeDensities(currentState, config, schemeConfig, adjacency,
            boundaryRepresentation=schemeConfig.iisph.boundaryRepresentation,
            wallMassDensity=schemeConfig.fluid.restDensity, wallSupport=system.boundarySupport)

    with record_function('[warpSPH] - [IISPH - 03] Dirichlet boundary conditions'):
        enforceDirichlet(system, system.t, dt, config, schemeConfig)

    with record_function('[warpSPH] - [IISPH - 04] gravity and body force'):
        gravity = computeGravity(currentState, config, schemeConfig, adjacency)
        acceleration = gravity + computeBodyForce(currentState, schemeConfig)

    with record_function('[warpSPH] - [IISPH - 05] boundary contact points'):
        contactPoints, contactCoverageFailure = computeIISPHContactPoints(currentState, system.contactBoundaryProvider, config=config, scheme=schemeConfig)

    with record_function('[warpSPH] - [IISPH - 06] viscosity'):
        acceleration = acceleration + computeVelocityDiffusion(currentState, config, schemeConfig, adjacency,
            boundaryRepresentation=schemeConfig.iisph.boundaryRepresentation, wallSupport=system.boundarySupport,
            boundaryVelocitiesPrepared=False)

    with record_function('[warpSPH] - [IISPH - 07] forcing'):
        forcing = computeForcing(system, dt, system.t, config, schemeConfig)
        acceleration = acceleration + forcing / currentState.masses.view(-1, 1)

    with record_function('[warpSPH] - [IISPH - 08] pressure projection'):
        viscosity = projectedBodyViscosity(currentState, schemeConfig)
        bodyVelocity = (None if viscosity is None else currentState.rigidVelocity
                        + dt*coupledBodyAcceleration(schemeConfig, viscosity))
        result = solveIISPH(currentState, config, schemeConfig, acceleration, dt,
                            adjacency, previousPressure=currentState.pressures,
                            analyticProvider=system.analyticBoundaryProvider, boundarySupport=system.boundarySupport,
                            contactPoints=contactPoints, contactCoverageFailure=contactCoverageFailure,
                            contactGravity=schemeConfig.iisph.contactGravity, gravity=gravity,
                            bodyVelocity=bodyVelocity)

    bookProjectedPlateLoad(currentState, schemeConfig, result.pressure)

    with record_function('[warpSPH] - [IISPH - 09] update'):
        currentState.pressures = result.pressure
        update = assembleIISPHUpdate(currentState, acceleration, result.acceleration)
        update.iisphResult = result
        if viscosity is not None:
            recordCoupledBodyStage(update, currentState,
                                  torch.stack((result.rigidPressureLoad, viscosity)), schemeConfig)

    with record_function('[warpSPH] - [IISPH - 10] update boundary conditions'):
        enforceUpdates(update, system, dt, system.t, config, schemeConfig)
        maskIISPHUpdate(update, currentState.kinds)
        if verbose:
            print(f'[iisph] t={system.t+dt:.6g} iterations={result.iterations} '
                  f'density error={result.error:.6g} termination={result.termination}')
        return update, adjacency, currentState, ([], [result.error, 0.0])
