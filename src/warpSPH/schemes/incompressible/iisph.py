"""Native IISPH right-hand side: density, forces and one pressure solve."""

import torch
from warpSPHCore import SupportScheme, buildVerletList
from warpSPHCore.profiling import record_function
from ...configurations import SimulationConfig, IncompressibleSPHConfig
from ...configurations.compute import neighborSearchOptions
from ...systems.incompressible import IISPHSystem
from ...modules.boundaryConditions import enforceDirichlet, computeForcing, enforceUpdates
from ...modules.density import computeDensities
from ...modules.gravity import computeGravity, computeBodyForce
from ...modules.deltaSPH import computeVelocityDiffusion
from ...modules.iisph import solveIISPH, assembleIISPHUpdate, maskIISPHUpdate

__all__ = ['iisph_step']


from ...rigidBody.update import placeBodyParticles


def iisph_step(
    system: IISPHSystem,
    dt: float,
    config: SimulationConfig,
    schemeConfig: IncompressibleSPHConfig,
    verbose=False,
):
    from warpSPH.modules.incompressible.chunked import checkProjectionChunks
    checkProjectionChunks(system, config, schemeConfig)
    # Wall and ghost rows at the stage's body pose.
    system.state = placeBodyParticles(system.state)
    currentState = system.state

    with record_function('[warpSPH] - [IISPH - 01] adjacency'):
        adjacency = buildVerletList(currentState, config.domain,
            verletScale=config.verletScale, supportMode=SupportScheme.SuperSymmetric,
            priorNeighborhood=system.adjacency, verbose=False, **neighborSearchOptions(config))
        system.adjacency = adjacency

    with record_function('[warpSPH] - [IISPH - 02] density'):
        currentState.densities = computeDensities(currentState, config, schemeConfig, adjacency)

    with record_function('[warpSPH] - [IISPH - 03] Dirichlet boundary conditions'):
        enforceDirichlet(system, system.t, dt, config, schemeConfig)

    with record_function('[warpSPH] - [IISPH - 04] gravity and body force'):
        gravity = computeGravity(currentState, config, schemeConfig, adjacency)
        acceleration = gravity + computeBodyForce(currentState, schemeConfig)

    with record_function('[warpSPH] - [IISPH - 05] viscosity'):
        acceleration = acceleration + computeVelocityDiffusion(currentState, config, schemeConfig, adjacency,
            boundaryVelocitiesPrepared=False)

    with record_function('[warpSPH] - [IISPH - 06] forcing'):
        forcing = computeForcing(system, dt, system.t, config, schemeConfig)
        acceleration = acceleration + forcing / currentState.masses.view(-1, 1)

    with record_function('[warpSPH] - [IISPH - 07] pressure projection'):
        result = solveIISPH(currentState, config, schemeConfig, acceleration, dt,
                            adjacency, previousPressure=currentState.pressures)

    with record_function('[warpSPH] - [IISPH - 08] update'):
        currentState.pressures = result.pressure
        update = assembleIISPHUpdate(currentState, acceleration, result.acceleration)
        update.iisphResult = result

    with record_function('[warpSPH] - [IISPH - 09] update boundary conditions'):
        enforceUpdates(update, system, dt, system.t, config, schemeConfig)
        maskIISPHUpdate(update, currentState.kinds)
        if verbose:
            print(f'[iisph] t={system.t+dt:.6g} iterations={result.iterations} '
                  f'density error={result.error:.6g} termination={result.termination}')
        return update, adjacency, currentState, ([], [result.error, 0.0])
