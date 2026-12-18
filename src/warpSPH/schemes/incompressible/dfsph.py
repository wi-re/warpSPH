"""Native DFSPH: divergence, nonpressure forces, density, then one kick/drift.

Both projections use native IISPH's C/F/exact diagonal at the same geometry.
The package ProjectedStep driver owns one evaluation of this staged map;
temporal kick/drift primitives come from warpSPHIntegrators. The explicit
band2018 option substitutes volume-centric fluid/wall pressure unknowns for
both constraints. No VD+PS shift or sound-speed pressure carry in this order.
"""

import torch
from warpSPHCore.profiling import record_function
from warpSPHIntegrators.drivers.mechanics.projection import kick, symplecticProjection
from ...modules.boundaryConditions import enforceDirichlet, computeForcing, enforceUpdates
from ...modules.density import computeDensities
from ...modules.gravity import computeGravity, computeBodyForce
from ...modules.deltaSPH import computeVelocityDiffusion
from ...modules.iisph import assembleIISPHUpdate, maskIISPHUpdate
from ...modules.dfsph.composition import (
    prepareAdjacency, preparePressureGeometry, solveProjection, storePressureHistory,
)
from ...modules.incompressible.stages import requireProjectedStep

__all__ = ['dfsph_step']


def dfsph_step(system, dt, config, schemeConfig, verbose=False):
    from warpSPH.modules.incompressible.chunked import checkProjectionChunks
    requireProjectedStep(system, config, 'dfsph')
    checkProjectionChunks(system, config, schemeConfig)
    if schemeConfig.dfsph.ordering != 'df_np_cd':
        from ...modules.dfsph.composition import advanceDFSPH
        return advanceDFSPH(system, dt, config, schemeConfig, schemeConfig.dfsph.ordering)
    state = system.state

    with record_function('[warpSPH] - [DFSPH - 01] adjacency'):
        adjacency = prepareAdjacency(system, config)

    with record_function('[warpSPH] - [DFSPH - 02] density'):
        state.densities = computeDensities(state, config, schemeConfig, adjacency)

    with record_function('[warpSPH] - [DFSPH - 03] Dirichlet boundary conditions'):
        enforceDirichlet(system, system.t, dt, config, schemeConfig)

    with record_function('[warpSPH] - [DFSPH - 04] pressure geometry'):
        geometry = preparePressureGeometry(state, config, schemeConfig, adjacency)

    with record_function('[warpSPH] - [DFSPH - 05] divergence projection'):
        divergence = solveProjection(state, config, schemeConfig, dt, geometry, 'divergence',
            state.velocities, state.divergencePressureImpulse)
        state.velocities = kick(state.velocities, dt, divergence.acceleration)

    with record_function('[warpSPH] - [DFSPH - 06] gravity and body force'):
        gravity = computeGravity(state, config, schemeConfig, adjacency)
        acceleration = gravity + computeBodyForce(state, schemeConfig)

    with record_function('[warpSPH] - [DFSPH - 07] viscosity'):
        acceleration = acceleration + computeVelocityDiffusion(state, config, schemeConfig, adjacency,
            boundaryVelocitiesPrepared=False)

    with record_function('[warpSPH] - [DFSPH - 08] forcing'):
        acceleration = acceleration + computeForcing(system, dt, system.t, config, schemeConfig)/state.masses[:, None]

    with record_function('[warpSPH] - [DFSPH - 09] density projection'):
        predictor = state.velocities + dt*torch.where((state.kinds == 0)[:, None], acceleration, 0)
        density = solveProjection(state, config, schemeConfig, dt, geometry, 'density',
            predictor, state.densityPressureImpulse, previousPressure=state.pressures)

    with record_function('[warpSPH] - [DFSPH - 10] update boundary conditions'):
        update = assembleIISPHUpdate(state, acceleration, density.acceleration)
        enforceUpdates(update, system, dt, system.t, config, schemeConfig)
        maskIISPHUpdate(update, state.kinds)
        update.divergenceResult, update.densityResult = divergence, density

    with record_function('[warpSPH] - [DFSPH - 11] kick and drift'):
        symplecticProjection(state, dt, update.dvdt, mask=(state.kinds == 0)[:, None])
        storePressureHistory(state, dt, density, divergence)
        if verbose:
            print(f'[dfsph] t={system.t+dt:.6g} '
                  f'DF {divergence.iterations} error={divergence.error:.6g} {divergence.termination}; '
                  f'CD {density.iterations} error={density.error:.6g} {density.termination}')
    return update, adjacency, state, ([], [density.error, divergence.error])
