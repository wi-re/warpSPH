"""Public entry point for the delta-SPH momentum-dissipation term `dvdt_diss`:
a thin wrapper that runs `computeVelocityDiffusionDeltaSPH` as a Laplacian
operation over `currentState.velocities` and forwards the viscosity
selection straight from `schemeConfig.diffusionParams` (`inviscid`, its
artificial-viscosity `inviscidAlpha`, `fixedSoundSpeed`, and the physical
kinematic viscosity `viscidNu`) — see `wp_viscosityDelta.py` for which of the
two forms is actually applied.
"""

from typing import Any, Optional, Union
import torch
from warpSPHCore import (AdjacencyList, CompactHashMap, OperationDirection,
    OperationProperties, SupportScheme, WarpOperation)
from warpSPHCore.profiling import record_function
from ...configurations.simulationConfig import SimulationConfig
from ...enumTypes import ViscosityTerm
from .wp_viscosityDelta import computeVelocityDiffusionDeltaSPH

__all__ = ['computeVelocityDiffusion']

def computeVelocityDiffusion(currentState: Any, config: SimulationConfig, schemeConfig: Any, adjacency: Optional[Union[AdjacencyList, CompactHashMap]], approachOnly: Optional[bool] = None, wall: Optional[bool] = None, operationMode: OperationDirection = OperationDirection.AllToAll, *, boundaryVelocitiesPrepared: bool = True, wallKinds=None, time=None, viscousRate: bool = False):
    """Sampled walls use reflected fluid samples unless mDBC ghost rows already
    supply their velocities. ``wall=False`` excludes boundary interactions: it
    removes their viscosity contribution entirely and does not impose a
    reflected free-slip velocity field.

    `approachOnly=False` lifts the approaching-neighbours clamp, turning the
    `inviscid=False` branch into the Monaghan & Gingold (1983) velocity
    Laplacian proper -- see `wp_viscosityDelta.py`'s docstring.
    An omitted approachOnly uses diffusionParams.approachOnly.
    Native projections request boundaryVelocitiesPrepared=False: reflected
    mDBC references are computed without changing the pressure boundary state."""
    with record_function("[warpSPH] - (deltaSPH) - computeVelocityDiffusion"):
        if approachOnly is None:
            approachOnly = schemeConfig.diffusionParams.approachOnly
        from ...configurations.weaklyCompressible import DualSPHysicsConfig, Sun2017DeltaSPHConfig

        dualsphysics = isinstance(schemeConfig, DualSPHysicsConfig)
        dp = schemeConfig.diffusionParams
        morris = (getattr(dp, 'viscousTerm', ViscosityTerm.monaghanGingold) == ViscosityTerm.morris1997)
        rho0 = getattr(schemeConfig.fluid, 'restDensity', 1.0)
        # Projected viscosity divides by mean density. Convert the configured
        # kinematic coefficient to its reference dynamic coefficient mu0=rho0*nu.
        # Morris already forms dynamic viscosity from each particle's density.
        nu = dp.viscidNu if (morris or dualsphysics) else rho0 * dp.viscidNu
        referenceVelocities = currentState.velocities
        from ..mdbc.original import INTEGRATED_WALL_DENSITY
        carriedWallVelocity = dualsphysics and schemeConfig.mdbcDensityScheme in INTEGRATED_WALL_DENSITY
        if wall is not False and not carriedWallVelocity:
            from ..mdbc.viscosityVelocity import computeViscosityBoundaryVelocities
            referenceVelocities = computeViscosityBoundaryVelocities(currentState, config, schemeConfig,
                adjacency=adjacency, boundaryVelocitiesPrepared=boundaryVelocitiesPrepared, wallKinds=wallKinds, time=time)
        return computeVelocityDiffusionDeltaSPH(
            currentState,
            operationProperties = OperationProperties(
                kernel = config.kernel,
                operation = WarpOperation.Laplacian,
                supportMode = SupportScheme.SuperSymmetric,
                operationMode = operationMode,
            ),
            domain = config.domain,
            adjacency = adjacency,
            queryVelocities = currentState.velocities,
            referenceVelocities = referenceVelocities,
            inviscid = schemeConfig.diffusionParams.inviscid,
            c_s = schemeConfig.fluid.fixedSoundSpeed,
            alpha = dp.inviscidAlpha if dualsphysics else rho0 * dp.inviscidAlpha,
            referenceDensity = 1.,
            nu = nu,
            approachOnly = approachOnly,
            morris = morris,
            sun2017=isinstance(schemeConfig, Sun2017DeltaSPHConfig),
            dualsphysics=dualsphysics,
            wallFactor=schemeConfig.viscoBoundFactor if dualsphysics else 1.0,
            viscousRate=viscousRate,
        )
