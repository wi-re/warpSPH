"""Live canonical wall values at a solver stage; no provider fallback."""
from .wallTerms import resolveWall

def evaluateStageWall(currentState, config, schemeConfig, adjacency):
    return resolveWall(currentState, config, schemeConfig, adjacency)

def wallPressureViscousAcceleration(wall, schemeConfig, dvdt_diss, currentState):
    if wall is not None and getattr(schemeConfig, 'wallPressureViscous', False):
        raise NotImplementedError('Viscous wall-pressure continuation is not connected to FluxBridge')
    return None

def bookWallLoads(wall, accVP, currentState, config, schemeConfig, adjacency, provider, *, wallViscosityParts=None):
    from ...boundary.provider import rejectLegacyProvider
    rejectLegacyProvider(schemeConfig)
    if wall is None:
        return
    if getattr(wall, 'rigid_bodies', ()):
        return
    if getattr(schemeConfig, 'analyticWallLoads', False):
        raise NotImplementedError('Solver body-load assembly is not connected to FluxBridge')
    obstacle = getattr(schemeConfig, '_measureFluxBridgeObstacleLoad', False)
    if obstacle or getattr(schemeConfig, '_measureFluxBridgePlateLoad', False):
        from ._plate_load import PlateLoad

        if wallViscosityParts is None:
            # A frozen fluid-viscosity RHS still measures instantaneous wall
            # reaction at this sub-stage, with its current velocity and geometry.
            wall.viscosity(currentState, schemeConfig.diffusionParams.approachOnly)
        result = '_fluxbridgeObstacleLoad' if obstacle else '_fluxbridgePlateLoad'
        pressure_consistent = obstacle and getattr(schemeConfig, 'pressureConsistent', False)
        load = getattr(schemeConfig, result, None)
        if load is None or load.source is not wall or (load.mean_pressure is not None) != pressure_consistent:
            load = PlateLoad(wall, dimensions=2 if obstacle else 1, pressure_consistent=pressure_consistent)
            setattr(schemeConfig, result, load)
        load.update(currentState)
