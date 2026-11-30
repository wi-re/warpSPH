"""Mean-driven periodic flow past two stationary obstacles side by side."""

from ...configurations.region import BCType
from ...runner import Case, Parameter, RunContext, caseMain, registerCase
from ..common.parameters import WEAKLY_COMPRESSIBLE_PARAMETERS
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (
    VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
    boundaryRegion, buildRegionSystem, configureWeaklyCompressible, domainFluidSdf,
    fluidRegion, meanFlowForcingBC, paramExtraData, setupTimestep, shapeArgs, shapeSdf,
    weaklyCompressibleDiagnostics,
)


def obstacleGeometry(ctx: RunContext):
    """The shape, half-size and world centre of each sampled obstacle."""
    halfSize = ctx.spec.L / 8
    gap = 3 * ctx.spec.L / 64
    centreY = halfSize + gap / 2
    return (('circle', halfSize, (0.0, -centreY)),
            (ctx.param('upperObstacle'), halfSize, (0.0, centreY)))


def buildSystem(ctx: RunContext):
    fluidSdf = domainFluidSdf(ctx)
    ctx.scratch['fluidSdf'] = fluidSdf
    walls = [boundaryRegion(ctx, shapeSdf(shape, args=shapeArgs(shape, halfSize), offset=centre),
                            kind=BCType.constant)
             for shape, halfSize, centre in obstacleGeometry(ctx)]
    return buildRegionSystem(ctx, [fluidRegion(ctx, fluidSdf), *walls])


def initialConditions(ctx: RunContext, system):
    setupTimestep(ctx, system)
    from ...rigidBody import attachRigidBodies
    system.state = attachRigidBodies(system.state, ctx.config.regions)
    ctx.schemeConfig.boundaryConditions = [meanFlowForcingBC(
        ctx.scratch['fluidSdf'], ctx.param('U_target'), ctx.param('forcingTau'))]


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)


obstaclePairCase = registerCase(Case(
    name='obstaclePair',
    scheme='deltaSPH',
    supportedSchemes=('deltaSPH',),
    description='Periodic flow past two side-by-side obstacles with a fluid gap (2D).',
    buildSystem=buildSystem,
    configureScheme=configureWeaklyCompressible,
    initialConditions=initialConditions,
    diagnostics=weaklyCompressibleDiagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=paramExtraData,
    defaults=dict(WEAKLY_COMPRESSIBLE_DEFAULTS, caseName='obstaclePair', nx=128, L=2.0, tLimit=5.0),
    params=dict(WEAKLY_COMPRESSIBLE_PARAMS, upperObstacle='circle', U_target=1.0, forcingTau=0.5),
    parameterDefinitions={
        **WEAKLY_COMPRESSIBLE_PARAMETERS,
        'upperObstacle': Parameter('string', 'Shape of the upper obstacle.', 'obstacle',
                                   choices=('circle', 'box')),
        'U_target': Parameter('number', 'Target mean streamwise velocity.', 'forcing', units='velocity'),
        'forcingTau': Parameter('number', 'Mean-flow forcing time scale.', 'forcing', units='time',
                                exclusiveMinimum=0),
    },
    variants={'circleBox': {'params': {'upperObstacle': 'box'}}},
))


if __name__ == '__main__':
    caseMain(obstaclePairCase)
