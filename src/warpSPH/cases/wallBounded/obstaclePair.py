"""Mean-driven periodic flow past two stationary obstacles side by side."""

from ...configurations.region import BCType
from ...runner import Case, Parameter, RunContext, caseMain, registerCase
from ..common.parameters import WEAKLY_COMPRESSIBLE_PARAMETERS
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (
    VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
    attachElementObstacles, boundaryRegion, buildRegionSystem, configureWeaklyCompressible, domainFluidSdf,
    fluidRegion, meanFlowForcingBC, paramExtraData, setupTimestep, shapeArgs, shapeSdf,
    weaklyCompressibleDiagnostics,
)


def obstacleGeometry(ctx: RunContext):
    """The shape, half-size and world centre of each obstacle."""
    halfSize = ctx.spec.L / 8
    gap = 3 * ctx.spec.L / 64
    centreY = halfSize + gap / 2
    return (('circle', halfSize, (0.0, -centreY)),
            (ctx.param('upperObstacle'), halfSize, (0.0, centreY)))


def buildSystem(ctx: RunContext):
    fluidSdf = domainFluidSdf(ctx)
    ctx.scratch['fluidSdf'] = fluidSdf
    solids = [shapeSdf(shape, args=shapeArgs(shape, halfSize), offset=centre)
              for shape, halfSize, centre in obstacleGeometry(ctx)]
    fluid = fluidRegion(ctx, fluidSdf)
    if ctx.param('wallRepresentation') == 'elements':
        # Clip the same lattice with the sampled case's solid SDFs. Only the
        # fluid region goes to particle initialization and ghost generation.
        return buildRegionSystem(ctx, [fluid], solidSdfs=solids)
    walls = [boundaryRegion(ctx, sdf, kind=BCType.constant) for sdf in solids]
    return buildRegionSystem(ctx, [fluid, *walls])


def _attachElementObstacles(ctx, state):
    return attachElementObstacles(state, obstacleGeometry(ctx), wallKind=BCType.constant)


def initialConditions(ctx: RunContext, system):
    setupTimestep(ctx, system)
    if ctx.param('wallRepresentation') == 'elements':
        system.state = _attachElementObstacles(ctx, system.state)
    else:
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
    params=dict(WEAKLY_COMPRESSIBLE_PARAMS, upperObstacle='circle', wallRepresentation='particles',
                U_target=1.0, forcingTau=0.5),
    parameterDefinitions={
        **WEAKLY_COMPRESSIBLE_PARAMETERS,
        'upperObstacle': Parameter('string', 'Shape of the upper obstacle.', 'obstacle',
                                   choices=('circle', 'box')),
        'wallRepresentation': Parameter('string', 'Obstacle wall representation.', 'obstacle',
                                        choices=('particles', 'elements')),
        'U_target': Parameter('number', 'Target mean streamwise velocity.', 'forcing', units='velocity'),
        'forcingTau': Parameter('number', 'Mean-flow forcing time scale.', 'forcing', units='time',
                                exclusiveMinimum=0),
    },
    variants={
        'circleBox': {'params': {'upperObstacle': 'box'}},
        'elementDiscs': {
            'params': {'wallRepresentation': 'elements'},
            'solver': {'mdbcNoPenShiftMode': 'off'},
        },
        'elementCircleBox': {
            'params': {'wallRepresentation': 'elements', 'upperObstacle': 'box'},
            'solver': {'mdbcNoPenShiftMode': 'off'},
        },
    },
))


if __name__ == '__main__':
    caseMain(obstaclePairCase)
