"""Sod shock hitting a fixed obstacle in a closed two-dimensional channel.

A pressure and density jump between two stationary states creates the right-going
shock, contact discontinuity and left-going rarefaction. With the default
geometry and classic Sod states, the planar shock reaches the cylinder nose at
about t = 0.285. The run continues through impact to t = 0.45, before the
rarefaction reaches the left end. The planar solution gives the incident shock
timing. Select the upstream-pointing triangular wedge with
``--obstacleShape polygon``. Custom vertices are supplied through
``params.obstacleVertices`` in a configuration file, in units of the default
cylinder radius about its centre. Reflected walls require one strictly convex
counter-clockwise loop. The sampled wall uses the polygon's signed distance.
"""

from __future__ import annotations

import torch

from ...caseUtils.compressible.materialValidation import hostScalars
from ...geometry import getSDF
from ...runner import Case, Parameter, RunContext, caseMain, registerCase
from ..common.parameters import RIEMANN_STATE_PARAMETERS
from ..compressible.common import (
    COMPRESSIBLE_DEFAULTS,
    COMPRESSIBLE_PARAMS,
    compressibleTimestep,
    configureCompressible,
    paramExtraData,
)
from ..compressible.sod import states
from .common import configureReflected, finishWallSystem, REFLECTED_SCHEMES, WALL_PARAMS, buildWalledBox, circleSDF, fluidEnergies, walledDomainBounds
from .shockCylinder import setupPlot, updatePlot

__all__ = ['sodCylinderCase']

POLYGON_VERTICES = Parameter(
    'array', 'Distinct polygon vertices in counter-clockwise order, in cylinder radii about its centre.',
    'obstacle', minItems=3, appliesWhen={'obstacleShape': 'polygon'},
    items=Parameter('array', 'Planar vertex.', minItems=2, maxItems=2,
                    items=Parameter('number', 'Coordinate in cylinder radii.')),
)


def _geometry(ctx: RunContext):
    length = ctx.spec.L
    return (0.0, -0.25 * length), (length, 0.25 * length), (0.625 * length, 0.0), 0.075 * length


def configureScheme(ctx: RunContext) -> None:
    lo, hi, centre, radius = _geometry(ctx)
    walledDomainBounds(ctx, lo, hi)
    configureCompressible(ctx)

    shape = ctx.param('obstacleShape')
    if shape == 'circle':
        size = radius

        def solidSDF(x):
            return circleSDF(x, centre, radius)
    elif shape == 'polygon':
        device, dtype = ctx.config.device, ctx.config.dtype
        vertices = ctx.param('obstacleVertices')
        POLYGON_VERTICES.validate(vertices, 'params.obstacleVertices')
        if len({tuple(vertex) for vertex in vertices}) != len(vertices):
            raise ValueError('obstacleVertices must list each vertex once')
        size = torch.tensor(vertices, device=device, dtype=dtype) * radius
        origin = torch.tensor(centre, device=device, dtype=dtype)
        polygon = getSDF('polygon')['function']

        def solidSDF(x):
            return polygon(x - origin, size)
    else:
        raise ValueError("obstacleShape must be 'circle' or 'polygon'")
    ctx.scratch['obstacle'] = (shape, size, centre)
    ctx.scratch['obstacleSDF'] = solidSDF

    representation = ctx.param('wallRepresentation')
    if representation not in ('sampled', 'reflected'):
        raise ValueError("wallRepresentation must be 'sampled' or 'reflected'")
    if representation == 'reflected':
        configureReflected(ctx)


def buildSystem(ctx: RunContext):
    lo, hi, _, _ = _geometry(ctx)
    left, right = states(ctx)
    diaphragm = 0.3 * ctx.spec.L

    def stateAt(x):
        upstream = x[:, 0] < diaphragm
        density = torch.where(upstream, x.new_tensor(left.rho), x.new_tensor(right.rho))
        pressure = torch.where(upstream, x.new_tensor(left.p), x.new_tensor(right.p))
        velocity = torch.zeros_like(x)
        velocity[:, 0] = torch.where(upstream, x.new_tensor(left.v), x.new_tensor(right.v))
        return density, pressure, velocity

    reflected = ctx.param('wallRepresentation') == 'reflected'
    system = buildWalledBox(ctx, lo, hi, stateAt, solidSDF=ctx.scratch['obstacleSDF'],
                            sampleWalls=not reflected)
    if reflected:
        from ...configurations.rigidBody import BCType
        from ..common.weaklyCompressible import attachElementObstacles

        halfSize = (0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]))
        obstacles = (('boxContainer', halfSize, (halfSize[0], 0.0)), ctx.scratch['obstacle'])
        system.state = attachElementObstacles(system.state, obstacles, wallKind=BCType.freeSlip)
    return finishWallSystem(ctx, system)


def diagnostics(ctx: RunContext, system) -> dict[str, float]:
    lo, hi, _, _ = _geometry(ctx)
    state = system.state
    fluid = state.kinds == 0
    positions = state.positions
    gap = ctx.scratch['obstacleSDF'](positions)
    minGap = gap.masked_fill(~fluid, torch.inf).amin()
    inObstacle = (fluid & (gap < 0)).sum()
    obstacle = (dict(minObstacleGap=minGap, inObstacle=inObstacle) if ctx.param('obstacleShape') == 'polygon'
                else dict(minDiscGap=minGap, inCylinder=inObstacle))
    outsideBox = ((positions < positions.new_tensor(lo)) | (positions > positions.new_tensor(hi))).any(dim=1)
    return hostScalars(dict(
        fluidEnergies(state),
        **obstacle,
        outsideBox=(fluid & outsideBox).sum(),
        maxVelocity=torch.linalg.vector_norm(state.velocities, dim=1).masked_fill(~fluid, 0).amax(),
    ))


sodCylinderCase = registerCase(Case(
    name='sodCylinder',
    scheme='CRKSPH',
    description='Sod shock hitting a fixed disc or polygon in a closed 2D channel.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=paramExtraData,
    timestep=compressibleTimestep,
    extraFields=('internalEnergies', 'supports'),
    defaults=dict(
        COMPRESSIBLE_DEFAULTS,
        caseName='sodCylinder',
        dim=2,
        nx=200,
        L=2.0,
        periodic=False,
        tLimit=0.45,
        plotInterval=10,
    ),
    params=dict(
        COMPRESSIBLE_PARAMS,
        gamma=1.4,
        left_rho=1.0,
        left_pressure=1.0,
        left_velocity=0.0,
        right_rho=0.125,
        right_pressure=0.1,
        right_velocity=0.0,
        wallRepresentation='sampled',
        obstacleShape='circle',
        obstacleVertices=[[-1.0, 0.0], [1.0, -1.0], [1.0, 1.0]],
        **WALL_PARAMS,
    ),
    parameterDefinitions={
        **RIEMANN_STATE_PARAMETERS,
        'wallRepresentation': Parameter('string', 'Gas wall representation.', 'wall',
                                        choices=('sampled', 'reflected')),
        'obstacleShape': Parameter('string', 'Fixed obstacle. Polygon defaults to a triangular wedge.',
                                   'obstacle', choices=('circle', 'polygon')),
        'obstacleVertices': POLYGON_VERTICES,
    },
    simulationParameters={
        'dim': Parameter('integer', 'The shock and obstacle use a planar domain.', choices=(2,)),
        'periodic': Parameter('boolean', 'The channel has solid end and side walls.', choices=(False,)),
    },
    supportedSchemes=REFLECTED_SCHEMES,
))


if __name__ == '__main__':
    caseMain(sodCylinderCase)
