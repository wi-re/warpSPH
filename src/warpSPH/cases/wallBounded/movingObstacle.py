"""Flow past a spinning obstacle (2D), weakly compressible.

The script form of this case was
`examples/weaklyCompressible/10-moving-obstacle.ipynb`. A hexagonal rigid body
spins in a periodic box while the domain-mean velocity is driven towards
`U_target`. The hexagon is only the default: `--obstacleShape` takes any key of
:data:`~warpSPH.cases.common.weaklyCompressible.SHAPE_PRESETS`, with
`--obstacleAspect`, `--obstacleRotation` and `--obstacleOffset` placing it, so
the wake behind a spinning star and behind a spinning circle (which sheds
nothing until the flow separates) are the same run twice.

The forcing acts on the *mean* velocity only, deliberately: forcing every
particle towards the target would damp the wake fluctuations that are the whole
point of the case. A fixed circle can also use `flowDrive=freestream` with
no slip at the disc and a prescribed streamwise velocity at the periodic seam.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
from warpSPHCore.math import periodic_difference

from ...configurations.moduleConfigurations.boundaryConditions import BoundaryCondition, BoundaryConditionType
from ...configurations.region import BCType
from ...enumTypes import WeaklyCompressibleSPHScheme, isArtificialCompressibleScheme
from ...modules.boundaryConditions import enforceDirichlet
from ...runner import Case, RunContext, caseMain, registerCase
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (OBSTACLE_PARAMS, VELOCITY_DENSITY_FIELDS,
                                 WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
                                 boundaryRegion, buildRegionSystem,
                                 configureArtificialCompressible,
                                 configureWeaklyCompressible, domainFluidSdf, fluidRegion,
                                 meanFlowForcingBC, paramExtraData, paramShapeSdf,
                                 setupTimestep, weaklyCompressibleDiagnostics)

__all__ = ['movingObstacleCase']


def buildSystem(ctx: RunContext):
    fluidSdf = domainFluidSdf(ctx)
    ctx.scratch['fluidSdf'] = fluidSdf
    wallKind = BCType.noSlip if ctx.param('flowDrive', 'mean') == 'freestream' else BCType.constant
    return buildRegionSystem(ctx, [
        fluidRegion(ctx, fluidSdf),
        boundaryRegion(ctx, paramShapeSdf(ctx), kind=wallKind),
    ])


def configureScheme(ctx: RunContext) -> None:
    # ACSPH has no `diffusionParams`, so the WCSPH configurer would crash on
    # it -- same dispatch as `randomFlow`.
    if isArtificialCompressibleScheme(ctx.scheme):
        configureArtificialCompressible(ctx)
    else:
        configureWeaklyCompressible(ctx)

    drive = ctx.param('flowDrive', 'mean')
    if drive not in ('mean', 'freestream'):
        raise ValueError("flowDrive must be 'mean' or 'freestream'")
    if drive == 'freestream':
        if (ctx.scheme not in (WeaklyCompressibleSPHScheme.deltaSPH, WeaklyCompressibleSPHScheme.sun2017DeltaSPH)
                or ctx.spec.dim != 2
                or ctx.spec.periodic is not True or ctx.param('obstacleShape') != 'circle'
                or ctx.param('obstacleOmega') != 0):
            raise ValueError('Freestream drive requires a fixed circle in a 2D periodic deltaSPH case')
        radius = ctx.param('obstacleSize')
        centreX, centreY = ctx.param('obstacleOffset')
        padding = ctx.param('band') * ctx.config.dx
        halfLength = 0.5 * ctx.spec.L + padding
        halfHeight = 0.5 * ctx.param('Ly', ctx.spec.L) + padding
        support = ctx.spec.n_h * ctx.config.dx
        clearanceX = halfLength - abs(centreX) - radius - support
        clearanceY = halfHeight - abs(centreY) - radius
        if not all(math.isfinite(x) and x > 0 for x in (radius, clearanceX, clearanceY, ctx.param('U_target'))):
            raise ValueError('Freestream drive requires a positive disc and speed, clear of the periodic seams and inlet buffer')
        domain = ctx.config.domain
        domain.min[1], domain.max[1] = -halfHeight, halfHeight
        interior = ctx.scratch['interiorDomain']
        interior.min[1], interior.max[1] = -(halfHeight - padding), halfHeight - padding
        ctx.scratch['freestreamBoundary'] = _freestreamBoundary(halfLength, support, ctx.param('U_target'))
        ctx.scratch['initialBlendWidth'] = min(2 * radius, clearanceX, clearanceY)


def _freestreamBoundary(halfLength, support, speed):
    """Prescribe only streamwise velocity, one support deep on either seam side."""
    def seamSdf(positions):
        x = positions[:, 0]
        normals = torch.zeros_like(positions)
        normals[:, 0] = torch.where(x < 0, 1., -1.)
        return halfLength - x.abs() - support, normals

    def streamwiseVelocity(state, config, schemeConfig, positions, d, n, t, dt):
        velocity = state.velocities.clone()
        velocity[:, 0] = speed
        return velocity

    return BoundaryCondition(type=BoundaryConditionType.constant, sdf=seamSdf,
                             dirichletFunctions={'velocities': streamwiseVelocity})


def _initializeFreestream(ctx: RunContext, system) -> None:
    state = system.state
    domain = ctx.config.domain
    centre = state.positions.new_tensor(ctx.param('obstacleOffset'))
    local = periodic_difference(state.positions, centre, domain.periodic, domain.max - domain.min)
    radius = ctx.param('obstacleSize')
    distance = torch.linalg.vector_norm(local, dim=1)
    displacement = local * (1. - radius / distance.clamp_min(radius)).unsqueeze(1)
    width = ctx.scratch['initialBlendWidth']
    t = ((distance - radius) / width).clamp(0., 1.)
    # Curl of U y times the obstacle-distance smoothstep, as in cylinderWake.
    blend = t**3 * (10. + t * (-15. + 6. * t))
    slope = 30. * local[:, 1] * t * (1. - t)**2 / width**2
    speed = ctx.param('U_target')
    velocity = speed * torch.stack((blend + slope * displacement[:, 1], -slope * displacement[:, 0]), dim=1)
    state.velocities.copy_(torch.where((state.kinds == 0).unsqueeze(1), velocity, state.velocities))
    ctx.schemeConfig.boundaryConditions = [ctx.scratch['freestreamBoundary']]
    applyFreestream(ctx, system, 0)


def applyFreestream(ctx: RunContext, system, step: int) -> None:
    if ctx.param('flowDrive', 'mean') == 'freestream':
        enforceDirichlet(system, system.t, ctx.config.dt, ctx.config, ctx.schemeConfig)


def initialConditions(ctx: RunContext, system) -> None:
    if isArtificialCompressibleScheme(ctx.scheme):
        # No sound speed to back-solve a `dt` from: seed `targetDt` and let
        # `movingObstacleTimestep`'s Eq. (46) branch take over. Eq. (48)'s
        # `U_char` is the driven mean speed, the case's own velocity scale.
        ctx.config.dt = ctx.param('targetDt')
        if ctx.schemeConfig.acParams.uChar is None:
            ctx.schemeConfig.acParams.uChar = float(abs(ctx.param('U_target')))
    else:
        setupTimestep(ctx, system)

    from ...rigidBody import attachRigidBodies
    from ...rigidBody.elements import usesElementWalls

    if not usesElementWalls(system.state):
        system.state = attachRigidBodies(system.state, ctx.config.regions)
    system.state.bodyVelocities[0, 2] = ctx.param('obstacleOmega')

    if ctx.param('flowDrive', 'mean') == 'freestream':
        _initializeFreestream(ctx, system)
    else:
        ctx.schemeConfig.boundaryConditions = [meanFlowForcingBC(
            ctx.scratch['fluidSdf'], ctx.param('U_target'), ctx.param('forcingTau'))]


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)


def movingObstacleTimestep(ctx: RunContext, state) -> float:
    """De Courcy et al. 2024 Eq. (46) under ACSPH; the fixed `setupTimestep`
    dt otherwise (unchanged delta-SPH behaviour, as in `randomFlowTimestep`)."""
    if isArtificialCompressibleScheme(ctx.scheme):
        from ...modules.timestep import computeTimestep
        return computeTimestep(state, ctx.config, ctx.schemeConfig, dt=ctx.config.dt)
    return ctx.config.dt


def diagnostics(ctx: RunContext, state) -> Dict[str, float]:
    return weaklyCompressibleDiagnostics(ctx, state)


movingObstacleCase = registerCase(Case(
    name='movingObstacle',
    scheme='deltaSPH',
    description='Flow past a spinning rigid obstacle (2D), weakly compressible deltaSPH.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    initialConditions=initialConditions,
    acceptedStep=applyFreestream,
    timestep=movingObstacleTimestep,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=paramExtraData,
    defaults=dict(
        WEAKLY_COMPRESSIBLE_DEFAULTS,
        caseName='10-movingObstacle',
        nx=128,
        L=2.0,
        tLimit=10.0,
        # `symplecticEuler` override, not the shared `WEAKLY_COMPRESSIBLE_
        # DEFAULTS['integrationScheme']` ('rungeKutta2', still shared with
        # several incompressible-scheme cases untested under symplecticEuler)
        # -- WCSPH_DEFAULT_CLOSEOUT_PLAN.md item E. This is the case whose
        # rotating rigid body's real (nonzero, centripetal) boundary
        # acceleration was wired into `english2025.py`'s `a_b` this same
        # session (item D) -- short sanity run confirmed no divergence with
        # this integrator; not yet run at the case's own full 10s `tLimit`.
        integrationScheme='symplecticEuler',
    ),
    params=dict(
        WEAKLY_COMPRESSIBLE_PARAMS,
        # Shape/size/aspect/rotation/offset; the hexagon is what the notebook
        # used, any other key of `SHAPE_PRESETS` works.
        **dict(OBSTACLE_PARAMS, obstacleShape='hexagon'),
        obstacleOmega=1.0,
        U_target=1.0,
        forcingTau=0.5,
        flowDrive='mean',
        markerSize=8,
    ),
))


if __name__ == '__main__':
    caseMain(movingObstacleCase)
