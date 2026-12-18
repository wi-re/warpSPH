"""Periodic freestream wake past a stationary disc."""

from dataclasses import replace

import torch
from warpSPHCore import KernelFunctions
from warpSPHIntegrators.schemes import IntegrationSchemeType

from ...configurations.region import BCType
from ...enumTypes import WeaklyCompressibleSPHScheme
from ...runner import Parameter, caseMain, registerCase, resolveEnum
from ...sample import sampleShellv2
from ..common.parameters import WEAKLY_COMPRESSIBLE_PARAMETERS, obstacleParameters
from ..common.weaklyCompressible import (SHAPE_PRESETS, attachElementObstacles, boundaryRegion,
                                         buildRegionSystem, domainFluidSdf, fluidRegion, paramShapeSdf)
from .movingObstacle import movingObstacleCase


def resolveSimulation(spec, explicit):
    scheme = getattr(spec.scheme, 'name', spec.scheme)
    if str(scheme).casefold() != WeaklyCompressibleSPHScheme.sun2017DeltaSPH.name.casefold():
        return spec

    kernel = KernelFunctions.Wendland2
    cfl = 1.5
    method = IntegrationSchemeType.rungeKutta4
    if 'kernel' in explicit and resolveEnum(KernelFunctions, spec.kernel) != kernel:
        raise ValueError('simulation.kernel: the Sun 2017 cylinder wake requires Wendland2')
    if 'cflFactor' in explicit and spec.cflFactor != cfl:
        raise ValueError('simulation.cflFactor: the Sun 2017 cylinder wake requires 1.5')
    if 'integrationScheme' in explicit:
        method = resolveEnum(IntegrationSchemeType, spec.integrationScheme)
        if method not in (IntegrationSchemeType.rungeKutta4, IntegrationSchemeType.symplecticEuler):
            raise ValueError('simulation.integrationScheme: the Sun 2017 cylinder wake supports '
                             'rungeKutta4 with frozen diffusion or symplecticEuler with fresh diffusion')
    if 'dt' in explicit and spec.dt is not None:
        raise ValueError('simulation.dt: the Sun 2017 cylinder wake starts from params.targetDt')
    fixedSoundSpeed = spec.param('soundSpeed') is not None
    if 'adaptiveDt' in explicit and spec.adaptiveDt and fixedSoundSpeed:
        raise ValueError('simulation.adaptiveDt: params.soundSpeed selects the fixed params.targetDt step')
    return replace(spec, kernel=kernel.name, integrationScheme=method.name, cflFactor=cfl,
                   adaptiveDt=spec.adaptiveDt and not fixedSoundSpeed)


def configureScheme(ctx):
    movingObstacleCase.configureScheme(ctx)
    if ctx.param('wallRepresentation') == 'elements':
        if ctx.scheme != WeaklyCompressibleSPHScheme.deltaSPH or ctx.param('flowDrive') != 'freestream':
            raise ValueError('Element cylinder wake requires a circular, stationary freestream deltaSPH case')
    if ctx.scheme == WeaklyCompressibleSPHScheme.sun2017DeltaSPH:
        if ctx.spec.dim != 2 or ctx.param('obstacleShape') != 'circle':
            raise ValueError('Concentric wall sampling requires a two-dimensional circle')
        ctx.schemeConfig.freezeDiffusionAcrossStages = (
            ctx.config.integrationScheme == IntegrationSchemeType.rungeKutta4
        )
        fixedSoundSpeed = ctx.param('soundSpeed') is not None
        ctx.scratch['timestepPolicy'] = {
            'startupParameter': 'targetDt',
            'startupTargetDt': ctx.param('targetDt'),
            'soundSpeedMode': 'prescribed' if fixedSoundSpeed else 'derived',
            'adaptiveAfterStartup': ctx.config.adaptiveDt,
        }


def buildSystem(ctx):
    if ctx.param('wallRepresentation') == 'elements':
        fluidSdf = domainFluidSdf(ctx)
        ctx.scratch['fluidSdf'] = fluidSdf
        system = buildRegionSystem(ctx, [fluidRegion(ctx, fluidSdf)], solidSdfs=(paramShapeSdf(ctx),))
        obstacle = ('circle', ctx.param('obstacleSize'), ctx.param('obstacleOffset'))
        system.state = attachElementObstacles(system.state, (obstacle,), wallKind=BCType.noSlip)
        return system

    if ctx.scheme != WeaklyCompressibleSPHScheme.sun2017DeltaSPH:
        return movingObstacleCase.buildSystem(ctx)

    from ...utils import buildDomainDescription

    radius = ctx.param('obstacleSize')
    shellDomain = buildDomainDescription(2 * radius, 2, False, ctx.device, ctx.dtype)
    rings = max(1, round(radius / ctx.config.dx))
    particles, _ = sampleShellv2(rings, shellDomain, ctx.config.targetNeighbors)
    particles = particles._replace(
        positions=particles.positions + particles.positions.new_tensor(ctx.param('obstacleOffset')),
        supports=torch.full_like(particles.supports, ctx.spec.n_h * ctx.config.dx))
    wall = boundaryRegion(ctx, paramShapeSdf(ctx), kind=BCType.noSlip, particles=particles)
    fluidSdf = domainFluidSdf(ctx)
    ctx.scratch['fluidSdf'] = fluidSdf
    return buildRegionSystem(ctx, [fluidRegion(ctx, fluidSdf), wall], ghostPlacement='simple')


def initialConditions(ctx, system):
    movingObstacleCase.initialConditions(ctx, system)
    if ctx.scheme == WeaklyCompressibleSPHScheme.sun2017DeltaSPH and ctx.param('soundSpeed', None) is None:
        speed = float(torch.linalg.vector_norm(system.state.velocities, dim=1).max())
        ctx.schemeConfig.fluid.fixedSoundSpeed = max(ctx.schemeConfig.fluid.fixedSoundSpeed,
                                                      10.0 * max(speed, abs(ctx.param('U_target'))))
        ctx.config.dt = timestep(ctx, system)


def timestep(ctx, system):
    if ctx.scheme != WeaklyCompressibleSPHScheme.sun2017DeltaSPH or ctx.param('soundSpeed', None) is not None:
        return movingObstacleCase.timestep(ctx, system)
    from ...modules.timestep.weaklyCompressible import computeTimestep

    return computeTimestep(system, ctx.config, ctx.schemeConfig, dt=ctx.config.dt,
                           systemUpdate=ctx.scratch.get('lastStageUpdate'))


cylinderWakeCase = registerCase(replace(
    movingObstacleCase,
    name='cylinderWake',
    description='Periodic delta-SPH wake past a stationary no-slip disc.',
    supportedSchemes=('deltaSPH', 'sun2017DeltaSPH'),
    resolveSimulation=resolveSimulation,
    configureScheme=configureScheme,
    buildSystem=buildSystem,
    initialConditions=initialConditions,
    timestep=timestep,
    # The established wake box is 30D by 15D, with the disc at 10D from
    # the inlet. Keep the disc diameter and spacing of the Step 13 study.
    defaults=dict(movingObstacleCase.defaults, caseName='cylinderWake', L=15., nx=960,
                  integrationScheme='rungeKutta2', tLimit=15.),
    params=dict(movingObstacleCase.params, flowDrive='freestream', Ly=7.5,
                obstacleShape='circle', obstacleSize=0.25, obstacleOffset=[-2.5, 0.],
                obstacleOmega=0., markerSize=2, soundSpeed=None, wallRepresentation='particles'),
    parameterDefinitions={
        **WEAKLY_COMPRESSIBLE_PARAMETERS,
        **{name: replace(parameter, appliesWhen={})
           for name, parameter in obstacleParameters(SHAPE_PRESETS).items()},
        'obstacleOmega': Parameter('number', 'Obstacle angular velocity.', 'obstacle'),
        'Ly': Parameter('number', 'Transverse domain size.', 'domain', units='length', exclusiveMinimum=0),
        'flowDrive': Parameter('string', 'Freestream seam or mean flow drive.', 'forcing',
                               choices=('freestream', 'mean')),
        'U_target': Parameter('number', 'Target streamwise velocity.', 'forcing', units='velocity'),
        'forcingTau': Parameter('number', 'Mean-flow forcing time scale.', 'forcing', units='time',
                                exclusiveMinimum=0, appliesWhen={'flowDrive': 'mean'}),
        'soundSpeed': Parameter('number', 'Fixed sound speed, or null to derive it.', 'fluid',
                                units='velocity', exclusiveMinimum=0, nullable=True),
        'wallRepresentation': Parameter('string', 'Obstacle wall representation.', 'obstacle',
                                        choices=('particles', 'elements')),
    },
    variants={
        **movingObstacleCase.variants,
        'elementDisc': {
            'params': {'wallRepresentation': 'elements'},
            'solver': {'mdbcNoPenShiftMode': 'off'},
        },
    },
))


if __name__ == '__main__':
    caseMain(cylinderWakeCase)
